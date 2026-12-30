//! Whisper GGUF execution runtime on top of `GgmlAsrViewExecutor`.
//!
//! Hands-off: single-responsibility ggml graph transcription, guarded by
//! golden/parity tests. Do not split this module for "tidiness" -- the tensor
//! wiring is validated as a whole and refactoring here risks silent numeric
//! drift.
//!
//! Current fail-closed boundary:
//! - Family descriptor selection (`openasr.*`) proves adapter routing only.
//! - Real Whisper graph lowering still needs Whisper-specific GGUF metadata
//!   (`whisper.encoder.*`, `whisper.decoder.*`, `general.architecture`) and
//!   tensor-name coverage checks.
//! - Encoder prelude has a real planning/build seam (mel input -> conv/positional
//!   prelude graph) with explicit unsupported-primitive failure.
//! - Encoder graph builder lowers Whisper encoder structure
//!   (attn norm -> qkv -> attention -> mlp -> final norm) into a typed plan.
//! - Full Whisper encoder/decoder execution is wired through the decoder graph
//!   greedy step loop and fails closed on decoder/tokenizer boundary errors.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use thiserror::Error;

use crate::capacity::topology::StateKind;
use crate::device::execution_policy::ExecutionPlacement;
use crate::device::execution_route::ExecutionProvider;
use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphBuilder, GgmlCpuGraphConfig, GgmlCpuGraphError,
    GgmlCpuGraphRunner, GgmlCpuTensor, GgmlDecodeReuseMode, GgmlLoadedTensor,
    GgmlLoadedWeightBindingIdentity, GgmlLoadedWeightContext, GgmlSelectionEvidenceRef,
    GgmlStaticTensor, GgmlStaticTensorArena, GgufRuntimeSourcePreflight, HostF16Bits,
    HostTensorBytes, RequestBackendPreference, request_backend_override,
};
use crate::models::ggml_asr_executor::{GgmlAsrCarryContext, OfflineBatching, OfflineWeightKey};
use crate::models::incremental_streaming_driver::{
    STREAMING_PARTIAL_TUNING_WHISPER_SEQ2SEQ, build_seq2seq_streaming_session,
};
use crate::models::native_execution_services::session::Stage;
use crate::models::native_execution_services::session::{
    SessionCheckout, SessionError, SessionPool, SessionPoolLimits, call_session_async,
};
use crate::models::native_execution_services::{
    ExecutionLaneKey, current_execution_lane_key, current_execution_placement,
};
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeCache, PreparedRuntimeHandle,
    PreparedRuntimeQuoteBuilder, PreparedRuntimeQuoteContext, SystemMemoryMaterialization,
};
use crate::models::runtime_cache_coordinator::{PackContentKey, canonical_runtime_cache_path};
use crate::models::runtime_contract::MetadataContractError;
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
#[cfg(test)]
use crate::models::seq2seq_decoder_state::Seq2SeqStateAxis;
use crate::models::seq2seq_decoder_state::{Seq2SeqDecoderState, Seq2SeqResidentCapacity};
use crate::models::system_memory_owner::SystemMemoryOwner;

mod cpu;
use crate::models::tokenizer_component_registry::materialize_builtin_tokenizer_for_architecture;
use crate::nn::attn::{
    AttentionHeadLayout, AttentionReshapeSteps, AttentionValueMergeSteps,
    STANDARD_HEAD_PERMUTE_AXES, attention_context_from_probs,
    reshape_projection_to_attention_heads,
};
use crate::nn::conv::{
    Conv1dParams, ConvActivation, ConvBlockSteps, apply_conv_1d_bias_activation,
};
use crate::nn::decoder::{Seq2SeqReusableDecodeGraph, reusable_decode_graph_supported};
use crate::nn::half::{f16_bits_to_f32, f32_to_f16_bits};
use crate::nn::norm::{AffineLayerNormSteps, apply_affine_layer_norm};
use crate::{
    GgmlAsrExecutionError, GgmlAsrExecutionOptions, GgmlAsrExecutionResult,
    GgmlAsrExecutionViewRequest, GgmlAsrPreparedAudioView, GgmlAsrStreamingExecutor,
    GgmlAsrStreamingSessionRequest, GgmlAsrViewExecutor, GgmlFamilyAdapterDescriptor,
    GgmlRuntimeSource, GgufMetadata, GgufTensorDataReader, GgufTensorIndex, NativeAsrSession,
    Segment, Transcription, WHISPER_GGML_ADAPTER_ID,
};
#[cfg(test)]
use crate::{GgufTensorIndexReadError, read_gguf_tensor_index_from_runtime_source};

use super::batched_decode::{
    WhisperServeBatchEngineRegistry, WhisperServeBatchJob, shutdown_whisper_serve_batch_engines,
    submit_whisper_serve_batch_job, whisper_serve_batch_config_from_server_policy,
    whisper_serve_batch_decode_config,
};
#[cfg(test)]
use super::capacity::WHISPER_MAX_GENERATED_TOKENS as WHISPER_DEFAULT_DECODE_MAX_GENERATED_TOKENS_CAP;
use super::dtw_word_timestamps::{
    WHISPER_DTW_ENVELOPE_FRAME_COUNT, WHISPER_DTW_ONSET_FLOOR_MARGIN_DB,
    WHISPER_DTW_ONSET_SUSTAIN_FRAMES, WhisperWordTimestampMode, audio_duration_seconds,
    run_frame_bounds, text_token_runs, whisper_cross_attention_word_timestamps,
    whisper_decoder_cross_attention_flags, whisper_dtw_word_audio_rms_frames,
    whisper_word_timestamp_mode,
};
use super::execution_policy::{
    whisper_decoder_cross_flash_attention_enabled, whisper_decoder_self_flash_attention_enabled,
    whisper_encoder_flash_attention_enabled, whisper_parallel_encoder_and_decoder_static_enabled,
};
use super::execution_trace::{
    OPENASR_WHISPER_GGML_TRACE_ENV, WHISPER_GGML_TRACE_DECODE_STEP_INTERVAL, WhisperGgmlTrace,
};
use super::ggml_decoder_graph::{
    WhisperDecoderExecutionTensorCache, WhisperDecoderGraphExecutionConfig,
    WhisperDecoderGraphExecutionError, WhisperDecoderGraphExecutionInput,
    WhisperDecoderGraphInputShape, WhisperDecoderGraphMetadata, WhisperDecoderGraphPlan,
    WhisperDecoderGraphPlanError, WhisperDecoderGraphTensorRef, WhisperDecoderHiddenStateLayout,
    WhisperDecoderLayerTensorBinding, WhisperDecoderPersistentWeightCache,
    WhisperDecoderSelfKvCacheState, WhisperDecoderTensorBindingSeam,
    WhisperDecoderTensorMaterializationSeam, WhisperDecoderTensorSource,
    build_whisper_decoder_graph_plan, persistent_cross_attention_layer_stride_frames,
    run_whisper_decoder_greedy_step_with_cache_and_runner_ggml_v0,
    run_whisper_decoder_reused_incremental_step_ggml_v0,
};
use super::ggml_decoder_weights::{
    WhisperDecoderWeightBundle, materialize_whisper_decoder_weight_bundle,
};
use super::ggml_encoder_graph::{
    WhisperEncoderGraphInputShape, WhisperEncoderGraphMetadata, WhisperEncoderGraphPlan,
    WhisperEncoderGraphPlanError, WhisperEncoderGraphTensorRef, WhisperEncoderLayerTensorBinding,
    WhisperEncoderLinearProjectionPlan, WhisperEncoderLinearWeightLayout, WhisperEncoderNormPlan,
    WhisperEncoderTensorBindingSeam, WhisperEncoderTensorMaterializationSeam,
    build_whisper_encoder_graph_plan,
};
use super::ggml_encoder_prelude::{
    WhisperEncoderPreludeConv1dPlan, WhisperEncoderPreludeConv1dWeightLayout,
    WhisperEncoderPreludeInputShape, WhisperEncoderPreludePlan, WhisperEncoderPreludePlanError,
    build_whisper_encoder_prelude_plan,
};
use super::ggml_encoder_weights::{
    WhisperEncoderWeightBundle, materialize_whisper_encoder_weight_bundle,
};
use super::ggml_tensor_binding::{
    WhisperGgufDecoderLayerTensorBindings, WhisperGgufDecoderTensorBindings,
    WhisperGgufTensorBinding, WhisperGgufTensorBindingContext, WhisperGgufTensorBindingError,
    WhisperGgufTensorBindings, bind_whisper_gguf_tensors,
};
use super::ggml_weight::{
    WeightLoadError, WhisperMaterializedTensor, WhisperMaterializedTensorPayload,
};
use super::graph_config::{
    WhisperDecoderPlacementPolicy, whisper_decoder_graph_config, whisper_encoder_graph_config,
    whisper_encoder_prelude_graph_config,
};
use super::mel::{
    WHISPER_CHANNELS, WHISPER_HOP_LENGTH, WHISPER_SAMPLE_RATE_HZ,
    whisper_mel_features_from_prepared_audio_v0,
};
use super::runtime_contract::{WhisperGgmlExecutionMetadata, validate_whisper_execution_metadata};
#[cfg(test)]
use super::tokenizer::WhisperPrefixSpec;
use super::{
    WHISPER_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT,
    greedy_decode::{greedy_decode_message, run_whisper_greedy_decode_loop},
    prompt::{
        WhisperPromptError,
        build_whisper_initial_prompt_tokens as build_whisper_initial_prompt_tokens_shared,
    },
    tokenizer::WhisperTokenizer,
};
use crate::models::decode_policy_component_registry::{
    BuiltinDecodePolicySeq2SeqTextPostprocessKind, BuiltinSeq2SeqDecodePolicyConfigInput,
};
use crate::models::decode_token_history::{
    build_longform_token_history_carry, context_window_budget,
};
use crate::models::seq2seq_greedy_decode::{
    Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeResult, Seq2SeqGreedyDecodeStepExecutor,
    Seq2SeqGreedyDecodeStepInput, Seq2SeqGreedyDecodeStepLogitsOutput,
    Seq2SeqGreedyDecodeStopReason,
};
use crate::models::seq2seq_word_timestamps::seq2seq_word_timestamps_from_generated_tokens;

const WHISPER_STREAMING_EXECUTOR_ID: &str = "whisper-ggml-snapshot-streaming-executor-v1";
/// Largest vocab of an English-only (`.en`) Whisper checkpoint. The canonical
/// Whisper rule (matching whisper.cpp `vocab.is_multilingual()`) is that any
/// checkpoint with a strictly larger vocab carries the language-token block as
/// decode-time prompt state and must be prompted multilingually
/// (`<|sot|> <|en|> <|transcribe|> <|notimestamps|>`). `.en` checkpoints
/// (vocab == this value) keep the bare `<|sot|> <|notimestamps|>` prompt.
pub(crate) const WHISPER_ENGLISH_ONLY_MAX_VOCAB_SIZE: usize = 51_864;
const WHISPER_DECODER_PERSISTENT_SESSION_POOL_CAPACITY: usize = 8;
const WHISPER_RUNTIME_ACTOR_MAX_IDLE_ENTRIES: usize = 8;
const WHISPER_ENCODER_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY: usize = 2;
const WHISPER_DECODER_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY: usize =
    WHISPER_DECODER_PERSISTENT_SESSION_POOL_CAPACITY;
const OPENASR_WHISPER_DISABLE_UNIFIED_GPU_RUNTIME: &str =
    "OPENASR_WHISPER_DISABLE_UNIFIED_GPU_RUNTIME";
const OPENASR_WHISPER_ENABLE_UNIFIED_GPU_RUNTIME: &str =
    "OPENASR_WHISPER_ENABLE_UNIFIED_GPU_RUNTIME";
const OPENASR_WHISPER_DISABLE_GPU_LOADED_F16_WEIGHTS: &str =
    "OPENASR_WHISPER_DISABLE_GPU_LOADED_F16_WEIGHTS";
const WHISPER_ENCODER_LAYER_NORM_EPSILON: f32 = 1.0e-5;

fn whisper_can_use_serve_batch(
    reuse_mode: GgmlDecodeReuseMode,
    request_options: &GgmlAsrExecutionOptions,
    backend: GgmlCpuGraphBackend,
) -> bool {
    // The batch decoder neither probes language nor collects alignment heads.
    // Enabling Metal graph reuse must not change either request contract.
    reusable_decode_graph_supported(reuse_mode)
        && (backend != GgmlCpuGraphBackend::Metal
            || (request_options
                .language
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
                && whisper_word_timestamp_mode(request_options)
                    != WhisperWordTimestampMode::CrossAttention))
}

/// Only offline, non-batched requests can keep both stages on one owner.
fn whisper_should_checkout_unified_owner(
    skip_serve_batch: bool,
    will_use_serve_batch: bool,
    unified_enabled: bool,
) -> bool {
    !skip_serve_batch && !will_use_serve_batch && unified_enabled
}

#[derive(Debug, Error)]
pub enum WhisperGgmlExecutorError {
    #[error("whisper ggml executor requires adapter '{expected}', got '{found}'")]
    AdapterMismatch {
        expected: &'static str,
        found: String,
    },
    #[error("whisper ggml executor missing required GGUF metadata key '{key}'")]
    MissingRequiredMetadata { key: &'static str },
    #[error("whisper ggml executor metadata '{key}' is invalid: {reason}")]
    InvalidMetadataValue { key: &'static str, reason: String },
    #[error("whisper ggml executor mel/input preparation seam failed: {reason}")]
    MelFeatureInputPreparationFailed { reason: String },
    #[error("whisper ggml executor mel feature extraction failed: {reason}")]
    MelFeatureExtractionFailed { reason: String },
    #[cfg(test)]
    #[error("whisper ggml executor could not read GGUF tensor index: {source}")]
    TensorIndexRead { source: GgufTensorIndexReadError },
    #[error("whisper ggml executor tensor materialization failed: {reason}")]
    TensorMaterializationFailed { reason: String },
    #[error("whisper ggml executor missing required GGUF tensor '{name}'")]
    MissingRequiredTensor { name: String },
    #[error("whisper ggml executor tensor '{name}' failed binding validation: {reason}")]
    InvalidRequiredTensor { name: String, reason: String },
    #[error(
        "whisper ggml executor encoder prelude primitive '{primitive}' is unsupported: {reason}"
    )]
    EncoderPreludePrimitiveUnsupported {
        primitive: &'static str,
        reason: String,
    },
    #[error("whisper ggml executor encoder prelude graph execution failed: {reason}")]
    EncoderPreludeExecutionFailed { reason: String },
    #[error("whisper ggml executor encoder graph binding seam is unsupported: {reason}")]
    EncoderGraphBindingUnsupported { reason: String },
    #[error("whisper ggml executor encoder graph primitive '{primitive}' is unsupported: {reason}")]
    EncoderGraphPrimitiveUnsupported {
        primitive: &'static str,
        reason: String,
    },
    #[error("whisper ggml executor encoder graph execution failed: {reason}")]
    EncoderGraphExecutionFailed { reason: String },
    #[error("whisper ggml executor tokenizer is missing: {reason}")]
    TokenizerMissing { reason: String },
    #[error("whisper ggml executor cannot honor request option '{option}': {reason}")]
    UnsupportedRequestOption {
        option: &'static str,
        reason: String,
    },
    #[error("whisper ggml executor decoder weights are missing: {reason}")]
    DecoderWeightsMissing { reason: String },
    #[error("whisper ggml executor decoder graph is unsupported: {reason}")]
    DecoderGraphUnsupported { reason: String },
    #[error("whisper ggml executor decoder graph execution failed: {reason}")]
    DecoderGraphExecutionFailed { reason: String },
    #[error(
        "whisper ggml executor decoder loop reached max_generated_tokens={max_generated_tokens} before EOT"
    )]
    DecoderNoEotBeforeMaxTokens { max_generated_tokens: usize },
    #[error("whisper ggml executor decoder token->text decode failed: {reason}")]
    DecoderInvalidTokenDecode { reason: String },
    #[error("whisper ggml executor {stage} runtime ownership failed: {reason}")]
    RuntimeOwnershipFailed { stage: &'static str, reason: String },
    /// Carries a transient serve-batch failure (queue full / owner gone / reply
    /// timeout) through to the `execute` trait boundary so it can become a
    /// retryable HTTP status instead of a generic 500.
    #[error("{reason}")]
    ServeBatchUnavailable { reason: String, retryable: bool },
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WhisperGgmlTensorBinding {
    tensor_storage_bytes: Option<u64>,
    bindings: WhisperGgufTensorBindings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WhisperMelFeatureInputShape {
    mel_bins: usize,
    mel_frames: usize,
}

#[derive(Debug, Clone, PartialEq)]
struct WhisperMelFeatureInput {
    source_label: &'static str,
    shape: WhisperMelFeatureInputShape,
    values_f32: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
enum WhisperEncoderPreludeSeamResult {
    GraphExecuted {
        runner_id: &'static str,
        output_frames: usize,
        output_hidden_size: usize,
        output_hidden_f32: Vec<f32>,
    },
}

#[derive(Debug, Clone, PartialEq)]
enum WhisperEncoderGraphSeamResult {
    GraphExecuted {
        runner_id: &'static str,
        layer_count: usize,
        output_frames: usize,
        output_hidden_size: usize,
        output_hidden_f32: Vec<f32>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct WhisperDecoderWeightSeam {
    pub(super) graph_binding: WhisperDecoderTensorBindingSeam,
    pub(super) graph_materialization: WhisperDecoderTensorMaterializationSeam,
    pub(super) tensor_source: WhisperDecoderMaterializedTensorSource,
}

#[derive(Debug, Clone)]
pub(super) struct WhisperPreparedRuntime {
    pub(super) execution: WhisperGgmlExecutionMetadata,
    tensor_binding: WhisperGgmlTensorBinding,
    encoder_weights: WhisperEncoderWeightBundle,
    encoder_materialization: WhisperEncoderTensorMaterializationSeam,
    encoder_binding: WhisperEncoderTensorBindingSeam,
    decoder_weights: WhisperDecoderWeightSeam,
    pub(super) tokenizer: WhisperTokenizer,
}

impl SystemMemoryMaterialization for WhisperPreparedRuntime {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        bytes.add(
            self.encoder_weights.retained_system_memory_bytes()?,
            "whisper prepared encoder weights",
        )?;
        bytes.add(
            self.decoder_weights
                .tensor_source
                .retained_system_memory_bytes()?,
            "whisper prepared decoder weights",
        )?;
        bytes.add(
            self.tokenizer.retained_system_memory_bytes()?,
            "whisper prepared tokenizer",
        )?;
        Ok(bytes.finish())
    }
}

impl HostNeutralPreparedRuntime for WhisperPreparedRuntime {
    const RETAINS_SOURCE_MAPPING: bool = true;

    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        pack_content_id: &str,
    ) -> Result<
        crate::models::system_memory_owner::SystemMemoryAllocationQuote,
        crate::models::system_memory_owner::SystemMemoryOwnerError,
    > {
        let mut quote = PreparedRuntimeQuoteBuilder::new::<Self>(pack_content_id);
        quote.add_tokenizer_metadata(context.metadata, true)?;
        // Only the two non-square encoder projections can need an owned
        // transpose. Use the same validated slots (including aliases) as the
        // loader. If binding is indeterminate, keep the full owned quote and
        // let the builder report the original contract error.
        let index = context.tensor_index;
        let binding = validate_whisper_execution_metadata(context.metadata)
            .ok()
            .filter(|m| m.encoder_layers.saturating_add(m.decoder_layers) <= index.tensors().len())
            .and_then(|m| bind_whisper_required_tensors(index, &m).ok());
        for tensor in index.tensors() {
            quote.add_owned_tensor_payload_metadata(index, &tensor.name)?;
            match tensor.ggml_type {
                0 => quote.add_tensor_f32(index, &tensor.name)?,
                1 if binding.is_some() && HostF16Bits::can_map(tensor) => {}
                1 => quote.add_tensor_f16(index, &tensor.name)?,
                crate::ggml_runtime::GGML_TYPE_Q8_0 | crate::ggml_runtime::GGML_TYPE_Q4_K => {}
                _ => quote.add_tensor_raw(index, &tensor.name)?,
            }
        }
        if let Some(binding) = binding {
            let encoder = binding.bindings.encoder();
            for layer in &encoder.layers {
                for (weight, axis) in [(&layer.fc1_weight, 0), (&layer.fc2_weight, 1)] {
                    if HostF16Bits::can_map(&weight.metadata)
                        && weight.metadata.dims[axis] != encoder.n_audio_state as u64
                    {
                        quote.add_tensor_f16(index, &weight.resolved_name)?;
                    }
                }
            }
        }
        quote.finish()
    }
}

#[derive(Debug)]
pub(super) struct WhisperExecutionOutput {
    pub(super) text: String,
    pub(super) segments: Vec<Segment>,
    pub(super) carry_prompt_token_ids: Option<Vec<u32>>,
    /// Whisper LID result for an `auto` request on a multilingual pack; `None`
    /// for English-only packs, explicit-language requests, or when detection
    /// failed (fail-open).
    pub(super) detected_language: Option<String>,
    /// How the shared driver ended this decode, so a cut-short window is not
    /// handed back as a completed one.
    pub(super) stop_reason: Seq2SeqGreedyDecodeStopReason,
}

struct WhisperEncoderPersistentStaticSession {
    // Field order is load-bearing: resident arenas and loaded bindings must
    // release their backend buffers before the runner releases the backend.
    resident_weights: Option<WhisperEncoderResidentWeightCache>,
    runner: GgmlCpuGraphRunner,
    graph_config: GgmlCpuGraphConfig,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
    encoder_layers: usize,
    encoder_hidden_size: usize,
}

impl WhisperEncoderPersistentStaticSession {
    fn release_transient_compute_memory(&mut self) -> Result<(), WhisperGgmlExecutorError> {
        self.runner
            .release_transient_scheduler_working_set()
            .map_err(
                |error| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
                    reason: format!("could not release transient encoder working set: {error}"),
                },
            )
    }

    fn loaded_weight_binding_identity(&self) -> Option<GgmlLoadedWeightBindingIdentity> {
        self.resident_weights.as_ref().and_then(|weights| {
            weights
                ._loaded
                .as_ref()
                .map(|loaded| self.runner.loaded_weight_binding_identity(loaded))
        })
    }
}

struct WhisperDecoderPersistentStaticSession {
    // Field order is load-bearing: the prepared graph borrows cache tensors,
    // and the cache in turn borrows the runner's backend.
    reuse: Option<Seq2SeqReusableDecodeGraph>,
    cache: WhisperDecoderPersistentWeightCache,
    runner: GgmlCpuGraphRunner,
    graph_config: GgmlCpuGraphConfig,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
    plan: WhisperDecoderGraphPlan,
    decoder_state: Seq2SeqDecoderState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum WhisperLoadedF16WeightMode {
    ArenaCopy,
    LoadedView,
}

/// These actors keep the prepared owner alive. Scope them to the same opened
/// file as the host views, even when another file has an identical digest.
type WhisperEncoderPersistentSessionKey = (
    PackContentKey,
    crate::StrongFileIdentity,
    ExecutionLaneKey,
    WhisperLoadedF16WeightMode,
);
type WhisperDecoderPersistentSessionKey = (
    PackContentKey,
    crate::StrongFileIdentity,
    ExecutionLaneKey,
    Seq2SeqResidentCapacity,
    WhisperLoadedF16WeightMode,
);
type WhisperUnifiedPersistentSessionKey = (
    PackContentKey,
    crate::StrongFileIdentity,
    ExecutionLaneKey,
    Seq2SeqResidentCapacity,
    WhisperLoadedF16WeightMode,
);

type WhisperEncoderRuntimePool =
    SessionPool<WhisperEncoderPersistentSessionKey, WhisperEncoderRuntimeActorState>;
type WhisperDecoderRuntimePool =
    SessionPool<WhisperDecoderPersistentSessionKey, WhisperDecoderRuntimeActorState>;
type WhisperUnifiedRuntimePool =
    SessionPool<WhisperUnifiedPersistentSessionKey, WhisperUnifiedRuntimeActorState>;
type WhisperEncoderRuntimeActor =
    SessionCheckout<WhisperEncoderPersistentSessionKey, WhisperEncoderRuntimeActorState>;
type WhisperDecoderRuntimeActor =
    SessionCheckout<WhisperDecoderPersistentSessionKey, WhisperDecoderRuntimeActorState>;
type WhisperUnifiedRuntimeActor =
    SessionCheckout<WhisperUnifiedPersistentSessionKey, WhisperUnifiedRuntimeActorState>;

const WHISPER_DECODER_GRAPH_RUNNER_ID: &str = "whisper-decoder-graph-ggml-v0";
const WHISPER_ENCODER_PRELUDE_RUNNER_ID: &str = "whisper-cpu-encoder-prelude-ggml-v0";

struct WhisperEncoderRuntimeActorState {
    prelude: Option<WhisperEncoderPreludeCachedRuntime>,
    session: Option<WhisperEncoderPersistentStaticSession>,
    runner: Arc<dyn WhisperEncoderGraphRunner>,
    _prepared_owner: PreparedRuntimeHandle<WhisperPreparedRuntime>,
}

/// Owner-thread resident Whisper encoder prelude.
///
/// The four convolution tensors and the run-length positional prefix are
/// immutable for a `(pack, execution lane, prelude plan)`. Keeping them in one
/// WEIGHTS-usage arena avoids rebuilding the host tensor index, converting the
/// same F16 payload, allocating the same positional prefix, and uploading all
/// five tensors for every request. Only the mel input remains request-local.
/// Field order keeps the arena (whose backend buffer is owned by `runner`)
/// ahead of the runner during drop.
struct WhisperEncoderPreludeCachedRuntime {
    plan: WhisperEncoderPreludePlan,
    graph_config: GgmlCpuGraphConfig,
    conv1_weight: GgmlStaticTensor,
    conv1_bias: GgmlStaticTensor,
    conv2_weight: GgmlStaticTensor,
    conv2_bias: GgmlStaticTensor,
    positional: GgmlStaticTensor,
    arena: GgmlStaticTensorArena,
    runner: GgmlCpuGraphRunner,
}

impl WhisperEncoderPreludeCachedRuntime {
    fn build(
        encoder_weights: &WhisperEncoderWeightBundle,
        plan: &WhisperEncoderPreludePlan,
        backend: GgmlCpuGraphBackend,
    ) -> Result<Self, WhisperGgmlExecutorError> {
        let graph_config = whisper_encoder_prelude_cpu_graph_config(backend);
        let runner = GgmlCpuGraphRunner::new(graph_config).map_err(|error| {
            WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                reason: format!("could not initialize cached prelude graph runner: {error}"),
            }
        })?;
        let encoder_tensor_index = build_encoder_tensor_index(encoder_weights);
        let conv1_weight =
            lookup_encoder_tensor_for_prelude(&encoder_tensor_index, &plan.conv1.weight_name)?;
        let conv1_bias =
            lookup_encoder_tensor_for_prelude(&encoder_tensor_index, &plan.conv1.bias_name)?;
        let conv2_weight =
            lookup_encoder_tensor_for_prelude(&encoder_tensor_index, &plan.conv2.weight_name)?;
        let conv2_bias =
            lookup_encoder_tensor_for_prelude(&encoder_tensor_index, &plan.conv2.bias_name)?;
        let positional_embedding = lookup_encoder_tensor_for_prelude(
            &encoder_tensor_index,
            &plan.positional_embedding.tensor_name,
        )?;

        let conv1_weight_bits = encode_prelude_conv_weight_f16_bits(conv1_weight, &plan.conv1)?;
        let conv1_bias_f32 = encoder_tensor_tail_f32_values(conv1_bias, plan.conv1.out_channels)
            .map_err(|reason| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed { reason })?;
        let conv2_weight_bits = encode_prelude_conv_weight_f16_bits(conv2_weight, &plan.conv2)?;
        let conv2_bias_f32 = encoder_tensor_tail_f32_values(conv2_bias, plan.conv2.out_channels)
            .map_err(|reason| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed { reason })?;
        let positional_f32 = slice_encoder_positional_embedding_for_prelude(
            positional_embedding,
            plan.output_frames,
            plan.output_hidden_size,
        )?;

        let mut arena = runner
            .start_static_tensor_arena(GgmlCpuGraphConfig::metadata_context_bytes(5))
            .map_err(|error| map_graph_error("cached_prelude_static_tensor_arena", error))?;
        let conv1_weight_static = arena
            .new_tensor_3d_f16(
                plan.conv1.kernel_size,
                plan.conv1.in_channels,
                plan.conv1.out_channels,
                "cached_conv1_w",
            )
            .map_err(|error| map_graph_error("ggml_new_tensor_3d_f16(cached_conv1_w)", error))?;
        let conv1_bias_static = arena
            .new_tensor_2d_f32(1, plan.conv1.out_channels, "cached_conv1_b")
            .map_err(|error| map_graph_error("ggml_new_tensor_2d(cached_conv1_b)", error))?;
        let conv2_weight_static = arena
            .new_tensor_3d_f16(
                plan.conv2.kernel_size,
                plan.conv2.in_channels,
                plan.conv2.out_channels,
                "cached_conv2_w",
            )
            .map_err(|error| map_graph_error("ggml_new_tensor_3d_f16(cached_conv2_w)", error))?;
        let conv2_bias_static = arena
            .new_tensor_2d_f32(1, plan.conv2.out_channels, "cached_conv2_b")
            .map_err(|error| map_graph_error("ggml_new_tensor_2d(cached_conv2_b)", error))?;
        let positional_static = arena
            .new_tensor_2d_f32(
                plan.output_hidden_size,
                plan.output_frames,
                "cached_encoder_positional",
            )
            .map_err(|error| {
                map_graph_error("ggml_new_tensor_2d(cached_encoder_positional)", error)
            })?;

        arena
            .set_f16_bits_slice(
                conv1_weight_static,
                conv1_weight_bits.as_ref(),
                "cached_conv1_w",
            )
            .map_err(|error| map_graph_error("upload cached_conv1_w", error))?;
        arena
            .set_f32_slice(conv1_bias_static, conv1_bias_f32.as_ref(), "cached_conv1_b")
            .map_err(|error| map_graph_error("upload cached_conv1_b", error))?;
        arena
            .set_f16_bits_slice(
                conv2_weight_static,
                conv2_weight_bits.as_ref(),
                "cached_conv2_w",
            )
            .map_err(|error| map_graph_error("upload cached_conv2_w", error))?;
        arena
            .set_f32_slice(conv2_bias_static, conv2_bias_f32.as_ref(), "cached_conv2_b")
            .map_err(|error| map_graph_error("upload cached_conv2_b", error))?;
        arena
            .set_f32_slice(
                positional_static,
                positional_f32.as_ref(),
                "cached_encoder_positional",
            )
            .map_err(|error| map_graph_error("upload cached_encoder_positional", error))?;

        Ok(Self {
            plan: plan.clone(),
            graph_config,
            conv1_weight: conv1_weight_static,
            conv1_bias: conv1_bias_static,
            conv2_weight: conv2_weight_static,
            conv2_bias: conv2_bias_static,
            positional: positional_static,
            arena,
            runner,
        })
    }

    fn matches(&self, plan: &WhisperEncoderPreludePlan, backend: GgmlCpuGraphBackend) -> bool {
        self.plan == *plan && self.graph_config == whisper_encoder_prelude_cpu_graph_config(backend)
    }

    fn run(
        &mut self,
        mel_input: &WhisperMelFeatureInput,
    ) -> Result<WhisperEncoderPreludeSeamResult, WhisperGgmlExecutorError> {
        let plan = &self.plan;
        if mel_input.shape.mel_bins != plan.input_shape.mel_bins
            || mel_input.shape.mel_frames != plan.input_shape.mel_frames
        {
            return Err(WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
                reason: format!(
                    "mel shape mismatch from source '{}': got ({}, {}), expected ({}, {})",
                    mel_input.source_label,
                    mel_input.shape.mel_frames,
                    mel_input.shape.mel_bins,
                    plan.input_shape.mel_frames,
                    plan.input_shape.mel_bins
                ),
            });
        }
        let expected_mel_values = plan.input_shape.mel_frames * plan.input_shape.mel_bins;
        if mel_input.values_f32.len() != expected_mel_values {
            return Err(WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
                reason: format!(
                    "mel value count mismatch from source '{}': got {}, expected {}",
                    mel_input.source_label,
                    mel_input.values_f32.len(),
                    expected_mel_values
                ),
            });
        }

        let mut graph = self.runner.start_graph();
        let mel = graph
            .new_tensor_2d_f32(
                plan.input_shape.mel_frames,
                plan.input_shape.mel_bins,
                "mel",
            )
            .map_err(|error| map_graph_error("ggml_new_tensor_2d(mel)", error))?;
        graph
            .set_input(mel)
            .map_err(|error| map_graph_error("ggml_set_input(mel)", error))?;

        let conv1 = apply_conv_1d_bias_activation(
            &graph,
            self.arena.graph_tensor(self.conv1_weight),
            mel,
            self.arena.graph_tensor(self.conv1_bias),
            Conv1dParams {
                stride: plan.conv1.stride,
                padding: plan.conv1.padding,
                dilation: plan.conv1.dilation,
            },
            ConvActivation::Gelu,
            ConvBlockSteps {
                conv: "ggml_conv_1d(conv1)",
                bias: "ggml_add(conv1_bias)",
                activation: "ggml_gelu(conv1)",
            },
            map_graph_error,
        )?;
        let conv2 = apply_conv_1d_bias_activation(
            &graph,
            self.arena.graph_tensor(self.conv2_weight),
            conv1,
            self.arena.graph_tensor(self.conv2_bias),
            Conv1dParams {
                stride: plan.conv2.stride,
                padding: plan.conv2.padding,
                dilation: plan.conv2.dilation,
            },
            ConvActivation::Gelu,
            ConvBlockSteps {
                conv: "ggml_conv_1d(conv2)",
                bias: "ggml_add(conv2_bias)",
                activation: "ggml_gelu(conv2)",
            },
            map_graph_error,
        )?;
        let conv2 = graph
            .permute(conv2, 1, 0, 2, 3)
            .and_then(|tensor| graph.cont(tensor))
            .map_err(|error| map_graph_error("ggml_cont(conv2_transposed)", error))?;
        let prelude_output = graph
            .add(conv2, self.arena.graph_tensor(self.positional))
            .map_err(|error| map_graph_error("ggml_add(encoder_positional)", error))?;
        graph
            .set_output(prelude_output)
            .map_err(|error| map_graph_error("ggml_set_output(encoder_prelude)", error))?;
        graph
            .set_f32_slice(mel, &mel_input.values_f32, "mel")
            .map_err(
                |error| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                    reason: format!("could not upload mel feature input: {error}"),
                },
            )?;

        if std::env::var_os("OPENASR_WHISPER_GGML_TRACE_PRELUDE").is_some() {
            let conv2_probe = graph
                .compute_output_f32(conv2, plan.output_frames * plan.output_hidden_size)
                .map_err(
                    |error| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                        reason: format!("encoder prelude conv2 probe compute failed: {error}"),
                    },
                )?;
            emit_tensor_probe_trace(
                "prelude_probe",
                "conv2_transposed",
                &conv2_probe,
                plan.output_frames,
                plan.output_hidden_size,
            );
        }
        let output_hidden_f32 = graph
            .compute_output_f32(prelude_output, plan.output_frames * plan.output_hidden_size)
            .map_err(
                |error| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                    reason: format!("encoder prelude graph compute failed: {error}"),
                },
            )?;
        Ok(WhisperEncoderPreludeSeamResult::GraphExecuted {
            runner_id: WHISPER_ENCODER_PRELUDE_RUNNER_ID,
            output_frames: plan.output_frames,
            output_hidden_size: plan.output_hidden_size,
            output_hidden_f32,
        })
    }
}

struct WhisperDecoderRuntimeActorState {
    session: Option<WhisperDecoderPersistentStaticSession>,
    _prepared_owner: PreparedRuntimeHandle<WhisperPreparedRuntime>,
}

struct WhisperUnifiedRuntimeActorState {
    encoder: WhisperEncoderRuntimeActorState,
    decoder: WhisperDecoderRuntimeActorState,
}

enum WhisperEncoderResultDelivery {
    Ready(Result<WhisperEncoderGraphSeamResult, WhisperGgmlExecutorError>),
    Pending(
        std::sync::mpsc::Receiver<Result<WhisperEncoderGraphSeamResult, WhisperGgmlExecutorError>>,
    ),
}

impl WhisperEncoderResultDelivery {
    fn receive(self) -> Result<WhisperEncoderGraphSeamResult, WhisperGgmlExecutorError> {
        match self {
            Self::Ready(result) => result,
            Self::Pending(receiver) => {
                receiver
                    .recv()
                    .map_err(|_| WhisperGgmlExecutorError::RuntimeOwnershipFailed {
                        stage: "decoder",
                        reason: "encoder result channel closed before delivery".to_string(),
                    })?
            }
        }
    }
}

struct WhisperDecoderActorJob {
    runtime_preflight: GgufRuntimeSourcePreflight,
    prepared: PreparedRuntimeHandle<WhisperPreparedRuntime>,
    prelude_plan: WhisperEncoderPreludePlan,
    initial_prompt_tokens: Vec<u32>,
    request_options: GgmlAsrExecutionOptions,
    trace: WhisperGgmlTrace,
    prelude_result: WhisperEncoderPreludeSeamResult,
    decoder_state: Seq2SeqDecoderState,
    audio_duration: f32,
    /// Per-0.02-s-frame RMS envelope of the request audio (buffer-absolute, in
    /// the whisper 16 kHz / 0.02 s frame units the DTW word times use), `None`
    /// when the run did not request cross-attention word timestamps. Feeds the
    /// pause-boundary word-onset refinement so a word the center fold parked in
    /// a mid-segment silence is pulled to its real audio onset.
    word_audio_rms_frames: Option<Vec<f32>>,
    allow_persistent_session_reuse: bool,
    graph_config: GgmlCpuGraphConfig,
    reuse_mode: GgmlDecodeReuseMode,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
    control: Arc<crate::api::backend::TranscriptionControl>,
    decode_work_progress: Option<crate::api::backend::WorkProgressObserver>,
    unstable_decode_text: Option<crate::api::backend::UnstableDecodeTextObserver>,
    expected_loaded_weight_binding: Option<GgmlLoadedWeightBindingIdentity>,
}

impl WhisperDecoderActorJob {
    fn run(
        self,
        state: &mut WhisperDecoderRuntimeActorState,
        encoder_delivery: WhisperEncoderResultDelivery,
    ) -> Result<WhisperExecutionOutput, WhisperGgmlExecutorError> {
        let result = (|| {
            let graph_config = self.graph_config;
            let needs_build = !self.allow_persistent_session_reuse
                || state.session.as_ref().is_none_or(|session| {
                    !decoder_persistent_session_matches_runtime(
                        session,
                        &self.prepared.execution,
                        &self.prelude_plan,
                        self.initial_prompt_tokens.len(),
                        self.decoder_state,
                        graph_config,
                        self.loaded_f16_weight_mode,
                    )
                });
            if needs_build {
                state.session = Some(build_whisper_decoder_persistent_static_session(
                    &self.runtime_preflight,
                    &self.prepared,
                    &self.prelude_plan,
                    self.initial_prompt_tokens.len(),
                    self.decoder_state,
                    &self.trace,
                    graph_config,
                    self.loaded_f16_weight_mode,
                )?);
            }
            let session = state.session.as_mut().ok_or_else(|| {
                WhisperGgmlExecutorError::RuntimeOwnershipFailed {
                    stage: "decoder",
                    reason: "actor session was not initialized".to_string(),
                }
            })?;
            // The allocation is keyed by resident capacity, but each request
            // must use its own validated logical schedule, even on a cache hit.
            session.decoder_state = self.decoder_state;
            if let Some(expected) = self.expected_loaded_weight_binding {
                let actual = session
                    .cache
                    .loaded_weight_binding_identity(&session.runner)
                    .ok_or_else(|| WhisperGgmlExecutorError::RuntimeOwnershipFailed {
                        stage: "unified-runtime",
                        reason: "unified Whisper decoder did not retain a loaded pack binding"
                            .to_string(),
                    })?;
                if actual != expected {
                    return Err(WhisperGgmlExecutorError::RuntimeOwnershipFailed {
                        stage: "unified-runtime",
                        reason: "unified Whisper encoder and decoder did not coalesce their pack-wide loaded-weight binding"
                            .to_string(),
                    });
                }
            }

            // Build the cross-cache graph while the encoder actor computes its
            // hidden state. The prepared stage borrows this actor's runner and
            // therefore never crosses an owner-thread boundary.
            let prepared_stage = if session
                .cache
                .supports_cross_attention_for_plan(&session.plan)
            {
                Some(
                    self.trace
                        .run_stage("decoder_persistent_cache_prepare", || {
                            session
                                .cache
                                .prepare_cross_attention_stage(&mut session.runner, &session.plan)
                        })
                        .map_err(
                            |error| WhisperGgmlExecutorError::DecoderGraphExecutionFailed {
                                reason: error.to_string(),
                            },
                        )?,
                )
            } else {
                None
            };

            let encoder_result = encoder_delivery.receive()?;
            let actual_encoder_frames = match &encoder_result {
                WhisperEncoderGraphSeamResult::GraphExecuted { output_frames, .. } => {
                    *output_frames
                }
            };
            validate_whisper_decoder_state(
                &self.prepared.execution,
                self.decoder_state,
                actual_encoder_frames,
            )?;

            let mut decoder_persistent_cache_populated = false;
            if let Some(prepared_stage) = prepared_stage {
                let encoder_hidden_f32 = match &encoder_result {
                    WhisperEncoderGraphSeamResult::GraphExecuted {
                        output_hidden_f32, ..
                    } => output_hidden_f32.as_slice(),
                };
                self.trace
                    .run_stage("decoder_persistent_cache", || {
                        session.cache.populate_cross_attention_stage_with_prepared(
                            prepared_stage,
                            &session.plan,
                            encoder_hidden_f32,
                            WhisperDecoderHiddenStateLayout::SequenceHidden,
                        )
                    })
                    .map_err(
                        |error| WhisperGgmlExecutorError::DecoderGraphExecutionFailed {
                            reason: error.to_string(),
                        },
                    )?;
                decoder_persistent_cache_populated = true;
            }

            run_whisper_decode_loop(
                &self.prepared.execution,
                session,
                &self.prepared.decoder_weights,
                (
                    &self.prepared.tokenizer,
                    self.initial_prompt_tokens.as_slice(),
                ),
                &self.request_options,
                &self.prelude_result,
                &encoder_result,
                self.audio_duration,
                self.word_audio_rms_frames.as_deref(),
                decoder_persistent_cache_populated,
                &self.trace,
                &self.control,
                self.decode_work_progress.as_ref(),
                self.unstable_decode_text.as_ref(),
                self.reuse_mode,
            )
        })();
        if result.is_err() || !self.allow_persistent_session_reuse {
            // Never return partial KV or a failed compute to the idle pool.
            state.session = None;
        } else if let Some(session) = state.session.as_mut() {
            // A direct Metal step graph borrows only session-owned tensors.
            // Cross KV is repopulated and the prompt restarts at position zero.
            if session.graph_config.backend != GgmlCpuGraphBackend::Metal
                || session.runner.uses_scheduler()
                || !reusable_decode_graph_supported(self.reuse_mode)
                || session
                    .reuse
                    .as_ref()
                    .is_some_and(Seq2SeqReusableDecodeGraph::is_poisoned)
            {
                session.reuse = None;
            }
            if session.reuse.is_none() {
                let _ = session.runner.release_request_compute_residency();
            }
        }
        result
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WhisperDecoderStepSeamInput {
    encoder_frames: usize,
    encoder_hidden_size: usize,
    step_index: usize,
    position_offset: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct WhisperDecoderMaterializedTensorSource {
    tensors_f32_by_name: HashMap<String, Arc<[f32]>>,
    tensors_f16_bits_by_name: HashMap<String, HostF16Bits>,
    tensors_quantized_by_name: HashMap<String, (i32, HostTensorBytes)>,
}

impl WhisperDecoderMaterializedTensorSource {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = crate::models::system_memory_owner::SystemMemoryCapacity::default();
        for (name, values) in &self.tensors_f32_by_name {
            bytes.add_string(name, "whisper decoder f32 tensor name")?;
            bytes.add_usize(
                values
                    .len()
                    .checked_mul(std::mem::size_of::<f32>())
                    .ok_or_else(|| {
                        "whisper decoder f32 tensor payload byte count overflowed".to_string()
                    })?,
                "whisper decoder f32 tensor payload",
            )?;
        }
        for (name, values) in &self.tensors_f16_bits_by_name {
            bytes.add_string(name, "whisper decoder f16 tensor name")?;
            bytes.add_usize(
                values.retained_bytes(),
                "whisper decoder f16 tensor payload",
            )?;
        }
        for (name, (_, values)) in &self.tensors_quantized_by_name {
            bytes.add_string(name, "whisper decoder quantized tensor name")?;
            bytes.add_usize(
                values.retained_bytes(),
                "whisper decoder quantized tensor payload",
            )?;
        }
        Ok(bytes.finish())
    }
}

impl WhisperDecoderTensorSource for WhisperDecoderMaterializedTensorSource {
    fn materialize_tensor_f32(
        &self,
        tensor: &WhisperDecoderGraphTensorRef,
    ) -> Result<Vec<f32>, WhisperDecoderGraphExecutionError> {
        let Some(values) = self.tensors_f32_by_name.get(&tensor.tensor_name) else {
            let Some(values) = self.tensors_f16_bits_by_name.get(&tensor.tensor_name) else {
                return Err(
                    WhisperDecoderGraphExecutionError::MissingMaterializedTensor {
                        tensor_name: tensor.tensor_name.clone(),
                        reason: "tensor is absent from decoder materialization seam".to_string(),
                    },
                );
            };
            return Ok(values.iter().map(|bits| f16_bits_to_f32(*bits)).collect());
        };
        Ok(values.to_vec())
    }

    fn materialize_tensor_f32_arc(
        &self,
        tensor: &WhisperDecoderGraphTensorRef,
    ) -> Result<Arc<[f32]>, WhisperDecoderGraphExecutionError> {
        let Some(values) = self.tensors_f32_by_name.get(&tensor.tensor_name) else {
            let Some(values) = self.tensors_f16_bits_by_name.get(&tensor.tensor_name) else {
                return Err(
                    WhisperDecoderGraphExecutionError::MissingMaterializedTensor {
                        tensor_name: tensor.tensor_name.clone(),
                        reason: "tensor is absent from decoder materialization seam".to_string(),
                    },
                );
            };
            return Ok(Arc::<[f32]>::from(
                values
                    .iter()
                    .map(|bits| f16_bits_to_f32(*bits))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            ));
        };
        Ok(Arc::clone(values))
    }

    fn materialize_tensor_f16_bits(
        &self,
        tensor: &WhisperDecoderGraphTensorRef,
    ) -> Result<Option<HostF16Bits>, WhisperDecoderGraphExecutionError> {
        Ok(self
            .tensors_f16_bits_by_name
            .get(&tensor.tensor_name)
            .cloned())
    }

    fn materialize_tensor_quantized(
        &self,
        tensor: &WhisperDecoderGraphTensorRef,
    ) -> Result<Option<(i32, HostTensorBytes)>, WhisperDecoderGraphExecutionError> {
        Ok(self
            .tensors_quantized_by_name
            .get(&tensor.tensor_name)
            .cloned())
    }
}

trait WhisperEncoderPreludeRunner: Send + Sync {
    fn runner_id(&self) -> &'static str;
    fn supports_owner_thread_cached_runtime(&self) -> bool {
        false
    }
    fn run_encoder_prelude(
        &self,
        _runtime_source: &GgmlRuntimeSource,
        encoder_weights: &WhisperEncoderWeightBundle,
        plan: &WhisperEncoderPreludePlan,
        mel_input: &WhisperMelFeatureInput,
        backend: GgmlCpuGraphBackend,
    ) -> Result<WhisperEncoderPreludeSeamResult, WhisperGgmlExecutorError>;
}

/// The resolved input one encoder graph compute call runs against: which
/// pack, which architecture metadata, which materialized weights, the
/// planned graph shape, the prelude's hidden-state output, and the backend
/// this request resolved to. Grouped because they always travel together
/// from `execute_whisper_with_prepared_runtime` through the seam and into
/// the owner-thread runner.
struct WhisperEncoderGraphInput<'a> {
    execution: &'a WhisperGgmlExecutionMetadata,
    encoder_weights: &'a WhisperEncoderWeightBundle,
    plan: &'a WhisperEncoderGraphPlan,
    encoder_hidden_input_f32: &'a [f32],
    backend: GgmlCpuGraphBackend,
}

trait WhisperEncoderGraphRunner: Send + Sync {
    fn runner_id(&self) -> &'static str;
    fn run_encoder_graph(
        &self,
        input: WhisperEncoderGraphInput<'_>,
        session: &mut WhisperEncoderPersistentStaticSession,
    ) -> Result<WhisperEncoderGraphSeamResult, WhisperGgmlExecutorError>;
}

trait WhisperMelFeatureInputProvider: Send + Sync {
    fn provider_id(&self) -> &'static str;
    fn prepare_mel_feature_input(
        &self,
        execution: &WhisperGgmlExecutionMetadata,
        prepared_audio: &GgmlAsrPreparedAudioView,
    ) -> Result<WhisperMelFeatureInput, WhisperGgmlExecutorError>;
}

#[derive(Debug, Default, Clone, Copy)]
struct WhisperCpuEncoderPreludeComputeRunnerV0;

#[derive(Debug, Default, Clone, Copy)]
struct WhisperCpuEncoderGraphComputeRunnerV0;

#[derive(Debug, Default, Clone, Copy)]
struct WhisperMelFeatureInputProviderFrontendV0;

#[derive(Debug, Clone, PartialEq)]
struct WhisperDecoderStepLogits {
    logits: Vec<f32>,
    greedy_token_hint: Option<u32>,
    last_token_cross_attention_frame_probs: Option<Vec<f32>>,
    decoder_graph_run_ms: u128,
    logits_ms: u128,
    compute_evidence: Option<GgmlSelectionEvidenceRef>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WhisperGeneratedTokenAlignment {
    pub(crate) token_id: u32,
    pub(crate) frame_probs: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WhisperDecoderStepPlanCacheStatus {
    Hit,
    Miss,
}

impl WhisperDecoderStepPlanCacheStatus {
    fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Miss => "miss",
        }
    }
}

#[derive(Debug, Clone)]
struct WhisperDecoderStepPlanLookup {
    plan: Arc<WhisperDecoderGraphPlan>,
    plan_cache_status: WhisperDecoderStepPlanCacheStatus,
    plan_build_ms: u128,
}

impl WhisperEncoderPreludeRunner for WhisperCpuEncoderPreludeComputeRunnerV0 {
    fn runner_id(&self) -> &'static str {
        WHISPER_ENCODER_PRELUDE_RUNNER_ID
    }

    fn supports_owner_thread_cached_runtime(&self) -> bool {
        true
    }

    fn run_encoder_prelude(
        &self,
        _runtime_source: &GgmlRuntimeSource,
        encoder_weights: &WhisperEncoderWeightBundle,
        plan: &WhisperEncoderPreludePlan,
        mel_input: &WhisperMelFeatureInput,
        backend: GgmlCpuGraphBackend,
    ) -> Result<WhisperEncoderPreludeSeamResult, WhisperGgmlExecutorError> {
        if mel_input.shape.mel_bins != plan.input_shape.mel_bins
            || mel_input.shape.mel_frames != plan.input_shape.mel_frames
        {
            return Err(WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
                reason: format!(
                    "mel shape mismatch from source '{}': got ({}, {}), expected ({}, {})",
                    mel_input.source_label,
                    mel_input.shape.mel_frames,
                    mel_input.shape.mel_bins,
                    plan.input_shape.mel_frames,
                    plan.input_shape.mel_bins
                ),
            });
        }
        let expected_mel_values = plan.input_shape.mel_frames * plan.input_shape.mel_bins;
        if mel_input.values_f32.len() != expected_mel_values {
            return Err(WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
                reason: format!(
                    "mel value count mismatch from source '{}': got {}, expected {}",
                    mel_input.source_label,
                    mel_input.values_f32.len(),
                    expected_mel_values
                ),
            });
        }
        if plan.output_frames > plan.positional_embedding.max_positions {
            return Err(
                WhisperGgmlExecutorError::EncoderPreludePrimitiveUnsupported {
                    primitive: "encoder.positional_embedding.slice",
                    reason: format!(
                        "projected frames {} exceed positional capacity {}",
                        plan.output_frames, plan.positional_embedding.max_positions
                    ),
                },
            );
        }
        let mut runner = GgmlCpuGraphRunner::new(whisper_encoder_prelude_cpu_graph_config(backend))
            .map_err(
                |error| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                    reason: format!("could not initialize ggml cpu graph runner: {error}"),
                },
            )?;
        // Conv-stem weight bytes are constant per pack; resolve and encode them
        // up front so they can live in a WEIGHTS-usage arena (below) instead of
        // per-call graph-input leaves. ggml's scheduler only offloads a conv/
        // matmul when its weight `src` lives in a WEIGHTS buffer, so the two
        // conv_1d ops used to pin the prelude to the CPU even on a Metal backend.
        // Mel and the run-length positional slice stay genuine graph inputs.
        let encoder_tensor_index = build_encoder_tensor_index(encoder_weights);
        let conv1_weight =
            lookup_encoder_tensor_for_prelude(&encoder_tensor_index, &plan.conv1.weight_name)?;
        let conv1_bias =
            lookup_encoder_tensor_for_prelude(&encoder_tensor_index, &plan.conv1.bias_name)?;
        let conv2_weight =
            lookup_encoder_tensor_for_prelude(&encoder_tensor_index, &plan.conv2.weight_name)?;
        let conv2_bias =
            lookup_encoder_tensor_for_prelude(&encoder_tensor_index, &plan.conv2.bias_name)?;
        let positional_embedding = lookup_encoder_tensor_for_prelude(
            &encoder_tensor_index,
            &plan.positional_embedding.tensor_name,
        )?;

        let conv1_weight_bits = encode_prelude_conv_weight_f16_bits(conv1_weight, &plan.conv1)?;
        let conv1_bias_f32 = encoder_tensor_tail_f32_values(conv1_bias, plan.conv1.out_channels)
            .map_err(|reason| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed { reason })?;
        let conv2_weight_bits = encode_prelude_conv_weight_f16_bits(conv2_weight, &plan.conv2)?;
        let conv2_bias_f32 = encoder_tensor_tail_f32_values(conv2_bias, plan.conv2.out_channels)
            .map_err(|reason| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed { reason })?;
        let positional_f32 = slice_encoder_positional_embedding_for_prelude(
            positional_embedding,
            plan.output_frames,
            plan.output_hidden_size,
        )?;

        // Conv-stem weights resident in the arena's WEIGHTS-usage backend buffer
        // (mirrors the dolphin/cohere encoders). Allocate then upload once; the
        // uploaded bytes are identical to the previous per-call graph inputs, so
        // the prelude output is unchanged -- only the buffer each conv op reads
        // its weight from moves off the compute graph.
        let mut arena = runner
            .start_static_tensor_arena(GgmlCpuGraphConfig::metadata_context_bytes(4))
            .map_err(|error| map_graph_error("static_tensor_arena", error))?;
        let conv1_w_static = arena
            .new_tensor_3d_f16(
                plan.conv1.kernel_size,
                plan.conv1.in_channels,
                plan.conv1.out_channels,
                "conv1_w",
            )
            .map_err(|error| map_graph_error("ggml_new_tensor_3d_f16(conv1_w)", error))?;
        let conv1_b_static = arena
            .new_tensor_2d_f32(1, plan.conv1.out_channels, "conv1_b")
            .map_err(|error| map_graph_error("ggml_new_tensor_2d(conv1_b)", error))?;
        let conv2_w_static = arena
            .new_tensor_3d_f16(
                plan.conv2.kernel_size,
                plan.conv2.in_channels,
                plan.conv2.out_channels,
                "conv2_w",
            )
            .map_err(|error| map_graph_error("ggml_new_tensor_3d_f16(conv2_w)", error))?;
        let conv2_b_static = arena
            .new_tensor_2d_f32(1, plan.conv2.out_channels, "conv2_b")
            .map_err(|error| map_graph_error("ggml_new_tensor_2d(conv2_b)", error))?;
        arena
            .set_f16_bits_slice(conv1_w_static, conv1_weight_bits.as_ref(), "conv1_w")
            .map_err(
                |error| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                    reason: format!(
                        "could not upload conv1 weight '{}' into prelude arena: {error}",
                        plan.conv1.weight_name
                    ),
                },
            )?;
        arena
            .set_f32_slice(conv1_b_static, conv1_bias_f32.as_ref(), "conv1_b")
            .map_err(
                |error| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                    reason: format!(
                        "could not upload conv1 bias '{}' into prelude arena: {error}",
                        plan.conv1.bias_name
                    ),
                },
            )?;
        arena
            .set_f16_bits_slice(conv2_w_static, conv2_weight_bits.as_ref(), "conv2_w")
            .map_err(
                |error| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                    reason: format!(
                        "could not upload conv2 weight '{}' into prelude arena: {error}",
                        plan.conv2.weight_name
                    ),
                },
            )?;
        arena
            .set_f32_slice(conv2_b_static, conv2_bias_f32.as_ref(), "conv2_b")
            .map_err(
                |error| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                    reason: format!(
                        "could not upload conv2 bias '{}' into prelude arena: {error}",
                        plan.conv2.bias_name
                    ),
                },
            )?;

        let mut graph = runner.start_graph();

        let mel = graph
            .new_tensor_2d_f32(
                plan.input_shape.mel_frames,
                plan.input_shape.mel_bins,
                "mel",
            )
            .map_err(|error| map_graph_error("ggml_new_tensor_2d(mel)", error))?;
        let positional = graph
            .new_tensor_2d_f32(
                plan.output_hidden_size,
                plan.output_frames,
                "encoder_positional",
            )
            .map_err(|error| map_graph_error("ggml_new_tensor_2d(encoder_positional)", error))?;

        graph
            .set_input(mel)
            .map_err(|error| map_graph_error("ggml_set_input(mel)", error))?;
        graph
            .set_input(positional)
            .map_err(|error| map_graph_error("ggml_set_input(encoder_positional)", error))?;

        let conv1_w = arena.graph_tensor(conv1_w_static);
        let conv1_b = arena.graph_tensor(conv1_b_static);
        let conv2_w = arena.graph_tensor(conv2_w_static);
        let conv2_b = arena.graph_tensor(conv2_b_static);

        let conv1 = apply_conv_1d_bias_activation(
            &graph,
            conv1_w,
            mel,
            conv1_b,
            Conv1dParams {
                stride: plan.conv1.stride,
                padding: plan.conv1.padding,
                dilation: plan.conv1.dilation,
            },
            ConvActivation::Gelu,
            ConvBlockSteps {
                conv: "ggml_conv_1d(conv1)",
                bias: "ggml_add(conv1_bias)",
                activation: "ggml_gelu(conv1)",
            },
            map_graph_error,
        )?;

        let conv2 = apply_conv_1d_bias_activation(
            &graph,
            conv2_w,
            conv1,
            conv2_b,
            Conv1dParams {
                stride: plan.conv2.stride,
                padding: plan.conv2.padding,
                dilation: plan.conv2.dilation,
            },
            ConvActivation::Gelu,
            ConvBlockSteps {
                conv: "ggml_conv_1d(conv2)",
                bias: "ggml_add(conv2_bias)",
                activation: "ggml_gelu(conv2)",
            },
            map_graph_error,
        )?;
        let conv2 = graph
            .permute(conv2, 1, 0, 2, 3)
            .map_err(|error| map_graph_error("ggml_transpose(conv2)", error))?;
        let conv2 = graph
            .cont(conv2)
            .map_err(|error| map_graph_error("ggml_cont(conv2_transposed)", error))?;
        let prelude_output = graph
            .add(conv2, positional)
            .map_err(|error| map_graph_error("ggml_add(encoder_positional)", error))?;
        graph
            .set_output(prelude_output)
            .map_err(|error| map_graph_error("ggml_set_output(encoder_prelude)", error))?;

        // Only the genuine per-call inputs are uploaded into the compute graph;
        // the conv-stem weights already reside in the arena's WEIGHTS buffer.
        graph
            .set_f32_slice(mel, &mel_input.values_f32, "mel")
            .map_err(
                |error| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                    reason: format!("could not upload mel feature input: {error}"),
                },
            )?;
        graph
            .set_f32_slice(positional, positional_f32.as_ref(), "encoder_positional")
            .map_err(
                |error| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                    reason: format!(
                        "could not upload positional embedding '{}' for prelude compute: {error}",
                        plan.positional_embedding.tensor_name
                    ),
                },
            )?;

        if std::env::var_os("OPENASR_WHISPER_GGML_TRACE_PRELUDE").is_some() {
            let conv2_probe = graph
                .compute_output_f32(conv2, plan.output_frames * plan.output_hidden_size)
                .map_err(
                    |error| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                        reason: format!("encoder prelude conv2 probe compute failed: {error}"),
                    },
                )?;
            emit_tensor_probe_trace(
                "prelude_probe",
                "conv2_transposed",
                &conv2_probe,
                plan.output_frames,
                plan.output_hidden_size,
            );
        }

        let hidden_by_seq = graph
            .compute_output_f32(prelude_output, plan.output_frames * plan.output_hidden_size)
            .map_err(
                |error| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                    reason: format!("encoder prelude graph compute failed: {error}"),
                },
            )?;

        Ok(WhisperEncoderPreludeSeamResult::GraphExecuted {
            runner_id: self.runner_id(),
            output_frames: plan.output_frames,
            output_hidden_size: plan.output_hidden_size,
            output_hidden_f32: hidden_by_seq,
        })
    }
}

impl WhisperEncoderGraphRunner for WhisperCpuEncoderGraphComputeRunnerV0 {
    fn runner_id(&self) -> &'static str {
        "whisper-cpu-encoder-graph-ggml-v0"
    }

    fn run_encoder_graph(
        &self,
        input: WhisperEncoderGraphInput<'_>,
        session: &mut WhisperEncoderPersistentStaticSession,
    ) -> Result<WhisperEncoderGraphSeamResult, WhisperGgmlExecutorError> {
        let graph_config = whisper_encoder_graph_config(input.backend);
        run_encoder_graph_with_runner(
            self.runner_id(),
            graph_config,
            input.execution,
            input.encoder_weights,
            input.plan,
            input.encoder_hidden_input_f32,
            &mut session.runner,
            session.resident_weights.as_ref(),
        )
    }
}

fn run_encoder_graph_with_runner(
    runner_id: &'static str,
    graph_config: GgmlCpuGraphConfig,
    execution: &WhisperGgmlExecutionMetadata,
    encoder_weights: &WhisperEncoderWeightBundle,
    plan: &WhisperEncoderGraphPlan,
    encoder_hidden_input_f32: &[f32],
    runner: &mut GgmlCpuGraphRunner,
    resident_weights: Option<&WhisperEncoderResidentWeightCache>,
) -> Result<WhisperEncoderGraphSeamResult, WhisperGgmlExecutorError> {
    if execution.encoder_attention_heads == 0 {
        return Err(WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: "encoder_attention_heads must be > 0".to_string(),
        });
    }
    if !plan
        .output_hidden_size
        .is_multiple_of(execution.encoder_attention_heads)
    {
        return Err(WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!(
                "encoder hidden size {} is not divisible by attention heads {}",
                plan.output_hidden_size, execution.encoder_attention_heads
            ),
        });
    }
    let expected_hidden_values = plan.output_frames * plan.output_hidden_size;
    if encoder_hidden_input_f32.len() != expected_hidden_values {
        return Err(WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!(
                "encoder hidden input length mismatch: got {}, expected {}",
                encoder_hidden_input_f32.len(),
                expected_hidden_values
            ),
        });
    }
    if encoder_hidden_input_f32
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: "encoder hidden input contains non-finite values".to_string(),
        });
    }
    if encoder_weights.layers.len() != plan.layers.len() {
        return Err(WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!(
                "encoder weight layer count mismatch: weights={} plan={}",
                encoder_weights.layers.len(),
                plan.layers.len()
            ),
        });
    }

    let graph_build_start = Instant::now();
    let encoder_tensor_index = build_encoder_tensor_index(encoder_weights);
    let mut graph = runner.start_graph();
    let mut uploads: Vec<WhisperEncoderGraphUpload<'_>> = Vec::new();
    let hidden = graph
        .new_tensor_2d_f32(
            plan.output_hidden_size,
            plan.output_frames,
            "encoder_hidden_input",
        )
        .map_err(|error| map_encoder_graph_error("ggml_new_tensor_2d(hidden)", error))?;
    graph
        .set_input(hidden)
        .map_err(|error| map_encoder_graph_error("ggml_set_input(hidden)", error))?;
    uploads.push(WhisperEncoderGraphUpload::f32_borrowed(
        hidden,
        encoder_hidden_input_f32,
        "encoder_hidden_input",
    ));
    let trace_encoder_layer0 =
        std::env::var_os("OPENASR_WHISPER_GGML_TRACE_ENCODER_LAYER0").is_some();
    let mut probe_tensors: Vec<(&'static str, GgmlCpuTensor<'_>)> = Vec::new();

    let mut state = hidden;
    for layer_plan in &plan.layers {
        let layer_weights = encoder_weights
            .layers
            .get(layer_plan.layer_idx)
            .ok_or_else(|| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
                reason: format!(
                    "missing encoder materialized layer {}",
                    layer_plan.layer_idx
                ),
            })?;
        let attn_norm = apply_encoder_affine_layer_norm(
            &mut graph,
            &mut uploads,
            &encoder_tensor_index,
            resident_weights,
            state,
            WHISPER_ENCODER_LAYER_NORM_EPSILON,
            &layer_plan.self_attn_norm,
        )?;
        if trace_encoder_layer0 && layer_plan.layer_idx == 0 {
            probe_tensors.push(("layer0_attn_norm", attn_norm));
        }
        let mut q = apply_encoder_linear_projection(
            &mut graph,
            &mut uploads,
            &encoder_tensor_index,
            resident_weights,
            attn_norm,
            &layer_plan.self_attn_q,
        )?;
        q = add_encoder_bias_tensor(
            &mut graph,
            &mut uploads,
            resident_weights,
            q,
            &layer_weights.self_attn_q_bias,
            layer_plan.self_attn_q.output_dim,
            "encoder_self_attn_q_bias",
        )?;
        if trace_encoder_layer0 && layer_plan.layer_idx == 0 {
            probe_tensors.push(("layer0_q", q));
        }
        let k = apply_encoder_linear_projection(
            &mut graph,
            &mut uploads,
            &encoder_tensor_index,
            resident_weights,
            attn_norm,
            &layer_plan.self_attn_k,
        )?;
        let mut v = apply_encoder_linear_projection(
            &mut graph,
            &mut uploads,
            &encoder_tensor_index,
            resident_weights,
            attn_norm,
            &layer_plan.self_attn_v,
        )?;
        v = add_encoder_bias_tensor(
            &mut graph,
            &mut uploads,
            resident_weights,
            v,
            &layer_weights.self_attn_v_bias,
            layer_plan.self_attn_v.output_dim,
            "encoder_self_attn_v_bias",
        )?;

        let head_dim = plan.output_hidden_size / execution.encoder_attention_heads;
        let attention_scale = 1.0f32 / (head_dim as f32).sqrt();
        let use_flash_attention = whisper_encoder_flash_attention_enabled()
            && graph.supports_flash_attn_ext_head_dim(head_dim);
        let attn_context = if use_flash_attention {
            let use_strided_views = graph_config.backend.is_gpu_class();
            let q = reshape_encoder_projection_to_heads_for_flash(
                &mut graph,
                q,
                head_dim,
                plan.output_frames,
                execution.encoder_attention_heads,
                "attn_q_heads",
                use_strided_views,
            )?;
            let k = reshape_encoder_projection_to_heads_for_flash(
                &mut graph,
                k,
                head_dim,
                plan.output_frames,
                execution.encoder_attention_heads,
                "attn_k_heads",
                use_strided_views,
            )?;
            let v = reshape_encoder_projection_to_heads_for_flash(
                &mut graph,
                v,
                head_dim,
                plan.output_frames,
                execution.encoder_attention_heads,
                "attn_v_heads",
                use_strided_views,
            )?;
            let flash = graph
                .flash_attn_ext(q, k, v, None, attention_scale, 0.0, 0.0)
                .map_err(|error| map_encoder_graph_error("ggml_flash_attn_ext(attn)", error))?;
            graph
                .reshape_2d(flash, plan.output_hidden_size, plan.output_frames)
                .map_err(|error| {
                    map_encoder_graph_error("ggml_reshape_2d(attn_flash_merge)", error)
                })?
        } else {
            let attention_layout = AttentionHeadLayout {
                head_dim,
                attention_heads: execution.encoder_attention_heads,
                sequence_len: plan.output_frames,
            };
            let q = reshape_encoder_projection_to_heads(
                &mut graph,
                q,
                head_dim,
                plan.output_frames,
                execution.encoder_attention_heads,
                "attn_q_heads",
            )?;
            let k = reshape_encoder_projection_to_heads(
                &mut graph,
                k,
                head_dim,
                plan.output_frames,
                execution.encoder_attention_heads,
                "attn_k_heads",
            )?;
            let v = reshape_encoder_projection_to_heads(
                &mut graph,
                v,
                head_dim,
                plan.output_frames,
                execution.encoder_attention_heads,
                "attn_v_heads",
            )?;
            let attn_scores = graph
                .mul_mat(k, q)
                .map_err(|error| map_encoder_graph_error("ggml_mul_mat(attn_qk)", error))?;
            let attn_scores = graph
                .cont(attn_scores)
                .map_err(|error| map_encoder_graph_error("ggml_cont(attn_qk)", error))?;
            let attn_probs = graph
                .soft_max_ext(attn_scores, None, attention_scale, 0.0)
                .map_err(|error| {
                    map_encoder_graph_error("ggml_soft_max_ext(attn_qk_probs)", error)
                })?;
            attention_context_from_probs(
                &graph,
                v,
                attn_probs,
                attention_layout,
                AttentionValueMergeSteps {
                    value_permute: "ggml_permute(attn_v_t)",
                    value_cont: "ggml_cont(attn_v_t)",
                    context_mul: "ggml_mul_mat(attn_av)",
                    context_merge_permute: "ggml_permute(attn_merge)",
                    context_merge_cont: "ggml_cont(attn_merge)",
                    context_merge_reshape: "ggml_reshape_2d(attn_merge)",
                },
                map_encoder_graph_error,
            )?
        };

        let mut attn_out = apply_encoder_linear_projection(
            &mut graph,
            &mut uploads,
            &encoder_tensor_index,
            resident_weights,
            attn_context,
            &layer_plan.self_attn_out,
        )?;
        attn_out = add_encoder_bias_tensor(
            &mut graph,
            &mut uploads,
            resident_weights,
            attn_out,
            &layer_weights.self_attn_out_bias,
            layer_plan.self_attn_out.output_dim,
            "encoder_self_attn_out_bias",
        )?;
        state = graph
            .add(attn_out, state)
            .map_err(|error| map_encoder_graph_error("ggml_add(attn_residual)", error))?;

        let mlp_norm = apply_encoder_affine_layer_norm(
            &mut graph,
            &mut uploads,
            &encoder_tensor_index,
            resident_weights,
            state,
            WHISPER_ENCODER_LAYER_NORM_EPSILON,
            &layer_plan.mlp_norm,
        )?;
        let mut mlp_fc1 = apply_encoder_linear_projection(
            &mut graph,
            &mut uploads,
            &encoder_tensor_index,
            resident_weights,
            mlp_norm,
            &layer_plan.mlp_fc1,
        )?;
        mlp_fc1 = add_encoder_bias_tensor(
            &mut graph,
            &mut uploads,
            resident_weights,
            mlp_fc1,
            &layer_weights.fc1_bias,
            layer_plan.mlp_fc1.output_dim,
            "encoder_mlp_fc1_bias",
        )?;
        let mlp_fc1 = graph
            .gelu(mlp_fc1)
            .map_err(|error| map_encoder_graph_error("ggml_gelu(mlp_fc1)", error))?;
        let mut mlp_fc2 = apply_encoder_linear_projection(
            &mut graph,
            &mut uploads,
            &encoder_tensor_index,
            resident_weights,
            mlp_fc1,
            &layer_plan.mlp_fc2,
        )?;
        mlp_fc2 = add_encoder_bias_tensor(
            &mut graph,
            &mut uploads,
            resident_weights,
            mlp_fc2,
            &layer_weights.fc2_bias,
            layer_plan.mlp_fc2.output_dim,
            "encoder_mlp_fc2_bias",
        )?;
        state = graph
            .add(mlp_fc2, state)
            .map_err(|error| map_encoder_graph_error("ggml_add(mlp_residual)", error))?;
    }

    state = apply_encoder_affine_layer_norm(
        &mut graph,
        &mut uploads,
        &encoder_tensor_index,
        resident_weights,
        state,
        WHISPER_ENCODER_LAYER_NORM_EPSILON,
        &plan.final_norm,
    )?;

    graph
        .set_output(state)
        .map_err(|error| map_encoder_graph_error("ggml_set_output(state)", error))?;
    let graph_build_ms = graph_build_start.elapsed().as_millis();
    let buffer_alloc_start = Instant::now();
    graph
        .prepare_outputs_for_upload(&[state])
        .map_err(|error| map_encoder_graph_error("ggml_prepare_outputs_for_upload", error))?;
    let buffer_alloc_ms = buffer_alloc_start.elapsed().as_millis();
    let tensor_set_start = Instant::now();
    let upload_stats = upload_encoder_graph_inputs(&mut graph, uploads)?;
    let tensor_set_ms = tensor_set_start.elapsed().as_millis();
    let upload_ms = buffer_alloc_ms.saturating_add(tensor_set_ms);
    for (event, tensor) in probe_tensors {
        let probe = graph
            .compute_output_f32(tensor, plan.output_frames * plan.output_hidden_size)
            .map_err(
                |error| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
                    reason: format!("encoder graph probe '{event}' compute failed: {error}"),
                },
            )?;
        emit_tensor_probe_trace(
            "encoder_layer0_probe",
            event,
            &probe,
            plan.output_frames,
            plan.output_hidden_size,
        );
    }
    let compute_start = Instant::now();
    let hidden_by_seq = graph
        .compute_output_f32(state, plan.output_frames * plan.output_hidden_size)
        .map_err(
            |error| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
                reason: format!("encoder graph compute failed: {error}"),
            },
        )?;
    let compute_ms = compute_start.elapsed().as_millis();
    emit_encoder_graph_detail_trace(
        upload_stats.count,
        upload_stats.bytes,
        graph_build_ms,
        upload_ms,
        buffer_alloc_ms,
        tensor_set_ms,
        compute_ms,
        graph_build_start.elapsed().as_millis(),
    );

    Ok(WhisperEncoderGraphSeamResult::GraphExecuted {
        runner_id,
        layer_count: plan.layers.len(),
        output_frames: plan.output_frames,
        output_hidden_size: plan.output_hidden_size,
        output_hidden_f32: hidden_by_seq,
    })
}

fn reshape_encoder_projection_to_heads<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    projection: GgmlCpuTensor<'a>,
    head_dim: usize,
    sequence_len: usize,
    attention_heads: usize,
    label: &'static str,
) -> Result<GgmlCpuTensor<'a>, WhisperGgmlExecutorError> {
    reshape_projection_to_attention_heads(
        graph,
        projection,
        AttentionHeadLayout {
            head_dim,
            attention_heads,
            sequence_len,
        },
        STANDARD_HEAD_PERMUTE_AXES,
        true,
        AttentionReshapeSteps {
            reshape: "ggml_reshape_3d(attn_heads)",
            permute: "ggml_permute(attn_heads)",
            cont: label,
        },
        map_encoder_graph_error,
    )
}

fn reshape_encoder_projection_to_heads_for_flash<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    projection: GgmlCpuTensor<'a>,
    head_dim: usize,
    sequence_len: usize,
    attention_heads: usize,
    label: &'static str,
    use_strided_views: bool,
) -> Result<GgmlCpuTensor<'a>, WhisperGgmlExecutorError> {
    if use_strided_views {
        reshape_encoder_projection_to_heads_view(
            graph,
            projection,
            head_dim,
            sequence_len,
            attention_heads,
        )
    } else {
        reshape_encoder_projection_to_heads(
            graph,
            projection,
            head_dim,
            sequence_len,
            attention_heads,
            label,
        )
    }
}

fn reshape_encoder_projection_to_heads_view<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    projection: GgmlCpuTensor<'a>,
    head_dim: usize,
    sequence_len: usize,
    attention_heads: usize,
) -> Result<GgmlCpuTensor<'a>, WhisperGgmlExecutorError> {
    let reshaped = graph
        .reshape_3d(projection, head_dim, attention_heads, sequence_len)
        .map_err(|error| map_encoder_graph_error("ggml_reshape_3d(attn_heads)", error))?;
    graph
        .permute(reshaped, 0, 2, 1, 3)
        .map_err(|error| map_encoder_graph_error("ggml_permute(attn_heads)", error))
}

#[derive(Debug)]
enum WhisperEncoderGraphUploadPayload<'a> {
    F32Owned(Vec<f32>),
    F32Borrowed(&'a [f32]),
    F16Bits(HostF16Bits),
    Bytes(HostTensorBytes),
}

#[derive(Debug)]
struct WhisperEncoderGraphUpload<'a> {
    tensor: GgmlCpuTensor<'a>,
    label: &'static str,
    payload: WhisperEncoderGraphUploadPayload<'a>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WhisperEncoderGraphUploadStats {
    count: usize,
    bytes: usize,
}

struct WhisperEncoderResidentWeightCache {
    arena: GgmlStaticTensorArena,
    tensors_by_name: HashMap<String, GgmlStaticTensor>,
    // Zero-copy weights bound directly to the mmap'd runtime pack (no host copy,
    // no arena upload). Eligible quantized linears always use this path. Exact
    // CUDA/Vulkan direct runners may also bind source-F16 input-output linears;
    // converted F32 or transposed source layouts stay on the arena path.
    // `_loaded` owns the mmap + ggml context that `loaded_tensors_by_name` points
    // into and must outlive the graph.
    _loaded: Option<GgmlLoadedWeightContext>,
    loaded_tensors_by_name: HashMap<String, GgmlLoadedTensor>,
    upload_stats: WhisperEncoderGraphUploadStats,
}

#[derive(Debug)]
enum WhisperEncoderResidentWeightUpload<'a> {
    F32 {
        tensor: GgmlStaticTensor,
        values: Vec<f32>,
    },
    F16BitsBorrowed {
        tensor: GgmlStaticTensor,
        values: &'a [u16],
    },
    F16BitsOwned {
        tensor: GgmlStaticTensor,
        values: HostF16Bits,
    },
    QuantizedBytesBorrowed {
        tensor: GgmlStaticTensor,
        values: &'a [u8],
    },
}

impl<'a> WhisperEncoderGraphUpload<'a> {
    fn f32_owned(tensor: GgmlCpuTensor<'a>, values: Vec<f32>, label: &'static str) -> Self {
        Self {
            tensor,
            label,
            payload: WhisperEncoderGraphUploadPayload::F32Owned(values),
        }
    }

    fn f32_borrowed(tensor: GgmlCpuTensor<'a>, values: &'a [f32], label: &'static str) -> Self {
        Self {
            tensor,
            label,
            payload: WhisperEncoderGraphUploadPayload::F32Borrowed(values),
        }
    }

    fn f16_bits(tensor: GgmlCpuTensor<'a>, values: HostF16Bits, label: &'static str) -> Self {
        Self {
            tensor,
            label,
            payload: WhisperEncoderGraphUploadPayload::F16Bits(values),
        }
    }

    fn bytes(tensor: GgmlCpuTensor<'a>, values: HostTensorBytes, label: &'static str) -> Self {
        Self {
            tensor,
            label,
            payload: WhisperEncoderGraphUploadPayload::Bytes(values),
        }
    }
}

impl WhisperEncoderResidentWeightCache {
    fn graph_tensor<'a>(&self, tensor_name: &str) -> Option<GgmlCpuTensor<'a>> {
        if let Some(loaded) = self.loaded_tensors_by_name.get(tensor_name) {
            return Some(loaded.as_graph_tensor());
        }
        self.tensors_by_name
            .get(tensor_name)
            .map(|tensor| self.arena.graph_tensor(*tensor))
    }
}

fn build_encoder_tensor_index(
    encoder_weights: &WhisperEncoderWeightBundle,
) -> HashMap<&str, &WhisperMaterializedTensor> {
    let mut by_name = HashMap::with_capacity(encoder_weights.materialized_tensor_count());
    by_name.insert(
        encoder_weights.prelude.conv1_weight.tensor_name.as_str(),
        &encoder_weights.prelude.conv1_weight,
    );
    by_name.insert(
        encoder_weights.prelude.conv1_bias.tensor_name.as_str(),
        &encoder_weights.prelude.conv1_bias,
    );
    by_name.insert(
        encoder_weights.prelude.conv2_weight.tensor_name.as_str(),
        &encoder_weights.prelude.conv2_weight,
    );
    by_name.insert(
        encoder_weights.prelude.conv2_bias.tensor_name.as_str(),
        &encoder_weights.prelude.conv2_bias,
    );
    by_name.insert(
        encoder_weights
            .prelude
            .positional_embedding
            .tensor_name
            .as_str(),
        &encoder_weights.prelude.positional_embedding,
    );
    for layer in &encoder_weights.layers {
        by_name.insert(
            layer.self_attn_layer_norm_weight.tensor_name.as_str(),
            &layer.self_attn_layer_norm_weight,
        );
        by_name.insert(
            layer.self_attn_layer_norm_bias.tensor_name.as_str(),
            &layer.self_attn_layer_norm_bias,
        );
        by_name.insert(
            layer.self_attn_q_weight.tensor_name.as_str(),
            &layer.self_attn_q_weight,
        );
        by_name.insert(
            layer.self_attn_q_bias.tensor_name.as_str(),
            &layer.self_attn_q_bias,
        );
        by_name.insert(
            layer.self_attn_k_weight.tensor_name.as_str(),
            &layer.self_attn_k_weight,
        );
        by_name.insert(
            layer.self_attn_v_weight.tensor_name.as_str(),
            &layer.self_attn_v_weight,
        );
        by_name.insert(
            layer.self_attn_v_bias.tensor_name.as_str(),
            &layer.self_attn_v_bias,
        );
        by_name.insert(
            layer.self_attn_out_weight.tensor_name.as_str(),
            &layer.self_attn_out_weight,
        );
        by_name.insert(
            layer.self_attn_out_bias.tensor_name.as_str(),
            &layer.self_attn_out_bias,
        );
        by_name.insert(
            layer.mlp_norm_weight.tensor_name.as_str(),
            &layer.mlp_norm_weight,
        );
        by_name.insert(
            layer.mlp_norm_bias.tensor_name.as_str(),
            &layer.mlp_norm_bias,
        );
        by_name.insert(layer.fc1_weight.tensor_name.as_str(), &layer.fc1_weight);
        by_name.insert(layer.fc1_bias.tensor_name.as_str(), &layer.fc1_bias);
        by_name.insert(layer.fc2_weight.tensor_name.as_str(), &layer.fc2_weight);
        by_name.insert(layer.fc2_bias.tensor_name.as_str(), &layer.fc2_bias);
    }
    by_name.insert(
        encoder_weights.final_norm.weight.tensor_name.as_str(),
        &encoder_weights.final_norm.weight,
    );
    by_name.insert(
        encoder_weights.final_norm.bias.tensor_name.as_str(),
        &encoder_weights.final_norm.bias,
    );
    by_name
}

fn lookup_encoder_tensor_for_prelude<'a>(
    encoder_tensors: &'a HashMap<&str, &'a WhisperMaterializedTensor>,
    tensor_name: &str,
) -> Result<&'a WhisperMaterializedTensor, WhisperGgmlExecutorError> {
    encoder_tensors.get(tensor_name).copied().ok_or_else(|| {
        WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
            reason: format!(
                "prelude tensor '{}' is missing from materialized encoder weights",
                tensor_name
            ),
        }
    })
}

fn lookup_encoder_tensor_for_graph<'a>(
    encoder_tensors: &'a HashMap<&str, &'a WhisperMaterializedTensor>,
    tensor_name: &str,
) -> Result<&'a WhisperMaterializedTensor, WhisperGgmlExecutorError> {
    encoder_tensors.get(tensor_name).copied().ok_or_else(|| {
        WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!(
                "encoder graph tensor '{}' is missing from materialized encoder weights",
                tensor_name
            ),
        }
    })
}

fn lookup_encoder_tensor_for_resident<'weights>(
    encoder_tensors: &HashMap<&str, &'weights WhisperMaterializedTensor>,
    tensor_name: &str,
) -> Result<&'weights WhisperMaterializedTensor, WhisperGgmlExecutorError> {
    encoder_tensors.get(tensor_name).copied().ok_or_else(|| {
        WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!(
                "encoder graph tensor '{}' is missing from materialized encoder weights",
                tensor_name
            ),
        }
    })
}

fn encode_prelude_conv_weight_f16_bits<'a>(
    tensor: &'a WhisperMaterializedTensor,
    plan: &WhisperEncoderPreludeConv1dPlan,
) -> Result<Cow<'a, [u16]>, WhisperGgmlExecutorError> {
    let source_bits = match &tensor.payload {
        WhisperMaterializedTensorPayload::F16Bits(values) => Cow::Borrowed(&values[..]),
        WhisperMaterializedTensorPayload::F32(values) => values
            .iter()
            .map(|value| f32_to_f16_bits(*value))
            .collect::<Vec<_>>()
            .into(),
        WhisperMaterializedTensorPayload::Quantized { ggml_type, .. } => {
            return Err(WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                reason: format!(
                    "prelude tensor '{}' has quantized ggml type {ggml_type}, expected f16/f32",
                    tensor.tensor_name
                ),
            });
        }
    };
    if source_bits.len() != tensor.num_elements {
        return Err(WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
            reason: format!(
                "prelude tensor '{}' materialized {} values but metadata expects {}",
                tensor.tensor_name,
                source_bits.len(),
                tensor.num_elements
            ),
        });
    }

    let expected = plan
        .kernel_size
        .checked_mul(plan.in_channels)
        .and_then(|value| value.checked_mul(plan.out_channels))
        .ok_or_else(|| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
            reason: format!(
                "conv weight '{}' shape overflow for [{}x{}x{}]",
                tensor.tensor_name, plan.kernel_size, plan.in_channels, plan.out_channels
            ),
        })?;
    if source_bits.len() != expected {
        return Err(WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
            reason: format!(
                "conv weight '{}' has {} values but expected {} for [{}x{}x{}]",
                tensor.tensor_name,
                source_bits.len(),
                expected,
                plan.kernel_size,
                plan.in_channels,
                plan.out_channels
            ),
        });
    }

    match plan.layout {
        WhisperEncoderPreludeConv1dWeightLayout::KernelInOut => Ok(source_bits),
        WhisperEncoderPreludeConv1dWeightLayout::OutInKernel => {
            let mut reordered = vec![0_u16; source_bits.len()];
            let kernel = plan.kernel_size;
            let input = plan.in_channels;
            let output = plan.out_channels;
            for out_idx in 0..output {
                for in_idx in 0..input {
                    for kernel_idx in 0..kernel {
                        let src = kernel_idx + kernel * (in_idx + input * out_idx);
                        let dst = kernel_idx + kernel * (in_idx + input * out_idx);
                        reordered[dst] = source_bits[src];
                    }
                }
            }
            Ok(reordered.into())
        }
    }
}

fn slice_encoder_positional_embedding_for_prelude<'a>(
    tensor: &'a WhisperMaterializedTensor,
    output_frames: usize,
    output_hidden_size: usize,
) -> Result<Cow<'a, [f32]>, WhisperGgmlExecutorError> {
    let values = encoder_tensor_values_f32(tensor)
        .map_err(|reason| WhisperGgmlExecutorError::EncoderPreludeExecutionFailed { reason })?;
    if tensor.dims.len() != 2 {
        return Err(WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
            reason: format!(
                "positional tensor '{}' must be rank-2, got dims {:?}",
                tensor.tensor_name, tensor.dims
            ),
        });
    }
    let dim0 = usize::try_from(tensor.dims[0]).map_err(|_| {
        WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
            reason: format!(
                "positional tensor '{}' dim0 does not fit usize",
                tensor.tensor_name
            ),
        }
    })?;
    let dim1 = usize::try_from(tensor.dims[1]).map_err(|_| {
        WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
            reason: format!(
                "positional tensor '{}' dim1 does not fit usize",
                tensor.tensor_name
            ),
        }
    })?;
    if dim1 == output_hidden_size {
        if dim0 < output_frames {
            return Err(WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                reason: format!(
                    "positional tensor '{}' has {} positions but prelude requires {}",
                    tensor.tensor_name, dim0, output_frames
                ),
            });
        }
        if output_frames == dim0 {
            return Ok(values);
        }
        let row_len = output_hidden_size;
        return Ok(values[..output_frames * row_len].to_vec().into());
    }
    if dim0 == output_hidden_size {
        if dim1 < output_frames {
            return Err(WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
                reason: format!(
                    "positional tensor '{}' has {} positions but prelude requires {}",
                    tensor.tensor_name, dim1, output_frames
                ),
            });
        }
        if output_frames == dim1 {
            return Ok(values);
        }
        let row_len = output_hidden_size;
        return Ok(values[..output_frames * row_len].to_vec().into());
    }
    Err(WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
        reason: format!(
            "positional tensor '{}' dims {:?} do not match expected hidden_size={}",
            tensor.tensor_name, tensor.dims, output_hidden_size
        ),
    })
}

fn encoder_tensor_tail_f32_values<'a>(
    tensor: &'a WhisperMaterializedTensor,
    expected_len: usize,
) -> Result<Cow<'a, [f32]>, String> {
    let values = encoder_tensor_values_f32(tensor)?;
    if values.len() < expected_len {
        return Err(format!(
            "tensor '{}' has {} values but expected at least {}",
            tensor.tensor_name,
            values.len(),
            expected_len
        ));
    }
    let start = values.len() - expected_len;
    let tail = if start == 0 {
        values
    } else {
        Cow::Owned(values[start..].to_vec())
    };
    if tail.iter().any(|value| !value.is_finite()) {
        return Err(format!(
            "tensor '{}' contains non-finite values in required tail slice",
            tensor.tensor_name
        ));
    }
    Ok(tail)
}

fn encoder_tensor_values_f32<'a>(
    tensor: &'a WhisperMaterializedTensor,
) -> Result<Cow<'a, [f32]>, String> {
    let values = match &tensor.payload {
        WhisperMaterializedTensorPayload::F32(values) => Cow::Borrowed(values.as_slice()),
        WhisperMaterializedTensorPayload::F16Bits(values) => values
            .iter()
            .map(|bits| f16_bits_to_f32(*bits))
            .collect::<Vec<_>>()
            .into(),
        WhisperMaterializedTensorPayload::Quantized { ggml_type, .. } => {
            return Err(format!(
                "encoder tensor '{}' is quantized (ggml type {ggml_type}); f32 materialization is not available in this path",
                tensor.tensor_name
            ));
        }
    };
    if values.len() != tensor.num_elements {
        return Err(format!(
            "encoder tensor '{}' materialized {} values but metadata expects {}",
            tensor.tensor_name,
            values.len(),
            tensor.num_elements
        ));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(format!(
            "encoder tensor '{}' materialized non-finite values",
            tensor.tensor_name
        ));
    }
    Ok(values)
}

fn prepare_encoder_runtime_weight_payloads(
    weights: &mut WhisperEncoderWeightBundle,
) -> Result<(), WhisperGgmlExecutorError> {
    prepare_encoder_weight_tensor_f16(&mut weights.prelude.conv1_weight)?;
    prepare_encoder_weight_tensor_f16(&mut weights.prelude.conv2_weight)?;
    for layer in &mut weights.layers {
        prepare_encoder_layer_runtime_weight_payloads(layer)?;
    }
    Ok(())
}

fn prepare_encoder_layer_runtime_weight_payloads(
    layer: &mut super::ggml_encoder_weights::WhisperEncoderLayerWeightBundle,
) -> Result<(), WhisperGgmlExecutorError> {
    let hidden = layer.self_attn_q_bias.num_elements;
    let ffn = layer.fc1_bias.num_elements;
    prepare_encoder_linear_weight_tensor_input_output_f16(
        &mut layer.self_attn_q_weight,
        hidden,
        hidden,
    )?;
    prepare_encoder_linear_weight_tensor_input_output_f16(
        &mut layer.self_attn_k_weight,
        hidden,
        hidden,
    )?;
    prepare_encoder_linear_weight_tensor_input_output_f16(
        &mut layer.self_attn_v_weight,
        hidden,
        hidden,
    )?;
    prepare_encoder_linear_weight_tensor_input_output_f16(
        &mut layer.self_attn_out_weight,
        hidden,
        hidden,
    )?;
    prepare_encoder_linear_weight_tensor_input_output_f16(&mut layer.fc1_weight, hidden, ffn)?;
    prepare_encoder_linear_weight_tensor_input_output_f16(&mut layer.fc2_weight, ffn, hidden)?;
    Ok(())
}

fn prepare_decoder_runtime_weight_payloads(
    weights: &mut WhisperDecoderWeightBundle,
) -> Result<(), WhisperGgmlExecutorError> {
    prepare_decoder_weight_tensor_f16(&mut weights.token_embedding)?;
    if let Some(output_projection_weight) = weights.output_projection_weight.as_mut() {
        prepare_decoder_weight_tensor_f16(output_projection_weight)?;
    }
    for layer in &mut weights.layers {
        prepare_decoder_weight_tensor_f16(&mut layer.self_attn_q_weight)?;
        prepare_decoder_weight_tensor_f16(&mut layer.self_attn_k_weight)?;
        prepare_decoder_weight_tensor_f16(&mut layer.self_attn_v_weight)?;
        prepare_decoder_weight_tensor_f16(&mut layer.self_attn_out_weight)?;
        prepare_decoder_weight_tensor_f16(&mut layer.cross_attn_q_weight)?;
        prepare_decoder_weight_tensor_f16(&mut layer.cross_attn_k_weight)?;
        prepare_decoder_weight_tensor_f16(&mut layer.cross_attn_v_weight)?;
        prepare_decoder_weight_tensor_f16(&mut layer.cross_attn_out_weight)?;
        prepare_decoder_weight_tensor_f16(&mut layer.fc1_weight)?;
        prepare_decoder_weight_tensor_f16(&mut layer.fc2_weight)?;
    }
    Ok(())
}

fn prepare_encoder_weight_tensor_f16(
    tensor: &mut WhisperMaterializedTensor,
) -> Result<(), WhisperGgmlExecutorError> {
    let WhisperMaterializedTensorPayload::F32(values) = &tensor.payload else {
        return Ok(());
    };
    let mut prepared = Vec::with_capacity(values.len());
    for value in values.iter().copied() {
        if !value.is_finite() {
            return Err(WhisperGgmlExecutorError::TensorMaterializationFailed {
                reason: format!(
                    "encoder tensor '{}' contains non-finite values before f16 runtime preparation",
                    tensor.tensor_name
                ),
            });
        }
        prepared.push(f32_to_f16_bits(value));
    }
    tensor.payload = WhisperMaterializedTensorPayload::F16Bits(prepared.into());
    Ok(())
}

fn prepare_encoder_linear_weight_tensor_input_output_f16(
    tensor: &mut WhisperMaterializedTensor,
    expected_input_dim: usize,
    expected_output_dim: usize,
) -> Result<(), WhisperGgmlExecutorError> {
    if let WhisperMaterializedTensorPayload::Quantized { ggml_type, .. } = &tensor.payload {
        if tensor.dims.len() != 2 {
            return Err(WhisperGgmlExecutorError::TensorMaterializationFailed {
                reason: format!(
                    "encoder quantized linear tensor '{}' must be rank-2, got {:?}",
                    tensor.tensor_name, tensor.dims
                ),
            });
        }
        let dim0 = usize::try_from(tensor.dims[0]).map_err(|_| {
            WhisperGgmlExecutorError::TensorMaterializationFailed {
                reason: format!(
                    "encoder quantized linear tensor '{}' dimension 0 does not fit usize: {}",
                    tensor.tensor_name, tensor.dims[0]
                ),
            }
        })?;
        let dim1 = usize::try_from(tensor.dims[1]).map_err(|_| {
            WhisperGgmlExecutorError::TensorMaterializationFailed {
                reason: format!(
                    "encoder quantized linear tensor '{}' dimension 1 does not fit usize: {}",
                    tensor.tensor_name, tensor.dims[1]
                ),
            }
        })?;
        if dim0 != expected_input_dim || dim1 != expected_output_dim {
            return Err(WhisperGgmlExecutorError::TensorMaterializationFailed {
                reason: format!(
                    "encoder quantized linear tensor '{}' shape {:?} must be input-output [{}, {}] for ggml type {}",
                    tensor.tensor_name,
                    tensor.dims,
                    expected_input_dim,
                    expected_output_dim,
                    ggml_type
                ),
            });
        }
        return Ok(());
    }
    prepare_encoder_weight_tensor_f16(tensor)?;
    if tensor.dims.len() != 2 {
        return Err(WhisperGgmlExecutorError::TensorMaterializationFailed {
            reason: format!(
                "encoder linear tensor '{}' must be rank-2 before runtime layout preparation, got {:?}",
                tensor.tensor_name, tensor.dims
            ),
        });
    }
    let dim0 = usize::try_from(tensor.dims[0]).map_err(|_| {
        WhisperGgmlExecutorError::TensorMaterializationFailed {
            reason: format!(
                "encoder linear tensor '{}' dimension 0 does not fit usize: {}",
                tensor.tensor_name, tensor.dims[0]
            ),
        }
    })?;
    let dim1 = usize::try_from(tensor.dims[1]).map_err(|_| {
        WhisperGgmlExecutorError::TensorMaterializationFailed {
            reason: format!(
                "encoder linear tensor '{}' dimension 1 does not fit usize: {}",
                tensor.tensor_name, tensor.dims[1]
            ),
        }
    })?;
    let expected = expected_input_dim
        .checked_mul(expected_output_dim)
        .ok_or_else(|| WhisperGgmlExecutorError::TensorMaterializationFailed {
            reason: format!(
                "encoder linear tensor '{}' dimensions overflow: {}x{}",
                tensor.tensor_name, expected_output_dim, expected_input_dim
            ),
        })?;
    let source_layout = if dim0 == expected_input_dim && dim1 == expected_output_dim {
        WhisperEncoderLinearWeightLayout::InputOutput
    } else if dim0 == expected_output_dim && dim1 == expected_input_dim {
        WhisperEncoderLinearWeightLayout::OutputInput
    } else {
        return Err(WhisperGgmlExecutorError::TensorMaterializationFailed {
            reason: format!(
                "encoder linear tensor '{}' shape {:?} matches neither input-output [{}, {}] nor output-input [{}, {}]",
                tensor.tensor_name,
                tensor.dims,
                expected_input_dim,
                expected_output_dim,
                expected_output_dim,
                expected_input_dim
            ),
        });
    };
    let WhisperMaterializedTensorPayload::F16Bits(values) = &mut tensor.payload else {
        return Err(WhisperGgmlExecutorError::TensorMaterializationFailed {
            reason: format!(
                "encoder linear tensor '{}' was not prepared as f16",
                tensor.tensor_name
            ),
        });
    };
    if values.len() != expected {
        return Err(WhisperGgmlExecutorError::TensorMaterializationFailed {
            reason: format!(
                "encoder linear tensor '{}' has {} values but expected {}",
                tensor.tensor_name,
                values.len(),
                expected
            ),
        });
    }
    if source_layout == WhisperEncoderLinearWeightLayout::OutputInput {
        *values = transpose_linear_weight_output_input_to_input_output_u16(
            values,
            expected_input_dim,
            expected_output_dim,
        )?
        .into();
    }
    tensor.dims = vec![expected_input_dim as u64, expected_output_dim as u64];
    Ok(())
}

fn prepare_decoder_weight_tensor_f16(
    tensor: &mut WhisperMaterializedTensor,
) -> Result<(), WhisperGgmlExecutorError> {
    let WhisperMaterializedTensorPayload::F32(values) = &tensor.payload else {
        return Ok(());
    };
    let mut prepared = Vec::with_capacity(values.len());
    for value in values.iter().copied() {
        if !value.is_finite() {
            return Err(WhisperGgmlExecutorError::TensorMaterializationFailed {
                reason: format!(
                    "decoder tensor '{}' contains non-finite values before f16 runtime preparation",
                    tensor.tensor_name
                ),
            });
        }
        prepared.push(f32_to_f16_bits(value));
    }
    tensor.payload = WhisperMaterializedTensorPayload::F16Bits(prepared.into());
    Ok(())
}

fn upload_encoder_graph_inputs<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    uploads: Vec<WhisperEncoderGraphUpload<'a>>,
) -> Result<WhisperEncoderGraphUploadStats, WhisperGgmlExecutorError> {
    let mut stats = WhisperEncoderGraphUploadStats { count: 0, bytes: 0 };
    for upload in uploads {
        stats.count = stats.count.saturating_add(1);
        match upload.payload {
            WhisperEncoderGraphUploadPayload::F32Owned(values) => {
                stats.bytes = stats
                    .bytes
                    .saturating_add(values.len().saturating_mul(std::mem::size_of::<f32>()));
                graph
                    .set_f32_slice(upload.tensor, &values, upload.label)
                    .map_err(
                        |error| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
                            reason: format!("could not upload tensor '{}': {error}", upload.label),
                        },
                    )?
            }
            WhisperEncoderGraphUploadPayload::F32Borrowed(values) => {
                stats.bytes = stats
                    .bytes
                    .saturating_add(values.len().saturating_mul(std::mem::size_of::<f32>()));
                graph
                    .set_f32_slice(upload.tensor, values, upload.label)
                    .map_err(
                        |error| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
                            reason: format!("could not upload tensor '{}': {error}", upload.label),
                        },
                    )?
            }
            WhisperEncoderGraphUploadPayload::F16Bits(values) => {
                stats.bytes = stats
                    .bytes
                    .saturating_add(values.len().saturating_mul(std::mem::size_of::<u16>()));
                graph
                    .set_f16_bits_slice(upload.tensor, &values, upload.label)
                    .map_err(
                        |error| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
                            reason: format!("could not upload tensor '{}': {error}", upload.label),
                        },
                    )?
            }
            WhisperEncoderGraphUploadPayload::Bytes(values) => {
                stats.bytes = stats.bytes.saturating_add(values.len());
                graph
                    .set_bytes_slice(upload.tensor, &values, upload.label)
                    .map_err(
                        |error| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
                            reason: format!("could not upload tensor '{}': {error}", upload.label),
                        },
                    )?
            }
        }
    }
    Ok(stats)
}

fn build_encoder_resident_weight_cache<'weights>(
    runner: &GgmlCpuGraphRunner,
    source_tensors: &HashMap<&str, &'weights WhisperMaterializedTensor>,
    encoder_weights: &'weights WhisperEncoderWeightBundle,
    plan: &WhisperEncoderGraphPlan,
    runtime_preflight: &GgufRuntimeSourcePreflight,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
) -> Result<WhisperEncoderResidentWeightCache, WhisperGgmlExecutorError> {
    // Worst case: 15 resident handles per layer plus final norm weight/bias.
    // Eligible quantized linears bind zero-copy and use fewer handles, but the
    // topology upper bound keeps sizing independent of pack materialization.
    let arena_tensor_capacity = plan
        .layers
        .len()
        .checked_mul(15)
        .and_then(|count| count.checked_add(2))
        .ok_or_else(|| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: "encoder resident weight tensor count overflows usize".to_string(),
        })?;
    let mut arena = runner
        .start_static_tensor_arena(GgmlCpuGraphConfig::metadata_context_bytes(
            arena_tensor_capacity,
        ))
        .map_err(|error| map_encoder_graph_error("ggml_static_tensor_arena", error))?;
    // Bind large quantized linear weights zero-copy to the mmap'd pack (no host
    // copy, no arena upload). Falls back to the arena path when unavailable.
    let loaded_weights = Some(
        runner
            .load_gguf_weight_context_from_preflight(runtime_preflight)
            .map_err(
                |source| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
                    reason: format!("could not load encoder weight context: {source}"),
                },
            )?,
    );
    let mut tensors_by_name = HashMap::with_capacity(source_tensors.len());
    let mut loaded_tensors_by_name = HashMap::new();
    let mut uploads: Vec<WhisperEncoderResidentWeightUpload<'weights>> = Vec::new();

    for layer_plan in &plan.layers {
        let layer_weights = encoder_weights
            .layers
            .get(layer_plan.layer_idx)
            .ok_or_else(|| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
                reason: format!(
                    "missing encoder materialized layer {} for resident weights",
                    layer_plan.layer_idx
                ),
            })?;
        add_resident_encoder_norm(
            &arena,
            source_tensors,
            &mut tensors_by_name,
            &mut uploads,
            &layer_plan.self_attn_norm,
            "resident_self_attn_norm",
        )?;
        add_resident_encoder_linear(
            &arena,
            loaded_weights.as_ref(),
            loaded_f16_weight_mode,
            &mut loaded_tensors_by_name,
            source_tensors,
            &mut tensors_by_name,
            &mut uploads,
            &layer_plan.self_attn_q,
            "resident_self_attn_q",
        )?;
        add_resident_encoder_bias(
            &arena,
            &mut tensors_by_name,
            &mut uploads,
            &layer_weights.self_attn_q_bias,
            layer_plan.self_attn_q.output_dim,
            "resident_self_attn_q_bias",
        )?;
        add_resident_encoder_linear(
            &arena,
            loaded_weights.as_ref(),
            loaded_f16_weight_mode,
            &mut loaded_tensors_by_name,
            source_tensors,
            &mut tensors_by_name,
            &mut uploads,
            &layer_plan.self_attn_k,
            "resident_self_attn_k",
        )?;
        add_resident_encoder_linear(
            &arena,
            loaded_weights.as_ref(),
            loaded_f16_weight_mode,
            &mut loaded_tensors_by_name,
            source_tensors,
            &mut tensors_by_name,
            &mut uploads,
            &layer_plan.self_attn_v,
            "resident_self_attn_v",
        )?;
        add_resident_encoder_bias(
            &arena,
            &mut tensors_by_name,
            &mut uploads,
            &layer_weights.self_attn_v_bias,
            layer_plan.self_attn_v.output_dim,
            "resident_self_attn_v_bias",
        )?;
        add_resident_encoder_linear(
            &arena,
            loaded_weights.as_ref(),
            loaded_f16_weight_mode,
            &mut loaded_tensors_by_name,
            source_tensors,
            &mut tensors_by_name,
            &mut uploads,
            &layer_plan.self_attn_out,
            "resident_self_attn_out",
        )?;
        add_resident_encoder_bias(
            &arena,
            &mut tensors_by_name,
            &mut uploads,
            &layer_weights.self_attn_out_bias,
            layer_plan.self_attn_out.output_dim,
            "resident_self_attn_out_bias",
        )?;
        add_resident_encoder_norm(
            &arena,
            source_tensors,
            &mut tensors_by_name,
            &mut uploads,
            &layer_plan.mlp_norm,
            "resident_mlp_norm",
        )?;
        add_resident_encoder_linear(
            &arena,
            loaded_weights.as_ref(),
            loaded_f16_weight_mode,
            &mut loaded_tensors_by_name,
            source_tensors,
            &mut tensors_by_name,
            &mut uploads,
            &layer_plan.mlp_fc1,
            "resident_mlp_fc1",
        )?;
        add_resident_encoder_bias(
            &arena,
            &mut tensors_by_name,
            &mut uploads,
            &layer_weights.fc1_bias,
            layer_plan.mlp_fc1.output_dim,
            "resident_mlp_fc1_bias",
        )?;
        add_resident_encoder_linear(
            &arena,
            loaded_weights.as_ref(),
            loaded_f16_weight_mode,
            &mut loaded_tensors_by_name,
            source_tensors,
            &mut tensors_by_name,
            &mut uploads,
            &layer_plan.mlp_fc2,
            "resident_mlp_fc2",
        )?;
        add_resident_encoder_bias(
            &arena,
            &mut tensors_by_name,
            &mut uploads,
            &layer_weights.fc2_bias,
            layer_plan.mlp_fc2.output_dim,
            "resident_mlp_fc2_bias",
        )?;
    }
    add_resident_encoder_norm(
        &arena,
        source_tensors,
        &mut tensors_by_name,
        &mut uploads,
        &plan.final_norm,
        "resident_final_norm",
    )?;

    let mut stats = WhisperEncoderGraphUploadStats { count: 0, bytes: 0 };
    for upload in uploads {
        match upload {
            WhisperEncoderResidentWeightUpload::F32 { tensor, values } => {
                stats.count = stats.count.saturating_add(1);
                stats.bytes = stats
                    .bytes
                    .saturating_add(values.len().saturating_mul(std::mem::size_of::<f32>()));
                arena
                    .set_f32_slice(tensor, &values, "resident_encoder_weight")
                    .map_err(|error| map_encoder_graph_error("resident_encoder_weight", error))?;
            }
            WhisperEncoderResidentWeightUpload::F16BitsBorrowed { tensor, values } => {
                stats.count = stats.count.saturating_add(1);
                stats.bytes = stats
                    .bytes
                    .saturating_add(values.len().saturating_mul(std::mem::size_of::<u16>()));
                arena
                    .set_f16_bits_slice(tensor, values, "resident_encoder_weight")
                    .map_err(|error| map_encoder_graph_error("resident_encoder_weight", error))?;
            }
            WhisperEncoderResidentWeightUpload::F16BitsOwned { tensor, values } => {
                stats.count = stats.count.saturating_add(1);
                stats.bytes = stats
                    .bytes
                    .saturating_add(values.len().saturating_mul(std::mem::size_of::<u16>()));
                arena
                    .set_f16_bits_slice(tensor, &values, "resident_encoder_weight")
                    .map_err(|error| map_encoder_graph_error("resident_encoder_weight", error))?;
            }
            WhisperEncoderResidentWeightUpload::QuantizedBytesBorrowed { tensor, values } => {
                stats.count = stats.count.saturating_add(1);
                stats.bytes = stats.bytes.saturating_add(values.len());
                arena
                    .set_bytes_slice(tensor, values, "resident_encoder_weight")
                    .map_err(|error| map_encoder_graph_error("resident_encoder_weight", error))?;
            }
        }
    }

    Ok(WhisperEncoderResidentWeightCache {
        arena,
        tensors_by_name,
        _loaded: loaded_weights,
        loaded_tensors_by_name,
        upload_stats: stats,
    })
}

fn add_resident_encoder_norm<'weights>(
    arena: &GgmlStaticTensorArena,
    source_tensors: &HashMap<&str, &'weights WhisperMaterializedTensor>,
    tensors_by_name: &mut HashMap<String, GgmlStaticTensor>,
    uploads: &mut Vec<WhisperEncoderResidentWeightUpload<'weights>>,
    norm: &WhisperEncoderNormPlan,
    label: &'static str,
) -> Result<(), WhisperGgmlExecutorError> {
    let hidden = usize::try_from(*norm.weight.dims.last().ok_or_else(|| {
        WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!("norm tensor '{}' is missing dims", norm.weight.tensor_name),
        }
    })?)
    .map_err(|_| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
        reason: format!(
            "norm tensor '{}' hidden dimension does not fit usize",
            norm.weight.tensor_name
        ),
    })?;
    add_resident_encoder_f32_vector(
        arena,
        source_tensors,
        tensors_by_name,
        uploads,
        &norm.weight,
        hidden,
        label,
    )?;
    add_resident_encoder_f32_vector(
        arena,
        source_tensors,
        tensors_by_name,
        uploads,
        &norm.bias,
        hidden,
        label,
    )
}

fn add_resident_encoder_bias<'weights>(
    arena: &GgmlStaticTensorArena,
    tensors_by_name: &mut HashMap<String, GgmlStaticTensor>,
    uploads: &mut Vec<WhisperEncoderResidentWeightUpload<'weights>>,
    tensor: &'weights WhisperMaterializedTensor,
    expected_len: usize,
    label: &'static str,
) -> Result<(), WhisperGgmlExecutorError> {
    add_resident_encoder_materialized_f32_vector(
        arena,
        tensors_by_name,
        uploads,
        tensor,
        expected_len,
        label,
    )
}

fn add_resident_encoder_f32_vector<'weights>(
    arena: &GgmlStaticTensorArena,
    source_tensors: &HashMap<&str, &'weights WhisperMaterializedTensor>,
    tensors_by_name: &mut HashMap<String, GgmlStaticTensor>,
    uploads: &mut Vec<WhisperEncoderResidentWeightUpload<'weights>>,
    tensor_ref: &WhisperEncoderGraphTensorRef,
    expected_len: usize,
    label: &'static str,
) -> Result<(), WhisperGgmlExecutorError> {
    let tensor = lookup_encoder_tensor_for_resident(source_tensors, &tensor_ref.tensor_name)?;
    add_resident_encoder_materialized_f32_vector(
        arena,
        tensors_by_name,
        uploads,
        tensor,
        expected_len,
        label,
    )
}

fn add_resident_encoder_materialized_f32_vector<'weights>(
    arena: &GgmlStaticTensorArena,
    tensors_by_name: &mut HashMap<String, GgmlStaticTensor>,
    uploads: &mut Vec<WhisperEncoderResidentWeightUpload<'weights>>,
    tensor: &'weights WhisperMaterializedTensor,
    expected_len: usize,
    label: &'static str,
) -> Result<(), WhisperGgmlExecutorError> {
    if tensors_by_name.contains_key(&tensor.tensor_name) {
        return Ok(());
    }
    let values = encoder_tensor_tail_f32_values(tensor, expected_len)
        .map_err(|reason| WhisperGgmlExecutorError::EncoderGraphExecutionFailed { reason })?;
    let static_tensor = arena
        .new_tensor_1d_f32(expected_len, label)
        .map_err(|error| map_encoder_graph_error("ggml_new_static_tensor_1d(f32)", error))?;
    tensors_by_name.insert(tensor.tensor_name.clone(), static_tensor);
    uploads.push(WhisperEncoderResidentWeightUpload::F32 {
        tensor: static_tensor,
        values: values.into_owned(),
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn add_resident_encoder_linear<'weights>(
    arena: &GgmlStaticTensorArena,
    loaded_weights: Option<&GgmlLoadedWeightContext>,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
    loaded_tensors_by_name: &mut HashMap<String, GgmlLoadedTensor>,
    source_tensors: &HashMap<&str, &'weights WhisperMaterializedTensor>,
    tensors_by_name: &mut HashMap<String, GgmlStaticTensor>,
    uploads: &mut Vec<WhisperEncoderResidentWeightUpload<'weights>>,
    projection: &WhisperEncoderLinearProjectionPlan,
    label: &'static str,
) -> Result<(), WhisperGgmlExecutorError> {
    if tensors_by_name.contains_key(&projection.weight.tensor_name)
        || loaded_tensors_by_name.contains_key(&projection.weight.tensor_name)
    {
        return Ok(());
    }
    let tensor =
        lookup_encoder_tensor_for_resident(source_tensors, &projection.weight.tensor_name)?;
    let expected_len = projection
        .input_dim
        .checked_mul(projection.output_dim)
        .ok_or_else(|| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!(
                "linear projection '{}' dimensions overflow: {}x{}",
                projection.weight.tensor_name, projection.input_dim, projection.output_dim
            ),
        })?;
    if tensor.num_elements != expected_len {
        return Err(WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!(
                "linear projection '{}' has {} values but expected {}",
                projection.weight.tensor_name, tensor.num_elements, expected_len
            ),
        });
    }
    // Zero-copy bind only when the pack bytes are exactly the execution bytes.
    // Quantized input-output linears already satisfy this contract. F16 is
    // additionally allowed on qualified routes when the immutable
    // source metadata proves that runtime preparation neither converted F32 nor
    // transposed an output-input tensor.
    let is_input_output = projection.weight_layout == WhisperEncoderLinearWeightLayout::InputOutput;
    let loaded_bytes_are_execution_bytes = is_input_output
        && (matches!(
            &tensor.payload,
            WhisperMaterializedTensorPayload::Quantized { .. }
        ) || loaded_f16_weight_mode == WhisperLoadedF16WeightMode::LoadedView
            && tensor.source_is_f16_input_output(projection.input_dim, projection.output_dim));
    if loaded_bytes_are_execution_bytes
        && let Some(loaded) =
            loaded_weights.and_then(|ctx| ctx.tensor(&projection.weight.tensor_name))
    {
        loaded_tensors_by_name.insert(projection.weight.tensor_name.clone(), loaded);
        return Ok(());
    }
    let static_tensor = match &tensor.payload {
        WhisperMaterializedTensorPayload::Quantized { ggml_type, .. } => arena
            .new_matmul_weight_2d_typed(
                projection.input_dim,
                projection.output_dim,
                *ggml_type,
                label,
            )
            .map_err(|error| {
                map_encoder_graph_error("ggml_new_static_tensor_2d(quantized)", error)
            })?,
        _ => arena
            .new_tensor_2d_f16(projection.input_dim, projection.output_dim, label)
            .map_err(|error| map_encoder_graph_error("ggml_new_static_tensor_2d(f16)", error))?,
    };
    tensors_by_name.insert(projection.weight.tensor_name.clone(), static_tensor);
    match &tensor.payload {
        WhisperMaterializedTensorPayload::Quantized {
            ggml_type: _,
            bytes,
        } => {
            if projection.weight_layout != WhisperEncoderLinearWeightLayout::InputOutput {
                return Err(WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
                    reason: format!(
                        "quantized linear projection '{}' requires input-output layout",
                        projection.weight.tensor_name
                    ),
                });
            }
            uploads.push(WhisperEncoderResidentWeightUpload::QuantizedBytesBorrowed {
                tensor: static_tensor,
                values: bytes,
            });
        }
        WhisperMaterializedTensorPayload::F16Bits(values)
            if projection.weight_layout == WhisperEncoderLinearWeightLayout::InputOutput =>
        {
            uploads.push(WhisperEncoderResidentWeightUpload::F16BitsBorrowed {
                tensor: static_tensor,
                values,
            });
        }
        _ => {
            let mut values = encoder_tensor_values_f16_bits_lossy(tensor).map_err(|reason| {
                WhisperGgmlExecutorError::EncoderGraphExecutionFailed { reason }
            })?;
            if projection.weight_layout == WhisperEncoderLinearWeightLayout::OutputInput {
                values = transpose_linear_weight_output_input_to_input_output_u16(
                    &values,
                    projection.input_dim,
                    projection.output_dim,
                )?
                .into();
            }
            uploads.push(WhisperEncoderResidentWeightUpload::F16BitsOwned {
                tensor: static_tensor,
                values,
            });
        }
    }
    Ok(())
}

fn emit_encoder_graph_detail_trace(
    upload_count: usize,
    upload_bytes: usize,
    graph_build_ms: u128,
    upload_ms: u128,
    buffer_alloc_ms: u128,
    tensor_set_ms: u128,
    compute_ms: u128,
    total_ms: u128,
) {
    if std::env::var_os(OPENASR_WHISPER_GGML_TRACE_ENV).is_none() {
        return;
    }
    eprintln!(
        "openasr_whisper_ggml_trace stage=encoder_graph event=detail status=ok upload_count={upload_count} upload_bytes={upload_bytes} graph_build_ms={graph_build_ms} upload_ms={upload_ms} buffer_alloc_ms={buffer_alloc_ms} tensor_set_ms={tensor_set_ms} compute_ms={compute_ms} total_ms={total_ms}"
    );
}

fn emit_encoder_resident_weight_trace(upload_count: usize, upload_bytes: usize, total_ms: u128) {
    if std::env::var_os(OPENASR_WHISPER_GGML_TRACE_ENV).is_none() {
        return;
    }
    eprintln!(
        "openasr_whisper_ggml_trace stage=encoder_resident_weights event=detail status=ok upload_count={upload_count} upload_bytes={upload_bytes} total_ms={total_ms}"
    );
}

fn emit_encoder_resident_weight_cache_reuse_trace() {
    if std::env::var_os(OPENASR_WHISPER_GGML_TRACE_ENV).is_none() {
        return;
    }
    eprintln!(
        "openasr_whisper_ggml_trace stage=encoder_resident_weights event=detail status=reused upload_count=0 upload_bytes=0 total_ms=0"
    );
}

fn whisper_encoder_resident_weights_enabled() -> bool {
    // Keep the opt-out as a correctness/perf escape hatch while resident
    // encoder weights are the default fast path.
    !matches!(
        std::env::var("OPENASR_WHISPER_GGML_RESIDENT_ENCODER_WEIGHTS")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("0") | Some("false") | Some("FALSE") | Some("no") | Some("off")
    )
}

fn apply_encoder_affine_layer_norm<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    uploads: &mut Vec<WhisperEncoderGraphUpload<'a>>,
    encoder_tensors: &HashMap<&str, &WhisperMaterializedTensor>,
    resident_weights: Option<&WhisperEncoderResidentWeightCache>,
    input_tensor: GgmlCpuTensor<'a>,
    layer_norm_epsilon: f32,
    norm: &WhisperEncoderNormPlan,
) -> Result<GgmlCpuTensor<'a>, WhisperGgmlExecutorError> {
    let hidden = usize::try_from(*norm.weight.dims.last().ok_or_else(|| {
        WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!("norm tensor '{}' is missing dims", norm.weight.tensor_name),
        }
    })?)
    .map_err(|_| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
        reason: format!(
            "norm tensor '{}' hidden dimension does not fit usize",
            norm.weight.tensor_name
        ),
    })?;
    let weight_tensor = if let Some(tensor) =
        resident_weights.and_then(|resident| resident.graph_tensor(&norm.weight.tensor_name))
    {
        tensor
    } else {
        let weight = lookup_encoder_tensor_for_graph(encoder_tensors, &norm.weight.tensor_name)?;
        let weight_f32 = encoder_tensor_tail_f32_values(weight, hidden)
            .map_err(|reason| WhisperGgmlExecutorError::EncoderGraphExecutionFailed { reason })?;
        let weight_tensor = graph
            .new_tensor_1d_f32(hidden, "encoder_norm_weight")
            .map_err(|error| map_encoder_graph_error("ggml_new_tensor_1d(norm_weight)", error))?;
        graph
            .set_input(weight_tensor)
            .map_err(|error| map_encoder_graph_error("ggml_set_input(norm_weight)", error))?;
        uploads.push(WhisperEncoderGraphUpload::f32_owned(
            weight_tensor,
            weight_f32.into_owned(),
            "encoder_norm_weight",
        ));
        weight_tensor
    };

    let bias_tensor = if let Some(tensor) =
        resident_weights.and_then(|resident| resident.graph_tensor(&norm.bias.tensor_name))
    {
        tensor
    } else {
        let bias = lookup_encoder_tensor_for_graph(encoder_tensors, &norm.bias.tensor_name)?;
        let bias_f32 = encoder_tensor_tail_f32_values(bias, hidden)
            .map_err(|reason| WhisperGgmlExecutorError::EncoderGraphExecutionFailed { reason })?;
        let bias_tensor = graph
            .new_tensor_1d_f32(hidden, "encoder_norm_bias")
            .map_err(|error| map_encoder_graph_error("ggml_new_tensor_1d(norm_bias)", error))?;
        graph
            .set_input(bias_tensor)
            .map_err(|error| map_encoder_graph_error("ggml_set_input(norm_bias)", error))?;
        uploads.push(WhisperEncoderGraphUpload::f32_owned(
            bias_tensor,
            bias_f32.into_owned(),
            "encoder_norm_bias",
        ));
        bias_tensor
    };
    apply_affine_layer_norm(
        graph,
        input_tensor,
        layer_norm_epsilon,
        weight_tensor,
        bias_tensor,
        AffineLayerNormSteps {
            norm: "ggml_norm(layer_norm)",
            scale: "ggml_mul(norm_weight)",
            bias: "ggml_add(norm_bias)",
        },
        map_encoder_graph_error,
    )
}

fn apply_encoder_linear_projection<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    uploads: &mut Vec<WhisperEncoderGraphUpload<'a>>,
    encoder_tensors: &HashMap<&str, &WhisperMaterializedTensor>,
    resident_weights: Option<&WhisperEncoderResidentWeightCache>,
    input_tensor: GgmlCpuTensor<'a>,
    projection: &WhisperEncoderLinearProjectionPlan,
) -> Result<GgmlCpuTensor<'a>, WhisperGgmlExecutorError> {
    if let Some(weight_tensor) =
        resident_weights.and_then(|resident| resident.graph_tensor(&projection.weight.tensor_name))
    {
        return graph
            .mul_mat(weight_tensor, input_tensor)
            .map_err(|error| map_encoder_graph_error("ggml_mul_mat(linear)", error));
    }
    let weight = lookup_encoder_tensor_for_graph(encoder_tensors, &projection.weight.tensor_name)?;
    if let WhisperMaterializedTensorPayload::Quantized { ggml_type, bytes } = &weight.payload {
        if projection.weight_layout != WhisperEncoderLinearWeightLayout::InputOutput {
            return Err(WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
                reason: format!(
                    "quantized linear projection '{}' requires input-output layout",
                    projection.weight.tensor_name
                ),
            });
        }
        let weight_tensor = graph
            .new_matmul_weight_2d_typed(
                projection.input_dim,
                projection.output_dim,
                *ggml_type,
                "encoder_linear_weight",
            )
            .map_err(|error| {
                map_encoder_graph_error("ggml_new_tensor_2d(linear_weight_quant)", error)
            })?;
        graph.set_input(weight_tensor).map_err(|error| {
            map_encoder_graph_error("ggml_set_input(linear_weight_quant)", error)
        })?;
        uploads.push(WhisperEncoderGraphUpload::bytes(
            weight_tensor,
            bytes.clone(),
            "encoder_linear_weight_quant",
        ));
        return graph
            .mul_mat(weight_tensor, input_tensor)
            .map_err(|error| map_encoder_graph_error("ggml_mul_mat(linear)", error));
    }
    let mut weight_f16_bits = encoder_tensor_values_f16_bits_lossy(weight)
        .map_err(|reason| WhisperGgmlExecutorError::EncoderGraphExecutionFailed { reason })?;
    let expected_len = projection
        .input_dim
        .checked_mul(projection.output_dim)
        .ok_or_else(|| WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!(
                "linear projection '{}' dimensions overflow: {}x{}",
                projection.weight.tensor_name, projection.input_dim, projection.output_dim
            ),
        })?;
    if weight_f16_bits.len() != expected_len {
        return Err(WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!(
                "linear projection '{}' has {} values but expected {}",
                projection.weight.tensor_name,
                weight_f16_bits.len(),
                expected_len
            ),
        });
    }
    if projection.weight_layout == WhisperEncoderLinearWeightLayout::OutputInput {
        weight_f16_bits = transpose_linear_weight_output_input_to_input_output_u16(
            &weight_f16_bits,
            projection.input_dim,
            projection.output_dim,
        )?
        .into();
    }
    let weight_tensor = graph
        .new_tensor_2d_f16(
            projection.input_dim,
            projection.output_dim,
            "encoder_linear_weight",
        )
        .map_err(|error| map_encoder_graph_error("ggml_new_tensor_2d(linear_weight)", error))?;
    graph
        .set_input(weight_tensor)
        .map_err(|error| map_encoder_graph_error("ggml_set_input(linear_weight)", error))?;
    uploads.push(WhisperEncoderGraphUpload::f16_bits(
        weight_tensor,
        weight_f16_bits,
        "encoder_linear_weight",
    ));
    graph
        .mul_mat(weight_tensor, input_tensor)
        .map_err(|error| map_encoder_graph_error("ggml_mul_mat(linear)", error))
}

fn add_encoder_bias_tensor<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    uploads: &mut Vec<WhisperEncoderGraphUpload<'a>>,
    resident_weights: Option<&WhisperEncoderResidentWeightCache>,
    input_tensor: GgmlCpuTensor<'a>,
    bias_tensor: &WhisperMaterializedTensor,
    expected_len: usize,
    label: &'static str,
) -> Result<GgmlCpuTensor<'a>, WhisperGgmlExecutorError> {
    if let Some(bias) =
        resident_weights.and_then(|resident| resident.graph_tensor(&bias_tensor.tensor_name))
    {
        return graph
            .add(input_tensor, bias)
            .map_err(|error| map_encoder_graph_error("ggml_add(linear_bias)", error));
    }
    let bias_f32 = encoder_tensor_tail_f32_values(bias_tensor, expected_len)
        .map_err(|reason| WhisperGgmlExecutorError::EncoderGraphExecutionFailed { reason })?;
    let bias = graph
        .new_tensor_1d_f32(expected_len, label)
        .map_err(|error| map_encoder_graph_error("ggml_new_tensor_1d(linear_bias)", error))?;
    graph
        .set_input(bias)
        .map_err(|error| map_encoder_graph_error("ggml_set_input(linear_bias)", error))?;
    uploads.push(WhisperEncoderGraphUpload::f32_owned(
        bias,
        bias_f32.into_owned(),
        label,
    ));
    graph
        .add(input_tensor, bias)
        .map_err(|error| map_encoder_graph_error("ggml_add(linear_bias)", error))
}

fn encoder_tensor_values_f16_bits_lossy(
    tensor: &WhisperMaterializedTensor,
) -> Result<HostF16Bits, String> {
    let values = match &tensor.payload {
        WhisperMaterializedTensorPayload::F16Bits(values) => values.clone(),
        WhisperMaterializedTensorPayload::F32(values) => {
            if values.iter().any(|value| !value.is_finite()) {
                return Err(format!(
                    "encoder tensor '{}' materialized non-finite values",
                    tensor.tensor_name
                ));
            }
            values
                .iter()
                .map(|value| f32_to_f16_bits(*value))
                .collect::<Vec<_>>()
                .into()
        }
        WhisperMaterializedTensorPayload::Quantized { ggml_type, .. } => {
            return Err(format!(
                "encoder tensor '{}' is quantized (ggml type {ggml_type}); f16 lossy conversion path is disabled",
                tensor.tensor_name
            ));
        }
    };
    if values.len() != tensor.num_elements {
        return Err(format!(
            "encoder tensor '{}' materialized {} values but metadata expects {}",
            tensor.tensor_name,
            values.len(),
            tensor.num_elements
        ));
    }
    Ok(values)
}

fn transpose_linear_weight_output_input_to_input_output_u16(
    source: &[u16],
    input_dim: usize,
    output_dim: usize,
) -> Result<Vec<u16>, WhisperGgmlExecutorError> {
    if source.len() != input_dim * output_dim {
        return Err(WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!(
                "cannot transpose linear weight with {} values for {}x{}",
                source.len(),
                output_dim,
                input_dim
            ),
        });
    }
    let mut transposed = vec![0_u16; source.len()];
    for out_idx in 0..output_dim {
        for in_idx in 0..input_dim {
            let src = in_idx + out_idx * input_dim;
            let dst = in_idx + out_idx * input_dim;
            transposed[dst] = source[src];
        }
    }
    Ok(transposed)
}

fn transpose_sequence_hidden_to_hidden_sequence(
    input: &[f32],
    frames: usize,
    hidden: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; input.len()];
    for frame_idx in 0..frames {
        for hidden_idx in 0..hidden {
            let src = frame_idx * hidden + hidden_idx;
            let dst = hidden_idx * frames + frame_idx;
            output[dst] = input[src];
        }
    }
    output
}

impl WhisperMelFeatureInputProvider for WhisperMelFeatureInputProviderFrontendV0 {
    fn provider_id(&self) -> &'static str {
        "whisper-mel-feature-input-frontend-v0"
    }

    fn prepare_mel_feature_input(
        &self,
        execution: &WhisperGgmlExecutionMetadata,
        prepared_audio: &GgmlAsrPreparedAudioView,
    ) -> Result<WhisperMelFeatureInput, WhisperGgmlExecutorError> {
        if prepared_audio.sample_rate_hz != WHISPER_SAMPLE_RATE_HZ {
            return Err(WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
                reason: format!(
                    "sample_rate_hz={} (expected {WHISPER_SAMPLE_RATE_HZ})",
                    prepared_audio.sample_rate_hz
                ),
            });
        }
        if prepared_audio.channels != WHISPER_CHANNELS {
            return Err(WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
                reason: format!(
                    "channels={} (expected {WHISPER_CHANNELS})",
                    prepared_audio.channels
                ),
            });
        }
        if prepared_audio.samples_f32.is_empty() {
            return Err(WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
                reason: "samples_f32 is empty".to_string(),
            });
        }
        if prepared_audio
            .samples_f32
            .iter()
            .any(|sample| !sample.is_finite())
        {
            return Err(WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
                reason: "samples_f32 contains non-finite values".to_string(),
            });
        }
        let target_frames = execution
            .encoder_context_length
            .checked_mul(2)
            .ok_or_else(
                || WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
                    reason: format!(
                        "encoder_context_length={} overflows target mel frame inference",
                        execution.encoder_context_length
                    ),
                },
            )?;
        let mel = whisper_mel_features_from_prepared_audio_v0(
            prepared_audio,
            execution.encoder_mels_count,
            target_frames,
        )
        .map_err(|error| WhisperGgmlExecutorError::MelFeatureExtractionFailed {
            reason: format!(
                "source='wav-mono-f32-16khz' provider='{}' sample_count={} mels={} target_frames={} frontend_error={error}",
                self.provider_id(),
                prepared_audio.samples_f32.len(),
                execution.encoder_mels_count,
                target_frames
            ),
        })?;
        if mel.n_mels != execution.encoder_mels_count {
            return Err(WhisperGgmlExecutorError::MelFeatureExtractionFailed {
                reason: format!(
                    "source='wav-mono-f32-16khz' provider='{}' returned n_mels={} but metadata requires {}",
                    self.provider_id(),
                    mel.n_mels,
                    execution.encoder_mels_count
                ),
            });
        }
        if mel.n_frames != target_frames {
            return Err(WhisperGgmlExecutorError::MelFeatureExtractionFailed {
                reason: format!(
                    "source='wav-mono-f32-16khz' provider='{}' returned n_frames={} but expected {}",
                    self.provider_id(),
                    mel.n_frames,
                    target_frames
                ),
            });
        }

        Ok(WhisperMelFeatureInput {
            source_label: self.provider_id(),
            shape: WhisperMelFeatureInputShape {
                mel_bins: mel.n_mels,
                mel_frames: mel.n_frames,
            },
            values_f32: mel.data,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_whisper_decoder_step_ggml_v0(
    execution: &WhisperGgmlExecutionMetadata,
    decoder_weights: &WhisperDecoderWeightSeam,
    plan: &WhisperDecoderGraphPlan,
    graph_input: &WhisperDecoderGraphExecutionInput,
    graph_config: WhisperDecoderGraphExecutionConfig,
    graph_runner: &mut GgmlCpuGraphRunner,
    persistent_weights: Option<&WhisperDecoderPersistentWeightCache>,
    self_kv_state: Option<&WhisperDecoderSelfKvCacheState>,
    tensor_cache: &mut WhisperDecoderExecutionTensorCache,
    decode_input: &WhisperDecoderStepSeamInput,
) -> Result<WhisperDecoderStepLogits, WhisperGgmlExecutorError> {
    let token_count = graph_input.decoder_prefix_tokens.len();
    if token_count == 0 {
        return Err(WhisperGgmlExecutorError::DecoderGraphUnsupported {
            reason: "decoder prefix token_count must be > 0".to_string(),
        });
    }

    let graph_run_start = Instant::now();
    let output = run_whisper_decoder_greedy_step_with_cache_and_runner_ggml_v0(
        graph_runner,
        persistent_weights,
        self_kv_state,
        decode_input.position_offset,
        plan,
        graph_input,
        &decoder_weights.tensor_source,
        graph_config,
        tensor_cache,
    )
    .map_err(|error| {
        map_decoder_graph_execution_error(
            WHISPER_DECODER_GRAPH_RUNNER_ID,
            decode_input.step_index,
            token_count,
            error,
        )
    })?;
    let decoder_graph_run_ms = graph_run_start.elapsed().as_millis();
    let logits_start = Instant::now();
    if output.logits.len() != execution.vocab_size {
        return Err(WhisperGgmlExecutorError::DecoderGraphExecutionFailed {
            reason: format!(
                "runner '{WHISPER_DECODER_GRAPH_RUNNER_ID}' returned logits width mismatch at step {}: got {}, expected {}",
                decode_input.step_index,
                output.logits.len(),
                execution.vocab_size
            ),
        });
    }
    Ok(WhisperDecoderStepLogits {
        logits: output.logits,
        greedy_token_hint: Some(output.greedy_token),
        last_token_cross_attention_frame_probs: output.last_token_cross_attention_frame_probs,
        decoder_graph_run_ms,
        logits_ms: logits_start.elapsed().as_millis(),
        compute_evidence: output.compute_evidence,
    })
}

fn load_whisper_tokenizer(
    metadata: &GgufMetadata,
) -> Result<WhisperTokenizer, WhisperGgmlExecutorError> {
    materialize_builtin_tokenizer_for_architecture(crate::WHISPER_GGML_ARCHITECTURE_ID, metadata)
        .map_err(|error| WhisperGgmlExecutorError::TokenizerMissing {
            reason: format!(
                "could not materialize tokenizer from preflight GGUF metadata: {error}"
            ),
        })?
        .into_whisper()
        .ok_or_else(|| WhisperGgmlExecutorError::TokenizerMissing {
            reason: "resolved non-whisper tokenizer component for whisper architecture".to_string(),
        })
}

#[derive(Clone)]
pub(crate) struct WhisperGgmlExecutor {
    mel_feature_input_provider: Arc<dyn WhisperMelFeatureInputProvider>,
    encoder_prelude_runner: Arc<dyn WhisperEncoderPreludeRunner>,
    encoder_graph_runner: Arc<dyn WhisperEncoderGraphRunner>,
    runtime_cache_by_path: PreparedRuntimeCache<WhisperPreparedRuntime>,
    serve_batch_engines: WhisperServeBatchEngineRegistry,
    encoder_runtimes: Arc<WhisperEncoderRuntimePool>,
    decoder_runtimes: Arc<WhisperDecoderRuntimePool>,
    unified_runtimes: Arc<WhisperUnifiedRuntimePool>,
    cpu: Arc<cpu::Cache>,
}

impl std::fmt::Debug for WhisperGgmlExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperGgmlExecutor")
            .finish_non_exhaustive()
    }
}

impl Default for WhisperGgmlExecutor {
    fn default() -> Self {
        let max_committed_requested_bytes =
            crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        let encoder_limits = SessionPoolLimits::new(
            WHISPER_RUNTIME_ACTOR_MAX_IDLE_ENTRIES,
            max_committed_requested_bytes,
            WHISPER_ENCODER_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
        );
        let decoder_limits = SessionPoolLimits::new(
            WHISPER_RUNTIME_ACTOR_MAX_IDLE_ENTRIES,
            max_committed_requested_bytes,
            WHISPER_DECODER_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
        );
        Self {
            mel_feature_input_provider: Arc::new(WhisperMelFeatureInputProviderFrontendV0),
            encoder_prelude_runner: Arc::new(WhisperCpuEncoderPreludeComputeRunnerV0),
            encoder_graph_runner: Arc::new(WhisperCpuEncoderGraphComputeRunnerV0),
            runtime_cache_by_path: PreparedRuntimeCache::default(),
            serve_batch_engines: WhisperServeBatchEngineRegistry::default(),
            encoder_runtimes: Arc::new(SessionPool::new(
                "openasr-whisper-encoder-owner",
                encoder_limits,
            )),
            decoder_runtimes: Arc::new(SessionPool::new(
                "openasr-whisper-decoder-owner",
                decoder_limits,
            )),
            cpu: Arc::new(cpu::Cache::new(encoder_limits)),
            unified_runtimes: Arc::new(SessionPool::new(
                "openasr-whisper-unified-owner",
                encoder_limits,
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WhisperUnifiedRuntimeGeometry {
    decoder_layers: usize,
    decoder_hidden_size: usize,
    tensor_storage_bytes: Option<u64>,
}

const WHISPER_CUDA_UNIFIED_MIN_TENSOR_STORAGE_BYTES: u64 = 1_536 * 1024 * 1024;

impl WhisperUnifiedRuntimeGeometry {
    fn from_runtime(runtime: &WhisperPreparedRuntime) -> Self {
        Self {
            decoder_layers: runtime.execution.decoder_layers,
            decoder_hidden_size: runtime.execution.decoder_hidden_size,
            tensor_storage_bytes: runtime.tensor_binding.tensor_storage_bytes,
        }
    }

    fn favors_cuda_unified_runtime(self) -> bool {
        // The trusted GGUF execution contract distinguishes the measured
        // large geometry (32 x 1280) from medium (24 x 1024). Within that
        // geometry, sharing one sufficiently large pack binding reduces both
        // latency and device high-water, while the compact q4 tensor payload
        // remains faster with parallel split owners. Keep all three measured
        // physical facts in the policy: no model ID, quant tag, or device name
        // participates, and an overflowed payload sum stays conservative.
        self.decoder_layers >= 32
            && self.decoder_hidden_size >= 1280
            && self
                .tensor_storage_bytes
                .is_some_and(|bytes| bytes >= WHISPER_CUDA_UNIFIED_MIN_TENSOR_STORAGE_BYTES)
    }
}

fn prefer_shared_cuda_weights(
    unified_enabled: bool,
    provider: Option<ExecutionProvider>,
    geometry: WhisperUnifiedRuntimeGeometry,
) -> bool {
    unified_enabled
        && provider == Some(ExecutionProvider::Cuda)
        && geometry.favors_cuda_unified_runtime()
}

fn whisper_loaded_f16_weight_mode(
    backend: GgmlCpuGraphBackend,
    preference: Option<&RequestBackendPreference>,
    placement: Option<ExecutionPlacement>,
    encoder: GgmlCpuGraphConfig,
    decoder: GgmlCpuGraphConfig,
    tensor_types: impl Iterator<Item = i32>,
    disable_gpu_raw: Option<&str>,
) -> WhisperLoadedF16WeightMode {
    use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32};
    use WhisperLoadedF16WeightMode::{ArenaCopy, LoadedView};

    let direct_device = placement == Some(ExecutionPlacement::FullDevice)
        && !encoder.use_scheduler
        && crate::ggml_runtime::env_toggle_with_raw(disable_gpu_raw, None, true);
    if backend != encoder.backend {
        return ArenaCopy;
    }
    let float_only_route = match backend {
        GgmlCpuGraphBackend::Gpu => {
            return if direct_device
                && crate::ggml_runtime::exact_discrete_gpu_unified_owner_is_proven(preference)
            {
                LoadedView
            } else {
                ArenaCopy
            };
        }
        GgmlCpuGraphBackend::Cpu => {
            placement == Some(ExecutionPlacement::CpuOnly)
                && matches!(preference, Some(RequestBackendPreference::CpuOnly))
        }
        GgmlCpuGraphBackend::Metal => {
            direct_device
                && !decoder.use_scheduler
                && matches!(preference, Some(RequestBackendPreference::Exact(route))
                    if route.provider == ExecutionProvider::Metal)
        }
    };
    if !float_only_route || decoder.backend != backend {
        return ArenaCopy;
    }

    // CPU and Metal were qualified with float-only packs. Decide from verified
    // storage types, never a catalog label. Each binding still has to prove
    // its own source layout before it can borrow the backing buffer.
    let mut has_f16 = false;
    for ty in tensor_types {
        match ty {
            GGML_TYPE_F16 => has_f16 = true,
            GGML_TYPE_F32 => {}
            _ => return ArenaCopy,
        }
    }
    if has_f16 { LoadedView } else { ArenaCopy }
}

fn whisper_unified_runtime_enabled_with_override(
    backend: GgmlCpuGraphBackend,
    backend_preference: Option<&RequestBackendPreference>,
    placement: Option<ExecutionPlacement>,
    encoder_config: GgmlCpuGraphConfig,
    decoder_config: GgmlCpuGraphConfig,
    geometry: WhisperUnifiedRuntimeGeometry,
    allow_persistent_session_reuse: bool,
    disable_raw: Option<&str>,
    enable_raw: Option<&str>,
) -> bool {
    let exact_provider = crate::ggml_runtime::proven_discrete_gpu_provider(backend_preference);
    let default_enabled = matches!(exact_provider, Some(ExecutionProvider::Vulkan))
        || (matches!(
            exact_provider,
            Some(ExecutionProvider::Cuda | ExecutionProvider::Hip)
        ) && (allow_persistent_session_reuse || geometry.favors_cuda_unified_runtime()));
    let enabled =
        crate::ggml_runtime::env_toggle_with_raw(disable_raw, enable_raw, default_enabled);
    enabled
        && backend == GgmlCpuGraphBackend::Gpu
        && encoder_config.backend == GgmlCpuGraphBackend::Gpu
        && decoder_config.backend == GgmlCpuGraphBackend::Gpu
        && !encoder_config.use_scheduler
        && !decoder_config.use_scheduler
        && placement == Some(ExecutionPlacement::FullDevice)
        && crate::ggml_runtime::exact_discrete_gpu_unified_owner_is_proven(backend_preference)
}

fn whisper_unified_runtime_enabled(
    backend: GgmlCpuGraphBackend,
    decoder_placement_policy: WhisperDecoderPlacementPolicy,
    runtime: &WhisperPreparedRuntime,
    allow_persistent_session_reuse: bool,
) -> bool {
    whisper_unified_runtime_enabled_with_override(
        backend,
        request_backend_override().as_ref(),
        current_execution_placement(),
        whisper_encoder_graph_config(backend),
        whisper_decoder_graph_config(backend, decoder_placement_policy),
        WhisperUnifiedRuntimeGeometry::from_runtime(runtime),
        allow_persistent_session_reuse,
        std::env::var(OPENASR_WHISPER_DISABLE_UNIFIED_GPU_RUNTIME)
            .ok()
            .as_deref(),
        std::env::var(OPENASR_WHISPER_ENABLE_UNIFIED_GPU_RUNTIME)
            .ok()
            .as_deref(),
    )
}

fn map_whisper_actor_error(stage: &'static str, error: SessionError) -> WhisperGgmlExecutorError {
    WhisperGgmlExecutorError::RuntimeOwnershipFailed {
        stage,
        reason: error.to_string(),
    }
}

fn checkout_whisper_encoder_runtime(
    pool: &WhisperEncoderRuntimePool,
    runtime_source: &GgmlRuntimeSource,
    prepared: PreparedRuntimeHandle<WhisperPreparedRuntime>,
    runner: Arc<dyn WhisperEncoderGraphRunner>,
    backend: GgmlCpuGraphBackend,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
) -> Result<WhisperEncoderRuntimeActor, WhisperGgmlExecutorError> {
    let key = (
        PackContentKey::for_runtime_source(runtime_source),
        runtime_source.strong_file_identity(),
        current_execution_lane_key(whisper_encoder_graph_config(backend).backend),
        loaded_f16_weight_mode,
    );
    pool.checkout_or_try_build_with(
        key,
        move || Ok((0, (prepared, runner))),
        move |(prepared, runner)| {
            // The actor state has no separately retained host payload to quote.
            // Any cached prelude metadata context owns its exact SystemMemory
            // lease, and its static backend arena owns a broker-admitted native
            // allocation, so charging either here would double-account it.
            Ok(SystemMemoryOwner::without_allocation(
                WhisperEncoderRuntimeActorState {
                    prelude: None,
                    session: None,
                    runner,
                    _prepared_owner: prepared,
                },
            ))
        },
        |error| map_whisper_actor_error("encoder", error),
    )
}

fn checkout_whisper_decoder_runtime(
    pool: &WhisperDecoderRuntimePool,
    runtime_source: &GgmlRuntimeSource,
    prepared: PreparedRuntimeHandle<WhisperPreparedRuntime>,
    decoder_state: Seq2SeqDecoderState,
    backend: GgmlCpuGraphBackend,
    decoder_placement_policy: WhisperDecoderPlacementPolicy,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
) -> Result<WhisperDecoderRuntimeActor, WhisperGgmlExecutorError> {
    let key = (
        PackContentKey::for_runtime_source(runtime_source),
        runtime_source.strong_file_identity(),
        current_execution_lane_key(
            whisper_decoder_graph_config(backend, decoder_placement_policy).backend,
        ),
        decoder_state.resident_capacity(),
        loaded_f16_weight_mode,
    );
    pool.checkout_or_try_build_with(
        key,
        move || Ok((0, prepared)),
        move |prepared| {
            Ok(SystemMemoryOwner::without_allocation(
                WhisperDecoderRuntimeActorState {
                    session: None,
                    _prepared_owner: prepared,
                },
            ))
        },
        |error| map_whisper_actor_error("decoder", error),
    )
}

impl WhisperUnifiedRuntimeActorState {
    fn new(
        prepared: PreparedRuntimeHandle<WhisperPreparedRuntime>,
        runner: Arc<dyn WhisperEncoderGraphRunner>,
    ) -> Self {
        Self {
            encoder: WhisperEncoderRuntimeActorState {
                prelude: None,
                session: None,
                runner,
                _prepared_owner: Arc::clone(&prepared),
            },
            decoder: WhisperDecoderRuntimeActorState {
                session: None,
                _prepared_owner: prepared,
            },
        }
    }
}

fn checkout_whisper_unified_runtime(
    pool: &WhisperUnifiedRuntimePool,
    runtime_source: &GgmlRuntimeSource,
    prepared: PreparedRuntimeHandle<WhisperPreparedRuntime>,
    runner: Arc<dyn WhisperEncoderGraphRunner>,
    decoder_state: Seq2SeqDecoderState,
    backend: GgmlCpuGraphBackend,
    decoder_placement_policy: WhisperDecoderPlacementPolicy,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
) -> Result<WhisperUnifiedRuntimeActor, WhisperGgmlExecutorError> {
    let key = (
        PackContentKey::for_runtime_source(runtime_source),
        runtime_source.strong_file_identity(),
        current_execution_lane_key(
            whisper_decoder_graph_config(backend, decoder_placement_policy).backend,
        ),
        decoder_state.resident_capacity(),
        loaded_f16_weight_mode,
    );
    pool.checkout_or_try_build_with(
        key,
        move || Ok((0, (prepared, runner))),
        move |(prepared, runner)| {
            Ok(SystemMemoryOwner::without_allocation(
                WhisperUnifiedRuntimeActorState::new(prepared, runner),
            ))
        },
        |error| map_whisper_actor_error("unified-runtime", error),
    )
}

fn run_whisper_encoder_prelude_state(
    state: &mut WhisperEncoderRuntimeActorState,
    prepared: &WhisperPreparedRuntime,
    plan: &WhisperEncoderPreludePlan,
    mel_input: &WhisperMelFeatureInput,
    backend: GgmlCpuGraphBackend,
) -> Result<WhisperEncoderPreludeSeamResult, WhisperGgmlExecutorError> {
    if !state
        .prelude
        .as_ref()
        .is_some_and(|runtime| runtime.matches(plan, backend))
    {
        state.prelude = Some(WhisperEncoderPreludeCachedRuntime::build(
            &prepared.encoder_weights,
            plan,
            backend,
        )?);
    }
    state
        .prelude
        .as_mut()
        .ok_or_else(|| WhisperGgmlExecutorError::RuntimeOwnershipFailed {
            stage: "encoder_prelude",
            reason: "actor prelude runtime was not initialized".to_string(),
        })?
        .run(mel_input)
}

fn run_whisper_encoder_prelude_actor(
    actor: &WhisperEncoderRuntimeActor,
    prepared: PreparedRuntimeHandle<WhisperPreparedRuntime>,
    plan: WhisperEncoderPreludePlan,
    mel_input: WhisperMelFeatureInput,
    backend: GgmlCpuGraphBackend,
) -> Result<WhisperEncoderPreludeSeamResult, WhisperGgmlExecutorError> {
    actor
        .call_mut_fallible(move |state| {
            run_whisper_encoder_prelude_state(state, prepared.as_ref(), &plan, &mel_input, backend)
        })
        .map_err(|error| map_whisper_actor_error("encoder_prelude", error))?
}

enum UnifiedOwner {
    Cpu(cpu::Lease),
    Actor(WhisperUnifiedRuntimeActor),
}

fn run_whisper_encoder_prelude_unified(
    actor: &UnifiedOwner,
    prepared: PreparedRuntimeHandle<WhisperPreparedRuntime>,
    plan: WhisperEncoderPreludePlan,
    mel_input: WhisperMelFeatureInput,
    backend: GgmlCpuGraphBackend,
) -> Result<WhisperEncoderPreludeSeamResult, WhisperGgmlExecutorError> {
    let run = move |state: &mut WhisperUnifiedRuntimeActorState| {
        run_whisper_encoder_prelude_state(
            &mut state.encoder,
            prepared.as_ref(),
            &plan,
            &mel_input,
            backend,
        )
    };
    match actor {
        UnifiedOwner::Cpu(session) => {
            session.run(Stage::Encoder, move |state| run(&mut state.graphs))
        }
        UnifiedOwner::Actor(actor) => actor.call_mut_fallible(run),
    }
    .map_err(|error| map_whisper_actor_error("unified-prelude", error))?
}

fn run_whisper_encoder_actor(
    actor: WhisperEncoderRuntimeActor,
    runtime_preflight: GgufRuntimeSourcePreflight,
    prepared: PreparedRuntimeHandle<WhisperPreparedRuntime>,
    execution: WhisperGgmlExecutionMetadata,
    plan: WhisperEncoderGraphPlan,
    encoder_hidden_input: Vec<f32>,
    allow_persistent_session_reuse: bool,
    backend: GgmlCpuGraphBackend,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
    trace: WhisperGgmlTrace,
) -> Result<WhisperEncoderGraphSeamResult, WhisperGgmlExecutorError> {
    actor
        .call_mut(move |state| {
            run_whisper_encoder_state(
                state,
                runtime_preflight,
                prepared,
                execution,
                plan,
                encoder_hidden_input,
                allow_persistent_session_reuse,
                !allow_persistent_session_reuse,
                backend,
                loaded_f16_weight_mode,
                trace,
            )
        })
        .map_err(|error| map_whisper_actor_error("encoder", error))?
}

#[allow(clippy::too_many_arguments)]
fn run_whisper_encoder_state(
    state: &mut WhisperEncoderRuntimeActorState,
    runtime_preflight: GgufRuntimeSourcePreflight,
    prepared: PreparedRuntimeHandle<WhisperPreparedRuntime>,
    execution: WhisperGgmlExecutionMetadata,
    plan: WhisperEncoderGraphPlan,
    encoder_hidden_input: Vec<f32>,
    allow_persistent_session_reuse: bool,
    drop_session_after_run: bool,
    backend: GgmlCpuGraphBackend,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
    trace: WhisperGgmlTrace,
) -> Result<WhisperEncoderGraphSeamResult, WhisperGgmlExecutorError> {
    let graph_config = whisper_encoder_graph_config(backend);
    let can_reuse = allow_persistent_session_reuse
        && state.session.as_ref().is_some_and(|session| {
            encoder_persistent_session_matches_runtime(
                session,
                &execution,
                &plan,
                graph_config,
                loaded_f16_weight_mode,
            )
        });
    if !can_reuse {
        state.session = Some(build_whisper_encoder_persistent_static_session(
            &runtime_preflight,
            &execution,
            &prepared.encoder_weights,
            &plan,
            graph_config,
            loaded_f16_weight_mode,
        )?);
    } else {
        emit_encoder_resident_weight_cache_reuse_trace();
    }
    let session =
        state
            .session
            .as_mut()
            .ok_or_else(|| WhisperGgmlExecutorError::RuntimeOwnershipFailed {
                stage: "encoder",
                reason: "actor session was not initialized".to_string(),
            })?;
    let result = trace.run_stage("encoder_run", || {
        run_encoder_graph_seam(
            WhisperEncoderGraphInput {
                execution: &execution,
                encoder_weights: &prepared.encoder_weights,
                plan: &plan,
                encoder_hidden_input_f32: &encoder_hidden_input,
                backend,
            },
            session,
            state.runner.as_ref(),
        )
    });
    let release_result = if allow_persistent_session_reuse {
        session.release_transient_compute_memory()
    } else {
        Ok(())
    };
    if drop_session_after_run {
        // Drop request-scoped weights on their owner thread. Unified execution
        // defers this until the decoder has upgraded the same weak binding.
        state.session = None;
    }
    match (result, release_result) {
        (Ok(output), Ok(())) => Ok(output),
        (Err(error), _) => Err(error),
        (Ok(_), Err(error)) => Err(error),
    }
}

impl WhisperGgmlExecutor {
    fn prepared_runtime_for_preflight(
        &self,
        preflight: &crate::GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
    ) -> Result<PreparedRuntimeHandle<WhisperPreparedRuntime>, WhisperGgmlExecutorError> {
        self.runtime_cache_by_path.get_or_try_insert_with(
            &preflight.runtime_source,
            PreparedRuntimeQuoteContext {
                model_architecture: crate::WHISPER_GGML_ARCHITECTURE_ID,
                metadata: &preflight.metadata,
                tensor_index: &preflight.tensor_index,
                backend,
            },
            || build_whisper_prepared_runtime(preflight),
            whisper_runtime_cache_slot_unavailable,
            |error| WhisperGgmlExecutorError::TensorMaterializationFailed {
                reason: error.to_string(),
            },
        )
    }

    /// Evicts exactly `pack_content_id`'s cached prepared runtime, releasing
    /// resident state left over from a since-replaced pack without touching
    /// any other content identity. Reached through
    /// [`crate::NativeExecutionServices::evict_prepared_runtime_content_id`].
    pub(crate) fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        self.encoder_runtimes.clear();
        self.decoder_runtimes.clear();
        self.unified_runtimes.clear();
        self.cpu.evict(pack_content_id);
        self.runtime_cache_by_path.evict_content_id(pack_content_id);
        shutdown_whisper_serve_batch_engines(&self.serve_batch_engines);
    }
}

// Covers both a genuinely poisoned slot mutex (a prior caller panicked while
// holding it -- extremely unlikely, see `PreparedRuntimeCache::get_or_try_insert_with`)
// and a build attempt that panicked and was caught (mutex stays unpoisoned,
// slot stays empty, retryable). Either way the cache could not deliver a
// prepared runtime for this attempt; the caller's next request retries clean.
fn whisper_runtime_cache_slot_unavailable() -> WhisperGgmlExecutorError {
    WhisperGgmlExecutorError::TensorMaterializationFailed {
        reason:
            "whisper runtime cache slot unavailable (poisoned lock or a caught build panic); retry"
                .to_string(),
    }
}

impl GgmlAsrViewExecutor for WhisperGgmlExecutor {
    fn offline_batching(
        &self,
        _family: &crate::GgmlFamilyAdapterDescriptor,
        _weights: Option<&OfflineWeightKey>,
    ) -> OfflineBatching {
        OfflineBatching::CapacityKeyed
    }

    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        WhisperGgmlExecutor::evict_prepared_runtime_content_id(self, pack_content_id);
    }

    fn executor_id(&self) -> &'static str {
        crate::arch::WHISPER_EXECUTOR_COMPONENT_ID
    }

    fn supports_phrase_bias(&self) -> bool {
        true
    }

    fn decoder_state_contract(
        &self,
        _selected_family: &GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(
            crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::planned(
                super::capacity::plan_whisper_decoder_state,
                super::capacity::WHISPER_DECODER_STATE_STREAMS,
            ),
        )
    }

    fn replan_streaming_decoder_state(
        &self,
        selected_family: &GgmlFamilyAdapterDescriptor,
        input: &crate::models::ggml_asr_executor::GgmlAsrDecoderStatePlanningInput<'_>,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderState, GgmlAsrExecutionError> {
        if let Some(prepared) = self
            .runtime_cache_by_path
            .ready(&input.preflight.runtime_source)
        {
            let plan = super::capacity::plan_whisper_decoder_state_with_prepared_runtime(
                input,
                prepared.as_ref(),
            )?;
            return Ok(
                crate::models::ggml_asr_executor::GgmlAsrDecoderState::planned(
                    plan,
                    input.envelope,
                ),
            );
        }
        self.decoder_state_contract(selected_family)?
            .plan(input)
            .map_err(Into::into)
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        // Offline decode: batch worker allowed.
        self.execute_whisper_inner(request, false)
    }

    fn unload_idle_state(&self) {
        shutdown_whisper_serve_batch_engines(&self.serve_batch_engines);
        self.encoder_runtimes.clear();
        self.decoder_runtimes.clear();
        self.unified_runtimes.clear();
        self.cpu.clear();
        self.runtime_cache_by_path.clear();
    }
}

impl WhisperGgmlExecutor {
    /// Streaming decode bypasses the batch worker so live sessions stay on the
    /// direct greedy loop. The FINAL transcript remains byte-identical to `execute`.
    pub(crate) fn execute_streaming(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_whisper_inner(request, true)
    }

    fn execute_whisper_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest,
        skip_serve_batch: bool,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        let decoder_state = Seq2SeqDecoderState::from_request_state(
            &request.decoder_state,
            super::capacity::WHISPER_DECODER_STATE_IDS,
        )
        .map_err(|error| GgmlAsrExecutionError::ExecutorFailed {
            executor_id: GgmlAsrViewExecutor::executor_id(self),
            adapter_id: request.selected_family.adapter_id,
            reason: error.to_string(),
        })?;
        let preflight = request.runtime_source_preflight();
        // Short Metal clips use the same bounded, capacity-keyed actors as
        // windows. Keep request-scoped teardown on constrained placements.
        let reuse_runtime_state = request.request_options.longform_mode_enabled()
            || (request.resolved_runtime.backend() == GgmlCpuGraphBackend::Metal
                && current_execution_placement() == Some(ExecutionPlacement::FullDevice)
                && reusable_decode_graph_supported(request.resolved_runtime.reuse_mode()));
        let failed = |error: WhisperGgmlExecutorError| GgmlAsrExecutionError::ExecutorFailed {
            executor_id: GgmlAsrViewExecutor::executor_id(self),
            adapter_id: request.selected_family.adapter_id,
            reason: error.to_string(),
        };
        let cpu = if skip_serve_batch {
            None
        } else {
            self.cpu.prepare(request).map_err(failed)?
        };
        let (preflight, prepared_runtime) = match &cpu {
            Some(pending) => (
                pending.model.binding.preflight.clone(),
                Arc::clone(&pending.model.prepared),
            ),
            None => (
                preflight.clone(),
                self.prepared_runtime_for_preflight(preflight, request.resolved_runtime.backend())
                    .map_err(failed)?,
            ),
        };
        let output = execute_whisper_with_prepared_runtime(
            &request.selected_family,
            &preflight,
            &request.prepared_audio,
            prepared_runtime,
            decoder_state,
            &request.request_options,
            &self.serve_batch_engines,
            &self.encoder_runtimes,
            &self.decoder_runtimes,
            &self.unified_runtimes,
            cpu,
            self.mel_feature_input_provider.as_ref(),
            self.encoder_prelude_runner.as_ref(),
            Arc::clone(&self.encoder_graph_runner),
            reuse_runtime_state,
            skip_serve_batch,
            &request.execution_context,
            request.resolved_runtime.backend(),
            request.resolved_runtime.reuse_mode(),
        )
        .map_err(|error| match error {
            WhisperGgmlExecutorError::ServeBatchUnavailable { reason, retryable } => {
                GgmlAsrExecutionError::ServeBatchUnavailable { reason, retryable }
            }
            error => GgmlAsrExecutionError::ExecutorFailed {
                executor_id: GgmlAsrViewExecutor::executor_id(self),
                adapter_id: request.selected_family.adapter_id,
                reason: error.to_string(),
            },
        })?;

        let stop_reason = output.stop_reason;
        Ok(GgmlAsrExecutionResult {
            transcription: Transcription {
                truncated_decodes: Vec::new(),
                unnamed_speakers: Vec::new(),
                text: output.text,
                segments: output.segments,
                longform: None,
                language: output.detected_language,
                ..Default::default()
            },
            carry_context: output.carry_prompt_token_ids.map(|prompt_token_ids| {
                GgmlAsrCarryContext {
                    prompt_text: None,
                    prompt_token_ids: Some(prompt_token_ids),
                }
            }),
            // This executor emits one whole-window span rather than per-utterance
            // timestamps, so there is no honest second to anchor the cut to; see
            // `DecodeTruncation::transcript_covers_up_to_seconds`.
            decode_truncation: stop_reason.into_decode_truncation(None),
        })
    }
}

impl GgmlAsrStreamingExecutor for WhisperGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        WHISPER_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn NativeAsrSession>, GgmlAsrExecutionError> {
        build_seq2seq_streaming_session(
            self.clone(),
            WHISPER_STREAMING_EXECUTOR_ID,
            WHISPER_GGML_ADAPTER_ID,
            "whisper",
            request,
            STREAMING_PARTIAL_TUNING_WHISPER_SEQ2SEQ,
            WhisperGgmlExecutor::execute_streaming,
        )
    }

    fn unload_idle_state(&self) {
        GgmlAsrViewExecutor::unload_idle_state(self);
    }
}

fn build_whisper_prepared_runtime(
    preflight: &GgufRuntimeSourcePreflight,
) -> Result<WhisperPreparedRuntime, WhisperGgmlExecutorError> {
    let execution = validate_whisper_execution_metadata(&preflight.metadata)
        .map_err(map_metadata_contract_error)?;
    let tensor_binding = bind_whisper_required_tensors(&preflight.tensor_index, &execution)?;
    let tensor_reader = build_runtime_tensor_reader_from_preflight(preflight).map_err(|error| {
        WhisperGgmlExecutorError::TensorMaterializationFailed {
            reason: error.to_string(),
        }
    })?;
    let mut encoder_weights =
        materialize_whisper_encoder_weights_from_reader(&tensor_binding, &tensor_reader)?;
    prepare_encoder_runtime_weight_payloads(&mut encoder_weights)?;
    let encoder_materialization = materialize_whisper_encoder_tensor_seam(&encoder_weights);
    let encoder_binding = build_encoder_graph_binding_seam(&encoder_weights, &execution)?;
    let decoder_weights = build_decoder_weight_seam(&tensor_reader, &tensor_binding.bindings)?;
    let tokenizer = load_whisper_tokenizer(&preflight.metadata)?;
    Ok(WhisperPreparedRuntime {
        execution,
        tensor_binding,
        encoder_weights,
        encoder_materialization,
        encoder_binding,
        decoder_weights,
        tokenizer,
    })
}

fn whisper_prompt_error_to_executor_error(error: WhisperPromptError) -> WhisperGgmlExecutorError {
    match error {
        WhisperPromptError::LanguageTokenMissing { language } => {
            WhisperGgmlExecutorError::UnsupportedRequestOption {
                option: "language",
                reason: format!("this whisper pack has no <|{language}|> language token"),
            }
        }
        WhisperPromptError::TranslateTokenMissing => {
            WhisperGgmlExecutorError::UnsupportedRequestOption {
                option: "task",
                reason: "this whisper pack has no <|translate|> task token".to_string(),
            }
        }
        WhisperPromptError::EmptyDecoderPrefix
        | WhisperPromptError::PromptEncodingFailed { .. } => {
            WhisperGgmlExecutorError::TokenizerMissing {
                reason: error.to_string(),
            }
        }
        WhisperPromptError::PromptExhaustsContext { .. } | WhisperPromptError::PositionOverflow => {
            WhisperGgmlExecutorError::DecoderGraphUnsupported {
                reason: error.to_string(),
            }
        }
    }
}

fn build_whisper_initial_prompt_tokens(
    execution: &WhisperGgmlExecutionMetadata,
    tokenizer: &WhisperTokenizer,
    request_options: &GgmlAsrExecutionOptions,
    override_language: Option<&str>,
) -> Result<Vec<u32>, WhisperGgmlExecutorError> {
    build_whisper_initial_prompt_tokens_shared(
        execution,
        tokenizer,
        request_options,
        override_language,
    )
    .map_err(whisper_prompt_error_to_executor_error)
}

fn build_whisper_carry_prompt_token_ids(
    tokenizer: &WhisperTokenizer,
    request_options: &GgmlAsrExecutionOptions,
    generated_tokens: &[u32],
    guard_trip_ngram_len: Option<usize>,
) -> Result<Option<Vec<u32>>, WhisperGgmlExecutorError> {
    let Some(carry_tokens) = build_whisper_carry_prompt_seed_token_ids(tokenizer, request_options)?
    else {
        return Ok(None);
    };

    // Whisper's per-step timestamp tokens (`<|t+X.XX|>`) encode a frame offset
    // meaningful only for the slice they were decoded in. Carrying a prior
    // slice's timestamp tail into the next slice's `<|startofprev|>` context
    // biases the next slice's first decoded timestamp forward, so seconds of
    // genuine speech at the slice head emit before the first timestamp token
    // the model commits to and the longform assembler drops them as an
    // unbracketed lead. Condition the next slice on the prior slice's words
    // (the carry's purpose) rather than its wall-clock offset.
    let stripped_generated: Vec<u32> = generated_tokens
        .iter()
        .cloned()
        .filter(|token_id| is_not_whisper_timestamp(tokenizer, *token_id))
        .collect();

    // A guard-cut stream ends with the single kept occurrence of the loop the
    // driver just truncated (keep_len = prefix + one cycle). The truncate
    // removes every other occurrence, so no repetition detector can see the
    // loop in the result: the tail cycle is only identifiable as the trip's
    // own `ngram_len`. Without stripping it, the next slice's prompt ends on
    // the attractor phrase and that decode re-locks onto the same cycle (a
    // mid-sentence loop tail feeding straight back into the following slice).
    // Drop the kept occurrence; the surviving prefix is real speech and
    // conditions the next slice as usual. `cycle` counts raw tokens, so when
    // the cycle carried interleaved timestamps this drops a few extra content
    // tokens -- a little stale context is cheaper than re-priming the loop.
    // If nothing beyond the loop survives, the stream was the attractor: the
    // next slice keeps the previous carry.
    let carry_source: &[u32] = if let Some(cycle) = guard_trip_ngram_len {
        if stripped_generated.len() <= cycle {
            return Ok(None);
        }
        &stripped_generated[..stripped_generated.len() - cycle]
    } else {
        &stripped_generated
    };

    // A winner whose text is dominated by one short cycle (the model locked
    // onto a repeated phrase over a passage that does not carry the real
    // speech, e.g. an instrumental groove) must not be carried: those
    // repetitions are exactly the attractor that re-conditions the next
    // slice's decode onto the same loop, so the next slice re-locks early and
    // loses the real speech its window holds. The next slice keeps the most
    // recent non-loop-dominant carry, the way it keeps the carry after a
    // punctuation-only (suppressed-content) slice.
    if whisper_carry_is_loop_dominant(carry_source) {
        return Ok(None);
    }

    // Asterisk-annotated spans (`*Sigh*`, `*gasp*`) are the model's
    // side-commentary on the audio, not transcript content. Carrying them
    // into the next slice's `<|startofprev|>` prompt re-primes the decode
    // onto the annotation habit: the spans grow slice over slice, and on
    // ambiguous or mumbled audio the whole decode locks onto the
    // SFX-annotation attractor instead of transcribing the slice.
    let cleaned_source = strip_whisper_asterisk_annotation_tokens(tokenizer, carry_source)?;
    // Standalone ellipsis runs are the same kind of filler the annotation
    // strip removes: re-prime the habit across slices and they accumulate,
    // so the carried context drops them while the transcript keeps them.
    let cleaned_source = strip_whisper_ellipsis_tokens(tokenizer, &cleaned_source)?;
    // A hook-phrase tail -- the same short token unit repeated 2+ times at
    // the end of the stream -- is the signature of a sub-threshold loop the
    // decode survived (never tripped the degenerate-repeat guard, so the
    // guard-trip cut above did not fire). Carried verbatim, a doubled tail
    // primes the next slice's decode onto the same cycle. Keeping one
    // occurrence preserves the speech context; the repeat itself is filler
    // for conditioning purposes. Genuine back-to-back repetition (a sung
    // hook) is unaffected in the transcript -- only the carried prompt tail
    // is deduped.
    let cleaned_source = strip_trailing_repeated_cycle_tokens(&cleaned_source);
    if cleaned_source.is_empty() {
        // The stream held only stripped side-commentary (a near-silence slice
        // the model "commented" on or "paused" through): carry nothing, and
        // the caller keeps the previous slice's carry, exactly as for a
        // punctuation-only slice.
        return Ok(None);
    }

    Ok(build_longform_token_history_carry(
        true,
        carry_tokens,
        &cleaned_source,
        WHISPER_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT,
    ))
}

/// True when a slice winner's (timestamp-free) token stream is dominated by
/// one repeated cycle: a period of 1..32 tokens repeated at least 3 full
/// cycles at the tail (8 for a single token, 6 for a two-token unit, the
/// shared guard's own backchannel floors), allowing one partial cycle at the
/// very end (the model stopped mid-phrase), with the repeated region making
/// up at least half the stream. A short-phrase cycle like "Lock, start!
/// Rock!" recited over an instrumental groove is exactly this shape; a
/// genuinely repeated verse line is too, but skipping its carry update is
/// harmless -- the next slice only inherits the previous slice's carry, which
/// carries the same speech shape.
fn whisper_carry_is_loop_dominant(tokens: &[u32]) -> bool {
    let len = tokens.len();
    let max_n = (len / 3).min(32);
    for n in 1..=max_n {
        let threshold = match n {
            1 => 8,
            2 => 6,
            _ => 3,
        };
        // Allow the tail to sit mid-cycle: the trailing `p = len % n` tokens
        // must then be a prefix of the last full cycle.
        let p = len % n;
        let full_len = len - p;
        if full_len < n {
            continue;
        }
        if p > 0 && tokens[full_len - n..full_len - n + p] != tokens[len - p..] {
            continue;
        }
        let cycle = &tokens[full_len - n..full_len];
        let mut reps = 1usize;
        while reps * n < full_len
            && &tokens[full_len - (reps + 1) * n..full_len - reps * n] == cycle
        {
            reps += 1;
        }
        if reps < threshold {
            continue;
        }
        let looped = (reps - 1) * n + p;
        if looped * 2 >= len {
            return true;
        }
    }
    false
}

fn is_not_whisper_timestamp(tokenizer: &WhisperTokenizer, token_id: u32) -> bool {
    tokenizer
        .first_timestamp_token_id()
        .is_none_or(|first_timestamp_id| token_id < first_timestamp_id)
}

/// Drop every token that belongs to an asterisk-annotated span (`*Sigh*`,
/// `*gasp*`, `*laughing*`) of a prior slice's token stream, pairing the
/// asterisks positionally over the stream's decoded bytes: a token holding
/// an asterisk, every token inside a paired span, and everything after an
/// unclosed opening asterisk (a decode cut mid-annotation leaves a dangling
/// `*` that would otherwise continue the habit in the next prompt). Tokens
/// that decode to nothing (per-step timestamps, specials) are transparent
/// and keep their position. The returned stream never holds an asterisk.
pub(super) fn strip_whisper_asterisk_annotation_tokens(
    tokenizer: &WhisperTokenizer,
    token_ids: &[u32],
) -> Result<Vec<u32>, WhisperGgmlExecutorError> {
    let mut in_asterisk_span = false;
    let mut kept = Vec::with_capacity(token_ids.len());
    for &token_id in token_ids {
        let decoded = tokenizer
            .decode_text_token_ids(std::slice::from_ref(&token_id))
            .map_err(|error| WhisperGgmlExecutorError::TokenizerMissing {
                reason: format!("could not decode carry token {token_id}: {error}"),
            })?;
        let mut span_touched = false;
        for ch in decoded.chars() {
            if ch == '*' {
                in_asterisk_span = !in_asterisk_span;
                span_touched = true;
            } else if in_asterisk_span {
                span_touched = true;
            }
        }
        if !span_touched {
            kept.push(token_id);
        }
    }
    Ok(kept)
}

/// Drop every token of a prior slice's stream that decodes to a standalone
/// run of two or more periods (`..`, `...`, `....`) -- the model's filler
/// ellipsis. GPT-2's byte BPE never fuses such a run into word content (a
/// run of periods is an atomic token, a word's final full stop stays a
/// separate single `.`), so each ellipsis is one droppable token. Carrying
/// them into the next slice's `<|startofprev|>` prompt re-primes the habit:
/// the ellipsis accumulates slice over slice, and on ambiguous audio the
/// decode leans on the filler instead of transcribing. The transcript keeps
/// the ellipsis (faithful output); only the carried context strips it. A
/// single period is legitimate sentence-final punctuation and is kept.
pub(super) fn strip_whisper_ellipsis_tokens(
    tokenizer: &WhisperTokenizer,
    token_ids: &[u32],
) -> Result<Vec<u32>, WhisperGgmlExecutorError> {
    let mut kept = Vec::with_capacity(token_ids.len());
    for &token_id in token_ids {
        let decoded = tokenizer
            .decode_text_token_ids(std::slice::from_ref(&token_id))
            .map_err(|error| WhisperGgmlExecutorError::TokenizerMissing {
                reason: format!("could not decode carry token {token_id}: {error}"),
            })?;
        let trimmed = decoded.trim();
        let period_count = trimmed.chars().filter(|&c| c == '.').count();
        let standalone_ellipsis = period_count >= 2 && period_count == trimmed.chars().count();
        if !standalone_ellipsis {
            kept.push(token_id);
        }
    }
    Ok(kept)
}

/// Strip a trailing maximal run of a repeated token unit from `tokens`,
/// keeping a single occurrence of that unit. The unit is any `n` in
/// `1..=8` consecutive tokens appearing at least twice back-to-back at the
/// stream's tail; the smallest matching `n` wins (finer units subdivide a
/// coarser one, e.g. "Relax. Relax." tokens [t, p, t, p] strips to one
/// [t, p] rather than one "Relax. Relax." pair). Returns the input
/// unchanged when the tail holds no repeated unit.
pub(super) fn strip_trailing_repeated_cycle_tokens(tokens: &[u32]) -> Vec<u32> {
    let len = tokens.len();
    let max_n = len / 2;
    let mut n_hit = None;
    for n in 1..=max_n.min(8) {
        let ngram = &tokens[len - n..];
        let mut reps = 1usize;
        while (reps + 1) * n <= len && &tokens[len - (reps + 1) * n..len - reps * n] == ngram {
            reps += 1;
        }
        if reps >= 2 {
            n_hit = Some((n, reps));
            break;
        }
    }
    match n_hit {
        Some((n, reps)) => tokens[..len - (reps - 1) * n].to_vec(),
        None => tokens.to_vec(),
    }
}

fn build_whisper_carry_prompt_seed_token_ids(
    tokenizer: &WhisperTokenizer,
    request_options: &GgmlAsrExecutionOptions,
) -> Result<Option<Vec<u32>>, WhisperGgmlExecutorError> {
    if !request_options.longform_prompt_carry_enabled() {
        return Ok(None);
    }

    if let Some(token_ids) = request_options.prompt_token_ids.as_ref() {
        Ok(Some(token_ids.clone()))
    } else if let Some(prompt) = request_options.prompt.as_deref().map(str::trim) {
        if prompt.is_empty() {
            Ok(Some(Vec::new()))
        } else {
            tokenizer
                .encode_prompt_text(prompt)
                .map(Some)
                .map_err(|error| WhisperGgmlExecutorError::TokenizerMissing {
                    reason: format!("could not encode whisper carry prompt: {error}"),
                })
        }
    } else {
        Ok(Some(Vec::new()))
    }
}

fn encoder_persistent_session_matches_runtime(
    session: &WhisperEncoderPersistentStaticSession,
    execution: &WhisperGgmlExecutionMetadata,
    plan: &WhisperEncoderGraphPlan,
    graph_config: GgmlCpuGraphConfig,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
) -> bool {
    session.graph_config == graph_config
        && session.loaded_f16_weight_mode == loaded_f16_weight_mode
        && session.encoder_layers == plan.layers.len()
        && session.encoder_hidden_size == execution.encoder_hidden_size
        && plan.output_hidden_size == execution.encoder_hidden_size
        && execution.encoder_attention_heads > 0
}

fn build_whisper_encoder_persistent_static_session(
    runtime_preflight: &GgufRuntimeSourcePreflight,
    execution: &WhisperGgmlExecutionMetadata,
    encoder_weights: &WhisperEncoderWeightBundle,
    plan: &WhisperEncoderGraphPlan,
    graph_config: GgmlCpuGraphConfig,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
) -> Result<WhisperEncoderPersistentStaticSession, WhisperGgmlExecutorError> {
    let runner = GgmlCpuGraphRunner::new(graph_config).map_err(|error| {
        WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!("could not initialize ggml cpu graph runner: {error}"),
        }
    })?;
    let resident_weights = if whisper_encoder_resident_weights_enabled() {
        let resident_start = Instant::now();
        let encoder_tensor_index = build_encoder_tensor_index(encoder_weights);
        let cache = build_encoder_resident_weight_cache(
            &runner,
            &encoder_tensor_index,
            encoder_weights,
            plan,
            runtime_preflight,
            loaded_f16_weight_mode,
        )?;
        emit_encoder_resident_weight_trace(
            cache.upload_stats.count,
            cache.upload_stats.bytes,
            resident_start.elapsed().as_millis(),
        );
        Some(cache)
    } else {
        None
    };
    Ok(WhisperEncoderPersistentStaticSession {
        runner,
        resident_weights,
        graph_config,
        loaded_f16_weight_mode,
        encoder_layers: plan.layers.len(),
        encoder_hidden_size: execution.encoder_hidden_size,
    })
}

fn decoder_persistent_session_matches_runtime(
    session: &WhisperDecoderPersistentStaticSession,
    execution: &WhisperGgmlExecutionMetadata,
    prelude_plan: &WhisperEncoderPreludePlan,
    initial_prompt_token_count: usize,
    decoder_state: Seq2SeqDecoderState,
    graph_config: GgmlCpuGraphConfig,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
) -> bool {
    let current_schedule_fits =
        decode_generated_token_step_cap(execution.max_target_positions, initial_prompt_token_count)
            .ok()
            .and_then(|generated| {
                crate::capacity::decode_schedule::greedy_self_kv_positions(
                    initial_prompt_token_count,
                    generated,
                )
                .ok()
            })
            .is_some_and(|required| required <= decoder_state.self_attention.logical_positions);
    session.graph_config == graph_config
        && session.loaded_f16_weight_mode == loaded_f16_weight_mode
        && session.decoder_state.resident_capacity() == decoder_state.resident_capacity()
        && session.plan.input_shape.encoder_frames == prelude_plan.output_frames
        && session.plan.input_shape.hidden_size == execution.encoder_hidden_size
        && session.plan.layers.len() == execution.decoder_layers
        && session.plan.decoder_attention_heads == execution.decoder_attention_heads
        && session.plan.output_projection.vocab_size == execution.vocab_size
        && session.plan.position_embedding.vocab_size == execution.max_target_positions
        && current_schedule_fits
}

fn validate_whisper_decoder_state(
    execution: &WhisperGgmlExecutionMetadata,
    decoder_state: Seq2SeqDecoderState,
    encoder_frames: usize,
) -> Result<(), WhisperGgmlExecutorError> {
    decoder_state
        .validate()
        .and_then(|()| {
            decoder_state.self_attention.validate_runtime_ceiling(
                StateKind::SelfAttentionKv,
                execution.max_target_positions,
            )
        })
        .and_then(|()| {
            decoder_state
                .cross_attention
                .validate_exact_shape(StateKind::CrossAttentionKv, encoder_frames)
        })
        .and_then(|()| {
            decoder_state.cross_attention.validate_resident_shape(
                StateKind::CrossAttentionKv,
                persistent_cross_attention_layer_stride_frames(encoder_frames),
            )
        })
        .map_err(
            |error| WhisperGgmlExecutorError::DecoderGraphExecutionFailed {
                reason: error.to_string(),
            },
        )
}

fn build_whisper_decoder_session_plan(
    runtime: &WhisperPreparedRuntime,
    prelude_plan: &WhisperEncoderPreludePlan,
    initial_prompt_token_count: usize,
) -> Result<WhisperDecoderGraphPlan, WhisperGgmlExecutorError> {
    build_whisper_decoder_graph_plan(
        WhisperDecoderGraphMetadata {
            decoder_layers: runtime.execution.decoder_layers,
            decoder_hidden_size: runtime.execution.decoder_hidden_size,
            decoder_attention_heads: runtime.execution.decoder_attention_heads,
            vocab_size: runtime.execution.vocab_size,
            semantic_context_positions: runtime.execution.max_target_positions,
        },
        &runtime.decoder_weights.graph_binding,
        &runtime.decoder_weights.graph_materialization,
        WhisperDecoderGraphInputShape {
            token_count: initial_prompt_token_count,
            encoder_frames: prelude_plan.output_frames,
            hidden_size: runtime.execution.encoder_hidden_size,
        },
    )
    .map_err(map_decoder_graph_plan_error)
    .map_err(
        |error| WhisperGgmlExecutorError::DecoderGraphExecutionFailed {
            reason: error.to_string(),
        },
    )
}

fn build_whisper_decoder_persistent_static_session(
    runtime_preflight: &GgufRuntimeSourcePreflight,
    runtime: &WhisperPreparedRuntime,
    prelude_plan: &WhisperEncoderPreludePlan,
    initial_prompt_token_count: usize,
    decoder_state: Seq2SeqDecoderState,
    trace: &WhisperGgmlTrace,
    graph_config: GgmlCpuGraphConfig,
    loaded_f16_weight_mode: WhisperLoadedF16WeightMode,
) -> Result<WhisperDecoderPersistentStaticSession, WhisperGgmlExecutorError> {
    validate_whisper_decoder_state(
        &runtime.execution,
        decoder_state,
        prelude_plan.output_frames,
    )?;
    let plan =
        build_whisper_decoder_session_plan(runtime, prelude_plan, initial_prompt_token_count)?;
    let mut runner = GgmlCpuGraphRunner::new(graph_config).map_err(|error| {
        WhisperGgmlExecutorError::DecoderGraphExecutionFailed {
            reason: format!("could not initialize static decoder cache runner: {error}"),
        }
    })?;
    let cache = trace
        .run_stage("decoder_persistent_cache_static", || {
            let mut persistent_weight_tensor_cache = WhisperDecoderExecutionTensorCache::default();
            match loaded_f16_weight_mode {
                WhisperLoadedF16WeightMode::ArenaCopy => {
                    WhisperDecoderPersistentWeightCache::build_static_stage(
                        &mut runner,
                        &plan,
                        &runtime.decoder_weights.tensor_source,
                        &mut persistent_weight_tensor_cache,
                        decoder_state.self_attention.resident_positions,
                        runtime_preflight,
                    )
                }
                WhisperLoadedF16WeightMode::LoadedView => {
                    WhisperDecoderPersistentWeightCache::build_static_stage_with_loaded_f16_views(
                        &mut runner,
                        &plan,
                        &runtime.decoder_weights.tensor_source,
                        &mut persistent_weight_tensor_cache,
                        decoder_state.self_attention.resident_positions,
                        runtime_preflight,
                    )
                }
            }
        })
        .map_err(
            |error| WhisperGgmlExecutorError::DecoderGraphExecutionFailed {
                reason: error.to_string(),
            },
        )?;
    Ok(WhisperDecoderPersistentStaticSession {
        runner,
        cache,
        reuse: None,
        graph_config,
        loaded_f16_weight_mode,
        plan,
        decoder_state,
    })
}

#[allow(clippy::too_many_arguments)]
fn execute_whisper_with_prepared_runtime(
    adapter: &GgmlFamilyAdapterDescriptor,
    preflight: &GgufRuntimeSourcePreflight,
    prepared_audio: &GgmlAsrPreparedAudioView,
    prepared_owner: PreparedRuntimeHandle<WhisperPreparedRuntime>,
    decoder_state: Seq2SeqDecoderState,
    request_options: &GgmlAsrExecutionOptions,
    serve_batch_engines: &WhisperServeBatchEngineRegistry,
    encoder_runtimes: &WhisperEncoderRuntimePool,
    decoder_runtimes: &WhisperDecoderRuntimePool,
    unified_runtimes: &WhisperUnifiedRuntimePool,
    cpu: Option<cpu::Pending<'_>>,
    mel_feature_input_provider: &dyn WhisperMelFeatureInputProvider,
    prelude_runner: &dyn WhisperEncoderPreludeRunner,
    encoder_graph_runner: Arc<dyn WhisperEncoderGraphRunner>,
    allow_persistent_session_reuse: bool,
    skip_serve_batch: bool,
    execution_context: &std::sync::Arc<crate::RequestExecutionContext>,
    resolved_backend: GgmlCpuGraphBackend,
    reuse_mode: GgmlDecodeReuseMode,
) -> Result<WhisperExecutionOutput, WhisperGgmlExecutorError> {
    let runtime_source = &preflight.runtime_source;
    let runtime = prepared_owner.as_ref();
    let trace = WhisperGgmlTrace::from_env();
    if adapter.adapter_id != WHISPER_GGML_ADAPTER_ID {
        return Err(WhisperGgmlExecutorError::AdapterMismatch {
            expected: WHISPER_GGML_ADAPTER_ID,
            found: adapter.adapter_id.to_string(),
        });
    }
    let initial_prompt_tokens = build_whisper_initial_prompt_tokens(
        &runtime.execution,
        &runtime.tokenizer,
        request_options,
        None,
    )?;
    let mel_input = std::thread::scope(|scope| {
        let mel_trace = trace.clone();
        let mel_execution = &runtime.execution;
        let mel_prepared_audio = prepared_audio;
        let mel_handle = scope.spawn(move || {
            mel_trace.run_stage("mel", || {
                prepare_mel_feature_input_seam(
                    mel_feature_input_provider,
                    mel_execution,
                    mel_prepared_audio,
                )
            })
        });
        mel_handle.join().map_err(|_| {
            WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
                reason: "mel feature preparation worker panicked".to_string(),
            }
        })?
    })?;
    let prelude_input_shape = infer_encoder_prelude_input_shape_from_mel_input(&mel_input)?;
    let prelude_plan = trace.run_stage("prelude_plan", || {
        build_whisper_encoder_prelude_plan(
            &runtime.tensor_binding.bindings,
            prelude_input_shape,
            runtime.execution.encoder_hidden_size,
            runtime.execution.encoder_mels_count,
        )
        .map_err(map_prelude_plan_error)
    })?;
    validate_whisper_decoder_state(
        &runtime.execution,
        decoder_state,
        prelude_plan.output_frames,
    )?;
    // Resolve once on the submitting request thread, while the typed Exact
    // route is still installed. Decoder actors and serve-batch owners execute
    // on separate threads and must consume this snapshot rather than infer a
    // provider from their generic Gpu backend.
    let decoder_placement_policy = WhisperDecoderPlacementPolicy::resolve();
    let decoder_graph_config =
        whisper_decoder_graph_config(resolved_backend, decoder_placement_policy);
    let loaded_f16_weight_mode = whisper_loaded_f16_weight_mode(
        resolved_backend,
        request_backend_override().as_ref(),
        current_execution_placement(),
        whisper_encoder_graph_config(resolved_backend),
        decoder_graph_config,
        preflight
            .tensor_index()
            .tensors()
            .iter()
            .map(|t| t.ggml_type),
        std::env::var(OPENASR_WHISPER_DISABLE_GPU_LOADED_F16_WEIGHTS)
            .ok()
            .as_deref(),
    );
    let unified_enabled = whisper_unified_runtime_enabled(
        resolved_backend,
        decoder_placement_policy,
        runtime,
        allow_persistent_session_reuse,
    );
    // A serve-batch worker loads its own pack alongside the encoder and
    // allocates a separate decoder arena. For large CUDA requests, keep
    // both stages on the same verified owner before either loads weights.
    let serve_batch_config =
        whisper_serve_batch_config_from_server_policy(request_options.serve_batch).filter(|_| {
            !prefer_shared_cuda_weights(
                unified_enabled,
                crate::ggml_runtime::proven_discrete_gpu_provider(
                    request_backend_override().as_ref(),
                ),
                WhisperUnifiedRuntimeGeometry::from_runtime(runtime),
            )
        });
    let can_use_serve_batch = !skip_serve_batch
        && !decoder_graph_config.use_scheduler
        && whisper_can_use_serve_batch(reuse_mode, request_options, resolved_backend);
    let will_use_serve_batch = serve_batch_config.is_some() && can_use_serve_batch;
    let shared_cpu = small_float_cpu_decoder(
        decoder_graph_config,
        loaded_f16_weight_mode,
        (
            runtime.execution.decoder_layers,
            runtime.execution.decoder_hidden_size,
        ),
    ) && whisper_word_timestamp_mode(request_options)
        != WhisperWordTimestampMode::CrossAttention
        && crate::models::native_execution_services::session::SessionRequest::cpu_stages(
            resolved_backend,
            whisper_encoder_graph_config(resolved_backend),
            decoder_graph_config,
            reuse_mode,
        )
        .is_some()
        && !super::execution_policy::parallel_static_overridden();
    let use_unified_owner = whisper_should_checkout_unified_owner(
        skip_serve_batch,
        will_use_serve_batch,
        unified_enabled || shared_cpu,
    );
    // Unified GPU ownership must install the only TLS Vulkan context on the
    // combined owner thread. Checking out the encoder-only actor first would
    // leave a second pinned backend alive after that checkout is dropped.
    let unified_actor = if let Some(pending) = cpu {
        Some(UnifiedOwner::Cpu(pending.checkout(
            &execution_context.control,
            Arc::clone(&encoder_graph_runner),
            decoder_state,
            decoder_graph_config,
            loaded_f16_weight_mode,
            reuse_mode,
        )?))
    } else if use_unified_owner {
        Some(UnifiedOwner::Actor(checkout_whisper_unified_runtime(
            unified_runtimes,
            runtime_source,
            Arc::clone(&prepared_owner),
            Arc::clone(&encoder_graph_runner),
            decoder_state,
            resolved_backend,
            decoder_placement_policy,
            loaded_f16_weight_mode,
        )?))
    } else {
        None
    };
    let encoder_actor = if unified_actor.is_some() {
        None
    } else {
        Some(checkout_whisper_encoder_runtime(
            encoder_runtimes,
            runtime_source,
            Arc::clone(&prepared_owner),
            Arc::clone(&encoder_graph_runner),
            resolved_backend,
            loaded_f16_weight_mode,
        )?)
    };
    let mut prelude_result = trace.run_stage("prelude_run", || {
        if prelude_runner.supports_owner_thread_cached_runtime() {
            if let Some(unified_actor) = unified_actor.as_ref() {
                run_whisper_encoder_prelude_unified(
                    unified_actor,
                    Arc::clone(&prepared_owner),
                    prelude_plan.clone(),
                    mel_input,
                    resolved_backend,
                )
            } else {
                run_whisper_encoder_prelude_actor(
                    encoder_actor.as_ref().ok_or_else(|| {
                        WhisperGgmlExecutorError::RuntimeOwnershipFailed {
                            stage: "encoder_prelude",
                            reason: "split Whisper path is missing the encoder owner".to_string(),
                        }
                    })?,
                    Arc::clone(&prepared_owner),
                    prelude_plan.clone(),
                    mel_input,
                    resolved_backend,
                )
            }
        } else {
            run_encoder_prelude_seam(
                runtime_source,
                &runtime.encoder_weights,
                &prelude_plan,
                &mel_input,
                prelude_runner,
                resolved_backend,
            )
        }
    })?;
    if std::env::var_os("OPENASR_WHISPER_GGML_TRACE_PRELUDE").is_some() {
        let WhisperEncoderPreludeSeamResult::GraphExecuted {
            output_frames,
            output_hidden_size,
            output_hidden_f32,
            ..
        } = &prelude_result;
        emit_tensor_probe_trace(
            "prelude_probe",
            "post_pos",
            output_hidden_f32,
            *output_frames,
            *output_hidden_size,
        );
    }
    let encoder_plan = trace.run_stage("encoder_plan", || {
        build_whisper_encoder_graph_plan(
            WhisperEncoderGraphMetadata {
                encoder_layers: runtime.execution.encoder_layers,
                encoder_hidden_size: runtime.execution.encoder_hidden_size,
            },
            &runtime.encoder_binding,
            &runtime.encoder_materialization,
            WhisperEncoderGraphInputShape {
                frames: prelude_plan.output_frames,
                hidden_size: prelude_plan.output_hidden_size,
            },
        )
        .map_err(map_encoder_graph_plan_error)
    })?;
    // The single CPU owner consumes this buffer exactly once. The decoder
    // needs only the prelude dimensions and runner ID for diagnostics.
    let WhisperEncoderPreludeSeamResult::GraphExecuted {
        output_hidden_f32, ..
    } = &mut prelude_result;
    let prelude_hidden_output = if matches!(unified_actor, Some(UnifiedOwner::Cpu(_))) {
        std::mem::take(output_hidden_f32)
    } else {
        output_hidden_f32.clone()
    };
    let audio_duration = audio_duration_seconds(prepared_audio);
    let word_audio_rms_frames = whisper_dtw_word_audio_rms_frames(prepared_audio, request_options);
    let decoder_graph_config =
        whisper_decoder_graph_config(resolved_backend, decoder_placement_policy);
    if let Some(serve_batch_config) = serve_batch_config.filter(|_| can_use_serve_batch) {
        let encoder_actor =
            encoder_actor.ok_or_else(|| WhisperGgmlExecutorError::RuntimeOwnershipFailed {
                stage: "encoder",
                reason: "serve-batch Whisper path is missing the encoder owner".to_string(),
            })?;
        let encoder_result = run_whisper_encoder_actor(
            encoder_actor,
            preflight.clone(),
            Arc::clone(&prepared_owner),
            runtime.execution.clone(),
            encoder_plan.clone(),
            prelude_hidden_output.clone(),
            allow_persistent_session_reuse,
            resolved_backend,
            loaded_f16_weight_mode,
            trace.clone(),
        )?;
        let WhisperEncoderGraphSeamResult::GraphExecuted {
            output_frames,
            output_hidden_size,
            output_hidden_f32,
            ..
        } = encoder_result;
        validate_whisper_decoder_state(&runtime.execution, decoder_state, output_frames)?;
        emit_encoder_hidden_probe_trace(&output_hidden_f32, output_frames, output_hidden_size);
        let eot_token_id = runtime
            .tokenizer
            .end_of_text_token_id()
            .unwrap_or(runtime.execution.eos_token_id);
        let max_generated_tokens = decode_generated_token_step_cap(
            runtime.execution.max_target_positions,
            initial_prompt_tokens.len(),
        )?;
        validate_whisper_self_kv_schedule(
            decoder_state,
            initial_prompt_tokens.len(),
            max_generated_tokens,
        )?;
        let decode_config = whisper_serve_batch_decode_config(
            initial_prompt_tokens,
            eot_token_id,
            runtime.execution.vocab_size,
            max_generated_tokens,
            &runtime.tokenizer,
            request_options.phrase_bias.as_ref(),
        )
        .map_err(
            |error| WhisperGgmlExecutorError::DecoderGraphExecutionFailed {
                reason: error.to_string(),
            },
        )?;
        return submit_whisper_serve_batch_job(
            serve_batch_engines,
            serve_batch_config,
            WhisperServeBatchJob {
                runtime_cache_path: canonical_runtime_cache_path(runtime_source.path()),
                runtime_preflight: preflight.clone(),
                build_identity:
                    crate::models::ggml_asr_executor::serve_batch_build_identity_for_request(
                        request_options,
                        "whisper",
                        decoder_graph_config.backend,
                        runtime_source,
                    ),
                backend: decoder_graph_config.backend,
                uses_scheduler: decoder_graph_config.use_scheduler,
                reuse_mode,
                execution: runtime.execution.clone(),
                decoder_weights: runtime.decoder_weights.clone(),
                tokenizer: runtime.tokenizer.clone(),
                decoder_state,
                encoder_frames: output_frames,
                encoder_hidden_size: output_hidden_size,
                encoder_hidden_f32: output_hidden_f32,
                decode_config,
                word_timestamps: request_options.word_timestamps,
                audio_duration_seconds: audio_duration_seconds(prepared_audio),
                carry_prompt_seed_token_ids: build_whisper_carry_prompt_seed_token_ids(
                    &runtime.tokenizer,
                    request_options,
                )?,
                execution_context: std::sync::Arc::clone(execution_context),
            },
        )
        .map_err(|error| match error.unavailable_retryable() {
            Some(retryable) => WhisperGgmlExecutorError::ServeBatchUnavailable {
                reason: error.to_string(),
                retryable,
            },
            None => WhisperGgmlExecutorError::DecoderGraphExecutionFailed {
                reason: error.to_string(),
            },
        });
    }
    if let Some(owner) = unified_actor {
        let mut graph_config = decoder_graph_config;
        if shared_cpu {
            // Only the decoder benefits from the direct grow-to-fit step
            // buffer. Keep the wide encoder on its liveness allocator.
            graph_config.use_scheduler = false;
        }
        let unified_execution = runtime.execution.clone();
        let unified_preflight: GgufRuntimeSourcePreflight = (*preflight).clone();
        let mut decoder_job = WhisperDecoderActorJob {
            runtime_preflight: unified_preflight.clone(),
            prepared: Arc::clone(&prepared_owner),
            prelude_plan: prelude_plan.clone(),
            initial_prompt_tokens,
            request_options: request_options.clone(),
            trace: trace.clone(),
            prelude_result,
            decoder_state,
            audio_duration,
            word_audio_rms_frames: word_audio_rms_frames.clone(),
            allow_persistent_session_reuse,
            graph_config,
            reuse_mode,
            loaded_f16_weight_mode,
            control: Arc::clone(&execution_context.control),
            decode_work_progress: execution_context.decode_work_progress_observer().cloned(),
            unstable_decode_text: execution_context.unstable_decode_text_observer().cloned(),
            expected_loaded_weight_binding: None,
        };
        let unified_actor = match owner {
            UnifiedOwner::Actor(actor) => actor,
            UnifiedOwner::Cpu(session) => {
                let encoded = session
                    .run(Stage::Encoder, move |state| {
                        run_whisper_encoder_state(
                            &mut state.graphs.encoder,
                            unified_preflight,
                            prepared_owner,
                            unified_execution,
                            encoder_plan,
                            prelude_hidden_output,
                            allow_persistent_session_reuse,
                            !allow_persistent_session_reuse,
                            resolved_backend,
                            loaded_f16_weight_mode,
                            trace,
                        )
                    })
                    .map_err(|error| map_whisper_actor_error("cpu-encoder", error))??;
                return session
                    .run(Stage::Decoder, move |state| {
                        decoder_job.run(
                            &mut state.graphs.decoder,
                            WhisperEncoderResultDelivery::Ready(Ok(encoded)),
                        )
                    })
                    .map_err(|error| map_whisper_actor_error("cpu-decoder", error))?;
            }
        };
        return unified_actor
            .call_mut_fallible(move |state| {
                // GPU sessions must coalesce on one TLS weight slot. CPU
                // runners share the owner thread, not a backend or binding;
                // keep the CPU prelude cached as on the split path.
                if !shared_cpu {
                    state.encoder.prelude = None;
                }
                let encoder_needs_build = !shared_cpu && state.encoder.session.is_none();
                if encoder_needs_build {
                    state.decoder.session = None;
                }
                let encoder_result = run_whisper_encoder_state(
                    &mut state.encoder,
                    unified_preflight,
                    Arc::clone(&prepared_owner),
                    unified_execution,
                    encoder_plan,
                    prelude_hidden_output,
                    allow_persistent_session_reuse,
                    shared_cpu && !allow_persistent_session_reuse,
                    resolved_backend,
                    loaded_f16_weight_mode,
                    trace,
                )?;
                if encoder_needs_build {
                    let binding = state
                        .encoder
                        .session
                        .as_ref()
                        .and_then(
                            WhisperEncoderPersistentStaticSession::loaded_weight_binding_identity,
                        )
                        .ok_or_else(|| WhisperGgmlExecutorError::RuntimeOwnershipFailed {
                            stage: "unified-runtime",
                            reason: "unified Whisper encoder did not retain a loaded pack binding"
                                .to_string(),
                        })?;
                    decoder_job.expected_loaded_weight_binding = Some(binding);
                }
                let result = decoder_job.run(
                    &mut state.decoder,
                    WhisperEncoderResultDelivery::Ready(Ok(encoder_result)),
                );
                if !allow_persistent_session_reuse {
                    state.encoder.session = None;
                }
                result
            })
            .map_err(|error| map_whisper_actor_error("unified-runtime", error))?;
    }

    let encoder_actor =
        encoder_actor.ok_or_else(|| WhisperGgmlExecutorError::RuntimeOwnershipFailed {
            stage: "encoder",
            reason: "split Whisper path is missing the encoder owner".to_string(),
        })?;
    let decoder_actor = checkout_whisper_decoder_runtime(
        decoder_runtimes,
        runtime_source,
        Arc::clone(&prepared_owner),
        decoder_state,
        resolved_backend,
        decoder_placement_policy,
        loaded_f16_weight_mode,
    )?;

    let decoder_job = WhisperDecoderActorJob {
        runtime_preflight: preflight.clone(),
        prepared: Arc::clone(&prepared_owner),
        prelude_plan: prelude_plan.clone(),
        initial_prompt_tokens,
        request_options: request_options.clone(),
        trace: trace.clone(),
        prelude_result,
        decoder_state,
        audio_duration,
        word_audio_rms_frames,
        allow_persistent_session_reuse,
        graph_config: decoder_graph_config,
        reuse_mode,
        loaded_f16_weight_mode,
        control: Arc::clone(&execution_context.control),
        decode_work_progress: execution_context.decode_work_progress_observer().cloned(),
        unstable_decode_text: execution_context.unstable_decode_text_observer().cloned(),
        expected_loaded_weight_binding: None,
    };
    let run_encoder = || {
        run_whisper_encoder_actor(
            encoder_actor,
            preflight.clone(),
            Arc::clone(&prepared_owner),
            runtime.execution.clone(),
            encoder_plan,
            prelude_hidden_output,
            allow_persistent_session_reuse,
            resolved_backend,
            loaded_f16_weight_mode,
            trace,
        )
    };

    if whisper_parallel_encoder_and_decoder_static_enabled(
        resolved_backend,
        allow_persistent_session_reuse,
    ) {
        let (encoder_tx, encoder_rx) = std::sync::mpsc::sync_channel(1);
        let pending_decoder = call_session_async(decoder_actor, move |state| {
            decoder_job.run(state, WhisperEncoderResultDelivery::Pending(encoder_rx))
        })
        .map_err(|error| map_whisper_actor_error("decoder", error))?;
        // The decoder actor is now constructing its static session/cross-cache
        // graph while this thread drives the independent encoder actor.
        let encoder_outcome = run_encoder();
        let _ = encoder_tx.send(encoder_outcome);
        pending_decoder
            .join()
            .map_err(|error| map_whisper_actor_error("decoder", error))?
    } else {
        let encoder_result = run_encoder()?;
        decoder_actor
            .call_mut(move |state| {
                decoder_job.run(
                    state,
                    WhisperEncoderResultDelivery::Ready(Ok(encoder_result)),
                )
            })
            .map_err(|error| map_whisper_actor_error("decoder", error))?
    }
}

#[cfg(test)]
fn whisper_decoder_state_for_execution(
    execution: &WhisperGgmlExecutionMetadata,
) -> Seq2SeqDecoderState {
    let cross_resident =
        persistent_cross_attention_layer_stride_frames(execution.encoder_context_length);
    let self_positions = execution.max_target_positions - 1;
    Seq2SeqDecoderState {
        self_attention: Seq2SeqStateAxis {
            logical_positions: self_positions,
            resident_positions: self_positions,
            hard_position_cap: execution.max_target_positions,
        },
        cross_attention: Seq2SeqStateAxis {
            logical_positions: execution.encoder_context_length,
            resident_positions: cross_resident,
            hard_position_cap: cross_resident,
        },
    }
}

#[cfg(test)]
fn execute_whisper_ggml_non_streaming_cpu(
    adapter: &GgmlFamilyAdapterDescriptor,
    runtime_source: &GgmlRuntimeSource,
    metadata: &GgufMetadata,
    tensor_index: &GgufTensorIndex,
    prepared_audio: &GgmlAsrPreparedAudioView,
    mel_feature_input_provider: &dyn WhisperMelFeatureInputProvider,
    prelude_runner: &dyn WhisperEncoderPreludeRunner,
    encoder_graph_runner: Arc<dyn WhisperEncoderGraphRunner>,
) -> Result<String, WhisperGgmlExecutorError> {
    let preflight = GgufRuntimeSourcePreflight {
        runtime_source: runtime_source.clone(),
        metadata: Arc::new(metadata.clone()),
        tensor_index: Arc::new(tensor_index.clone()),
    };
    let runtime = build_whisper_prepared_runtime(&preflight)?;
    let decoder_state = whisper_decoder_state_for_execution(&runtime.execution);
    let prepared_owner = Arc::new(SystemMemoryOwner::without_allocation(runtime));
    let executor = WhisperGgmlExecutor::default();
    let serve_batch_engines = WhisperServeBatchEngineRegistry::default();
    execute_whisper_with_prepared_runtime(
        adapter,
        &preflight,
        prepared_audio,
        prepared_owner,
        decoder_state,
        &GgmlAsrExecutionOptions::default(),
        &serve_batch_engines,
        &executor.encoder_runtimes,
        &executor.decoder_runtimes,
        &executor.unified_runtimes,
        None,
        mel_feature_input_provider,
        prelude_runner,
        encoder_graph_runner,
        false,
        false,
        &std::sync::Arc::new(crate::RequestExecutionContext::uncancellable(
            "test-only non-streaming CPU decode helper",
        )),
        GgmlCpuGraphBackend::Cpu,
        GgmlDecodeReuseMode::FreshGraph,
    )
    .map(|output| output.text)
}

fn prepare_mel_feature_input_seam(
    provider: &dyn WhisperMelFeatureInputProvider,
    execution: &WhisperGgmlExecutionMetadata,
    prepared_audio: &GgmlAsrPreparedAudioView,
) -> Result<WhisperMelFeatureInput, WhisperGgmlExecutorError> {
    provider.prepare_mel_feature_input(execution, prepared_audio)
}

fn infer_encoder_prelude_input_shape_from_mel_input(
    mel_input: &WhisperMelFeatureInput,
) -> Result<WhisperEncoderPreludeInputShape, WhisperGgmlExecutorError> {
    if mel_input.shape.mel_bins == 0 || mel_input.shape.mel_frames == 0 {
        return Err(WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
            reason: format!(
                "mel input shape from '{}' must be > 0, got ({}, {})",
                mel_input.source_label, mel_input.shape.mel_frames, mel_input.shape.mel_bins
            ),
        });
    }
    let expected_values = mel_input.shape.mel_bins * mel_input.shape.mel_frames;
    if mel_input.values_f32.len() != expected_values {
        return Err(WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
            reason: format!(
                "mel input value count from '{}' is {}, expected {}",
                mel_input.source_label,
                mel_input.values_f32.len(),
                expected_values
            ),
        });
    }
    Ok(WhisperEncoderPreludeInputShape {
        mel_bins: mel_input.shape.mel_bins,
        mel_frames: mel_input.shape.mel_frames,
    })
}

#[cfg(test)]
fn load_whisper_tensor_index(
    runtime_source: &GgmlRuntimeSource,
) -> Result<GgufTensorIndex, WhisperGgmlExecutorError> {
    read_gguf_tensor_index_from_runtime_source(runtime_source)
        .map_err(|source| WhisperGgmlExecutorError::TensorIndexRead { source })
}

fn bind_whisper_required_tensors(
    tensor_index: &GgufTensorIndex,
    execution: &WhisperGgmlExecutionMetadata,
) -> Result<WhisperGgmlTensorBinding, WhisperGgmlExecutorError> {
    let bindings = bind_whisper_gguf_tensors(
        &WhisperGgufTensorBindingContext {
            n_audio_layer: execution.encoder_layers,
            n_audio_state: execution.encoder_hidden_size,
            n_audio_head: execution.encoder_attention_heads,
            n_mels: execution.encoder_mels_count,
            n_audio_ctx: execution.encoder_context_length,
            n_text_layer: execution.decoder_layers,
            n_text_state: execution.decoder_hidden_size,
            n_text_head: execution.decoder_attention_heads,
            n_text_ctx: execution.max_target_positions,
            n_vocab: execution.vocab_size,
        },
        tensor_index,
    )
    .map_err(map_tensor_binding_error)?;
    let tensor_storage_bytes = tensor_index
        .tensors()
        .iter()
        .try_fold(0_u64, |bytes, tensor| bytes.checked_add(tensor.size_bytes));
    Ok(WhisperGgmlTensorBinding {
        tensor_storage_bytes,
        bindings,
    })
}

#[cfg(test)]
fn materialize_whisper_encoder_weights(
    runtime_source: &GgmlRuntimeSource,
    tensor_binding: &WhisperGgmlTensorBinding,
) -> Result<WhisperEncoderWeightBundle, WhisperGgmlExecutorError> {
    let reader = GgufTensorDataReader::from_runtime_source(runtime_source).map_err(|error| {
        WhisperGgmlExecutorError::TensorMaterializationFailed {
            reason: error.to_string(),
        }
    })?;
    materialize_whisper_encoder_weights_from_reader(tensor_binding, &reader)
}

fn materialize_whisper_encoder_weights_from_reader(
    tensor_binding: &WhisperGgmlTensorBinding,
    reader: &GgufTensorDataReader,
) -> Result<WhisperEncoderWeightBundle, WhisperGgmlExecutorError> {
    materialize_whisper_encoder_weight_bundle(&tensor_binding.bindings, reader)
        .map_err(map_encoder_weight_materialization_error)
}

fn materialize_whisper_encoder_tensor_seam(
    encoder_weights: &WhisperEncoderWeightBundle,
) -> WhisperEncoderTensorMaterializationSeam {
    WhisperEncoderTensorMaterializationSeam {
        source_label: "gguf-tensor-data-reader-v0",
        materialized_tensor_count: encoder_weights.materialized_tensor_count(),
    }
}

fn run_encoder_prelude_seam(
    runtime_source: &GgmlRuntimeSource,
    encoder_weights: &WhisperEncoderWeightBundle,
    prelude_plan: &WhisperEncoderPreludePlan,
    mel_input: &WhisperMelFeatureInput,
    prelude_runner: &dyn WhisperEncoderPreludeRunner,
    backend: GgmlCpuGraphBackend,
) -> Result<WhisperEncoderPreludeSeamResult, WhisperGgmlExecutorError> {
    prelude_runner.run_encoder_prelude(
        runtime_source,
        encoder_weights,
        prelude_plan,
        mel_input,
        backend,
    )
}

fn run_encoder_graph_seam(
    input: WhisperEncoderGraphInput<'_>,
    session: &mut WhisperEncoderPersistentStaticSession,
    encoder_graph_runner: &dyn WhisperEncoderGraphRunner,
) -> Result<WhisperEncoderGraphSeamResult, WhisperGgmlExecutorError> {
    encoder_graph_runner.run_encoder_graph(input, session)
}

fn build_encoder_graph_binding_seam(
    encoder_weights: &WhisperEncoderWeightBundle,
    execution: &WhisperGgmlExecutionMetadata,
) -> Result<WhisperEncoderTensorBindingSeam, WhisperGgmlExecutorError> {
    if encoder_weights.layers.len() != execution.encoder_layers {
        return Err(WhisperGgmlExecutorError::EncoderGraphBindingUnsupported {
            reason: format!(
                "encoder layer count mismatch after materialization (metadata={}, materialized={})",
                execution.encoder_layers,
                encoder_weights.layers.len()
            ),
        });
    }
    let layers = encoder_weights
        .layers
        .iter()
        .map(|layer| WhisperEncoderLayerTensorBinding {
            self_attn_norm_weight: Some(materialized_tensor_ref(
                &layer.self_attn_layer_norm_weight,
            )),
            self_attn_norm_bias: Some(materialized_tensor_ref(&layer.self_attn_layer_norm_bias)),
            self_attn_q_weight: Some(materialized_tensor_ref(&layer.self_attn_q_weight)),
            self_attn_k_weight: Some(materialized_tensor_ref(&layer.self_attn_k_weight)),
            self_attn_v_weight: Some(materialized_tensor_ref(&layer.self_attn_v_weight)),
            self_attn_out_weight: Some(materialized_tensor_ref(&layer.self_attn_out_weight)),
            mlp_norm_weight: Some(materialized_tensor_ref(&layer.mlp_norm_weight)),
            mlp_norm_bias: Some(materialized_tensor_ref(&layer.mlp_norm_bias)),
            mlp_fc1_weight: Some(materialized_tensor_ref(&layer.fc1_weight)),
            mlp_fc2_weight: Some(materialized_tensor_ref(&layer.fc2_weight)),
        })
        .collect::<Vec<_>>();

    Ok(WhisperEncoderTensorBindingSeam {
        layers,
        final_norm_weight: Some(materialized_tensor_ref(&encoder_weights.final_norm.weight)),
        final_norm_bias: Some(materialized_tensor_ref(&encoder_weights.final_norm.bias)),
    })
}

fn materialized_tensor_ref(tensor: &WhisperMaterializedTensor) -> WhisperEncoderGraphTensorRef {
    WhisperEncoderGraphTensorRef {
        tensor_name: tensor.tensor_name.clone(),
        tensor_num_elements: tensor.num_elements,
        dims: tensor.dims.clone(),
        runtime_linear_weight_layout: encoder_prepared_linear_weight_layout(&tensor.tensor_name),
    }
}

fn encoder_prepared_linear_weight_layout(
    tensor_name: &str,
) -> Option<WhisperEncoderLinearWeightLayout> {
    let is_encoder_linear_weight = tensor_name.starts_with("model.encoder.layers.")
        && tensor_name.ends_with(".weight")
        && !tensor_name.ends_with("layer_norm.weight");
    is_encoder_linear_weight.then_some(WhisperEncoderLinearWeightLayout::InputOutput)
}

pub(super) fn build_decoder_weight_seam(
    tensor_reader: &GgufTensorDataReader,
    tensor_bindings: &WhisperGgufTensorBindings,
) -> Result<WhisperDecoderWeightSeam, WhisperGgmlExecutorError> {
    let mut bundle = materialize_whisper_decoder_weight_bundle(tensor_bindings, tensor_reader)
        .map_err(map_decoder_weight_materialization_error)?;
    prepare_decoder_runtime_weight_payloads(&mut bundle)?;
    let decoder = tensor_bindings.decoder();
    if decoder.layers.is_empty() {
        return Err(WhisperGgmlExecutorError::DecoderWeightsMissing {
            reason: "decoder.layers is empty after GGUF binding".to_string(),
        });
    }
    let materialized_tensor_count = bundle.materialized_tensor_count();
    if materialized_tensor_count == 0 {
        return Err(WhisperGgmlExecutorError::DecoderWeightsMissing {
            reason: "decoder typed materialization produced zero tensors".to_string(),
        });
    }

    let graph_binding = build_decoder_graph_binding_seam(decoder)?;
    let tensor_source = build_decoder_materialized_tensor_source(bundle)?;
    Ok(WhisperDecoderWeightSeam {
        graph_binding,
        graph_materialization: WhisperDecoderTensorMaterializationSeam {
            source_label: "gguf-decoder-weights-v0",
            materialized_tensor_count,
        },
        tensor_source,
    })
}

fn build_decoder_materialized_tensor_source(
    bundle: WhisperDecoderWeightBundle,
) -> Result<WhisperDecoderMaterializedTensorSource, WhisperGgmlExecutorError> {
    let tensor_count = bundle.materialized_tensor_count();
    let mut tensors_f32_by_name = HashMap::with_capacity(tensor_count);
    let mut tensors_f16_bits_by_name = HashMap::with_capacity(tensor_count);
    let mut tensors_quantized_by_name = HashMap::with_capacity(tensor_count);
    insert_decoder_tensor_owned(
        &mut tensors_f32_by_name,
        &mut tensors_f16_bits_by_name,
        &mut tensors_quantized_by_name,
        bundle.token_embedding,
    )?;
    insert_decoder_tensor_owned(
        &mut tensors_f32_by_name,
        &mut tensors_f16_bits_by_name,
        &mut tensors_quantized_by_name,
        bundle.positional_embedding,
    )?;
    insert_decoder_tensor_owned(
        &mut tensors_f32_by_name,
        &mut tensors_f16_bits_by_name,
        &mut tensors_quantized_by_name,
        bundle.final_layer_norm_weight,
    )?;
    insert_decoder_tensor_owned(
        &mut tensors_f32_by_name,
        &mut tensors_f16_bits_by_name,
        &mut tensors_quantized_by_name,
        bundle.final_layer_norm_bias,
    )?;
    if let Some(output_projection_weight) = bundle.output_projection_weight {
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            output_projection_weight,
        )?;
    }
    for layer in bundle.layers {
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.self_attn_layer_norm_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.self_attn_layer_norm_bias,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.self_attn_q_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.self_attn_q_bias,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.self_attn_k_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.self_attn_v_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.self_attn_v_bias,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.self_attn_out_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.self_attn_out_bias,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.cross_attn_layer_norm_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.cross_attn_layer_norm_bias,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.cross_attn_q_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.cross_attn_q_bias,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.cross_attn_k_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.cross_attn_v_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.cross_attn_v_bias,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.cross_attn_out_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.cross_attn_out_bias,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.mlp_norm_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.mlp_norm_bias,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.fc1_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.fc1_bias,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.fc2_weight,
        )?;
        insert_decoder_tensor_owned(
            &mut tensors_f32_by_name,
            &mut tensors_f16_bits_by_name,
            &mut tensors_quantized_by_name,
            layer.fc2_bias,
        )?;
    }
    Ok(WhisperDecoderMaterializedTensorSource {
        tensors_f32_by_name,
        tensors_f16_bits_by_name,
        tensors_quantized_by_name,
    })
}

fn insert_decoder_tensor_owned(
    target: &mut HashMap<String, Arc<[f32]>>,
    f16_target: &mut HashMap<String, HostF16Bits>,
    quantized_target: &mut HashMap<String, (i32, HostTensorBytes)>,
    tensor: WhisperMaterializedTensor,
) -> Result<(), WhisperGgmlExecutorError> {
    match tensor.payload {
        WhisperMaterializedTensorPayload::F32(values) => {
            if values.len() != tensor.num_elements {
                return Err(WhisperGgmlExecutorError::DecoderWeightsMissing {
                    reason: format!(
                        "decoder tensor '{}' materialized {} f32 values but metadata expects {}",
                        tensor.tensor_name,
                        values.len(),
                        tensor.num_elements
                    ),
                });
            }
            if values.iter().any(|value| !value.is_finite()) {
                return Err(WhisperGgmlExecutorError::DecoderWeightsMissing {
                    reason: format!(
                        "decoder tensor '{}' materialized non-finite values",
                        tensor.tensor_name
                    ),
                });
            }
            target.insert(
                tensor.tensor_name,
                Arc::<[f32]>::from(values.into_boxed_slice()),
            );
        }
        WhisperMaterializedTensorPayload::F16Bits(values) => {
            if values.len() != tensor.num_elements {
                return Err(WhisperGgmlExecutorError::DecoderWeightsMissing {
                    reason: format!(
                        "decoder tensor '{}' materialized {} f16 values but metadata expects {}",
                        tensor.tensor_name,
                        values.len(),
                        tensor.num_elements
                    ),
                });
            }
            f16_target.insert(tensor.tensor_name, values);
        }
        WhisperMaterializedTensorPayload::Quantized { ggml_type, bytes } => {
            if bytes.is_empty() {
                return Err(WhisperGgmlExecutorError::DecoderWeightsMissing {
                    reason: format!(
                        "decoder tensor '{}' materialized quantized type {} with empty bytes",
                        tensor.tensor_name, ggml_type
                    ),
                });
            }
            quantized_target.insert(tensor.tensor_name, (ggml_type, bytes));
        }
    }
    Ok(())
}

fn build_decoder_graph_binding_seam(
    decoder: &WhisperGgufDecoderTensorBindings,
) -> Result<WhisperDecoderTensorBindingSeam, WhisperGgmlExecutorError> {
    let layers = decoder
        .layers
        .iter()
        .map(build_decoder_layer_binding)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(WhisperDecoderTensorBindingSeam {
        token_embedding_weight: Some(decoder_tensor_ref(&decoder.token_embedding)?),
        position_embedding_weight: Some(decoder_tensor_ref(&decoder.positional_embedding)?),
        final_norm_weight: Some(decoder_tensor_ref(&decoder.final_layer_norm_weight)?),
        final_norm_bias: Some(decoder_tensor_ref(&decoder.final_layer_norm_bias)?),
        output_projection_weight: Some(decoder_tensor_ref(&decoder.output_projection_weight)?),
        output_projection_bias: None,
        layers,
    })
}

fn build_decoder_layer_binding(
    layer: &WhisperGgufDecoderLayerTensorBindings,
) -> Result<WhisperDecoderLayerTensorBinding, WhisperGgmlExecutorError> {
    Ok(WhisperDecoderLayerTensorBinding {
        self_attn_norm_weight: Some(decoder_tensor_ref(&layer.self_attn_layer_norm_weight)?),
        self_attn_norm_bias: Some(decoder_tensor_ref(&layer.self_attn_layer_norm_bias)?),
        self_attn_q_weight: Some(decoder_tensor_ref(&layer.self_attn_q_weight)?),
        self_attn_q_bias: Some(decoder_tensor_ref(&layer.self_attn_q_bias)?),
        self_attn_k_weight: Some(decoder_tensor_ref(&layer.self_attn_k_weight)?),
        self_attn_v_weight: Some(decoder_tensor_ref(&layer.self_attn_v_weight)?),
        self_attn_v_bias: Some(decoder_tensor_ref(&layer.self_attn_v_bias)?),
        self_attn_out_weight: Some(decoder_tensor_ref(&layer.self_attn_out_weight)?),
        self_attn_out_bias: Some(decoder_tensor_ref(&layer.self_attn_out_bias)?),
        cross_attn_norm_weight: Some(decoder_tensor_ref(&layer.cross_attn_layer_norm_weight)?),
        cross_attn_norm_bias: Some(decoder_tensor_ref(&layer.cross_attn_layer_norm_bias)?),
        cross_attn_q_weight: Some(decoder_tensor_ref(&layer.cross_attn_q_weight)?),
        cross_attn_q_bias: Some(decoder_tensor_ref(&layer.cross_attn_q_bias)?),
        cross_attn_k_weight: Some(decoder_tensor_ref(&layer.cross_attn_k_weight)?),
        cross_attn_v_weight: Some(decoder_tensor_ref(&layer.cross_attn_v_weight)?),
        cross_attn_v_bias: Some(decoder_tensor_ref(&layer.cross_attn_v_bias)?),
        cross_attn_out_weight: Some(decoder_tensor_ref(&layer.cross_attn_out_weight)?),
        cross_attn_out_bias: Some(decoder_tensor_ref(&layer.cross_attn_out_bias)?),
        mlp_norm_weight: Some(decoder_tensor_ref(&layer.mlp_norm_weight)?),
        mlp_norm_bias: Some(decoder_tensor_ref(&layer.mlp_norm_bias)?),
        mlp_fc1_weight: Some(decoder_tensor_ref(&layer.fc1_weight)?),
        mlp_fc1_bias: Some(decoder_tensor_ref(&layer.fc1_bias)?),
        mlp_fc2_weight: Some(decoder_tensor_ref(&layer.fc2_weight)?),
        mlp_fc2_bias: Some(decoder_tensor_ref(&layer.fc2_bias)?),
    })
}

fn decoder_tensor_ref(
    tensor: &WhisperGgufTensorBinding,
) -> Result<WhisperDecoderGraphTensorRef, WhisperGgmlExecutorError> {
    let tensor_num_elements = tensor.metadata.num_elements().ok_or_else(|| {
        WhisperGgmlExecutorError::DecoderWeightsMissing {
            reason: format!(
                "decoder tensor '{}' has overflowing element count for dims {:?}",
                tensor.resolved_name, tensor.metadata.dims
            ),
        }
    })?;
    let tensor_num_elements = usize::try_from(tensor_num_elements).map_err(|_| {
        WhisperGgmlExecutorError::DecoderWeightsMissing {
            reason: format!(
                "decoder tensor '{}' element count {} does not fit usize",
                tensor.resolved_name, tensor_num_elements
            ),
        }
    })?;
    Ok(WhisperDecoderGraphTensorRef {
        tensor_name: tensor.resolved_name.clone(),
        tensor_num_elements,
        source_ggml_type: tensor.metadata.ggml_type,
        dims: tensor.metadata.dims.clone(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WhisperDecoderStepPlanCacheBase {
    metadata: WhisperDecoderGraphMetadata,
    encoder_frames: usize,
    encoder_hidden_size: usize,
}

impl WhisperDecoderStepPlanCacheBase {
    fn input_shape(&self, token_count: usize) -> WhisperDecoderGraphInputShape {
        WhisperDecoderGraphInputShape {
            token_count,
            encoder_frames: self.encoder_frames,
            hidden_size: self.encoder_hidden_size,
        }
    }
}

fn emit_encoder_hidden_probe_trace(encoder_hidden: &[f32], frames: usize, hidden: usize) {
    if std::env::var_os("OPENASR_WHISPER_GGML_TRACE_ENCODER").is_none() {
        return;
    }
    emit_tensor_probe_trace("encoder_probe", "hidden", encoder_hidden, frames, hidden);
}

fn emit_tensor_probe_trace(
    stage: &str,
    event: &str,
    sequence_hidden: &[f32],
    frames: usize,
    hidden: usize,
) {
    let sequence_items = sequence_hidden
        .iter()
        .take(12)
        .map(|value| format!("{value:.6}"))
        .collect::<Vec<_>>()
        .join(",");
    let hidden_by_seq =
        transpose_sequence_hidden_to_hidden_sequence(sequence_hidden, frames, hidden);
    let hidden_items = hidden_by_seq
        .iter()
        .take(12)
        .map(|value| format!("{value:.6}"))
        .collect::<Vec<_>>()
        .join(",");
    let (min, max, sum_abs) = hidden_by_seq.iter().copied().fold(
        (f32::INFINITY, f32::NEG_INFINITY, 0.0_f32),
        |(min, max, sum_abs), value| (min.min(value), max.max(value), sum_abs + value.abs()),
    );
    let mean_abs = if hidden_by_seq.is_empty() {
        0.0
    } else {
        sum_abs / hidden_by_seq.len() as f32
    };
    eprintln!(
        "openasr_whisper_ggml_trace stage={stage} event={event} status=ok frames={frames} hidden={hidden} first_sequence_major={sequence_items} first_hidden_major={hidden_items} min={min:.6} max={max:.6} mean_abs={mean_abs:.6}"
    );
}

fn decode_generated_token_step_cap(
    max_target_positions: usize,
    initial_prompt_len: usize,
) -> Result<usize, WhisperGgmlExecutorError> {
    context_window_budget(max_target_positions, initial_prompt_len)
        .ok_or_else(|| WhisperGgmlExecutorError::DecoderGraphUnsupported {
            reason: format!(
                "decoder initial prompt len {initial_prompt_len} exhausts max_target_positions {max_target_positions}"
            ),
        })
        .map(|budget| budget.min(super::capacity::WHISPER_MAX_GENERATED_TOKENS))
}

fn validate_whisper_self_kv_schedule(
    decoder_state: Seq2SeqDecoderState,
    initial_prompt_len: usize,
    max_generated_tokens: usize,
) -> Result<(), WhisperGgmlExecutorError> {
    let required = crate::capacity::decode_schedule::greedy_self_kv_positions(
        initial_prompt_len,
        max_generated_tokens,
    )
    .map_err(|error| WhisperGgmlExecutorError::DecoderGraphUnsupported {
        reason: format!("whisper decode schedule is invalid: {error}"),
    })?;
    if required > decoder_state.self_attention.logical_positions {
        return Err(WhisperGgmlExecutorError::DecoderGraphUnsupported {
            reason: format!(
                "whisper greedy schedule requires {required} self-KV rows, planner supplied {}",
                decoder_state.self_attention.logical_positions
            ),
        });
    }
    Ok(())
}

/// Deterministic 64-bit PRNG (splitmix64) used only for the whisper
/// temperature-fallback ladder. A fixed seed makes a given re-decode identical
/// across runs, so the ladder's sampled trajectory is reproducible rather than
/// leaving a slice's transcript to GPU run-to-run flake.
struct WhisperDecodeSplitMix64 {
    state: u64,
}

impl WhisperDecodeSplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^ (value >> 31)
    }
    fn next_unit_f32(&mut self) -> f32 {
        // 53-bit scaled unit in f64 (exact), truncated to f32 (24 random bits),
        // then nipped into (1e-6, 1) so the Gumbel log-draw never sees log(0).
        let unit = (self.next_u64() >> 11) as f64 * (1.0f64 / (1u64 << 53) as f64);
        (unit as f32 + 1.0e-6).min(1.0f32 - 1.0e-7)
    }
}

/// Gumbel-max token sample over a logit row tempered by `temperature`. Returns
/// `None` when the row is empty (caller falls back to argmax). The Gumbel-max
/// trick samples from softmax(logits / temperature) without a second softmax
/// pass, and is the standard way to draw the temperature-tempered next token.
/// Logits are scaled in place (a single pass over the vocab row, negligible
/// next to the matmul that produced it).
fn whisper_sample_over_logits(
    rng: &mut WhisperDecodeSplitMix64,
    logits: &[f32],
    temperature: f32,
) -> Option<u32> {
    if logits.is_empty() {
        return None;
    }
    let inv_temperature = 1.0f32 / temperature;
    let mut best_index = 0usize;
    let mut best_key = f32::NEG_INFINITY;
    for (index, logit) in logits.iter().enumerate() {
        let key = logit * inv_temperature - rng.next_unit_f32().ln();
        if key > best_key {
            best_key = key;
            best_index = index;
        }
    }
    u32::try_from(best_index).ok()
}

fn small_float_cpu_decoder(
    config: GgmlCpuGraphConfig,
    weights: WhisperLoadedF16WeightMode,
    geometry: (usize, usize),
) -> bool {
    config.backend == GgmlCpuGraphBackend::Cpu
        && weights == WhisperLoadedF16WeightMode::LoadedView
        && matches!(geometry, (4, 384) | (6, 512))
}

// Only split, scheduled decoders need the narrower incremental team. A
// shared CPU owner uses the direct step pool and keeps the stage budget.
fn whisper_incremental_threads(
    config: GgmlCpuGraphConfig,
    weights: WhisperLoadedF16WeightMode,
    geometry: (usize, usize),
    requested: Option<usize>,
    env_override: bool,
) -> Option<usize> {
    if !small_float_cpu_decoder(config, weights, geometry)
        || !config.use_scheduler
        || config.n_threads != Some(4)
        || env_override
    {
        return None;
    }
    // Three workers helped Base after a four-thread prompt, but not after
    // an eight-thread prompt. Keep Tiny's default: three workers regressed
    // long-form character accuracy on that geometry.
    match requested {
        None if geometry == (6, 512) => Some(3),
        Some(8) => Some(4),
        _ => None,
    }
}

struct WhisperGreedyDecodeStepRunnerAdapter<'a> {
    incremental_threads: Option<usize>,
    execution: &'a WhisperGgmlExecutionMetadata,
    decoder_weights: &'a WhisperDecoderWeightSeam,
    trace: &'a WhisperGgmlTrace,
    decode_loop_start: Instant,
    decode_steps_completed: usize,
    decode_temperature: f32,
    decode_sample_seed: u64,
    plan_cache_base: WhisperDecoderStepPlanCacheBase,
    decoder_graph_config: WhisperDecoderGraphExecutionConfig,
    decoder_persistent_weights: &'a WhisperDecoderPersistentWeightCache,
    decoder_self_kv_state: WhisperDecoderSelfKvCacheState,
    decoder_reuse: &'a mut Option<Seq2SeqReusableDecodeGraph>,
    decoder_graph_runner: &'a mut GgmlCpuGraphRunner,
    reuse_mode: GgmlDecodeReuseMode,
    decoder_graph_input: WhisperDecoderGraphExecutionInput,
    decoder_step_input: WhisperDecoderStepSeamInput,
    decoder_tensor_cache: WhisperDecoderExecutionTensorCache,
    plan_by_token_count: BTreeMap<usize, Arc<WhisperDecoderGraphPlan>>,
    token_alignments: Vec<WhisperGeneratedTokenAlignment>,
    last_step_compute_evidence: Option<GgmlSelectionEvidenceRef>,
}

impl WhisperGreedyDecodeStepRunnerAdapter<'_> {
    fn plan_for_token_count(
        &mut self,
        token_count: usize,
    ) -> Result<WhisperDecoderStepPlanLookup, Seq2SeqGreedyDecodeError> {
        // Without decoder KV cache, token_count grows each step, so most plans are single-use.
        // This cache still avoids rebuild churn for repeated prefixes (e.g., retries/replays).
        if let Some(plan) = self.plan_by_token_count.get(&token_count) {
            return Ok(WhisperDecoderStepPlanLookup {
                plan: Arc::clone(plan),
                plan_cache_status: WhisperDecoderStepPlanCacheStatus::Hit,
                plan_build_ms: 0,
            });
        }
        let plan_build_start = Instant::now();
        let plan = build_whisper_decoder_graph_plan(
            self.plan_cache_base.metadata,
            &self.decoder_weights.graph_binding,
            &self.decoder_weights.graph_materialization,
            self.plan_cache_base.input_shape(token_count),
        )
        .map_err(map_decoder_graph_plan_error)
        .map_err(|error| Seq2SeqGreedyDecodeError::DecoderStepFailed {
            reason: error.to_string(),
        })?;
        let plan = Arc::new(plan);
        let plan_build_ms = plan_build_start.elapsed().as_millis();
        self.plan_by_token_count
            .insert(token_count, Arc::clone(&plan));
        Ok(WhisperDecoderStepPlanLookup {
            plan,
            plan_cache_status: WhisperDecoderStepPlanCacheStatus::Miss,
            plan_build_ms,
        })
    }
}

impl Seq2SeqGreedyDecodeStepExecutor for WhisperGreedyDecodeStepRunnerAdapter<'_> {
    fn decode_step_logits(
        &mut self,
        input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
        let step_start = Instant::now();
        let full_token_count = input
            .initial_prompt_tokens
            .len()
            .checked_add(input.generated_tokens.len())
            .ok_or_else(|| Seq2SeqGreedyDecodeError::DecoderStepFailed {
                reason: "decoder token_count overflows usize".to_string(),
            })?;
        self.decoder_graph_input.decoder_prefix_tokens.clear();
        let position_offset = if input.generated_tokens.is_empty() {
            self.decoder_graph_input
                .decoder_prefix_tokens
                .extend_from_slice(input.initial_prompt_tokens);
            0
        } else {
            let token = *input.generated_tokens.last().ok_or_else(|| {
                Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: "decoder generated token list is unexpectedly empty".to_string(),
                }
            })?;
            self.decoder_graph_input.decoder_prefix_tokens.push(token);
            full_token_count.checked_sub(1).ok_or_else(|| {
                Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: "decoder position offset underflows".to_string(),
                }
            })?
        };
        let graph_token_count = self.decoder_graph_input.decoder_prefix_tokens.len();
        self.decoder_step_input.step_index = input.step_index;
        self.decoder_step_input.position_offset = position_offset;
        if input.step_index == 0
            || input
                .step_index
                .is_multiple_of(WHISPER_GGML_TRACE_DECODE_STEP_INTERVAL)
        {
            self.trace.emit_decode_step_progress(
                "step_begin",
                input.step_index,
                full_token_count,
                self.decode_steps_completed,
                self.decode_loop_start,
            );
        }
        let plan_lookup_start = Instant::now();
        let plan_lookup = match self.plan_for_token_count(graph_token_count) {
            Ok(plan_lookup) => plan_lookup,
            Err(error) => {
                self.trace.emit_decode_step_metrics(
                    "err",
                    input.step_index,
                    full_token_count,
                    WhisperDecoderStepPlanCacheStatus::Miss.as_str(),
                    false,
                    plan_lookup_start.elapsed().as_millis(),
                    0,
                    0,
                    step_start.elapsed().as_millis(),
                    self.decode_loop_start,
                );
                return Err(Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: greedy_decode_message(&error),
                });
            }
        };
        if self.decoder_self_kv_state.next_position() != position_offset {
            return Err(Seq2SeqGreedyDecodeError::DecoderStepFailed {
                reason: format!(
                    "decoder self KV state mismatch: next_position={} position_offset={position_offset}",
                    self.decoder_self_kv_state.next_position()
                ),
            });
        }
        let logits_start = Instant::now();
        let use_reusable_graph = !input.generated_tokens.is_empty()
            && !self.decoder_graph_runner.uses_scheduler()
            && self
                .decoder_persistent_weights
                .supports_cross_attention_for_plan(plan_lookup.plan.as_ref())
            && !self.decoder_graph_config.collect_cross_attention
            && reusable_decode_graph_supported(self.reuse_mode);
        let step_logits = if use_reusable_graph {
            let token_id = *self
                .decoder_graph_input
                .decoder_prefix_tokens
                .first()
                .ok_or_else(|| Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: "decoder reusable step missing token".to_string(),
                })?;
            let graph_run_start = Instant::now();
            let output = run_whisper_decoder_reused_incremental_step_ggml_v0(
                self.decoder_reuse,
                self.decoder_graph_runner,
                self.decoder_persistent_weights,
                &self.decoder_self_kv_state,
                position_offset,
                plan_lookup.plan.as_ref(),
                token_id,
                &self.decoder_weights.tensor_source,
                self.decoder_graph_config,
                &mut self.decoder_tensor_cache,
            )
            .map_err(|error| {
                map_decoder_graph_execution_error(
                    WHISPER_DECODER_GRAPH_RUNNER_ID,
                    self.decoder_step_input.step_index,
                    graph_token_count,
                    error,
                )
            })
            .map_err(|error| Seq2SeqGreedyDecodeError::DecoderStepFailed {
                reason: error.to_string(),
            })?;
            let decoder_graph_run_ms = graph_run_start.elapsed().as_millis();
            if output.logits.len() != self.execution.vocab_size {
                return Err(Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: format!(
                        "runner '{WHISPER_DECODER_GRAPH_RUNNER_ID}' returned reusable logits width mismatch at step {}: got {}, expected {}",
                        self.decoder_step_input.step_index,
                        output.logits.len(),
                        self.execution.vocab_size
                    ),
                });
            }
            Ok(WhisperDecoderStepLogits {
                logits: output.logits,
                greedy_token_hint: Some(output.greedy_token),
                last_token_cross_attention_frame_probs: None,
                decoder_graph_run_ms,
                logits_ms: logits_start.elapsed().as_millis(),
                compute_evidence: output.compute_evidence,
            })
        } else {
            // Scope planning and compute together. The guard restores the
            // request budget even on error; the next graph rebinds it.
            let _step_threads = self
                .incremental_threads
                .filter(|_| !input.generated_tokens.is_empty() && graph_token_count == 1)
                .map(|n| {
                    crate::models::graph_runtime_config::install_request_inference_threads_override(
                        Some(n),
                    )
                });
            run_whisper_decoder_step_ggml_v0(
                self.execution,
                self.decoder_weights,
                plan_lookup.plan.as_ref(),
                &self.decoder_graph_input,
                self.decoder_graph_config,
                self.decoder_graph_runner,
                Some(self.decoder_persistent_weights),
                Some(&self.decoder_self_kv_state),
                &mut self.decoder_tensor_cache,
                &self.decoder_step_input,
            )
            .map_err(|error| Seq2SeqGreedyDecodeError::DecoderStepFailed {
                reason: error.to_string(),
            })
        };
        let step_logits = match step_logits {
            Ok(step_logits) => step_logits,
            Err(error) => {
                let logits_ms = logits_start.elapsed().as_millis();
                self.trace.emit_decode_step_metrics(
                    "err",
                    input.step_index,
                    full_token_count,
                    plan_lookup.plan_cache_status.as_str(),
                    plan_lookup.plan_cache_status == WhisperDecoderStepPlanCacheStatus::Hit,
                    plan_lookup.plan_build_ms,
                    logits_ms,
                    logits_ms,
                    step_start.elapsed().as_millis(),
                    self.decode_loop_start,
                );
                return Err(Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: error.to_string(),
                });
            }
        };
        if let (Some(token_id), Some(frame_probs)) = (
            input.generated_tokens.last().copied(),
            step_logits.last_token_cross_attention_frame_probs.clone(),
        ) {
            self.token_alignments.push(WhisperGeneratedTokenAlignment {
                token_id,
                frame_probs,
            });
        }
        self.decoder_self_kv_state.advance(graph_token_count);
        self.decode_steps_completed = self.decode_steps_completed.saturating_add(1);
        self.trace.emit_decode_step_metrics(
            "ok",
            input.step_index,
            full_token_count,
            plan_lookup.plan_cache_status.as_str(),
            plan_lookup.plan_cache_status == WhisperDecoderStepPlanCacheStatus::Hit,
            plan_lookup.plan_build_ms,
            step_logits.decoder_graph_run_ms,
            step_logits.logits_ms,
            step_start.elapsed().as_millis(),
            self.decode_loop_start,
        );
        if self
            .decode_steps_completed
            .is_multiple_of(WHISPER_GGML_TRACE_DECODE_STEP_INTERVAL)
        {
            self.trace.emit_decode_step_progress(
                "step_progress",
                input.step_index,
                full_token_count,
                self.decode_steps_completed,
                self.decode_loop_start,
            );
        }
        self.last_step_compute_evidence = step_logits.compute_evidence;
        // At temperature 0 the step is pure argmax (the graph's own hint), so a
        // non-ladder decode is byte-identical to it. Only the temperature-
        // fallback ladder samples: draw the next token from the full host logit
        // row with a seeded Gumbel-max (see `whisper_sample_decoded_token`). The
        // shared driver's host-row fast path consumes this hint directly, so the
        // sample flows through without touching the argmax path.
        let greedy_token_hint = if self.decode_temperature > 0.0 {
            let mut rng = WhisperDecodeSplitMix64 {
                state: self
                    .decode_sample_seed
                    .wrapping_add(input.step_index as u64),
            };
            whisper_sample_over_logits(&mut rng, &step_logits.logits, self.decode_temperature)
                .or(step_logits.greedy_token_hint)
        } else {
            step_logits.greedy_token_hint
        };
        Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
            logits: step_logits.logits,
            greedy_token_hint,
        })
    }

    fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.last_step_compute_evidence.take()
    }
}

/// Seed base for the temperature-fallback ladder's per-rung PRNG. The seed is
/// fixed (not wall-clock) so a given slice's fallback trajectory reproduces
/// across runs instead of leaving the recovered text to GPU run-to-run flake.
const WHISPER_TEMPERATURE_LADDER_BASE_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// The temperature ladder run when a temperature-0 decode is cut short by the
/// degenerate-repetition guard: whisper-timestamped's fallback ladders the
/// temperature up by 0.2 until the repetition attractor breaks at 1.0.
const WHISPER_TEMPERATURE_LADDER: [f32; 4] = [0.2, 0.4, 0.7, 1.0];

/// Env opt-out (defaults on). Set to disable the guard-triggered fallback and
/// restore the original temperature-0-only behavior, so a regression can be
/// isolated to the ladder on a problem machine without a rebuild.
fn whisper_temperature_ladder_enabled() -> bool {
    std::env::var_os("OPENASR_WHISPER_DISABLE_TEMPERATURE_LADDER").is_none()
}

/// Env opt-in (defaults off). When set, the temperature ladder also prints
/// each round's full text and the carried initial prompt, so a
/// longform slice's round-by-round behavior (which round recovered speech,
/// which one hallucinated) can be read directly from stderr. The summary
/// `round_completed` lines stay on always; this adds the payloads.
fn whisper_ladder_debug_enabled() -> bool {
    std::env::var_os("OPENASR_WHISPER_DEBUG_LADDER").is_some()
}

/// Env opt-out (defaults on) for the guard-trip race's standing-stub
/// refinement (see [`whisper_ladder_guard_trip_race_terms`]). Against a
/// standing guard-cut stub -- one whose placed words reach the window end --
/// the content-disagreement escape's span excess is measured against the
/// stub's loop-inflated span, so it rewards a round whose cross-attention
/// merely tiles the window the stub's loop already claims instead of
/// recovering audio the stub abandoned. With the gate on, a standing stub
/// yields only to a same-loop extension (the trifecta); a stub that abandons
/// its tail keeps the escape. Set to `0`/`off`/`false`/`no` (or empty) to
/// restore the pre-refinement gate.
fn whisper_ladder_standing_stub_gate_enabled() -> bool {
    std::env::var("OPENASR_WHISPER_LADDER_STANDING_STUB_GATE")
        .ok()
        .map(|value| {
            let normalized = value.trim().to_ascii_lowercase();
            !normalized.is_empty() && !matches!(normalized.as_str(), "0" | "false" | "off" | "no")
        })
        .unwrap_or(true)
}

/// Guard-trip-aware span race (C1): when the ladder incumbent is guard-cut,
/// its evidence span is loop-inflated by construction, so a clean challenger
/// takes the window only on placed-word merit -- the same repeated phrase at
/// an equal-or-higher copy count with a covering frontier (a same-loop
/// extension), or clearly more audio with different content. Every other hand
/// keeps the stub, which holds the transcript's placed copies. See the race
/// site for the full condition and its log lines.
///
/// `standing_stub_gate` refines the content-disagreement hand: when the stub
/// stands (its placed words reach the window end), the window is already
/// claimed, so a span excess over the loop-inflated stub span is not evidence
/// of recovered audio and only the same-loop extension may take the window.
/// A non-standing stub abandons its tail, where the escape still applies.
fn whisper_ladder_guard_trip_race_terms(
    inc_frontier: Option<f32>,
    cand_frontier: Option<f32>,
    inc_repeat: Option<((String, String), usize)>,
    cand_repeat: Option<((String, String), usize)>,
    inc_evidence_secs: Option<f32>,
    cand_evidence_secs: Option<f32>,
    inc_trip_ngram_len: Option<usize>,
    audio_duration_seconds: f32,
    standing_stub_gate: bool,
) -> WhisperLadderGuardTripRace {
    let frontier_covers = inc_frontier
        .zip(cand_frontier)
        .is_some_and(|(inc_frontier, cand_frontier)| cand_frontier >= inc_frontier);
    // Both sides must repeat the SAME modal phrase for the copy counts to be
    // comparable: the denial protects a stub whose loop the challenger
    // under-transcribes, not a stub whose loop the challenger never attempted
    // (a music-loop stub against non-repeating filler disagrees about the
    // audio itself -- the span race decides that case, and a one-sided repeat
    // count would defend hallucinations).
    let same_phrase = inc_repeat
        .as_ref()
        .zip(cand_repeat.as_ref())
        .is_some_and(|(inc_repeat, cand_repeat)| inc_repeat.0 == cand_repeat.0);
    let copies_not_lower = cand_repeat.map(|repeat| repeat.1).unwrap_or(0)
        >= inc_repeat.map(|repeat| repeat.1).unwrap_or(0);
    // Whether the challenger clearly covers more audio than the stub (past
    // the progress margin, on measured spans both sides). A tied or
    // unmeasurable span pair carries no coverage verdict at all -- in
    // particular the length tie-break hands windows to long zero-span
    // filler, which must never take a guard-stub's window on text length.
    let exceeds = cand_evidence_secs
        .zip(inc_evidence_secs)
        .is_some_and(|(cand_span, inc_span)| {
            cand_span > inc_span + WHISPER_LADDER_EVIDENCE_PROGRESS_MIN_SECONDS
        });
    // Whether the stub's placed words reach the window end (within the
    // tail-shortfall band): the stub claims the whole window, so a span tie
    // is about who renders it. A stub that abandons its tail has no standing
    // to keep the window on a tie. Reuses the tail-coverage band, no new
    // constant.
    let stub_stands = inc_frontier.is_some_and(|frontier| {
        frontier + WHISPER_LADDER_TAIL_COVERAGE_MIN_SECONDS >= audio_duration_seconds.max(0.0)
    });
    // Whether the stub tripped on a phrase-scale cycle (see
    // [`WHISPER_LADDER_GUARD_TRIP_MIN_PHRASE_NGRAM_LEN`]): stutter-scale
    // loops defer to the raw race on a span tie.
    let stub_phrase_scale =
        inc_trip_ngram_len.is_some_and(|len| len >= WHISPER_LADDER_GUARD_TRIP_MIN_PHRASE_NGRAM_LEN);
    let trifecta = same_phrase && frontier_covers && copies_not_lower;
    // A challenger that clearly covers more audio with different content wins
    // on the span race's own terms: content disagreement is not this gate's
    // business. The standing-stub gate voids that hand when the stub stands:
    // the excess is then measured against the stub's loop-inflated span, and a
    // challenger whose attention merely tiles the same window (its own span
    // equally diffuse over the unvoiced tail) is not transcribing audio the
    // stub abandoned -- the window is already claimed by the stub's placed
    // words. A standing stub yields only to its own loop, extended; a stub
    // that abandons its tail keeps the escape.
    let content_disagreement = exceeds && !same_phrase && (!standing_stub_gate || !stub_stands);
    let deny =
        !content_disagreement && !trifecta && (exceeds || (stub_stands && stub_phrase_scale));
    WhisperLadderGuardTripRace {
        frontier_covers,
        same_phrase,
        copies_not_lower,
        exceeds,
        content_disagreement,
        stub_stands,
        stub_phrase_scale,
        deny,
    }
}

/// The verdict of [`whisper_ladder_guard_trip_race_terms`] for one guard-trip
/// race, with every term kept for the race log lines. Pure so the gate is
/// unit-testable without a decoder.
struct WhisperLadderGuardTripRace {
    frontier_covers: bool,
    same_phrase: bool,
    copies_not_lower: bool,
    exceeds: bool,
    content_disagreement: bool,
    stub_stands: bool,
    stub_phrase_scale: bool,
    deny: bool,
}

/// Minimum consecutive-token block that may be collapsed by the tail-repeat
/// pass. Below this, a repeated tail is treated as genuine backchannel /
/// stutter ("hoo-ah hoo-ah", "um um um") and left untouched; the no-speech
/// hallucination shape is a full clause (a sentence or more) emitted twice.
const WHISPER_TAIL_REPEAT_MIN_BLOCK_TOKENS: usize = 6;

/// Env opt-out (defaults on). Collapse a window whose decoded text ends with a
/// long clause emitted back-to-back at its tail (the no-speech tail-repeat
/// hallucination) to the first copy, so the duplicated words stop dragging the
/// transcript (and their phantom timestamps) past the real speech.
fn whisper_tail_repeat_collapse_enabled() -> bool {
    std::env::var_os("OPENASR_WHISPER_DISABLE_TAIL_REPEAT_COLLAPSE").is_none()
}

/// Minimum dB by which the kept run's audio must exceed the removed run's for
/// the collapse to fire (the removed span is "silence" while the kept copy is
/// the real speech). A no-speech tail hallucination sits near the window's
/// ambient level, well below the real-speech first copy. A genuine repeated
/// line sits at the same level as its first copy (ratio ~1, ~0 dB) and is
/// refused. 3 dB (~1.4x amplitude) is the low end of the measured gap; it
/// stays comfortably below a real speech repeat while above the no-speech
/// attractor's ambient-vs-speech margin.
const WHISPER_TAIL_REPEAT_MIN_SILENCE_DB: f32 = 3.0;

/// A decode ended cleanly (a stop token, not a guard-cut or the token budget).
/// Only such decodes can have "finished" hallucinated text: a guard-cut window
/// is already a prefix salvage and a budget-cut one may resume in the next
/// slice, so neither is collapsed here.
fn whisper_stop_reason_is_stop_token(stop_reason: &Seq2SeqGreedyDecodeStopReason) -> bool {
    matches!(stop_reason, Seq2SeqGreedyDecodeStopReason::StopToken)
}

/// A pending tail-repeat collapse: the kept (first-copy) span and the removed
/// (second-copy) span, both as half-open `[lo, hi)` index ranges into the
/// generated token sequence. The removed span is the block to splice out;
/// the kept span is the surviving span used as the acoustic reference.
#[derive(Debug)]
struct WhisperRepeatedBlockRemoval {
    kept_range: (usize, usize),
    removed_range: (usize, usize),
}

/// The tail-repeat collapse candidate for the generated tokens, or `None`
/// when the window's tail is not a repeated long block. Two shapes are
/// matched:
///
/// 1. Cross-run: the final text run is verbatim-equal to the run immediately
///    before it, and each run has at least `WHISPER_TAIL_REPEAT_MIN_BLOCK_TOKENS`
///    tokens. This is the no-speech tail-repeat hallucination shape in which
///    the model emits a long clause as one `<|start|> text <|end|>` segment and
///    then re-emits it as a second `<|start|> text <|end|>` segment. Kept span
///    is the first run, removed span is the second.
/// 2. Same-run: the final text run's tail is a verbatim 2x of itself. A
///    sub-shape where both copies fell into the same run (the mid-segment
///    timestamp got suppressed or was not emitted). Kept span is the first
///    half of the run, removed span is the second half.
fn whisper_repeated_block_removal(
    tokens: &[u32],
    is_timestamp: &dyn Fn(u32) -> bool,
) -> Option<WhisperRepeatedBlockRemoval> {
    let runs = text_token_runs(tokens, is_timestamp);
    if runs.len() >= 2 {
        let (lo_prev, hi_prev) = runs[runs.len() - 2];
        let (lo_last, hi_last) = runs[runs.len() - 1];
        let m_prev = hi_prev.saturating_sub(lo_prev).saturating_add(1);
        let m_last = hi_last.saturating_sub(lo_last).saturating_add(1);
        if m_last >= WHISPER_TAIL_REPEAT_MIN_BLOCK_TOKENS
            && m_prev == m_last
            && tokens[lo_prev..=hi_prev] == tokens[lo_last..=hi_last]
        {
            return Some(WhisperRepeatedBlockRemoval {
                kept_range: (lo_prev, hi_prev.saturating_add(1)),
                removed_range: (lo_last, hi_last.saturating_add(1)),
            });
        }
    }
    let (lo, hi) = *runs.last()?;
    let m = hi.saturating_sub(lo).saturating_add(1);
    if m < 2 * WHISPER_TAIL_REPEAT_MIN_BLOCK_TOKENS {
        return None;
    }
    let run = &tokens[lo..=hi];
    let mut n = m / 2;
    while n >= WHISPER_TAIL_REPEAT_MIN_BLOCK_TOKENS {
        if run[m - 2 * n..m - n] == run[m - n..m] {
            let kept_start = lo;
            let kept_end = lo.saturating_add(n);
            let removed_start = hi.saturating_sub(n).saturating_add(1);
            let removed_end = hi.saturating_add(1);
            return Some(WhisperRepeatedBlockRemoval {
                kept_range: (kept_start, kept_end),
                removed_range: (removed_start, removed_end),
            });
        }
        n -= 1;
    }
    None
}

/// Acoustic gate for the tail-repeat collapse: fire only when the removed
/// span's audio is a clear no-speech level, at least
/// [`WHISPER_TAIL_REPEAT_MIN_SILENCE_DB`] below the kept span's audio. A
/// genuine repeated line sits at the same real-speech level as its first
/// copy, so its audio is not below the gate and the collapse is refused.
///
/// Returns `false` when no envelope is available (non-CrossAttention mode)
/// or the comparison is not possible, which degrades to leaving the decode
/// unchanged (the safe direction).
///
/// Each repeat run is bracketed by the decoded timestamp tokens that
/// separated it from its neighbor, so [`run_frame_bounds`] gives a reliable
/// per-run encoder-frame band at 0.02 s/frame -- the same rate as `rms_frames`
/// (320 samples at 16 kHz). The band's audio level is the RMS envelope mean
/// over it. Using the explicit timestamp tokens (not the cross-attention of
/// the text tokens) matters: the hallucinated copy's text attention is
/// diffuse and cannot be trusted to locate its audio, but the timestamp tokens
/// still place it where the model believes it spoke.
fn whisper_tail_repeat_acoustic_gate(
    removal: &WhisperRepeatedBlockRemoval,
    tokenizer: &WhisperTokenizer,
    tokens: &[u32],
    rms_frames: Option<&[f32]>,
) -> bool {
    let Some(rms) = rms_frames else {
        return false;
    };
    if rms.len() < 4 {
        return false;
    }
    // Each run of the cross-run shape is bracketed by decoded timestamp tokens
    // (that is exactly what separates the two runs), so `run_frame_bounds`
    // gives a reliable [start, end) encoder-frame band per run at 0.02 s/frame
    // -- the same rate as `rms`. The band's audio level is the RMS envelope
    // mean over that band. Using the explicit timestamp tokens (not the
    // cross-attention of the text tokens) matters: the hallucinated copy's text
    // attention is diffuse and cannot be trusted to locate its audio, but the
    // timestamp tokens still place it where the model believes it spoke.
    let Some(timestamp_begin) = tokenizer.first_timestamp_token_id() else {
        return false;
    };
    // The encoder always has 1500 frames but `rms` covers only the clip's real
    // length at 0.02 s/frame, so resolve bands in the 1500-frame space and
    // scale them into `rms` indices.
    const ENCODER_FRAME_RESOLUTION: usize = 1500;
    // `rms` covers the clip's real length at 0.02 s/frame while the encoder
    // always has 1500 frames, so a 1500-frame band scales into `rms` indices.
    let scale = rms.len() as f64 / ENCODER_FRAME_RESOLUTION as f64;
    // RMS envelope level of a contiguous text-token range `[lo, hi]` (inclusive)
    // from the envelope frames its decoded timestamps place it on. Each run is
    // bracketed by `<|start|>/<|end|>` timestamp tokens; a token range that is
    // only a part of its run (the within-run shape, where both copies share one
    // bracket) gets the sub-band proportional to its token share, so the first
    // and second copy read their own audio instead of both reading the run.
    let is_ts = |id: u32| id >= timestamp_begin;
    let runs = text_token_runs(tokens, &is_ts);
    let level_of = |lo: usize, hi: usize| -> Option<f32> {
        let (rlo, rhi) = runs
            .iter()
            .copied()
            .find(|&(rlo, rhi)| rlo <= lo && hi <= rhi)?;
        let (run_start, run_end) = run_frame_bounds(
            rlo,
            rhi,
            tokens,
            Some(timestamp_begin),
            ENCODER_FRAME_RESOLUTION,
        )?;
        if run_end <= run_start {
            return None;
        }
        let run_tokens = rhi.saturating_sub(rlo).saturating_add(1) as f64;
        let run_width = (run_end - run_start) as f64;
        let lo_frac = lo.saturating_sub(rlo) as f64 / run_tokens;
        let hi_frac = hi.saturating_sub(rlo).saturating_add(1) as f64 / run_tokens;
        let band_start = run_start + (lo_frac * run_width) as usize;
        let band_end = run_start + (hi_frac * run_width) as usize;
        let start = (band_start as f64 * scale).round() as usize;
        let end = (band_end as f64 * scale).round() as usize;
        let start = start.min(rms.len());
        let end = end.clamp(start, rms.len());
        if end <= start {
            return None;
        }
        let window = &rms[start..end];
        let level = (window.iter().map(|v: &f32| v * v).sum::<f32>() / window.len() as f32).sqrt();
        (level > 0.0 && level.is_finite()).then_some(level)
    };
    let (kept_level, removed_level) = (
        level_of(removal.kept_range.0, removal.kept_range.1.saturating_sub(1)),
        level_of(
            removal.removed_range.0,
            removal.removed_range.1.saturating_sub(1),
        ),
    );
    let (kept_level, removed_level) = match (kept_level, removed_level) {
        (Some(a), Some(b)) => (a, b),
        _ => return false,
    };
    let margin_db = 20.0_f32 * (kept_level / removed_level.max(1e-9_f32)).log10();
    if std::env::var_os("OPENASR_WHISPER_DEBUG_TAIL_REPEAT").is_some() {
        eprintln!(
            "openasr_whisper_ggml_executor stage=tail_repeat event=acoustic_gate kept_rms={:.5} removed_rms={:.5} margin_db={:.2} fire={}",
            kept_level,
            removed_level,
            margin_db,
            margin_db >= WHISPER_TAIL_REPEAT_MIN_SILENCE_DB
        );
    }
    margin_db >= WHISPER_TAIL_REPEAT_MIN_SILENCE_DB
}

/// Splice out the half-open index range `[start, end)` in place. Used to drop
/// the repeated block from any parallel vector (tokens, probabilities,
/// alignments) while keeping the run's first copy, the prefix, and the
/// trailing `<|end|>` timestamp the run was bracketed by.
fn splice_out_range<T>(v: &mut Vec<T>, start: usize, end: usize) {
    if start < end {
        v.drain(start..end);
    }
}

/// Collapse a clean-stop window's repeated tail (see
/// [`whisper_tail_repeat_collapse_enabled`]): splice the repeated block out of
/// the generated tokens, the per-token probabilities, the cross-attention
/// alignments (all parallel to the tokens), and re-derive the text. The
/// trailing `<|end|>` that closes the run brackets one less frame, so the run's
/// DTW band tightens to the first copy without touching the band math.
///
/// Gated on the acoustic evidence: only fires when [`whisper_tail_repeat_acoustic_gate`]
/// confirms the removed span's audio is a clear no-speech level below the kept
/// span's. No acoustic envelope (non-CrossAttention mode or missing rms frames)
/// degrades to a no-op, so the gate is fail-safe.
fn whisper_collapse_repeated_decode_tail(
    tokenizer: &WhisperTokenizer,
    decode: &mut Seq2SeqGreedyDecodeResult,
    token_alignments: &mut Vec<WhisperGeneratedTokenAlignment>,
    word_audio_rms_frames: Option<&[f32]>,
) -> Result<bool, WhisperGgmlExecutorError> {
    if !whisper_tail_repeat_collapse_enabled()
        || !whisper_stop_reason_is_stop_token(&decode.stop_reason)
        || decode.generated_tokens.is_empty()
    {
        return Ok(false);
    }
    let is_timestamp = |token_id: u32| {
        tokenizer
            .first_timestamp_token_id()
            .is_some_and(|begin| token_id >= begin)
    };
    let Some(removal) = whisper_repeated_block_removal(&decode.generated_tokens, &is_timestamp)
    else {
        return Ok(false);
    };
    if !whisper_tail_repeat_acoustic_gate(
        &removal,
        tokenizer,
        &decode.generated_tokens,
        word_audio_rms_frames,
    ) {
        return Ok(false);
    }
    let (start, end) = removal.removed_range;
    let token_count = decode.generated_tokens.len();
    let drop = end - start;
    // The parallel vectors are 1:1 with the tokens in the word-timestamp path;
    // splice them at the same range only when their length matches, so a partial
    // alignment row (cross-attention not collected) degrades to a tokens-only
    // collapse instead of an out-of-bounds splice.
    if decode.generated_probabilities.len() == token_count {
        splice_out_range(&mut decode.generated_probabilities, start, end);
    }
    if token_alignments.len() == token_count {
        splice_out_range(token_alignments, start, end);
    }
    splice_out_range(&mut decode.generated_tokens, start, end);
    let text = tokenizer
        .decode_text_token_ids(&decode.generated_tokens)
        .map_err(
            |error| WhisperGgmlExecutorError::DecoderInvalidTokenDecode {
                reason: format!("whisper tail-repeat collapse token decode failed: {error}"),
            },
        )?;
    decode.text = text;
    let kept_tokens = token_count.saturating_sub(drop);
    eprintln!(
        "openasr_whisper_ggml_executor stage=decode_loop event=tail_repeat_collapse status=collapsed start={start} end={end} dropped_tokens={drop} kept_tokens={kept_tokens}"
    );
    Ok(true)
}

/// Env opt-out (defaults on) for the degenerate-tail-run splice. See
/// [`whisper_splice_degenerate_tail_run`].
fn whisper_degenerate_tail_run_splice_enabled() -> bool {
    std::env::var_os("OPENASR_WHISPER_DISABLE_DEGENERATE_TAIL_RUN_SPLICE").is_none()
}

/// Debug env: log the final run's placed-word span, bracket band, and
/// collapse/silence verdict for every clean-stop decode, so a deployment can
/// trace why a tail run was (or was not) spliced.
fn whisper_degenerate_tail_run_debug() -> bool {
    std::env::var_os("OPENASR_WHISPER_DEBUG_DEGENERATE_TAIL").is_some()
}

/// Minimum number of placed words in the final text run before it is
/// removable as a degenerate tail. One placed word is a single attention
/// point, and a short closing word parked at the window edge is
/// indistinguishable from a placement artifact; two or more independent
/// words all folded onto one instant is the hallucination's signature, since
/// real words, even at the fastest tempo, occupy distinct 0.02 s frames.
const WHISPER_DEGENERATE_TAIL_MIN_WORDS: usize = 2;

/// Share of the run's decoded bracket band the placed-word span may occupy
/// before it stops counting as collapsed. The band is the
/// `<|start|>`..`<|end|>` window the run's audio should sit in, so a real
/// run's words take a visible fraction of it, while a no-speech run's
/// diffuse cross-attention folds every word onto one point in or at the
/// band's edge.
const WHISPER_DEGENERATE_TAIL_SPAN_FRACTION: f64 = 0.1;

/// Absolute floor, in seconds, below the placed-word span must stay to count
/// as collapsed when the decoded bracket itself degenerates (a zero-width
/// band leaves the fraction gate nothing to compare against): the floor
/// matches the 0.02 s frame resolution and the 0.1 s window pad the DTW pass
/// applies to every word.
const WHISPER_DEGENERATE_TAIL_SPAN_MIN_SECONDS: f64 = 0.1;

/// Padding, in seconds, added on each side of the placed-word span when
/// judging the audio envelope for the no-speech verdict: a hallucinated
/// run's words carry no energy where they are placed, so the audio over the
/// span plus its own placement margin must be silence.
const WHISPER_DEGENERATE_TAIL_REGION_PAD_SECONDS: f64 = 0.15;

/// Layer (a) of the degenerate-tail gate: whether the final run's placed-word
/// span collapses relative to its decoded bracket band. The span is measured
/// over the PLACED words (`max(end) - min(start)`, after the DTW center fold
/// and the word-window pad), and a band of width `band_seconds` tolerates a
/// collapsed span below `max(SPAN_MIN_SECONDS, SPAN_FRACTION * band)`. A
/// short real closing run is exactly span-collapsed by this measure on a
/// wide band, so this is only the shape gate: the splice additionally
/// requires the acoustic verdict of [`whisper_degenerate_tail_region_silence`].
fn whisper_degenerate_tail_span_collapsed(span_seconds: f64, band_seconds: f64) -> bool {
    let tolerance = WHISPER_DEGENERATE_TAIL_SPAN_MIN_SECONDS
        .max(WHISPER_DEGENERATE_TAIL_SPAN_FRACTION * band_seconds.max(0.0));
    span_seconds < tolerance
}

/// Layer (b) of the degenerate-tail gate: the acoustic verdict for the span
/// of the final run, from the slice-local RMS envelope. Reuses the DTW onset
/// floor: the threshold is the envelope's median frame RMS times
/// `10^(WHISPER_DTW_ONSET_FLOOR_MARGIN_DB / 20)` (a speech level that adapts
/// to the recording's own floor), and a sustained speech run is
/// `WHISPER_DTW_ONSET_SUSTAIN_FRAMES` consecutive 0.02 s frames at or above
/// it anywhere in the window-clipped region.
///
/// Returns `Some(false)` only when a region of at least four frames is
/// confirmed silent; `Some(true)` when a sustained speech run sits in the
/// region; and `None` when the envelope is missing or unusable, or the
/// region clips down to fewer than four frames, in which case silence cannot
/// be confirmed and the splice refuses (fail-open: the run stays).
fn whisper_degenerate_tail_region_silence(
    levels: Option<&[f32]>,
    region_start_seconds: f64,
    region_end_seconds: f64,
    duration_seconds: f64,
) -> Option<bool> {
    let levels = levels?;
    if levels.len() < 4 || duration_seconds <= 0.0 {
        return None;
    }
    let seconds_per_frame = WHISPER_DTW_ENVELOPE_FRAME_COUNT as f64 / WHISPER_SAMPLE_RATE_HZ as f64;
    let mut ranked: Vec<f64> = levels.iter().map(|sample| f64::from(*sample)).collect();
    ranked.sort_by(f64::total_cmp);
    let noise_floor = ranked[ranked.len() / 2];
    if !(noise_floor > 0.0 && noise_floor.is_finite()) {
        return None;
    }
    let threshold = noise_floor * 10.0_f64.powf(WHISPER_DTW_ONSET_FLOOR_MARGIN_DB / 20.0);
    let start_s = region_start_seconds.max(0.0).min(duration_seconds);
    let end_s = region_end_seconds.max(start_s).min(duration_seconds);
    // The placed words are already clamped to [0, duration], so the region
    // clips inside the window; the indices are clamped into the frame array
    // anyway, letting the window-length guard below bail the verdict rather
    // than overrun a slice envelope that is shorter than the decoded window
    // edge maps to.
    let last_frame = levels.len() - 1;
    let frame_start = ((start_s / seconds_per_frame) as usize).min(last_frame);
    let frame_end = ((end_s / seconds_per_frame) as usize)
        .min(last_frame)
        .max(frame_start + 1);
    if frame_end - frame_start < 4 {
        return None;
    }
    let mut consecutive = 0usize;
    for &sample in &levels[frame_start..frame_end] {
        if f64::from(sample) >= threshold {
            consecutive += 1;
            if consecutive >= WHISPER_DTW_ONSET_SUSTAIN_FRAMES {
                return Some(true);
            }
        } else {
            consecutive = 0;
        }
    }
    Some(false)
}

/// Layer (b) of the unvoiced tail-echo gate, the dense-window flank of the
/// shared sibling test above: whether the echo region's loud quarter (75th
/// percentile frame RMS) sits below the window's own loud quarter scaled by
/// [`WHISPER_TAIL_ECHO_UNVOICED_FRACTION`].
///
/// The sibling test anchors "speech" to the window MEDIAN plus 5 dB; in a
/// dense-speech window the median is itself at speech level, so that anchor
/// sits above a genuine utterance's peak and reads voiced speech as silence
/// (a real fourth "I like beans!" measured below median+5dB). The window's
/// p75 is its typical CONTENT level, and the comparison is scale-free in
/// either mix: an unvoiced echo region rides far below the window's content
/// (measured 0.18x on the bibi slice), while a genuine repeated word rides
/// at it (measured 0.77x). Same fail-open contract as the sibling: `None`
/// when the envelope is missing or the region clips down, and the splice
/// refuses it.
fn whisper_tail_echo_region_unvoiced(
    levels: Option<&[f32]>,
    region_start_seconds: f64,
    region_end_seconds: f64,
    duration_seconds: f64,
) -> Option<bool> {
    let levels = levels?;
    if levels.len() < 4 || duration_seconds <= 0.0 {
        return None;
    }
    let seconds_per_frame = WHISPER_DTW_ENVELOPE_FRAME_COUNT as f64 / WHISPER_SAMPLE_RATE_HZ as f64;
    let last_frame = levels.len() - 1;
    let start_s = region_start_seconds.max(0.0).min(duration_seconds);
    let end_s = region_end_seconds.max(start_s).min(duration_seconds);
    let frame_start = ((start_s / seconds_per_frame) as usize).min(last_frame);
    let frame_end = ((end_s / seconds_per_frame) as usize)
        .min(last_frame)
        .max(frame_start + 1);
    if frame_end - frame_start < 4 {
        return None;
    }
    let mut window: Vec<f64> = levels.iter().map(|sample| f64::from(*sample)).collect();
    window.sort_by(f64::total_cmp);
    let window_p75 = window[(window.len() * 3 / 4).min(window.len().saturating_sub(1))];
    if !(window_p75 > 0.0 && window_p75.is_finite()) {
        return None;
    }
    let mut region: Vec<f64> = levels[frame_start..frame_end]
        .iter()
        .map(|sample| f64::from(*sample))
        .collect();
    region.sort_by(f64::total_cmp);
    let region_p75 = region[(region.len() * 3 / 4).min(region.len().saturating_sub(1))];
    Some(region_p75 < window_p75 * WHISPER_TAIL_ECHO_UNVOICED_FRACTION)
}

/// Splice the decode's degenerate final text run out of the generated tokens,
/// the parallel probabilities, and the cross-attention alignments, re-derive
/// the text, and drop the run's placed words from `words` (its half-open word
/// range comes from `run_word_ranges`, the ranges the cross-attention word
/// pass reported paired 1:1 with the token stream's text runs, in order).
/// Same splice mechanics as the tail-repeat collapse above.
///
/// A no-speech hallucinated tail has a two-layer signature, and BOTH layers
/// must agree before anything is dropped:
/// (a) the final run's two or more placed words all fold onto one instant,
///     so their placed-word span is a small fraction of the run's decoded
///     bracket band ([`whisper_degenerate_tail_span_collapsed`]); and
/// (b) the audio under that span is silence: no sustained speech run in the
///     slice-local envelope over the span plus its placement margin
///     ([`whisper_degenerate_tail_region_silence`]).
///
/// That is the shape the no-speech attractor produces on trailing silence:
/// the timestamp head emits a clean wide bracket and the decode ends on an
/// honest stop token (no loop for the n-gram repeat guard to trip on), the
/// text head emits a single clause (no verbatim second copy for the
/// tail-repeat collapse to fold), and the words' diffuse cross-attention
/// folds the clause onto one window-edge instant, surfacing downstream as a
/// chain of zero-length words. Both layers are needed: a genuinely short
/// closing run is exactly span-collapsed on a wide band, and only the
/// envelope separates real audio from the hallucination.
///
/// Gated like the tail-repeat collapse on a clean STOP-token decode: a
/// guard-cut final run is a retained loop prefix that the next slice may
/// continue, and a budget-exhausted one ends on real speech at its edge, so
/// neither is touched here. Every other failure degrades to a no-op
/// (fail-open): no usable envelope, a run whose words do not line up 1:1
/// with the tokens, or an unverdictable region all keep the run. Because the
/// splice happens before the carry head-skip recovery and the next slice's
/// carry are built from the token stream, the hallucinated tail leaves the
/// text, the word list, and the carry prompt together; when it empties the
/// window's text the caller's empty-text degrade treats the slice as an
/// honest no-speech result.
fn whisper_splice_degenerate_tail_run(
    tokenizer: &WhisperTokenizer,
    decode: &mut Seq2SeqGreedyDecodeResult,
    token_alignments: &mut Vec<WhisperGeneratedTokenAlignment>,
    words: &mut Vec<crate::WordTimestamp>,
    run_word_ranges: &[(usize, usize)],
    frame_resolution: usize,
    word_audio_rms_frames: Option<&[f32]>,
    audio_duration_seconds: f32,
) -> Result<bool, WhisperGgmlExecutorError> {
    if !whisper_degenerate_tail_run_splice_enabled()
        || !whisper_stop_reason_is_stop_token(&decode.stop_reason)
        || decode.generated_tokens.is_empty()
        // The word ranges index the token stream's runs; if the alignment row
        // lost 1:1 parity with the tokens the ranges are as off as they are
        // untrustworthy, so refuse rather than splice at shifted indices.
        || token_alignments.len() != decode.generated_tokens.len()
        || words.is_empty()
    {
        return Ok(false);
    }
    let timestamp_begin = tokenizer.first_timestamp_token_id();
    let runs = text_token_runs(&decode.generated_tokens, &|token_id: u32| {
        timestamp_begin.is_some_and(|begin| token_id >= begin)
    });
    if runs.is_empty() || run_word_ranges.len() != runs.len() {
        return Ok(false);
    }
    let Some(&word_range) = run_word_ranges.last() else {
        return Ok(false);
    };
    let Some(run_words) = words.get(word_range.0..word_range.1) else {
        return Ok(false);
    };
    let (first_word, last_word) = match (run_words.first(), run_words.last()) {
        (Some(first), Some(last)) => (first, last),
        _ => return Ok(false),
    };
    if run_words.len() < WHISPER_DEGENERATE_TAIL_MIN_WORDS {
        return Ok(false);
    }
    let (run_lo, run_hi) = runs.last().copied().expect("runs checked non-empty above");
    let seconds_per_frame = 2.0_f64 * WHISPER_HOP_LENGTH as f64 / WHISPER_SAMPLE_RATE_HZ as f64;
    // The band the run's audio should sit in, from the nearest decoded
    // bracket (a collapsed bracket reads as zero width and an unbracketed
    // end as the window edge, exactly as [`run_frame_bounds`] reports).
    let band_seconds = match run_frame_bounds(
        run_lo,
        run_hi,
        &decode.generated_tokens,
        timestamp_begin,
        frame_resolution,
    ) {
        Some((band_start, band_end)) => {
            (band_end.saturating_sub(band_start) as f64) * seconds_per_frame
        }
        None => 0.0,
    };
    let span_seconds = (f64::from(last_word.end) - f64::from(first_word.start)).max(0.0);
    let collapsed = whisper_degenerate_tail_span_collapsed(span_seconds, band_seconds);
    let region_silence = if collapsed {
        whisper_degenerate_tail_region_silence(
            word_audio_rms_frames,
            f64::from(first_word.start) - WHISPER_DEGENERATE_TAIL_REGION_PAD_SECONDS,
            f64::from(last_word.end) + WHISPER_DEGENERATE_TAIL_REGION_PAD_SECONDS,
            f64::from(audio_duration_seconds),
        )
    } else {
        None
    };
    let fire = collapsed && region_silence == Some(false);
    if whisper_degenerate_tail_run_debug() {
        let run_words_len = run_words.len();
        eprintln!(
            "openasr_whisper_ggml_executor stage=decode_loop event=degenerate_tail_probe final_run=[{run_lo}..{run_hi}] run_words={run_words_len} span_seconds={span_seconds:.3} band_seconds={band_seconds:.3} collapsed={collapsed} region_silence={region_silence:?} fire={fire}"
        );
    }
    if !fire {
        return Ok(false);
    }
    let token_count = decode.generated_tokens.len();
    let drop = run_hi.saturating_sub(run_lo).saturating_add(1);
    // The parallel vectors are 1:1 with the tokens in the word-timestamp
    // path; splice them at the run's range only when their length matches, so
    // a partial probability row degrades to a tokens-only splice instead of
    // an out-of-bounds one.
    if decode.generated_probabilities.len() == token_count {
        splice_out_range(
            &mut decode.generated_probabilities,
            run_lo,
            run_hi.saturating_add(1),
        );
    }
    if token_alignments.len() == token_count {
        splice_out_range(token_alignments, run_lo, run_hi.saturating_add(1));
    }
    splice_out_range(
        &mut decode.generated_tokens,
        run_lo,
        run_hi.saturating_add(1),
    );
    let text = tokenizer
        .decode_text_token_ids(&decode.generated_tokens)
        .map_err(
            |error| WhisperGgmlExecutorError::DecoderInvalidTokenDecode {
                reason: format!("whisper degenerate-tail splice token decode failed: {error}"),
            },
        )?;
    decode.text = text;
    // The runs and the words are both in token order and the spliced run is
    // the final one, so its word range is the tail of the word list:
    // draining it leaves the surviving runs' words exactly where the carry
    // head-skip recovery and the segment builder expect them.
    let dropped_words = word_range.1.saturating_sub(word_range.0);
    words.drain(word_range.0..word_range.1);
    let kept_tokens = decode.generated_tokens.len();
    eprintln!(
        "openasr_whisper_ggml_executor stage=decode_loop event=degenerate_tail_splice status=spliced dropped_tokens={drop} dropped_words={dropped_words} kept_tokens={kept_tokens} span_seconds={span_seconds:.3} band_seconds={band_seconds:.3}"
    );
    Ok(true)
}

/// Maximum size of the short repeated unit the unvoiced tail-echo pass
/// removes, in tokens. Word-scale echoes ("Luigi. Luigi.", "Yeah. Yeah.")
/// run one to four BPE tokens per copy; larger repeated blocks are the
/// tail-repeat collapse's terrain, and a punct-only tail repeats nothing
/// that was spoken.
const WHISPER_TAIL_ECHO_UNIT_MAX_TOKENS: usize = 4;

/// How many times the tail-echo pass splices in one decode: an exact loop a
/// guard floor let through ("Luigi." x 5 stopping clean) sheds one copy per
/// round, each round re-verifying the new final copy's audio, until the tail
/// holds a single occurrence.
const WHISPER_TAIL_ECHO_MAX_ROUNDS: usize = 4;

/// Loudness fraction of the window's p75 that the echo region's own p75 must
/// sit strictly below for the unvoiced test [`whisper_tail_echo_region_unvoiced`]
/// to pass. Measured separation between the two classes: an unvoiced echo
/// region rides ~0.18x of the window's content level, a genuine repeated word
/// ~0.77x; 0.5 (i.e. -6 dB) is the middle of that gap.
const WHISPER_TAIL_ECHO_UNVOICED_FRACTION: f64 = 0.5;

/// Env opt-out (defaults on) for the unvoiced tail-echo splice.
fn whisper_tail_echo_splice_enabled() -> bool {
    std::env::var_os("OPENASR_WHISPER_DISABLE_TAIL_ECHO_SPLICE").is_none()
}

/// Debug env: log each round's tail-echo shape and acoustic verdict for
/// every clean-stop decode, so a deployment can trace why a tail echo was
/// (or was not) spliced.
fn whisper_tail_echo_debug() -> bool {
    std::env::var_os("OPENASR_WHISPER_DEBUG_TAIL_ECHO").is_some()
}

/// Does a candidate echo unit carry content: its decoded text bears at least
/// one ASCII letter or digit. A punct-only unit ("." ".") is not an echo of
/// speech and never splices.
fn whisper_tail_echo_unit_has_content(
    tokens: &[u32],
    decode_unit_text: &dyn Fn(&[u32]) -> Option<String>,
) -> bool {
    decode_unit_text(tokens).is_some_and(|text| text.chars().any(|ch| ch.is_ascii_alphanumeric()))
}

/// The short unit echoed back-to-back at a clean decode's tail, as the
/// inclusive index range of the SECOND (removable) copy, or `None`. The shape
/// the tail-repeat collapse is too large to fold (its blocks run
/// [`WHISPER_TAIL_REPEAT_MIN_BLOCK_TOKENS`]+ tokens) and the degenerate-repeat
/// guard is too few copies to trip (a clean stop after two occurrences of one
/// word; with advancing timestamps the cycle is not even exact). Two forms:
///
/// 1. Cross-run: the final two text runs are the same 1..=
///    [`WHISPER_TAIL_ECHO_UNIT_MAX_TOKENS`]-token unit, a pair of timestamp
///    tokens separating the copies. The whole final run is the second copy.
/// 2. Same-run: the final run's tail is the unit emitted twice, no timestamp
///    between the copies (the no-`<|notimestamps|>` stream leaves the whole
///    decode in one run, the echo the only structure in it). The shorter
///    matching unit wins, so a longer exact loop sheds one copy per pass
///    round rather than swallowing whole phrases.
fn whisper_tail_echo_removal(
    tokens: &[u32],
    is_timestamp: &dyn Fn(u32) -> bool,
    decode_unit_text: &dyn Fn(&[u32]) -> Option<String>,
) -> Option<(usize, usize)> {
    let runs = text_token_runs(tokens, is_timestamp);
    let (lo, hi) = *runs.last()?;
    if runs.len() >= 2 {
        let (lo_prev, hi_prev) = runs[runs.len() - 2];
        let m_last = hi.saturating_sub(lo).saturating_add(1);
        let m_prev = hi_prev.saturating_sub(lo_prev).saturating_add(1);
        if m_last == m_prev
            && (1..=WHISPER_TAIL_ECHO_UNIT_MAX_TOKENS).contains(&m_last)
            && tokens[lo_prev..=hi_prev] == tokens[lo..=hi]
            && whisper_tail_echo_unit_has_content(&tokens[lo..=hi], decode_unit_text)
        {
            return Some((lo, hi));
        }
    }
    let run_len = hi.saturating_sub(lo).saturating_add(1);
    for n in 1..=WHISPER_TAIL_ECHO_UNIT_MAX_TOKENS {
        if run_len >= 2 * n
            && tokens[lo + run_len - 2 * n..lo + run_len - n] == tokens[lo + run_len - n..=hi]
            && whisper_tail_echo_unit_has_content(&tokens[lo + run_len - n..=hi], decode_unit_text)
        {
            return Some((lo + run_len - n, hi));
        }
    }
    None
}

/// Splice an unvoiced short tail echo out of a clean-stop decode: the tokens,
/// the parallel probabilities, and the cross-attention alignments drop the
/// second copy's range, the text re-derives, and the copy's placed words are
/// drained from `words`. Same splice mechanics as the degenerate-tail splice.
///
/// A decode can end by echoing the short unit it just emitted -- a closing
/// name or exclamation duplicated back-to-back over the silence the window's
/// tail holds ("...Booze. Luigi. Luigi."). No existing pass sees it: the
/// degenerate-repeat guard needs a trip floor of many occurrences and the
/// decode ends on an honest stop token, the tail-repeat collapse's repeated
/// block is clause-scale, and the degenerate-tail splice's words fold onto
/// one instant while this echo's two copies sit at separate placed instants.
///
/// Its signature needs all three layers, and all must agree before anything
/// is dropped:
/// (a) the decode's text tail is the short content-bearing unit emitted
///     back-to-back ([`whisper_tail_echo_removal`]);
/// (b1) the second copy's placed words sit over silence: no sustained speech
///      run in the slice-local envelope under the removed words' windows plus
///      their placement margin ([`whisper_degenerate_tail_region_silence`]);
///      and
/// (b2) the region is unvoiced in the dense-window sense: the region's
///      loud quarter sits below the window's own loud quarter scaled by
///      [`WHISPER_TAIL_ECHO_UNVOICED_FRACTION`]
///      ([`whisper_tail_echo_region_unvoiced`]).
///
/// (b1) alone is not dense-window safe: it anchors "speech" to the window
/// MEDIAN plus 5 dB, and in a window that is mostly speech the median is
/// itself at speech level, so the anchor sits above a genuine utterance's
/// peak and reads voiced speech as silence (a real fourth "I like beans!"
/// measured below that anchor in a dense window). (b2) compares the region
/// against the window's TYPICAL CONTENT level (its p75) instead: an unvoiced
/// echo region rides far below it (measured ~0.18x), a genuine repeated word
/// rides at it (measured ~0.77x), and the 0.5x floor sits in the gap. The
/// conjunction is strictly more conservative than (b1) alone, so it can only
/// keep words (b1) would have cut. Together the layers keep the genuine
/// echo out on both flanks: a real "Luigi? Luigi?" call-out voices its
/// second copy at speech level and both acoustic tests refuse to drop it; a
/// non-repeated closing unit has no echo shape so the envelope is never even
/// consulted.
///
/// Gated like the degenerate-tail splice on a clean STOP-token decode and run
/// after word placement, since the acoustic layer reads the placed windows
/// the echo stamped on the audio. Every other failure degrades to a no-op
/// (fail-open): a missing or misaligned run-word pairing, an undecodable
/// unit, words the unit's text does not account for, or an unverdictable
/// region all keep the decode as decoded. The pass rounds up to
/// [`WHISPER_TAIL_ECHO_MAX_ROUNDS`] so a multi-copy exact loop sheds one
/// verified copy per round.
fn whisper_splice_unvoiced_tail_echo(
    tokenizer: &WhisperTokenizer,
    decode: &mut Seq2SeqGreedyDecodeResult,
    token_alignments: &mut Vec<WhisperGeneratedTokenAlignment>,
    words: &mut Vec<crate::WordTimestamp>,
    run_word_ranges: &[(usize, usize)],
    word_audio_rms_frames: Option<&[f32]>,
    audio_duration_seconds: f32,
) -> Result<bool, WhisperGgmlExecutorError> {
    if !whisper_tail_echo_splice_enabled()
        || !whisper_stop_reason_is_stop_token(&decode.stop_reason)
        || decode.generated_tokens.is_empty()
        || words.is_empty()
    {
        return Ok(false);
    }
    let decode_unit_text = |token_ids: &[u32]| tokenizer.decode_text_token_ids(token_ids).ok();
    let mut spliced = false;
    for _round in 0..WHISPER_TAIL_ECHO_MAX_ROUNDS {
        // Runs are re-read from the CURRENT stream each round (an earlier
        // round may have spliced it); the word ranges paired with it must
        // still line up 1:1, since a shifted pairing is as off as it is
        // untrustworthy.
        let is_timestamp = |token_id: u32| {
            tokenizer
                .first_timestamp_token_id()
                .is_some_and(|begin| token_id >= begin)
        };
        let runs = text_token_runs(&decode.generated_tokens, &is_timestamp);
        if runs.is_empty() || run_word_ranges.len() != runs.len() {
            break;
        }
        let Some((rem_lo, rem_hi)) =
            whisper_tail_echo_removal(&decode.generated_tokens, &is_timestamp, &decode_unit_text)
        else {
            break;
        };
        let Some(&word_range) = run_word_ranges.last() else {
            break;
        };
        let Some(run_words) = words.get(word_range.0..word_range.1) else {
            break;
        };
        // The removed unit's placed words are the tail of the final run's
        // words whose normalized text is the unit's own text: the whole run's
        // words for the cross-run shape, a tail of them for the same-run one.
        // A DTW run that aligned nothing holds no words to gate on, so the
        // pass refuses rather than gate on the wrong range.
        let Some(unit_text) = decode_unit_text(&decode.generated_tokens[rem_lo..=rem_hi]) else {
            break;
        };
        let unit_units = crate::longform::normalize_words(&unit_text);
        let words_len = word_range.1.saturating_sub(word_range.0);
        let mut removed_span: Option<(usize, usize)> = None;
        for k in 1..=words_len {
            let tail = &run_words[words_len - k..];
            let tail_units: Vec<String> = tail
                .iter()
                .flat_map(|word| crate::longform::normalize_words(&word.word))
                .collect();
            if tail_units == unit_units {
                removed_span = Some((word_range.1 - k, word_range.1));
                break;
            }
        }
        let Some((word_lo, word_hi)) = removed_span else {
            break;
        };
        let Some(removed_words) = words.get(word_lo..word_hi).filter(|w| !w.is_empty()) else {
            break;
        };
        let region_start = f64::from(
            removed_words
                .iter()
                .map(|word| word.start)
                .fold(f32::INFINITY, f32::min),
        ) - WHISPER_DEGENERATE_TAIL_REGION_PAD_SECONDS;
        let region_end = f64::from(
            removed_words
                .iter()
                .map(|word| word.end)
                // Placed ends are clamped to [0, duration] by the placement pass.
                .fold(0.0_f32, f32::max),
        ) + WHISPER_DEGENERATE_TAIL_REGION_PAD_SECONDS;
        let region_silence = whisper_degenerate_tail_region_silence(
            word_audio_rms_frames,
            region_start,
            region_end,
            f64::from(audio_duration_seconds),
        );
        // The sibling test alone is not dense-window safe: its median+5 dB
        // anchor sits above a genuine utterance's peak in a loud window and
        // reads voiced speech as silence. The p75/p75 flank requires the
        // region to sit far below the window's own content level, which real
        // repeats do not. Both verdicts must agree to fire.
        let region_unvoiced = whisper_tail_echo_region_unvoiced(
            word_audio_rms_frames,
            region_start,
            region_end,
            f64::from(audio_duration_seconds),
        );
        let fire = region_silence == Some(false) && region_unvoiced == Some(true);
        if whisper_tail_echo_debug() {
            eprintln!(
                "openasr_whisper_ggml_executor stage=decode_loop event=tail_echo_probe tokens=[{}..{}] removed_words=[{}..{}] region=[{:.3}..{:.3}]s region_silence={region_silence:?} region_unvoiced={region_unvoiced:?} fire={fire}",
                rem_lo, rem_hi, word_lo, word_hi, region_start, region_end
            );
        }
        if !fire {
            break;
        }
        let token_count = decode.generated_tokens.len();
        // The parallel vectors are 1:1 with the tokens in the word-timestamp
        // path; splice them at the same range only when their length matches.
        if decode.generated_probabilities.len() == token_count {
            splice_out_range(&mut decode.generated_probabilities, rem_lo, rem_hi + 1);
        }
        if token_alignments.len() == token_count {
            splice_out_range(token_alignments, rem_lo, rem_hi + 1);
        }
        splice_out_range(&mut decode.generated_tokens, rem_lo, rem_hi + 1);
        let text = tokenizer
            .decode_text_token_ids(&decode.generated_tokens)
            .map_err(
                |error| WhisperGgmlExecutorError::DecoderInvalidTokenDecode {
                    reason: format!("whisper tail-echo splice token decode failed: {error}"),
                },
            )?;
        decode.text = text;
        // The removed words are the tail of the word list (the final run's
        // own tail, and runs and words share token order), so draining them
        // leaves the surviving runs' words where the carry and the segment
        // builder expect them.
        let dropped_words = word_hi - word_lo;
        words.drain(word_lo..word_hi);
        spliced = true;
        eprintln!(
            "openasr_whisper_ggml_executor stage=decode_loop event=tail_echo_splice status=spliced dropped_tokens={} dropped_words={dropped_words} kept_tokens={}",
            rem_hi - rem_lo + 1,
            decode.generated_tokens.len()
        );
    }
    Ok(spliced)
}

/// What one decode round produced, carried up for the fallback ladder to keep
/// the winning candidate. `token_alignments` is the cross-attention word-align
/// row captured during THIS round's decode (the word-timing path uses it), so
/// the surviving candidate's alignments must come from the same round that
/// won, not an earlier discarded one.
#[derive(Clone)]
struct WhisperDecodeCandidate {
    text_trimmed: String,
    token_alignments: Vec<WhisperGeneratedTokenAlignment>,
}

/// Pick the fallback candidate to keep. The temperature-0 result is the
/// incumbent; a higher-temperature round replaces it only when it is not itself
/// guard-cut AND its text is backed by more acoustic evidence than the
/// incumbent's (see the evidence span below). Ties keep the incumbent (prefers
/// the lower temperature, i.e. the less perturbed decode).
///
/// Length alone cannot win: the loud no-speech attractor makes a collapsed
/// hallucination round (e.g. a T=1.0 filler run whose cross-attention is
/// pinned to the last frame) the LONGEST text on the ladder while covering no
/// audio at all. The evidence spans decide first; length breaks a tie between
/// rounds over the same audio. When the span is unmeasurable on either side
/// (no alignment rows yet, e.g. a non-cross-attention timestamp mode) the
/// length comparison is the fallback the ladder used before evidence existed.
fn whisper_decode_candidate_better(
    candidate: &WhisperDecodeCandidate,
    incumbent: &WhisperDecodeCandidate,
    candidate_evidence: Option<f32>,
    incumbent_evidence: Option<f32>,
) -> bool {
    if incumbent.text_trimmed.is_empty() {
        return !candidate.text_trimmed.is_empty();
    }
    if candidate.text_trimmed.is_empty() {
        return false;
    }
    match (incumbent_evidence, candidate_evidence) {
        (Some(incumbent_span), Some(candidate_span)) => {
            const MIN_PROGRESS: f32 = WHISPER_LADDER_EVIDENCE_PROGRESS_MIN_SECONDS;
            candidate_span > incumbent_span + MIN_PROGRESS
                || candidate_span - incumbent_span <= MIN_PROGRESS
                    && incumbent_span - candidate_span <= MIN_PROGRESS
                    && candidate.text_trimmed.len() > incumbent.text_trimmed.len()
        }
        _ => candidate.text_trimmed.len() > incumbent.text_trimmed.len(),
    }
}

/// Minimum by which a challenger ladder round must advance the audio its
/// token cross-attention covers for its extra text to count at all. A collapsed
/// hallucination round measures ~0 span (all of its attention pinned to one
/// frame), so it never advances the frontier no matter how long its text is.
/// 0.3 s is far above a collapsed run's spread and far below the audio one
/// real word spans, so a round over the same audio still settles by length.
const WHISPER_LADDER_EVIDENCE_PROGRESS_MIN_SECONDS: f32 = 0.3;

/// The span of audio, in seconds, that a candidate's token cross-attention
/// covers: the 10th-to-90th percentile of the per-token argmax frames, scaled
/// from the 1500-frame encoder space down to the slice's real duration. The
/// percentiles keep one stray peak from inflating the span. `None` when fewer
/// than 4 tokens have an alignment row (not enough to measure a spread) or the
/// slice duration is not positive; callers then fall back to length.
fn whisper_ladder_evidence_span_seconds(
    candidate: &WhisperDecodeCandidate,
    audio_duration_seconds: f32,
) -> Option<f32> {
    whisper_ladder_evidence_span_over(&candidate.token_alignments, audio_duration_seconds)
}

/// The span math over an explicit alignment slice: the ladder's guard-trip
/// race re-measures a guard-cut incumbent over its pre-trip prefix (the trip
/// drops a token tail the per-step alignment rows outlive), so the peak
/// extraction lives here rather than on the whole candidate.
fn whisper_ladder_evidence_span_over(
    token_alignments: &[WhisperGeneratedTokenAlignment],
    audio_duration_seconds: f32,
) -> Option<f32> {
    const ENCODER_FRAME_RESOLUTION: usize = 1500;
    if audio_duration_seconds <= 0.0 {
        return None;
    }
    let mut peaks: Vec<usize> = token_alignments
        .iter()
        .filter_map(|alignment| {
            alignment
                .frame_probs
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Less))
                .map(|(frame, _)| frame)
        })
        .collect();
    if peaks.len() < 4 {
        return None;
    }
    peaks.sort_unstable();
    let lo = peaks[peaks.len() * 10 / 100];
    let hi = peaks[(peaks.len() * 90 / 100).min(peaks.len() - 1)];
    Some(hi.saturating_sub(lo) as f32 / ENCODER_FRAME_RESOLUTION as f32 * audio_duration_seconds)
}

/// The end of the round's last placed word, in slice-relative seconds: where
/// its transcription of the window actually stops. `None` when the round
/// placed no words at all.
fn whisper_ladder_placed_frontier_seconds(
    tokenizer: &WhisperTokenizer,
    candidate: &WhisperDecodeCandidate,
    result: &Seq2SeqGreedyDecodeResult,
    audio_duration_seconds: f32,
    word_audio_rms_frames: Option<&[f32]>,
) -> Option<f32> {
    whisper_ladder_placed_frontier_and_repeat(
        tokenizer,
        candidate,
        result,
        audio_duration_seconds,
        word_audio_rms_frames,
    )
    .0
}

/// The placed-word frontier of a ladder round beside its modal normalized
/// word bigram and how often it occurs: the short phrase the round is
/// repeating, and the number of times it actually lands in placed words. The
/// word pass reads the full pre-trip alignment rows, so for a guard-cut stub
/// this is what reaches the final transcript, not the trip-trimmed generated
/// stream the guard's own counters describe. The repeat is `None` when no
/// bigram occurs twice (a round that is not looping has no phrase to defend).
///
/// The frontier is the end of the last placed word that actually covers audio
/// (`end > start`). A guard-cut stub's loop can pin zero-width words to the
/// window end -- its cross-attention collapsed to the final frame -- and those
/// cover nothing, so they must not make the stub "stand" at the window end and
/// deny a challenger that recovered the audio the loop's placements skipped.
/// A round whose words are all zero-width covers no audio at all, so it
/// reports no frontier.
fn whisper_ladder_placed_frontier_and_repeat(
    tokenizer: &WhisperTokenizer,
    candidate: &WhisperDecodeCandidate,
    result: &Seq2SeqGreedyDecodeResult,
    audio_duration_seconds: f32,
    word_audio_rms_frames: Option<&[f32]>,
) -> (Option<f32>, Option<((String, String), usize)>) {
    let words = match whisper_cross_attention_word_timestamps(
        tokenizer,
        &candidate.token_alignments,
        &result.generated_probabilities,
        audio_duration_seconds,
        word_audio_rms_frames,
    ) {
        Ok((words, _)) => words,
        Err(_) => return (None, None),
    };
    let frontier = whisper_ladder_placed_frontier(&words);
    (frontier, modal_normalized_word_bigram(&words))
}

/// The end of the last placed word that covers audio (`end > start`). A
/// guard-cut stub's loop can pin zero-width words to the window end -- its
/// cross-attention collapsed to the final frame -- and those cover nothing, so
/// they must not make the stub "stand" at the window end and deny a challenger
/// that recovered the audio the loop's placements skipped. A round whose words
/// are all zero-width covers no audio at all, so it reports no frontier.
fn whisper_ladder_placed_frontier(words: &[crate::api::backend::WordTimestamp]) -> Option<f32> {
    words
        .iter()
        .rev()
        .find(|word| word.end > word.start)
        .map(|word| word.end)
}

/// The most frequent normalized word bigram over placed words and its count,
/// or `None` when no bigram occurs twice. Normalization is ASCII-alphanumeric
/// lowercase (so "Coming." and "coming" are the same copy); a bigram needs
/// two adjacent content-bearing words, so a round that never repeats has no
/// modal phrase. Pure so the guard-trip race's same-phrase gate is
/// unit-testable without a decoder.
fn modal_normalized_word_bigram(
    words: &[crate::api::backend::WordTimestamp],
) -> Option<((String, String), usize)> {
    let normalized: Vec<String> = words
        .iter()
        .map(|word| {
            word.word
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .flat_map(|c| c.to_lowercase())
                .collect::<String>()
        })
        .filter(|word| !word.is_empty())
        .collect();
    normalized
        .windows(2)
        .fold(
            std::collections::BTreeMap::new(),
            |mut counts: std::collections::BTreeMap<(String, String), usize>, bigram| {
                *counts
                    .entry((bigram[0].clone(), bigram[1].clone()))
                    .or_default() += 1;
                counts
            },
        )
        .into_iter()
        // NOTE: the map is a BTreeMap, so this tie-break is deterministic:
        // `max_by_key` keeps the last maximum, i.e. the lexicographically
        // greatest bigram. A HashMap here would pick among tied modal phrases
        // per-process-randomly and make the same-phrase gate flaky (a hook
        // loop ties N copies across all its internal links on every stub).
        .max_by_key(|(_, count)| *count)
        .filter(|(_, count)| *count >= 2)
}

/// Minimum guard-trip cycle length (tokens) for the span race to treat a
/// tied stub as a phrase-scale loop worth defending. A stub that tripped on a
/// 6+ token cycle rendered a full short clause repeatedly (the coming hook is
/// exactly 6 tokens per occurrence, claire's end card 10); a shorter cycle is
/// stutter-scale ("Music Music", "Howdy Howdy") and defers to the raw race on
/// a span tie, where keeping it has no coverage evidence behind it. Only the
/// tie branch of the guard-trip gate reads this; a challenger that clearly
/// out-covers the stub is judged on phrase equality alone.
const WHISPER_LADDER_GUARD_TRIP_MIN_PHRASE_NGRAM_LEN: usize = 6;

/// How much less audio (cross-attention span) the ladder's carry-less round
/// may cover before it is refused. The adoption is a content-preservation
/// rule (see [`whisper_token_stream_is_subsequence`]), not a quality bet: a
/// round covering >1.0 s less of the window is dropping real audio, not just
/// re-stamping it, so the incumbent stays. 1.0 s is far above any
/// span-measurement wobble (the 10-90 percentile already suppresses single
/// stray peaks) and far below the span one real clause covers.
const WHISPER_LADDER_CARRY_LESS_COVERAGE_SLACK_SECONDS: f32 = 1.0;

/// Minimum cross-attention span for a round to enter the stub re-race. A
/// collapsed round measures ~0 span (every token's attention pinned to one
/// frame): it is a hallucination over silence or music, with no audio behind
/// its words. Trading the guard-cut stub for it can only lose placed speech --
/// the stub's inflated or not, its words still ride real evidence -- so a
/// zero-span round never wins the re-race whatever its text. 0.5 s is far
/// above a collapsed run's spread and below the span one real short clause
/// covers.
const WHISPER_LADDER_STUB_POOL_MIN_EVIDENCE_SECONDS: f32 = 0.5;

/// How much untranscribed audio the ladder's winner must leave at the end of
/// its window (slice-relative seconds, last placed word to window end) before
/// its placed-word frontier counts as short. A window normally ends on its own
/// trailing silence, which the slicer leaves well under a second wide, so 2.0 s
/// clears every honest offset by a wide margin while sitting far below the
/// multi-second holes this recovers. Paired with the audible-tail gate
/// ([`whisper_slice_tail_is_audible`]), a winner this far short has stopped
/// while the speaker was still talking.
const WHISPER_LADDER_TAIL_COVERAGE_MIN_SECONDS: f32 = 2.0;

/// How much further into the window a ladder round must reach, past the
/// winner's last placed word, before it may take the window off the winner:
/// the challenger has to genuinely cover audio the winner left out, not merely
/// re-stamp the same audio a hair later. 0.5 s is about one word, so a round
/// that adds no new audio never triggers the swap.
const WHISPER_LADDER_TAIL_COVERAGE_MIN_PROGRESS_SECONDS: f32 = 0.5;

/// How much untranscribed audio the ladder's winner may leave at the end of
/// its window before the guard-cut round-1 stub may take the window back as
/// its tail rescue. The stub's adoption re-stamps the WHOLE window onto text
/// that ends at the guard's kept prefix, so it only pays behind a winner that
/// is otherwise healthy and stopped just short (bibi: a ~2.5 s repeated
/// phrase behind a clean 26.8 s transcript). Once the winner's own tail
/// shortfall is 5+ s the winner is the broken side of the seam, and handing
/// its window to a degenerate-repeat stub trades one wrong transcript for a
/// shorter, worse-timed one (the ali/claire/gilbert/lobster/tequila shapes,
/// where the stub's kept prefix dropped real words the clean winner held).
const WHISPER_LADDER_TAIL_STUB_MAX_SHORTFALL_SECONDS: f32 = 5.0;

/// How far short of the window end the stub's placed frontier must sit before
/// the stub may claim the tail in the audible-tail coverage re-race. A stub
/// cut mid-phrase shows the guard stopped the transcript short of real audio
/// (bibi: 29.26 in a 29.35 s window) -- the shape the rescue exists for. A
/// stub whose frontier lands ON the window end (to the frame) looped while
/// its cross-attention tiled the whole window: its placements reach the end
/// by attention drift, not by covering it, and its kept prefix has abandoned
/// the very tail it would claim. 0.05 s clears a stamp's rounding without
/// admitting a pinned frontier.
const WHISPER_LADDER_TAIL_STUB_WINDOW_END_MARGIN_SECONDS: f32 = 0.05;

/// How far below the decoded region the window's trailing envelope may sit
/// (dB) and still count as speech the winner failed to transcribe. Mirrors
/// [`WHISPER_CARRY_HEAD_SKIP_MAX_DEFICIT_DB`]: the same 6 dB tolerance the
/// head-skip recovery accepts as "still talking".
const WHISPER_LADDER_TAIL_MAX_DEFICIT_DB: f32 = 6.0;

/// Minimum count of salvaged (letters/digits-bearing) content tokens the
/// ladder's incumbent must hold before the carry-less round may replace it, and
/// below which the stub re-race treats the incumbent as stub-shaped rather than
/// a real transcript. A two-word stub ("I. Rock." on music noise) survives a
/// subsequence check against almost any longer decode, BPE fragmenting it into
/// single tokens, so a small incumbent's own count says nothing either way;
/// the carry-less path reads that as a reason to refuse adoption, the stub
/// re-race as a reason to let the recovery stand.
const WHISPER_LADDER_CARRY_LESS_MIN_SALVAGED_TOKENS: usize = 4;

/// True when `kept` appears in `other` as an in-order (not necessarily
/// contiguous) subsequence: `other` carries everything `kept` says, in the
/// same order, possibly with more around it. Adopting `other` over `kept`
/// can therefore never drop a content token `kept` recovered -- the
/// hallucination check the ladder's span metric alone does not give: a
/// collapsed filler round carries none of the incumbent's real words, so it
/// can never pass this, no matter how long its text is.
fn whisper_token_stream_is_subsequence(kept: &[u32], other: &[u32]) -> bool {
    let mut other = other.iter().copied();
    kept.iter()
        .all(|token| other.by_ref().any(|next| next == *token))
}

/// A guard-cut ladder round's salvaged content: its generated token stream with
/// the timestamp stamps removed, a guard-cut round's kept loop cycle truncated
/// to the pre-loop prefix (the kept cycle is the loop itself, not content), and
/// its dominant short cycle stripped. Returns the surviving stream beside the
/// count of its letters/digits-bearing tokens -- the same content notion the
/// carry-less adoption's subsequence check uses.
fn whisper_ladder_salvaged_stream(
    tokenizer: &WhisperTokenizer,
    result: &Seq2SeqGreedyDecodeResult,
) -> (Vec<u32>, usize) {
    let stripped: Vec<u32> = result
        .generated_tokens
        .iter()
        .copied()
        .filter(|token_id| is_not_whisper_timestamp(tokenizer, *token_id))
        .collect();
    let content = match result.guard_trip_ngram_len {
        Some(cycle) => &stripped[..stripped.len().saturating_sub(cycle)],
        None => &stripped[..],
    };
    let salvaged = whisper_stream_without_dominant_cycle(content);
    let content_tokens = salvaged
        .iter()
        .filter(|token_id| {
            tokenizer
                .decode_text_token_ids(&[**token_id])
                .is_ok_and(|text| text.chars().any(char::is_alphanumeric))
        })
        .count();
    (salvaged, content_tokens)
}

/// Whether the stub re-race may hand a guard-tripped incumbent's window to a
/// clean challenger, or the incumbent must keep it.
///
/// The re-race exists to recover speech a genuine loop stub left out, so it is
/// refused only for the one shape where that recovery would cost real text: the
/// incumbent is a full transcript and the challenger carries less than half as
/// much content.
///
/// "Full transcript" is read off the guard's own cut rather than the text. A
/// round that transcribed the window and only looped on its trailing silence
/// lost a short tail to the repeat guard (bibi: 110 tokens kept of 120); a round
/// that re-locked onto a loop lost the speech itself and kept a fraction of what
/// it emitted (ploomet: 51 of 128). Stripping the dominant cycle cannot tell the
/// two apart on its own, because a loop whose wording drifts ("...relax you." /
/// "...relax you!") is not an exactly repeated cycle; the cut ratio can.
///
/// `pre_trip_tokens` is 0 when the round recorded no per-token rows, which leaves
/// the ratio undefined; the veto then stands down and the re-race runs as before.
fn whisper_ladder_stub_pool_may_replace(
    incumbent_content_tokens: usize,
    incumbent_kept_tokens: usize,
    incumbent_pre_trip_tokens: usize,
    challenger_content_tokens: usize,
) -> bool {
    let loop_was_only_a_tail = incumbent_pre_trip_tokens > 0
        && incumbent_kept_tokens.saturating_mul(2) >= incumbent_pre_trip_tokens;
    let incumbent_is_full_transcript = incumbent_content_tokens
        >= WHISPER_LADDER_CARRY_LESS_MIN_SALVAGED_TOKENS
        && loop_was_only_a_tail;
    !incumbent_is_full_transcript
        || challenger_content_tokens.saturating_mul(2) >= incumbent_content_tokens
}

/// The token stream with its dominant short cycle removed: the period `n`
/// (1..=8) whose non-overlapping n-gram repeats most in the stream, when the
/// repetition reaches the repeat guard's own occurrence floors (8 for a
/// single token, 6 for a two-token unit, 3 for anything longer) -- the shape
/// of a decode locked onto one repeated stamp (a *Squeak* x N) rather than
/// transcribing the window. All occurrences of that cycle are dropped,
/// leaving the stream's non-repetitive content; a stream without such a
/// cycle is returned unchanged, so a genuine single or double word echo is
/// never deleted before the subsequence comparison.
fn whisper_stream_without_dominant_cycle(tokens: &[u32]) -> Vec<u32> {
    let len = tokens.len();
    let mut best: Option<(usize, Vec<u32>)> = None; // (count, cycle)
    let mut max_n = 8.min(len);
    while max_n >= 1 {
        for start in 0..=len - max_n {
            let cycle = tokens[start..start + max_n].to_vec();
            let mut count = 0usize;
            let mut i = 0usize;
            while i + max_n <= len {
                if tokens[i..i + max_n] == cycle {
                    count += 1;
                    i += max_n;
                } else {
                    i += 1;
                }
            }
            let floor = match max_n {
                1 => 8,
                2 => 6,
                _ => 3,
            };
            if count >= floor && count > best.as_ref().map_or(0, |(count, _)| *count) {
                best = Some((count, cycle));
            }
        }
        max_n -= 1;
    }
    let Some((_, cycle)) = best else {
        return tokens.to_vec();
    };
    let mut out = Vec::with_capacity(len);
    let mut i = 0usize;
    while i + cycle.len() <= len {
        if tokens[i..i + cycle.len()] == cycle {
            i += cycle.len();
        } else {
            out.push(tokens[i]);
            i += 1;
        }
    }
    out.extend_from_slice(&tokens[i..]);
    out
}

/// A carried slice whose first cross-attention-placed word starts this far
/// into the window (slice-relative seconds) is a carry head-skip candidate:
/// the <startofprev> carry made the model treat the carried tail words as the
/// start of THIS window's content, so it begins emitting mid-slice and the
/// audio ahead of the first word is never transcribed. A healthy carried
/// decode re-reads the ~0.5 s slice overlap, so its first word lands well
/// inside this bound; anything past it is a skip, not an onset.
const WHISPER_CARRY_HEAD_SKIP_MIN_SECONDS: f32 = 2.0;

/// The skipped head must still be audible for it to count as dropped speech:
/// its RMS envelope level may sit at most this many dB below the decoded
/// region's level. A genuinely quiet or silent head is a legitimate onset
/// the model is allowed to leave alone (re-decoding it would only risk
/// hallucinating into silence).
const WHISPER_CARRY_HEAD_SKIP_MAX_DEFICIT_DB: f32 = 6.0;

/// The carry-less recovery decode's first word must land at least this far
/// before the carried decode's first word for a wholesale word swap to be
/// adopted: it must genuinely cover the skipped head, not a different late
/// onset of its own. (The head-only splice needs no such check -- its grafted
/// words sit before the carried first word by construction.)
const WHISPER_CARRY_HEAD_SKIP_MIN_PROGRESS: f32 = 0.5;

/// A carried-decode word narrower than this is a degenerate tag placement
/// (a zero-width *music*/*singing* stamp), not speech. When a head-skip
/// slice's carried words are all such tags the carried decode carries no
/// real content after the skip, so the carry-less re-decode may take over
/// its word list and text wholesale; a single real word anywhere keeps the
/// conservative head-only splice.
const WHISPER_CARRY_HEAD_SKIP_DEGENERATE_WORD_WIDTH: f32 = 0.05;

/// Two placed words this far apart or wider bound a hole the carry may have
/// skipped: the model treated earlier carried words as already spoken and
/// jumped the real speech BETWEEN them, leaving a mid-slice gap with no word
/// stamps over ordinary audio (the same produced shape as the head skip, but
/// interior). Everyday inter-clause pauses of this width are normal in every
/// healthy decode, so the gap alone proves nothing -- [`WhisperCarryHole`] is
/// only emitted when the gap also passes the acoustic gate.
const WHISPER_CARRY_HOLE_MIN_GAP_SECONDS: f32 = 0.4;

/// Interior-hole acoustic gate: the hole's peak RMS-envelope frame may sit at
/// most this many dB under the placed words' frame percentile. The peak is the
/// statistic that works where the mean fails: a real pause is silent across
/// its whole width, while a skipped hole keeps sounding (a swallowed repeated
/// word, a phrase the carry jumped) even when only a consonant onset or one
/// loud frame stays under the gap, and a mean over the gap dilutes that onset
/// into the pause floor. False triggers (an audible real pause) are cheap:
/// the re-decode runs once per slice pool and a recovered word only enters the
/// transcript if its own majority time credits it to the hole.
const WHISPER_CARRY_HOLE_MAX_DEFICIT_DB: f32 = 6.0;

/// A base re-decode word is credited to a hole when its majority time sits
/// inside the hole window widened by this much on the START side. The re-decode
/// places words on its own timing, and a swallowed repeated word commonly
/// starts while the carried decode's preceding word is still being stretched
/// over the gap; without the start margin its midpoint would sit just behind
/// the hole's open edge and the recovery would drop the very word it exists
/// for.
const WHISPER_CARRY_HOLE_WINDOW_MARGIN_BEFORE_SECONDS: f32 = 0.5;

/// The END-side widening of the hole window. Much smaller than the start
/// margin because a re-decode word landing this far into the NEXT carried word
/// is usually that word, not the hole's: swallowing happens at the hole's
/// open edge. Stretched enough that a repeated word the recovery itself
/// re-times against the carried decode's stretched right word still credits
/// to its hole (its placement can trail the gap's end by ~a fifth of a
/// second), with the duplicate gate + audio-support gate below catching
/// whatever that slack admits wrong.
const WHISPER_CARRY_HOLE_WINDOW_MARGIN_AFTER_SECONDS: f32 = 0.25;

/// Audio-support deficit for a grafted word's OWN span, tighter than the hole
/// gate: a stamp placed over real speech (even a soft consonant onset DTW put
/// a syllable early, 8 dB soft) still clears it, while a loop-filler word
/// stamped into the hole's pause air sits 15-20 dB under the placed words.
/// Between the worst real recovered word and the ghosts is where the line
/// goes.
const WHISPER_CARRY_HOLE_WORD_MAX_DEFICIT_DB: f32 = 12.0;

/// A re-decode word wider than this is one of the re-decode's own stretched
/// stamps (the same swallow shape the carried decode's wide words are, plated
/// over a hole plus the following onset), not the narrow stamp of the lost
/// word; grafted wide stamps duplicate the carried stretch and score as
/// insertions. Real recovered speech across the suite grafts at <= 0.9 s.
const WHISPER_CARRY_HOLE_MAX_GRAFT_WIDTH_SECONDS: f32 = 1.0;

/// A re-decode word with mean token probability below this is loop filler
/// ("Mhm.", "mmmm", a hallucinated lyric) rather than the missed speech,
/// which decodes confidently even when the carry's repetition pressure broke
/// its context.
const WHISPER_CARRY_HOLE_MIN_GRAFT_WORD_CONFIDENCE: f32 = 0.55;

/// A placed word wider than this is a STRETCH (the carry stretched the stamp
/// over audio it actually skipped) rather than the narrow stamp of a single
/// spoken word. The slot-conflict duplicate gate below only treats NARROW
/// placed words as owning their time slot: a re-decode word stamped over a
/// stretched, differently-worded placed word is exactly the recovery the hole
/// exists for (the speech the stretch swallowed), while one stamped over a
/// normal-width placed word with different text is a word-for-word misread of
/// that word, not new speech to graft.
const WHISPER_CARRY_HOLE_MAX_SLOT_CONFLICT_WIDTH_SECONDS: f32 = 0.5;

/// A detected interior carry-skip hole: the gap between the placed words at
/// `boundary` (+1) is at least [`WHISPER_CARRY_HOLE_MIN_GAP_SECONDS`] wide and
/// still audible at the slice's placed-word level, so it plausibly holds
/// speech the carry skipped. `lo`/`hi` are the slice-relative window bounds
/// (the left word's end, the right word's start).
#[derive(Debug, Clone, Copy, PartialEq)]
struct WhisperCarryHole {
    /// Index of the left (earlier) of the two words that flank the hole.
    boundary: usize,
    lo: f32,
    hi: f32,
}

/// One temperature-ladder round's decode, kept so the ladder's races can hand
/// the whole set around without re-decoding. `round` is its 1-based rung (1 =
/// the guard-tripped temperature-0 incumbent, `WHISPER_TEMPERATURE_LADDER.len()
/// + 2` = the carry-less round) and `temperature` the sampling temperature it
/// actually ran at, which the audible-tail coverage re-race caps challengers
/// by. `evidence` is its cross-attention span (see
/// [`whisper_ladder_evidence_span_seconds`]).
struct WhisperLadderRound {
    round: usize,
    temperature: f32,
    candidate: WhisperDecodeCandidate,
    result: Seq2SeqGreedyDecodeResult,
    evidence: Option<f32>,
}

/// Whether the guard-cut round-1 stub may enter the audible-tail coverage
/// re-race when its placed frontier is `stub_frontier_seconds` in a window
/// ending at `window_end_seconds` and the race winner leaves
/// `tail_shortfall_seconds` of audible tail unclaimed.
///
/// Both bars keep the rescue pointed at the one shape it fixes. The
/// shortfall cap: adopting the stub re-stamps the whole window onto text that
/// ends at the guard's kept prefix, so the swap only pays behind a winner
/// that is healthy but stopped just short. Past the cap the winner itself is
/// the broken side of the seam and a degenerate-repeat stub's kept prefix
/// cannot rescue it, only shorten it. The frontier margin: a stub cut
/// mid-phrase shows the guard stopped the transcript short of real audio,
/// while a stub whose frontier pins to the window end looped with its
/// cross-attention tiling the window -- its placements reach the end by
/// attention drift, its kept prefix abandoned the tail, and its tail claim
/// is hollow.
fn whisper_tail_stub_may_claim(
    tail_shortfall_seconds: f32,
    stub_frontier_seconds: f32,
    window_end_seconds: f32,
) -> bool {
    tail_shortfall_seconds <= WHISPER_LADDER_TAIL_STUB_MAX_SHORTFALL_SECONDS
        && stub_frontier_seconds + WHISPER_LADDER_TAIL_STUB_WINDOW_END_MARGIN_SECONDS
            <= window_end_seconds
}

/// The pool position of the round that covers the most audio past the race
/// winner's placed-word frontier, or `None` when no round covers anything the
/// winner left out. `pool` holds one `(temperature, placed_frontier,
/// collapsed)` entry per pool member in round order: the frontier is `None` for
/// a round whose words could not be placed at all, and `collapsed` marks a
/// round that rides no measurable audio (the refusal
/// [`WHISPER_LADDER_STUB_POOL_MIN_EVIDENCE_SECONDS`] applies everywhere else),
/// which can never claim to cover a tail.
///
/// Only a strict improvement in frontier counts, so a round that merely
/// re-stamps the winner's last word loses and the earliest round keeps a tie --
/// the choice stays a function of the audio, not of pool order.
///
/// The challenger must also decode at no higher temperature than the winner.
/// Coverage alone is not licence to trade a cool decode for a hot one: a hot
/// round reaches the end of a window precisely because it drifts off the audio
/// and fills the rest with plausible filler ("heat can you ear haha ..."), so
/// it covers more audio while transcribing less of it. Capping the challenger's
/// temperature keeps the re-race pointed at the one swap it exists for -- a
/// LESS perturbed round that also went further -- and leaves the existing
/// incumbent alone when the only further-reaching round is a hotter one.
fn whisper_tail_coverage_challenger(
    pool: &[(f32, Option<f32>, bool)],
    winner_temperature: f32,
    winner_frontier: f32,
) -> Option<usize> {
    let min_frontier = winner_frontier + WHISPER_LADDER_TAIL_COVERAGE_MIN_PROGRESS_SECONDS;
    let mut challenger: Option<(usize, f32)> = None;
    for (index, (temperature, frontier, collapsed)) in pool.iter().enumerate() {
        let Some(frontier) = frontier.filter(|_| !*collapsed) else {
            continue;
        };
        if *temperature > winner_temperature
            || frontier < min_frontier
            || challenger.is_some_and(|(_, covered)| frontier <= covered)
        {
            continue;
        }
        challenger = Some((index, frontier));
    }
    challenger.map(|(index, _)| index)
}

/// Root-mean-square of the slice's RMS envelope frames over the
/// slice-relative seconds `[lo, hi)`. The frames are already RMS values, so
/// this is a dB-stable mean level for the region. `None` when the range is
/// empty, falls outside the measured envelope, or carries no signal.
fn whisper_slice_envelope_level(rms_frames: &[f32], lo: f32, hi: f32) -> Option<f32> {
    const FRAME_SECONDS: f64 =
        WHISPER_DTW_ENVELOPE_FRAME_COUNT as f64 / WHISPER_SAMPLE_RATE_HZ as f64;
    if rms_frames.len() < 2 || hi <= lo || lo < 0.0 {
        return None;
    }
    let lo_frame = (lo as f64 / FRAME_SECONDS).floor() as usize;
    let hi_frame = (hi as f64 / FRAME_SECONDS).floor() as usize;
    let lo_frame = lo_frame.min(rms_frames.len());
    let hi_frame = hi_frame.min(rms_frames.len());
    if hi_frame <= lo_frame {
        return None;
    }
    let window = &rms_frames[lo_frame..hi_frame];
    let rms = (window.iter().map(|value| value * value).sum::<f32>() / window.len() as f32).sqrt();
    (rms > 0.0_f32 && rms.is_finite()).then_some(rms)
}

/// Acoustic gate for the carry head-skip recovery: does the slice audio ahead
/// of the first placed word carry comparable signal to the decoded region?
/// Compares the RMS envelope levels of the head `[0, first_word_start)` and
/// the decoded region `[first_word_start, last_word_end)`; the head passes
/// when it sits within [`WHISPER_CARRY_HEAD_SKIP_MAX_DEFICIT_DB`] of the
/// decoded level. Frames where either level is unmeasurable fail closed.
fn whisper_slice_head_is_audible(
    rms_frames: &[f32],
    first_word_start: f32,
    last_word_end: f32,
) -> bool {
    if first_word_start <= 0.0 || last_word_end <= first_word_start {
        return false;
    }
    match (
        whisper_slice_envelope_level(rms_frames, 0.0, first_word_start),
        whisper_slice_envelope_level(rms_frames, first_word_start, last_word_end),
    ) {
        (Some(head), Some(speech)) => {
            20.0_f32 * (speech / head).log10() <= WHISPER_CARRY_HEAD_SKIP_MAX_DEFICIT_DB
        }
        _ => false,
    }
}

/// The carry head-skip recovery's graft decision as pure data, so tests pin
/// the graft/abort boundary: `None` (no hole words) grafts nothing and leaves
/// the carried decode untouched — the same postcondition every abort path
/// (failed re-decode, non-stop reason, missing base prompt) holds by
/// construction, since none of them reaches this decision.
#[derive(Debug)]
enum WhisperCarryHeadSkipGraft {
    /// Prepend these head words to the carried decode; the carried words and
    /// everything downstream of them (text tail, carry, stop reason) stay
    /// verbatim.
    Splice {
        hole_words: Vec<crate::WordTimestamp>,
    },
    /// The carried decode holds no real content after the skip and the
    /// re-decode genuinely covers the head: adopt its words and text wholesale.
    Swap,
}

/// The re-decode's words whose majority time sits before the carried decode's
/// first word, and whether they earn a wholesale swap or a head-only splice.
/// Pure punctuation/symbol stamps (a lone ".", "-", or a mojibake token) are
/// DTW artifacts, not words, so a grafted set holding only those grafts
/// nothing.
fn whisper_carry_head_skip_graft(
    carried_words: &[crate::WordTimestamp],
    recovered_words: &[crate::WordTimestamp],
    carried_first_start: f32,
) -> Option<WhisperCarryHeadSkipGraft> {
    let hole_words: Vec<crate::WordTimestamp> = recovered_words
        .iter()
        .filter(|word| {
            0.5 * (word.start + word.end) < carried_first_start
                && word.word.trim().chars().any(|c| c.is_alphanumeric())
        })
        .cloned()
        .collect();
    if hole_words.is_empty() {
        return None;
    }
    let carried_is_all_degenerate = carried_words
        .iter()
        .all(|word| word.end - word.start < WHISPER_CARRY_HEAD_SKIP_DEGENERATE_WORD_WIDTH);
    let recovered_covers_head = recovered_words.first().is_some_and(|word| {
        word.start + WHISPER_CARRY_HEAD_SKIP_MIN_PROGRESS < carried_first_start
    });
    if carried_is_all_degenerate && recovered_covers_head {
        Some(WhisperCarryHeadSkipGraft::Swap)
    } else {
        Some(WhisperCarryHeadSkipGraft::Splice { hole_words })
    }
}

/// Largest single RMS-envelope frame over the slice-relative seconds
/// `[lo, hi)` -- the peaked counterpart to [`whisper_slice_envelope_level`],
/// for gates that must catch a brief onset inside an otherwise quiet range (a
/// mean over the range would dilute a 0.2 s consonant onset into the pause
/// floor). Non-finite frames do not raise the peak. `None` when the range is
/// empty, falls outside the measured envelope, or carries no signal.
fn whisper_slice_envelope_peak(rms_frames: &[f32], lo: f32, hi: f32) -> Option<f32> {
    const FRAME_SECONDS: f64 =
        WHISPER_DTW_ENVELOPE_FRAME_COUNT as f64 / WHISPER_SAMPLE_RATE_HZ as f64;
    if rms_frames.len() < 2 || hi <= lo || lo < 0.0 {
        return None;
    }
    let lo_frame = (lo as f64 / FRAME_SECONDS).floor() as usize;
    let hi_frame = (hi as f64 / FRAME_SECONDS).floor() as usize;
    let lo_frame = lo_frame.min(rms_frames.len());
    let hi_frame = hi_frame.min(rms_frames.len());
    if hi_frame <= lo_frame {
        return None;
    }
    let peak = rms_frames[lo_frame..hi_frame]
        .iter()
        .copied()
        .fold(0.0_f32, |peak, frame| {
            if frame.is_finite() {
                peak.max(frame)
            } else {
                peak
            }
        });
    (peak > 0.0_f32).then_some(peak)
}

/// The RMS-envelope frames under every placed word, as the hole gate's
/// reference sample (helper so the percentile and the gate share framing).
fn whisper_carry_word_level_frames(rms_frames: &[f32], words: &[crate::WordTimestamp]) -> Vec<f32> {
    const FRAME_SECONDS: f64 =
        WHISPER_DTW_ENVELOPE_FRAME_COUNT as f64 / WHISPER_SAMPLE_RATE_HZ as f64;
    words
        .iter()
        .filter(|word| word.end > word.start)
        .filter_map(|word| {
            let lo_frame = (word.start as f64 / FRAME_SECONDS).floor() as usize;
            let hi_frame = (word.end as f64 / FRAME_SECONDS).floor() as usize;
            let lo_frame = lo_frame.min(rms_frames.len());
            let hi_frame = hi_frame.min(rms_frames.len());
            (hi_frame > lo_frame).then(|| rms_frames[lo_frame..hi_frame].to_vec())
        })
        .flatten()
        .collect()
}

/// Peaked reference level for the interior-hole gate: the 90th-percentile
/// RMS-envelope frame under the slice's placed words themselves. Speech is
/// quiet far more often than loud, so a percentile of the word frames sits
/// well under a shout yet still far above a real pause's floor, which keeps
/// the gate from admitting every wide inter-clause breath while the gap's own
/// peak (even a lone soft onset frame) still clears it.
fn whisper_carry_word_surface_level(
    rms_frames: &[f32],
    words: &[crate::WordTimestamp],
) -> Option<f32> {
    let mut frames = whisper_carry_word_level_frames(rms_frames, words);
    if frames.is_empty() {
        return None;
    }
    frames.sort_by(f32::total_cmp);
    let index = frames.len().saturating_sub(1).saturating_mul(90) / 100;
    frames
        .get(index)
        .copied()
        .filter(|frame| frame.is_finite() && *frame > 0.0)
}

/// Interior carry-skip holes in a placed word list: consecutive word pairs
/// whose gap is at least [`WHISPER_CARRY_HOLE_MIN_GAP_SECONDS`] wide AND still
/// audible at the slice's placed-word level (deficit gate
/// [`WHISPER_CARRY_HOLE_MAX_DEFICIT_DB`]), i.e. real speech the carried decode
/// left unstamped between the words it did place. The head before the first
/// word and the tail after the last word are deliberately not holes -- those
/// carry shapes have their own recoveries (the head-skip graft and the
/// ladder's audible-tail re-race), and re-covering them here would graft the
/// same audio twice.
fn whisper_carry_interior_holes(
    words: &[crate::WordTimestamp],
    rms_frames: Option<&[f32]>,
) -> Vec<WhisperCarryHole> {
    let Some(rms_frames) = rms_frames else {
        return Vec::new();
    };
    let Some(surface) = whisper_carry_word_surface_level(rms_frames, words) else {
        return Vec::new();
    };
    let trace_holes = whisper_ladder_debug_enabled();
    if trace_holes {
        eprintln!(
            "openasr_whisper_greedy_decode stage=carry_hole_skip event=hole_scan words={} surface={surface:.5}",
            words.len()
        );
    }
    words
        .windows(2)
        .enumerate()
        .filter_map(|(boundary, pair)| {
            let (left, right) = (&pair[0], &pair[1]);
            let (lo, hi) = (left.end, right.start);
            if hi - lo < WHISPER_CARRY_HOLE_MIN_GAP_SECONDS {
                return None;
            }
            let peak = whisper_slice_envelope_peak(rms_frames, lo, hi);
            let hole = peak
                .and_then(|peak| {
                    let deficit = 20.0_f32 * (surface / peak).log10();
                    (deficit.is_finite() && deficit <= WHISPER_CARRY_HOLE_MAX_DEFICIT_DB)
                        .then_some(WhisperCarryHole { boundary, lo, hi })
                });
            if trace_holes {
                match peak {
                    None => eprintln!(
                        "openasr_whisper_greedy_decode stage=carry_hole_skip event=hole_scan_gap boundary={boundary} gap={lo:.2}..{hi:.2} peak=none rejected=unmeasurable"
                    ),
                    Some(peak) => eprintln!(
                        "openasr_whisper_greedy_decode stage=carry_hole_skip event=hole_scan_gap boundary={boundary} gap={lo:.2}..{hi:.2} peak={peak:.5} deficit={:.1} admitted={}",
                        20.0_f32 * (surface / peak).log10(),
                        hole.is_some()
                    ),
                }
            }
            hole
        })
        .collect()
}

/// Lowercased ASCII-alphanumeric word units of a display token ("heart...the"
/// -> ["heart", "the"]), so the dedupe can say whether a placed word already
/// COVERED a recovered word's content regardless of the merged/punctuated
/// form DTW stitching reports it in.
fn whisper_carry_normalized_word_units(word: &str) -> Vec<String> {
    word.split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|unit| !unit.is_empty())
        .map(|unit| unit.chars().flat_map(|c| c.to_lowercase()).collect())
        .collect()
}

/// Whether a re-decode word that credits to a hole is a DUPLICATE of content
/// the carried decode already owns, in which case grafting it would emit a
/// word the transcript already has (or a word-for-word misread of one).
/// Returns the rejection reason, or `None` when the word is genuinely new
/// speech for the hole. The re-decode runs on the SAME slice and re-stamps the
/// words the carry placed, only on its own timing grid, so a grafted word that
/// re-states an already-placed word is a duplicate, not a recovery. Pure so
/// the unit tests pin each reject shape exactly as they pin the admissible
/// recovery.
fn whisper_carry_graft_duplicate_reason(
    word: &crate::WordTimestamp,
    majority: f32,
    carried_words: &[crate::WordTimestamp],
    right_boundary: Option<&crate::WordTimestamp>,
) -> Option<&'static str> {
    let word_units = whisper_carry_normalized_word_units(&word.word);
    // Same-content re-stamp: a placed word with the same content whose span
    // OVERLAPS the graft's span. The carry already stamped this word over this
    // audio; the re-decode is just re-timing it. Subsumes the old stretch-cover
    // case (a stretched same-content placed word spanning the graft's majority
    // necessarily overlaps the graft's span). A same-content placed word that
    // is only a NEIGHBOR (no span overlap) is a genuine repeat the speaker made
    // twice -- the carry caught the first, the re-decode the second -- and
    // stays.
    for placed in carried_words {
        if placed.start < word.end
            && word.start < placed.end
            && whisper_carry_normalized_word_units(&placed.word)
                .iter()
                .any(|unit| word_units.contains(unit))
        {
            return Some("duplicate_overlap");
        }
    }
    // Right-boundary echo: the graft's content matches the word the carry
    // placed right after the hole and the graft sits at or before that word --
    // the re-decode re-timed the right-boundary word earlier into the gap
    // instead of supplying the missing speech between the words. Only the RIGHT
    // boundary is gated: a same-content left-boundary match with no overlap is
    // a legitimate repeat after the boundary.
    if let Some(right) = right_boundary
        && majority <= right.start
        && whisper_carry_normalized_word_units(&right.word)
            .iter()
            .any(|unit| word_units.contains(unit))
    {
        return Some("boundary_echo");
    }
    // Slot conflict over a normal word: a placed word of DIFFERENT content
    // already owns the graft's majority time and is narrow (a normal stamp, not
    // a stretch) -- the re-decode is misreading that word, not adding speech
    // the carry skipped. New words recovered under a stretched placed word are
    // the recovery, so only narrow placed words own their slot.
    for placed in carried_words {
        if placed.start <= majority
            && majority <= placed.end
            && placed.end - placed.start < WHISPER_CARRY_HOLE_MAX_SLOT_CONFLICT_WIDTH_SECONDS
            && !whisper_carry_normalized_word_units(&placed.word)
                .iter()
                .any(|unit| word_units.contains(unit))
        {
            return Some("slot_conflict");
        }
    }
    None
}

/// The carried decode's stretched stamps directly after a hole: the swallow
/// chain the hole's credit window reaches across. A swallow leaves only a
/// token gap in front of the first stretched stamp (the stamp whose DTW
/// window the DTW stretched over the jumped audio), so the lost phrase sits
/// under that stamp and any narrower stamp after it, and a re-decode word
/// crediting under those spans is the phrase the gap alone cannot name. A
/// stamp strictly WIDER than [`WHISPER_CARRY_HOLE_MAX_GRAFT_WIDTH_SECONDS`]
/// is the chain's member: that is the bound the graft's own width gate runs
/// for its re-decode stamps, so real single-word stamps -- at or under 1 s
/// across the suite -- never chain, while the swallow's multi-word DTW
/// stretches do. Pure so tests pin the chain exactly as they pin the graft.
fn whisper_carry_hole_swallow_chain(
    carried_words: &[crate::WordTimestamp],
    hole: &WhisperCarryHole,
) -> Vec<usize> {
    let mut chain = Vec::new();
    let mut index = hole.boundary + 1;
    while carried_words
        .get(index)
        .is_some_and(|stamp| stamp.end - stamp.start > WHISPER_CARRY_HOLE_MAX_GRAFT_WIDTH_SECONDS)
    {
        chain.push(index);
        index += 1;
    }
    chain
}

/// The per-candidate gates of the interior-hole graft run against a given
/// credit window, in one place so the gap-credit probe and the splice loop
/// admit the SAME word set: the rejection reason, or `None` when the word
/// credits. Order and reasons mirror the historical inline checks so the
/// trace lines stay stable; `no_content` is the silent skip (a contentless
/// stamp never traces, as before).
fn whisper_carry_hole_graft_candidate(
    word: &crate::WordTimestamp,
    window_lo: f32,
    window_hi: f32,
    carried_words: &[crate::WordTimestamp],
    right_boundary: Option<&crate::WordTimestamp>,
    support_level: Option<f32>,
    rms_frames: Option<&[f32]>,
) -> Option<&'static str> {
    // Content-bearing stamps only: a lone "." or a mojibake run is a
    // DTW artifact, not the swallowed word a hole holds.
    if !word.word.trim().chars().any(|c| c.is_alphanumeric()) {
        return Some("no_content");
    }
    let majority = 0.5 * (word.start + word.end);
    if majority < window_lo || majority > window_hi {
        return Some("outside_window");
    }
    // The re-decode's own stretched stamps and its low-probability
    // fill are not the lost word; they are its copy of the SAME
    // swallow/loop noise that stretched (or filled) this hole in the
    // decode that came before, only re-timed onto its own grid. The
    // lost word is narrow and confident.
    if word.end - word.start >= WHISPER_CARRY_HOLE_MAX_GRAFT_WIDTH_SECONDS
        || word
            .confidence
            .is_none_or(|confidence| confidence < WHISPER_CARRY_HOLE_MIN_GRAFT_WORD_CONFIDENCE)
    {
        return Some("degrade");
    }
    // Skip the re-decode word when it duplicates content the carried
    // decode already owns (a same-word re-stamp over this audio, a
    // re-timing of the right-boundary word into the gap, or a
    // word-for-word misread of a normal placed word) rather than
    // supplying the speech the hole holds.
    if let Some(reason) =
        whisper_carry_graft_duplicate_reason(word, majority, carried_words, right_boundary)
    {
        return Some(reason);
    }
    // Audio support: skip a stamp whose own span sits on silence (a
    // pause wrinkle word the loop emitted into the hole's air rather
    // than the hole's lost speech).
    if let Some(rms_frames) = rms_frames {
        let supported = match (
            support_level,
            whisper_slice_envelope_peak(rms_frames, word.start, word.end),
        ) {
            (Some(surface), Some(peak)) => {
                20.0_f32 * (surface / peak).log10() <= WHISPER_CARRY_HOLE_WORD_MAX_DEFICIT_DB
            }
            _ => false,
        };
        if !supported {
            return Some("no_audio_support");
        }
    }
    None
}

/// The interior-hole graft decision: the re-decode words to insert into the
/// carried word list, each consumed by the hole its majority time credits it
/// to, or `None` when the re-decode supplies nothing the carried decode
/// lacks. A hole whose right side is a stretch chain also credits and
/// removes the stamps the chain covers (see
/// [`whisper_carry_hole_swallow_chain`]) -- but only when the re-decode
/// actually recovers speech in the hole's own gap (a word crediting under
/// the bare hole window); a hole the re-decode cannot recover is a pause or
/// seam, not a swallow, and the stamps its right side is wide are just wide
/// words the carry already owns, so words crediting under them are
/// re-readings of stamped audio the splice would duplicate. Pure so the
/// unit tests pin the credit window, the dedupe and the nothing-to-insert
/// abort exactly as they pin the head-skip graft.
fn whisper_carry_interior_hole_graft(
    carried_words: &[crate::WordTimestamp],
    recovered_words: &[crate::WordTimestamp],
    holes: &[WhisperCarryHole],
    rms_frames: Option<&[f32]>,
) -> Option<Vec<crate::WordTimestamp>> {
    let trace_graft =
        whisper_ladder_debug_enabled() && !holes.is_empty() && !recovered_words.is_empty();
    // Audio support for admitted words: a re-decode word is only the lost
    // speech when the audio under ITS OWN span actually sounds like the speech
    // the rest of the slice decodes at. The re-decode's DTW stamps live on
    // their own time grid and can trail into a neighboring pause, and a
    // pause-ghost word (loop filler stamped over silence) sounds orders of
    // magnitude below the placed words, so measured under the placed words'
    // surface level it fails the same deficit gate the hole itself passed.
    let support_level =
        rms_frames.and_then(|rms| whisper_carry_word_surface_level(rms, carried_words));
    let mut hole_words: Vec<Vec<crate::WordTimestamp>> = vec![Vec::new(); holes.len()];
    let mut used = vec![false; recovered_words.len()];
    let mut grafted = 0usize;
    for (hole_index, hole) in holes.iter().enumerate() {
        let right_boundary = carried_words.get(hole.boundary.saturating_add(1));
        let window_lo = hole.lo - WHISPER_CARRY_HOLE_WINDOW_MARGIN_BEFORE_SECONDS;
        let basic_window_hi = hole.hi + WHISPER_CARRY_HOLE_WINDOW_MARGIN_AFTER_SECONDS;
        // Swallow reach: the credit window is the hole's own gap plus the
        // stamps the carried decode stretched over the jumped audio (the
        // swallow chain); a recovered word under those spans is the phrase
        // the bare gap cannot name. The reach is gated on GAP CREDIT: at
        // least one re-decode word passing every gate inside the hole's own
        // bare window. In a genuine swallow the carry jumped over audible
        // speech, so the re-decode starts the recovered phrase right in the
        // gap. When the gap itself yields nothing (a seam pause, the tail
        // of the previous word), the wide stamps on the right are just wide
        // words -- usually confirmed by the re-decode's own same-content
        // re-stamps, which the dedupe rejects -- and a word crediting under
        // them is a second, conflicting reading of audio the carry already
        // stamped: grafting it duplicates the word instead of recovering it.
        let gap_credit = recovered_words.iter().any(|word| {
            whisper_carry_hole_graft_candidate(
                word,
                window_lo,
                basic_window_hi,
                carried_words,
                right_boundary,
                support_level,
                rms_frames,
            )
            .is_none()
        });
        // The swallow chain the hole's credit window reaches across, and
        // where the window ends: at the chain's last stretch when the gap
        // credit justifies the reach, else at the hole's own edge.
        let swallow = if gap_credit {
            whisper_carry_hole_swallow_chain(carried_words, hole)
        } else {
            Vec::new()
        };
        let credit_hi = swallow
            .last()
            .and_then(|&index| carried_words.get(index))
            .map_or(hole.hi, |stamp| stamp.end);
        let window_hi = credit_hi + WHISPER_CARRY_HOLE_WINDOW_MARGIN_AFTER_SECONDS;
        if trace_graft {
            eprintln!(
                "openasr_whisper_greedy_decode stage=carry_hole_skip event=hole_window hole={} window={:.2}..{:.2} swallow={} gap_credit={}",
                hole_index,
                window_lo,
                window_hi,
                swallow
                    .iter()
                    .map(|index| index.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                gap_credit
            );
        }
        for (index, word) in recovered_words.iter().enumerate() {
            if used[index] {
                continue;
            }
            if let Some(reason) = whisper_carry_hole_graft_candidate(
                word,
                window_lo,
                window_hi,
                carried_words,
                right_boundary,
                support_level,
                rms_frames,
            ) {
                if trace_graft && reason != "no_content" {
                    let majority = 0.5 * (word.start + word.end);
                    eprintln!(
                        "openasr_whisper_greedy_decode stage=carry_hole_skip event=hole_candidate hole={} word={:?} span={:.2}..{:.2} majority={majority:.2} rejected={reason}",
                        hole_index, word.word, word.start, word.end
                    );
                }
                continue;
            }
            used[index] = true;
            grafted += 1;
            if trace_graft {
                let majority = 0.5 * (word.start + word.end);
                eprintln!(
                    "openasr_whisper_greedy_decode stage=carry_hole_skip event=hole_admitted hole={} word={:?} span={:.2}..{:.2} majority={majority:.2}",
                    hole_index, word.word, word.start, word.end
                );
            }
            hole_words[hole_index].push(word.clone());
        }
        hole_words[hole_index].sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }
    if grafted == 0 {
        return None;
    }
    // Swallow replacement: a stretched stamp the chain covers whose whole
    // span sits inside the graft's span and whose text the graft re-supplies
    // would otherwise sit under the recovered words forever -- a double
    // stamp of the same audio (the stretched window the swallow left plus
    // the narrow recovery). The graft owns that audio now, so the stamp is
    // replaced; a stamp the graft cannot re-supply (different content) or
    // that pokes past the graft's span stays, fail-open, keeping its text.
    let mut replaced = Vec::new();
    for (hole_index, hole) in holes.iter().enumerate() {
        let [Some(first), Some(last)] = [
            hole_words[hole_index].first(),
            hole_words[hole_index].last(),
        ] else {
            continue;
        };
        let (graft_lo, graft_hi) = (first.start, last.end);
        for index in whisper_carry_hole_swallow_chain(carried_words, hole) {
            let stamp = &carried_words[index];
            let units = whisper_carry_normalized_word_units(&stamp.word);
            if stamp.start >= graft_lo
                && stamp.end <= graft_hi
                && hole_words[hole_index].iter().any(|graft| {
                    whisper_carry_normalized_word_units(&graft.word)
                        .iter()
                        .any(|unit| units.contains(unit))
                })
            {
                if trace_graft {
                    eprintln!(
                        "openasr_whisper_greedy_decode stage=carry_hole_skip event=hole_stretch_replaced hole={} word={:?} span={:.2}..{:.2}",
                        hole_index, stamp.word, stamp.start, stamp.end
                    );
                }
                replaced.push(index);
            }
        }
    }
    replaced.sort_unstable();
    replaced.dedup();
    // Splice at the hole boundaries. Holes are emitted in boundary order (one
    // hole per consecutive-word pair), so a single forward scan files every
    // hole's recovered words between exactly the words that flank it, and a
    // stamp the graft replaced above is skipped in the same pass. A hole
    // flushes at its boundary even when that index itself is in a previous
    // hole's replaced set, so its grafts still land.
    let mut spliced = Vec::with_capacity(carried_words.len() + grafted - replaced.len());
    let mut hole_front = 0usize;
    for (index, word) in carried_words.iter().enumerate() {
        if !replaced.contains(&index) {
            spliced.push(word.clone());
        }
        while hole_front < holes.len() && holes[hole_front].boundary == index {
            spliced.extend(std::mem::take(&mut hole_words[hole_front]));
            hole_front += 1;
        }
    }
    Some(spliced)
}

/// The tail mirror of [`whisper_slice_head_is_audible`], for the ladder's
/// audible-tail coverage re-race: does the audio AFTER the last placed word
/// carry comparable signal to what the window decoded? Compares the tail
/// `[last_word_end, window_end)` against the decoded `[0, last_word_end)`
/// under the same tolerance, so a decode that stopped while the speaker was
/// still talking is told apart from one that stopped at a real pause. Levels
/// that cannot be measured fail closed (no re-race).
fn whisper_slice_tail_is_audible(rms_frames: &[f32], last_word_end: f32, window_end: f32) -> bool {
    if last_word_end <= 0.0 || window_end <= last_word_end {
        return false;
    }
    match (
        whisper_slice_envelope_level(rms_frames, last_word_end, window_end),
        whisper_slice_envelope_level(rms_frames, 0.0, last_word_end),
    ) {
        (Some(tail), Some(decoded)) => {
            20.0_f32 * (decoded / tail).log10() <= WHISPER_LADDER_TAIL_MAX_DEFICIT_DB
        }
        _ => false,
    }
}

/// Run one temperature-0 (or re-decode) greedy pass over an already-encoded
/// slice: build a fresh self-KV/step runner for the given `temperature`, drive
/// the shared greedy driver, and hand back the text plus the cross-attention
/// alignments captured during this pass. The encoder is NOT re-run here, so a
/// temperature-fallback re-decode costs one extra decoder pass, not an encode.
#[allow(clippy::too_many_arguments)]
fn run_whisper_decode_round(
    execution: &WhisperGgmlExecutionMetadata,
    decoder_persistent_static: &mut WhisperDecoderPersistentStaticSession,
    decoder_weights: &WhisperDecoderWeightSeam,
    tokenizer: &WhisperTokenizer,
    request_options: &GgmlAsrExecutionOptions,
    prelude_summary: &str,
    encoder_summary: &str,
    plan_cache_base: WhisperDecoderStepPlanCacheBase,
    initial_prompt_tokens: &[u32],
    encoder_hidden_f32: &[f32],
    eot_token_id: u32,
    max_generated_tokens: usize,
    needs_encoder_hidden_in_step: bool,
    decoder_cross_flash_attention: bool,
    decoder_collect_cross_attention: bool,
    temperature: f32,
    sample_seed: u64,
    trace: &WhisperGgmlTrace,
    control: &std::sync::Arc<crate::api::backend::TranscriptionControl>,
    decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    unstable_decode_text: Option<&crate::api::backend::UnstableDecodeTextObserver>,
    reuse_mode: GgmlDecodeReuseMode,
) -> Result<(WhisperDecodeCandidate, Seq2SeqGreedyDecodeResult), WhisperGgmlExecutorError> {
    let decoder_persistent_weights = &decoder_persistent_static.cache;
    let decode_loop_span = trace.start_stage("decode_loop");
    let decode_loop_start = Instant::now();
    let incremental_threads = if crate::models::graph_runtime_config::linux_x86_openmp()
        && !decoder_collect_cross_attention
    {
        whisper_incremental_threads(
            decoder_persistent_static.graph_config,
            decoder_persistent_static.loaded_f16_weight_mode,
            (execution.decoder_layers, execution.decoder_hidden_size),
            crate::models::graph_runtime_config::request_inference_threads_override(),
            crate::models::graph_runtime_config::has_explicit_thread_override(),
        )
    } else {
        None
    };
    let mut step_runner = WhisperGreedyDecodeStepRunnerAdapter {
        incremental_threads,
        execution,
        decoder_weights,
        trace,
        decode_loop_start,
        decode_steps_completed: 0,
        decode_temperature: temperature,
        decode_sample_seed: sample_seed,
        plan_cache_base,
        decoder_graph_config: WhisperDecoderGraphExecutionConfig {
            attention_heads: execution.decoder_attention_heads,
            use_self_flash_attention: whisper_decoder_self_flash_attention_enabled(),
            use_cross_flash_attention: decoder_cross_flash_attention,
            collect_cross_attention: decoder_collect_cross_attention,
            layer_norm_epsilon: 1.0e-5_f32,
        },
        decoder_persistent_weights,
        decoder_self_kv_state: WhisperDecoderSelfKvCacheState::new(),
        decoder_reuse: &mut decoder_persistent_static.reuse,
        decoder_graph_runner: &mut decoder_persistent_static.runner,
        reuse_mode,
        decoder_graph_input: WhisperDecoderGraphExecutionInput {
            decoder_prefix_tokens: Vec::with_capacity(
                initial_prompt_tokens
                    .len()
                    .saturating_add(max_generated_tokens),
            ),
            encoder_hidden_state: if needs_encoder_hidden_in_step {
                encoder_hidden_f32.to_vec()
            } else {
                Vec::new()
            },
            encoder_layout: WhisperDecoderHiddenStateLayout::SequenceHidden,
        },
        decoder_step_input: WhisperDecoderStepSeamInput {
            encoder_frames: plan_cache_base.encoder_frames,
            encoder_hidden_size: plan_cache_base.encoder_hidden_size,
            step_index: 0,
            position_offset: 0,
        },
        decoder_tensor_cache: WhisperDecoderExecutionTensorCache::default(),
        plan_by_token_count: BTreeMap::new(),
        token_alignments: Vec::new(),
        last_step_compute_evidence: None,
    };
    let decode_text_token_ids = |token_ids: &[u32]| {
        tokenizer.decode_text_token_ids(token_ids).map_err(|error| {
            Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                reason: error.to_string(),
            }
        })
    };
    let config = BuiltinSeq2SeqDecodePolicyConfigInput {
        initial_prompt_tokens: initial_prompt_tokens.to_vec(),
        eot_token_id,
        vocab_size: execution.vocab_size,
        max_generated_tokens,
    };
    let decode = match run_whisper_greedy_decode_loop(
        &config,
        tokenizer,
        request_options.phrase_bias.as_ref(),
        &mut step_runner,
        &decode_text_token_ids,
        control,
        decode_work_progress,
        unstable_decode_text,
    ) {
        Ok(decode) => {
            decode_loop_span.finish_with_extra(
                "ok",
                &format!(
                    "steps_executed={} generated_tokens={} max_generated_tokens={} temperature={temperature}",
                    step_runner.decode_steps_completed,
                    decode.generated_tokens.len(),
                    config.max_generated_tokens
                ),
            );
            decode
        }
        // Hitting the token budget without EOT degrades to the generated
        // prefix (mirrors cohere/moonshine/qwen) instead of failing the whole
        // call. A cut-short by budget is NOT a repetition loop, so the
        // temperature fallback leaves it to the (separate) budget-salvage
        // handling below and does not ladder it.
        Err(Seq2SeqGreedyDecodeError::EotNotReachedBeforeMaxTokens {
            generated_tokens,
            generated_probabilities,
            max_generated_tokens,
        }) => {
            decode_loop_span.finish_with_extra(
                "degraded-max-tokens-cap",
                &format!(
                    "steps_executed={} generated_tokens={} max_generated_tokens={max_generated_tokens}",
                    step_runner.decode_steps_completed,
                    generated_tokens.len(),
                ),
            );
            eprintln!(
                "openasr_whisper_ggml_executor stage=decode_loop event=max_tokens_cap_degraded status=partial-returned max_generated_tokens={max_generated_tokens} generated_tokens={}",
                generated_tokens.len(),
            );
            let text = decode_text_token_ids(&generated_tokens)
                .map_err(map_greedy_decode_error)
                .map_err(|error| {
                    decorate_decoder_boundary_error(error, prelude_summary, encoder_summary)
                })?;
            Seq2SeqGreedyDecodeResult {
                text,
                generated_tokens,
                generated_probabilities,
                stop_reason: Seq2SeqGreedyDecodeStopReason::BudgetExhausted,
                guard_trip_ngram_len: None,
            }
        }
        Err(error) => {
            decode_loop_span.finish_with_extra(
                "err",
                &format!(
                    "steps_executed={} max_generated_tokens={}",
                    step_runner.decode_steps_completed, config.max_generated_tokens
                ),
            );
            return Err(decorate_decoder_boundary_error(
                map_greedy_decode_error(error),
                prelude_summary,
                encoder_summary,
            ));
        }
    };
    let candidate = WhisperDecodeCandidate {
        text_trimmed: decode.text.trim().to_string(),
        token_alignments: std::mem::take(&mut step_runner.token_alignments),
    };
    Ok((candidate, decode))
}

#[allow(clippy::too_many_arguments)]
fn run_whisper_decode_loop(
    execution: &WhisperGgmlExecutionMetadata,
    decoder_persistent_static: &mut WhisperDecoderPersistentStaticSession,
    decoder_weights: &WhisperDecoderWeightSeam,
    tokenizer_and_initial_prompt: (&WhisperTokenizer, &[u32]),
    request_options: &GgmlAsrExecutionOptions,
    prelude_result: &WhisperEncoderPreludeSeamResult,
    encoder_result: &WhisperEncoderGraphSeamResult,
    audio_duration_seconds: f32,
    word_audio_rms_frames: Option<&[f32]>,
    decoder_persistent_cache_populated: bool,
    trace: &WhisperGgmlTrace,
    control: &std::sync::Arc<crate::api::backend::TranscriptionControl>,
    decode_work_progress: Option<&crate::api::backend::WorkProgressObserver>,
    unstable_decode_text: Option<&crate::api::backend::UnstableDecodeTextObserver>,
    reuse_mode: GgmlDecodeReuseMode,
) -> Result<WhisperExecutionOutput, WhisperGgmlExecutorError> {
    let prelude_summary = match prelude_result {
        WhisperEncoderPreludeSeamResult::GraphExecuted {
            runner_id,
            output_frames,
            output_hidden_size,
            ..
        } => format!(
            "encoder prelude graph executed via runner '{runner_id}' (frames={output_frames}, hidden={output_hidden_size})"
        ),
    };
    let encoder_summary = match encoder_result {
        WhisperEncoderGraphSeamResult::GraphExecuted {
            runner_id,
            layer_count,
            output_frames,
            output_hidden_size,
            ..
        } => format!(
            "encoder graph executed via runner '{runner_id}' (layers={layer_count}, frames={output_frames}, hidden={output_hidden_size})"
        ),
    };

    let (tokenizer, initial_prompt_tokens) = tokenizer_and_initial_prompt;
    let initial_prompt_tokens = initial_prompt_tokens.to_vec();
    let decoder_persistent_weights = &decoder_persistent_static.cache;
    let persistent_weight_plan = &decoder_persistent_static.plan;
    let (encoder_frames, encoder_hidden_size, encoder_hidden_f32) = match encoder_result {
        WhisperEncoderGraphSeamResult::GraphExecuted {
            output_frames,
            output_hidden_size,
            output_hidden_f32,
            ..
        } => (
            *output_frames,
            *output_hidden_size,
            output_hidden_f32.as_slice(),
        ),
    };
    emit_encoder_hidden_probe_trace(encoder_hidden_f32, encoder_frames, encoder_hidden_size);
    let max_generated_tokens = decode_generated_token_step_cap(
        execution.max_target_positions,
        initial_prompt_tokens.len(),
    )
    .map_err(|error| decorate_decoder_boundary_error(error, &prelude_summary, &encoder_summary))?;
    validate_whisper_self_kv_schedule(
        decoder_persistent_static.decoder_state,
        initial_prompt_tokens.len(),
        max_generated_tokens,
    )
    .map_err(|error| decorate_decoder_boundary_error(error, &prelude_summary, &encoder_summary))?;
    let plan_cache_base = WhisperDecoderStepPlanCacheBase {
        metadata: WhisperDecoderGraphMetadata {
            decoder_layers: execution.decoder_layers,
            decoder_hidden_size: execution.decoder_hidden_size,
            decoder_attention_heads: execution.decoder_attention_heads,
            vocab_size: execution.vocab_size,
            semantic_context_positions: execution.max_target_positions,
        },
        encoder_frames,
        encoder_hidden_size,
    };
    if !decoder_persistent_cache_populated {
        trace
            .run_stage("decoder_persistent_cache", || {
                decoder_persistent_weights.populate_cross_attention_stage(
                    &mut decoder_persistent_static.runner,
                    persistent_weight_plan,
                    encoder_hidden_f32,
                    WhisperDecoderHiddenStateLayout::SequenceHidden,
                )
            })
            .map_err(|error| {
                decorate_decoder_boundary_error(
                    map_decoder_graph_execution_error(
                        WHISPER_DECODER_GRAPH_RUNNER_ID,
                        0,
                        initial_prompt_tokens.len(),
                        error,
                    ),
                    &prelude_summary,
                    &encoder_summary,
                )
            })?;
    }
    let eot_token_id = tokenizer
        .end_of_text_token_id()
        .unwrap_or(execution.eos_token_id);
    let needs_encoder_hidden_in_step =
        !decoder_persistent_weights.supports_cross_attention_for_plan(persistent_weight_plan);
    let word_timestamp_mode = whisper_word_timestamp_mode(request_options);
    let (decoder_cross_flash_attention, decoder_collect_cross_attention) =
        whisper_decoder_cross_attention_flags(
            whisper_decoder_cross_flash_attention_enabled(),
            request_options,
        );
    // Whisper language auto-detection (LID): only when the request language is
    // auto (unset) and the pack is multilingual. Runs one decoder step over
    // `[<sot>]`, reusing the encoder + the cross-attention cache populated above
    // (no second encoder run). Fail-open: any failure leaves the language unset.
    let detected_language: Option<String> = if request_options
        .language
        .as_deref()
        .map(str::trim)
        .filter(|code| !code.is_empty())
        .is_none()
        && execution.vocab_size > WHISPER_ENGLISH_ONLY_MAX_VOCAB_SIZE
    {
        let detect_config = WhisperDecoderGraphExecutionConfig {
            attention_heads: execution.decoder_attention_heads,
            use_self_flash_attention: whisper_decoder_self_flash_attention_enabled(),
            use_cross_flash_attention: decoder_cross_flash_attention,
            collect_cross_attention: false,
            layer_norm_epsilon: 1.0e-5_f32,
        };
        build_whisper_decoder_graph_plan(
            plan_cache_base.metadata,
            &decoder_weights.graph_binding,
            &decoder_weights.graph_materialization,
            plan_cache_base.input_shape(1),
        )
        .ok()
        .and_then(|detect_plan| {
            super::lid::detect_whisper_language_sot_step(
                &mut decoder_persistent_static.runner,
                decoder_persistent_weights,
                &detect_plan,
                &decoder_weights.tensor_source,
                detect_config,
                tokenizer,
                encoder_hidden_f32,
                execution.vocab_size,
            )
        })
    } else {
        None
    };
    // Rebuild the prefix with the detected language. Detecting "en" yields a
    // byte-identical prefix to the unset path (so English audio is unchanged);
    // a missing `<|code|>` token fails open to the unset prefix.
    let initial_prompt_tokens = match detected_language.as_deref() {
        Some(code) => {
            build_whisper_initial_prompt_tokens(execution, tokenizer, request_options, Some(code))
                .unwrap_or(initial_prompt_tokens)
        }
        None => initial_prompt_tokens,
    };
    // Round 1 is always a pure temperature-0 (argmax) greedy pass, so a slice
    // that decodes cleanly on the first try takes this path and is byte-
    // identical to before the temperature ladder was added. Only when that
    // pass is cut short by the degenerate-repetition guard -- the loop locks
    // into a repeated phrase and the guard truncates it, losing the real
    // speech that followed -- do we ladder the temperature up (whisper-
    // timestamped's fallback), re-decoding the SAME encoded slice (no second
    // encoder run) with a seeded sampler until the attractor breaks, and keep
    // the longest non-looping text. This recovers the speech the guard dropped
    // (e.g. a "Thank you" x N backchannel that, at T=0, locks the whole 30 s
    // window into the phrase) while leaving every healthy slice untouched.
    // One greedy pass over the already-encoded slice at a given prompt,
    // generated-token budget and temperature. Round 1 (below) is the plain
    // temperature-0 (argmax) carry pass; the fallback ladder re-runs it with
    // elevated temperature on the same prompt, and the carry head-skip
    // recovery further down re-runs it with the base (carry-less) prompt.
    let mut decode_round = |prompt_tokens: &[u32],
                            prompt_max_generated_tokens: usize,
                            temperature: f32,
                            seed: u64,
                            round: usize| {
        run_whisper_decode_round(
            execution,
            decoder_persistent_static,
            decoder_weights,
            tokenizer,
            request_options,
            &prelude_summary,
            &encoder_summary,
            plan_cache_base,
            prompt_tokens,
            encoder_hidden_f32,
            eot_token_id,
            prompt_max_generated_tokens,
            needs_encoder_hidden_in_step,
            decoder_cross_flash_attention,
            decoder_collect_cross_attention,
            temperature,
            seed,
            trace,
            control,
            decode_work_progress,
            unstable_decode_text,
            reuse_mode,
        )
        .map(
            |(candidate, result)| {
                // Round 1 is the plain greedy (temperature 0) pass; only report
                // the elevated-temperature ladder rounds.
                if round >= 2 {
                    eprintln!(
                        "openasr_whisper_greedy_decode stage=temperature_ladder event=round_completed round={round} temperature={temperature} text_len={} stop_reason={:?}",
                        candidate.text_trimmed.len(),
                        result.stop_reason
                    );
                    if whisper_ladder_debug_enabled() {
                        eprintln!(
                            "openasr_whisper_greedy_decode stage=temperature_ladder event=round_debug round={round} temperature={temperature} stop_reason={:?} evidence_secs={:?} text={:?}",
                            result.stop_reason,
                            whisper_ladder_evidence_span_seconds(&candidate, audio_duration_seconds)
                                .map(|secs| (secs * 1000.0).round() / 1000.0),
                            candidate.text_trimmed
                        );
                    }
                }
                (candidate, result)
            },
        )
    };
    // True when this decode was seeded from a longform inter-slice carry
    // (`<|startofprev|>` prompt tokens): the ladder's carry-less round and the
    // carry head-skip recovery below both only make sense under a carry.
    let carry_prompt_active = request_options.longform_prompt_carry_enabled()
        && request_options
            .prompt_token_ids
            .as_deref()
            .is_some_and(|token_ids| !token_ids.is_empty());
    // Set when the ladder's carry-less (base-prompt) round won: its decode is
    // already the base-prompt re-decode, so the head-skip recovery below must
    // not re-run the same re-decode and graft a duplicated head.
    let mut carry_less_round_won = false;
    let (mut candidate, mut decode) = decode_round(
        &initial_prompt_tokens,
        max_generated_tokens,
        0.0,
        WHISPER_TEMPERATURE_LADDER_BASE_SEED,
        1,
    )
    .map_err(|e| decorate_decoder_boundary_error(e, &prelude_summary, &encoder_summary))?;
    if decode.stop_reason == Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard
        && whisper_temperature_ladder_enabled()
        && !initial_prompt_tokens.is_empty()
    {
        let mut best = (candidate, decode);
        let mut best_evidence =
            whisper_ladder_evidence_span_seconds(&best.0, audio_duration_seconds);
        // Which ladder round `best` came from and the temperature it decoded
        // at, for the re-race logs and its temperature cap below.
        let mut best_round = 1usize;
        let mut best_temperature = 0.0_f32;
        // The round-1 decode, preserved before the rounds below can replace
        // it. The ladder only runs because it was guard-cut, and a guard cut
        // can fall mid-phrase: the guard sees the token cycle, not the audio,
        // so a genuine repeated run ("yeah" x 6) that the loop locked onto is
        // cut the same way a silence loop is. The audible-tail coverage
        // re-race below may hand the window back to this decode when no clean
        // round covers the tail its pre-trip placements reach into -- a
        // guard-cut slice is left to its own tail rescue, and the ladder is
        // its only rescue.
        let mut guard_cut_stub: Option<(WhisperDecodeCandidate, Seq2SeqGreedyDecodeResult)> =
            Some((best.0.clone(), best.1.clone()));
        if whisper_ladder_debug_enabled() {
            eprintln!(
                "openasr_whisper_greedy_decode stage=temperature_ladder event=ladder_start initial_prompt_text={:?}",
                tokenizer.decode_text_token_ids(&initial_prompt_tokens)
            );
            eprintln!(
                "openasr_whisper_greedy_decode stage=temperature_ladder event=round_debug round=1 temperature=0 stop_reason={:?} evidence_secs={:?} text={:?}",
                best.1.stop_reason,
                best_evidence.map(|secs| (secs * 1000.0).round() / 1000.0),
                best.0.text_trimmed
            );
        }
        let mut clean_rounds: Vec<WhisperLadderRound> = Vec::new();
        let standing_stub_gate = whisper_ladder_standing_stub_gate_enabled();
        for (i, &temperature) in WHISPER_TEMPERATURE_LADDER.iter().enumerate() {
            let seed = WHISPER_TEMPERATURE_LADDER_BASE_SEED
                .wrapping_add(i as u64)
                .wrapping_mul(0x2545_F491_4F6C_DD1D);
            let (cand, result) = decode_round(
                &initial_prompt_tokens,
                max_generated_tokens,
                temperature,
                seed,
                i + 2,
            )
            .map_err(|e| decorate_decoder_boundary_error(e, &prelude_summary, &encoder_summary))?;
            // A ladder round that stopped short was cut short, so it cannot
            // have recovered more than the incumbent -- skip it (do not
            // replace the incumbent with a truncated slice). Truncation has
            // two sources and both must be excluded: the repeat guard, and
            // the generation budget running out before any stop token. A
            // budget-exhausted round is the more dangerous of the two here,
            // because its text length is the TOKEN CAP rather than recovered
            // audio, so it wins the length tie-break in
            // `whisper_decode_candidate_better` while having transcribed
            // nothing extra. On a fixture whose decode loops, that promotes a
            // full-budget run of repeated tokens over the real transcript.
            if result.stop_reason.is_truncated() {
                continue;
            }
            let cand_evidence = whisper_ladder_evidence_span_seconds(&cand, audio_duration_seconds);
            let span_race_wins =
                whisper_decode_candidate_better(&cand, &best.0, cand_evidence, best_evidence);
            // Guard-trip race (C1): the incumbent's evidence span is
            // loop-inflated by construction -- its trip cycles attend to every
            // repeated instance at once -- so what the race should actually
            // read is what the placed words carry. The word pass builds words
            // from the full pre-trip alignment rows, so a guard-cut stub's
            // placed frontier and modal repeat are the copies the transcript
            // keeps if the stub keeps the window. The context below is
            // computed whenever the incumbent is guard-tripped and either the
            // debug log wants it or the raw race would hand the window away
            // (the only case the gate can act on); the denial verdict itself
            // is unconditional.
            let guard_trip_incumbent =
                best.1.stop_reason == Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard;
            let guard_trip_race = (guard_trip_incumbent
                && (whisper_ladder_debug_enabled() || span_race_wins))
                .then(|| {
                    let rows = &best.0.token_alignments;
                    let pre_trip_cycle = rows
                        .len()
                        .saturating_sub(best.1.guard_trip_ngram_len.unwrap_or(0));
                    let pre_trip_kept = rows.len().min(best.1.generated_tokens.len());
                    (
                        whisper_ladder_evidence_span_over(
                            &rows[..pre_trip_cycle],
                            audio_duration_seconds,
                        ),
                        whisper_ladder_evidence_span_over(
                            &rows[..pre_trip_kept],
                            audio_duration_seconds,
                        ),
                        whisper_ladder_placed_frontier_and_repeat(
                            tokenizer,
                            &best.0,
                            &best.1,
                            audio_duration_seconds,
                            word_audio_rms_frames,
                        ),
                        whisper_ladder_placed_frontier_and_repeat(
                            tokenizer,
                            &cand,
                            &result,
                            audio_duration_seconds,
                            word_audio_rms_frames,
                        ),
                    )
                });
            let round3 = |secs: f32| (secs * 1000.0).round() / 1000.0;
            let mut effective_wins = span_race_wins;
            if let Some((
                inc_pre_trip_cycle,
                inc_pre_trip_kept,
                (inc_frontier, inc_copies),
                (cand_frontier, cand_copies),
            )) = &guard_trip_race
            {
                let terms = whisper_ladder_guard_trip_race_terms(
                    inc_frontier.as_ref().copied(),
                    cand_frontier.as_ref().copied(),
                    inc_copies.clone(),
                    cand_copies.clone(),
                    best_evidence,
                    cand_evidence,
                    best.1.guard_trip_ngram_len,
                    audio_duration_seconds,
                    standing_stub_gate,
                );
                if whisper_ladder_debug_enabled() {
                    eprintln!(
                        "openasr_whisper_greedy_decode stage=temperature_ladder event=guard_trip_race round={} temperature={} trip_ngram_len={:?} incumbent_evidence_secs={:?} incumbent_pre_trip_cycle_secs={:?} incumbent_pre_trip_kept_secs={:?} incumbent_frontier_secs={:?} incumbent_word_repeat={:?} challenger_evidence_secs={:?} challenger_frontier_secs={:?} challenger_word_repeat={:?} standing_stub_gate={} span_race_challenger_wins={}",
                        i + 2,
                        temperature,
                        best.1.guard_trip_ngram_len,
                        best_evidence.map(round3),
                        inc_pre_trip_cycle.as_ref().copied().map(round3),
                        inc_pre_trip_kept.as_ref().copied().map(round3),
                        inc_frontier.as_ref().copied().map(round3),
                        inc_copies,
                        cand_evidence.map(round3),
                        cand_frontier.as_ref().copied().map(round3),
                        cand_copies,
                        standing_stub_gate,
                        span_race_wins,
                    );
                }
                if span_race_wins && terms.deny {
                    // The challenger under-transcribes the stub's loop (or
                    // ties it on span without a standing phrase-scale stub):
                    // the hand would trade placed loop copies for fewer --
                    // which reads as a TempErr win while dropping recall.
                    // Fail closed: the stub keeps the window with its
                    // placements intact.
                    effective_wins = false;
                    eprintln!(
                        "openasr_whisper_greedy_decode stage=temperature_ladder event=guard_trip_race_denied round={} temperature={} frontier_covers={} same_phrase={} copies_not_lower={} exceeds={} content_disagreement={} stub_stands={} stub_phrase_scale={} incumbent_frontier_secs={:?} challenger_frontier_secs={:?} incumbent_word_repeat={:?} challenger_word_repeat={:?}",
                        i + 2,
                        temperature,
                        terms.frontier_covers,
                        terms.same_phrase,
                        terms.copies_not_lower,
                        terms.exceeds,
                        terms.content_disagreement,
                        terms.stub_stands,
                        terms.stub_phrase_scale,
                        inc_frontier.as_ref().copied().map(round3),
                        cand_frontier.as_ref().copied().map(round3),
                        inc_copies,
                        cand_copies,
                    );
                }
            }
            if effective_wins {
                // A clean round being replaced is still a challenger for the
                // audible-tail coverage re-race below; it must not vanish just
                // because it lost the span race. (A guard-tripped incumbent has
                // no salvageable audio left, so it is kept out of the pool.)
                if !best.1.stop_reason.is_truncated() && !best.0.text_trimmed.is_empty() {
                    let prev = std::mem::replace(&mut best, (cand, result));
                    clean_rounds.push(WhisperLadderRound {
                        round: best_round,
                        temperature: best_temperature,
                        candidate: prev.0,
                        result: prev.1,
                        evidence: best_evidence,
                    });
                    best_evidence = cand_evidence;
                    best_round = i + 2;
                    best_temperature = temperature;
                } else {
                    best = (cand, result);
                    best_evidence = cand_evidence;
                    best_round = i + 2;
                    best_temperature = temperature;
                }
            } else {
                // Losers of the span race stay candidates for the stub
                // re-race below, which needs every clean round.
                clean_rounds.push(WhisperLadderRound {
                    round: i + 2,
                    temperature,
                    candidate: cand,
                    result,
                    evidence: cand_evidence,
                });
            }
        }
        // The temperature rounds keep decoding the SAME carry prompt, so when
        // the carry itself seeded the loop (a `<|startofprev|>` tail that ends
        // on the audio's own repeated phrase re-locks every greedy pass onto
        // it) they only break the n-gram lock and stay primed on the carried
        // tail: the winning round's text is the same stamped loop with a
        // little extra, and the window's real speech is still gone. The
        // ladder therefore also tries the base (carry-less) prompt at T=0:
        // the same encoded slice decoded from a neutral prefix is exactly
        // what a standalone single-window pass over this audio produces. Its
        // prompt is shorter than the carry prompt, so its generated-token
        // budget is larger, but prompt + generated still sums to
        // `max_target_positions` -- the same total the schedule validation
        // above already admitted, so no re-validation is needed. A guard cut
        // means the loop is in the audio, not the carry: such a round offers
        // nothing over the stub and is skipped, like the temperature rounds
        // above.
        //
        // Adoption has two paths, because the span race the temperature
        // rounds run is unreliable in different ways:
        //
        // Ladder still LOST to the round-1 stub: the stub's loop tokens
        // attend to every real instance of the repeated sound, so its
        // measured span inflates to the whole window and no clean round can
        // out-race it, however real its text. The span race is void, so the
        // clean rounds re-compete amongst themselves: the first becomes the
        // incumbent, the rest must win by the ordinary evidence/length rule.
        //
        // Ladder won with a CLEAN round: the span race is trustworthy, and
        // the carry-less round may replace the winner only by content
        // preservation -- it must cover no more than a slack span less of
        // the window, and its token stream must carry the incumbent's
        // salvaged content: after each side strips a dominant short cycle,
        // the incumbent's tokens must survive as an in-order subsequence of
        // the round's. A collapsed filler round carries none of the
        // incumbent's words, so it can never win, however long its text is;
        // and the loop the incumbent itself locked onto is stripped from
        // both sides, so a half-broken re-lock cannot fake preservation.
        if carry_prompt_active {
            let mut base_options = request_options.clone();
            base_options.prompt = None;
            base_options.prompt_token_ids = None;
            let base_prompt = build_whisper_initial_prompt_tokens(
                execution,
                tokenizer,
                &base_options,
                detected_language.as_deref(),
            )
            .ok()
            .and_then(|base_prompt_tokens| {
                decode_generated_token_step_cap(
                    execution.max_target_positions,
                    base_prompt_tokens.len(),
                )
                .ok()
                .map(|base_max_generated_tokens| (base_prompt_tokens, base_max_generated_tokens))
            });
            if let Some((base_prompt_tokens, base_max_generated_tokens)) = base_prompt {
                let cl_round = WHISPER_TEMPERATURE_LADDER.len().saturating_add(2);
                let (cand, result) = decode_round(
                    &base_prompt_tokens,
                    base_max_generated_tokens,
                    0.0,
                    WHISPER_TEMPERATURE_LADDER_BASE_SEED,
                    cl_round,
                )
                .map_err(|e| {
                    decorate_decoder_boundary_error(e, &prelude_summary, &encoder_summary)
                })?;
                let cl_evidence =
                    whisper_ladder_evidence_span_seconds(&cand, audio_duration_seconds);
                // Same refusal as the temperature rounds above: a round that
                // stopped short offers nothing over the stub, whatever its
                // length says.
                let cl_clean = !result.stop_reason.is_truncated();
                // Real content, not just stamps or periods: a decode whose
                // whole text is `.` or `*Squeak*` has salvaged nothing and
                // cannot take over from any other round.
                let cl_has_content =
                    cl_clean && cand.text_trimmed.chars().any(|c| c.is_alphanumeric());
                // Strip timestamp stamps and the dominant short cycle from a
                // round's generated stream: the content-preservation comparison
                // shared by both adoption paths below.
                let strip_stream = |stream: &[u32]| -> Vec<u32> {
                    let stripped: Vec<u32> = stream
                        .iter()
                        .copied()
                        .filter(|token_id| is_not_whisper_timestamp(tokenizer, *token_id))
                        .collect();
                    whisper_stream_without_dominant_cycle(&stripped)
                };
                if best.1.stop_reason == Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard {
                    let mut entrants = std::mem::take(&mut clean_rounds);
                    if cl_has_content {
                        entrants.push(WhisperLadderRound {
                            round: cl_round,
                            temperature: 0.0,
                            candidate: cand,
                            result,
                            evidence: cl_evidence,
                        });
                    }
                    // A collapsed candidate (no measured span, or one pinned to
                    // a single frame) has no audio behind its words and is
                    // refused before the race: keeping the stub is always as
                    // good as, and usually better than, adopting it.
                    let mut entrants: Vec<_> = entrants
                        .into_iter()
                        .filter(|round| {
                            round.evidence.is_some_and(|secs| {
                                secs >= WHISPER_LADDER_STUB_POOL_MIN_EVIDENCE_SECONDS
                            })
                        })
                        .collect();
                    // The race: the first clean round stands as incumbent,
                    // each later one must win by the ordinary rule.
                    if !entrants.is_empty() {
                        let mut winner_index = 0usize;
                        for index in 1..entrants.len() {
                            if whisper_decode_candidate_better(
                                &entrants[index].candidate,
                                &entrants[winner_index].candidate,
                                entrants[index].evidence,
                                entrants[winner_index].evidence,
                            ) {
                                winner_index = index;
                            }
                        }
                        let winner = entrants.remove(winner_index);
                        // A guard-tripped incumbent is not necessarily a stub:
                        // a round that transcribed the window and only looped on
                        // its trailing silence keeps the whole real transcript in
                        // its pre-trip prefix. The re-race exists to recover
                        // speech a loop stub left out, so it must not trade such
                        // a transcript for a challenger carrying a fraction of
                        // its content.
                        let (_, incumbent_content_tokens) =
                            whisper_ladder_salvaged_stream(tokenizer, &best.1);
                        let (_, challenger_content_tokens) =
                            whisper_ladder_salvaged_stream(tokenizer, &winner.result);
                        if whisper_ladder_stub_pool_may_replace(
                            incumbent_content_tokens,
                            best.1.generated_tokens.len(),
                            best.0.token_alignments.len(),
                            challenger_content_tokens,
                        ) {
                            // Log before `best` takes ownership of the winner.
                            eprintln!(
                                "openasr_whisper_greedy_decode stage=temperature_ladder event=stub_pool_won round={} temperature={} stop_reason={:?} evidence_secs={:?} text={:?}",
                                winner.round,
                                winner.temperature,
                                winner.result.stop_reason,
                                winner.evidence.map(|secs| (secs * 1000.0).round() / 1000.0),
                                winner.candidate.text_trimmed
                            );
                            best_round = winner.round;
                            best_temperature = winner.temperature;
                            carry_less_round_won = winner.round == cl_round;
                            best = (winner.candidate, winner.result);
                            best_evidence = winner.evidence;
                            // The rounds that lost this race stay in the pool
                            // for the audible-tail coverage re-race below.
                            clean_rounds = entrants;
                        } else {
                            // The incumbent's salvaged content would be lost:
                            // keep its window and restore the pool (winner
                            // included) for the tail-coverage re-race.
                            eprintln!(
                                "openasr_whisper_greedy_decode stage=temperature_ladder event=stub_pool_kept_incumbent round={} temperature={} evidence_secs={:?} text={:?}",
                                winner.round,
                                winner.temperature,
                                winner.evidence.map(|secs| (secs * 1000.0).round() / 1000.0),
                                winner.candidate.text_trimmed
                            );
                            entrants.insert(winner_index, winner);
                            clean_rounds = entrants;
                        }
                    }
                } else if cl_has_content {
                    let coverage_ok = match (best_evidence, cl_evidence) {
                        (Some(best_span), Some(cand_span)) => {
                            cand_span
                                >= best_span - WHISPER_LADDER_CARRY_LESS_COVERAGE_SLACK_SECONDS
                        }
                        _ => true,
                    };
                    // The content the incumbent has actually salvaged. A
                    // guard-cut stub's kept loop cycle is the loop itself,
                    // not content: its salvaged content is the pre-loop
                    // prefix, the same notion the carry builder applies to a
                    // guard-cut stream (and a stamp the winning decode
                    // rendered under a different token id is a re-stamp, not
                    // a loss). Every other incumbent counts its whole stream.
                    let (salvaged_stream, salvaged_content_tokens) =
                        whisper_ladder_salvaged_stream(tokenizer, &best.1);
                    // The saved tokens must themselves be salvage (see
                    // WHISPER_LADDER_CARRY_LESS_MIN_SALVAGED_TOKENS): a tiny
                    // stub's subsequence test passes against nearly anything.
                    let keeps_incumbent_content = salvaged_content_tokens
                        >= WHISPER_LADDER_CARRY_LESS_MIN_SALVAGED_TOKENS
                        && whisper_token_stream_is_subsequence(
                            &salvaged_stream,
                            &strip_stream(&result.generated_tokens),
                        );
                    if coverage_ok && keeps_incumbent_content {
                        // Log before `best` takes ownership of the winner.
                        eprintln!(
                            "openasr_whisper_greedy_decode stage=temperature_ladder event=carry_less_adopted stop_reason={:?} evidence_secs={:?} text={:?}",
                            result.stop_reason,
                            cl_evidence.map(|secs| (secs * 1000.0).round() / 1000.0),
                            cand.text_trimmed
                        );
                        best = (cand, result);
                        best_evidence = cl_evidence;
                        best_round = cl_round;
                        best_temperature = 0.0;
                        carry_less_round_won = true;
                    }
                }
            }
        }
        // Audible-tail coverage re-race. Every round that reached this point
        // was judged on how much audio its token cross-attention SPREADS
        // across, which cannot see a decode that stops early: the round that
        // keeps re-emitting the window's repeated phrase measures the widest
        // spread (its loop tokens attend to every instance of the repeated
        // sound, so they pin to both ends of the window at once) while its
        // words stop seconds before the audio does, and it wins the race with
        // speech-level audio behind it untranscribed. So measure the thing
        // the resulting hole actually is -- where each round's placed words
        // END relative to the window -- and, when the winner leaves a
        // speech-level tail unclaimed, hand the window to the round that
        // reaches furthest into it. The guard-cut round-1 stub is a pool
        // member too: its word pass keeps the full pre-trip placements, so a
        // cut that fell mid-phrase (the guard sees the token cycle, not the
        // audio) still lets its transcript claim the tail no clean round
        // transcribed -- while the audibility gate keeps a loop-over-silence
        // stub out, its placements riding on audio nothing left behind.
        // Fail-open at every step: no word placements, no measurable tail, or
        // no qualifying challenger leaves the ladder's own winner exactly as
        // the race picked it.
        if word_timestamp_mode == WhisperWordTimestampMode::CrossAttention {
            // The last placed word's end, in slice-relative seconds: where
            // this round's transcription of the window stops.
            let placed_frontier = |cand: &WhisperDecodeCandidate,
                                   result: &Seq2SeqGreedyDecodeResult|
             -> Option<f32> {
                whisper_ladder_placed_frontier_seconds(
                    tokenizer,
                    cand,
                    result,
                    audio_duration_seconds,
                    word_audio_rms_frames,
                )
            };
            // The round-1 stub joins the pool alongside the clean rounds when
            // it is not already the winner: a guard cut falls where the token
            // cycle did, not where the speech did, so while its text ends at
            // the cut its word pass keeps the full pre-trip placements -- the
            // only copies of a genuine repeated phrase the guard looped on
            // that any clean round ever decoded here. The audible-tail gate
            // below keeps it out of the loop-over-silence shape, where those
            // placements ride on audio no one is leaving behind; the stub's
            // own bars ([`whisper_tail_stub_may_claim`]) keep it out of the
            // two shapes where re-stamping the whole window onto its kept
            // prefix loses more than it recovers -- a 5+ s shortfall means
            // the winner is the broken side, and a frontier pinned to the
            // window end means the tail claim is attention drift. The same
            // minimum-evidence refusal that marks a collapsed clean round
            // applies.
            let stub_frontier = if best.1.guard_trip_ngram_len.is_some() {
                // The stub is the winner already: there is nothing to take
                // the window back from it.
                None
            } else {
                guard_cut_stub.as_ref().and_then(|(cand, result)| {
                    placed_frontier(cand, result).filter(|_| {
                        whisper_ladder_evidence_span_seconds(cand, audio_duration_seconds)
                            .is_some_and(|secs| {
                                secs >= WHISPER_LADDER_STUB_POOL_MIN_EVIDENCE_SECONDS
                            })
                    })
                })
            };
            if !clean_rounds.is_empty() || stub_frontier.is_some() {
                let window_end = audio_duration_seconds.max(0.0);
                let winner_frontier = placed_frontier(&best.0, &best.1);
                let tail_shortfall = winner_frontier
                    .filter(|frontier| {
                        window_end - frontier >= WHISPER_LADDER_TAIL_COVERAGE_MIN_SECONDS
                    })
                    .zip(word_audio_rms_frames)
                    .filter(|(frontier, rms_frames)| {
                        whisper_slice_tail_is_audible(rms_frames, *frontier, window_end)
                    })
                    .map(|(frontier, _)| window_end - frontier);
                if let Some(tail_shortfall) = tail_shortfall {
                    let winner_frontier = winner_frontier.expect("audible tail implies a frontier");
                    let mut pool_frontiers: Vec<(f32, Option<f32>, bool)> = clean_rounds
                        .iter()
                        .map(|round| {
                            (
                                round.temperature,
                                placed_frontier(&round.candidate, &round.result),
                                !round.evidence.is_some_and(|secs| {
                                    secs >= WHISPER_LADDER_STUB_POOL_MIN_EVIDENCE_SECONDS
                                }),
                            )
                        })
                        .collect();
                    let stub_index = stub_frontier
                        .filter(|&frontier| {
                            whisper_tail_stub_may_claim(tail_shortfall, frontier, window_end)
                        })
                        .map(|frontier| {
                            pool_frontiers.push((0.0, Some(frontier), false));
                            pool_frontiers.len().saturating_sub(1)
                        });
                    if let Some(index) = whisper_tail_coverage_challenger(
                        &pool_frontiers,
                        best_temperature,
                        winner_frontier,
                    ) {
                        let challenger_frontier = pool_frontiers[index].1.unwrap_or_default();
                        if Some(index) == stub_index {
                            // Adopting the guard-cut round, which is how the
                            // race-denial path already keeps a stub's window:
                            // the transcript carries its pre-trip word
                            // placements and its cut's stop reason, while its
                            // text ends at the guard's kept prefix.
                            eprintln!(
                                "openasr_whisper_greedy_decode stage=temperature_ladder event=tail_stub_won replaced_round={best_round} winner_frontier_secs={winner_frontier:.2} window_end_secs={window_end:.2} tail_shortfall_secs={tail_shortfall:.2} stub_frontier_secs={challenger_frontier:.2}",
                            );
                            if let Some((stub_candidate, stub_decode)) = guard_cut_stub.take() {
                                best_evidence = whisper_ladder_evidence_span_seconds(
                                    &stub_candidate,
                                    audio_duration_seconds,
                                );
                                best = (stub_candidate, stub_decode);
                                carry_less_round_won = false;
                            }
                        } else {
                            eprintln!(
                                "openasr_whisper_greedy_decode stage=temperature_ladder event=tail_coverage_won round={} temperature={} replaced_round={best_round} winner_frontier_secs={winner_frontier:.2} window_end_secs={window_end:.2} tail_shortfall_secs={tail_shortfall:.2} challenger_frontier_secs={challenger_frontier:.2}",
                                clean_rounds[index].round, clean_rounds[index].temperature,
                            );
                            let challenger = clean_rounds.swap_remove(index);
                            best = (challenger.candidate, challenger.result);
                            best_evidence = challenger.evidence;
                            // Every pool member but the carry-less round
                            // decoded the carry prompt, so a swap back onto
                            // one leaves the carry head-skip recovery below
                            // free to run.
                            carry_less_round_won = false;
                        }
                    }
                }
            }
        }
        candidate = best.0;
        decode = best.1;
        if whisper_ladder_debug_enabled() {
            eprintln!(
                "openasr_whisper_greedy_decode stage=temperature_ladder event=ladder_won stop_reason={:?} winner_evidence_secs={:?} text={:?}",
                decode.stop_reason,
                best_evidence.map(|secs| (secs * 1000.0).round() / 1000.0),
                candidate.text_trimmed
            );
        }
    }
    let mut step_runner_token_alignments = candidate.token_alignments;
    // No-speech tail-repeat hallucination: a clean-stop window whose decoded
    // text ends with a long clause emitted back-to-back verbatim at its tail
    // (the model fills trailing silence with a repeated sentence). The shared
    // n-gram repeat guard cannot see this -- its repeating unit is a clause
    // (well over the guard's 8-token n-gram cap) repeated only twice (under the
    // guard's 4x floor) and the decode ends on an honest stop token. Collapse
    // the run to its first copy: it keeps the real speech, drops the phantom
    // words and their timestamps, and tightens the run's trailing <|end|> band
    // to the first copy without touching the band math.
    let collapsed_whisper_repeated_tail = whisper_collapse_repeated_decode_tail(
        tokenizer,
        &mut decode,
        &mut step_runner_token_alignments,
        word_audio_rms_frames,
    )
    .map_err(|e| decorate_decoder_boundary_error(e, &prelude_summary, &encoder_summary))?;
    if collapsed_whisper_repeated_tail {
        candidate.text_trimmed = decode.text.trim().to_string();
    }
    let decode_text_trimmed = candidate.text_trimmed;
    if decode_text_trimmed.is_empty() {
        // A window whose decode leaves no text (a no-speech window that emits
        // only special tokens, or a salvaged prefix the degenerate-repeat guard
        // reduced to special tokens) is an honest empty result, not a decode
        // failure. Failing closed here would abort the whole longform request
        // over one silent slice; the longform caller treats an empty window as
        // a suppressed one. Emit no segments and no carried context (the next
        // slice keeps the previous context, exactly as for a suppressed slice)
        // while keeping the stop reason so a cut-short window still reports its
        // truncation instead of laundering it into a normal completion.
        eprintln!(
            "openasr_whisper_ggml_executor stage=decode_loop event=empty_text_degraded status=empty-returned generated_tokens={} stop_reason={:?}",
            decode.generated_tokens.len(),
            decode.stop_reason
        );
        let stop_reason = decode.stop_reason;
        let detected_language = detected_language.clone();
        return Ok(WhisperExecutionOutput {
            text: String::new(),
            segments: Vec::new(),
            carry_prompt_token_ids: None,
            detected_language,
            stop_reason,
        });
    }
    let mut text = decode_text_trimmed;
    // The per-run word ranges the cross-attention pass reports (paired 1:1
    // with the token stream's text runs) so the degenerate-tail splice below
    // can drop the final run's words from `words` exactly as it drops the run
    // from the token stream; empty in the modes that do not report runs.
    let mut degenerate_tail_run_word_ranges: Vec<(usize, usize)> = Vec::new();
    let mut words = match word_timestamp_mode {
        WhisperWordTimestampMode::Off => Vec::new(),
        WhisperWordTimestampMode::CrossAttention => {
            let (timestamped, run_word_ranges) = whisper_cross_attention_word_timestamps(
                tokenizer,
                &step_runner_token_alignments,
                &decode.generated_probabilities,
                audio_duration_seconds,
                word_audio_rms_frames,
            )?;
            degenerate_tail_run_word_ranges = run_word_ranges;
            timestamped
        }
        WhisperWordTimestampMode::PostHocAnchors => seq2seq_word_timestamps_from_generated_tokens(
            &decode.generated_tokens,
            &decode.generated_probabilities,
            0.0,
            audio_duration_seconds.max(0.0),
            BuiltinDecodePolicySeq2SeqTextPostprocessKind::Identity,
            &|token_ids| tokenizer.decode_text_token_ids(token_ids),
        )
        .map_err(
            |error| WhisperGgmlExecutorError::DecoderInvalidTokenDecode {
                reason: format!("whisper post-hoc word anchor token decode failed: {error}"),
            },
        )?,
    };
    // No-speech tail run with a collapsed placed-word span (see the function):
    // the final run's words all fold onto one instant inside a decoded
    // bracket and the audio under that span is silence, so the run has no
    // acoustic basis. This is the hallucination shape the repeat guard cannot
    // see (no loop to trip on) and the tail-repeat collapse cannot see (no
    // verbatim second copy). Splice the run's tokens, the re-derived text, and
    // its placed words together, BEFORE the carry head-skip recovery runs and
    // the next slice's carry is built from the token stream, so the
    // hallucination leaves all three at once. A window whose text goes empty
    // takes the same degrade as the empty-text path above: an honest no-speech
    // slice with no carry of its own.
    if word_timestamp_mode == WhisperWordTimestampMode::CrossAttention {
        let spliced_degenerate_tail = whisper_splice_degenerate_tail_run(
            tokenizer,
            &mut decode,
            &mut step_runner_token_alignments,
            &mut words,
            &degenerate_tail_run_word_ranges,
            encoder_frames,
            word_audio_rms_frames,
            audio_duration_seconds,
        )
        .map_err(|e| decorate_decoder_boundary_error(e, &prelude_summary, &encoder_summary))?;
        // Second splice over the same run/word pairing: a clean decode that
        // ends on a short unit echoed back-to-back over the window's silent
        // tail ("...Luigi. Luigi."), the shape the guard and the collapse
        // above leave in. After a degenerate splice it re-reads the shifted
        // stream and refuses on its parity check, so the two never overlap.
        let spliced_tail_echo = whisper_splice_unvoiced_tail_echo(
            tokenizer,
            &mut decode,
            &mut step_runner_token_alignments,
            &mut words,
            &degenerate_tail_run_word_ranges,
            word_audio_rms_frames,
            audio_duration_seconds,
        )
        .map_err(|e| decorate_decoder_boundary_error(e, &prelude_summary, &encoder_summary))?;
        if spliced_degenerate_tail || spliced_tail_echo {
            text = decode.text.trim().to_string();
            if text.is_empty() {
                eprintln!(
                    "openasr_whisper_ggml_executor stage=decode_loop event=empty_text_degraded status=empty-returned generated_tokens={} stop_reason={:?}",
                    decode.generated_tokens.len(),
                    decode.stop_reason
                );
                let stop_reason = decode.stop_reason;
                return Ok(WhisperExecutionOutput {
                    text: String::new(),
                    segments: Vec::new(),
                    carry_prompt_token_ids: None,
                    detected_language: detected_language.clone(),
                    stop_reason,
                });
            }
        }
    }
    // Carry recovery (word splice): the longform carry seeds this slice's
    // prompt with the previous slice's tail tokens in <startofprev>. Because
    // the model has already "spoken" the carried words, it can treat them as
    // the start of THIS window's content in two ways: it may begin emitting
    // mid-slice (never generating words for the real speech at the slice
    // head; the first cross-attention-placed word lands seconds into the
    // slice while the audio ahead of it is at ordinary speech level), or it
    // may jump over interior audio and leave a mid-slice hole between two
    // placed words whose gap sounds like ordinary speech. When either shape
    // shows up, re-decode the SAME encoded slice once with the base (carry-
    // less) prompt and graft the re-decode's words the carried decode
    // lacked: head words (majority time before the carried first word) in
    // front of the carried words, hole words (majority time credited to a
    // detected hole) between the words that flank their hole. A hole whose
    // right side is the swallow's stretch chain also credits and replaces
    // the stamps the chain covers, whose span the graft re-supplies -- but
    // only when the re-decode also recovers speech in the hole's own gap,
    // which is what separates a real swallow from a seam pause whose wide
    // words the re-decode would merely re-read. The
    // carried decode's tokens, text tail, carry and stop reason stay
    // untouched, so every slice after this one is conditioned exactly as
    // before and no downstream content changes. The rare case where the
    // carried decode's own words are all degenerate zero-width tags (no real
    // content after the skip at all) instead swaps in the re-decode's word
    // list wholesale. Every healthy slice (first word inside the overlap
    // re-read, no audible holes, or quiet heads/pauses) takes no action here
    // and stays untouched.
    if word_timestamp_mode == WhisperWordTimestampMode::CrossAttention
        // When the ladder's carry-less round already won, its decode IS the
        // base-prompt re-decode: running this recovery would re-decode the
        // same slice and graft the same words a second time.
        && !carry_less_round_won
        && request_options.longform_prompt_carry_enabled()
        && request_options
            .prompt_token_ids
            .as_deref()
            .is_some_and(|token_ids| !token_ids.is_empty())
    {
        let head_skip_candidate =
            if let (Some(rms_frames), Some(first_word)) = (word_audio_rms_frames, words.first()) {
                let last_end = words
                    .last()
                    .map(|last_word| last_word.end)
                    .unwrap_or(first_word.start);
                (first_word.start >= WHISPER_CARRY_HEAD_SKIP_MIN_SECONDS
                    && whisper_slice_head_is_audible(rms_frames, first_word.start, last_end))
                .then_some((rms_frames, first_word.start))
            } else {
                None
            };
        let interior_holes = whisper_carry_interior_holes(&words, word_audio_rms_frames);
        if head_skip_candidate.is_some() || !interior_holes.is_empty() {
            let carried_first_start = head_skip_candidate
                .map(|(_, first)| first)
                .unwrap_or_else(|| words.first().map(|word| word.start).unwrap_or(0.0));
            // Base (carry-less) prompt for the re-decode. It is shorter than
            // the carry prompt, so its generated-token budget is larger, but
            // prompt + generated still sums to `max_target_positions` -- the
            // same total the schedule validation above already admitted for
            // the carry prompt, so no re-validation is needed. Every stage is
            // fail-open: the recovery is a salvage path, so any failure keeps
            // the carried decode untouched instead of failing the request.
            let mut base_options = request_options.clone();
            base_options.prompt = None;
            base_options.prompt_token_ids = None;
            let base = build_whisper_initial_prompt_tokens(
                execution,
                tokenizer,
                &base_options,
                detected_language.as_deref(),
            )
            .ok()
            .and_then(|base_prompt_tokens| {
                decode_generated_token_step_cap(
                    execution.max_target_positions,
                    base_prompt_tokens.len(),
                )
                .ok()
                .map(|base_max_generated_tokens| (base_prompt_tokens, base_max_generated_tokens))
            });
            if let Some((base_prompt_tokens, base_max_generated_tokens)) = base {
                match decode_round(
                    &base_prompt_tokens,
                    base_max_generated_tokens,
                    0.0,
                    WHISPER_TEMPERATURE_LADDER_BASE_SEED,
                    0,
                ) {
                    Err(error) => {
                        if whisper_ladder_debug_enabled() {
                            eprintln!(
                                "openasr_whisper_greedy_decode stage=carry_head_skip event=recovery_aborted reason=redecode_failed carried_first_word={carried_first_start:.2}s error={error:?}"
                            );
                        }
                    }
                    Ok((recovered_candidate, recovered_decode)) => {
                        if !whisper_stop_reason_is_stop_token(&recovered_decode.stop_reason) {
                            if whisper_ladder_debug_enabled() {
                                eprintln!(
                                    "openasr_whisper_greedy_decode stage=carry_head_skip event=recovery_aborted reason=redecode_not_clean stop_reason={:?} text_len={} carried_first_word={carried_first_start:.2}s",
                                    recovered_decode.stop_reason,
                                    recovered_decode.text.len(),
                                );
                            }
                        } else {
                            let (recovered_words, _) = whisper_cross_attention_word_timestamps(
                                tokenizer,
                                &recovered_candidate.token_alignments,
                                &recovered_decode.generated_probabilities,
                                audio_duration_seconds,
                                word_audio_rms_frames,
                            )
                            .unwrap_or_default();
                            let head_graft = head_skip_candidate.as_ref().map(|(_, head_first)| {
                                whisper_carry_head_skip_graft(&words, &recovered_words, *head_first)
                            });
                            let head_graft_is_none = head_graft.is_none();
                            if matches!(head_graft, Some(Some(WhisperCarryHeadSkipGraft::Swap))) {
                                let recovered_text = recovered_decode.text.trim().to_string();
                                if !recovered_text.is_empty()
                                    && recovered_text.chars().any(|c| c.is_alphanumeric())
                                {
                                    eprintln!(
                                        "openasr_whisper_greedy_decode stage=carry_head_skip event=word_swap carried_first_word={carried_first_start:.2}s recovered_first_word={:.2}s recovered_words={} carried_words={}",
                                        recovered_words[0].start,
                                        recovered_words.len(),
                                        words.len()
                                    );
                                    text = recovered_text;
                                    words = recovered_words;
                                }
                            } else {
                                // Interior hole splice first: a head splice
                                // prepends words to the list, which would
                                // shift every hole boundary index past its
                                // own meaning, while the head graft was
                                // already judged against the un-prepended
                                // list.
                                if let Some(hole_spliced) = whisper_carry_interior_hole_graft(
                                    &words,
                                    &recovered_words,
                                    &interior_holes,
                                    word_audio_rms_frames,
                                ) {
                                    eprintln!(
                                        "openasr_whisper_greedy_decode stage=carry_hole_skip event=words_spliced holes={} grafted_words={} carried_words={}",
                                        interior_holes.len(),
                                        hole_spliced.len() - words.len(),
                                        words.len()
                                    );
                                    words = hole_spliced;
                                    // The holes hold speech the decode never
                                    // emitted, so its text disagrees with
                                    // the spliced words; rebuild it from the
                                    // placed word stamps so segment text and
                                    // word stamps agree.
                                    text = crate::transcript_text::join_segment_texts(
                                        words.iter().map(|word| word.word.trim()),
                                    );
                                }
                                if let Some(Some(WhisperCarryHeadSkipGraft::Splice {
                                    hole_words,
                                })) = head_graft
                                {
                                    // Head-only splice: the grafted words precede the
                                    // carried first word, the rest of the carried
                                    // decode (and its token stream, which feeds the
                                    // next slice's carry) is preserved verbatim.
                                    let prefix = crate::transcript_text::join_segment_texts(
                                        hole_words.iter().map(|word| word.word.trim()),
                                    );
                                    eprintln!(
                                        "openasr_whisper_greedy_decode stage=carry_head_skip event=head_spliced carried_first_word={carried_first_start:.2}s grafted_words={} first_grafted_word={:.2}s",
                                        hole_words.len(),
                                        hole_words[0].start
                                    );
                                    let mut spliced = hole_words;
                                    spliced.extend_from_slice(&words);
                                    words = spliced;
                                    text = format!("{prefix} {text}");
                                }
                                if head_skip_candidate.is_some()
                                    && head_graft_is_none
                                    && whisper_ladder_debug_enabled()
                                {
                                    let recovered_first = recovered_words
                                        .first()
                                        .map(|word| word.start)
                                        .unwrap_or(f32::NAN);
                                    eprintln!(
                                        "openasr_whisper_greedy_decode stage=carry_head_skip event=recovery_aborted reason=no_hole_words stop_reason={:?} recovered_words={} recovered_first_word={recovered_first:.2}s carried_first_word={carried_first_start:.2}s",
                                        recovered_decode.stop_reason,
                                        recovered_words.len(),
                                    );
                                }
                            }
                        }
                    }
                }
            } else if whisper_ladder_debug_enabled() {
                eprintln!(
                    "openasr_whisper_greedy_decode stage=carry_head_skip event=recovery_aborted reason=base_prompt_unavailable carried_first_word={carried_first_start:.2}s"
                );
            }
        }
    }
    let segments = if words.is_empty() || text.is_empty() {
        Vec::new()
    } else {
        vec![Segment {
            start: 0.0,
            end: audio_duration_seconds.max(0.0),
            text: text.clone(),
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words,
        }]
    };
    let carry_prompt_token_ids = build_whisper_carry_prompt_token_ids(
        tokenizer,
        request_options,
        &decode.generated_tokens,
        decode.guard_trip_ngram_len,
    )?;
    Ok(WhisperExecutionOutput {
        text,
        segments,
        carry_prompt_token_ids,
        detected_language,
        stop_reason: decode.stop_reason,
    })
}

fn whisper_encoder_prelude_cpu_graph_config(backend: GgmlCpuGraphBackend) -> GgmlCpuGraphConfig {
    whisper_encoder_prelude_graph_config(backend)
}

fn map_greedy_decode_error(error: Seq2SeqGreedyDecodeError) -> WhisperGgmlExecutorError {
    match error {
        Seq2SeqGreedyDecodeError::EotNotReachedBeforeMaxTokens {
            max_generated_tokens,
            ..
        } => WhisperGgmlExecutorError::DecoderNoEotBeforeMaxTokens {
            max_generated_tokens,
        },
        // Keep the stable cancel marker in the reason string so
        // `dispatch_error_to_backend` can rewrite to TranscriptionCanceled.
        Seq2SeqGreedyDecodeError::Canceled => WhisperGgmlExecutorError::DecoderInvalidTokenDecode {
            reason: greedy_decode_message(&Seq2SeqGreedyDecodeError::Canceled),
        },
        Seq2SeqGreedyDecodeError::TokenizerDecodeFailed { .. }
        | Seq2SeqGreedyDecodeError::SelectedTokenOutOfVocab { .. }
        | Seq2SeqGreedyDecodeError::EmptyInitialPrompt
        | Seq2SeqGreedyDecodeError::EmptyVocab
        | Seq2SeqGreedyDecodeError::EmptyMaxGeneratedTokens
        | Seq2SeqGreedyDecodeError::EmptyStepLogits { .. }
        | Seq2SeqGreedyDecodeError::StepLogitsVocabMismatch { .. }
        | Seq2SeqGreedyDecodeError::NonFiniteStepLogits { .. } => {
            WhisperGgmlExecutorError::DecoderInvalidTokenDecode {
                reason: greedy_decode_message(&error),
            }
        }
        Seq2SeqGreedyDecodeError::DecoderStepFailed { reason } => {
            if reason.contains("decoder weights are missing") {
                WhisperGgmlExecutorError::DecoderWeightsMissing { reason }
            } else if reason.contains("decoder graph is unsupported")
                || reason.contains("decoder graph unsupported")
            {
                WhisperGgmlExecutorError::DecoderGraphUnsupported { reason }
            } else {
                WhisperGgmlExecutorError::DecoderGraphExecutionFailed { reason }
            }
        }
    }
}

fn decorate_decoder_boundary_error(
    error: WhisperGgmlExecutorError,
    prelude_summary: &str,
    encoder_summary: &str,
) -> WhisperGgmlExecutorError {
    match error {
        WhisperGgmlExecutorError::TokenizerMissing { reason } => {
            WhisperGgmlExecutorError::TokenizerMissing {
                reason: format!("{prelude_summary}; {encoder_summary}; {reason}"),
            }
        }
        WhisperGgmlExecutorError::DecoderWeightsMissing { reason } => {
            WhisperGgmlExecutorError::DecoderWeightsMissing {
                reason: format!("{prelude_summary}; {encoder_summary}; {reason}"),
            }
        }
        WhisperGgmlExecutorError::DecoderGraphUnsupported { reason } => {
            WhisperGgmlExecutorError::DecoderGraphUnsupported {
                reason: format!("{prelude_summary}; {encoder_summary}; {reason}"),
            }
        }
        WhisperGgmlExecutorError::DecoderGraphExecutionFailed { reason } => {
            WhisperGgmlExecutorError::DecoderGraphExecutionFailed {
                reason: format!("{prelude_summary}; {encoder_summary}; {reason}"),
            }
        }
        other => other,
    }
}

fn map_metadata_contract_error(error: MetadataContractError) -> WhisperGgmlExecutorError {
    match error {
        MetadataContractError::MissingRequiredKey { key } => {
            WhisperGgmlExecutorError::MissingRequiredMetadata { key }
        }
        MetadataContractError::InvalidValue { key, reason } => {
            WhisperGgmlExecutorError::InvalidMetadataValue { key, reason }
        }
    }
}

fn map_tensor_binding_error(error: WhisperGgufTensorBindingError) -> WhisperGgmlExecutorError {
    match error {
        WhisperGgufTensorBindingError::InvalidContext { field, reason } => {
            WhisperGgmlExecutorError::InvalidMetadataValue { key: field, reason }
        }
        WhisperGgufTensorBindingError::MissingRequiredTensor { aliases, .. } => {
            let name = aliases
                .first()
                .cloned()
                .unwrap_or_else(|| "unknown.whisper.tensor".to_string());
            WhisperGgmlExecutorError::MissingRequiredTensor { name }
        }
        WhisperGgufTensorBindingError::TensorTypeMismatch {
            tensor_name,
            found_type,
            expected,
            ..
        } => WhisperGgmlExecutorError::InvalidRequiredTensor {
            name: tensor_name,
            reason: format!("type '{found_type}' does not satisfy expected {expected}"),
        },
        WhisperGgufTensorBindingError::TensorShapeMismatch {
            tensor_name,
            found_shape,
            expected,
            ..
        } => WhisperGgmlExecutorError::InvalidRequiredTensor {
            name: tensor_name,
            reason: format!("shape={found_shape:?} (expected {expected})"),
        },
        WhisperGgufTensorBindingError::EncoderLayerInvariant { layer_idx, reason } => {
            WhisperGgmlExecutorError::InvalidRequiredTensor {
                name: format!("model.encoder.layers.{layer_idx}"),
                reason,
            }
        }
        WhisperGgufTensorBindingError::DecoderLayerInvariant { layer_idx, reason } => {
            WhisperGgmlExecutorError::InvalidRequiredTensor {
                name: format!("model.decoder.layers.{layer_idx}"),
                reason,
            }
        }
        WhisperGgufTensorBindingError::DecoderInvariant { reason } => {
            WhisperGgmlExecutorError::InvalidRequiredTensor {
                name: "model.decoder".to_string(),
                reason,
            }
        }
    }
}

fn map_prelude_plan_error(error: WhisperEncoderPreludePlanError) -> WhisperGgmlExecutorError {
    match error {
        WhisperEncoderPreludePlanError::InvalidInputShape { reason } => {
            WhisperGgmlExecutorError::MelFeatureInputPreparationFailed { reason }
        }
        WhisperEncoderPreludePlanError::TensorShapeMismatch {
            tensor_name,
            reason,
            ..
        } => WhisperGgmlExecutorError::InvalidRequiredTensor {
            name: tensor_name,
            reason,
        },
        WhisperEncoderPreludePlanError::UnsupportedPrimitive { primitive, reason } => {
            WhisperGgmlExecutorError::EncoderPreludePrimitiveUnsupported { primitive, reason }
        }
    }
}

fn map_encoder_graph_plan_error(error: WhisperEncoderGraphPlanError) -> WhisperGgmlExecutorError {
    match error {
        WhisperEncoderGraphPlanError::InvalidInputShape { reason } => {
            WhisperGgmlExecutorError::MelFeatureInputPreparationFailed { reason }
        }
        WhisperEncoderGraphPlanError::LayerCountMismatch {
            metadata_layers,
            binding_layers,
        } => WhisperGgmlExecutorError::EncoderGraphBindingUnsupported {
            reason: format!(
                "encoder layer count mismatch (metadata={metadata_layers}, binding={binding_layers})"
            ),
        },
        WhisperEncoderGraphPlanError::MissingLayerBinding { layer_idx } => {
            WhisperGgmlExecutorError::EncoderGraphBindingUnsupported {
                reason: format!("encoder binding is missing layer {layer_idx}"),
            }
        }
        WhisperEncoderGraphPlanError::MissingTensorBinding { scope, slot } => {
            WhisperGgmlExecutorError::EncoderGraphBindingUnsupported {
                reason: format!("{scope} missing required tensor '{slot}'"),
            }
        }
        WhisperEncoderGraphPlanError::TensorShapeMismatch {
            scope,
            slot,
            tensor_name,
            reason,
            ..
        } => WhisperGgmlExecutorError::InvalidRequiredTensor {
            name: tensor_name,
            reason: format!("{scope} tensor '{slot}' failed shape validation: {reason}"),
        },
        WhisperEncoderGraphPlanError::UnsupportedEncoderPrimitive { primitive, reason } => {
            WhisperGgmlExecutorError::EncoderGraphPrimitiveUnsupported { primitive, reason }
        }
    }
}

fn map_decoder_graph_plan_error(error: WhisperDecoderGraphPlanError) -> WhisperGgmlExecutorError {
    match error {
        WhisperDecoderGraphPlanError::InvalidInputShape { reason } => {
            WhisperGgmlExecutorError::DecoderGraphUnsupported { reason }
        }
        WhisperDecoderGraphPlanError::LayerCountMismatch {
            metadata_layers,
            binding_layers,
        } => WhisperGgmlExecutorError::DecoderGraphUnsupported {
            reason: format!(
                "decoder layer count mismatch (metadata={metadata_layers}, binding={binding_layers})"
            ),
        },
        WhisperDecoderGraphPlanError::MissingLayerBinding { layer_idx } => {
            WhisperGgmlExecutorError::DecoderGraphUnsupported {
                reason: format!("decoder binding is missing layer {layer_idx}"),
            }
        }
        WhisperDecoderGraphPlanError::MissingTensorBinding { scope, slot } => {
            WhisperGgmlExecutorError::DecoderWeightsMissing {
                reason: format!("{scope} missing required tensor '{slot}'"),
            }
        }
        WhisperDecoderGraphPlanError::TensorShapeMismatch {
            scope,
            slot,
            tensor_name,
            reason,
            ..
        } => WhisperGgmlExecutorError::InvalidRequiredTensor {
            name: tensor_name,
            reason: format!("{scope} tensor '{slot}' failed shape validation: {reason}"),
        },
        WhisperDecoderGraphPlanError::UnsupportedDecoderPrimitive { primitive, reason } => {
            WhisperGgmlExecutorError::DecoderGraphUnsupported {
                reason: format!("{primitive}: {reason}"),
            }
        }
    }
}

fn map_decoder_graph_execution_error(
    runner_id: &str,
    step_index: usize,
    token_count: usize,
    error: WhisperDecoderGraphExecutionError,
) -> WhisperGgmlExecutorError {
    let reason = format!(
        "runner '{}' step {} token_count {}: {}",
        runner_id, step_index, token_count, error
    );
    match error {
        WhisperDecoderGraphExecutionError::MissingMaterializedTensor { .. }
        | WhisperDecoderGraphExecutionError::TensorMaterializationFailed { .. } => {
            WhisperGgmlExecutorError::DecoderWeightsMissing { reason }
        }
        WhisperDecoderGraphExecutionError::UnsupportedDecoderPrimitive { .. } => {
            WhisperGgmlExecutorError::DecoderGraphUnsupported { reason }
        }
        WhisperDecoderGraphExecutionError::InvalidInput { .. }
        | WhisperDecoderGraphExecutionError::GraphExecutionFailed { .. } => {
            WhisperGgmlExecutorError::DecoderGraphExecutionFailed { reason }
        }
    }
}

fn map_decoder_weight_materialization_error(error: WeightLoadError) -> WhisperGgmlExecutorError {
    match error {
        WeightLoadError::BindingInvariant { reason } => {
            WhisperGgmlExecutorError::DecoderWeightsMissing { reason }
        }
        WeightLoadError::BindingTypeMismatch {
            tensor_name,
            expected_type,
            actual_type,
        } => WhisperGgmlExecutorError::InvalidRequiredTensor {
            name: tensor_name,
            reason: format!(
                "decoder materialization type mismatch: expected ggml_type={expected_type}, actual={actual_type}"
            ),
        },
        WeightLoadError::BindingShapeMismatch {
            tensor_name,
            expected_shape,
            actual_shape,
        } => WhisperGgmlExecutorError::InvalidRequiredTensor {
            name: tensor_name,
            reason: format!(
                "decoder materialization shape mismatch: expected={expected_shape:?}, actual={actual_shape:?}"
            ),
        },
        WeightLoadError::UnsupportedTensorType {
            tensor_name,
            ggml_type,
            type_name,
        } => WhisperGgmlExecutorError::InvalidRequiredTensor {
            name: tensor_name,
            reason: format!(
                "decoder materialization has unsupported ggml type {ggml_type} ({type_name})"
            ),
        },
        WeightLoadError::TensorRead {
            slot,
            tensor_name,
            source,
        } => WhisperGgmlExecutorError::TensorMaterializationFailed {
            reason: format!(
                "decoder slot '{slot}' tensor '{tensor_name}' failed to materialize: {source}"
            ),
        },
    }
}

fn map_encoder_weight_materialization_error(error: WeightLoadError) -> WhisperGgmlExecutorError {
    match error {
        WeightLoadError::BindingInvariant { reason } => {
            WhisperGgmlExecutorError::EncoderGraphBindingUnsupported { reason }
        }
        WeightLoadError::BindingTypeMismatch {
            tensor_name,
            expected_type,
            actual_type,
        } => WhisperGgmlExecutorError::InvalidRequiredTensor {
            name: tensor_name,
            reason: format!(
                "materialization type mismatch: expected ggml_type={expected_type}, actual={actual_type}"
            ),
        },
        WeightLoadError::BindingShapeMismatch {
            tensor_name,
            expected_shape,
            actual_shape,
        } => WhisperGgmlExecutorError::InvalidRequiredTensor {
            name: tensor_name,
            reason: format!(
                "materialization shape mismatch: expected={expected_shape:?}, actual={actual_shape:?}"
            ),
        },
        WeightLoadError::UnsupportedTensorType {
            tensor_name,
            ggml_type,
            type_name,
        } => WhisperGgmlExecutorError::InvalidRequiredTensor {
            name: tensor_name,
            reason: format!("unsupported materialized ggml tensor type {ggml_type} ({type_name})"),
        },
        WeightLoadError::TensorRead {
            slot,
            tensor_name,
            source,
        } => WhisperGgmlExecutorError::TensorMaterializationFailed {
            reason: format!("slot '{slot}' tensor '{tensor_name}' failed to materialize: {source}"),
        },
    }
}

fn map_graph_error(primitive: &'static str, error: GgmlCpuGraphError) -> WhisperGgmlExecutorError {
    match error {
        GgmlCpuGraphError::UnsupportedOperation { .. }
        | GgmlCpuGraphError::UnsupportedInputs { .. }
        | GgmlCpuGraphError::GraphBuildFailed { .. } => {
            WhisperGgmlExecutorError::EncoderPreludePrimitiveUnsupported {
                primitive,
                reason: error.to_string(),
            }
        }
        _ => WhisperGgmlExecutorError::EncoderPreludeExecutionFailed {
            reason: format!("{primitive} failed: {error}"),
        },
    }
}

fn map_encoder_graph_error(
    primitive: &'static str,
    error: GgmlCpuGraphError,
) -> WhisperGgmlExecutorError {
    match error {
        GgmlCpuGraphError::UnsupportedOperation { .. }
        | GgmlCpuGraphError::UnsupportedInputs { .. }
        | GgmlCpuGraphError::GraphBuildFailed { .. } => {
            WhisperGgmlExecutorError::EncoderGraphPrimitiveUnsupported {
                primitive,
                reason: error.to_string(),
            }
        }
        _ => WhisperGgmlExecutorError::EncoderGraphExecutionFailed {
            reason: format!("{primitive} failed: {error}"),
        },
    }
}

#[cfg(test)]
mod tests;
