use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use super::*;
use crate::arch::builtin_adapter_descriptor;
use crate::models::whisper::dtw_word_timestamps::{
    WhisperWordTimestampMode, whisper_decoder_cross_attention_flags, whisper_word_timestamp_mode,
};
use crate::models::whisper::ggml_tensor_binding::WhisperGgufTensorSlot;
use crate::models::whisper::tokenizer::{
    TOKENIZER_GGML_EOT_TOKEN_ID_KEY, TOKENIZER_GGML_MERGES_KEY, TOKENIZER_GGML_MODEL_KEY,
    TOKENIZER_GGML_MODEL_VALUE_GPT2, TOKENIZER_GGML_NO_TIMESTAMPS_TOKEN_ID_KEY,
    TOKENIZER_GGML_SOT_TOKEN_ID_KEY, TOKENIZER_GGML_SPECIAL_TOKEN_IDS_KEY,
    TOKENIZER_GGML_TOKENS_KEY, TOKENIZER_GGML_TRANSCRIBE_TOKEN_ID_KEY,
};
use crate::testing::{
    TinyGgufFixtureSpec, WhisperExecutionFailureStage,
    assert_tiny_whisper_encoder_output_shape_and_finite, classify_whisper_execution_failure_stage,
    tiny_whisper_encoder_smoke_prepared_audio, tiny_whisper_encoder_smoke_real_mel_input,
    tiny_whisper_encoder_smoke_shape_for_default_fixture, write_tiny_gguf_runtime_source,
};
use crate::{
    GgufMetadata, GgufMetadataValue, read_gguf_metadata_from_runtime_source,
    validate_ggml_runtime_source_path,
};
use sha2::{Digest, Sha256};

#[test]
fn incremental_threads_only_narrow_measured_cpu_budgets() {
    use WhisperLoadedF16WeightMode::{ArenaCopy, LoadedView};
    let cpu = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Cpu,
        n_threads: Some(4),
        use_scheduler: true,
        ..Default::default()
    };
    for shape in [(4, 384), (6, 512)] {
        // A shared owner keeps the decoder's baseline or explicit request
        // even for the geometries that narrow the split scheduler team.
        let direct = GgmlCpuGraphConfig {
            use_scheduler: false,
            ..cpu
        };
        assert!(small_float_cpu_decoder(direct, LoadedView, shape));
        for request in [None, Some(8)] {
            assert_eq!(
                whisper_incremental_threads(direct, LoadedView, shape, request, false),
                None
            );
        }
        let budget = |request| whisper_incremental_threads(cpu, LoadedView, shape, request, false);
        assert_eq!(budget(None), (shape == (6, 512)).then_some(3));
        assert_eq!(budget(Some(8)), Some(4));
        for n in [1, 2, 3, 4, 6, 16] {
            assert_eq!(budget(Some(n)), None);
        }
    }
    let policy = |config, weights, shape, forced| {
        whisper_incremental_threads(config, weights, shape, Some(8), forced)
    };
    assert_eq!(policy(cpu, LoadedView, (4, 384), true), None);
    assert_eq!(policy(cpu, ArenaCopy, (4, 384), false), None);
    assert_eq!(policy(cpu, LoadedView, (12, 768), false), None);
    for config in [
        GgmlCpuGraphConfig {
            backend: GgmlCpuGraphBackend::Gpu,
            ..cpu
        },
        GgmlCpuGraphConfig {
            use_scheduler: false,
            ..cpu
        },
        GgmlCpuGraphConfig {
            n_threads: Some(2),
            ..cpu
        },
    ] {
        assert_eq!(policy(config, LoadedView, (4, 384), false), None);
    }
}

// Stock ggml CPU kernels need not be bit-identical across x86_64 runners:
// AVX2 and AVX-512 builds reduce the F32 accumulations in different orders,
// so an exact byte hash captured on one host fails on another. Bound the
// rounding instead (upstream #471): the first frame is bit-exact on both
// reference builds, the second frame moves by at most one ULP. The reference
// vector below is the stock ggml 1.3.0 AVX2 (Ryzen 5900X) capture; its hash
// is pinned by the self-check in assert_encoder_prelude_golden. This check
// runs on Linux only; the macOS reference could not be re-verified in the
// stock-ggml migration environment and must be regenerated on the macOS
// runner.
#[cfg(target_os = "linux")]
const TINY_WHISPER_PRELUDE: [f32; 16] = [
    -2.2280273, 3.5140123, 2.1796875, 0.84375, -0.4921875, -1.828125, -3.1640625, 3.5039063,
    96.81848, 91.91941, 87.02035, 82.121284, 77.22221, 80.32705, 83.4319, 78.53283,
];

#[cfg(target_os = "linux")]
fn assert_encoder_prelude_golden(values: &[f32], hidden_size: usize) {
    assert_eq!(
        sha256_f32_le(&TINY_WHISPER_PRELUDE),
        "657fd64183be914d55c0837f375e3e41e5a396a024aec98ae2d35860f00794e8"
    );
    assert_eq!(values.len(), TINY_WHISPER_PRELUDE.len());
    for (i, (&actual, expected)) in values.iter().zip(TINY_WHISPER_PRELUDE).enumerate() {
        let max_ulps = u32::from(i >= hidden_size);
        assert!(
            actual.to_bits().abs_diff(expected.to_bits()) <= max_ulps,
            "prelude[{i}] expected {expected}, got {actual} (limit {max_ulps} ULP)"
        );
    }
}

// Stock ggml CPU kernels are not bit-identical across targets.
#[cfg(not(target_os = "linux"))]
fn assert_encoder_prelude_golden(_values: &[f32], _hidden_size: usize) {}
// Reference-platform (macOS aarch64) bit-identity golden. ggml CPU float
// compute is not bit-identical across architectures (libm / SIMD / reduction
// order differ), nor across ggml versions. The encoder-prelude golden above
// is pinned to the Linux x86_64 stock-ggml build; this decoder-step golden
// is pinned to the capture platform and could not be re-verified during the
// stock-ggml migration, so it may be stale on v1.0.0.
#[cfg(target_os = "macos")]
const GOLDEN_DIFF_TINY_WHISPER_DECODER_STEP_LOGITS_SHA256: &str =
    "4f72a3e20dd0da2292427f9dd81610e22a55df2705fc625360592ef76610a6f8";

fn exactly_addressable_preference(provider: ExecutionProvider) -> RequestBackendPreference {
    RequestBackendPreference::Exact(crate::device::execution_route::ResolvedExecutionRoute {
        provider,
        stable_id: format!("{}0", provider.as_str()),
        registry_ordinal: 0,
        kind: crate::device::execution_route::RouteDeviceKind::Accelerated,
        addressability: crate::device::execution_route::DeviceAddressability::ExactlyAddressable {
            physical_key: crate::device::execution_route::PhysicalResourceKey::new("0000:01:00.0")
                .expect("physical key"),
        },
    })
}

#[test]
fn unified_offline_path_checkouts_combined_owner_instead_of_encoder_only_actor() {
    assert!(
        whisper_should_checkout_unified_owner(false, false, true),
        "offline unified GPU must skip the encoder-only actor so prelude cannot install a second TLS backend"
    );
    assert!(!whisper_should_checkout_unified_owner(true, false, true));
    assert!(!whisper_should_checkout_unified_owner(false, true, true));
    assert!(!whisper_should_checkout_unified_owner(false, false, false));
}

#[test]
fn unified_gpu_owner_is_limited_to_exact_direct_cuda_hip_vulkan_full_device() {
    let direct_gpu = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Gpu,
        use_scheduler: false,
        ..GgmlCpuGraphConfig::conservative_default()
    };
    let medium_geometry = WhisperUnifiedRuntimeGeometry {
        decoder_layers: 24,
        decoder_hidden_size: 1024,
        tensor_storage_bytes: Some(2 * 1024 * 1024 * 1024),
    };
    let large_geometry = WhisperUnifiedRuntimeGeometry {
        decoder_layers: 32,
        decoder_hidden_size: 1280,
        tensor_storage_bytes: Some(2 * 1024 * 1024 * 1024),
    };
    let vulkan = exactly_addressable_preference(ExecutionProvider::Vulkan);
    assert!(whisper_unified_runtime_enabled_with_override(
        GgmlCpuGraphBackend::Gpu,
        Some(&vulkan),
        Some(ExecutionPlacement::FullDevice),
        direct_gpu,
        direct_gpu,
        medium_geometry,
        false,
        None,
        None,
    ));
    let cuda = exactly_addressable_preference(ExecutionProvider::Cuda);
    let hip = exactly_addressable_preference(ExecutionProvider::Hip);
    for capture_gpu in [&cuda, &hip] {
        assert!(!whisper_unified_runtime_enabled_with_override(
            GgmlCpuGraphBackend::Gpu,
            Some(capture_gpu),
            Some(ExecutionPlacement::FullDevice),
            direct_gpu,
            direct_gpu,
            medium_geometry,
            false,
            None,
            None,
        ));
        assert!(whisper_unified_runtime_enabled_with_override(
            GgmlCpuGraphBackend::Gpu,
            Some(capture_gpu),
            Some(ExecutionPlacement::FullDevice),
            direct_gpu,
            direct_gpu,
            medium_geometry,
            true,
            None,
            None,
        ));
        assert!(whisper_unified_runtime_enabled_with_override(
            GgmlCpuGraphBackend::Gpu,
            Some(capture_gpu),
            Some(ExecutionPlacement::FullDevice),
            direct_gpu,
            direct_gpu,
            large_geometry,
            false,
            None,
            None,
        ));
        assert!(whisper_unified_runtime_enabled_with_override(
            GgmlCpuGraphBackend::Gpu,
            Some(capture_gpu),
            Some(ExecutionPlacement::FullDevice),
            direct_gpu,
            direct_gpu,
            medium_geometry,
            false,
            None,
            Some("1"),
        ));
    }
    assert!(!whisper_unified_runtime_enabled_with_override(
        GgmlCpuGraphBackend::Gpu,
        Some(&vulkan),
        Some(ExecutionPlacement::FullDevice),
        direct_gpu,
        direct_gpu,
        medium_geometry,
        false,
        Some("1"),
        None,
    ));
    for provider in [
        ExecutionProvider::Cpu,
        ExecutionProvider::Metal,
        ExecutionProvider::Accelerator,
        ExecutionProvider::Unknown,
    ] {
        let preference = exactly_addressable_preference(provider);
        assert!(!whisper_unified_runtime_enabled_with_override(
            GgmlCpuGraphBackend::Gpu,
            Some(&preference),
            Some(ExecutionPlacement::FullDevice),
            direct_gpu,
            direct_gpu,
            large_geometry,
            true,
            None,
            None,
        ));
    }
    let scheduled_gpu = GgmlCpuGraphConfig {
        use_scheduler: true,
        ..direct_gpu
    };
    assert!(!whisper_unified_runtime_enabled_with_override(
        GgmlCpuGraphBackend::Gpu,
        Some(&exactly_addressable_preference(ExecutionProvider::Cuda)),
        Some(ExecutionPlacement::FullDevice),
        direct_gpu,
        scheduled_gpu,
        large_geometry,
        true,
        None,
        None,
    ));
}

#[test]
fn loaded_f16_views_require_a_matching_cpu_or_direct_metal_route_and_float_pack() {
    use crate::ggml_runtime::{GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_Q8_0};
    use WhisperLoadedF16WeightMode::{ArenaCopy, LoadedView};
    let cpu = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Cpu,
        use_scheduler: true,
        ..GgmlCpuGraphConfig::conservative_default()
    };
    let metal = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Metal,
        use_scheduler: false,
        ..cpu
    };
    let metal_pref = exactly_addressable_preference(ExecutionProvider::Metal);
    let cpu_pref = RequestBackendPreference::CpuOnly;
    let float = [GGML_TYPE_F16, GGML_TYPE_F32];
    for (config, preference, placement) in [
        (cpu, &cpu_pref, ExecutionPlacement::CpuOnly),
        (metal, &metal_pref, ExecutionPlacement::FullDevice),
    ] {
        let mode = |pref, place, enc, dec, types: &[i32], disable| {
            whisper_loaded_f16_weight_mode(
                config.backend,
                pref,
                place,
                enc,
                dec,
                types.iter().copied(),
                disable,
            )
        };
        let pref = Some(preference);
        let place = Some(placement);
        assert_eq!(mode(pref, place, config, config, &float, None), LoadedView);
        for types in [
            &[][..],
            &[GGML_TYPE_F32],
            &[GGML_TYPE_F16, GGML_TYPE_Q8_0],
            &[GGML_TYPE_F16, -1],
        ] {
            assert_eq!(mode(pref, place, config, config, types, None), ArenaCopy);
        }
        let other = if config.backend == cpu.backend {
            metal
        } else {
            cpu
        };
        assert_eq!(mode(pref, place, other, config, &float, None), ArenaCopy);
        assert_eq!(mode(pref, place, config, other, &float, None), ArenaCopy);
        assert_eq!(mode(None, place, config, config, &float, None), ArenaCopy);
        assert_eq!(
            mode(
                pref,
                Some(ExecutionPlacement::Hybrid),
                config,
                config,
                &float,
                None
            ),
            ArenaCopy
        );
        let wrong = if config.backend == cpu.backend {
            &metal_pref
        } else {
            &cpu_pref
        };
        assert_eq!(
            mode(Some(wrong), place, config, config, &float, None),
            ArenaCopy
        );
    }
    let scheduled = GgmlCpuGraphConfig {
        use_scheduler: true,
        ..metal
    };
    for (encoder, decoder, disable) in [
        (scheduled, metal, None),
        (metal, scheduled, None),
        (metal, metal, Some("1")),
    ] {
        assert_eq!(
            whisper_loaded_f16_weight_mode(
                metal.backend,
                Some(&metal_pref),
                Some(ExecutionPlacement::FullDevice),
                encoder,
                decoder,
                float.into_iter(),
                disable,
            ),
            ArenaCopy
        );
    }
}

#[test]
fn gpu_loaded_f16_views_require_exact_direct_cuda_hip_vulkan_full_device() {
    let direct_gpu = GgmlCpuGraphConfig {
        backend: GgmlCpuGraphBackend::Gpu,
        use_scheduler: false,
        ..GgmlCpuGraphConfig::conservative_default()
    };
    for provider in [
        ExecutionProvider::Cuda,
        ExecutionProvider::Hip,
        ExecutionProvider::Vulkan,
    ] {
        let preference = exactly_addressable_preference(provider);
        assert_eq!(
            whisper_loaded_f16_weight_mode(
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                direct_gpu,
                direct_gpu,
                std::iter::empty(),
                None,
            ),
            WhisperLoadedF16WeightMode::LoadedView
        );
        assert_eq!(
            whisper_loaded_f16_weight_mode(
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                direct_gpu,
                direct_gpu,
                std::iter::empty(),
                Some("1"),
            ),
            WhisperLoadedF16WeightMode::ArenaCopy
        );
    }
    for provider in [
        ExecutionProvider::Cpu,
        ExecutionProvider::Metal,
        ExecutionProvider::Accelerator,
        ExecutionProvider::Unknown,
    ] {
        let preference = exactly_addressable_preference(provider);
        assert_eq!(
            whisper_loaded_f16_weight_mode(
                GgmlCpuGraphBackend::Gpu,
                Some(&preference),
                Some(ExecutionPlacement::FullDevice),
                direct_gpu,
                direct_gpu,
                std::iter::empty(),
                None,
            ),
            WhisperLoadedF16WeightMode::ArenaCopy
        );
    }
    let scheduled_gpu = GgmlCpuGraphConfig {
        use_scheduler: true,
        ..direct_gpu
    };
    assert_eq!(
        whisper_loaded_f16_weight_mode(
            GgmlCpuGraphBackend::Gpu,
            Some(&exactly_addressable_preference(ExecutionProvider::Cuda)),
            Some(ExecutionPlacement::FullDevice),
            scheduled_gpu,
            direct_gpu,
            std::iter::empty(),
            None,
        ),
        WhisperLoadedF16WeightMode::ArenaCopy
    );
    assert_eq!(
        whisper_loaded_f16_weight_mode(
            GgmlCpuGraphBackend::Gpu,
            Some(&exactly_addressable_preference(ExecutionProvider::Vulkan)),
            Some(ExecutionPlacement::Hybrid),
            direct_gpu,
            direct_gpu,
            std::iter::empty(),
            None,
        ),
        WhisperLoadedF16WeightMode::ArenaCopy
    );
}

#[test]
fn same_retained_graph_serves_full_logits_and_native_first_max_plans() {
    use crate::ggml_runtime::{
        AutoGpuPolicy, GgmlDecodeOutputContract, GgmlDecodeOutputPlan, RequestBackendPreference,
        ResolvedFamilyRuntimeInput,
    };
    use crate::models::runtime_cache_coordinator::PackContentKey;

    let full = ResolvedFamilyRuntimeInput::resolve_with_output_contract(
        Some(RequestBackendPreference::CpuOnly),
        AutoGpuPolicy::AllBackends,
        GgmlDecodeOutputContract::FullLogits,
    );
    let compact = ResolvedFamilyRuntimeInput::resolve_with_output_contract(
        Some(RequestBackendPreference::CpuOnly),
        AutoGpuPolicy::AllBackends,
        GgmlDecodeOutputContract::NativeFirstMaxTokenOrFullLogits,
    );
    assert_eq!(full.output_plan(), GgmlDecodeOutputPlan::FullLogits);
    assert_eq!(
        compact.output_plan(),
        GgmlDecodeOutputPlan::NativeFirstMaxToken
    );

    let content = PackContentKey::new("sha256:whisper-output-plan-fixture");
    let lane = current_execution_lane_key(GgmlCpuGraphBackend::Cpu);
    let capacity = Seq2SeqResidentCapacity {
        self_attention_positions: 448,
        cross_attention_positions: 1500,
    };
    let weight_mode = WhisperLoadedF16WeightMode::ArenaCopy;
    // Production checkout does not take output_plan: the retained decoder
    // graph always materializes complete logits, so both plans share one owner.
    let decoder_key = |_plan: GgmlDecodeOutputPlan| -> WhisperDecoderPersistentSessionKey {
        (
            content.clone(),
            crate::StrongFileIdentity::test_fixture(1),
            lane.clone(),
            capacity,
            weight_mode,
        )
    };
    let unified_key = |_plan: GgmlDecodeOutputPlan| -> WhisperUnifiedPersistentSessionKey {
        (
            content.clone(),
            crate::StrongFileIdentity::test_fixture(1),
            lane.clone(),
            capacity,
            weight_mode,
        )
    };
    assert_eq!(
        decoder_key(full.output_plan()),
        decoder_key(compact.output_plan()),
        "whisper decoder owner must serve FullLogits and NativeFirstMaxToken with one retained graph"
    );
    assert_eq!(
        unified_key(full.output_plan()),
        unified_key(compact.output_plan()),
        "whisper unified owner must serve FullLogits and NativeFirstMaxToken with one retained graph"
    );
}

#[test]
fn encoder_loaded_f16_view_proof_rejects_converted_and_transposed_sources() {
    let make_tensor =
        |source_ggml_type, source_dims: Vec<u64>, payload| WhisperMaterializedTensor {
            slot: WhisperGgufTensorSlot::EncoderLayerSelfAttnQWeight { layer_idx: 0 },
            tensor_name: "model.encoder.layers.0.self_attn.q_proj.weight".to_string(),
            source_ggml_type,
            dims: source_dims.clone(),
            source_dims,
            num_elements: 6,
            payload,
        };

    let mut source_f16 = make_tensor(
        1,
        vec![2, 3],
        WhisperMaterializedTensorPayload::F16Bits(vec![0; 6].into()),
    );
    prepare_encoder_linear_weight_tensor_input_output_f16(&mut source_f16, 2, 3)
        .expect("prepare source f16 input-output");
    assert!(source_f16.source_is_f16_input_output(2, 3));

    let mut converted_f32 = make_tensor(
        0,
        vec![2, 3],
        WhisperMaterializedTensorPayload::F32(vec![0.0; 6]),
    );
    prepare_encoder_linear_weight_tensor_input_output_f16(&mut converted_f32, 2, 3)
        .expect("prepare converted f32");
    assert!(!converted_f32.source_is_f16_input_output(2, 3));

    let mut transposed_f16 = make_tensor(
        1,
        vec![3, 2],
        WhisperMaterializedTensorPayload::F16Bits(vec![0; 6].into()),
    );
    prepare_encoder_linear_weight_tensor_input_output_f16(&mut transposed_f16, 2, 3)
        .expect("prepare transposed source f16");
    assert_eq!(transposed_f16.dims, vec![2, 3]);
    assert!(!transposed_f16.source_is_f16_input_output(2, 3));
}

#[test]
fn cuda_unified_owner_geometry_requires_large_depth_and_width() {
    assert!(
        WhisperUnifiedRuntimeGeometry {
            decoder_layers: 32,
            decoder_hidden_size: 1280,
            tensor_storage_bytes: Some(WHISPER_CUDA_UNIFIED_MIN_TENSOR_STORAGE_BYTES),
        }
        .favors_cuda_unified_runtime()
    );
    assert!(
        !WhisperUnifiedRuntimeGeometry {
            decoder_layers: 31,
            decoder_hidden_size: 1280,
            tensor_storage_bytes: Some(WHISPER_CUDA_UNIFIED_MIN_TENSOR_STORAGE_BYTES),
        }
        .favors_cuda_unified_runtime()
    );
    assert!(
        !WhisperUnifiedRuntimeGeometry {
            decoder_layers: 32,
            decoder_hidden_size: 1279,
            tensor_storage_bytes: Some(WHISPER_CUDA_UNIFIED_MIN_TENSOR_STORAGE_BYTES),
        }
        .favors_cuda_unified_runtime()
    );
    assert!(
        !WhisperUnifiedRuntimeGeometry {
            decoder_layers: 32,
            decoder_hidden_size: 1280,
            tensor_storage_bytes: Some(WHISPER_CUDA_UNIFIED_MIN_TENSOR_STORAGE_BYTES - 1),
        }
        .favors_cuda_unified_runtime()
    );
    assert!(
        !WhisperUnifiedRuntimeGeometry {
            decoder_layers: 32,
            decoder_hidden_size: 1280,
            tensor_storage_bytes: None,
        }
        .favors_cuda_unified_runtime()
    );
}

fn sha256_f32_le(values: &[f32]) -> String {
    let mut hasher = Sha256::new();
    for value in values {
        hasher.update(value.to_le_bytes());
    }
    hex::encode(hasher.finalize())
}

#[derive(Debug, Clone)]
enum TestPreludeRunnerOutcome {
    Success,
}

struct TestPreludeRunner {
    called: Arc<AtomicBool>,
    outcome: TestPreludeRunnerOutcome,
}

impl WhisperEncoderPreludeRunner for TestPreludeRunner {
    fn runner_id(&self) -> &'static str {
        "test-whisper-encoder-prelude-runner-v0"
    }

    fn run_encoder_prelude(
        &self,
        _runtime_source: &GgmlRuntimeSource,
        _encoder_weights: &WhisperEncoderWeightBundle,
        plan: &WhisperEncoderPreludePlan,
        mel_input: &WhisperMelFeatureInput,
        _backend: GgmlCpuGraphBackend,
    ) -> Result<WhisperEncoderPreludeSeamResult, WhisperGgmlExecutorError> {
        self.called.store(true, Ordering::SeqCst);
        match &self.outcome {
            TestPreludeRunnerOutcome::Success => {
                let output_hidden_f32 = vec![0.0; plan.output_frames * plan.output_hidden_size];
                assert_eq!(
                    mel_input.values_f32.len(),
                    plan.input_shape.mel_frames * plan.input_shape.mel_bins
                );
                Ok(WhisperEncoderPreludeSeamResult::GraphExecuted {
                    runner_id: self.runner_id(),
                    output_frames: plan.output_frames,
                    output_hidden_size: plan.output_hidden_size,
                    output_hidden_f32,
                })
            }
        }
    }
}

#[derive(Debug, Clone)]
enum TestEncoderGraphRunnerOutcome {
    Success,
}

struct TestEncoderGraphRunner {
    called: Arc<AtomicBool>,
    outcome: TestEncoderGraphRunnerOutcome,
}

impl WhisperEncoderGraphRunner for TestEncoderGraphRunner {
    fn runner_id(&self) -> &'static str {
        "test-whisper-encoder-graph-runner-v0"
    }

    fn run_encoder_graph(
        &self,
        input: WhisperEncoderGraphInput<'_>,
        _session: &mut WhisperEncoderPersistentStaticSession,
    ) -> Result<WhisperEncoderGraphSeamResult, WhisperGgmlExecutorError> {
        let plan = input.plan;
        let encoder_hidden_input_f32 = input.encoder_hidden_input_f32;
        self.called.store(true, Ordering::SeqCst);
        assert_eq!(
            encoder_hidden_input_f32.len(),
            plan.output_frames * plan.output_hidden_size
        );
        assert!(
            encoder_hidden_input_f32
                .iter()
                .all(|value| value.is_finite()),
            "encoder graph seam input must stay finite"
        );
        match &self.outcome {
            TestEncoderGraphRunnerOutcome::Success => {
                Ok(WhisperEncoderGraphSeamResult::GraphExecuted {
                    runner_id: self.runner_id(),
                    layer_count: plan.layers.len(),
                    output_frames: plan.output_frames,
                    output_hidden_size: plan.output_hidden_size,
                    output_hidden_f32: vec![0.0; plan.output_frames * plan.output_hidden_size],
                })
            }
        }
    }
}

#[derive(Debug, Clone)]
enum TestMelFeatureInputProviderOutcome {
    RealFrontend,
    ExtractionFailed { reason: String },
}

struct TestMelFeatureInputProvider {
    called: Arc<AtomicBool>,
    outcome: TestMelFeatureInputProviderOutcome,
}

impl WhisperMelFeatureInputProvider for TestMelFeatureInputProvider {
    fn provider_id(&self) -> &'static str {
        "test-whisper-mel-provider-v0"
    }

    fn prepare_mel_feature_input(
        &self,
        execution: &WhisperGgmlExecutionMetadata,
        prepared_audio: &GgmlAsrPreparedAudioView,
    ) -> Result<WhisperMelFeatureInput, WhisperGgmlExecutorError> {
        self.called.store(true, Ordering::SeqCst);
        match &self.outcome {
            TestMelFeatureInputProviderOutcome::RealFrontend => {
                let prepared_audio = crate::GgmlAsrPreparedAudio {
                    sample_rate_hz: prepared_audio.sample_rate_hz,
                    channels: prepared_audio.channels,
                    samples_f32: prepared_audio.samples_f32.to_vec(),
                };
                let mel_input = tiny_whisper_encoder_smoke_real_mel_input(
                    &prepared_audio,
                    execution.encoder_mels_count,
                )
                .map_err(|reason| {
                    WhisperGgmlExecutorError::MelFeatureInputPreparationFailed {
                        reason: format!("provider='{}' {reason}", self.provider_id()),
                    }
                })?;
                Ok(WhisperMelFeatureInput {
                    source_label: mel_input.source_label,
                    shape: WhisperMelFeatureInputShape {
                        mel_bins: mel_input.mel_bins,
                        mel_frames: mel_input.mel_frames,
                    },
                    values_f32: mel_input.values_f32,
                })
            }
            TestMelFeatureInputProviderOutcome::ExtractionFailed { reason } => {
                Err(WhisperGgmlExecutorError::MelFeatureExtractionFailed {
                    reason: reason.clone(),
                })
            }
        }
    }
}

fn default_prepared_audio() -> GgmlAsrPreparedAudioView<'static> {
    let prepared = tiny_whisper_encoder_smoke_prepared_audio();
    GgmlAsrPreparedAudioView {
        sample_rate_hz: prepared.sample_rate_hz,
        channels: prepared.channels,
        samples_f32: prepared.samples_f32.into(),
    }
}

fn whisper_execution_and_tokenizer_fixture() -> (WhisperGgmlExecutionMetadata, WhisperTokenizer) {
    let mut values = std::collections::BTreeMap::new();
    values.insert(
        "general.architecture".to_string(),
        GgufMetadataValue::String("whisper".to_string()),
    );
    values.insert(
        "whisper.encoder.block_count".to_string(),
        GgufMetadataValue::U32(1),
    );
    values.insert(
        "whisper.encoder.embedding_length".to_string(),
        GgufMetadataValue::U32(4),
    );
    values.insert(
        "whisper.encoder.attention.head_count".to_string(),
        GgufMetadataValue::U32(2),
    );
    values.insert(
        "whisper.encoder.context_length".to_string(),
        GgufMetadataValue::U32(1500),
    );
    values.insert(
        "whisper.encoder.mels_count".to_string(),
        GgufMetadataValue::U32(80),
    );
    values.insert(
        "whisper.decoder.block_count".to_string(),
        GgufMetadataValue::U32(1),
    );
    values.insert(
        "whisper.decoder.embedding_length".to_string(),
        GgufMetadataValue::U32(4),
    );
    values.insert(
        "whisper.decoder.attention.head_count".to_string(),
        GgufMetadataValue::U32(2),
    );
    values.insert(
        "whisper.decoder.context_length".to_string(),
        GgufMetadataValue::U32(32),
    );
    values.insert("whisper.vocab_size".to_string(), GgufMetadataValue::U32(14));
    values.insert(
        TOKENIZER_GGML_MODEL_KEY.to_string(),
        GgufMetadataValue::String(TOKENIZER_GGML_MODEL_VALUE_GPT2.to_string()),
    );
    values.insert(
        TOKENIZER_GGML_TOKENS_KEY.to_string(),
        GgufMetadataValue::StringArray(vec![
            "\u{0120}".to_string(),
            "h".to_string(),
            "e".to_string(),
            "l".to_string(),
            "o".to_string(),
            "w".to_string(),
            "r".to_string(),
            "d".to_string(),
            "<|endoftext|>".to_string(),
            "<|startoftranscript|>".to_string(),
            "<|transcribe|>".to_string(),
            "<|notimestamps|>".to_string(),
            "<|startofprev|>".to_string(),
            "\u{010A}".to_string(),
        ]),
    );
    values.insert(
        TOKENIZER_GGML_MERGES_KEY.to_string(),
        GgufMetadataValue::StringArray(vec!["x y".to_string()]),
    );
    values.insert(
        TOKENIZER_GGML_SPECIAL_TOKEN_IDS_KEY.to_string(),
        GgufMetadataValue::U32Array(vec![8, 9, 10, 11, 12]),
    );
    values.insert(
        TOKENIZER_GGML_SOT_TOKEN_ID_KEY.to_string(),
        GgufMetadataValue::U32(9),
    );
    values.insert(
        TOKENIZER_GGML_EOT_TOKEN_ID_KEY.to_string(),
        GgufMetadataValue::U32(8),
    );
    values.insert(
        TOKENIZER_GGML_TRANSCRIBE_TOKEN_ID_KEY.to_string(),
        GgufMetadataValue::U32(10),
    );
    values.insert(
        TOKENIZER_GGML_NO_TIMESTAMPS_TOKEN_ID_KEY.to_string(),
        GgufMetadataValue::U32(11),
    );
    let metadata = GgufMetadata::from_values_for_test(values);
    let execution =
        validate_whisper_execution_metadata(&metadata).expect("validate whisper metadata");
    let tokenizer = WhisperTokenizer::from_gguf_metadata(&metadata).expect("load tokenizer");
    (execution, tokenizer)
}

#[cfg(target_endian = "little")]
#[test]
fn host_f16_quote_tracks_transposes_and_decoder_clones_keep_the_mapping() {
    use crate::models::native_execution_services::{
        NativeExecutionServices, install_native_execution_services,
    };
    let services = NativeExecutionServices::for_local_process().expect("native services");
    let _scope = install_native_execution_services(&services);
    const FC1: &str = "model.encoder.layers.0.fc1.weight";
    const Q: &str = "model.decoder.layers.0.self_attn.q_proj.weight";
    let folder = tempfile::tempdir().unwrap();
    let prepare = |name: &str, dims: [u64; 2]| {
        let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture")
            .with_whisper_minimal_tokenizer()
            .with_tensor_f16(FC1)
            .with_tensor_shape(FC1, dims)
            .with_tensor_f16(Q);
        let path = folder.path().join(name);
        write_tiny_gguf_runtime_source(&path, &spec).unwrap();
        let source = validate_ggml_runtime_source_path(&path).unwrap();
        let preflight = GgufRuntimeSourcePreflight::from_runtime_source(&source).unwrap();
        let context = PreparedRuntimeQuoteContext {
            model_architecture: crate::WHISPER_GGML_ARCHITECTURE_ID,
            metadata: preflight.metadata(),
            tensor_index: preflight.tensor_index(),
            backend: GgmlCpuGraphBackend::Cpu,
        };
        let quote =
            WhisperPreparedRuntime::system_memory_quote(context, source.content_id()).unwrap();
        let runtime = PreparedRuntimeCache::<WhisperPreparedRuntime>::default()
            .get_or_try_insert_with(
                &source,
                context,
                || build_whisper_prepared_runtime(&preflight),
                whisper_runtime_cache_slot_unavailable,
                |err| panic!("unexpected admission error: {err}"),
            )
            .unwrap();
        let WhisperMaterializedTensorPayload::F16Bits(bits) =
            &runtime.encoder_weights.layers[0].fc1_weight.payload
        else {
            panic!("expected a F16 projection")
        };
        let decoder = &runtime.decoder_weights;
        let weights = decoder.graph_binding.layers[0]
            .self_attn_q_weight
            .as_ref()
            .unwrap();
        let payload = decoder
            .tensor_source
            .materialize_tensor_f16_bits(weights)
            .unwrap()
            .unwrap();
        assert_eq!(payload.retained_bytes(), 0);
        assert_eq!(
            payload.as_ptr(),
            decoder.tensor_source.tensors_f16_bits_by_name[Q].as_ptr()
        );
        let receipt = runtime.committed_requested_bytes();
        assert_eq!(
            receipt,
            quote
                .retained_bytes
                .max(runtime.retained_system_memory_bytes().unwrap())
        );
        (bits.retained_bytes(), quote.retained_bytes, receipt)
    };
    let native = prepare("native.gguf", [8, 32]);
    let transposed = prepare("transposed.gguf", [32, 8]);
    let extra = 8 * 32 * 2;
    assert_eq!(native.0, 0);
    assert_eq!(transposed.0, extra);
    assert_eq!(transposed.1 - native.1, extra as u64);
    assert_eq!(transposed.2 - native.2, extra as u64);
}

// Pinned to the reference platform — see
// GOLDEN_DIFF_TINY_WHISPER_DECODER_STEP_LOGITS_SHA256.
#[cfg(target_os = "macos")]
#[test]
fn golden_diff_tiny_imported_decoder_graph_executes_one_step() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-decoder-step.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");
    let execution =
        validate_whisper_execution_metadata(&metadata).expect("validate whisper metadata");
    let tensor_index = load_whisper_tensor_index(&runtime_source).expect("load tensor index");
    let tensor_binding =
        bind_whisper_required_tensors(&tensor_index, &execution).expect("bind tensors");
    let tensor_reader =
        GgufTensorDataReader::from_runtime_source(&runtime_source).expect("create tensor reader");
    let decoder_weights = build_decoder_weight_seam(&tensor_reader, &tensor_binding.bindings)
        .expect("materialize decoder weights");

    let encoder_frames = 2usize;
    let encoder_hidden = execution.decoder_hidden_size;
    let encoder_hidden_f32 = (0..encoder_frames * encoder_hidden)
        .map(|idx| (idx as f32) * 0.001)
        .collect::<Vec<_>>();
    let token_count = 1usize;
    let plan = build_whisper_decoder_graph_plan(
        WhisperDecoderGraphMetadata {
            decoder_layers: execution.decoder_layers,
            decoder_hidden_size: execution.decoder_hidden_size,
            decoder_attention_heads: execution.decoder_attention_heads,
            vocab_size: execution.vocab_size,
            semantic_context_positions: execution.max_target_positions,
        },
        &decoder_weights.graph_binding,
        &decoder_weights.graph_materialization,
        WhisperDecoderGraphInputShape {
            token_count,
            encoder_frames,
            hidden_size: encoder_hidden,
        },
    )
    .expect("build decoder plan");
    let mut decoder_tensor_cache = WhisperDecoderExecutionTensorCache::default();
    let mut decoder_graph_runner =
        GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::default()).expect("decoder graph runner");
    let step_logits = run_whisper_decoder_step_ggml_v0(
        &execution,
        &decoder_weights,
        &plan,
        &WhisperDecoderGraphExecutionInput {
            decoder_prefix_tokens: vec![0_u32],
            encoder_hidden_state: encoder_hidden_f32,
            encoder_layout: WhisperDecoderHiddenStateLayout::SequenceHidden,
        },
        WhisperDecoderGraphExecutionConfig {
            attention_heads: execution.decoder_attention_heads,
            use_self_flash_attention: false,
            use_cross_flash_attention: false,
            collect_cross_attention: false,
            layer_norm_epsilon: 1.0e-5_f32,
        },
        &mut decoder_graph_runner,
        None,
        None,
        &mut decoder_tensor_cache,
        &WhisperDecoderStepSeamInput {
            encoder_frames,
            encoder_hidden_size: encoder_hidden,
            step_index: 0,
            position_offset: 0,
        },
    )
    .expect("decoder runner should execute one tiny step");

    assert_eq!(step_logits.logits.len(), execution.vocab_size);
    assert!(
        step_logits.logits.iter().all(|value| value.is_finite()),
        "decoder step logits must remain finite: {:?}",
        step_logits.logits
    );
    assert_eq!(
        sha256_f32_le(&step_logits.logits),
        GOLDEN_DIFF_TINY_WHISPER_DECODER_STEP_LOGITS_SHA256
    );
}

#[test]
fn whisper_preflight_fails_on_missing_metadata_before_encoder_prelude() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-metadata-missing.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_non_streaming_cpu("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");
    let called = Arc::new(AtomicBool::new(false));
    let runner = Arc::new(TestPreludeRunner {
        called: Arc::clone(&called),
        outcome: TestPreludeRunnerOutcome::Success,
    });
    let graph_runner = WhisperCpuEncoderGraphComputeRunnerV0;
    let mel_called = Arc::new(AtomicBool::new(false));
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::clone(&mel_called),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };
    let adapter = builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID);

    let error = execute_whisper_ggml_non_streaming_cpu(
        &adapter,
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &default_prepared_audio(),
        &mel_provider,
        runner.as_ref(),
        Arc::new(graph_runner),
    )
    .expect_err("missing whisper metadata must fail preflight");

    match error {
        WhisperGgmlExecutorError::MissingRequiredMetadata { key } => {
            assert_eq!(key, "general.architecture");
        }
        other => panic!("unexpected error: {other}"),
    }
    assert_eq!(
        classify_whisper_execution_failure_stage(&error.to_string()),
        WhisperExecutionFailureStage::MetadataPreflight
    );
    assert!(
        !called.load(Ordering::SeqCst),
        "encoder prelude seam must not run when metadata preflight fails"
    );
    assert!(
        !mel_called.load(Ordering::SeqCst),
        "mel/input seam must not run when metadata preflight fails"
    );
}

#[test]
fn whisper_tensor_shape_mismatch_fails_before_encoder_prelude() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-shape-mismatch.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_shape_mismatch(
        "whisper-fixture",
        "model.encoder.conv1.weight",
        [3_u64, 3, 8],
    );
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");
    let called = Arc::new(AtomicBool::new(false));
    let runner = Arc::new(TestPreludeRunner {
        called: Arc::clone(&called),
        outcome: TestPreludeRunnerOutcome::Success,
    });
    let graph_runner = WhisperCpuEncoderGraphComputeRunnerV0;
    let mel_called = Arc::new(AtomicBool::new(false));
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::clone(&mel_called),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };
    let adapter = builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID);

    let error = execute_whisper_ggml_non_streaming_cpu(
        &adapter,
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &default_prepared_audio(),
        &mel_provider,
        runner.as_ref(),
        Arc::new(graph_runner),
    )
    .expect_err("tensor shape mismatch must fail before prelude seam");

    assert!(matches!(
        error,
        WhisperGgmlExecutorError::InvalidRequiredTensor { .. }
    ));
    assert_eq!(
        classify_whisper_execution_failure_stage(&error.to_string()),
        WhisperExecutionFailureStage::TensorBindingPreflight
    );
    assert!(
        !called.load(Ordering::SeqCst),
        "encoder prelude seam must not run when tensor shape preflight fails"
    );
    assert!(
        !mel_called.load(Ordering::SeqCst),
        "mel/input seam must not run when tensor preflight fails"
    );
}

#[test]
fn whisper_tensor_type_mismatch_fails_before_encoder_prelude() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-type-mismatch.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_type_mismatch(
        "whisper-fixture",
        "model.encoder.conv1.bias",
    );
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");
    let called = Arc::new(AtomicBool::new(false));
    let runner = Arc::new(TestPreludeRunner {
        called: Arc::clone(&called),
        outcome: TestPreludeRunnerOutcome::Success,
    });
    let graph_runner = WhisperCpuEncoderGraphComputeRunnerV0;
    let mel_called = Arc::new(AtomicBool::new(false));
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::clone(&mel_called),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };
    let adapter = builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID);

    let error = execute_whisper_ggml_non_streaming_cpu(
        &adapter,
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &default_prepared_audio(),
        &mel_provider,
        runner.as_ref(),
        Arc::new(graph_runner),
    )
    .expect_err("tensor type mismatch must fail before prelude seam");

    assert!(matches!(
        error,
        WhisperGgmlExecutorError::InvalidRequiredTensor { .. }
    ));
    let message = error.to_string();
    assert_eq!(
        classify_whisper_execution_failure_stage(&message),
        WhisperExecutionFailureStage::TensorBindingPreflight
    );
    assert!(
        message.contains("does not satisfy expected f32/f16/bf16"),
        "unexpected mismatch reason: {message}"
    );
    assert!(
        !called.load(Ordering::SeqCst),
        "encoder prelude seam must not run when tensor type preflight fails"
    );
    assert!(
        !mel_called.load(Ordering::SeqCst),
        "mel/input seam must not run when tensor preflight fails"
    );
}

#[test]
fn mel_feature_extraction_failure_fails_before_encoder_execution() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-mel-seam.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");
    let prelude_called = Arc::new(AtomicBool::new(false));
    let prelude_runner = TestPreludeRunner {
        called: Arc::clone(&prelude_called),
        outcome: TestPreludeRunnerOutcome::Success,
    };
    let graph_called = Arc::new(AtomicBool::new(false));
    let graph_runner = TestEncoderGraphRunner {
        called: Arc::clone(&graph_called),
        outcome: TestEncoderGraphRunnerOutcome::Success,
    };
    let mel_called = Arc::new(AtomicBool::new(false));
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::clone(&mel_called),
        outcome: TestMelFeatureInputProviderOutcome::ExtractionFailed {
            reason: "frontend fft failed".to_string(),
        },
    };
    let adapter = builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID);

    let error = execute_whisper_ggml_non_streaming_cpu(
        &adapter,
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &default_prepared_audio(),
        &mel_provider,
        &prelude_runner,
        Arc::new(graph_runner),
    )
    .expect_err("mel seam should fail closed");

    assert!(
        matches!(
            error,
            WhisperGgmlExecutorError::MelFeatureExtractionFailed { .. }
                | WhisperGgmlExecutorError::TokenizerMissing { .. }
                | WhisperGgmlExecutorError::DecoderWeightsMissing { .. }
                | WhisperGgmlExecutorError::DecoderGraphExecutionFailed { .. }
        ),
        "unexpected fail-closed boundary error: {error}"
    );
    if matches!(
        error,
        WhisperGgmlExecutorError::MelFeatureExtractionFailed { .. }
    ) {
        assert_eq!(
            classify_whisper_execution_failure_stage(&error.to_string()),
            WhisperExecutionFailureStage::MelFeature
        );
        assert!(mel_called.load(Ordering::SeqCst), "mel/input seam must run");
        assert!(
            !prelude_called.load(Ordering::SeqCst),
            "encoder prelude must not run when mel seam fails"
        );
        assert!(
            !graph_called.load(Ordering::SeqCst),
            "encoder graph must not run when mel seam fails"
        );
    }
}

#[test]
fn golden_diff_prepared_audio_real_mel_and_real_encoder_compute_reach_decoder_fail_closed() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-real-mel.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture")
        .with_whisper_minimal_tokenizer();
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");

    let prepared_audio = default_prepared_audio();
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::new(AtomicBool::new(false)),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };
    let execution =
        validate_whisper_execution_metadata(&metadata).expect("metadata should be valid");
    let tensor_index = load_whisper_tensor_index(&runtime_source).expect("load tensor index");
    let tensor_binding =
        bind_whisper_required_tensors(&tensor_index, &execution).expect("bind tensors");
    let encoder_weights = materialize_whisper_encoder_weights(&runtime_source, &tensor_binding)
        .expect("materialize encoder");
    let mel_input = prepare_mel_feature_input_seam(&mel_provider, &execution, &prepared_audio)
        .expect("real frontend mel preparation");
    assert!(
        mel_input.values_f32.iter().all(|value| value.is_finite()),
        "mel values must stay finite"
    );
    let prelude_plan = build_whisper_encoder_prelude_plan(
        &tensor_binding.bindings,
        infer_encoder_prelude_input_shape_from_mel_input(&mel_input)
            .expect("infer prelude input shape"),
        execution.encoder_hidden_size,
        execution.encoder_mels_count,
    )
    .expect("build prelude plan");
    let prelude_result = run_encoder_prelude_seam(
        &runtime_source,
        &encoder_weights,
        &prelude_plan,
        &mel_input,
        &WhisperCpuEncoderPreludeComputeRunnerV0,
        GgmlCpuGraphBackend::Cpu,
    )
    .expect("run prelude seam");
    let smoke_shape = tiny_whisper_encoder_smoke_shape_for_default_fixture();
    match prelude_result {
        WhisperEncoderPreludeSeamResult::GraphExecuted {
            output_frames,
            output_hidden_size,
            output_hidden_f32,
            ..
        } => {
            assert_eq!(output_frames, smoke_shape.output_frames);
            assert_eq!(output_hidden_size, smoke_shape.hidden_size);
            assert_tiny_whisper_encoder_output_shape_and_finite(&output_hidden_f32, smoke_shape);
            assert_encoder_prelude_golden(&output_hidden_f32, output_hidden_size);
        }
    };
    let mut cached_prelude = WhisperEncoderPreludeCachedRuntime::build(
        &encoder_weights,
        &prelude_plan,
        GgmlCpuGraphBackend::Cpu,
    )
    .expect("build cached prelude runtime");
    let first_cached = cached_prelude
        .run(&mel_input)
        .expect("run cached prelude first time");
    let second_cached = cached_prelude
        .run(&mel_input)
        .expect("reuse cached prelude second time");
    let (
        WhisperEncoderPreludeSeamResult::GraphExecuted {
            output_hidden_f32: first_values,
            output_hidden_size: first_hidden_size,
            ..
        },
        WhisperEncoderPreludeSeamResult::GraphExecuted {
            output_hidden_f32: second_values,
            ..
        },
    ) = (first_cached, second_cached);
    assert_eq!(
        first_values, second_values,
        "owner-thread cached prelude must be byte-identical across reuse"
    );
    assert_encoder_prelude_golden(&first_values, first_hidden_size);

    let services = crate::models::native_execution_services::test_native_execution_services();
    let broker = Arc::clone(services.memory_broker());
    let _services_scope =
        crate::models::native_execution_services::install_native_execution_services(&services);
    let system_domain = crate::device::execution_memory::MemoryDomainKey::SystemMemory;
    let preflight = GgufRuntimeSourcePreflight {
        runtime_source: runtime_source.clone(),
        metadata: Arc::new(metadata.clone()),
        tensor_index: Arc::new(tensor_index.clone()),
    };
    let prepared_owner = Arc::new(SystemMemoryOwner::without_allocation(
        build_whisper_prepared_runtime(&preflight).expect("build prepared runtime"),
    ));
    let executor = WhisperGgmlExecutor::default();
    let first_actor = checkout_whisper_encoder_runtime(
        &executor.encoder_runtimes,
        &runtime_source,
        Arc::clone(&prepared_owner),
        Arc::new(WhisperCpuEncoderGraphComputeRunnerV0),
        GgmlCpuGraphBackend::Cpu,
        WhisperLoadedF16WeightMode::ArenaCopy,
    )
    .expect("checkout first encoder actor");
    let first_actor_output = run_whisper_encoder_prelude_actor(
        &first_actor,
        Arc::clone(&prepared_owner),
        prelude_plan.clone(),
        mel_input.clone(),
        GgmlCpuGraphBackend::Cpu,
    )
    .expect("run first actor prelude");
    let first_runtime_identity = first_actor
        .call_mut(|state| {
            state
                .prelude
                .as_ref()
                .map(|runtime| runtime as *const WhisperEncoderPreludeCachedRuntime as usize)
        })
        .expect("inspect first actor prelude")
        .expect("first actor must retain its prelude runtime");
    drop(first_actor);
    assert_eq!(executor.encoder_runtimes.usage_for_test(), (1, 0));
    let after_first = broker.usage(&system_domain);

    let second_actor = checkout_whisper_encoder_runtime(
        &executor.encoder_runtimes,
        &runtime_source,
        Arc::clone(&prepared_owner),
        Arc::new(WhisperCpuEncoderGraphComputeRunnerV0),
        GgmlCpuGraphBackend::Cpu,
        WhisperLoadedF16WeightMode::ArenaCopy,
    )
    .expect("checkout returned encoder actor");
    let second_actor_output = run_whisper_encoder_prelude_actor(
        &second_actor,
        Arc::clone(&prepared_owner),
        prelude_plan.clone(),
        mel_input.clone(),
        GgmlCpuGraphBackend::Cpu,
    )
    .expect("run cached actor prelude");
    let second_runtime_identity = second_actor
        .call_mut(|state| {
            state
                .prelude
                .as_ref()
                .map(|runtime| runtime as *const WhisperEncoderPreludeCachedRuntime as usize)
        })
        .expect("inspect cached actor prelude")
        .expect("cached actor must retain its prelude runtime");
    assert_eq!(second_runtime_identity, first_runtime_identity);
    assert_eq!(second_actor_output, first_actor_output);
    drop(second_actor);
    assert_eq!(executor.encoder_runtimes.usage_for_test(), (1, 0));
    assert_eq!(broker.usage(&system_domain), after_first);

    let output = execute_whisper_ggml_non_streaming_cpu(
        &builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID),
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &prepared_audio,
        &mel_provider,
        &WhisperCpuEncoderPreludeComputeRunnerV0,
        Arc::new(WhisperCpuEncoderGraphComputeRunnerV0),
    );
    match output {
        Ok(text) => {
            assert!(
                !text.trim().is_empty(),
                "decoder graph + tokenizer path should not emit empty text"
            );
        }
        Err(error) => {
            assert!(
                matches!(
                    error,
                    WhisperGgmlExecutorError::DecoderNoEotBeforeMaxTokens { .. }
                        | WhisperGgmlExecutorError::DecoderInvalidTokenDecode { .. }
                        | WhisperGgmlExecutorError::DecoderGraphExecutionFailed { .. }
                        | WhisperGgmlExecutorError::DecoderGraphUnsupported { .. }
                        | WhisperGgmlExecutorError::DecoderWeightsMissing { .. }
                        | WhisperGgmlExecutorError::TokenizerMissing { .. }
                ),
                "unexpected decoder-stage fail-closed error: {error}"
            );
            assert!(
                matches!(
                    classify_whisper_execution_failure_stage(&error.to_string()),
                    WhisperExecutionFailureStage::MetadataPreflight
                        | WhisperExecutionFailureStage::EncoderExecuted
                        | WhisperExecutionFailureStage::Unknown
                ),
                "unexpected failure stage: {error}"
            );
        }
    }
}

#[test]
fn invalid_sample_rate_fails_closed_before_encoder_execution() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-invalid-sample-rate.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");

    let prelude_called = Arc::new(AtomicBool::new(false));
    let prelude_runner = TestPreludeRunner {
        called: Arc::clone(&prelude_called),
        outcome: TestPreludeRunnerOutcome::Success,
    };
    let graph_called = Arc::new(AtomicBool::new(false));
    let graph_runner = TestEncoderGraphRunner {
        called: Arc::clone(&graph_called),
        outcome: TestEncoderGraphRunnerOutcome::Success,
    };
    let mel_called = Arc::new(AtomicBool::new(false));
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::clone(&mel_called),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };
    let mut invalid_audio = default_prepared_audio();
    invalid_audio.sample_rate_hz = 8_000;

    let error = execute_whisper_ggml_non_streaming_cpu(
        &builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID),
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &invalid_audio,
        &mel_provider,
        &prelude_runner,
        Arc::new(graph_runner),
    )
    .expect_err("invalid sample rate must fail before encoder execution");
    assert!(
        matches!(
            error,
            WhisperGgmlExecutorError::MelFeatureInputPreparationFailed { .. }
                | WhisperGgmlExecutorError::TokenizerMissing { .. }
                | WhisperGgmlExecutorError::DecoderWeightsMissing { .. }
                | WhisperGgmlExecutorError::DecoderGraphExecutionFailed { .. }
        ),
        "unexpected fail-closed boundary error: {error}"
    );
    if matches!(
        error,
        WhisperGgmlExecutorError::MelFeatureInputPreparationFailed { .. }
    ) {
        let message = error.to_string();
        assert!(
            message.contains("sample_rate_hz=8000"),
            "unexpected error: {message}"
        );
        assert_eq!(
            classify_whisper_execution_failure_stage(&message),
            WhisperExecutionFailureStage::MelFeature
        );
        assert!(mel_called.load(Ordering::SeqCst), "mel seam must run");
        assert!(
            !prelude_called.load(Ordering::SeqCst),
            "encoder prelude must not run for invalid sample rate"
        );
        assert!(
            !graph_called.load(Ordering::SeqCst),
            "encoder graph must not run for invalid sample rate"
        );
    }
}

#[test]
fn nan_audio_fails_closed_before_encoder_execution() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-nan-audio.gguf");
    let spec = TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_one_layer("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");

    let prelude_called = Arc::new(AtomicBool::new(false));
    let prelude_runner = TestPreludeRunner {
        called: Arc::clone(&prelude_called),
        outcome: TestPreludeRunnerOutcome::Success,
    };
    let graph_called = Arc::new(AtomicBool::new(false));
    let graph_runner = TestEncoderGraphRunner {
        called: Arc::clone(&graph_called),
        outcome: TestEncoderGraphRunnerOutcome::Success,
    };
    let mel_called = Arc::new(AtomicBool::new(false));
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::clone(&mel_called),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };
    let mut nan_samples = default_prepared_audio().samples_f32.to_vec();
    nan_samples[5] = f32::NAN;
    let nan_audio = GgmlAsrPreparedAudioView::mono_16khz(nan_samples);

    let error = execute_whisper_ggml_non_streaming_cpu(
        &builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID),
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &nan_audio,
        &mel_provider,
        &prelude_runner,
        Arc::new(graph_runner),
    )
    .expect_err("non-finite audio must fail before encoder execution");
    assert!(
        matches!(
            error,
            WhisperGgmlExecutorError::MelFeatureInputPreparationFailed { .. }
                | WhisperGgmlExecutorError::TokenizerMissing { .. }
                | WhisperGgmlExecutorError::DecoderWeightsMissing { .. }
                | WhisperGgmlExecutorError::DecoderGraphExecutionFailed { .. }
        ),
        "unexpected fail-closed boundary error: {error}"
    );
    if matches!(
        error,
        WhisperGgmlExecutorError::MelFeatureInputPreparationFailed { .. }
    ) {
        let message = error.to_string();
        assert!(
            message.contains("samples_f32 contains non-finite values"),
            "unexpected error: {message}"
        );
        assert_eq!(
            classify_whisper_execution_failure_stage(&message),
            WhisperExecutionFailureStage::MelFeature
        );
        assert!(mel_called.load(Ordering::SeqCst), "mel seam must run");
        assert!(
            !prelude_called.load(Ordering::SeqCst),
            "encoder prelude must not run for non-finite audio"
        );
        assert!(
            !graph_called.load(Ordering::SeqCst),
            "encoder graph must not run for non-finite audio"
        );
    }
}

#[test]
fn unsupported_primitive_fixture_fails_closed_with_real_prelude_runner() {
    let temp = tempfile::tempdir().expect("tempdir");
    let runtime_path = temp.path().join("whisper-prelude-capacity.gguf");
    let spec =
        TinyGgufFixtureSpec::whisper_oasr_v1_encoder_graph_unsupported_primitive("whisper-fixture");
    write_tiny_gguf_runtime_source(&runtime_path, &spec).expect("write gguf fixture");
    let runtime_source =
        validate_ggml_runtime_source_path(&runtime_path).expect("validate runtime source");
    let metadata =
        read_gguf_metadata_from_runtime_source(&runtime_source).expect("read gguf metadata");
    let adapter = builtin_adapter_descriptor(crate::arch::WHISPER_GGML_ARCHITECTURE_ID);
    let runner = WhisperCpuEncoderPreludeComputeRunnerV0;
    let graph_runner = WhisperCpuEncoderGraphComputeRunnerV0;
    let mel_provider = TestMelFeatureInputProvider {
        called: Arc::new(AtomicBool::new(false)),
        outcome: TestMelFeatureInputProviderOutcome::RealFrontend,
    };

    let error = execute_whisper_ggml_non_streaming_cpu(
        &adapter,
        &runtime_source,
        &metadata,
        &load_whisper_tensor_index(&runtime_source).expect("load tensor index"),
        &default_prepared_audio(),
        &mel_provider,
        &runner,
        Arc::new(graph_runner),
    )
    .expect_err("fixture should force unsupported prelude primitive");

    assert!(
        matches!(
            error,
            WhisperGgmlExecutorError::EncoderPreludePrimitiveUnsupported { .. }
                | WhisperGgmlExecutorError::TokenizerMissing { .. }
                | WhisperGgmlExecutorError::DecoderWeightsMissing { .. }
                | WhisperGgmlExecutorError::DecoderGraphExecutionFailed { .. }
        ),
        "unexpected fail-closed boundary error: {error}"
    );
    if matches!(
        error,
        WhisperGgmlExecutorError::EncoderPreludePrimitiveUnsupported { .. }
    ) {
        let message = error.to_string();
        assert_eq!(
            classify_whisper_execution_failure_stage(&message),
            WhisperExecutionFailureStage::EncoderPrelude
        );
        assert!(
            message.contains("encoder.positional_embedding.slice"),
            "unexpected error: {message}"
        );
    }
}

#[test]
fn decode_generated_token_step_cap_is_bounded() {
    let cap =
        decode_generated_token_step_cap(448, 4).expect("cap should be derived from ctx budget");
    assert_eq!(cap, WHISPER_DEFAULT_DECODE_MAX_GENERATED_TOKENS_CAP);

    let cap = decode_generated_token_step_cap(64, 4).expect("cap should respect tiny budget");
    assert_eq!(cap, 60);
}

#[test]
fn decode_generated_token_step_cap_fails_when_prompt_exhausts_context() {
    let error = decode_generated_token_step_cap(8, 8).expect_err("zero budget should fail");
    assert!(matches!(
        error,
        WhisperGgmlExecutorError::DecoderGraphUnsupported { .. }
    ));
}

#[test]
fn build_whisper_initial_prompt_tokens_appends_encoded_prompt_text() {
    let (execution, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let request_options = GgmlAsrExecutionOptions::from_transcription_request(
        None,
        Some(" hello world ".to_string()),
        None,
    );
    let decoder_start_token_id = tokenizer
        .start_of_transcript_token_id()
        .unwrap_or(execution.decoder_start_token_id);
    let prefix = tokenizer
        .decoder_prefix(
            decoder_start_token_id,
            &WhisperPrefixSpec::transcribe(false),
        )
        .expect("default prefix");
    let encoded_prompt = tokenizer
        .encode_prompt_text("hello world")
        .expect("encode prompt");

    let initial_prompt_tokens =
        build_whisper_initial_prompt_tokens(&execution, &tokenizer, &request_options, None)
            .expect("build initial prompt");

    assert_eq!(&initial_prompt_tokens[..prefix.len()], prefix.as_slice());
    assert_eq!(
        &initial_prompt_tokens[prefix.len()..],
        encoded_prompt.as_slice()
    );
}

#[test]
fn build_whisper_initial_prompt_tokens_truncates_prompt_to_context_tail() {
    let (execution, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let repeated_prompt = std::iter::repeat_n(" hello world", 128).collect::<String>();
    let request_options = GgmlAsrExecutionOptions::from_transcription_request(
        None,
        Some(repeated_prompt.clone()),
        None,
    );
    let decoder_start_token_id = tokenizer
        .start_of_transcript_token_id()
        .unwrap_or(execution.decoder_start_token_id);
    let prefix = tokenizer
        .decoder_prefix(
            decoder_start_token_id,
            &WhisperPrefixSpec::transcribe(false),
        )
        .expect("default prefix");
    let encoded_prompt = tokenizer
        .encode_prompt_text("hello world hello world hello world")
        .expect("sanity encode prompt");
    assert!(
        !encoded_prompt.is_empty(),
        "fixture prompt tokens must be non-empty"
    );

    let initial_prompt_tokens =
        build_whisper_initial_prompt_tokens(&execution, &tokenizer, &request_options, None)
            .expect("build initial prompt");

    let max_prompt_tokens = execution
        .max_target_positions
        .saturating_sub(prefix.len())
        .saturating_sub(1);
    assert_eq!(
        initial_prompt_tokens.len(),
        prefix.len() + max_prompt_tokens
    );
    let full_prompt_tokens = tokenizer
        .encode_prompt_text(repeated_prompt.trim())
        .expect("encode full repeated prompt");
    assert!(full_prompt_tokens.len() > max_prompt_tokens);
    assert_eq!(
        &initial_prompt_tokens[prefix.len()..],
        &full_prompt_tokens[full_prompt_tokens.len() - max_prompt_tokens..]
    );
}

#[test]
fn build_whisper_initial_prompt_tokens_caps_longform_prompt_tail() {
    let (execution, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let repeated_prompt = std::iter::repeat_n(" hello world", 128).collect::<String>();
    let request_options = GgmlAsrExecutionOptions::from_transcription_request(
        None,
        Some(repeated_prompt.clone()),
        Some(crate::LongFormOptions::default()),
    );
    let decoder_start_token_id = tokenizer
        .start_of_transcript_token_id()
        .unwrap_or(execution.decoder_start_token_id);
    let prefix = tokenizer
        .decoder_prefix(
            decoder_start_token_id,
            &WhisperPrefixSpec::transcribe(false),
        )
        .expect("default prefix");
    let prev_token_id = tokenizer
        .token_id_by_content("<|startofprev|>")
        .expect("fixture prev token");
    let full_prompt_tokens = tokenizer
        .encode_prompt_text(repeated_prompt.trim())
        .expect("encode full repeated prompt");

    let initial_prompt_tokens =
        build_whisper_initial_prompt_tokens(&execution, &tokenizer, &request_options, None)
            .expect("build initial prompt");
    let expected_tail = execution
        .max_target_positions
        .saturating_sub(prefix.len())
        .saturating_sub(1)
        .saturating_sub(1)
        .min(WHISPER_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT);

    assert_eq!(
        initial_prompt_tokens.len(),
        prefix.len() + expected_tail + 1
    );
    assert_eq!(initial_prompt_tokens[0], prev_token_id);
    assert_eq!(
        &initial_prompt_tokens[1..1 + expected_tail],
        &full_prompt_tokens[full_prompt_tokens.len() - expected_tail..]
    );
    assert_eq!(
        &initial_prompt_tokens[1 + expected_tail..],
        prefix.as_slice()
    );
}

#[test]
fn build_whisper_initial_prompt_tokens_prefers_direct_prompt_token_ids() {
    let (execution, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let direct_prompt_tokens = vec![9, 10, 11, 12];
    let request_options = GgmlAsrExecutionOptions {
        diarization_only: false,
        prompt: Some("hello world".to_string()),
        prompt_token_ids: Some(direct_prompt_tokens.clone()),
        longform: Some(crate::LongFormOptions::default()),
        ..GgmlAsrExecutionOptions::default()
    };
    let decoder_start_token_id = tokenizer
        .start_of_transcript_token_id()
        .unwrap_or(execution.decoder_start_token_id);
    let prefix = tokenizer
        .decoder_prefix(
            decoder_start_token_id,
            &WhisperPrefixSpec::transcribe(false),
        )
        .expect("default prefix");
    let prev_token_id = tokenizer
        .token_id_by_content("<|startofprev|>")
        .expect("fixture prev token");

    let initial_prompt_tokens =
        build_whisper_initial_prompt_tokens(&execution, &tokenizer, &request_options, None)
            .expect("build initial prompt");

    assert_eq!(initial_prompt_tokens[0], prev_token_id);
    assert_eq!(
        &initial_prompt_tokens[1..1 + direct_prompt_tokens.len()],
        direct_prompt_tokens.as_slice()
    );
    assert_eq!(
        &initial_prompt_tokens[1 + direct_prompt_tokens.len()..],
        prefix.as_slice()
    );
}

#[test]
fn diarization_forced_word_anchors_keep_whisper_decode_path_identical() {
    // F1 regression: word timestamps forced solely for diarization must not
    // switch the whisper decode path (cross flash attention off +
    // cross-attention collection on), because that perturbs the transcript via
    // FP accumulation differences between diarize on/off.
    let plain = GgmlAsrExecutionOptions::default();
    let diarize_forced = GgmlAsrExecutionOptions {
        word_timestamps: true,
        word_timestamps_forced_for_diarization: true,
        ..GgmlAsrExecutionOptions::default()
    };
    let user_requested = GgmlAsrExecutionOptions {
        word_timestamps: true,
        ..GgmlAsrExecutionOptions::default()
    };

    assert_eq!(
        whisper_word_timestamp_mode(&plain),
        WhisperWordTimestampMode::Off
    );
    assert_eq!(
        whisper_word_timestamp_mode(&diarize_forced),
        WhisperWordTimestampMode::PostHocAnchors
    );
    assert_eq!(
        whisper_word_timestamp_mode(&user_requested),
        WhisperWordTimestampMode::CrossAttention
    );

    for cross_flash_enabled in [false, true] {
        // Diarize-forced anchors: decoder flags byte-identical to a plain run.
        assert_eq!(
            whisper_decoder_cross_attention_flags(cross_flash_enabled, &diarize_forced),
            whisper_decoder_cross_attention_flags(cross_flash_enabled, &plain),
            "diarize-forced word anchors must not alter the decode path (cross_flash_enabled={cross_flash_enabled})"
        );
        // User-requested word timestamps keep the higher-fidelity
        // cross-attention behavior: collection on, cross flash attention off.
        assert_eq!(
            whisper_decoder_cross_attention_flags(cross_flash_enabled, &user_requested),
            (false, true)
        );
    }
}

#[test]
fn build_whisper_carry_prompt_token_ids_keeps_last_longform_tail() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let request_options = GgmlAsrExecutionOptions {
        rumble: Default::default(),
        language: None,
        task: crate::TranscriptionTask::Transcribe,
        prompt: None,
        prompt_token_ids: Some(vec![1; 40]),
        phrase_bias: None,
        inference_threads: None,
        word_timestamps: false,
        word_timestamps_forced_for_diarization: false,
        in_decoder_speakers: false,
        speaker_timeline_requested: false,
        diarization_only: false,
        longform: Some(crate::LongFormOptions::default()),
        longform_chunk_count_hint: None,
        concurrent_slice_width: 0,
        auto_prefer_cpu_decoder_for_multichunk_metal: false,
        serve_batch: crate::models::serve_batch_env::ServeBatchPolicy::serial(),
        runtime_build_identity: None,
        adapter_path: None,
    };

    // Seed and generated use ids below the first timestamp id so they are
    // treated as plain words, isolating the tail-trim from the timestamp
    // strip. The generated tail alternates so it is not loop-dominant (a
    // flat run would be refused by the carry loop-dominance gate) -- it does
    // still read as a repeated cycle, which the carry strip then collapses, so
    // this row pins the tail limit against a stripped source.
    assert!(2 < first_timestamp);
    let generated = vec![2, 3, 2, 3, 2, 3, 2, 3, 2, 3];
    let carry_prompt_token_ids =
        build_whisper_carry_prompt_token_ids(&tokenizer, &request_options, &generated, None)
            .expect("carry prompt tokens")
            .expect("carry prompt token ids");

    assert_eq!(
        carry_prompt_token_ids.len(),
        WHISPER_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT
    );
    // The trailing-cycle strip runs on the joined seed ++ generated stream
    // before the tail limit is applied, so the five `[2, 3]` copies collapse to
    // one and the 32-token tail is 30 ones plus that single cycle.
    let mut expected = vec![1; 30];
    expected.extend_from_slice(&[2, 3]);
    assert_eq!(carry_prompt_token_ids.as_slice(), &expected);
}

#[test]
fn build_whisper_carry_prompt_token_ids_strips_prior_slice_timestamps() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let request_options = GgmlAsrExecutionOptions {
        prompt_token_ids: Some(vec![6, 6]),
        longform: Some(crate::LongFormOptions::default()),
        ..GgmlAsrExecutionOptions::default()
    };

    // A prior slice's decode interleaves word tokens (id 1) with its per-step
    // timestamp markers (at/above the first timestamp id). Only the words may
    // reach the next slice's carry; the prior slice's wall-clock offsets must
    // not leak across the boundary.
    let generated = vec![1, first_timestamp + 50, 6, first_timestamp + 120, 1];

    let carry =
        build_whisper_carry_prompt_token_ids(&tokenizer, &request_options, &generated, None)
            .expect("carry prompt tokens")
            .expect("carry prompt token ids");

    assert!(
        carry.iter().all(|id| *id < first_timestamp),
        "no per-step timestamp may be carried: {carry:?}"
    );
    // seed [6;2] ++ stripped generated [1,6,1]
    assert_eq!(carry.as_slice(), &[6, 6, 1, 6, 1]);
}

#[test]
fn build_whisper_carry_prompt_token_ids_empty_when_generated_is_all_timestamps() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let request_options = GgmlAsrExecutionOptions {
        prompt_token_ids: None,
        longform: Some(crate::LongFormOptions::default()),
        ..GgmlAsrExecutionOptions::default()
    };

    // A slice that emitted only timestamps (near-silence) leaves nothing to
    // carry; the caller then holds the previous context rather than a
    // timestamp-only seed.
    let generated = vec![first_timestamp, first_timestamp + 40];
    assert_eq!(
        build_whisper_carry_prompt_token_ids(&tokenizer, &request_options, &generated, None)
            .expect("valid"),
        None
    );
}

#[test]
fn build_whisper_carry_prompt_token_ids_refuses_a_loop_dominated_winner() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let request_options = GgmlAsrExecutionOptions {
        prompt_token_ids: Some(vec![1, 2]),
        longform: Some(crate::LongFormOptions::default()),
        ..GgmlAsrExecutionOptions::default()
    };

    // A winner that recited one short phrase over a groove: the cycle is
    // separated by per-step timestamps (so the in-decode guard, which reads
    // the raw token stream, may miss it) and the decode stopped mid-cycle.
    // Carrying it forward re-primes the next slice onto the same attractor,
    // so the carry must be refused and the previous context kept.
    let cycle = [3, 4, 5, 6];
    let mut generated = Vec::new();
    for _ in 0..3 {
        generated.extend_from_slice(&cycle);
        generated.push(first_timestamp + 50);
    }
    generated.extend_from_slice(&cycle[..2]);
    assert_eq!(
        build_whisper_carry_prompt_token_ids(&tokenizer, &request_options, &generated, None)
            .expect("valid"),
        None,
        "a loop-dominant winner must not be carried"
    );

    // The same phrase decoded only once (genuine speech) still carries.
    let generated = vec![3, first_timestamp + 50, 4, 5, 6];
    assert!(
        build_whisper_carry_prompt_token_ids(&tokenizer, &request_options, &generated, None)
            .expect("valid")
            .is_some()
    );
}

#[test]
fn build_whisper_carry_prompt_token_ids_strips_a_guard_trip_cycle() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let request_options = GgmlAsrExecutionOptions {
        prompt_token_ids: Some(vec![1, 2]),
        longform: Some(crate::LongFormOptions::default()),
        ..GgmlAsrExecutionOptions::default()
    };

    // A guard-cut stream: genuine speech, then the single kept occurrence of
    // the loop the driver truncated (keep_len = prefix + one cycle). After
    // the truncate the cycle is not detectable as a repeat - only the trip's
    // own ngram_len identifies it - so the carry must strip that many raw
    // tokens off the tail. The raw cycle carries an interleaved per-step
    // timestamp (5 raw tokens for 4 words), so the strip drops the cycle's
    // words plus one neighbouring content token: the loop's tokens must never
    // reach the next slice's prompt.
    let cycle_words = [3, 4, 5, 6];
    let generated = [
        9,
        8,
        7,
        first_timestamp + 50,
        9,
        8,
        7,
        first_timestamp + 120,
        cycle_words[0],
        cycle_words[1],
        first_timestamp + 200,
        cycle_words[2],
        cycle_words[3],
    ];
    let carry = build_whisper_carry_prompt_token_ids(
        &tokenizer,
        &request_options,
        &generated,
        Some(5), // raw cycle length: two words + timestamp + two words
    )
    .expect("valid")
    .expect("the genuine prefix still carries");

    // seed [1, 2] ++ stripped generated with the last 5 stripped tokens
    // removed: cycle words gone, no loop token left in the prompt tail.
    assert_eq!(carry.as_slice(), &[1, 2, 9, 8, 7, 9, 8]);
    assert!(
        !carry.iter().any(|id| cycle_words.contains(id)),
        "no loop token may be carried: {carry:?}"
    );

    // A guard-cut stream that kept only the loop (pure attractor) carries
    // nothing: the caller holds the previous slice's carry.
    assert_eq!(
        build_whisper_carry_prompt_token_ids(
            &tokenizer,
            &request_options,
            &[3, first_timestamp + 200, 4, 5],
            Some(4)
        )
        .expect("valid"),
        None
    );
}

fn asterisk_span_tokenizer_fixture() -> WhisperTokenizer {
    // Text ids 0..10 ("h","e","l","o","w","r","s","i","g","*" and newline);
    // 11..13 are the standalone period-run tokens (".", "..", "...") GPT-2's
    // BPE emits for a final full stop and ellipsis runs; 14 is EOT and
    // 15..18 the usual controls, so the first timestamp id (notimestamps + 1
    // = 18) sits on the <|startofprev|> special, the same harmless overlap
    // as the main fixture.
    let mut values = std::collections::BTreeMap::new();
    values.insert(
        TOKENIZER_GGML_MODEL_KEY.to_string(),
        GgufMetadataValue::String(TOKENIZER_GGML_MODEL_VALUE_GPT2.to_string()),
    );
    values.insert(
        TOKENIZER_GGML_TOKENS_KEY.to_string(),
        GgufMetadataValue::StringArray(vec![
            "h".to_string(),
            "e".to_string(),
            "l".to_string(),
            "o".to_string(),
            "w".to_string(),
            "r".to_string(),
            "s".to_string(),
            "i".to_string(),
            "g".to_string(),
            "*".to_string(),
            "\u{010A}".to_string(),
            ".".to_string(),
            "..".to_string(),
            "...".to_string(),
            "<|endoftext|>".to_string(),
            "<|startoftranscript|>".to_string(),
            "<|transcribe|>".to_string(),
            "<|notimestamps|>".to_string(),
            "<|startofprev|>".to_string(),
        ]),
    );
    values.insert(
        TOKENIZER_GGML_MERGES_KEY.to_string(),
        GgufMetadataValue::StringArray(vec!["x y".to_string()]),
    );
    values.insert(
        TOKENIZER_GGML_SPECIAL_TOKEN_IDS_KEY.to_string(),
        GgufMetadataValue::U32Array(vec![14, 15, 16, 17, 18]),
    );
    values.insert(
        TOKENIZER_GGML_SOT_TOKEN_ID_KEY.to_string(),
        GgufMetadataValue::U32(15),
    );
    values.insert(
        TOKENIZER_GGML_EOT_TOKEN_ID_KEY.to_string(),
        GgufMetadataValue::U32(14),
    );
    values.insert(
        TOKENIZER_GGML_TRANSCRIBE_TOKEN_ID_KEY.to_string(),
        GgufMetadataValue::U32(16),
    );
    values.insert(
        TOKENIZER_GGML_NO_TIMESTAMPS_TOKEN_ID_KEY.to_string(),
        GgufMetadataValue::U32(17),
    );
    let metadata = GgufMetadata::from_values_for_test(values);
    WhisperTokenizer::from_gguf_metadata(&metadata).expect("load asterisk fixture tokenizer")
}

#[test]
fn strip_whisper_asterisk_annotation_tokens_drops_asterisk_spans_only() {
    let tokenizer = asterisk_span_tokenizer_fixture();
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");

    // "helo *sig* rleh": the paired span (asterisks included) is dropped, the
    // surrounding words keep their order.
    let stripped = strip_whisper_asterisk_annotation_tokens(
        &tokenizer,
        &[0, 1, 2, 3, 9, 6, 7, 8, 9, 5, 2, 1, 0],
    )
    .expect("strip");
    assert_eq!(stripped, vec![0, 1, 2, 3, 5, 2, 1, 0]);

    // A per-step timestamp inside the span decodes to nothing and stays put
    // (transparent); the span's words still go away.
    let stripped = strip_whisper_asterisk_annotation_tokens(
        &tokenizer,
        &[0, 9, 6, first_timestamp + 50, 7, 8, 9, 1],
    )
    .expect("strip");
    assert_eq!(stripped, vec![0, first_timestamp + 50, 1]);

    // An unclosed opening asterisk (a decode cut mid-annotation) drops the
    // star and everything after it, so no dangling `*` reaches the next
    // slice's prompt.
    let stripped =
        strip_whisper_asterisk_annotation_tokens(&tokenizer, &[0, 1, 9, 6, 7]).expect("strip");
    assert_eq!(stripped, vec![0, 1]);

    // No asterisks in: byte-identical passthrough.
    let stripped =
        strip_whisper_asterisk_annotation_tokens(&tokenizer, &[0, 1, 2, 3]).expect("strip");
    assert_eq!(stripped, vec![0, 1, 2, 3]);

    // Every id in an asterisk span: nothing survives.
    let stripped =
        strip_whisper_asterisk_annotation_tokens(&tokenizer, &[9, 6, 7, 8, 9]).expect("strip");
    assert!(stripped.is_empty());
}

#[test]
fn build_whisper_carry_prompt_token_ids_strips_asterisk_annotations() {
    let tokenizer = asterisk_span_tokenizer_fixture();
    let request_options = GgmlAsrExecutionOptions {
        prompt_token_ids: Some(vec![0, 1]),
        longform: Some(crate::LongFormOptions::default()),
        ..GgmlAsrExecutionOptions::default()
    };

    // seed [h, e] ++ "l o *sig* r" -> the next prompt primes on the words
    // only; the annotation habit is not carried forward.
    let generated = vec![2, 3, 9, 6, 7, 8, 9, 5];
    let carry =
        build_whisper_carry_prompt_token_ids(&tokenizer, &request_options, &generated, None)
            .expect("valid")
            .expect("carry token ids");
    assert_eq!(carry, vec![0, 1, 2, 3, 5]);

    // A winner holding only annotations (a silence slice the model
    // "commented") carries nothing: the caller keeps the previous carry,
    // even when a seed exists.
    assert_eq!(
        build_whisper_carry_prompt_token_ids(
            &tokenizer,
            &request_options,
            &[9, 6, 7, 8, 9, 9, 6, 7, 8, 9],
            None
        )
        .expect("valid"),
        None
    );
}

#[test]
fn strip_whisper_ellipsis_tokens_drops_standalone_period_runs() {
    let tokenizer = asterisk_span_tokenizer_fixture();

    // "h e l o ... w .": the standalone ellipsis runs (".." and "...") go,
    // the single sentence-final full stop (".") stays, words keep order.
    let stripped =
        strip_whisper_ellipsis_tokens(&tokenizer, &[0, 1, 2, 3, 13, 4, 11]).expect("strip");
    assert_eq!(stripped, vec![0, 1, 2, 3, 4, 11]);

    // Two-dot runs are the same filler token family as the three-dot one.
    let stripped = strip_whisper_ellipsis_tokens(&tokenizer, &[12, 13]).expect("strip");
    assert!(stripped.is_empty(), "every standalone period run is filler");

    // Tokens with no periods decode to themselves: byte-identical
    // passthrough.
    let stripped = strip_whisper_ellipsis_tokens(&tokenizer, &[0, 1, 2, 3]).expect("strip");
    assert_eq!(stripped, vec![0, 1, 2, 3]);
}

#[test]
fn build_whisper_carry_prompt_token_ids_strips_ellipsis_filler() {
    let tokenizer = asterisk_span_tokenizer_fixture();
    let request_options = GgmlAsrExecutionOptions {
        prompt_token_ids: Some(vec![0, 1]),
        longform: Some(crate::LongFormOptions::default()),
        ..GgmlAsrExecutionOptions::default()
    };

    // seed [h, e] ++ "w r ... s i ..." -> the next prompt primes on the
    // words only; the ellipsis habit is not carried forward.
    let generated = vec![4, 5, 13, 6, 7, 13];
    let carry =
        build_whisper_carry_prompt_token_ids(&tokenizer, &request_options, &generated, None)
            .expect("valid")
            .expect("carry token ids");
    assert_eq!(carry, vec![0, 1, 4, 5, 6, 7]);

    // A winner holding only ellipsis (a pause the model "hummed" through)
    // carries nothing: the caller keeps the previous carry, even when a
    // seed exists.
    assert_eq!(
        build_whisper_carry_prompt_token_ids(&tokenizer, &request_options, &[13, 13, 12, 13], None)
            .expect("valid"),
        None
    );
}

#[test]
fn whisper_prompt_bounds_separate_current_prompt_from_future_carry() {
    let (execution, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let request_options = GgmlAsrExecutionOptions {
        prompt_token_ids: Some(vec![1, 2, 3, 4]),
        longform: Some(crate::LongFormOptions::default()),
        ..GgmlAsrExecutionOptions::default()
    };
    let exact_only = super::super::prompt::whisper_prompt_position_bounds(
        &execution,
        &tokenizer,
        &request_options,
        0,
    )
    .expect("exact prompt bound");
    assert_eq!(exact_only.logical, exact_only.stable);

    let with_carry = super::super::prompt::whisper_prompt_position_bounds(
        &execution,
        &tokenizer,
        &request_options,
        WHISPER_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT,
    )
    .expect("stable carry bound");
    assert_eq!(with_carry.logical, exact_only.logical);
    assert!(with_carry.stable > with_carry.logical);
}

#[test]
fn whisper_prompt_bounds_respect_mode_and_carry_as_independent_switches() {
    let (execution, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let fixed_without_carry = GgmlAsrExecutionOptions {
        prompt_token_ids: Some(vec![1, 2, 3, 4]),
        longform: Some(crate::LongFormOptions {
            mode: crate::LongFormMode::Fixed,
            carry_prompt_across_slices: false,
            ..crate::LongFormOptions::default()
        }),
        ..GgmlAsrExecutionOptions::default()
    };
    let fixed = super::super::prompt::whisper_prompt_position_bounds(
        &execution,
        &tokenizer,
        &fixed_without_carry,
        WHISPER_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT,
    )
    .expect("fixed prompt bound");
    assert_eq!(fixed.stable, fixed.logical);

    let disabled = GgmlAsrExecutionOptions {
        longform: Some(crate::LongFormOptions {
            mode: crate::LongFormMode::Off,
            ..crate::LongFormOptions::default()
        }),
        ..fixed_without_carry
    };
    let off = super::super::prompt::whisper_prompt_position_bounds(
        &execution,
        &tokenizer,
        &disabled,
        WHISPER_LONGFORM_PROMPT_TOKEN_TAIL_LIMIT,
    )
    .expect("disabled prompt bound");
    assert_eq!(off.stable, off.logical);
    assert_eq!(
        fixed.logical,
        off.logical + 1,
        "only active long-form adds <|startofprev|>"
    );
}

#[test]
fn whisper_carry_producer_honors_the_effective_carry_switch() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let request_options = GgmlAsrExecutionOptions {
        longform: Some(crate::LongFormOptions {
            carry_prompt_across_slices: false,
            ..crate::LongFormOptions::default()
        }),
        ..GgmlAsrExecutionOptions::default()
    };
    assert_eq!(
        build_whisper_carry_prompt_token_ids(&tokenizer, &request_options, &[1, 2, 3], None)
            .expect("disabled carry is valid"),
        None
    );
}

#[test]
fn whisper_serve_batch_requires_planner_reusable_graph() {
    let request_options = GgmlAsrExecutionOptions {
        longform: Some(crate::LongFormOptions::default()),
        ..GgmlAsrExecutionOptions::default()
    };

    assert!(!whisper_can_use_serve_batch(
        crate::ggml_runtime::GgmlDecodeReuseMode::FreshGraph,
        &request_options,
        GgmlCpuGraphBackend::Gpu
    ));
    assert!(whisper_can_use_serve_batch(
        crate::ggml_runtime::GgmlDecodeReuseMode::ReusableGraph,
        &request_options,
        GgmlCpuGraphBackend::Gpu
    ));
}

#[test]
fn whisper_serve_batch_rejects_unproven_reuse() {
    let request_options = GgmlAsrExecutionOptions::default();
    assert!(!whisper_can_use_serve_batch(
        crate::ggml_runtime::GgmlDecodeReuseMode::FreshGraph,
        &request_options,
        GgmlCpuGraphBackend::Gpu
    ));
}

#[test]
fn metal_batch_preserves_language_probe_and_requested_alignment() {
    let may_batch = |options: &GgmlAsrExecutionOptions| {
        whisper_can_use_serve_batch(
            GgmlDecodeReuseMode::ReusableGraph,
            options,
            GgmlCpuGraphBackend::Metal,
        )
    };
    let mut options = GgmlAsrExecutionOptions::default();
    assert!(!may_batch(&options));
    options.language = Some(" ".into());
    assert!(!may_batch(&options));
    options.language = Some("en".into());
    assert!(may_batch(&options));
    options.word_timestamps = true;
    assert!(!may_batch(&options));
    options.word_timestamps_forced_for_diarization = true;
    assert!(may_batch(&options));
}

#[test]
fn decoder_quantized_tensor_is_indexed_in_quantized_source_map() {
    let mut tensors_f32_by_name = HashMap::new();
    let mut tensors_f16_bits_by_name = HashMap::new();
    let mut tensors_quantized_by_name = HashMap::new();
    insert_decoder_tensor_owned(
        &mut tensors_f32_by_name,
        &mut tensors_f16_bits_by_name,
        &mut tensors_quantized_by_name,
        WhisperMaterializedTensor {
            slot: WhisperGgufTensorSlot::DecoderLayerSelfAttnQWeight { layer_idx: 0 },
            tensor_name: "model.decoder.layers.0.self_attn.q_proj.weight".to_string(),
            source_ggml_type: 8,
            source_dims: vec![2, 2],
            dims: vec![2, 2],
            num_elements: 4,
            payload: WhisperMaterializedTensorPayload::Quantized {
                ggml_type: 8,
                bytes: vec![1, 2, 3, 4].into(),
            },
        },
    )
    .expect("quantized decoder tensor should be indexed");
    assert!(tensors_f32_by_name.is_empty());
    assert!(tensors_f16_bits_by_name.is_empty());
    let (ggml_type, bytes) = tensors_quantized_by_name
        .get("model.decoder.layers.0.self_attn.q_proj.weight")
        .expect("quantized map must include tensor");
    assert_eq!(*ggml_type, 8);
    assert_eq!(&bytes[..], &[1, 2, 3, 4]);
}

#[test]
fn decoder_quantized_tensor_with_empty_bytes_fails_closed() {
    let mut tensors_f32_by_name = HashMap::new();
    let mut tensors_f16_bits_by_name = HashMap::new();
    let mut tensors_quantized_by_name = HashMap::new();
    let error = insert_decoder_tensor_owned(
        &mut tensors_f32_by_name,
        &mut tensors_f16_bits_by_name,
        &mut tensors_quantized_by_name,
        WhisperMaterializedTensor {
            slot: WhisperGgufTensorSlot::DecoderLayerSelfAttnQWeight { layer_idx: 0 },
            tensor_name: "model.decoder.layers.0.self_attn.q_proj.weight".to_string(),
            source_ggml_type: 8,
            source_dims: vec![2, 2],
            dims: vec![2, 2],
            num_elements: 4,
            payload: WhisperMaterializedTensorPayload::Quantized {
                ggml_type: 8,
                bytes: Vec::new().into(),
            },
        },
    )
    .expect_err("empty quantized bytes must fail closed");
    assert!(matches!(
        error,
        WhisperGgmlExecutorError::DecoderWeightsMissing { .. }
    ));
    assert!(
        error
            .to_string()
            .contains("materialized quantized type 8 with empty bytes"),
        "unexpected error: {error}"
    );
}

#[test]
fn encoder_graph_upload_bytes_after_prepare_outputs_remains_supported() {
    const TEST_GGML_TYPE_F16: i32 = 1;
    let mut runner =
        GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default()).expect("runner");
    let mut graph = runner.start_graph();
    let output = graph.new_tensor_1d_f32(1, "output").expect("output tensor");
    let quantized_weight = graph
        .new_tensor_2d_typed(32, 1, TEST_GGML_TYPE_F16, "quantized_weight")
        .expect("quantized tensor");
    graph.set_input(output).expect("output input");
    graph.set_input(quantized_weight).expect("quantized input");
    graph.set_output(output).expect("set output");
    graph
        .prepare_outputs_for_upload(&[output])
        .expect("prepare outputs");

    let uploads = vec![
        WhisperEncoderGraphUpload::f32_owned(output, vec![0.0], "output"),
        WhisperEncoderGraphUpload::bytes(
            quantized_weight,
            vec![0_u8; 32 * std::mem::size_of::<u16>()].into(),
            "quantized_weight",
        ),
    ];
    upload_encoder_graph_inputs(&mut graph, uploads).expect("upload bytes payload");

    let out = graph.compute_output_f32(output, 1).expect("compute output");
    assert_eq!(out, vec![0.0]);
}

fn tail_repeat_is_timestamp(tokenizer: &WhisperTokenizer) -> impl Fn(u32) -> bool {
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    move |token_id: u32| token_id >= first_timestamp
}

/// A long clause emitted verbatim twice within the final text run (a 2x
/// repeat of a block at least the min block long) is the no-speech
/// hallucination the pass targets: the range to remove is exactly the second
/// copy, leaving the first copy and the trailing timestamp.
#[test]
fn tail_repeat_range_collapses_a_within_run_verbatim_twice_repeat() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let is_timestamp = tail_repeat_is_timestamp(&tokenizer);
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    // [ts_start] [a b c d e f] [a b c d e f] [ts_end]; single run of 12.
    let tokens = vec![
        first_timestamp,
        1,
        2,
        3,
        4,
        5,
        6,
        1,
        2,
        3,
        4,
        5,
        6,
        first_timestamp + 1,
    ];
    let removal = whisper_repeated_block_removal(&tokens, &is_timestamp).expect("a repeat");
    // The repeated unit is 6; drop the trailing copy -> indices 7..13.
    assert_eq!(removal.removed_range, (7, 13));
    assert_eq!(&tokens[..7], &[first_timestamp, 1, 2, 3, 4, 5, 6]);
}

/// A long clause emitted verbatim twice as two adjacent text runs (each a
/// single `<|start|> text <|end|>` segment separated by a mid-segment
/// timestamp) is the other no-speech hallucination shape: the range to remove
/// is exactly the second run, leaving the first run and its bracketing
/// timestamps.
#[test]
fn tail_repeat_range_collapses_two_verbatim_siblings_to_one_copy() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let is_timestamp = tail_repeat_is_timestamp(&tokenizer);
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    // [ts] [a b c d e f] [ts_mid] [a b c d e f] [ts_end]; two runs of 6.
    let tokens = vec![
        first_timestamp,
        1,
        2,
        3,
        4,
        5,
        6,
        first_timestamp + 8,
        1,
        2,
        3,
        4,
        5,
        6,
        first_timestamp + 24,
    ];
    let removal = whisper_repeated_block_removal(&tokens, &is_timestamp).expect("a repeat");
    // Drop the second run: [lo_last, hi_last + 1) -> indices 8..14.
    assert_eq!(removal.removed_range, (8, 14));
    assert_eq!(
        &tokens[..removal.removed_range.0],
        &[first_timestamp, 1, 2, 3, 4, 5, 6, first_timestamp + 8]
    );
    assert_eq!(&tokens[removal.removed_range.1..], &[first_timestamp + 24]);
}

/// A clause a couple of tokens too short to be the no-speech shape (its
/// repeating unit is under the min block) is genuine backchannel and must not
/// collapse.
#[test]
fn tail_repeat_range_leaves_sub_min_block_repeats_alone() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let is_timestamp = tail_repeat_is_timestamp(&tokenizer);
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    // "hoo-ah hoo-ah": unit n=3 < 6 -> no collapse.
    let short = vec![first_timestamp, 1, 2, 3, 1, 2, 3, first_timestamp];
    assert!(whisper_repeated_block_removal(&short, &is_timestamp).is_none());
}

/// A sentence that merely rhymes with the next (shares the tail but not a
/// verbatim block) is not a hallucination and must survive.
#[test]
fn tail_repeat_range_leaves_non_verbatim_tails_alone() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let is_timestamp = tail_repeat_is_timestamp(&tokenizer);
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![
        first_timestamp,
        1,
        2,
        3,
        4,
        5,
        6,
        1,
        2,
        3,
        4,
        9,
        8,
        first_timestamp + 1,
    ];
    assert!(whisper_repeated_block_removal(&tokens, &is_timestamp).is_none());
}

/// A repeated long block in an earlier run is untouched; only the final run's
/// tail is eligible (a mid-clip repeat the prior slice already heard is real).
#[test]
fn tail_repeat_range_only_considers_the_final_text_run() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let is_timestamp = tail_repeat_is_timestamp(&tokenizer);
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    // run1 = [a x6 a x6] (its own repeat) then ts, then run2 = [a b c] (no tail repeat).
    let tokens = vec![
        first_timestamp,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        first_timestamp + 9,
        5,
        6,
        7,
        first_timestamp + 15,
    ];
    assert!(
        whisper_repeated_block_removal(&tokens, &is_timestamp).is_none(),
        "only the final run's tail may collapse"
    );
}
/// A tiny rms envelope whose first half is loud and second half silent,
/// 0.02 s/frame, 1500 frames (the encoder frame space). Used by the collapse
/// tests so the acoustic gate reads real levels.
fn tail_repeat_silence_second_half_rms() -> Vec<f32> {
    let mut rms = vec![0.05_f32; 1500];
    for (i, slot) in rms.iter_mut().enumerate() {
        if i < 50 {
            *slot = 0.2_f32;
        } else if i < 100 {
            *slot = 0.002_f32;
        }
    }
    rms
}

/// A tiny rms envelope that is loud throughout the bracket window (a genuine
/// repeated line has real speech in both copies), so the gate must refuse.
fn tail_repeat_loud_everywhere_rms() -> Vec<f32> {
    (0..1500)
        .map(|i| if i < 100 { 0.2_f32 } else { 0.05_f32 })
        .collect()
}

fn tail_repeat_alignments(tokens: &[u32]) -> Vec<WhisperGeneratedTokenAlignment> {
    tokens
        .iter()
        .map(|&token_id| WhisperGeneratedTokenAlignment {
            token_id,
            frame_probs: vec![0.5_f32],
        })
        .collect()
}

fn tail_repeat_decode(
    tokens: Vec<u32>,
    stop_reason: Seq2SeqGreedyDecodeStopReason,
) -> Seq2SeqGreedyDecodeResult {
    Seq2SeqGreedyDecodeResult {
        generated_probabilities: vec![0.9_f32; tokens.len()],
        generated_tokens: tokens,
        text: String::new(),
        stop_reason,
        guard_trip_ngram_len: None,
    }
}

/// No-speech shape: a long clause emitted verbatim twice within the final text
/// run, second copy over near-silence. The collapse splices the tokens, the
/// parallel probabilities, the cross-attention alignments, and re-derives the
/// (single-copy) text.
#[test]
fn collapse_repeated_tail_splices_tokens_probs_alignments_and_text() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    // [ts(0)] [a b c d e f] [a b c d e f] [ts(100)]; single run of 12, second
    // copy sits over silence.
    let tokens = vec![
        first_timestamp,
        1,
        2,
        3,
        4,
        5,
        6,
        1,
        2,
        3,
        4,
        5,
        6,
        first_timestamp + 100,
    ];
    let rms = tail_repeat_silence_second_half_rms();
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    let result =
        whisper_collapse_repeated_decode_tail(&tokenizer, &mut decode, &mut alignments, Some(&rms))
            .expect("collapse");
    assert!(result, "no-speech second copy must collapse");
    // The second copy (tokens 7..13) is gone; first copy + both ts remain.
    assert_eq!(
        decode.generated_tokens,
        vec![first_timestamp, 1, 2, 3, 4, 5, 6, first_timestamp + 100]
    );
    assert_eq!(decode.generated_probabilities.len(), 8);
    assert_eq!(alignments.len(), 8);
    assert_eq!(
        alignments.iter().map(|a| a.token_id).collect::<Vec<_>>(),
        decode.generated_tokens.as_slice()
    );
    // Text re-derived from the surviving text tokens (one copy), not doubled.
    let expected_text = tokenizer
        .decode_text_token_ids(&[1, 2, 3, 4, 5, 6])
        .expect("decode text");
    assert_eq!(decode.text, expected_text);
    assert!(
        !decode
            .text
            .contains(&format!("{expected_text}{expected_text}")),
        "text should not contain both copies: {:?}",
        decode.text
    );
}

/// Genuine repeated line: the same clause emitted twice but both copies sit
/// over real speech (equal level). The acoustic gate refuses, so the decode is
/// left byte-identical.
#[test]
fn collapse_repeated_tail_is_a_noop_when_both_copies_are_real_speech() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![
        first_timestamp,
        1,
        2,
        3,
        4,
        5,
        6,
        1,
        2,
        3,
        4,
        5,
        6,
        first_timestamp + 100,
    ];
    let rms = tail_repeat_loud_everywhere_rms();
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    let before = tokenizer.decode_text_token_ids(&tokens).expect("decode");
    decode.text = before.clone();
    let result =
        whisper_collapse_repeated_decode_tail(&tokenizer, &mut decode, &mut alignments, Some(&rms))
            .expect("no-op");
    assert!(!result, "a genuine repeat must not collapse");
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(decode.text, before);
}

/// A repeated long clause emitted as two adjacent `<|start|>/<|end|>` runs
/// (the cross-run shape), second over silence: the collapse splices the second
/// run and keeps the first run plus the bracketing timestamps.
#[test]
fn collapse_repeated_tail_splices_two_verbatim_runs_and_keeps_bracketing_ts() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    // [ts(0)] [a b c d e f] [ts(50)] [a b c d e f] [ts(100)]; two runs of 6,
    // the second over silence.
    let tokens = vec![
        first_timestamp,
        1,
        2,
        3,
        4,
        5,
        6,
        first_timestamp + 50,
        1,
        2,
        3,
        4,
        5,
        6,
        first_timestamp + 100,
    ];
    let rms = tail_repeat_silence_second_half_rms();
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    let result =
        whisper_collapse_repeated_decode_tail(&tokenizer, &mut decode, &mut alignments, Some(&rms))
            .expect("collapse");
    assert!(result, "no-speech second run must collapse");
    assert_eq!(
        decode.generated_tokens,
        vec![
            first_timestamp,
            1,
            2,
            3,
            4,
            5,
            6,
            first_timestamp + 50,
            first_timestamp + 100
        ]
    );
    assert_eq!(decode.generated_probabilities.len(), 9);
    assert_eq!(alignments.len(), 9);
    assert_eq!(
        alignments.iter().map(|a| a.token_id).collect::<Vec<_>>(),
        decode.generated_tokens.as_slice()
    );
    let expected_text = tokenizer
        .decode_text_token_ids(&[1, 2, 3, 4, 5, 6])
        .expect("decode text");
    assert_eq!(decode.text, expected_text);
}

/// No stop token, no collapse: a guard-cut decode ends on its own stop reason,
/// so even a verbatim repeated tail is left untouched (the cut prefix was a
/// salvage, not a finished hallucination).
#[test]
fn collapse_repeated_tail_is_a_noop_on_a_non_stop_reason() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let first_timestamp = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![
        first_timestamp,
        1,
        2,
        3,
        4,
        5,
        6,
        1,
        2,
        3,
        4,
        5,
        6,
        first_timestamp + 100,
    ];
    let rms = tail_repeat_silence_second_half_rms();
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(
        tokens.clone(),
        Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard,
    );
    let before = tokenizer.decode_text_token_ids(&tokens).expect("decode");
    decode.text = before.clone();
    let result =
        whisper_collapse_repeated_decode_tail(&tokenizer, &mut decode, &mut alignments, Some(&rms))
            .expect("no-op");
    assert!(!result, "a guard-cut decode must not collapse");
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(decode.text, before);
}

/// Layer (a): the placed words of a run that all folded onto one instant (a
/// 0.1 s span after the word-window pad) are a small fraction of the bracket
/// band, so the run is collapsed; words that visibly take their share of the
/// band are not.
#[test]
fn degenerate_tail_span_collapsed_fires_below_the_band_fraction() {
    // The ali tail shape: words on one point, the 3.18 s tail-slice band.
    assert!(whisper_degenerate_tail_span_collapsed(0.1, 3.18));
    // The fraction boundary: exactly 10% of the band is not below it.
    assert!(!whisper_degenerate_tail_span_collapsed(0.1 * 3.18, 3.18));
    assert!(whisper_degenerate_tail_span_collapsed(
        0.1 * 3.18 - 1e-9,
        3.18
    ));
    // A genuine short closing run IS span-collapsed on a wide band -- the
    // layer (b) envelope is what protects it.
    assert!(whisper_degenerate_tail_span_collapsed(1.0, 27.0));
    assert!(!whisper_degenerate_tail_span_collapsed(2.7, 27.0));
}

/// Layer (a) floor: with a degenerate (zero-width) bracket the absolute
/// 0.1 s floor is the only tolerance left.
#[test]
fn degenerate_tail_span_collapsed_uses_the_absolute_floor_on_a_zero_band() {
    assert!(whisper_degenerate_tail_span_collapsed(0.05, 0.0));
    assert!(!whisper_degenerate_tail_span_collapsed(0.1, 0.0));
    assert!(!whisper_degenerate_tail_span_collapsed(1.5, 0.0));
}

/// Layer (b): a sustained speech run (5+ consecutive 0.02 s frames above
/// median+5dB) anywhere in the region is real audio under the words; the
/// same level outside the region leaves it confirmed silent.
#[test]
fn degenerate_tail_region_silence_flags_sustained_speech_in_the_region() {
    // 159 frames at floor; speech (0.01, far above floor*10^0.25) on frames
    // 150..159.
    let mut levels = vec![0.0005_f32; 159];
    for sample in levels[150..159].iter_mut() {
        *sample = 0.01_f32;
    }
    assert_eq!(
        whisper_degenerate_tail_region_silence(Some(&levels), 3.03, 3.33, 3.18),
        Some(true)
    );
    // The same speech at the slice head leaves the tail region silent.
    let mut head_speech = vec![0.0005_f32; 159];
    for sample in head_speech[..50].iter_mut() {
        *sample = 0.01_f32;
    }
    assert_eq!(
        whisper_degenerate_tail_region_silence(Some(&head_speech), 3.03, 3.33, 3.18),
        Some(false)
    );
}

/// Layer (b) fail-open: a missing envelope, an immeasurably short region, and
/// a blip shorter than the sustain floor all refuse the verdict the splice
/// needs.
#[test]
fn degenerate_tail_region_silence_refuses_when_silence_cannot_be_confirmed() {
    let quiet = vec![0.0005_f32; 159];
    assert_eq!(
        whisper_degenerate_tail_region_silence(None, 3.03, 3.33, 3.18),
        None
    );
    assert_eq!(
        whisper_degenerate_tail_region_silence(Some(&quiet), 3.03, 3.33, 0.0),
        None
    );
    // The region clips down to fewer than four frames: not measurable.
    assert_eq!(
        whisper_degenerate_tail_region_silence(Some(&quiet), 3.13, 3.33, 3.18),
        None
    );
    // Four consecutive frames above the floor is a blip, not a sustain.
    let mut blip = vec![0.0005_f32; 159];
    for sample in blip[150..154].iter_mut() {
        *sample = 0.01_f32;
    }
    assert_eq!(
        whisper_degenerate_tail_region_silence(Some(&blip), 3.03, 3.33, 3.18),
        Some(false)
    );
}

// ---------------------------------------------------------------------------
// whisper_splice_degenerate_tail_run
// ---------------------------------------------------------------------------

/// A single placed word for the splice tests (the DTW reanchor cluster's
/// `word_ts` moved to `dtw_word_timestamps`; this duplicate keeps the
/// degenerate-tail splice tests self-contained).
fn word_ts(word: &str, start: f32, end: f32) -> crate::WordTimestamp {
    crate::WordTimestamp {
        speaker: None,
        word: word.to_string(),
        start,
        end,
        confidence: None,
    }
}

/// The full pass: a clean-stop decode whose final run's words all fold onto
/// the window-end instant over confirmed silence is spliced out of the
/// tokens, the probabilities, and the alignments, its placed words are
/// drained from the word list, and the re-derived text is empty -- the
/// caller's empty-text degrade then reports the slice as honest no-speech.
#[test]
fn splice_degenerate_tail_run_splices_a_folded_tail_run_over_silence() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    // [ts(0)] [hallu 6] [ts(159)]: one run brackets the whole 3.18 s tail
    // slice, its five placed words all fold onto the window end.
    let tokens = vec![ts, 1, 2, 3, 4, 5, 6, ts + 159];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![
        word_ts("a", 3.18, 3.18),
        word_ts("b", 3.18, 3.18),
        word_ts("c", 3.18, 3.18),
        word_ts("d", 3.18, 3.18),
        word_ts("e", 3.18, 3.18),
    ];
    let quiet = vec![0.0005_f32; 159];
    let spliced = whisper_splice_degenerate_tail_run(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 5)],
        159,
        Some(&quiet),
        3.18,
    )
    .expect("splice");
    assert!(
        spliced,
        "a folded run over confirmed silence must be spliced"
    );
    assert_eq!(decode.generated_tokens, vec![ts, ts + 159]);
    assert_eq!(decode.generated_probabilities.len(), 2);
    assert_eq!(alignments.len(), 2);
    assert!(
        decode.text.trim().is_empty(),
        "no text tokens survive: {:?}",
        decode.text
    );
    assert!(words.is_empty(), "the run's placed words must be drained");
}

/// A real first run survives in the tokens, the text, and the word list: only
/// the folded final run's own words are drained.
#[test]
fn splice_degenerate_tail_run_keeps_earlier_runs_and_their_words() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    // [ts(0)] [real 3] [ts(100)] [ts(150)] [hallu 3] [ts(159)]: the final run
    // folds two placed words onto the window end over silence.
    let tokens = vec![ts, 1, 2, 3, ts + 100, ts + 150, 4, 5, 6, ts + 159];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![
        word_ts("a", 0.10, 0.30),
        word_ts("b", 0.30, 0.70),
        word_ts("c", 0.70, 1.10),
        word_ts("d", 3.18, 3.18),
        word_ts("e", 3.18, 3.18),
    ];
    let quiet = vec![0.0005_f32; 159];
    let spliced = whisper_splice_degenerate_tail_run(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 3), (3, 5)],
        159,
        Some(&quiet),
        3.18,
    )
    .expect("splice");
    assert!(spliced);
    assert_eq!(
        decode.generated_tokens,
        vec![ts, 1, 2, 3, ts + 100, ts + 150, ts + 159]
    );
    assert_eq!(decode.generated_probabilities.len(), 7);
    assert_eq!(alignments.len(), 7);
    assert_eq!(words.len(), 3);
    assert_eq!(words[0].word, "a");
    let expected_text = tokenizer
        .decode_text_token_ids(&[1, 2, 3])
        .expect("decode text");
    assert_eq!(decode.text, expected_text);
}

/// The layer (b) gate: a sustained speech run under a shape-collapsed final
/// run is real audio (a short closing line), so the splice must refuse.
#[test]
fn splice_degenerate_tail_run_is_a_noop_with_sustained_speech_under_the_run() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![ts, 1, 2, 3, 4, 5, 6, ts + 159];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![word_ts("a", 3.18, 3.18), word_ts("b", 3.18, 3.18)];
    let mut speech = vec![0.0005_f32; 159];
    for sample in speech[140..159].iter_mut() {
        *sample = 0.01_f32;
    }
    let spliced = whisper_splice_degenerate_tail_run(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 2)],
        159,
        Some(&speech),
        3.18,
    )
    .expect("no-op");
    assert!(!spliced, "sustained speech under the run is real audio");
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(words.len(), 2);
}

/// A final run whose words actually spread over the band is not span-
/// collapsed, so the decode is left byte-identical.
#[test]
fn splice_degenerate_tail_run_is_a_noop_on_spread_words() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![ts, 1, 2, 3, 4, 5, 6, ts + 159];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![
        word_ts("a", 0.40, 0.80),
        word_ts("b", 0.80, 1.20),
        word_ts("c", 1.20, 1.80),
    ];
    let quiet = vec![0.0005_f32; 159];
    let spliced = whisper_splice_degenerate_tail_run(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 3)],
        159,
        Some(&quiet),
        3.18,
    )
    .expect("no-op");
    assert!(!spliced, "a run spread over its band must survive");
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(words.len(), 3);
}

/// One placed word cannot be told apart from a tight bracket on a short
/// closing word: the min-words gate keeps it, even over confirmed silence.
#[test]
fn splice_degenerate_tail_run_is_a_noop_on_a_single_word_run() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![ts, 1, 2, ts + 159];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![word_ts("bye", 3.18, 3.18)];
    let quiet = vec![0.0005_f32; 159];
    let spliced = whisper_splice_degenerate_tail_run(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 1)],
        159,
        Some(&quiet),
        3.18,
    )
    .expect("no-op");
    assert!(!spliced, "a single placed word must survive");
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(words.len(), 1);
}

/// A guard-cut decode's final run is a retained loop prefix the next slice may
/// continue: never splice it, even when it folds onto silence.
#[test]
fn splice_degenerate_tail_run_is_a_noop_on_a_guard_cut() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![ts, 1, 2, 3, ts + 159];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(
        tokens.clone(),
        Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard,
    );
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![
        word_ts("a", 3.18, 3.18),
        word_ts("b", 3.18, 3.18),
        word_ts("c", 3.18, 3.18),
    ];
    let quiet = vec![0.0005_f32; 159];
    let spliced = whisper_splice_degenerate_tail_run(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 3)],
        159,
        Some(&quiet),
        3.18,
    )
    .expect("no-op");
    assert!(!spliced, "a guard-cut decode must not be spliced");
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(words.len(), 3);
}

/// A range list that no longer pairs 1:1 with the token stream's runs is
/// untrustworthy: refuse rather than splice at shifted indices.
#[test]
fn splice_degenerate_tail_run_is_a_noop_when_the_run_ranges_misalign() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    // Two runs in the tokens, one entry in the range list.
    let tokens = vec![ts, 1, 2, ts + 100, ts + 150, 4, 5, ts + 159];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![word_ts("a", 3.18, 3.18), word_ts("b", 3.18, 3.18)];
    let quiet = vec![0.0005_f32; 159];
    let spliced = whisper_splice_degenerate_tail_run(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 0)],
        159,
        Some(&quiet),
        3.18,
    )
    .expect("no-op");
    assert!(!spliced, "misaligned ranges must refuse the splice");
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(words.len(), 2);
}

/// No envelope means the silence cannot be confirmed: fail open and keep the
/// run even when its shape is a perfect fold.
#[test]
fn splice_degenerate_tail_run_is_a_noop_without_an_envelope() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![ts, 1, 2, 3, 4, 5, 6, ts + 159];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![word_ts("a", 3.18, 3.18), word_ts("b", 3.18, 3.18)];
    let spliced = whisper_splice_degenerate_tail_run(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 2)],
        159,
        None,
        3.18,
    )
    .expect("no-op");
    assert!(!spliced, "without an envelope the splice must refuse");
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(words.len(), 2);
}

/// An alignment row that lost 1:1 parity with the tokens makes the run ranges
/// untrustworthy: refuse.
#[test]
fn splice_degenerate_tail_run_is_a_noop_when_the_alignments_misalign() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![ts, 1, 2, 3, 4, 5, 6, ts + 159];
    // One alignment row short of the token count.
    let mut alignments = tail_repeat_alignments(&tokens);
    alignments.pop();
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![word_ts("a", 3.18, 3.18), word_ts("b", 3.18, 3.18)];
    let quiet = vec![0.0005_f32; 159];
    let spliced = whisper_splice_degenerate_tail_run(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 2)],
        159,
        Some(&quiet),
        3.18,
    )
    .expect("no-op");
    assert!(!spliced, "a ragged alignment row must refuse the splice");
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(words.len(), 2);
}

// ---------------------------------------------------------------------------
// whisper_splice_unvoiced_tail_echo
// ---------------------------------------------------------------------------

/// Fictional unit decode for the pure shape tests: content tokens decode to
/// word-like text, 9 to a bare period, anything else undecodable.
fn tail_echo_unit_text(tokens: &[u32]) -> Option<String> {
    let mut text = String::new();
    for &token_id in tokens {
        text.push_str(match token_id {
            1 => "Luigi",
            2 => "Booze",
            3 => "Mario",
            4 => "Boo",
            7 => "hoo",
            9 => ".",
            _ => return None,
        });
    }
    Some(text)
}

fn tail_echo_is_timestamp(token_id: u32) -> bool {
    token_id >= 1000
}

/// The pure shape (a): a content unit of 1..=4 tokens emitted twice
/// back-to-back at a clean decode's tail, with no timestamp between the
/// copies -- the no-<|notimestamps|> stream leaves the whole decode in one
/// run, the echo the only structure in it. The shorter matching unit wins, so
/// a longer exact loop sheds one copy per round.
#[test]
fn tail_echo_removal_finds_a_same_run_unit_echo() {
    // "...Booze Luigi Luigi": the second [Luigi] is the removable copy.
    assert_eq!(
        whisper_tail_echo_removal(&[2, 1, 1], &tail_echo_is_timestamp, &tail_echo_unit_text),
        Some((2, 2))
    );
    // A three-copy loop sheds its final copy this round.
    assert_eq!(
        whisper_tail_echo_removal(&[1, 1, 1], &tail_echo_is_timestamp, &tail_echo_unit_text),
        Some((2, 2))
    );
    // A 4-token unit (the cap boundary) repeats: the whole unit's second copy.
    assert_eq!(
        whisper_tail_echo_removal(
            &[1, 2, 3, 4, 1, 2, 3, 4],
            &tail_echo_is_timestamp,
            &tail_echo_unit_text
        ),
        Some((4, 7))
    );
}

/// The pure shape (b): the final two text runs are the same short unit, a
/// pair of timestamp tokens separating the copies. The whole final run is the
/// second copy.
#[test]
fn tail_echo_removal_finds_a_cross_run_unit_echo() {
    // [ts] [Luigi] [ts] [Luigi].
    assert_eq!(
        whisper_tail_echo_removal(
            &[1000, 1, 1050, 1],
            &tail_echo_is_timestamp,
            &tail_echo_unit_text
        ),
        Some((3, 3))
    );
    // A 3-token unit across the timestamp pair.
    assert_eq!(
        whisper_tail_echo_removal(
            &[1000, 2, 1, 1050, 2, 1],
            &tail_echo_is_timestamp,
            &tail_echo_unit_text
        ),
        Some((4, 5))
    );
}

/// Everything the pass must not treat as an echo: a punct-only unit, a unit
/// past the token cap, distinct tail words, and an undecodable unit.
#[test]
fn tail_echo_removal_refuses_shapes_that_are_not_echoes() {
    // A punct-only tail repeats nothing that was spoken.
    assert_eq!(
        whisper_tail_echo_removal(
            &[1000, 9, 1050, 9],
            &tail_echo_is_timestamp,
            &tail_echo_unit_text
        ),
        None
    );
    // A 5-token unit is the tail-repeat collapse's terrain, never an echo.
    assert_eq!(
        whisper_tail_echo_removal(
            &[1, 2, 3, 4, 7, 1, 2, 3, 4, 7],
            &tail_echo_is_timestamp,
            &tail_echo_unit_text
        ),
        None
    );
    // Distinct words at the tail: no repetition at all.
    assert_eq!(
        whisper_tail_echo_removal(&[1, 2, 3], &tail_echo_is_timestamp, &tail_echo_unit_text),
        None
    );
    // The shape matches but the unit decodes to nothing: not speech.
    assert_eq!(
        whisper_tail_echo_removal(&[1, 5, 5], &tail_echo_is_timestamp, &tail_echo_unit_text),
        None
    );
}

/// The full pass over the quiet flank: a clean-stop decode whose final run
/// verbatim re-emits the previous run's short unit. The window is mostly
/// voiced speech, and the second copy sits in the window's quiet tail, so
/// the echo's placed words are over silence far below the window's content
/// level -- the splice removes the copy from the tokens, the probabilities,
/// and the alignments, drains its placed words, and re-derives the text to
/// the single copy.
#[test]
fn splice_unvoiced_tail_echo_splices_the_second_copy_over_silence() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    // [ts(0)] [he] [ts(50)] [he]: the final run repeats the previous run's
    // 2-token unit; both copies placed, the second over silence.
    let tokens = vec![ts, 1, 2, ts + 50, 1, 2];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![word_ts("he", 0.30, 0.60), word_ts("he", 2.30, 2.50)];
    // A 3.0 s window that is voiced speech (the first 2.0 s) over a quiet
    // tail (the last 1.0 s): the second copy's region (2.15..2.65 s, the
    // padded 2.30..2.50 word) sits wholly in the quiet tail, far below the
    // window's own p75 content level.
    let mut envelope = vec![0.05_f32; 100];
    envelope.extend(std::iter::repeat_n(0.0005_f32, 50));
    let spliced = whisper_splice_unvoiced_tail_echo(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 1), (1, 2)],
        Some(&envelope),
        3.0,
    )
    .expect("splice");
    assert!(spliced, "an unvoiced second copy must be spliced");
    assert_eq!(decode.generated_tokens, vec![ts, 1, 2, ts + 50]);
    assert_eq!(decode.generated_probabilities.len(), 4);
    assert_eq!(alignments.len(), 4);
    assert_eq!(
        alignments.iter().map(|a| a.token_id).collect::<Vec<_>>(),
        decode.generated_tokens.as_slice()
    );
    let expected_text = tokenizer
        .decode_text_token_ids(&[1, 2])
        .expect("decode text");
    assert_eq!(decode.text, expected_text);
    assert_eq!(
        words.len(),
        1,
        "the second copy's placed word must be drained"
    );
    assert_eq!(words[0].word, "he");
}

/// The acoustic layer: sustained speech under the second copy is a genuine
/// call-out ("Luigi? Luigi?"), so the splice must refuse the identical shape.
#[test]
fn splice_unvoiced_tail_echo_is_a_noop_when_the_second_copy_is_real_speech() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![ts, 1, 2, ts + 50, 1, 2];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![word_ts("he", 0.30, 0.60), word_ts("he", 1.10, 1.50)];
    // Speech on the frames under the second copy's region (0.95..1.5 s).
    let mut speech = vec![0.0005_f32; 75];
    for sample in speech[50..60].iter_mut() {
        *sample = 0.01_f32;
    }
    let spliced = whisper_splice_unvoiced_tail_echo(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 1), (1, 2)],
        Some(&speech),
        1.5,
    )
    .expect("no-op");
    assert!(
        !spliced,
        "sustained speech under the second copy is real audio"
    );
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(words.len(), 2);
}

/// The dense-window flank: an all-voiced window whose median+5 dB anchor sits
/// above the region's peak, so the sibling silence test calls the region
/// silent, yet the region rides at the window's own content level (p75 ==
/// p75). A genuine repeated word, not an unvoiced echo: the unvoiced test
/// must refuse the splice the median anchor alone would fire.
#[test]
fn splice_unvoiced_tail_echo_is_a_noop_when_the_region_carries_window_voice() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![ts, 1, 2, ts + 50, 1, 2];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![word_ts("he", 0.30, 0.60), word_ts("he", 2.30, 2.50)];
    // A dense 3.0 s window, every frame at the same speech level; the
    // second copy's region rides right at it.
    let levels = vec![0.05_f32; 150];
    let spliced = whisper_splice_unvoiced_tail_echo(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 1), (1, 2)],
        Some(&levels),
        3.0,
    )
    .expect("no-op");
    assert!(
        !spliced,
        "a region at the window's content level is voiced, not an echo"
    );
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(words.len(), 2);
}

/// The pure acoustic test: the region's p75 against the window's p75 at the
/// 0.5x floor, with the fail-open refusals (no envelope, too-narrow region,
/// zero content level).
#[test]
fn tail_echo_region_unvoiced_discriminates_the_quiet_region_from_content() {
    // A 3.0 s window: voiced speech (0.05) for the first 2.0 s, a quiet
    // tail (0.0005) for the last 1.0 s.
    let mut levels: Vec<f32> = vec![0.05_f32; 100];
    levels.extend(std::iter::repeat_n(0.0005_f32, 50));
    // The quiet tail's region: p75 0.0005 < 0.025 (half the window p75).
    assert_eq!(
        whisper_tail_echo_region_unvoiced(Some(&levels), 2.20, 2.60, 3.0),
        Some(true)
    );
    // A voiced region in the body: p75 0.05, not below 0.025.
    assert_eq!(
        whisper_tail_echo_region_unvoiced(Some(&levels), 0.30, 0.70, 3.0),
        Some(false)
    );
    assert_eq!(
        whisper_tail_echo_region_unvoiced(None, 0.30, 0.70, 3.0),
        None
    );
    // The region clips down below the four-frame floor.
    assert_eq!(
        whisper_tail_echo_region_unvoiced(Some(&levels), 0.00, 0.06, 3.0),
        None
    );
    let silent = vec![0.0_f32; 150];
    assert_eq!(
        whisper_tail_echo_region_unvoiced(Some(&silent), 0.30, 0.70, 3.0),
        None
    );
}

/// A guard-cut decode's tail is a retained loop prefix the next slice may
/// continue: never splice it, whatever its shape.
#[test]
fn splice_unvoiced_tail_echo_is_a_noop_on_a_non_stop_reason() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![ts, 1, 2, ts + 50, 1, 2];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(
        tokens.clone(),
        Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard,
    );
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![word_ts("he", 0.30, 0.60), word_ts("he", 1.10, 1.50)];
    let quiet = vec![0.0005_f32; 75];
    let spliced = whisper_splice_unvoiced_tail_echo(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 1), (1, 2)],
        Some(&quiet),
        1.5,
    )
    .expect("no-op");
    assert!(!spliced, "a guard-cut decode must not be spliced");
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(words.len(), 2);
}

/// A range list that no longer pairs 1:1 with the token stream's runs is
/// untrustworthy: refuse rather than gate on a shifted word range.
#[test]
fn splice_unvoiced_tail_echo_is_a_noop_when_the_run_ranges_misalign() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    // Two runs in the tokens, one entry in the range list.
    let tokens = vec![ts, 1, 2, ts + 50, 1, 2];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![word_ts("he", 0.30, 0.60), word_ts("he", 1.10, 1.50)];
    let quiet = vec![0.0005_f32; 75];
    let spliced = whisper_splice_unvoiced_tail_echo(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 2)],
        Some(&quiet),
        1.5,
    )
    .expect("no-op");
    assert!(!spliced, "misaligned ranges must refuse the splice");
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(words.len(), 2);
}

/// No envelope means the silence cannot be confirmed: fail open and keep the
/// decode even when the shape is a perfect echo.
#[test]
fn splice_unvoiced_tail_echo_is_a_noop_without_an_envelope() {
    let (_, tokenizer) = whisper_execution_and_tokenizer_fixture();
    let ts = tokenizer
        .first_timestamp_token_id()
        .expect("first timestamp id");
    let tokens = vec![ts, 1, 2, ts + 50, 1, 2];
    let mut alignments = tail_repeat_alignments(&tokens);
    let mut decode = tail_repeat_decode(tokens.clone(), Seq2SeqGreedyDecodeStopReason::StopToken);
    decode.text = tokenizer
        .decode_text_token_ids(&tokens)
        .expect("decode text");
    let mut words = vec![word_ts("he", 0.30, 0.60), word_ts("he", 1.10, 1.50)];
    let spliced = whisper_splice_unvoiced_tail_echo(
        &tokenizer,
        &mut decode,
        &mut alignments,
        &mut words,
        &[(0, 1), (1, 2)],
        None,
        1.5,
    )
    .expect("no-op");
    assert!(!spliced, "without an envelope the splice must refuse");
    assert_eq!(decode.generated_tokens, tokens);
    assert_eq!(words.len(), 2);
}

/// One alignment row whose cross-attention peaks at `frame` (0..1500).
fn ladder_alignment_peaking_at(frame: usize) -> WhisperGeneratedTokenAlignment {
    WhisperGeneratedTokenAlignment {
        token_id: 1,
        frame_probs: (0..1500)
            .map(|f| if f == frame { 1.0_f32 } else { 0.001_f32 })
            .collect(),
    }
}

fn ladder_candidate(text: &str, peak_frames: &[usize]) -> WhisperDecodeCandidate {
    WhisperDecodeCandidate {
        text_trimmed: text.to_string(),
        token_alignments: peak_frames
            .iter()
            .copied()
            .map(ladder_alignment_peaking_at)
            .collect(),
    }
}

fn ladder_candidate_evidence(candidate: &WhisperDecodeCandidate) -> Option<f32> {
    whisper_ladder_evidence_span_seconds(candidate, 30.0)
}

#[test]
fn ladder_evidence_span_measures_spread_and_collapses_to_zero() {
    let spread = ladder_candidate("real verse", &[100, 300, 500, 900, 1200, 1400]);
    let span = ladder_candidate_evidence(&spread).expect("span");
    // p10..p90 = frames 100..1400 over 1500, scaled to the 30 s slice.
    assert!((span - 1300.0_f32 / 1500.0 * 30.0).abs() < 1e-3);

    let collapsed = ladder_candidate("hallucinated filler", &[1499, 1498, 1499, 1497, 1499]);
    let span = ladder_candidate_evidence(&collapsed).expect("span");
    assert!(span < 0.05, "a collapsed run measures no span, got {span}");

    let sparse = ladder_candidate("short", &[10, 20, 30]);
    assert!(
        ladder_candidate_evidence(&sparse).is_none(),
        "fewer than 4 rows is not measurable"
    );
}

#[test]
fn ladder_cannot_win_by_length_when_attention_collapses() {
    // The incumbent tracked real audio; the challenger is the longer text but
    // its attention is pinned to the last frame (the no-speech attractor).
    let incumbent = ladder_candidate("real speech here", &[100, 400, 700, 1000, 1200]);
    let challenger = ladder_candidate(
        "a much longer hallucinated filler run of nonsense text",
        &[1499, 1498, 1499, 1497, 1499, 1500, 1499, 1496],
    );
    assert!(!whisper_decode_candidate_better(
        &challenger,
        &incumbent,
        ladder_candidate_evidence(&challenger),
        ladder_candidate_evidence(&incumbent)
    ));
}

#[test]
fn ladder_round_over_more_audio_wins_even_if_shorter() {
    // The guard-cut incumbent only covered the loop at the slice head; the
    // challenger actually tracked the audio further in.
    let incumbent = ladder_candidate("Lock, start! Rock!", &[100, 110, 120, 130]);
    let challenger = ladder_candidate("verse", &[100, 300, 1000, 1400]);
    assert!(whisper_decode_candidate_better(
        &challenger,
        &incumbent,
        ladder_candidate_evidence(&challenger),
        ladder_candidate_evidence(&incumbent)
    ));
}

#[test]
fn ladder_tie_on_evidence_falls_back_to_length_and_keeps_incumbent_on_shorter() {
    let incumbent = ladder_candidate("short", &[100, 400, 700, 1000, 1200]);
    let longer = ladder_candidate(
        "a longer text over the same audio",
        &[110, 400, 700, 1000, 1200, 1210],
    );
    assert!(whisper_decode_candidate_better(
        &longer,
        &incumbent,
        ladder_candidate_evidence(&longer),
        ladder_candidate_evidence(&incumbent)
    ));
    let shorter = ladder_candidate("a", &[110, 400, 700, 1000, 1200, 1210]);
    assert!(!whisper_decode_candidate_better(
        &shorter,
        &incumbent,
        ladder_candidate_evidence(&shorter),
        ladder_candidate_evidence(&incumbent)
    ));
}

#[test]
fn ladder_falls_back_to_length_when_evidence_unmeasurable() {
    let incumbent = ladder_candidate("short", &[]);
    let longer = ladder_candidate("a longer text", &[]);
    assert!(whisper_decode_candidate_better(
        &longer, &incumbent, None, None
    ));
    assert!(!whisper_decode_candidate_better(
        &incumbent, &longer, None, None
    ));
    // An empty challenger never wins, evidence or not.
    let empty = ladder_candidate("", &[100, 200, 300, 400]);
    let real = ladder_candidate("anything", &[100, 200, 300, 400]);
    assert!(!whisper_decode_candidate_better(&empty, &real, None, None));
}

#[test]
fn ladder_candidate_admission_refuses_every_truncated_stop_reason() {
    use crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeStopReason as Stop;

    // The ladder admits a round only when it ended on its own terms. Both
    // truncation reasons must be refused: a guard-cut round lost its tail, and
    // a budget-exhausted round's length is the TOKEN CAP, not recovered audio
    // -- which is exactly what let a full-budget run of repeated tokens win the
    // length tie-break over the real transcript.
    assert!(!Stop::StopToken.is_truncated());
    assert!(Stop::DegenerateRepeatGuard.is_truncated());
    assert!(Stop::BudgetExhausted.is_truncated());
}

#[test]
fn carry_loop_dominance_shapes() {
    // The lobster shape: a short phrase recited over a groove, stopped
    // mid-cycle (3 full cycles + 2 of the 6 tokens).
    let cycle = [10u32, 11, 12, 13, 14, 15];
    let mut tokens = Vec::new();
    for _ in 0..3 {
        tokens.extend_from_slice(&cycle);
    }
    tokens.extend_from_slice(&cycle[..2]);
    assert!(whisper_carry_is_loop_dominant(&tokens));

    // Single-token stutter reaches the floor at 8; 5 is below it.
    assert!(whisper_carry_is_loop_dominant(&[7u32; 8]));
    assert!(!whisper_carry_is_loop_dominant(&[7u32; 5]));

    // Two cycles of a phrase is emphatic speech, not a loop.
    let mut two = Vec::new();
    for _ in 0..2 {
        two.extend_from_slice(&cycle);
    }
    assert!(!whisper_carry_is_loop_dominant(&two));

    // A loop that only fills a minority of a long decode is not dominant: the
    // prefix carries the real speech, so its carry stays useful.
    let mut prefix = vec![99u32; 20];
    prefix.extend_from_slice(&[1u32, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]);
    assert!(!whisper_carry_is_loop_dominant(&prefix));

    // No repetition at all.
    assert!(!whisper_carry_is_loop_dominant(
        &(0..40).map(|i| i as u32).collect::<Vec<_>>()
    ));
}

#[test]
fn carry_trailing_repeat_cycle_strip_shapes() {
    // The ploomet shape: a hook phrase ("relax." = [5789, 13]) closing the
    // slice, doubled in the decode by a sub-threshold loop -- the carry
    // drops the second copy, keeping one occurrence of the unit.
    assert_eq!(
        strip_trailing_repeated_cycle_tokens(&[100, 5789, 13, 5789, 13]),
        vec![100, 5789, 13]
    );
    // Three copies collapse to one.
    assert_eq!(
        strip_trailing_repeated_cycle_tokens(&[7, 5789, 13, 5789, 13, 5789, 13]),
        vec![7, 5789, 13]
    );
    // Single-token stutter at the tail: one remains.
    assert_eq!(
        strip_trailing_repeated_cycle_tokens(&[1, 2, 9, 9, 9]),
        vec![1, 2, 9]
    );
    // No repeated tail: input unchanged.
    let no_rep = vec![1u32, 2, 3, 4, 5];
    assert_eq!(strip_trailing_repeated_cycle_tokens(&no_rep), no_rep);
    // A repeated pair at the tail of mid-sentence content: one pair kept.
    assert_eq!(
        strip_trailing_repeated_cycle_tokens(&[5, 6, 7, 8, 7, 8]),
        vec![5, 6, 7, 8]
    );
}

#[test]
fn slice_head_is_audible_when_head_matches_speech_level() {
    // 100 x 20 ms frames = 2 s of flat, speech-level envelope.
    let rms = vec![0.5_f32; 100];
    // First word at 0.2 s, last ends at 1.8 s: head and region at equal level.
    assert!(super::whisper_slice_head_is_audible(&rms, 0.2, 1.8));
    // A louder head (music into speech) also passes: it is audible either way.
    let rms_head_louder = {
        let mut rms = vec![0.0_f32; 100];
        rms[..10].copy_from_slice(&[2.0_f32; 10]);
        rms[10..].copy_from_slice(&vec![0.5; 90]);
        rms
    };
    assert!(super::whisper_slice_head_is_audible(
        &rms_head_louder,
        0.2,
        1.8
    ));
}

#[test]
fn slice_head_is_silent_when_head_is_quiet_or_empty() {
    // Silent head, speech-level region: a legitimate onset, not a drop.
    let mut rms = vec![0.0_f32; 100];
    rms[10..].copy_from_slice(&vec![0.5_f32; 90]);
    assert!(!super::whisper_slice_head_is_audible(&rms, 0.2, 1.8));

    // Degenerate inputs fail closed.
    assert!(!super::whisper_slice_head_is_audible(&[], 10.0, 20.0));
    assert!(!super::whisper_slice_head_is_audible(
        &[0.5_f32],
        10.0,
        20.0
    ));
    assert!(!super::whisper_slice_head_is_audible(
        &[0.5_f32; 100],
        0.0,
        1.0
    ));
    assert!(!super::whisper_slice_head_is_audible(
        &[0.5_f32; 100],
        1.0,
        1.0
    ));
}

#[test]
fn slice_head_deficit_bound_sits_at_six_db() {
    // 2 s of 20 ms frames; the decoded region is [0.4, 1.9] s.
    let mut rms = vec![0.0_f32; 100];
    let region = 0.5_f32;
    rms[20..95].copy_from_slice(&vec![region; 75]);
    // 3 dB below the region: within the bound, audible.
    let head_3db = region * 10.0_f32.powf(-3.0 / 20.0);
    rms[..20].copy_from_slice(&[head_3db; 20]);
    assert!(super::whisper_slice_head_is_audible(&rms, 0.4, 1.9));
    // 10 dB below the region: outside the bound, not audible.
    let head_10db = region * 10.0_f32.powf(-10.0 / 20.0);
    rms[..20].copy_from_slice(&[head_10db; 20]);
    assert!(!super::whisper_slice_head_is_audible(&rms, 0.4, 1.9));
}

#[test]
fn slice_tail_is_audible_when_tail_matches_speech_level() {
    // 100 x 20 ms frames = 2 s of flat, speech-level envelope.
    let rms = vec![0.5_f32; 100];
    // Last word ends at 1.0 s, window ends at 2.0 s: tail and decoded region
    // at equal level, so the decode stopped mid-sentence.
    assert!(super::whisper_slice_tail_is_audible(&rms, 1.0, 2.0));
    // A louder tail (music or applause under a dropped clause) is audible too.
    let rms_tail_louder = {
        let mut rms = vec![0.5_f32; 100];
        rms[50..].copy_from_slice(&[2.0_f32; 50]);
        rms
    };
    assert!(super::whisper_slice_tail_is_audible(
        &rms_tail_louder,
        1.0,
        2.0
    ));
}

#[test]
fn slice_tail_is_silent_when_tail_is_quiet_or_empty() {
    // Silent tail, speech-level decoded region: an honest stop, not a hole.
    let mut rms = vec![0.5_f32; 100];
    rms[50..].copy_from_slice(&[0.0_f32; 50]);
    assert!(!super::whisper_slice_tail_is_audible(&rms, 1.0, 2.0));

    // Degenerate inputs fail closed.
    assert!(!super::whisper_slice_tail_is_audible(&[], 1.0, 2.0));
    assert!(!super::whisper_slice_tail_is_audible(&[0.5_f32], 1.0, 2.0));
    assert!(!super::whisper_slice_tail_is_audible(
        &[0.5_f32; 100],
        0.0,
        1.0
    ));
    assert!(!super::whisper_slice_tail_is_audible(
        &[0.5_f32; 100],
        2.0,
        2.0
    ));
}

#[test]
fn slice_tail_deficit_bound_sits_at_six_db() {
    // 2 s of 20 ms frames; the decoded region is [0, 1.0] s, the tail after.
    let mut rms = vec![0.0_f32; 100];
    let region = 0.5_f32;
    rms[..50].copy_from_slice(&[region; 50]);
    // 3 dB below the region: within the bound, still talking.
    let tail_3db = region * 10.0_f32.powf(-3.0 / 20.0);
    rms[50..].copy_from_slice(&[tail_3db; 50]);
    assert!(super::whisper_slice_tail_is_audible(&rms, 1.0, 2.0));
    // 10 dB below the region: outside the bound, a real pause.
    let tail_10db = region * 10.0_f32.powf(-10.0 / 20.0);
    rms[50..].copy_from_slice(&[tail_10db; 50]);
    assert!(!super::whisper_slice_tail_is_audible(&rms, 1.0, 2.0));
}

#[test]
fn tail_coverage_challenger_picks_the_round_reaching_furthest() {
    // Winner (T=1.0) stopped at 19.89 s; only the second round reaches past
    // the tail, and it decoded cooler than the winner, so it qualifies.
    let pool = [
        (0.4_f32, Some(19.5_f32), false),
        (0.4, Some(23.12), false),
        (0.4, Some(18.0), false),
    ];
    assert_eq!(
        super::whisper_tail_coverage_challenger(&pool, 1.0, 19.89),
        Some(1)
    );

    // Nothing reaches the progress margin: no round covered new audio, so the
    // ladder's own winner stands.
    let same_audio = [
        (0.4_f32, Some(19.5_f32), false),
        (0.4, Some(20.0), false),
        (0.4, Some(18.0), false),
    ];
    assert_eq!(
        super::whisper_tail_coverage_challenger(&same_audio, 1.0, 19.89),
        None
    );

    // A hotter round never challenges, however far it reaches: running to the
    // end of a window is exactly what a drifting high-temperature decode does.
    // This is the bonnie shape -- a garbled T=1.0 tail must not displace a
    // clean T=0.4 one that the ordinary race already preferred.
    let hotter_only = [(1.0_f32, Some(23.12_f32), false)];
    assert_eq!(
        super::whisper_tail_coverage_challenger(&hotter_only, 0.4, 19.89),
        None
    );
    // Against a hotter winner the same round is admissible.
    assert_eq!(
        super::whisper_tail_coverage_challenger(&hotter_only, 1.0, 19.89),
        Some(0)
    );

    // A collapsed round (no measurable span) cannot claim a tail even when it
    // places words furthest; the real-coverage round takes it instead.
    let collapsed_leads = [(0.4_f32, Some(24.9_f32), true), (0.4, Some(21.0), false)];
    assert_eq!(
        super::whisper_tail_coverage_challenger(&collapsed_leads, 1.0, 19.89),
        Some(1)
    );

    // An unplaceable round (no words) is skipped, not treated as frontier 0.
    let unplaceable = [(0.4_f32, None, false), (0.4, Some(23.12), false)];
    assert_eq!(
        super::whisper_tail_coverage_challenger(&unplaceable, 1.0, 19.89),
        Some(1)
    );

    // A tie keeps the earlier round, so pool order alone never decides.
    let tie = [(0.4_f32, Some(23.12_f32), false), (0.4, Some(23.12), false)];
    assert_eq!(
        super::whisper_tail_coverage_challenger(&tie, 1.0, 19.89),
        Some(0)
    );

    // An empty pool has no challenger.
    assert_eq!(
        super::whisper_tail_coverage_challenger(&[], 1.0, 19.89),
        None
    );
}

#[test]
fn tail_coverage_stub_admission_semantics() {
    // The re-race pool appends the guard-cut round-1 stub as a T=0 entry after
    // the clean rounds, and the challenger walk decides. Winner (a clean T=0
    // carry-less round) stopped at 26.80 s; the clean rounds sit short of the
    // tail while the stub's pre-trip placements run to 29.26 s -- the bibi
    // shape, where only the stub transcribed the repeated phrase the guard
    // cut. The stub's slot (last) must take the window.
    let mut pool: Vec<(f32, Option<f32>, bool)> =
        vec![(0.7_f32, Some(29.18_f32), false), (1.0, Some(28.9), false)];
    let stub_frontier = 29.26_f32;
    pool.push((0.0, Some(stub_frontier), false));
    let stub_index = pool.len() - 1;
    assert_eq!(
        super::whisper_tail_coverage_challenger(&pool, 0.0, 26.80),
        Some(stub_index),
        "the stub's strict frontier lead must beat the hot clean rounds"
    );

    // A clean round that reaches further than the stub keeps the window: the
    // stub only recovers a tail no clean round covered.
    let mut pool = vec![(0.4_f32, Some(29.9_f32), false)];
    pool.push((0.0, Some(stub_frontier), false));
    assert_eq!(
        super::whisper_tail_coverage_challenger(&pool, 0.4, 26.80),
        Some(0)
    );

    // A tie keeps the clean round: the stub is appended after the clean pool,
    // and the challenger walk only advances on a strict frontier win.
    let mut pool = vec![(0.4_f32, Some(stub_frontier), false)];
    pool.push((0.0, Some(stub_frontier), false));
    assert_eq!(
        super::whisper_tail_coverage_challenger(&pool, 0.4, 26.80),
        Some(0)
    );

    // The stub within the progress margin of the winner covers no new audio.
    let pool = [(0.0_f32, Some(27.1_f32), false)];
    assert_eq!(
        super::whisper_tail_coverage_challenger(&pool, 0.0, 26.80),
        None
    );

    // A stub-only pool (every temperature round truncated) still challenges:
    // the guard-cut slice is left to its own tail rescue, and the ladder is
    // its only rescue.
    let pool = [(0.0_f32, Some(stub_frontier), false)];
    assert_eq!(
        super::whisper_tail_coverage_challenger(&pool, 0.0, 26.80),
        Some(0)
    );
}

#[test]
fn tail_stub_claim_gate_shapes() {
    // bibi shape: a healthy winner leaves a small audible tail no clean
    // round transcribed, and the stub was cut mid-window (29.26 in 29.35)
    // holding the repeated phrase the guard looped on. The rescue exists for
    // exactly this; it must be admitted.
    assert!(super::whisper_tail_stub_may_claim(2.55, 29.26, 29.35));

    // The shortfall cap is inclusive: a shortfall at the bound is still a
    // small tail, not a broken winner.
    assert!(super::whisper_tail_stub_may_claim(
        super::WHISPER_LADDER_TAIL_STUB_MAX_SHORTFALL_SECONDS,
        29.26,
        29.35
    ));

    // Past the cap the winner is the broken side of the seam (claire 5.18,
    // gilbert 5.26, ali 6.79, tequila-uvr 14.31 and 23.01, lobster 13.18):
    // a degenerate-repeat stub's kept prefix cannot rescue that window, only
    // shorten it.
    for shortfall in [5.18_f32, 5.26, 6.79, 13.18, 14.31, 23.01] {
        assert!(
            !super::whisper_tail_stub_may_claim(shortfall, 29.26, 29.35),
            "shortfall {shortfall} s must be refused"
        );
    }

    // Frontier margin: 0.06 inside the window end is a real mid-phrase cut;
    // 0.04 inside and a frontier exactly on the end are the loop's
    // placements tiling to the slice end -- the tail claim is attention
    // drift.
    assert!(super::whisper_tail_stub_may_claim(2.55, 29.29, 29.35));
    assert!(!super::whisper_tail_stub_may_claim(2.55, 29.31, 29.35));
    assert!(!super::whisper_tail_stub_may_claim(2.55, 29.35, 29.35));

    // The gates are independent: a small shortfall does not excuse a pinned
    // frontier (ali/tequila shapes), and a stub cut mid-window does not
    // excuse a broken winner (lobster).
    assert!(!super::whisper_tail_stub_may_claim(0.01, 27.65, 27.65));
    assert!(!super::whisper_tail_stub_may_claim(13.18, 25.87, 28.85));
}

#[test]
fn token_stream_subsequence_shapes() {
    // In-order, non-contiguous: the longer stream carries everything the
    // shorter one says, in the same order, with more around it.
    let kept = vec![10u32, 20, 30];
    let other = vec![5u32, 10, 5, 20, 7, 30, 9];
    assert!(super::whisper_token_stream_is_subsequence(&kept, &other));

    // Order matters: the same tokens in a different order are a different
    // reading, not a superset.
    assert!(!super::whisper_token_stream_is_subsequence(
        &[30u32, 10],
        &[10, 30]
    ));

    // A drop anywhere fails: the subsequence is the content-preservation
    // guarantee, and losing one token defeats it.
    assert!(!super::whisper_token_stream_is_subsequence(
        &kept,
        &[10, 30]
    ));

    // Copies count positionally: two of a token need two in the other
    // stream, even with room around them.
    assert!(super::whisper_token_stream_is_subsequence(
        &[7u32, 7],
        &[7, 8, 7, 9]
    ));
    assert!(!super::whisper_token_stream_is_subsequence(
        &[7u32, 7],
        &[7, 8]
    ));

    // An empty kept stream is carried by anything.
    assert!(super::whisper_token_stream_is_subsequence(&[], &[1u32]));
    assert!(super::whisper_token_stream_is_subsequence(&[], &[]));
}

#[test]
fn stub_pool_refuses_a_short_clean_stub_that_would_drop_a_real_transcription() {
    // The bibi shape: the guard-tripped incumbent transcribed the whole window
    // (it lost only a short trailing loop to the guard: 110 kept of 120) and the
    // clean pool winner is a one-word stub, so adopting it drops real text.
    assert!(
        !super::whisper_ladder_stub_pool_may_replace(108, 110, 120, 2),
        "a one-word stub must not replace a full-window transcript"
    );

    // The ploomet shape: the incumbent's guard cut took most of what it emitted
    // (51 kept of 128), so it is a loop stub whatever lead-in it kept. No veto:
    // the recovery stands even though the challenger is thin.
    assert!(
        super::whisper_ladder_stub_pool_may_replace(4, 51, 128, 2),
        "a loop-dominated incumbent is a stub, not a transcript"
    );

    // A full transcript the challenger matches (or beats) on content still
    // changes hands -- the oregon shape, where the clean round holds the phrase
    // the guard-cut round lost.
    assert!(super::whisper_ladder_stub_pool_may_replace(40, 60, 70, 80));
    assert!(super::whisper_ladder_stub_pool_may_replace(40, 60, 70, 20));

    // Half the incumbent's content is the tie point; under it is a collapse.
    assert!(!super::whisper_ladder_stub_pool_may_replace(40, 60, 70, 19));

    // A pure loop stub salvaged nothing at all.
    assert!(super::whisper_ladder_stub_pool_may_replace(2, 30, 120, 0));

    // No per-token rows leaves the cut ratio undefined: stand down rather than
    // guess, so the re-race runs as it did before the veto.
    assert!(super::whisper_ladder_stub_pool_may_replace(108, 110, 0, 2));
}

#[test]
fn dominant_cycle_stripping_shapes() {
    // The jc shape: a *Squeak* cycle (5 tokens) x 3 interleaved with real
    // words -- the cycle is the dominant one and is stripped wholesale, the
    // real content survives.
    let squeak = [1853u32, 50, 1077, 514, 9];
    let real = [3301u32, 485, 634, 603, 1699, 309, 484];
    let mut tokens = Vec::new();
    tokens.extend_from_slice(&squeak);
    tokens.extend_from_slice(&squeak);
    tokens.extend_from_slice(&real);
    tokens.extend_from_slice(&squeak);
    let stripped = super::whisper_stream_without_dominant_cycle(&tokens);
    assert_eq!(stripped, real);

    // A single or double echo is emphatic speech, not a loop: nothing is
    // stripped.
    let mut two = Vec::new();
    for _ in 0..2 {
        two.extend_from_slice(&squeak);
    }
    two.extend_from_slice(&real);
    assert_eq!(super::whisper_stream_without_dominant_cycle(&two), two);

    // Single-token stutter holds only at the guard's own floor of 8.
    assert_eq!(
        super::whisper_stream_without_dominant_cycle(&[7u32; 8]),
        Vec::<u32>::new()
    );
    let five = [7u32; 5];
    assert_eq!(super::whisper_stream_without_dominant_cycle(&five), five);

    // A phrase repeated twice is a repeated line, not a loop.
    let phrase = [11u32, 12, 13, 14, 15, 16];
    let mut twice = Vec::new();
    for _ in 0..2 {
        twice.extend_from_slice(&phrase);
    }
    assert_eq!(super::whisper_stream_without_dominant_cycle(&twice), twice);

    // No repetition at all: unchanged.
    let distinct: Vec<u32> = (0..24).map(|i| i as u32).collect();
    assert_eq!(
        super::whisper_stream_without_dominant_cycle(&distinct),
        distinct
    );

    // Shorter input than the longest period: still checked down to n=1.
    let short = [9u32, 9, 9, 9, 9];
    assert_eq!(super::whisper_stream_without_dominant_cycle(&short), short);
}

fn head_skip_word(word: &str, start: f32, end: f32) -> crate::WordTimestamp {
    crate::WordTimestamp {
        speaker: None,
        word: word.to_string(),
        start,
        end,
        confidence: None,
    }
}

fn hole_word(word: &str, start: f32, end: f32, confidence: f32) -> crate::WordTimestamp {
    crate::WordTimestamp {
        speaker: None,
        word: word.to_string(),
        start,
        end,
        confidence: Some(confidence),
    }
}

#[test]
fn carry_head_skip_graft_aborts_leave_carried_decode_untouched() {
    // A `None` graft is the abort postcondition: the caller keeps the carried
    // words/text verbatim, exactly as the failed-re-decode, non-stop-reason
    // and missing-prompt paths do by never reaching the decision.
    let carried = vec![
        head_skip_word("Relax.", 6.02, 6.58),
        head_skip_word("You", 22.21, 23.39),
    ];
    // The ploomet slice-3 shape: the re-decode reproduces the carried skip,
    // so no re-decode word has its majority time before the carried first
    // word and there is nothing to graft.
    let reproduced = vec![
        head_skip_word("Relax.", 6.02, 6.58),
        head_skip_word("Relax.", 9.15, 10.55),
    ];
    assert!(whisper_carry_head_skip_graft(&carried, &reproduced, 6.02).is_none());
    // An empty re-decode grafts nothing.
    assert!(whisper_carry_head_skip_graft(&carried, &[], 6.02).is_none());
    // Pure punctuation/symbol stamps are DTW artifacts, not hole words.
    let stamps = vec![
        head_skip_word(".", 1.00, 1.20),
        head_skip_word("-", 2.00, 2.10),
    ];
    assert!(whisper_carry_head_skip_graft(&carried, &stamps, 6.02).is_none());
    // A word whose majority time sits exactly on the carried first word is
    // past the hole (strictly-before filter), not in it.
    let straddler = vec![head_skip_word("Relax.", 5.50, 6.50)];
    assert!(whisper_carry_head_skip_graft(&carried, &straddler, 6.00).is_none());
}

#[test]
fn carry_head_skip_graft_splices_only_pre_skip_words() {
    let carried = vec![
        head_skip_word("You", 22.21, 23.39),
        head_skip_word("deserve", 23.19, 24.89),
    ];
    let recovered = vec![
        head_skip_word("Wow!", 8.46, 8.79),
        head_skip_word("so", 9.05, 10.23),
        head_skip_word("heat", 22.50, 22.70),
    ];
    // The carried decode holds real words, so even a covering head earns a
    // head-only splice, never a wholesale swap — and the re-decode word at
    // the carried first word is not a hole word.
    match whisper_carry_head_skip_graft(&carried, &recovered, 22.21) {
        Some(WhisperCarryHeadSkipGraft::Splice { hole_words }) => {
            assert_eq!(
                hole_words
                    .iter()
                    .map(|word| word.word.as_str())
                    .collect::<Vec<_>>(),
                vec!["Wow!", "so"]
            );
        }
        other => panic!("expected a head-only splice, got {other:?}"),
    }
}

#[test]
fn carry_head_skip_graft_swaps_only_degenerate_covered_heads() {
    // Zero-width tag placements carry no real content after the skip, and the
    // re-decode starts far ahead of the carried first word: wholesale swap.
    let tags = vec![
        head_skip_word("*sad", 14.08, 14.08),
        head_skip_word("singing*", 15.66, 15.66),
    ];
    let covering = vec![
        head_skip_word("Rock", 1.06, 1.61),
        head_skip_word("lobster", 1.61, 2.64),
    ];
    assert!(matches!(
        whisper_carry_head_skip_graft(&tags, &covering, 14.08),
        Some(WhisperCarryHeadSkipGraft::Swap)
    ));
    // One real carried word anywhere keeps the conservative splice ...
    let mut mixed = vec![head_skip_word("You", 22.21, 23.39)];
    mixed.extend_from_slice(&tags);
    assert!(matches!(
        whisper_carry_head_skip_graft(&mixed, &covering, 22.21),
        Some(WhisperCarryHeadSkipGraft::Splice { .. })
    ));
    // ... as does a re-decode that starts its own late onset instead of
    // covering the skipped head (first word within 0.5 s of the carried one).
    let late_onset = vec![head_skip_word("Rock", 13.90, 14.20)];
    assert!(matches!(
        whisper_carry_head_skip_graft(&tags, &late_onset, 14.08),
        Some(WhisperCarryHeadSkipGraft::Splice { .. })
    ));
}

fn rms_frames_for(levels: &[(usize, usize, f32)], frame_count: usize) -> Vec<f32> {
    let mut frames = vec![0.0_f32; frame_count];
    for (lo, hi, level) in levels {
        frames[*lo..*hi]
            .iter_mut()
            .for_each(|frame| *frame = *level);
    }
    frames
}

#[test]
fn carry_interior_holes_gate_on_width_and_audibility() {
    // Words at an ordinary speech level with a 0.5 s audible gap, a 0.3 s
    // too-narrow gap and a 0.9 s silent gap: only the first is a hole.
    let words = vec![
        head_skip_word("This", 0.00, 1.00),
        head_skip_word("gap", 1.50, 2.00),
        head_skip_word("too-narrow", 2.30, 3.00),
        head_skip_word("silent", 3.90, 4.40),
    ];
    let frames = rms_frames_for(
        &[
            (0, 50, 0.5),
            (75, 100, 0.5),
            (115, 150, 0.5),
            (195, 220, 0.5),
            (50, 75, 0.45),
        ],
        220,
    );
    let holes = whisper_carry_interior_holes(&words, Some(&frames));
    assert_eq!(
        holes,
        vec![WhisperCarryHole {
            boundary: 0,
            lo: 1.0,
            hi: 1.5
        }]
    );
    // No RMS envelope: no holes, fail closed.
    assert!(whisper_carry_interior_holes(&words, None).is_empty());
}

#[test]
fn carry_interior_hole_graft_credits_words_to_their_holes() {
    let carried = vec![
        head_skip_word("Before.", 0.00, 1.00),
        head_skip_word("after", 3.00, 4.00),
        head_skip_word("more", 6.00, 7.00),
    ];
    let holes = vec![
        WhisperCarryHole {
            boundary: 0,
            lo: 1.0,
            hi: 3.0,
        },
        WhisperCarryHole {
            boundary: 1,
            lo: 4.0,
            hi: 6.0,
        },
    ];
    let recovered = vec![
        hole_word("is", 1.10, 1.60, 0.9),
        hole_word("like", 1.90, 2.40, 0.9),
        hole_word(".", 2.00, 2.30, 0.9),
        hole_word("a", 4.10, 4.40, 0.9),
        hole_word("lot", 4.50, 4.90, 0.9),
    ];
    let spliced = whisper_carry_interior_hole_graft(&carried, &recovered, &holes, None)
        .expect("the hole words splice into the carried list");
    let spliced_text: Vec<&str> = spliced
        .iter()
        .map(|word| word.word.as_str())
        .collect::<Vec<_>>();
    // Each recovered word lands between exactly the words that flank ITS
    // hole, in start order; the punctuation stamp is dropped.
    assert_eq!(
        spliced_text,
        vec!["Before.", "is", "like", "after", "a", "lot", "more"]
    );
    // A re-decode word whose majority time misses every hole window grafts
    // nothing.
    let unrelated = vec![hole_word("Nowhere", 8.00, 8.50, 0.9)];
    assert!(whisper_carry_interior_hole_graft(&carried, &unrelated, &holes, None).is_none());
    // Nothing at all: None means the caller keeps the carried decode.
    assert!(whisper_carry_interior_hole_graft(&carried, &[], &holes, None).is_none());
}

#[test]
fn carry_interior_hole_graft_skips_stretched_covered_words() {
    // A carried word whose span stretches over the hole's side swallows the
    // repeat run's text: when the re-decode reports that same text there,
    // the carried decode did not lose it, it stretched it -- skip.
    let carried = vec![
        head_skip_word("and", 1.63, 2.71),
        head_skip_word("narrow", 3.00, 3.50),
    ];
    let hole = WhisperCarryHole {
        boundary: 0,
        lo: 1.63,
        hi: 3.0,
    };
    // Majority 2.17 sits inside the stretched "and" ...
    assert!(
        whisper_carry_interior_hole_graft(
            &carried,
            &[hole_word("and", 1.70, 2.30, 0.9)],
            &[hole],
            None,
        )
        .is_none()
    );
    // ... but a DIFFERENT word under the same stretch is the recovery the
    // hole exists for: no text match means no cover.
    let spliced = whisper_carry_interior_hole_graft(
        &carried,
        &[hole_word("stupidity", 1.80, 2.40, 0.98)],
        &[hole],
        None,
    )
    .expect("different content under a stretched word is the lost speech");
    assert_eq!(spliced.len(), 3);
    assert_eq!(spliced[1].word, "stupidity");
    assert_eq!(spliced[2].word, "narrow");
}

#[test]
fn carry_interior_hole_graft_rejects_duplicate_restates() {
    // Same-content re-stamp: the re-decode re-times a word the carry already
    // stamped, so its span overlaps the carried stamp (the mikan "Puff" shape).
    // Width and confidence pass; the span overlap is what rejects it.
    let mikan = vec![
        head_skip_word("that?", 121.89, 122.13),
        head_skip_word("Puff", 125.37, 125.57),
    ];
    let mikan_hole = WhisperCarryHole {
        boundary: 0,
        lo: 122.13,
        hi: 125.37,
    };
    assert!(
        whisper_carry_interior_hole_graft(
            &mikan,
            &[hole_word("Puff", 125.11, 125.48, 0.9)],
            &[mikan_hole],
            None,
        )
        .is_none()
    );

    // Right-boundary echo: the re-decode re-times the right-boundary word
    // earlier into the gap (the malfina "Oh" at 335.42 ahead of the carried
    // "Oh" at 336.88): same content as the right boundary, placed before it,
    // no span overlap -- a re-stamp, not the speech the hole holds.
    let malfina = vec![
        head_skip_word("hurt.", 334.91, 335.83),
        head_skip_word("Oh", 336.88, 337.10),
    ];
    let malfina_hole = WhisperCarryHole {
        boundary: 0,
        lo: 335.83,
        hi: 336.88,
    };
    assert!(
        whisper_carry_interior_hole_graft(
            &malfina,
            &[hole_word("Oh", 335.42, 335.54, 0.96)],
            &[malfina_hole],
            None,
        )
        .is_none()
    );

    // Slot conflict: the re-decode misreads a normal (narrow) placed word with
    // different text (the rye "for" over the carried "four"); the graft's
    // majority sits inside that narrow placed word, so the carry already owns
    // the slot. A same-slot word under a STRETCHED placed word would be the
    // recovery, so this is gated on the placed word being narrow.
    let rye = vec![
        head_skip_word("know,", 336.50, 336.72),
        head_skip_word("four", 337.42, 337.71),
        head_skip_word("hour", 337.61, 338.12),
    ];
    let rye_hole = WhisperCarryHole {
        boundary: 0,
        lo: 336.72,
        hi: 337.42,
    };
    assert!(
        whisper_carry_interior_hole_graft(
            &rye,
            &[hole_word("for", 337.42, 337.69, 0.73)],
            &[rye_hole],
            None,
        )
        .is_none()
    );
}

#[test]
fn carry_interior_hole_graft_keeps_genuine_repeats() {
    // A same-content repeat that does NOT overlap the carried copy is the
    // speaker saying the word twice (phoebe's second "Stupidity" after the
    // carried "stupidity"): the carry caught the first, the re-decode the
    // second -- the duplicate gate must not swallow it.
    let phoebe = vec![
        head_skip_word("stupidity", 112.95, 114.07),
        head_skip_word("and", 115.63, 116.68),
        head_skip_word("ignorance", 116.61, 117.08),
    ];
    let phoebe_hole = WhisperCarryHole {
        boundary: 0,
        lo: 114.07,
        hi: 115.63,
    };
    let spliced = whisper_carry_interior_hole_graft(
        &phoebe,
        &[hole_word("Stupidity", 115.56, 116.07, 0.97)],
        &[phoebe_hole],
        None,
    )
    .expect("a non-overlapping repeat is new speech, not a duplicate");
    assert!(spliced.len() == 4);
    assert_eq!(spliced[0].word, "stupidity");
    assert_eq!(spliced[1].word, "Stupidity");
    assert_eq!(spliced[2].word, "and");
}

#[test]
fn carry_interior_hole_graft_credits_across_and_replaces_the_swallow_chain() {
    // The thanks "Two years ago" swallow: the gap opens in front of the
    // stamps the carried decode stretched over the jumped audio, so the lost
    // phrase sits UNDER the chain ("and", "wait"), not in the gap. The
    // credit window reaches across the chain; a stamp the graft fully
    // covers AND re-supplies (its content is again narrow, non-overlapping,
    // via the "and" at 3.60) is replaced by the recovery, while the "wait"
    // stamp that pokes past the graft's span stays.
    let carried = vec![
        head_skip_word("so.", 0.90, 1.20),
        head_skip_word("and", 2.10, 3.20),
        head_skip_word("wait", 3.30, 4.40),
        head_skip_word("there", 4.60, 4.90),
    ];
    let hole = WhisperCarryHole {
        boundary: 0,
        lo: 1.20,
        hi: 2.10,
    };
    let recovered = vec![
        hole_word("the", 1.30, 1.60, 0.9),
        hole_word("crowd", 2.40, 2.80, 0.9),
        hole_word("and", 3.60, 3.95, 0.9),
        // The re-decode's own restamp of the stretched word it under-covers:
        // same content overlapping the carried "wait" is a duplicate, not
        // the speech the hole holds.
        hole_word("wait", 3.95, 4.25, 0.9),
    ];
    let spliced = whisper_carry_interior_hole_graft(&carried, &recovered, &[hole], None)
        .expect("the chain words credit to the hole");
    let spliced_text: Vec<&str> = spliced
        .iter()
        .map(|word| word.word.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        spliced_text,
        vec!["so.", "the", "crowd", "and", "wait", "there"]
    );
    // The replaced stamp is the carried stretch; the recovered words carry
    // its span at their own narrow placements.
    assert_eq!(spliced[4].word, "wait");
    assert_eq!(spliced[4].start, 3.30);
    assert!((spliced[3].end - 3.95).abs() < 1.0e-4);
}

#[test]
fn carry_interior_hole_graft_keeps_chain_stamps_the_graft_cannot_resupply() {
    // Fail-open on content: a chain stamp fully inside the graft's span but
    // whose text the graft does not supply stays -- deleting it would lose
    // text the recovery does not own.
    let carried = vec![
        head_skip_word("so.", 0.90, 1.20),
        head_skip_word("and", 2.10, 3.20),
        head_skip_word("there", 4.60, 4.90),
    ];
    let hole = WhisperCarryHole {
        boundary: 0,
        lo: 1.20,
        hi: 2.10,
    };
    let recovered = vec![
        hole_word("the", 1.30, 1.60, 0.9),
        hole_word("a", 2.05, 2.25, 0.9),
        hole_word("of", 2.30, 2.60, 0.9),
        hole_word("this", 2.65, 3.25, 0.9),
    ];
    let spliced = whisper_carry_interior_hole_graft(&carried, &recovered, &[hole], None)
        .expect("the covered-but-unsupplied stamp survives");
    let spliced_text: Vec<&str> = spliced
        .iter()
        .map(|word| word.word.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        spliced_text,
        vec!["so.", "the", "a", "of", "this", "and", "there"]
    );
}

#[test]
fn carry_interior_hole_graft_keeps_chain_stamps_past_the_graft_span() {
    // Fail-open on coverage: a chain stamp the graft's span does not reach
    // stays, whatever its text.
    let carried = vec![
        head_skip_word("so.", 0.90, 1.20),
        head_skip_word("and", 2.10, 3.20),
        head_skip_word("there", 4.60, 4.90),
    ];
    let hole = WhisperCarryHole {
        boundary: 0,
        lo: 1.20,
        hi: 2.10,
    };
    let spliced = whisper_carry_interior_hole_graft(
        &carried,
        &[hole_word("the", 1.30, 1.60, 0.9)],
        &[hole],
        None,
    )
    .expect("the chain stamp outside the graft span survives");
    let spliced_text: Vec<&str> = spliced
        .iter()
        .map(|word| word.word.as_str())
        .collect::<Vec<_>>();
    assert_eq!(spliced_text, vec!["so.", "the", "and", "there"]);
}

#[test]
fn carry_interior_hole_graft_declines_chain_reach_without_gap_credit() {
    // The malfina "bi-mon"/"bisexual-mon" seam: the gap holds nothing the
    // re-decode can recover (its only in-gap word is low-confidence fill),
    // and the re-decode restamps the chain's wide words with the SAME
    // content (duplicates) before adding a confident misreading ("mine")
    // UNDER an already-stamped chain word. No gap credit, so no swallow
    // reach: crediting under the chain would emit the stamped audio a
    // second time, and the whole graft aborts, keeping the carried decode.
    let carried = vec![
        head_skip_word("bi-mon!", 17.25, 18.32),
        head_skip_word("Happy", 19.07, 20.29),
        head_skip_word("bisexual-mon!", 20.23, 21.49),
        head_skip_word("*laughs*", 21.47, 23.07),
    ];
    let hole = WhisperCarryHole {
        boundary: 0,
        lo: 18.32,
        hi: 19.07,
    };
    let recovered = vec![
        // The re-decode's only in-gap attempt is confidence-rejected fill;
        // the wide chain words are restamped with their same content (the
        // dedupe rejects them) ...
        hole_word("mine", 17.93, 18.76, 0.40),
        hole_word("happy", 19.11, 19.88, 0.90),
        hole_word("bisexual", 19.78, 20.48, 0.90),
        // ... so this confident word sitting UNDER the stamped
        // "bisexual-mon!" is a re-reading of already-stamped audio, not the
        // speech the hole holds.
        hole_word("mine", 20.67, 21.34, 0.64),
    ];
    assert!(whisper_carry_interior_hole_graft(&carried, &recovered, &[hole], None).is_none());

    // The SAME re-decode with a real gap recovery passes: the swallow is
    // confirmed by the gap credit, the reach fires, and the "mine"
    // re-reading is grafted fail-open like any other chain word.
    let recovered = vec![
        hole_word("month", 18.40, 18.90, 0.90),
        hole_word("mine", 17.93, 18.76, 0.40),
        hole_word("happy", 19.11, 19.88, 0.90),
        hole_word("bisexual", 19.78, 20.48, 0.90),
        hole_word("mine", 20.67, 21.34, 0.64),
    ];
    let spliced = whisper_carry_interior_hole_graft(&carried, &recovered, &[hole], None)
        .expect("a gap credit confirms the swallow and opens the reach");
    let spliced_text: Vec<&str> = spliced
        .iter()
        .map(|word| word.word.as_str())
        .collect::<Vec<_>>();
    assert_eq!(
        spliced_text,
        vec![
            "bi-mon!",
            "month",
            "mine",
            "Happy",
            "bisexual-mon!",
            "*laughs*"
        ]
    );
}

#[test]
fn carry_interior_hole_graft_declines_unconfirmed_chain_with_empty_gap() {
    // The lobster "Incluency Robin!" seam: sung wide words after the gap,
    // none of which the re-decode restamps with the same content -- but the
    // gap yields no recovery either (its lone attempt is low-confidence
    // fill), so the wide words are just wide words, and the re-decode's
    // "blue and sea" under them is a second reading of the same audio the
    // carry already stamped.
    let carried = vec![
        head_skip_word("catfish!", 11.53, 12.43),
        head_skip_word("Incluency", 13.21, 14.30),
        head_skip_word("Robin!", 14.20, 15.37),
        head_skip_word("Watch", 15.67, 16.46),
    ];
    let hole = WhisperCarryHole {
        boundary: 0,
        lo: 12.43,
        hi: 13.21,
    };
    let recovered = vec![
        // The gap's lone re-decode attempt fails the confidence floor ...
        hole_word("He's", 13.09, 13.80, 0.50),
        // ... and these narrow words sit under the wide stamped chain,
        // which the re-decode never restamps with the same content.
        hole_word("blue", 13.74, 13.97, 0.56),
        hole_word("and", 13.87, 14.17, 0.91),
        hole_word("sea", 14.07, 14.51, 0.98),
    ];
    assert!(whisper_carry_interior_hole_graft(&carried, &recovered, &[hole], None).is_none());
}

#[test]
fn carry_interior_hole_graft_demands_audio_support() {
    // A recovered word stamped into the hole's PAUSE air (loop filler the
    // re-decode itself produced) sits orders of magnitude below the placed
    // words' surface level and is rejected, while a stamp over real speech
    // clears the same deficit gate.
    let carried = vec![
        head_skip_word("Before.", 0.00, 1.00),
        head_skip_word("after", 3.00, 3.50),
    ];
    let hole = WhisperCarryHole {
        boundary: 0,
        lo: 1.0,
        hi: 3.0,
    };
    // Frames: words at 0.10 over [0, 3.5s) (50 frames/s), a loud first
    // half of the gap and a near-silent pause around the ghost word.
    let frames = rms_frames_for(
        &[
            (0, 50, 0.10),
            (150, 175, 0.10),
            (50, 110, 0.09),
            (116, 130, 0.005),
        ],
        175,
    );
    let ghost = hole_word("It...", 2.30, 2.60, 0.9);
    let real = hole_word("stupidity", 2.10, 2.40, 0.9);
    assert!(
        whisper_carry_interior_hole_graft(
            &carried,
            std::slice::from_ref(&ghost),
            &[hole],
            Some(&frames)
        )
        .is_none()
    );
    let spliced =
        whisper_carry_interior_hole_graft(&carried, &[ghost.clone(), real], &[hole], Some(&frames))
            .expect("the supported word survives the ghost's rejection");
    assert_eq!(spliced.len(), 3);
    assert_eq!(spliced[1].word, "stupidity");
}

#[test]
fn carry_interior_hole_graft_rejects_stretched_and_unconfident_recoveries() {
    // The re-decode's own stretched stamp over the hole is its copy of the
    // carried decode's swallow (a wide "performed token", not the narrow
    // lost word); its low-probability filler is loop noise. The lost word is
    // narrow and confident.
    let carried = vec![
        head_skip_word("Before.", 0.00, 1.00),
        head_skip_word("after", 3.00, 3.50),
    ];
    let hole = WhisperCarryHole {
        boundary: 0,
        lo: 1.0,
        hi: 3.0,
    };
    // A 1.6 s re-decode stamp centered in the window: rejected by width.
    let stretched = hole_word("one.", 1.30, 2.90, 0.99);
    assert!(whisper_carry_interior_hole_graft(&carried, &[stretched], &[hole], None).is_none());
    // A confident narrow word grafted where a fill would sit: width decides.
    let recovered = vec![
        hole_word("one.", 0.80, 2.40, 0.99),
        hole_word("is", 2.10, 2.40, 0.90),
    ];
    let spliced = whisper_carry_interior_hole_graft(&carried, &recovered, &[hole], None)
        .expect("the confident narrow stamp survives");
    assert_eq!(
        spliced.iter().map(|w| w.word.as_str()).collect::<Vec<_>>(),
        vec!["Before.", "is", "after"]
    );
    // A narrow loop filler: rejected by confidence.
    let filler = hole_word("Mhm.", 2.30, 2.60, 0.31);
    assert!(whisper_carry_interior_hole_graft(&carried, &[filler], &[hole], None).is_none());
    // No confidence evidence at all fails the floor (withheld, not guessed).
    let unprobable = head_skip_word("is", 2.10, 2.40);
    assert!(whisper_carry_interior_hole_graft(&carried, &[unprobable], &[hole], None).is_none());
}

#[test]
fn carry_normalized_word_units_split_merged_stamps() {
    assert_eq!(
        whisper_carry_normalized_word_units("heart...the"),
        vec!["heart".to_string(), "the".to_string()]
    );
    assert_eq!(
        whisper_carry_normalized_word_units("I,"),
        vec!["i".to_string()]
    );
    assert!(whisper_carry_normalized_word_units("?!").is_empty());
}

#[test]
fn modal_word_bigram_counts_the_hook_phrase_case_insensitively() {
    // The coming hook, placed 3x with mixed case/punctuation: the modal phrase
    // is the ("dont","stop") bigram at 3 occurrences, which is what the
    // guard-trip race compares against the stub's modal phrase (same-phrase
    // gate -- a challenger looping a different phrase must not inherit the
    // stub's copy-count defense).
    let words = [
        "and", "they", "don't", "stop", "coming", "and", "they", "Don't", "stop", "coming", "and",
        "they", "don't", "Stop", "coming",
    ]
    .iter()
    .enumerate()
    .map(|(i, word)| head_skip_word(word, i as f32, i as f32 + 0.5))
    .collect::<Vec<_>>();
    let modal = modal_normalized_word_bigram(&words).expect("the hook repeats");
    assert_eq!(modal.1, 3);
    assert!(
        modal.0 == ("dont".to_string(), "stop".to_string())
            || modal.0 == ("stop".to_string(), "coming".to_string())
            || modal.0 == ("and".to_string(), "they".to_string())
            || modal.0 == ("they".to_string(), "dont".to_string()),
        "modal bigram is one of the hook's own links, got {:?}",
        modal.0
    );
    // A non-repeating confabulation (the tequila slice shape: diverse filler
    // around one true word) has no modal phrase, so the race passes it
    // through to the raw span verdict instead of defending the stub.
    let filler = [
        "heat", "can", "be", "ear", "high", "Tequila", "Fe", "kitchen",
    ]
    .iter()
    .enumerate()
    .map(|(i, word)| head_skip_word(word, i as f32, i as f32 + 0.5))
    .collect::<Vec<_>>();
    assert_eq!(modal_normalized_word_bigram(&filler), None);
    // A single content word is not a loop either.
    assert_eq!(
        modal_normalized_word_bigram(&[head_skip_word("Music.", 0.0, 1.0)]),
        None
    );
    // Ties break deterministically (lexicographically greatest): a hook loop
    // ties its internal links at the same count on every stub, so the gate
    // must not pick among them per-process-randomly.
    let tied = ["a", "b", "a", "b", "b", "a"]
        .iter()
        .enumerate()
        .map(|(i, word)| head_skip_word(word, i as f32, i as f32 + 0.5))
        .collect::<Vec<_>>();
    assert_eq!(
        modal_normalized_word_bigram(&tied),
        Some((("b".to_string(), "a".to_string()), 2))
    );
    assert_eq!(
        modal_normalized_word_bigram(&tied),
        modal_normalized_word_bigram(&tied),
        "modal phrase is stable across calls"
    );
}

#[test]
fn placed_frontier_ignores_zero_width_tail_words() {
    let words = vec![
        head_skip_word("real", 10.0, 11.0),
        head_skip_word("*Sigh*", 22.05, 22.05),
        head_skip_word("*Sigh*", 22.05, 22.05),
    ];
    assert_eq!(
        super::whisper_ladder_placed_frontier(&words),
        Some(11.0),
        "a loop that pinned zero-width words to the window end must not claim it"
    );
    let all_zero = vec![
        head_skip_word("*Sigh*", 22.05, 22.05),
        head_skip_word("*S*", 22.05, 22.05),
    ];
    assert_eq!(
        super::whisper_ladder_placed_frontier(&all_zero),
        None,
        "a round whose placements all cover no audio reports no frontier"
    );
}

fn guard_trip_repeat(first: &str, second: &str, count: usize) -> Option<((String, String), usize)> {
    Some(((first.to_string(), second.to_string()), count))
}

#[test]
fn guard_trip_race_denies_a_same_loop_under_transcription() {
    // coming slice 1 (measured): the 12-copy hook stub against the clean
    // T=1.0 round's 3 copies. Same phrase, shorter frontier, fewer copies --
    // the hand would trade placed loop copies for fewer. The standing-stub
    // gate does not change the verdict: the stub stands and even without the
    // escape the under-transcribed same-phrase round is denied on `exceeds`.
    for standing_stub_gate in [false, true] {
        let terms = whisper_ladder_guard_trip_race_terms(
            Some(26.75),
            Some(17.912),
            guard_trip_repeat("they", "dont", 12),
            guard_trip_repeat("they", "dont", 3),
            Some(22.078),
            Some(23.183),
            Some(6),
            26.75,
            standing_stub_gate,
        );
        assert!(
            terms.deny,
            "coming slice 1 must keep its stub (gate={standing_stub_gate})"
        );
    }
}

#[test]
fn guard_trip_race_passes_content_disagreement_through() {
    // tequila music slice (measured): the 5-copy "music" stub against
    // non-repeating filler on a zero-span tie. Different content, no coverage
    // verdict -- the raw span race stays the arbiter. No `exceeds`, so the
    // standing-stub gate has nothing to act on either way.
    for standing_stub_gate in [false, true] {
        let terms = whisper_ladder_guard_trip_race_terms(
            Some(27.719),
            Some(24.52),
            guard_trip_repeat("music", "music", 5),
            None,
            Some(0.0),
            Some(0.0),
            Some(2),
            30.0,
            standing_stub_gate,
        );
        assert!(
            !terms.deny,
            "tequila must defer to the raw race (gate={standing_stub_gate})"
        );
    }
}

#[test]
fn guard_trip_race_passes_a_tail_abandoning_stutter_stub_through() {
    // oregon slice 2 (measured): the 11-copy "howdy" stub pins only 4.3 s of
    // a 6.3 s window and tripped on a 3-token stutter cycle. No standing, no
    // phrase scale -- keeping it once cascaded into a pool-race hallucination.
    // The standing-stub gate cannot fire (the stub abandons its tail), so the
    // verdict holds in both modes.
    for standing_stub_gate in [false, true] {
        let terms = whisper_ladder_guard_trip_race_terms(
            Some(4.332),
            Some(4.332),
            guard_trip_repeat("howdy", "howdy", 11),
            None,
            Some(0.0),
            Some(0.0),
            Some(3),
            6.33,
            standing_stub_gate,
        );
        assert!(
            !terms.stub_phrase_scale,
            "a 3-token trip cycle is stutter scale, not phrase scale"
        );
        assert!(
            !terms.deny,
            "oregon must defer to the raw race (gate={standing_stub_gate})"
        );
    }
}

#[test]
fn guard_trip_race_denies_zero_span_filler_off_a_standing_end_card() {
    // claire end-card slice (measured): the 12-copy end-card stub claims the
    // whole window against a non-repeating zero-span confabulation. The
    // length tie-break must never take a standing phrase-scale stub's window
    // on text length. No `exceeds` on a zero-span pair, so the standing-stub
    // gate leaves the tie-branch verdict untouched.
    for standing_stub_gate in [false, true] {
        let terms = whisper_ladder_guard_trip_race_terms(
            Some(28.05),
            Some(28.05),
            guard_trip_repeat("well", "be", 12),
            None,
            Some(0.0),
            Some(0.0),
            Some(10),
            28.05,
            standing_stub_gate,
        );
        assert!(terms.stub_stands, "end-card stub claims its window");
        assert!(terms.stub_phrase_scale, "10-token cycle is phrase scale");
        assert!(
            terms.deny,
            "claire must keep its stub (gate={standing_stub_gate})"
        );
    }
}

#[test]
fn standing_stub_gate_denies_a_covering_challenger_over_a_standing_stub() {
    // lobster-uvr slice 1 (measured): the guard-cut narration stub, whose
    // loop-inflated span is 19.812 s and whose placed words reach the 26.87 s
    // window end, against the T=0.7 round's 20.797 s span -- a 0.985 s excess
    // measured against the inflated baseline. Old behavior let that round take
    // the window on the content-disagreement escape (a later round then beat IT
    // on the length tie-break and the narration survived no round); with the
    // gate the standing stub yields only to its own loop extended.
    let terms_gated = whisper_ladder_guard_trip_race_terms(
        Some(26.87),
        Some(16.178),
        guard_trip_repeat("rock", "lobster", 12),
        None,
        Some(19.812),
        Some(20.797),
        Some(3),
        26.87,
        true,
    );
    assert!(terms_gated.stub_stands, "narration stub claims its window");
    assert!(
        terms_gated.exceeds,
        "the span excess is real relative to the inflated stub"
    );
    assert!(
        !terms_gated.content_disagreement,
        "the gate voids the escape"
    );
    assert!(terms_gated.deny, "the standing stub keeps the window");
    // The same measured hand under the pre-gate rule is what let the tiling
    // rounds through on this clip.
    let terms_ungated = whisper_ladder_guard_trip_race_terms(
        Some(26.87),
        Some(16.178),
        guard_trip_repeat("rock", "lobster", 12),
        None,
        Some(19.812),
        Some(20.797),
        Some(3),
        26.87,
        false,
    );
    assert!(
        !terms_ungated.deny,
        "the pre-gate rule passed this hand through"
    );
}

#[test]
fn standing_stub_gate_denies_a_different_loop_tiling_over_a_standing_stub() {
    // lobster-uvr slice 1 (measured): the T=1.0 filler round -- "All good.
    // ...five, five, five, five, ...qua lof." -- repeats its own 3-copy
    // ("five","five") loop while tiling the window its cross-attention spread
    // measures at 20.547 s. Its loop is not the stub's, so the old rule read
    // it as content disagreement and let it win the ladder on span alone.
    let terms_gated = whisper_ladder_guard_trip_race_terms(
        Some(26.87),
        Some(26.87),
        guard_trip_repeat("rock", "lobster", 12),
        guard_trip_repeat("five", "five", 3),
        Some(19.812),
        Some(20.547),
        Some(3),
        26.87,
        true,
    );
    assert!(terms_gated.exceeds);
    assert!(
        !terms_gated.same_phrase,
        "the filler round loops on its own phrase"
    );
    assert!(
        terms_gated.deny,
        "a standing stub is not taken by foreign tiling"
    );
    let terms_ungated = whisper_ladder_guard_trip_race_terms(
        Some(26.87),
        Some(26.87),
        guard_trip_repeat("rock", "lobster", 12),
        guard_trip_repeat("five", "five", 3),
        Some(19.812),
        Some(20.547),
        Some(3),
        26.87,
        false,
    );
    assert!(
        !terms_ungated.deny,
        "the pre-gate rule let the foreign loop through"
    );
}

#[test]
fn standing_stub_gate_keeps_the_escape_for_a_tail_abandoning_stub() {
    // lobster-uvr slice (measured): the "I'm ready. Rock" stub places its
    // words to 12.73 s of a 30 s window -- it abandons the tail -- against a
    // challenger whose real content reaches 12.051 s of span. The escape's
    // job is exactly this case, and the gate must leave it alone.
    for standing_stub_gate in [false, true] {
        let terms = whisper_ladder_guard_trip_race_terms(
            Some(12.73),
            Some(8.077),
            guard_trip_repeat("rock", "rock", 4),
            None,
            Some(9.624),
            Some(12.051),
            Some(2),
            30.0,
            standing_stub_gate,
        );
        assert!(!terms.stub_stands, "the stub does not reach its window end");
        assert!(terms.exceeds, "the challenger genuinely covers more audio");
        assert!(
            !terms.deny,
            "the escape still passes the challenger (gate={standing_stub_gate})"
        );
    }
}

#[test]
fn standing_stub_gate_passes_a_same_loop_extension() {
    // The trifecta is the one hand a standing stub takes even under the gate:
    // the same phrase, a covering frontier, and no fewer copies than the stub
    // carries -- a true extension of its own loop rather than a re-tile of the
    // window.
    for standing_stub_gate in [false, true] {
        let terms = whisper_ladder_guard_trip_race_terms(
            Some(26.87),
            Some(26.87),
            guard_trip_repeat("rock", "lobster", 12),
            guard_trip_repeat("rock", "lobster", 13),
            Some(19.812),
            Some(20.493),
            Some(3),
            26.87,
            standing_stub_gate,
        );
        assert!(
            terms.same_phrase && terms.frontier_covers && terms.copies_not_lower,
            "fixture is a same-loop extension"
        );
        assert!(
            !terms.deny,
            "a same-loop extension takes the window (gate={standing_stub_gate})"
        );
    }
}

#[test]
fn standing_stub_gate_env_reads_default_on() {
    use crate::test_process_env::with_test_process_env;

    const KEY: &str = "OPENASR_WHISPER_LADDER_STANDING_STUB_GATE";
    let unset = with_test_process_env([(KEY, None)], || {
        super::whisper_ladder_standing_stub_gate_enabled()
    });
    assert!(unset, "the gate defaults on when the env var is unset");
    for value in ["1", "on", "true", "yes"] {
        let on = with_test_process_env([(KEY, Some(value.into()))], || {
            super::whisper_ladder_standing_stub_gate_enabled()
        });
        assert!(on, "truthy value {value} keeps the gate on");
    }
    for value in ["0", "off", "false", "no", ""] {
        let off = with_test_process_env([(KEY, Some(value.into()))], || {
            super::whisper_ladder_standing_stub_gate_enabled()
        });
        assert!(
            !off,
            "falsy value {value:?} restores the pre-refinement gate"
        );
    }
}

#[test]
fn standing_stub_gate_still_denies_a_lower_copy_same_loop() {
    // lobster-uvr slice 1 (measured), the T=0.4 round: the correct narration
    // plus 5 copies of the hook against the stub's 12 pre-trip copies. The
    // copies defense is unchanged by the gate -- the extra loop copies sit
    // over the window's unvoiced tail, so the stub's kept narration stands.
    for standing_stub_gate in [false, true] {
        let terms = whisper_ladder_guard_trip_race_terms(
            Some(26.87),
            Some(26.87),
            guard_trip_repeat("rock", "lobster", 12),
            guard_trip_repeat("rock", "lobster", 5),
            Some(19.812),
            Some(20.493),
            Some(3),
            26.87,
            standing_stub_gate,
        );
        assert!(
            terms.deny,
            "fewer loop copies never take the stub (gate={standing_stub_gate})"
        );
    }
}

#[test]
fn large_cuda_server_request_shares_one_pack_before_batch_checkout() {
    let large = WhisperUnifiedRuntimeGeometry {
        decoder_layers: 32,
        decoder_hidden_size: 1280,
        tensor_storage_bytes: Some(3_090_000_000),
    };
    let cuda = Some(ExecutionProvider::Cuda);
    assert!(prefer_shared_cuda_weights(true, cuda, large));
    assert!(!prefer_shared_cuda_weights(false, cuda, large));
    for other in [
        None,
        Some(ExecutionProvider::Vulkan),
        Some(ExecutionProvider::Hip),
    ] {
        assert!(!prefer_shared_cuda_weights(true, other, large));
    }
    for bytes in [None, Some(960_000_000)] {
        assert!(!prefer_shared_cuda_weights(
            true,
            cuda,
            WhisperUnifiedRuntimeGeometry {
                tensor_storage_bytes: bytes,
                ..large
            }
        ));
    }
}
