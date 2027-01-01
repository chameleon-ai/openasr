use super::alignment_tokenizer::{CohereV2AlignmentTokenizer, CohereV2DecoderTokenizer};
use super::runtime_contract::{CohereV2ExecutionMetadata, parse_cohere_v2_execution_metadata};
use crate::audio::nemo_filterbank::{FE_MEL_FB, FE_WINDOW, NemoFilterbankPlan, load_frontend_plan};
use crate::ggml_runtime::{GgufRuntimeSourcePreflight, build_runtime_tensor_reader_from_preflight};
use crate::models::oasr_metadata::TOKENIZER_GGML_MERGES_KEY;
use crate::models::prepared_runtime_cache::{
    HostNeutralPreparedRuntime, PreparedRuntimeQuoteBuilder, PreparedRuntimeQuoteContext,
    SystemMemoryMaterialization,
};
use crate::models::system_memory_owner::{
    SystemMemoryAllocationQuote, SystemMemoryCapacity, SystemMemoryOwnerError,
};
use crate::nn::cohere_bpe::CohereTranscribeTokenizer;

/// Only host-side state belongs in the content-keyed prepared cache. The graph
/// runner loads model weights through the shared physical-lane weight owner.
#[derive(Debug, Clone)]
pub(super) struct PreparedRuntime {
    pub(super) metadata: CohereV2ExecutionMetadata,
    pub(super) frontend: NemoFilterbankPlan,
    pub(super) tokenizer: CohereTranscribeTokenizer,
    pub(super) alignment_tokenizer: Option<CohereV2AlignmentTokenizer>,
    pub(super) decoder_bpe: Option<CohereV2DecoderTokenizer>,
}

impl PreparedRuntime {
    pub(super) fn load(preflight: &GgufRuntimeSourcePreflight) -> Result<Self, String> {
        let metadata =
            parse_cohere_v2_execution_metadata(preflight.metadata()).map_err(|e| e.to_string())?;
        let reader =
            build_runtime_tensor_reader_from_preflight(preflight).map_err(|e| e.to_string())?;
        let frontend = load_frontend_plan(
            &reader,
            metadata.n_fft,
            metadata.hop_length,
            metadata.win_length,
            metadata.sample_rate_hz,
            metadata.n_mels,
        )
        .map_err(|e| e.to_string())?;
        let tokenizer = CohereTranscribeTokenizer::from_gguf_metadata(preflight.metadata())
            .map_err(|e| e.to_string())?;
        let alignment_tokenizer = if metadata.alignment.is_some() {
            Some(
                CohereV2AlignmentTokenizer::from_gguf_metadata(preflight.metadata())
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        // Published packs carry dense decoder tokens but no decoder merges.
        // Without merges exact CJK token timestamps are unavailable and the
        // executor degrades to no words for CJK transcripts.
        let decoder_bpe = if preflight
            .metadata()
            .get_string_array(TOKENIZER_GGML_MERGES_KEY)
            .is_some()
        {
            Some(
                CohereV2DecoderTokenizer::from_gguf_metadata(preflight.metadata())
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        Ok(Self {
            metadata,
            frontend,
            tokenizer,
            alignment_tokenizer,
            decoder_bpe,
        })
    }
}

impl SystemMemoryMaterialization for PreparedRuntime {
    fn retained_system_memory_bytes(&self) -> Result<u64, String> {
        let mut bytes = SystemMemoryCapacity::default();
        bytes.add(
            self.frontend.retained_system_memory_bytes()?,
            "Cohere v2 frontend",
        )?;
        bytes.add(
            self.tokenizer.retained_system_memory_bytes()?,
            "Cohere v2 tokenizer",
        )?;
        if let Some(alignment) = &self.alignment_tokenizer {
            let text_bytes = alignment
                .merges()
                .iter()
                .map(|merge| merge.left.len() + merge.right.len() + merge.output.len())
                .sum::<usize>() as u64;
            bytes.add(
                text_bytes
                    + alignment.vocab_len() as u64 * (alignment.merges().len() as u64 * 48 + 32),
                "Cohere v2 alignment tokenizer",
            )?;
        }
        Ok(bytes.finish())
    }
}

impl HostNeutralPreparedRuntime for PreparedRuntime {
    fn system_memory_quote(
        context: PreparedRuntimeQuoteContext<'_>,
        content_id: &str,
    ) -> Result<SystemMemoryAllocationQuote, SystemMemoryOwnerError> {
        let mut quote = PreparedRuntimeQuoteBuilder::new::<Self>(content_id);
        quote.add_tokenizer_metadata(context.metadata, true)?;
        quote.add_tensor_f32(context.tensor_index, FE_MEL_FB)?;
        quote.add_tensor_f32(context.tensor_index, FE_WINDOW)?;
        quote.finish()
    }
}
