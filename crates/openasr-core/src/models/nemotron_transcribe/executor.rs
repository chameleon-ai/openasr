//! `GgmlAsrViewExecutor` implementation for nemotron-transcribe: wires the
//! pipeline (`frontend` -> `encoder_graph` -> `prompt` -> `decoder_graph`
//! resident session -> shared greedy-decode driver -> `tokenizer`) against a
//! real `.oasr` pack through typed, already-open runtime views.
//!
//! Scope of this bring-up pass:
//! - file-transcribe (offline) path: near-digital silence gate -> frontend ->
//!   PE encoder (ASR expert + Sortformer speaker branch + fusion) -> NoPE
//!   nemotron_h_moe trunk (Mamba-2/MoE/attention) -> shared greedy driver ->
//!   verbatim transcript. The speaker branch runs as part of the fused PE
//!   encoder (single-window path); the decode-mode diarize prompt is wired
//!   but the transcript keeps the raw `<spk:N>` tags.
//! - word timestamps: the ASR expert's post-`final_norm` states are tapped,
//!   the CTC head (`ctc_head`) runs them on the 40 ms grid, and the ported
//!   host aligner (`ctc_align` + `ctc_spm`) produces `Segment.words` when
//!   `request_options.word_timestamps` is set.
//! - in-decoder speaker ids remain unverified.
//! - streaming: the shared snapshot streaming driver re-runs this same
//!   offline pass over the growing buffer (registration completeness; no
//!   streaming-tuned latency claim).

use std::borrow::Cow;
use std::sync::Arc;

use thiserror::Error;

use super::ctc_align::{
    AlignmentConfig, AlignmentInputs, align_record, alignment_targets, clean_sot_transcript,
    public_words, timestamp_prior_weight,
};
use super::ctc_head::{
    CTC_BLANK_ID, CTC_D_MODEL, CTC_UPSAMPLING, CTC_VOCAB_SIZE, CtcHeadRuntime, bf16_round,
};
use super::ctc_spm::CtcSpm;
use super::decode_executor::NemotronDecodeScratch;
use super::decode_executor::NemotronTranscribeDecodeSession;
use super::decode_executor::NemotronTranscribeResidentAudioDecodeStepExecutor;
use super::decoder_graph::NemotronTranscribeDecoderRuntime;
use super::encoder_graph::NemotronTranscribeEncoderRuntime;
use super::frontend::{NemotronMelFeatures, NemotronMelFrontend, NemotronMelFrontendError};
use super::prompt::{self, NemotronTranscribePromptError};
use super::runtime_contract::NemotronTranscribeRuntimeContractError;
use super::tokenizer::NemotronTranscribeTokenizer;

use crate::api::backend::{Segment, Transcription, TranscriptionTask};
use crate::ggml_runtime::{GgmlCpuGraphBackend, GgufRuntimeSourcePreflight};
use crate::models::admitted_pinned_runtime_actor_pool::{
    AdmittedPinnedRuntimeActorCheckoutPool, AdmittedPinnedRuntimeActorCheckoutPoolLimits,
    PinnedRuntimeActorCheckout, PinnedRuntimeActorError,
};
use crate::models::decode_policy_component_registry::{
    BuiltinSeq2SeqDecodePolicyConfigInput, run_builtin_seq2seq_decode_policy,
};
use crate::models::ggml_asr_executor::{
    GgmlAsrExecutionError, GgmlAsrExecutionResult, GgmlAsrExecutionViewRequest,
    GgmlAsrPreparedAudioView, GgmlAsrViewExecutor,
};
use crate::models::mapped_token_embedding::{
    MappedTokenEmbeddingTable, load_mapped_token_embedding_table_from_reader,
};
use crate::models::native_execution_services::{ExecutionLaneKey, current_execution_lane_key};
use crate::models::runtime_cache_coordinator::PackContentKey;
use crate::models::runtime_preflight::build_runtime_tensor_reader_from_preflight;
use crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeError;
use crate::models::system_memory_owner::SystemMemoryOwner;

use crate::arch::NEMOTRON_TRANSCRIBE_GGML_ADAPTER_ID;

pub(crate) const NEMOTRON_TRANSCRIBE_EXECUTOR_ID: &str =
    crate::arch::NEMOTRON_TRANSCRIBE_EXECUTOR_COMPONENT_ID;
/// `<|im_end|>` is the greedy stop token for this family.
pub(crate) const NEMOTRON_TRANSCRIBE_EOT_TOKEN_ID: u32 = 11;
/// No-voice gate: utterance whose speaker probabilities never exceed this is
/// treated as silence (the LLM never runs).
pub(crate) const NEMOTRON_TRANSCRIBE_SPEAKER_ACTIVITY_THRESHOLD: f32 = 0.5;

const NEMOTRON_TRANSCRIBE_MIN_KV_POSITIONS: usize = 640;

/// Quantisation bucket for the resident KV span. The decoder-state planner
/// sizes its reserve span from the request's envelope, so an 11 s and a 13 s
/// clip differ by a few positions. Without bucketing, two files in one process
/// get different actor keys and build a second pack-wide runtime while the
/// first is still resident -- on a 10 GB card that second context buffer cannot
/// be admitted. One bucket adds at most 255 KV positions (a few MB) and keeps
/// ordinary short clips on one runtime.
const NEMOTRON_TRANSCRIBE_KV_SPAN_BUCKET: usize = 256;

fn stable_kv_span(required_span: usize) -> usize {
    required_span
        .max(NEMOTRON_TRANSCRIBE_MIN_KV_POSITIONS)
        .saturating_add(NEMOTRON_TRANSCRIBE_KV_SPAN_MARGIN)
        .saturating_add(NEMOTRON_TRANSCRIBE_KV_SPAN_BUCKET - 1)
        / NEMOTRON_TRANSCRIBE_KV_SPAN_BUCKET
        * NEMOTRON_TRANSCRIBE_KV_SPAN_BUCKET
}

/// Recovery ladder for a temperature-0 decode cut short by the repeat guard
/// or stripped to empty. Two rungs: 0.4 recovered real speech on both bonnie
/// and mikan without the GPU faults seen with wider ladders, and 0.7 is the
/// escape for a loop the 0.4 rung re-enters (bibi's [58,88) slice: 0.4 tripped
/// the guard again, 0.7 decoded the full 75-word slice and won on CTC
/// evidence, stable across repeats). A repeated-temperature stress run
/// (`[0.4,0.4,0.4]`) recovered nothing, so the value of the second rung is the
/// different temperature, not the extra attempt; a rung that merely re-loops
/// is skipped and costs only its decode. Override with a comma-separated list
/// in `OPENASR_NEMOTRON_TEMPERATURE_LADDER`, or set it to `0`/`off` to
/// disable. Nemotron decoder rounds cost far more than whisper's.
const NEMOTRON_DEFAULT_TEMPERATURE_LADDER: [f32; 2] = [0.4, 0.7];
const NEMOTRON_LADDER_BASE_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
/// Any recovery round (ladder or fallback prompt) must clear this mean
/// per-frame CTC score before its text is trusted. Scores below it are
/// force-alignments of hallucinated words onto music / noise: the bad
/// adoptions measured on lobster-uvr (1.86, "It's gonna be over there" x4)
/// and tequila-uvr (0.74, "Heeft die ja!") sit below it, while mikan's genuine
/// recoveries (3.34 and 4.66) clear it.
const NEMOTRON_MIN_ADOPT_CTC_SCORE: f32 = 3.0;
/// A recovery whose mean per-frame score dilutes below the floor above may
/// still be adopted through the *density* tier: the mean score divided by all
/// frames, versus the same total restricted to the frames the candidate's
/// words actually anchor to. On a long window over a music bed most frames are
/// blank, so a real hook ("Rock lobster." x3 on lobster's slice 2, mean 1.11;
/// the mermaid verse on slice 10, mean 1.94) keeps a strong emission on its
/// anchored frames while the blank frames dilute the mean. Three conditions
/// must hold together (see [`nemotron_recovery_adoptable`]):
///   - `density >= NEMOTRON_MIN_ADOPT_DENSITY`: the anchored frames carry
///     real emission, not just the blank bed's.
///   - `density > mean + NEMOTRON_DENSITY_GAIN`: the emission is concentrated
///     on the anchored frames, the signature of voiced speech inside a blank
///     bed.
///   - `mean < NEMOTRON_MAX_DILUTED_ADOPT_MEAN`: the mean is clearly diluted.
///     A genuine recovery on a music bed is diluted precisely because most
///     frames are blank, so its mean is low (measured 1.03-1.94). A candidate
///     whose mean is already near the adoption floor (ali's task-meta-text
///     hallucination scored 2.455) is not a diluted recovery; it is fluent
///     text the floor should judge on its own, and admitting it through the
///     density tier re-introduced the hallucination regressions the floor
///     exists to block.
const NEMOTRON_MIN_ADOPT_DENSITY: f32 = 3.0;
/// How much the anchored-frame density must exceed the all-frame mean for the
/// density tier to admit a diluted candidate. Blank music frames drag the
/// mean toward the blank emission while the anchored frames keep the voiced
/// emission, so a genuine recovery separates the two by a wide margin; a
/// hallucination's emission is flat over its few anchored frames and gains
/// almost nothing.
const NEMOTRON_DENSITY_GAIN: f32 = 1.0;
/// Upper bound on the mean for a density-tier adoption: the mean must be
/// clearly diluted (see [`NEMOTRON_MIN_ADOPT_DENSITY`]). Measured genuine
/// diluted recoveries sit at 1.03-1.94; the hallucination this excludes sat at
/// 2.455. Candidates between this bound and [`NEMOTRON_MIN_ADOPT_CTC_SCORE`]
/// were always rejected by the mean floor, so this only stops the density tier
/// from reaching into that band.
const NEMOTRON_MAX_DILUTED_ADOPT_MEAN: f32 = 2.2;
/// Anchorless whole-window rescue tier. A cut slice that placed no words has
/// no coverage anchor, so its fallback re-decode covers the entire window;
/// on a bed-dominant slice a genuine recovery dilutes past the ordinary
/// 2.2 ceiling (measured: ploomet's verbatim "I'm glad you like it. Look at
/// me. Get some sleep." -- mean 2.490, density 20.2, coverage 0.124). The
/// task-meta hallucinations the ceiling excludes spread flat across the
/// window (ali's "The input transcript is empty..." -- mean 2.455, density
/// 9.5; ploomet's "Female, soft, slow..." -- coverage 0.221-0.261). The two
/// shapes separate cleanly on COVERAGE, so an opt-in extension of the mean
/// ceiling into the 2.2-3.0 band is safe only when the candidate also shows
/// the partial-coverage signature: anchored to a small voiced slice with
/// strong emission there. This tier is enabled only for the anchorless
/// rescue path (no incumbent, whole window), never for ordinary recoveries.
/// The coverage ceiling applies to the WHOLE diluted tier (both bands), not
/// just this extension: see `nemotron_recovery_adoptable_with`.
const NEMOTRON_ANCHORLESS_MAX_DILUTED_ADOPT_MEAN: f32 = 3.0;
/// A sampled round must beat the incumbent's mean per-label CTC score by this
/// much to be adopted (scores are log-probs; the elided full-vocab term is a
/// per-frame constant, so comparisons across rounds on the same audio hold).
const NEMOTRON_LADDER_SCORE_MARGIN: f32 = 0.05;
/// Minimum aligned words before a recovery round's text is trusted.
const NEMOTRON_MIN_ADOPT_WORDS: usize = 3;
/// Continuation: minimum aligned words before a tail-decode transcript is
/// trusted. A continuation covers only the tail the primary decode never
/// reached (often a short phrase), so the ladder's whole-slice 3-word floor
/// is one word too high; 2 still rejects the single-word fillers the floor
/// was calibrated against.
const NEMOTRON_CONTINUATION_MIN_WORDS: usize = 2;
/// Continuation: skip the tail decode entirely when the remaining tail is
/// shorter than one word's typical window. The guard's cut is measured from
/// the decode's own coverage anchor, so a tail below this bound is more likely
/// guard misfire on the last word than real dropped speech; re-decoding it
/// mostly risks hallucinated text where the model simply stopped.
const NEMOTRON_CONTINUATION_MIN_TAIL_SECONDS: f32 = 2.0;

/// Short-phrase recovery floor: the anchorless guard-tail rescue with a
/// strong partial-coverage signature admits 2-word candidates. A cut slice
/// that placed no word is re-decoded whole, and on the sung/repetitive-hook
/// shape the genuine text can be a short repeated phrase the guard's loop
/// swallowed ("Tap, tap" -- mean 1.884 / density 31.5 / coverage 0.06; "Down
/// down." -- mean 4.58 / density 82.1), below the ladder's 3-word floor while
/// the actual truth runs are 7+ repeats. The relaxation applies ONLY on the
/// concentrated signature (`coverage <= NEMOTRON_MAX_PARTIAL_COVERAGE_FRACTION`
/// and `density >= NEMOTRON_PARTIAL_COVERAGE_MIN_DENSITY`), so flat task-meta
/// text over a bed -- which spreads over the whole window -- never reaches
/// the lower floor. The shared driver's bounds are NOT touched: the guard
/// still trips at the same place, only adoption of its swallowed tail is
/// relaxed, and every candidate still passes the mean/density/coverage
/// CTC-evidence gates.
const NEMOTRON_SHORT_RECOVERY_MIN_WORDS: usize = 2;

/// Clean-stop-empty recovery: A clean `StopToken` whose transcript
/// strips to empty is normally the model saying "nothing here" (music, room
/// tone), and the fallback prompt would invent a transcript. But the no-voice
/// gate above only requires ONE frame over the activity threshold, so a slice
/// can carry real speech and still clean-stop empty when the decode collapses.
/// When the slice's speaker activity is broadly voiced (not a single spike),
/// the empty output is a decode failure, not silence, and recovery is allowed.
/// This is the fraction of the slice's 80 ms frames whose max speaker
/// probability exceeds [`NEMOTRON_TRANSCRIBE_SPEAKER_ACTIVITY_THRESHOLD`]; a
/// music bed with one vocal burst sits far below it, a speech slice far above.
const NEMOTRON_CLEAN_STOP_SPEECH_FRACTION: f32 = 0.25;

/// Whether the clean-stop-empty recovery is enabled. Default on (the
/// speech-fraction gate and the CTC adoption floors are what keep a music
/// bed empty): the historical behavior treated a clean empty stop as
/// "nothing here", but the no-voice gate only requires one active frame, so
/// a broadly-voiced slice that clean-stops empty is a decode collapse (measured
/// on lobster's sung hook), not silence. Set
/// `OPENASR_NEMOTRON_NO_CLEAN_STOP_RECOVERY=1` to restore the historical
/// "nothing here" behavior.
fn nemotron_clean_stop_recovery_enabled() -> bool {
    !crate::ggml_runtime::env_var_truthy("OPENASR_NEMOTRON_NO_CLEAN_STOP_RECOVERY")
}

/// Whether the per-slice encoder scratch release is skipped so the scheduler
/// working set stays resident across slices. Default on.
///
/// ggml's gallocr hands its buffers to the next graph when that graph fits
/// the reserved high-water, so a same-shaped next slice costs zero admissions
/// instead of a fresh ~2.86 GiB GRAPH_PRIVATE set at every seam (mikan:
/// 41 -> 32 fresh admits, warriors 39 -> 30, ali 133 -> 84; the remainder is
/// the CTC head's own sets and the shape changes on short slices). This does
/// NOT lower the device-wide peak: the retained set coexists with the next
/// slice's decoder prefill, so the peak moves from the first admission to
/// the seams (measured on gfx1030 with `ad_q2_0_m` at 20 s slices across
/// mikan/warriors/ali/claire/claire-uvr: attributable peak a wash, zero
/// retries and fallbacks everywhere, byte-identical transcripts). It is kept
/// because the repeated admission churn is gone at no measured cost.
/// `OPENASR_NEMOTRON_NO_RETAIN_ENCODE_SCRATCH=1` restores the per-slice
/// release (the pre-2026-12-18 behavior). The runtime stays droppable: an
/// evicted actor frees the retained set with its runner.
fn nemotron_retain_encode_scratch() -> bool {
    crate::ggml_runtime::env_toggle_with_raw(
        std::env::var("OPENASR_NEMOTRON_NO_RETAIN_ENCODE_SCRATCH")
            .ok()
            .as_deref(),
        std::env::var("OPENASR_NEMOTRON_RETAIN_ENCODE_SCRATCH")
            .ok()
            .as_deref(),
        true,
    )
}

/// P1 #7: how much audible audio past the last placed word a clean stop must
/// leave before its early-tail rescue re-decodes it (flip's measured tail is
/// 5.15 s; the bar keeps the late-stop jitter of a normal ending -- a placed
/// word landing just before the slice end -- out of the walk).
const NEMOTRON_CLEAN_STOP_EARLY_TAIL_MIN_SECONDS: f32 = 2.0;

/// Whether the clean-stop early-tail rescue (P1 #7) is enabled. Default on:
/// the rescue re-decodes only the uncovered tail under the fallback prompt
/// and the walk's per-window CTC-evidence gates decide adoption, so a
/// genuinely finished decode has nothing to adopt. Set
/// `OPENASR_NEMOTRON_NO_CLEAN_STOP_TAIL=1` to restore the historical
/// "a clean stop with text stands" behavior.
fn nemotron_clean_stop_tail_enabled() -> bool {
    !crate::ggml_runtime::env_var_truthy("OPENASR_NEMOTRON_NO_CLEAN_STOP_TAIL")
}

/// A clean stop that left a large audible tail (P1 #7): the decode ended on
/// its own while word timestamps still place a substantial stretch of the
/// slice's audio past the last word. flip's measured case: the model stopped
/// clean at 8.97 s and the truth carried 16 "flip" repeats at 10.75-14.12 s
/// that no other pass decoded (the slice fits one decode, so no mid-span
/// refill or next window exists to pick it up). The tail is re-decoded under
/// the music/noise-tolerant fallback prompt through the same window walk the
/// guard cut uses; the CTC evidence gate is what keeps a music bed's clean
/// stop empty. `None` (no placed word / no timestamps) means no honest anchor
/// -- that shape is the empty-decode path's problem, not this gate's.
fn clean_stop_early_tail_seconds(
    stop_reason: crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeStopReason,
    text: &str,
    slice_seconds: f32,
    head_coverage: Option<f32>,
) -> Option<f32> {
    if stop_reason != crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeStopReason::StopToken
        || text.trim().is_empty()
    {
        return None;
    }
    let covered = head_coverage?;
    let tail = slice_seconds - covered;
    (tail >= NEMOTRON_CLEAN_STOP_EARLY_TAIL_MIN_SECONDS).then_some(tail)
}

/// P1 #8: peak sample magnitude a slice must reach to count as "audible"
/// when the Sortformer speaker grid reads it as silent. Singing over a
/// backing track is loud in the waveform while Sortformer's speech head can
/// sit under its 0.5 threshold for every frame (coming's sung tail chunk
/// decoded empty with no truncation signal). The near-digital-silence gate
/// upstream already rejects true silence (peak < 1e-3), so this bar only
/// separates room tone from audible audio; the CTC evidence floors remain
/// the adoption gate for anything a re-decode produces.
const NEMOTRON_AUDIBLE_SLICE_PEAK: f32 = 0.05;

/// Whether a slice's PCM carries audible energy (peak above
/// [`NEMOTRON_AUDIBLE_SLICE_PEAK`]): the audibility veto's signal, used to
/// override the Sortformer-based no-voice gate on sung audio (P1 #8).
fn slice_is_audible(samples: &[f32]) -> bool {
    samples
        .iter()
        .any(|&sample| sample.abs() > NEMOTRON_AUDIBLE_SLICE_PEAK)
}

/// Whether CTC alignment (word timestamps, recovery evidence, guard-tail
/// rescue) may run. Translated text is not an alignment of the source speech,
/// so the CTC head cannot score it: translation keeps the transcript but
/// disables every alignment-derived path.
fn ctc_alignment_enabled(task: TranscriptionTask, word_timestamps: bool) -> bool {
    word_timestamps && task != TranscriptionTask::Translate
}

/// Whether the decode recovery paths (temperature ladder, empty-transcript
/// fallback) may run. Both adopt candidates on CTC evidence of the source
/// speech, so they stay off for translations; in-decoder diarization has its
/// own prompt and no recovery either.
fn decode_recovery_enabled(task: TranscriptionTask, in_decoder_speakers: bool) -> bool {
    task != TranscriptionTask::Translate && !in_decoder_speakers
}

/// Fail closed on request combinations the family cannot honor. Checked
/// before any runtime work so a rejected request never loads a pack.
fn reject_unsupported_request_options(
    options: &crate::models::ggml_asr_executor::GgmlAsrExecutionOptions,
) -> Result<(), NemotronTranscribeGgmlExecutorError> {
    if options.task != TranscriptionTask::Translate {
        return Ok(());
    }
    if options.in_decoder_speakers {
        return Err(
            NemotronTranscribeGgmlExecutorError::RequestOptionUnsupported {
                option: "task=translate with diarization",
                reason: "the translation prompt cannot carry in-decoder speaker tags",
            },
        );
    }
    if options.word_timestamps {
        return Err(
            NemotronTranscribeGgmlExecutorError::RequestOptionUnsupported {
                option: "task=translate with word timestamps",
                reason: "timestamps describe the source speech, not the translated text",
            },
        );
    }
    Ok(())
}

/// Truncated-slice tail-confidence floor (P0 #3): on a slice whose decode
/// ended truncated, drop trailing words whose CTC confidence is below this
/// and that sit past the last confident word. A budget/guard cut can end the
/// decode mid-hallucination, and the aligner happily places its last tokens
/// on whatever frames follow: claire-uvr's trailing "person" (confidence
/// 0.002) sat ~21 s past truth's last word and stretched the candidate span
/// (83.4 -> 96.4 s), which inflated the affine fit's scale and re-paired the
/// repeated "She came from planet Claire" block badly. A confident word
/// anchors the tail, so only the run AFTER the last confident word is judged;
/// normal (non-truncated) slices are untouched. `None` (a word placed entirely
/// on blank states) counts as unconfident: there is no token margin to trust.
///
/// WHY 0.01 AND NOT THE REPORT'S SUGGESTED 0.05: measured across the suite's
/// truncated slices, the trailing runs split cleanly at ~0.01. Below it sit
/// the hallucinations (claire-uvr's "person" 0.002, ploomet's "You are safe"
/// 0.0-0.001 over a truth-silent span); above it sit real words a cut can
/// leave with a low margin (ploomet's "too." 0.031, in truth). A 0.05 floor
/// drops the real ones and costs recall; 0.01 drops only the hallucinations.
const NEMOTRON_TRUNCATED_TAIL_MIN_CONFIDENCE: f32 = 0.01;

/// Slice-boundary exemption (P0 #3): a trailing low-confidence word that
/// ENDS within this many seconds of the slice end is a mid-phrase cut
/// fragment, not a hallucination -- the decode was still transcribing real
/// speech when the budget ran out at the slice boundary (coming's "and"/
/// "they" at 19.88-20.0 s of a [0,20] budget-cut slice, both in truth). The
/// hallucination shapes the floor targets sit well before the boundary
/// (claire-uvr's "person" ends 6.2 s before its slice end; ploomet's "You
/// are safe" 15 s before), so the exemption cannot protect them.
const NEMOTRON_TRUNCATED_TAIL_BOUNDARY_EXEMPT_SECONDS: f32 = 0.25;

/// Whether `word` is the slice-boundary cut fragment the truncated-tail drop
/// exempts: it ends within [`NEMOTRON_TRUNCATED_TAIL_BOUNDARY_EXEMPT_SECONDS`]
/// of the slice end, so a cut may have interrupted real speech there.
fn is_boundary_cut_fragment(word: &crate::api::backend::WordTimestamp, slice_seconds: f32) -> bool {
    word.end.is_finite()
        && word.end >= slice_seconds - NEMOTRON_TRUNCATED_TAIL_BOUNDARY_EXEMPT_SECONDS
}

/// Drop the trailing low-confidence run of a TRUNCATED slice's words: words
/// with confidence below [`NEMOTRON_TRUNCATED_TAIL_MIN_CONFIDENCE`] that sit
/// after the last word at or above it, excluding the mid-phrase cut
/// fragments at the slice boundary (see
/// [`NEMOTRON_TRUNCATED_TAIL_BOUNDARY_EXEMPT_SECONDS`]). A clean slice keeps
/// every word. Words without a confidence value are treated as below the
/// floor (the aligner only withholds it when the word sits entirely on blank
/// states -- no signal to keep it for). `slice_seconds` is the slice's own
/// duration (word times are slice-local). Returns the dropped words (empty
/// when nothing dropped) so the caller can keep the segment text in sync
/// with the timeline.
fn drop_truncated_tail_low_confidence(
    words: &mut Vec<crate::api::backend::WordTimestamp>,
    truncated: bool,
    slice_seconds: f32,
) -> Vec<crate::api::backend::WordTimestamp> {
    if !truncated || words.is_empty() {
        return Vec::new();
    }
    // Mid-phrase cut fragments at the slice boundary stay: a word ending
    // within the exemption window of the slice end was real speech the cut
    // interrupted, not a hallucinated tail. Words are start-sorted, so the
    // boundary run is contiguous at the tail; the drop range stops before
    // its FIRST word (`position`, not `rposition`).
    let boundary_at = words
        .iter()
        .position(|word| is_boundary_cut_fragment(word, slice_seconds));
    let keep_through = boundary_at.unwrap_or(words.len());
    let keep_from = words
        .iter()
        .map(|word| word.confidence.unwrap_or(f32::NEG_INFINITY))
        .rposition(|confidence| confidence >= NEMOTRON_TRUNCATED_TAIL_MIN_CONFIDENCE);
    // No confident anchor at all: the whole slice is one low-confidence run.
    // Drop it only when it is NOT the boundary run -- a truncated slice whose
    // only word ends at the slice end is a mid-phrase cut fragment (real
    // speech), while one that ends well before it is the hallucination shape
    // (claire-uvr's "person": the slice's only word, 0.002 confidence,
    // ending 6.2 s before the slice end, ~21 s past truth's last word).
    let drop_from = match keep_from {
        Some(index) => index + 1,
        None if keep_through > 0 => 0,
        None => return Vec::new(),
    };
    let drop_end = drop_from.min(keep_through);
    if drop_end >= keep_through {
        return Vec::new();
    }
    let dropped = words.drain(drop_end..keep_through).collect::<Vec<_>>();
    eprintln!(
        "openasr_nemotron_transcribe stage=word_timestamps event=truncated_tail_drop count={} words={:?}",
        dropped.len(),
        dropped
            .iter()
            .map(|word| word.word.clone())
            .collect::<Vec<_>>()
    );
    dropped
}

/// Fraction of the slice's 80 ms frames whose max speaker probability exceeds
/// the activity threshold: how broadly voiced the slice is. A music bed with a
/// single vocal burst sits near 0; a speech slice sits near 1. `speaker_probs`
/// is speaker-major (`[speaker * frames + t]`), so the max is over the speaker
/// axis at each frame.
fn speaker_activity_fraction(speaker_probs: &[f32], frames: usize) -> f32 {
    if frames == 0 || speaker_probs.is_empty() {
        return 0.0;
    }
    let speakers = speaker_probs.len() / frames;
    if speakers == 0 {
        return 0.0;
    }
    let mut voiced = 0usize;
    for t in 0..frames {
        let mut max_p = 0.0f32;
        for spk in 0..speakers {
            max_p = max_p.max(speaker_probs[spk * frames + t]);
        }
        if max_p > NEMOTRON_TRANSCRIBE_SPEAKER_ACTIVITY_THRESHOLD {
            voiced += 1;
        }
    }
    voiced as f32 / frames as f32
}

/// Acoustic evidence for one recovery candidate, measured by forced-aligning
/// the candidate's text against the slice's encoder output with the CTC head.
#[derive(Clone, Copy, Debug)]
struct NemotronCtcEvidence {
    /// Total Viterbi path score divided by ALL CTC frames. The denominator is
    /// fixed across candidates so a short text cannot win by being short; on a
    /// window with a music bed most frames are blank and dilute this mean.
    mean: f32,
    /// Total path score divided by the frames the candidate's words actually
    /// anchor to (the union of the aligned word spans). Genuine speech keeps a
    /// strong emission exactly where its words sit, so the density stays high
    /// even when blank music frames dilute the mean; text hallucinated over a
    /// music bed anchors to a few frames with weak emission, so its density
    /// stays near its low mean.
    density: f32,
    words: usize,
    /// `failed_streams + unmatched_words`.
    failed: usize,
    /// Fraction of ALL CTC frames covered by the candidate's aligned word
    /// spans (the anchor mask the density is computed over, as a fraction).
    /// Partial-coverage adoptions key on it: a recovery over a hook-heavy
    /// window anchors to a small slice of the frames, which is exactly where
    /// the `failed < words` rule throws away correctly placed words.
    coverage: f32,
}

/// Partial-coverage adoption ceiling (see [`nemotron_recovery_adoptable`]):
/// a candidate whose anchored frames cover at most this fraction of all CTC
/// frames may keep its strong anchored density even when unmatched words
/// would otherwise fail the `failed < words` rule. Sung/repetitive audio
/// anchors a small frame slice (the hook), so the ceiling separates a real
/// buried recovery from fluent text spread over the whole window.
const NEMOTRON_MAX_PARTIAL_COVERAGE_FRACTION: f32 = 0.2;
/// Partial-coverage density floor: on the partial-coverage path the anchored
/// density must be at least this strong. A real hook keeps strong emission
/// exactly where its words sit even when the blank music bed dilutes the
/// mean; hallucinated text anchors to few weak-emission frames and its
/// density stays near its low mean.
const NEMOTRON_PARTIAL_COVERAGE_MIN_DENSITY: f32 = 6.0;

/// Decide whether a recovery round (a temperature-ladder rung or the music/noise
/// fallback prompt) may replace the incumbent text for a slice.
///
/// WHY THE FAILED COUNT IS ONLY "AT LEAST ONE WORD ANCHORED", NOT A BUDGET:
/// `failed` is `failed_streams + unmatched_words`. A failed CTC stream scores
/// -inf, so the mean per-frame score floor above already rejects it; all a
/// budget can act on is `unmatched_words`, the words whose start falls outside
/// a Sortformer activity interval. That count grows with the sung, noisy and
/// repeated audio in a slice -- exactly the audio whose greedy decode trips
/// the degenerate-repeat guard. On a 19 s "and they don't stop coming" loop
/// 40 of 61 correctly placed words are unmatched; on bibi's and rye's
/// "yeah"/"beeky" cuts the fallback's 39-69 word recoveries have 4. The old
/// flat `failed <= 3` and "no more failures than the incumbent" rules rejected
/// all three with per-frame scores of 9.65, 7.90 and 7.37, far above the floor
/// that does reject real hallucinations (0.74-1.86 on music beds, negative on
/// ali). A guard cut is a hard stop, so rejecting its recovery leaves the rest
/// of the slice with no decode at all. Keep only the requirement that at least
/// one word anchored to the audio; the score floor is the calibrated gate.
///
/// WHY THE ADOPTION FLOOR IS TWO-TIER: the mean per-frame floor was calibrated
/// on speech-dominated windows, where a genuine recovery's emission covers
/// most frames. On a 20 s window over a sung bed the blank frames dilute a
/// real recovery below it (lobster slice 2's "Rock lobster." x3 scores 1.11
/// mean, slice 10's mermaid verse 1.94). The density tier admits such a
/// diluted candidate only when three conditions hold together: the anchored
/// frames carry real emission (`density >= NEMOTRON_MIN_ADOPT_DENSITY`), that
/// emission is concentrated on the anchored frames rather than flat
/// (`density > mean + NEMOTRON_DENSITY_GAIN`), and the mean is clearly diluted
/// (`mean < NEMOTRON_MAX_DILUTED_ADOPT_MEAN`). The last condition is what
/// keeps fluent hallucinations out: ali's task-meta-text fallback scored mean
/// 2.455 / density 9.481 -- high enough emission to clear the density bar, but
/// a mean far above every genuine diluted recovery (1.03-1.94), the signature
/// of text that aligns well across the whole window instead of a real hook
/// buried under a blank music bed.
fn nemotron_recovery_adoptable(
    evidence: NemotronCtcEvidence,
    incumbent: Option<(f32, usize)>,
) -> bool {
    nemotron_recovery_adoptable_with(evidence, incumbent, false)
}

/// `anchorless` opts into the wider diluted-mean ceiling for a whole-window
/// rescue of a cut slice that placed no words (see
/// [`NEMOTRON_ANCHORLESS_MAX_DILUTED_ADOPT_MEAN`]). It is gated on the
/// partial-coverage signature so flat task-meta text over a bed stays out.
fn nemotron_recovery_adoptable_with(
    evidence: NemotronCtcEvidence,
    incumbent: Option<(f32, usize)>,
    anchorless: bool,
) -> bool {
    let NemotronCtcEvidence {
        mean,
        density,
        words,
        failed,
        coverage,
    } = evidence;
    let diluted_ceiling = if anchorless {
        NEMOTRON_ANCHORLESS_MAX_DILUTED_ADOPT_MEAN
    } else {
        NEMOTRON_MAX_DILUTED_ADOPT_MEAN
    };
    // The wider ceiling applies only when the text anchors to a small, voiced
    // slice of the frames -- the partial-coverage signature that separates a
    // real recovery from flat task-meta text spread over the whole window.
    let concentrated = coverage.is_finite()
        && coverage <= NEMOTRON_MAX_PARTIAL_COVERAGE_FRACTION
        && density >= NEMOTRON_PARTIAL_COVERAGE_MIN_DENSITY;
    // WHY THE DILUTED TIER CARRIES A COVERAGE CEILING: the tier exists for
    // the buried-hook shape -- a real recovery anchors to a small voiced
    // slice of the frames while blank bed frames dilute the mean, so its
    // words cover a small fraction of the window (measured across every
    // adopted candidate on ali/ploomet/lobster: coverage 0.024-0.155).
    // Fluent text aligned across the whole window is the opposite shape:
    // claire-uvr's task-meta decode over a truth-silent slice scored
    // coverage 0.374 with a flat density (5.849) -- the mean sat just
    // below the diluted ceiling (2.189 < 2.2) and the density cleared the
    // floor, so without the ceiling the tier adopted it. The ceiling is
    // the same `NEMOTRON_MAX_PARTIAL_COVERAGE_FRACTION` the concentrated
    // signature uses; a candidate outside it is not a buried recovery.
    let diluted_shape_ok =
        coverage.is_finite() && coverage <= NEMOTRON_MAX_PARTIAL_COVERAGE_FRACTION;
    let score_floor_met = mean >= NEMOTRON_MIN_ADOPT_CTC_SCORE
        || (density >= NEMOTRON_MIN_ADOPT_DENSITY
            && density > mean + NEMOTRON_DENSITY_GAIN
            && mean < diluted_ceiling
            && diluted_shape_ok
            && (!anchorless || mean < NEMOTRON_MAX_DILUTED_ADOPT_MEAN || concentrated));
    // The anchorless rescue's short-phrase floor: on the concentrated
    // partial-coverage signature the genuine text can be a short repeated
    // hook (2 words, "Tap, tap" / "Down down."), below the ladder's 3-word
    // floor. Without the anchorless shape -- or without the concentrated
    // signature -- the ordinary floor holds.
    let short_recovery_shape = anchorless && concentrated;
    let word_floor = if short_recovery_shape {
        NEMOTRON_SHORT_RECOVERY_MIN_WORDS
    } else {
        NEMOTRON_MIN_ADOPT_WORDS
    };
    // WHY THE FAILED CHECK IS TWO-TIER: `failed < words` was calibrated on
    // speech-dominated windows, where an unmatched word means a hallucinated
    // token. On sung/repetitive audio the Sortformer activity that
    // `unmatched_words` measures is itself unreliable: the guard's own comment
    // records 40 of 61 correctly placed words unmatched on a 19 s "and they
    // don't stop coming" loop, and rejecting those recoveries leaves the rest
    // of the slice with no decode at all (a guard cut is a hard stop). When
    // the text anchors to a small, clearly-voiced slice of the frames
    // (`coverage` below the ceiling, anchored density strong), a high failed
    // count is the signature of that unreliable activity, not of hallucinated
    // text -- admit it. Fluent text spread over the whole window fails the
    // coverage ceiling; hallucinated text on a music bed fails the density
    // floor. The mean floor and the incumbent margin are never relaxed.
    //
    // The partial branch does NOT require `failed < words` (that would make
    // it dead code -- it is the exact negation of the first disjunct); its
    // whole point is to admit candidates the first disjunct rejects. The
    // "at least one anchored word" guarantee comes from the density floor:
    // a finite `density` is only produced when at least one frame anchored,
    // and `density >= NEMOTRON_PARTIAL_COVERAGE_MIN_DENSITY` rules the
    // zero-anchor shape out.
    let failed_check_met = failed < words
        || (coverage.is_finite()
            && coverage <= NEMOTRON_MAX_PARTIAL_COVERAGE_FRACTION
            && density >= NEMOTRON_PARTIAL_COVERAGE_MIN_DENSITY);
    score_floor_met
        && words >= word_floor
        && failed_check_met
        && match incumbent {
            Some((incumbent_score, incumbent_words)) => {
                mean > incumbent_score + NEMOTRON_LADDER_SCORE_MARGIN && words >= incumbent_words
            }
            None => true,
        }
}

/// Minimum uncovered gap between placed word spans that invalidates a
/// truncated decode's coverage anchor (see [`truncated_coverage_seconds`]).
/// The same length as the smallest tail worth continuing: a shorter hole is
/// ordinary speech rhythm, a longer one is audio the transcript skipped.
const NEMOTRON_COVERAGE_GAP_SECONDS: f32 = NEMOTRON_CONTINUATION_MIN_TAIL_SECONDS;

/// Where a truncated decode's transcript stops describing the slice's audio.
///
/// Nemotron emits intra-decode timestamps (the CTC alignment below), unlike
/// the families that pass `None` to `into_decode_truncation`: the aligned word
/// spans are the anchor, so `truncated[]` and the provenance string can report
/// it instead of `?`. No usable words -- alignment was unavailable, or the
/// decode stopped before content -- means no honest anchor, same as the
/// timestamp-less families.
///
/// The anchor is NOT simply the last word's end on a truncated decode. A word
/// placed after a hole says nothing about the audio inside it: one word at the
/// end of a 30 s slice would otherwise certify the whole slice as covered and
/// suppress the guard-tail walk (ploomet's budget-cut [406,436] slice: a single
/// 0.0-confidence "peaceful," at 29.44 s left the 28 s before it undecoded).
/// Walking the union of the spans in order, the anchor is where the LARGEST
/// uncovered gap opens, when that gap is at least
/// [`NEMOTRON_COVERAGE_GAP_SECONDS`]. A leading gap before the first word is
/// not a hole -- the transcript starts with speech -- and the trailing gap is
/// the uncovered tail itself, which the anchor must keep pointing at. With no
/// qualifying gap the last word's end is still the honest anchor.
///
/// A CLEAN decode keeps the last word's end: its text is the model's whole
/// answer and there is no known missing audio between its words. Applying the
/// gap rule there re-anchors ordinary pauses and lets the early-tail walk
/// replace a good head with a worse re-decode (measured on bibi's clean [59,88]
/// slice: a 2 s pause after the third word pulled the walk in, and its adopted
/// tail replaced 67 correctly decoded words).
///
/// `truncated` also drops the trailing low-confidence run from the anchor,
/// using the same "last confident word" rule as
/// [`drop_truncated_tail_low_confidence`]: that run is what the drop removes
/// (the slice-boundary fragments it keeps included -- they are text, not an
/// anchor). A cut loop's words all sit under the floor, and the aligner spreads
/// them over whatever frames follow: ploomet's 81-word voice-attribute loop
/// anchored 21.7 s of its 30 s slice, so the tail walk only saw the last 8 s.
/// The words stay in the text; only the anchor ignores them.
fn truncated_coverage_seconds(
    words: &[crate::api::backend::WordTimestamp],
    truncated: bool,
) -> Option<f32> {
    let credible = if truncated {
        match words.iter().rposition(|word| {
            word.confidence.unwrap_or(f32::NEG_INFINITY) >= NEMOTRON_TRUNCATED_TAIL_MIN_CONFIDENCE
        }) {
            Some(last_confident) => &words[..=last_confident],
            None => &[],
        }
    } else {
        words
    };
    let mut spans: Vec<(f32, f32)> = credible
        .iter()
        .filter(|word| {
            word.start.is_finite()
                && word.end.is_finite()
                && word.end > word.start
                && word.end > 0.0
        })
        .map(|word| (word.start.max(0.0), word.end))
        .collect();
    if spans.is_empty() {
        return None;
    }
    spans.sort_by(|left, right| left.0.total_cmp(&right.0));
    let end = spans
        .iter()
        .map(|(_, span_end)| *span_end)
        .fold(0.0_f32, f32::max);
    if !truncated {
        return Some(end);
    }
    let mut covered = spans[0].1;
    let mut largest_gap: Option<(f32, f32)> = None;
    for &(start, span_end) in spans.iter().skip(1) {
        if start > covered {
            let gap = start - covered;
            if largest_gap.is_none_or(|(_, widest)| gap > widest) {
                largest_gap = Some((covered, gap));
            }
        }
        covered = covered.max(span_end);
    }
    match largest_gap {
        Some((gap_start, gap)) if gap >= NEMOTRON_COVERAGE_GAP_SECONDS => Some(gap_start),
        _ => Some(end),
    }
}

/// CTC word timestamps for one transcript against a *frame range* of the
/// slice's encoder output. `states`/`state_frames` are the range's ASR states
/// (a sub-slice of the full encoder output); word times come back offset by
/// `time_offset` seconds into the slice. Returns `None` when alignment is
/// unavailable (empty transcript, head or aligner failure): the reference
/// returns the transcript with timestamps unavailable rather than failing the
/// request, so a failure here must never propagate.
#[allow(clippy::too_many_arguments)]
fn nemotron_transcript_words(
    ctc_head: &mut CtcHeadRuntime,
    ctc_spm: &CtcSpm,
    speaker_probs: &[f32],
    enc_frames: usize,
    activity10: &[f32],
    transcript_text: &str,
    states: &[f32],
    state_frames: usize,
    time_offset: f64,
    duration: f32,
) -> Option<Vec<crate::api::backend::WordTimestamp>> {
    let transcript = clean_sot_transcript(transcript_text, &[]);
    if transcript.is_empty() {
        return Some(Vec::new());
    }
    let speakers = super::encoder_graph::NEMOTRON_TRANSCRIBE_NUM_SPEAKERS;
    let ctc_frames = state_frames * CTC_UPSAMPLING;
    let targets = alignment_targets(ctc_spm, &transcript, CTC_BLANK_ID, ctc_frames).ok()?;
    let logits = ctc_head
        .logits(states, state_frames, &targets.columns)
        .ok()?;
    ctc_head.release_transient_compute_memory().ok()?;
    let emissions: Vec<f32> = logits.iter().map(|&v| bf16_round(v)).collect();
    let config = AlignmentConfig {
        max_word_frames: 12 * CTC_UPSAMPLING,
        speaker_logprob_weight: timestamp_prior_weight(targets.streams.len()),
        ..Default::default()
    };
    // Windowed geometry: `states`/`activity10` may be a sub-range of the
    // slice's encoder output (the guard-tail walk aligns one window's text
    // against that window's frames). The alignment grid must describe the
    // states actually passed, or the word windows are measured against a
    // grid wider than the audio the text was decoded from.
    // `align_record` derives the CTC frame stride as `duration / frames`;
    // `duration` is the whole slice's seconds, so a window must scale it to
    // the window's own frame range or every word lands stretched by
    // slice_seconds / window_seconds (the slice/window frame ratio). A
    // whole-slice call has `state_frames == enc_frames` and is unchanged.
    let align_duration = f64::from(duration) * state_frames as f64 / enc_frames.max(1) as f64;
    let inputs = AlignmentInputs {
        log_probs: &emissions,
        frames: ctc_frames,
        speaker_probs: Some(speaker_probs),
        speaker_frames: state_frames,
        speakers,
        activity10: Some(activity10),
        // `activity10` is the 10 ms grid: 8 rows per 80 ms frame (the
        // reference passes `probs10.size() / n_spk` rows).
        label_frames: (state_frames * 8).min(8 * enc_frames),
        label_speakers: speakers,
        label_seconds: 0.01,
        duration: align_duration,
        time_offset,
    };
    let aligned = align_record(&targets, &inputs, &config).ok()?;
    Some(
        public_words(&aligned.words)
            .into_iter()
            .map(|row| {
                let unit = &targets.words[row.word];
                crate::api::backend::WordTimestamp {
                    speaker: None,
                    word: if unit.display.is_empty() {
                        unit.word.clone()
                    } else {
                        unit.display.clone()
                    },
                    start: row.start as f32,
                    end: row.end as f32,
                    confidence: row.confidence,
                }
            })
            .collect(),
    )
}

fn nemotron_temperature_ladder() -> Vec<f32> {
    match std::env::var("OPENASR_NEMOTRON_TEMPERATURE_LADDER") {
        Ok(raw) => {
            let normalized = raw.trim().to_ascii_lowercase();
            if matches!(normalized.as_str(), "0" | "off" | "false" | "no") {
                Vec::new()
            } else {
                raw.split(',')
                    .filter_map(|part| part.trim().parse::<f32>().ok())
                    .filter(|temperature| *temperature > 0.0 && *temperature <= 1.0)
                    .collect()
            }
        }
        Err(_) => NEMOTRON_DEFAULT_TEMPERATURE_LADDER.to_vec(),
    }
}

/// Extra KV rows reserved at the family runtime beyond the planner's minimal
/// `P + G - 1` span. When the shared greedy driver's degenerate-ngram guard
/// drops tokens, its decode can advance one step past the nominal generation
/// budget and write one more KV row; without margin that step fails closed
/// (`decode position N exhausts the resident KV span N`). A small margin keeps
/// the admission and the actor pool key tied to the planner's stable span.
const NEMOTRON_TRANSCRIBE_KV_SPAN_MARGIN: usize = 16;
/// Resident unified-runtime pool limits: a few idle (pack, lane, span)
/// buckets; two actors per bucket. Native ownership is bound at build time,
/// so the pool tracks no extra SystemMemory bytes.
const NEMOTRON_TRANSCRIBE_RUNTIME_ACTOR_MAX_IDLE_ENTRIES: usize = 4;
const NEMOTRON_TRANSCRIBE_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY: usize = 2;

/// Resident-runtime identity. The span comes from the stable invocation
/// envelope, not the exact slice: longform slices of different lengths must
/// share one resident runtime, otherwise every distinct span builds a new
/// actor with its own pack residency and graph buffers. The envelope is
/// sized from the longform window ceiling, so it always covers a slice.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct NemotronTranscribeUnifiedRuntimeCacheKey {
    content: PackContentKey,
    lane: ExecutionLaneKey,
    required_span: usize,
    /// The MTP residency tier changes the loaded weight set (dense block 52
    /// bound or not, experts resident or offloaded) and the KV topology, so a
    /// cached actor must never be reused across tiers.
    mtp: super::offload::MtpResidency,
}

/// Resident device/host runtime: the already-uploaded encoder and decoder
/// graphs plus the launch-side tokenizer and mmap'd embedding table. Owned
/// by a lane-keyed actor so it stays on the thread that built it and is
/// reused across requests.
struct NemotronTranscribeUnifiedRuntime {
    prepared: NemotronTranscribePreparedRuntime,
}

type NemotronTranscribeUnifiedRuntimePool = AdmittedPinnedRuntimeActorCheckoutPool<
    NemotronTranscribeUnifiedRuntimeCacheKey,
    NemotronTranscribeUnifiedRuntime,
>;
type NemotronTranscribeUnifiedRuntimeActor = PinnedRuntimeActorCheckout<
    NemotronTranscribeUnifiedRuntimeCacheKey,
    NemotronTranscribeUnifiedRuntime,
>;

#[derive(Debug, Error)]
#[allow(dead_code)]
pub(crate) enum NemotronTranscribeGgmlExecutorError {
    #[error("nemotron-transcribe requires adapter '{expected}', got '{found}'")]
    AdapterMismatch {
        expected: &'static str,
        found: String,
    },
    #[error("nemotron-transcribe audio duration {seconds:.1}s exceeds the supported envelope")]
    AudioTooLong { seconds: f32 },
    #[error("nemotron-transcribe runtime contract failed: {reason}")]
    RuntimeContractFailed { reason: String },
    #[error("nemotron-transcribe frontend failed: {reason}")]
    FrontendFailed { reason: String },
    #[error("nemotron-transcribe mel normalization failed: {reason}")]
    NormalizationFailed { reason: String },
    #[error("nemotron-transcribe encoder failed: {reason}")]
    EncoderFailed { reason: String },
    #[error("nemotron-transcribe tokenizer failed: {reason}")]
    TokenizerFailed { reason: String },
    #[error("nemotron-transcribe prompt assembly failed: {reason}")]
    PromptFailed { reason: String },
    #[error("nemotron-transcribe decode failed: {reason}")]
    DecodeFailed { reason: String },
    #[error("nemotron-transcribe decoder-state capacity failed: {reason}")]
    CapacityFailed { reason: String },
    #[error("nemotron-transcribe prepared runtime owner failed: {reason}")]
    RuntimeOwnershipFailed { reason: String },
    #[error("nemotron-transcribe CTC word timestamps failed: {reason}")]
    WordTimestampsFailed { reason: String },
    #[error(
        "nemotron-transcribe does not support {option} for this request: {reason}. \
         The request was rejected instead of silently ignoring the option."
    )]
    RequestOptionUnsupported {
        option: &'static str,
        reason: &'static str,
    },
}

impl From<NemotronMelFrontendError> for NemotronTranscribeGgmlExecutorError {
    fn from(error: NemotronMelFrontendError) -> Self {
        Self::FrontendFailed {
            reason: error.to_string(),
        }
    }
}

impl From<NemotronTranscribeRuntimeContractError> for NemotronTranscribeGgmlExecutorError {
    fn from(error: NemotronTranscribeRuntimeContractError) -> Self {
        Self::RuntimeContractFailed {
            reason: error.to_string(),
        }
    }
}

impl From<NemotronTranscribePromptError> for NemotronTranscribeGgmlExecutorError {
    fn from(error: NemotronTranscribePromptError) -> Self {
        Self::PromptFailed {
            reason: error.to_string(),
        }
    }
}

impl From<super::encoder_graph::NemotronTranscribeEncoderError>
    for NemotronTranscribeGgmlExecutorError
{
    fn from(error: super::encoder_graph::NemotronTranscribeEncoderError) -> Self {
        Self::EncoderFailed {
            reason: error.to_string(),
        }
    }
}

impl From<super::ctc_head::CtcHeadError> for NemotronTranscribeGgmlExecutorError {
    fn from(error: super::ctc_head::CtcHeadError) -> Self {
        Self::WordTimestampsFailed {
            reason: error.to_string(),
        }
    }
}

impl From<super::decoder_graph::NemotronTranscribeDecoderError>
    for NemotronTranscribeGgmlExecutorError
{
    fn from(error: super::decoder_graph::NemotronTranscribeDecoderError) -> Self {
        Self::DecodeFailed {
            reason: error.to_string(),
        }
    }
}

#[derive(Clone)]
pub(crate) struct NemotronTranscribeGgmlExecutor {
    unified_runtimes: Arc<NemotronTranscribeUnifiedRuntimePool>,
}

impl Default for NemotronTranscribeGgmlExecutor {
    fn default() -> Self {
        let max_committed_requested_bytes =
            crate::host::host_available_memory_bytes().unwrap_or(u64::MAX);
        Self {
            unified_runtimes: Arc::new(AdmittedPinnedRuntimeActorCheckoutPool::new(
                "openasr-nemotron-transcribe-unified-owner",
                AdmittedPinnedRuntimeActorCheckoutPoolLimits::new(
                    NEMOTRON_TRANSCRIBE_RUNTIME_ACTOR_MAX_IDLE_ENTRIES,
                    max_committed_requested_bytes,
                    NEMOTRON_TRANSCRIBE_RUNTIME_ACTOR_MAX_INSTANCES_PER_KEY,
                ),
            )),
        }
    }
}

impl std::fmt::Debug for NemotronTranscribeGgmlExecutor {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NemotronTranscribeGgmlExecutor")
            .finish_non_exhaustive()
    }
}

/// Everything materialized from the pack for one resident runtime: tokenizer,
/// the mmap'd embedding table, the resident encoder runtime, and the
/// decoder session (KV span + mamba state). Owned by the lane-keyed actor
/// pool; the pack is re-mmap'd from the request's already-open source per
/// build, never re-read from disk.
struct NemotronTranscribePreparedRuntime {
    tokenizer: NemotronTranscribeTokenizer,
    embed_table: MappedTokenEmbeddingTable,
    encoder: NemotronTranscribeEncoderRuntime,
    decoder: NemotronTranscribeDecodeSession,
    /// CTC timestamp head (runs on the ASR expert's tapped states).
    ctc_head: CtcHeadRuntime,
    /// CTC aligner's SentencePiece tokenizer.
    ctc_spm: CtcSpm,
}

impl NemotronTranscribePreparedRuntime {
    fn build(
        preflight: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
        decoder_span: usize,
        scratch_arena_t_mel: usize,
        residency: &super::offload::HostResidencySpec,
    ) -> Result<Self, NemotronTranscribeGgmlExecutorError> {
        let metadata = &preflight.metadata;
        let tokenizer =
            NemotronTranscribeTokenizer::from_gguf_metadata(metadata).map_err(|error| {
                NemotronTranscribeGgmlExecutorError::TokenizerFailed {
                    reason: error.to_string(),
                }
            })?;
        let reader = build_runtime_tensor_reader_from_preflight(preflight).map_err(|error| {
            NemotronTranscribeGgmlExecutorError::RuntimeContractFailed {
                reason: error.to_string(),
            }
        })?;
        let embed_table = load_mapped_token_embedding_table_from_reader(
            &reader,
            "token_embd.weight",
            2688,
            131_072,
        )
        .map_err(
            |error| NemotronTranscribeGgmlExecutorError::RuntimeContractFailed {
                reason: error.to_string(),
            },
        )?;
        // Only the scheduler-backed Hybrid placement can split weight
        // residency (its CPU fallback hosts the offloaded tensors). Ask the
        // VRAM-derived policy which MoE experts must leave the device and
        // hand the same spec to every runner: encoder, decoder, and CTC head
        // coalesce onto one pack-wide weight owner, so three distinct specs
        // would alias or double the residency.
        let host_offload = residency.offload.clone();
        let mtp = residency.mtp;
        // The scratch arena is only useful while the encoder keeps its
        // scheduler working set across slices; with retention off the
        // per-slice release would drop it again immediately. The CPU lane
        // keeps its historical allocation behavior untouched.
        let scratch_arena_t_mel =
            (backend.is_gpu_class() && nemotron_retain_encode_scratch() && scratch_arena_t_mel > 0)
                .then_some(scratch_arena_t_mel);
        let encoder = NemotronTranscribeEncoderRuntime::new_from_preflight(
            preflight,
            backend,
            host_offload.clone(),
            scratch_arena_t_mel,
            mtp,
        )?;
        let decoder = NemotronTranscribeDecoderRuntime::new_from_preflight(
            preflight,
            decoder_span,
            backend,
            host_offload.clone(),
            mtp,
        )?;
        // The CTC head and its aligner tokenizer ship in every pack. Fail
        // closed if the SPM metadata or its vocabulary is missing/invalid.
        const CTC_SPM_KEY: &str = "ctc.tokenizer.spm_model";
        let spm_b64 = metadata.get_string(CTC_SPM_KEY).ok_or_else(|| {
            NemotronTranscribeGgmlExecutorError::WordTimestampsFailed {
                reason: format!("pack metadata '{CTC_SPM_KEY}' is missing"),
            }
        })?;
        let spm_bytes = super::ctc_spm::decode_base64(spm_b64).map_err(|error| {
            NemotronTranscribeGgmlExecutorError::WordTimestampsFailed {
                reason: error.to_string(),
            }
        })?;
        let ctc_spm = CtcSpm::parse(&spm_bytes, CTC_VOCAB_SIZE - 1).map_err(|error| {
            NemotronTranscribeGgmlExecutorError::WordTimestampsFailed {
                reason: error.to_string(),
            }
        })?;
        let ctc_head = CtcHeadRuntime::new_from_preflight(preflight, backend, host_offload, mtp)?;
        Ok(Self {
            tokenizer,
            embed_table,
            encoder,
            decoder: NemotronTranscribeDecodeSession::new(decoder),
            ctc_head,
            ctc_spm,
        })
    }
}

fn downmix_prepared_audio<'a>(audio: &'a GgmlAsrPreparedAudioView<'_>) -> Cow<'a, [f32]> {
    if audio.channels <= 1 {
        return Cow::Borrowed(audio.samples_f32.as_ref());
    }
    let channels = audio.channels as usize;
    Cow::Owned(
        audio
            .samples_f32
            .chunks_exact(channels)
            .map(|frame| frame.iter().sum::<f32>() / channels as f32)
            .collect(),
    )
}

/// Mean/unbiased-std per-feature normalization over the valid frames
/// (reference `norm_stats`): mean per bin, `inv_std = 1/(sqrt(ss/(t-1)) +
/// 1e-5f)` with the epsilon added AFTER the sqrt. The padded tail frames are
/// zeroed.
fn normalize_per_feature(features: &[f32], frames: usize) -> Vec<f32> {
    let n_mels = super::frontend::NEMOTRON_TRANSCRIBE_N_MELS;
    debug_assert_eq!(features.len(), frames * n_mels);
    let mut out = features.to_vec();
    for m in 0..n_mels {
        let mut sum = 0.0f64;
        for t in 0..frames {
            sum += features[t * n_mels + m] as f64;
        }
        let mean = sum / frames as f64;
        let mut ss = 0.0f64;
        for t in 0..frames {
            let d = features[t * n_mels + m] as f64 - mean;
            ss += d * d;
        }
        let std = if frames > 1 {
            (ss / (frames - 1) as f64).sqrt()
        } else {
            0.0
        };
        let inv_std = 1.0 / (std as f32 + 1e-5);
        for t in 0..frames {
            out[t * n_mels + m] = (features[t * n_mels + m] - mean as f32) * inv_std;
        }
    }
    out
}

/// Zero-pad `features` (frame-major, `n_mels` columns) to `padded_frames`.
fn pad_mel(features: &[f32], frames: usize, padded_frames: usize) -> Vec<f32> {
    let n_mels = super::frontend::NEMOTRON_TRANSCRIBE_N_MELS;
    let mut out = vec![0.0f32; padded_frames * n_mels];
    out[..frames * n_mels].copy_from_slice(features);
    out
}

/// Whether a `<...>` span is a diarization speaker tag. Those are turn markers
/// the caller needs in diarize mode, unlike the SALM scaffolding below.
fn is_speaker_markup(span: &str) -> bool {
    let inner = span
        .strip_prefix("</")
        .or_else(|| span.strip_prefix('<'))
        .and_then(|rest| rest.strip_suffix('>'))
        .unwrap_or("");
    let Some(digits) = inner.strip_prefix("spk:") else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit())
}

/// Whether a token is a fragment of SALM scaffolding markup whose real form
/// spans further tokens: an unterminated `<ev:`/`<sty:` opener, or a bare
/// `<ev`/`<sty`/`</ev`/`</sty`/`<spk`/`</spk` that the decode truncated
/// before its `:` or `>`. Measured shapes: `</ev:` (ali, thriller),
/// `<ev:` (tequila, lobster-uvr, claire-uvr), `<ev` (tequila, claire-uvr) and
/// `<ev:aside` (bibi, no closing `>`).
///
/// Two further measured shapes are scaffolding, not speech: a lone `<` left
/// when the decode emitted the tag opener but nothing of its key (malfina,
/// lobster-uvr), and a bare `<noise` SALM event marker the decode truncated
/// before its `>` (ploomet). A genuine transcript never opens a word with `<`
/// (the closed-tag pass already removed every well-formed `<...>` span), so a
/// token that *starts* with `<` and survives to here is markup by construction.
fn is_markup_fragment(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    const MARKERS: [&str; 8] = [
        "<ev:", "<sty:", "<ev", "<sty", "<spk", "</", "</ev", "</sty",
    ];
    // A truncated tag can be glued to a metadata value ("1</ev:",
    // "audio</ev:source-modality"), so check anywhere in the token, not just
    // at its start. Genuine speech with a literal '<' is rare.
    if MARKERS.iter().any(|marker| lower.contains(marker)) {
        return true;
    }
    // A token that starts with '<' but matched no marker above is a truncated
    // tag opener or a bare SALM event marker (`<`, `<noise`): markup, never
    // speech. Only the *start* counts -- a '<' mid-token is already covered by
    // the marker scan, and requiring the prefix keeps an ordinary word that
    // happens to contain '<' (rare, but possible) from being dropped.
    lower.starts_with('<')
}

/// If `span` is a bare opening event/style tag (`<ev:key>`, `<sty:key>`),
/// return its key. Tags with attributes (`<ev:ev-step end="true">`) and all
/// closing tags return `None`: those are removed as ordinary spans.
fn event_tag_key(span: &str) -> Option<&str> {
    let inner = span.strip_prefix('<')?.strip_suffix('>')?;
    if inner.starts_with('/') || inner.chars().any(char::is_whitespace) {
        return None;
    }
    let lower = inner.to_ascii_lowercase();
    let is_event = lower.starts_with("ev:")
        || lower.starts_with("sty:")
        || matches!(
            lower.as_str(),
            "voice" | "tone" | "emotion" | "manner" | "style"
        );
    is_event.then_some(inner)
}

/// Case-insensitive substring index, or `None`.
fn find_ci(haystack: &str, needle: &str) -> Option<usize> {
    haystack
        .to_ascii_lowercase()
        .find(&needle.to_ascii_lowercase())
}

/// Strip a JSON metadata tail the model sometimes appends after a transcript
/// (`...", "duration": "00:17.52", "speaker": "female", "transcript":`).
/// The fields are model meta-commentary, never spoken words. Only a field
/// preceded by `", ` is a delimiter, so ordinary speech is untouched.
fn strip_json_metadata_tail(text: &str) -> &str {
    const FIELDS: [&str; 8] = [
        "duration",
        "speaker",
        "transcript",
        "language",
        "format",
        "confidence",
        "start",
        "end",
    ];
    let mut cut = text.len();
    for field in FIELDS {
        let needle = format!("\", \"{field}\":");
        if let Some(i) = text.find(&needle) {
            cut = cut.min(i);
        }
    }
    if cut == text.len() {
        return text;
    }
    text[..cut].trim_end_matches(|c: char| c == '"' || c.is_whitespace())
}

/// Whether a token is an intra-decode timing stamp rather than speech. The
/// SALM decoder sometimes emits its own event timeline (`00:00.00-00:00.10`,
/// `00:06.84`, `00:00.0\u{2013}00:19.0`, en-dash ranges) instead of, or in
/// front of, the transcript (measured on ali, thriller, ploomet, tequila-uvr,
/// claire-uvr). Real speech never renders as `MM:SS`, so the pattern is safe
/// to drop wholesale; only ASCII-digit clocks count (a spoken time like
/// "10:15" would too, but that shape does not occur in these transcripts and
/// the false positive costs one token, not a sentence).
fn is_timing_scaffold(token: &str) -> bool {
    // One clock: `MM:SS` plus an optional 1-2 digit fraction, e.g. `00:06`,
    // `00:06.84`, `00:00.0`. Returns the remainder after the clock.
    fn clock(part: &str) -> Option<&str> {
        let bytes = part.as_bytes();
        if bytes.len() < 5
            || !bytes[..2].iter().all(|b| b.is_ascii_digit())
            || bytes[2] != b':'
            || !bytes[3..5].iter().all(|b| b.is_ascii_digit())
        {
            return None;
        }
        let mut cursor = 5;
        if bytes.get(cursor) == Some(&b'.') {
            cursor += 1;
            let mut digits = 0;
            while cursor < bytes.len() && bytes[cursor].is_ascii_digit() && digits < 2 {
                cursor += 1;
                digits += 1;
            }
            if digits == 0 {
                return None;
            }
        }
        Some(&part[cursor..])
    }
    // Ranges: clocks joined by `-` or an en/em dash (`00:01.39-00:01.83`,
    // `00:00.0\u{2013}00:19.0`); a single clock is a one-element range.
    let Some(remaining) = clock(token) else {
        return false;
    };
    let mut rest = remaining;
    loop {
        let rest_after_separator = rest
            .strip_prefix('-')
            .or_else(|| rest.strip_prefix('\u{2013}'))
            .or_else(|| rest.strip_prefix('\u{2014}'));
        let Some(rest_after_separator) = rest_after_separator else {
            return rest.is_empty();
        };
        let Some(remaining) = clock(rest_after_separator) else {
            return false;
        };
        rest = remaining;
    }
}

/// Vocal-attribute vocabulary for the leading style-annotation run (see
/// [`is_voice_attribute_run`]): SALM occasionally prefixes speech with a
/// comma list describing the voice. Measured on bonnie's slice 3 the raw
/// decode was `<ev:voice> Female, young, high-pitched, excited, fast,
/// playful, energetic, enthusiastic, childlike, high-pitched`; stripping the
/// `<ev:voice>` tag leaves the descriptor list, which is never part of the
/// spoken transcript. The list leads with demographic descriptors ("female",
/// "young") before the vocal qualities, so both groups are vocabulary.
/// lobster's slice 1 measured the same shape with group-descriptor nouns:
/// "Female, child, male, adult, elderly, group, crowd".
///
/// The vocabulary is deliberately narrow: only words that plausibly head a
/// SALM voice annotation. The run must open the transcript and hold at least
/// two of them, so an attribute word inside genuine prose ("the childlike
/// wonder of it all", "young children were playing") is not mistaken for one
/// -- a single descriptor followed by a non-descriptor is not a run.
const VOICE_ATTRIBUTE_TOKENS: [&str; 26] = [
    // Demographic descriptors that lead a SALM <ev:voice> annotation.
    "female",
    "male",
    "young",
    "old",
    "adult",
    "child",
    "elderly",
    "group",
    "crowd",
    // Vocal qualities.
    "high-pitched",
    "low-pitched",
    "excited",
    "playful",
    "energetic",
    "enthusiastic",
    "childlike",
    "whispering",
    "whispered",
    "shouting",
    "shouted",
    "nasal",
    "nasally",
    "breathy",
    "monotone",
    "fast",
    "slow",
];

/// The measured style-annotation shape: a head run of comma-separated
/// vocal-attribute tokens ("high-pitched, excited, fast, playful, ..." at
/// the head of bonnie's slice 3). The run must open the transcript and hold
/// at least two attribute tokens; genuine speech that happens to contain an
/// attribute word ("the childlike wonder of it all", "a fast, energetic
/// walk") does not match, because the run is only consulted at the very head
/// and every token before the first non-attribute word must be an attribute.
///
/// The run is contiguous: the first token outside the vocabulary ends it.
/// Tokens after that point are speech and are never touched, even when they
/// also look like attributes.
fn is_voice_attribute_run(text: &str) -> bool {
    leading_voice_attribute_hits(text) >= 2
}

/// Strip a leading vocal-attribute annotation run (see
/// [`is_voice_attribute_run`]) from the head of a transcript. Only the
/// comma-list head is examined, so an attribute word in mid-speech prose
/// ("the childlike wonder of it all") is kept.
/// Region-qualified English names a decode can echo at the head of a
/// transcript. The echo is an annotation of the language it heard, not speech
/// (measured on sakuracon: "American English I love sushi. ...").
const LANGUAGE_ECHO_PREFIXES: &[&str] = &[
    "american english",
    "australian english",
    "british english",
    "canadian english",
    "indian english",
    "irish english",
    "new zealand english",
    "scottish english",
    "south african english",
];

/// Case-insensitive ASCII prefix strip, returning the remainder.
fn strip_ascii_prefix_ci<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    let head = text.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then(|| &text[prefix.len()..])
}

/// Strip a leading language-name echo from `text`.
///
/// Conservative on purpose: only an exact known echo (a region-qualified
/// English name, or the served prompt's own hint sentence, "The speech is in
/// <language>.") followed by more text is removed. A lone leading language
/// word is ordinary speech ("English is hard.") and stays.
fn strip_leading_language_echo(text: &str) -> &str {
    let trimmed = text.trim_start();
    for echo in LANGUAGE_ECHO_PREFIXES {
        if let Some(rest) = strip_ascii_prefix_ci(trimmed, echo) {
            let rest = rest.trim_start_matches(['.', ',', ':', ';']).trim_start();
            if !rest.is_empty() {
                return rest;
            }
        }
    }
    if let Some(rest) = strip_ascii_prefix_ci(trimmed, "the speech is in ") {
        let token = rest.split_whitespace().next().unwrap_or("");
        let after = rest[token.len()..]
            .trim_start_matches(['.', ',', ':', ';'])
            .trim_start();
        if !token.is_empty() && !after.is_empty() {
            return after;
        }
    }
    text
}

fn strip_leading_voice_attributes(text: &str) -> &str {
    if !is_voice_attribute_run(text) {
        return text;
    }
    // Consume attribute tokens (commas and spaces are separators) until the
    // first token outside the vocabulary; the words after it are speech.
    let mut rest = text.trim_start();
    loop {
        let token: &str = rest
            .split(|c: char| c == ',' || c.is_whitespace())
            .next()
            .unwrap_or("");
        let cleaned = token
            .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-')
            .to_ascii_lowercase();
        if !VOICE_ATTRIBUTE_TOKENS.iter().any(|v| *v == cleaned) {
            return rest;
        }
        let after = &rest[token.len()..];
        let after = after.trim_start_matches([',', ' ', '\t']);
        if after.is_empty() {
            return "";
        }
        rest = after;
    }
}

/// Count the contiguous head run of voice-attribute tokens in `text`.
fn leading_voice_attribute_hits(text: &str) -> usize {
    let mut hits = 0;
    let mut rest = text.trim_start();
    loop {
        let token: &str = rest
            .split(|c: char| c == ',' || c.is_whitespace())
            .next()
            .unwrap_or("");
        let cleaned = token
            .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-')
            .to_ascii_lowercase();
        if !VOICE_ATTRIBUTE_TOKENS.iter().any(|v| *v == cleaned) {
            break;
        }
        hits += 1;
        let after = &rest[token.len()..];
        let after = after.trim_start_matches([',', ' ', '\t']);
        if after.is_empty() {
            break;
        }
        rest = after;
    }
    hits
}

/// Remove SALM scaffolding from a decoded transcript: tag markup, intra-decode
/// timing stamps and leading vocal-attribute runs.
///
/// The observed tags (`<ev:audio>`, `<ev:ev-step end="true" ...>`, `<voice>`,
/// `</ev:segment>`, misspellings like `<ev:asistant>`, and tags split across
/// word boundaries) are *free text* built from ordinary BPE pieces, not
/// vocabulary specials, so they can only be recognised textually. A literal
/// `<`/`>` pair in genuine speech is rare; anything that looks like a closed
/// tag is treated as markup. Unterminated fragments (`</ev:`, `<ev`) that the
/// decode cut off before their `>` are dropped token-wise, because keeping
/// them leaks the same scaffolding as the closed tags. Speaker tags can be
/// preserved for diarize mode.
fn strip_scaffolding_markup(text: &str, preserve_speaker_tags: bool) -> String {
    // Pass 1: closed `<...>` spans (unchanged behavior).
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut removed = false;
    while let Some(open) = rest.find('<') {
        out.push_str(&rest[..open]);
        let tail = &rest[open..];
        let Some(close) = tail.find('>') else {
            // Unterminated '<': the remainder may still hold markup
            // fragments; keep scanning them in pass 2.
            out.push_str(tail);
            rest = "";
            break;
        };
        let span = &tail[..=close];
        let after = &tail[close + 1..];
        // A SALM metadata block is a run of `<ev:key>value</ev:key>` pairs.
        // The values ("synthetic", "wav", "16", ...) are annotation data, not
        // speech, so drop the whole matched pair instead of just its tags.
        // A decode cut off before the closing tag leaves a value followed by
        // a truncated fragment, handled token-wise in pass 2.
        if let Some(key) = event_tag_key(span) {
            let close_tag = format!("</{key}>");
            if let Some(end) = find_ci(after, &close_tag).filter(|&i| i <= 128) {
                // Only a simple value pair (`<ev:key>value</ev:key>`) is
                // metadata: its value is one short token (a number, a clock,
                // "wav", "linear-pcm"). A wrapper around speech or another tag
                // keeps its content: "<ev:window-message>Two minute</ev:...>".
                let value = &after[..end];
                if !value.contains('<')
                    && !value.chars().any(char::is_whitespace)
                    && value.len() <= 24
                {
                    rest = &after[end + close_tag.len()..];
                    removed = true;
                    continue;
                }
            }
        }
        let keep = preserve_speaker_tags && is_speaker_markup(span);
        if !keep {
            removed = true;
        } else {
            out.push_str(span);
        }
        rest = after;
    }
    out.push_str(rest);
    // Pass 2: token-wise scaffolding (unterminated fragments, timing stamps).
    let mut cleaned = String::with_capacity(out.len());
    let mut removed_any = removed;
    for (i, token) in out.split_whitespace().enumerate() {
        if i > 0 {
            cleaned.push(' ');
        }
        if preserve_speaker_tags && is_speaker_markup(token) {
            cleaned.push_str(token);
            continue;
        }
        if is_markup_fragment(token) || is_timing_scaffold(token) {
            removed_any = true;
            continue;
        }
        cleaned.push_str(token);
    }
    let result = if !removed_any {
        // No tag/token removal: a leading voice-attribute annotation can
        // still open an otherwise clean transcript (measured on bonnie).
        strip_leading_voice_attributes(&out).to_owned()
    } else {
        // Tag/token removal leaves doubled/orphaned whitespace. The CTC
        // alignment target is whitespace-normalised by `clean_sot_transcript`,
        // so do the same here to keep `text` and the aligned words consistent.
        let normalized = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
        strip_leading_voice_attributes(&normalized).to_string()
    };
    strip_json_metadata_tail(strip_leading_language_echo(&result)).to_owned()
}

impl NemotronTranscribeGgmlExecutor {
    fn required_self_kv_positions(
        decoder_state: &crate::models::ggml_asr_executor::GgmlAsrDecoderState,
    ) -> Result<usize, NemotronTranscribeGgmlExecutorError> {
        match decoder_state {
            crate::models::ggml_asr_executor::GgmlAsrDecoderState::Planned(state) => Ok(state
                .allocations()
                .iter()
                .find(|allocation| allocation.logical.id == crate::models::nemotron_transcribe::capacity::NEMOTRON_TRANSCRIBE_SELF_KV_STATE_ID)
                // Use the envelope's reserve span, not the exact slice's
                // logical span: all slices of a longform request then share
                // one actor instead of allocating a new ~15 GB pack residency
                // for every distinct slice length.
                .map(|allocation| allocation.reserve.positions)
                .ok_or_else(|| NemotronTranscribeGgmlExecutorError::CapacityFailed {
                    reason: "decoder-state plan is missing the nemotron self-KV stream"
                        .to_string(),
                })?),
            crate::models::ggml_asr_executor::GgmlAsrDecoderState::NoPersistentState => Err(
                NemotronTranscribeGgmlExecutorError::CapacityFailed {
                    reason: "decoder-state plan declared no persistent state; the hybrid trunk requires one"
                        .to_string(),
                },
            ),
        }
    }

    fn map_unified_actor_error(
        error: PinnedRuntimeActorError,
    ) -> NemotronTranscribeGgmlExecutorError {
        NemotronTranscribeGgmlExecutorError::RuntimeOwnershipFailed {
            reason: error.to_string(),
        }
    }

    /// Resident lane-keyed runtime: the pack's encoder and decoder graphs
    /// are uploaded once per (pack content, lane, span) and reused by later
    /// requests through the pinned actor pool; the pack itself is re-mmap'd
    /// from the request's already-open source, never re-read from disk.
    fn checkout_unified_runtime(
        &self,
        preflight: &GgufRuntimeSourcePreflight,
        backend: GgmlCpuGraphBackend,
        required_span: usize,
        scratch_arena_t_mel: usize,
        residency: super::offload::HostResidencySpec,
    ) -> Result<NemotronTranscribeUnifiedRuntimeActor, NemotronTranscribeGgmlExecutorError> {
        let stable_span = stable_kv_span(required_span);
        let key = NemotronTranscribeUnifiedRuntimeCacheKey {
            content: PackContentKey::for_runtime_source(&preflight.runtime_source),
            lane: current_execution_lane_key(backend),
            required_span: stable_span,
            mtp: residency.mtp,
        };
        let quote_preflight = preflight.clone();
        self.unified_runtimes.checkout_or_try_build_with(
            key,
            move || {
                Ok((
                    0,
                    (
                        quote_preflight,
                        stable_span,
                        backend,
                        scratch_arena_t_mel,
                        residency,
                    ),
                ))
            },
            move |(preflight, decoder_span, backend, scratch_arena_t_mel, residency)| {
                NemotronTranscribePreparedRuntime::build(
                    &preflight,
                    backend,
                    decoder_span,
                    scratch_arena_t_mel,
                    &residency,
                )
                .map(|prepared| {
                    SystemMemoryOwner::without_allocation(NemotronTranscribeUnifiedRuntime {
                        prepared,
                    })
                })
            },
            Self::map_unified_actor_error,
        )
    }

    fn empty_transcription(audio_duration_seconds: f32) -> Transcription {
        Transcription {
            truncated_decodes: Vec::new(),
            unnamed_speakers: Vec::new(),
            text: String::new(),
            segments: vec![Segment {
                start: 0.0,
                end: audio_duration_seconds.max(0.0),
                text: String::new(),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: Vec::new(),
            }],
            longform: None,
            language: None,
            ..Default::default()
        }
    }

    fn execute_inner(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, NemotronTranscribeGgmlExecutorError> {
        if request.selected_family.adapter_id != NEMOTRON_TRANSCRIBE_GGML_ADAPTER_ID {
            return Err(NemotronTranscribeGgmlExecutorError::AdapterMismatch {
                expected: NEMOTRON_TRANSCRIBE_GGML_ADAPTER_ID,
                found: request.selected_family.adapter_id.to_string(),
            });
        }
        reject_unsupported_request_options(&request.request_options)?;
        if request.prepared_audio.sample_rate_hz
            != super::frontend::NEMOTRON_TRANSCRIBE_SAMPLE_RATE_HZ
        {
            return Err(NemotronTranscribeGgmlExecutorError::FrontendFailed {
                reason: format!(
                    "nemotron-transcribe requires a 16 kHz mono PCM signal, got {} Hz",
                    request.prepared_audio.sample_rate_hz
                ),
            });
        }
        let preflight = request.runtime_source_preflight();
        let samples = downmix_prepared_audio(&request.prepared_audio);
        let audio_duration_seconds = samples.len() as f32 / 16_000.0;
        if prompt::is_near_digital_silence(samples.as_ref()) {
            return Ok(GgmlAsrExecutionResult {
                transcription: Self::empty_transcription(audio_duration_seconds),
                carry_context: None,
                decode_truncation: None,
            });
        }

        // --- decoder-state span from the planner's output ---
        let required_span = Self::required_self_kv_positions(&request.decoder_state)?;

        // --- backend ---
        let backend = request.resolved_runtime.backend();

        // --- frontend ---
        let frontend = NemotronMelFrontend::from_preflight_fb(preflight)?;
        let NemotronMelFeatures { features, frames } = frontend.extract(samples.as_ref())?;
        let sub = super::frontend::NEMOTRON_TRANSCRIBE_HOP_LENGTH;
        let _ = sub;
        let t_out = frames.div_ceil(8);
        let t_padded = t_out * 8;
        let asr_mel = normalize_per_feature(&features, frames);
        let asr_mel = pad_mel(&asr_mel, frames, t_padded);
        let diar_mel = pad_mel(&features, frames, t_padded);

        // --- resident unified runtime (lane-keyed, reused across requests) ---
        // The same residency plan feeds the loader, the KV topology and the
        // runtime cache key, so the MTP bit can never disagree between them.
        // The MTP tier is a device-memory decision on any GPU lane; the host
        // offload split only applies to the scheduler-backed Hybrid placement.
        let residency = if backend.is_gpu_class() {
            let mut residency =
                super::offload::compute_host_residency(backend, &preflight.tensor_index);
            if !matches!(
                crate::models::native_execution_services::current_execution_placement(),
                Some(crate::device::execution_policy::ExecutionPlacement::Hybrid)
            ) {
                residency.offload = None;
            }
            residency
        } else {
            super::offload::HostResidencySpec::default()
        };
        let actor = self.checkout_unified_runtime(
            preflight,
            backend,
            required_span,
            // A diarization-only pass runs bounded speaker windows, not the
            // fused graph over the whole recording: no whole-recording arena.
            if request.request_options.diarization_only {
                0
            } else {
                t_padded
            },
            residency,
        )?;
        let control = Arc::clone(&request.execution_context.control);
        let decode_work_progress = request
            .execution_context
            .decode_work_progress_observer()
            .cloned();
        let unstable_decode_text = request
            .execution_context
            .unstable_decode_text_observer()
            .cloned();
        let in_decoder_speakers = request.request_options.in_decoder_speakers;
        let speaker_timeline_requested = request.request_options.speaker_timeline_requested;
        let diarization_only = request.request_options.diarization_only;
        let task = request.request_options.task;
        let language = request.request_options.language.clone();
        let word_timestamps = request.request_options.word_timestamps;
        // Effective CTC switch: a translation is never aligned back onto the
        // source speech, even though the caller's word-timestamp flag is kept
        // for the fail-closed rejection above.
        let alignment_enabled = ctc_alignment_enabled(task, word_timestamps);
        // P1 #8: the audibility override (no-voice and clean-stop-empty gates)
        // reads the slice's PCM inside the actor closure; own a copy so the
        // closure stays 'static like everything else it captures.
        let audible_samples: Vec<f32> = samples.to_vec();

        actor
            .call_mut_fallible(move |runtime| -> Result<GgmlAsrExecutionResult, NemotronTranscribeGgmlExecutorError> {
                let prepared = &mut runtime.prepared;

                // --- PE encoder ---
                // A diarization-only request never builds the fused graph: it
                // runs the streaming speaker branch window by window below,
                // which is what keeps an hour-long recording bounded.
                let encoder_output = if diarization_only {
                    None
                } else {
                    Some(prepared.encoder.encode(&diar_mel, &asr_mel, t_padded)?)
                };
                // Keep the encoder's scheduler working set resident so the
                // next same-shaped slice reuses it instead of freeing and
                // re-admitting at every seam. Default on; the off switch
                // (OPENASR_NEMOTRON_NO_RETAIN_ENCODE_SCRATCH=1) restores the
                // historical per-slice release.
                if encoder_output.is_some() && !nemotron_retain_encode_scratch() {
                    prepared.encoder.release_transient_compute_memory()?;
                }

                // --- diarization-only: the encoder already answered ---
                // The reference's `diarize()` ends at the encoder output: the
                // 10 ms Sortformer activity is the product, no prompt and no
                // decode run. Over a recording longer than one 40 s window the
                // speaker branch carries its cache/FIFO state exactly as the
                // reference does, so one speaker identity spans the whole
                // recording. Turns are returned on the transcript's dedicated
                // field (never as empty-text segments).
                if diarization_only {
                    let silence = prepared.encoder.silence_embedding().to_vec();
                    let activity = super::speaker_stream::run_speaker_stream(
                        &features,
                        frames,
                        super::frontend::NEMOTRON_TRANSCRIBE_N_MELS,
                        &silence,
                        |previous, window_mel, window_frames| {
                            if control.is_canceled() {
                                return Err(NemotronTranscribeGgmlExecutorError::EncoderFailed {
                                    reason: "request canceled".to_string(),
                                });
                            }
                            prepared
                                .encoder
                                .encode_speaker_window(previous, window_mel, window_frames)
                                .map(|out| super::speaker_stream::SpeakerWindowProbs {
                                    chunk: out.chunk,
                                    p80: out.p80,
                                    p10: out.p10,
                                })
                                .map_err(NemotronTranscribeGgmlExecutorError::from)
                        },
                    )?;
                    let segments = super::ctc_align::diarization_segments(
                        Some(&activity.activity10),
                        activity.frames10,
                        super::encoder_graph::NEMOTRON_TRANSCRIBE_NUM_SPEAKERS,
                        0.01,
                        f64::from(audio_duration_seconds),
                        0.0,
                    );
                    let diarization = super::speaker_turns::diarization_turns(&segments, &[]);
                    return Ok(GgmlAsrExecutionResult {
                        transcription: Transcription {
                            diarization,
                            ..Default::default()
                        },
                        carry_context: None,
                        decode_truncation: None,
                    });
                }
                let encoder_output = encoder_output.expect("the non-diarization path encoded");

                // P1 #8: Sortformer under-reads singing, so a loud sung slice
                // can fail BOTH halves of the speaker-probability gates: the
                // no-voice gate above (never one frame over 0.5 -> empty, no
                // truncation signal -- coming's second chunk [20,35.2] holds
                // 15.2 s of sung words and came back empty this way) and the
                // clean-stop-empty gate below (speech_fraction < 0.25). When
                // the slice's own audio energy says it is audible, let the
                // decode run anyway: the CTC evidence floors that reject
                // music hallucinations are the adoption gate, not this gate.
                // A quiet slice keeps the historical empty result.
                let voice = encoder_output
                    .speaker_probs
                    .iter()
                    .any(|&p| p > NEMOTRON_TRANSCRIBE_SPEAKER_ACTIVITY_THRESHOLD);
                let audible = slice_is_audible(audible_samples.as_ref());
                // A slice decoded only because it was loud (Sortformer said
                // no-voice) is held to the CTC evidence gate at assembly: its
                // primary text must place at least one word or it is a music
                // bed's fluent description and must not be emitted.
                let audible_override = !voice && audible;
                if !voice && !audible {
                    return Ok(GgmlAsrExecutionResult {
                        transcription: Self::empty_transcription(audio_duration_seconds),
                        carry_context: None,
                        decode_truncation: None,
                    });
                }
                if audible_override {
                    eprintln!(
                        "openasr_nemotron_transcribe stage=decode event=no_voice_gate status=overridden reason=audible_slice"
                    );
                }

                // --- prompt ---
                // One selection function with the capacity planner: the
                // instruction and hint here are exactly what sized the KV span.
                let plan = prompt::build_request_prompt(
                    &prepared.tokenizer,
                    task,
                    in_decoder_speakers,
                    language.as_deref(),
                )?;
                let audio_rows = encoder_output.frames;
                let decode_text_token_ids =
                    |token_ids: &[u32]| -> Result<String, Seq2SeqGreedyDecodeError> {
                        prepared
                            .tokenizer
                            .decode_text_token_ids(token_ids)
                            .map_err(|error| Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                                reason: error.to_string(),
                            })
                    };
                // One decode pass over the audio-spliced prompt. Each pass
                // prefills the resident session from scratch (it resets its
                // arenas at prefill), so a second pass re-decodes the SAME
                // encoder output under a different prompt: the reference's
                // one-shot empty-transcript fallback.
                let projections = &encoder_output.projections;

                // Forced-alignment evidence for ladder round selection. The
                // CTC head projects only the round's target columns, so this
                // must re-run per candidate; it is still much cheaper than an
                // extra decoder pass. Returns the acoustic evidence struct
                // (mean/density per-frame path score, aligned word count,
                // failed-stream/unmatched count, anchored-frame coverage).
                //
                // One function, not two closures: both the whole-slice and
                // the frame-range variants need `&mut` access to the CTC
                // head, and two closures over the same `prepared` would not
                // type-check. `states`/`state_frames` select the encoder
                // frame range; `duration`/`time_offset` map its CTC grid
                // back onto slice time.
                let ev_speakers = super::encoder_graph::NEMOTRON_TRANSCRIBE_NUM_SPEAKERS;
                // The encoder returns speaker probabilities speaker-major
                // ([speaker * frames + t]); the aligner expects frame-major
                // ([t * speakers + speaker]). Built once for every alignment
                // in this slice.
                let mut speaker_probs = vec![0.0f32; encoder_output.frames * ev_speakers];
                for t in 0..encoder_output.frames {
                    for spk in 0..ev_speakers {
                        speaker_probs[t * ev_speakers + spk] =
                            encoder_output.speaker_probs[spk * encoder_output.frames + t];
                    }
                }
                let ev_config = AlignmentConfig {
                    max_word_frames: 12 * CTC_UPSAMPLING,
                    ..Default::default()
                };
                let ctc_evidence =
                    |ctc_head: &mut CtcHeadRuntime,
                     ctc_spm: &CtcSpm,
                     text: &str,
                     states: &[f32],
                     state_frames: usize,
                     duration: f32,
                     time_offset: f64,
                     activity_from_frame: usize|
                     -> Option<NemotronCtcEvidence> {
                        if !alignment_enabled || state_frames == 0 {
                            return None;
                        }
                        let transcript = clean_sot_transcript(text, &[]);
                        if transcript.is_empty() {
                            return None;
                        }
                        let ctc_frames = state_frames * CTC_UPSAMPLING;
                        let targets = match alignment_targets(ctc_spm, &transcript, CTC_BLANK_ID, ctc_frames)
                        {
                            Ok(t) => t,
                            Err(reason) => {
                                eprintln!(
                                    "openasr_nemotron_transcribe stage=ctc_evidence event=targets_failed reason={reason} state_frames={state_frames} text_chars={}",
                                    transcript.chars().count()
                                );
                                return None;
                            }
                        };
                        // The CTC head runs over a STATE-RANGE slice (the
                        // window's own frames for a guard-tail window), not
                        // the whole encoder output: every grid the alignment
                        // consumes must describe the states actually passed,
                        // or the word windows are measured against a grid
                        // wider than the audio the text was decoded from (and
                        // the head's own shape check fails on the mismatch).
                        // `activity_from_frame` is the 80 ms frame the state
                        // range starts at, so the Sortformer activity below is
                        // cut to the same range.
                        let logits = match ctc_head
                            .logits(states, state_frames, &targets.columns)
                        {
                            Ok(l) => l,
                            Err(error) => {
                                eprintln!(
                                    "openasr_nemotron_transcribe stage=ctc_evidence event=logits_failed reason={error} state_frames={state_frames}"
                                );
                                return None;
                            }
                        };
                        let _ = ctc_head.release_transient_compute_memory();
                        let emissions: Vec<f32> = logits.iter().map(|&v| bf16_round(v)).collect();
                        // Windowed speaker/activity grids: the encoder's
                        // 80 ms `speaker_probs` is speaker-major
                        // (`[spk * frames + t]`), so its sub-range is a
                        // strided copy per speaker into the aligner's
                        // frame-major layout. The 10 ms `speaker_probs10` is
                        // frame-major (`[t10 * speakers + spk]`, 8 rows of
                        // 8 speakers per 80 ms frame -- see the ggml shape
                        // `(n_spk, 8T)` with ne0 = speakers), so the window's
                        // sub-range is one contiguous slice. A whole-slice
                        // range passes the prebuilt arrays through unchanged.
                        // The window's own activity grid is what the
                        // diarization refinement must see: whole-slice
                        // activity would place the window's words against
                        // audio intervals they never sat in (every word
                        // unmatched -> the failed-anchor gate rejects the
                        // candidate).
                        let win_speaker_probs: Vec<f32>;
                        let speaker_ref: &[f32] = if state_frames == encoder_output.frames
                            && activity_from_frame == 0
                        {
                            &speaker_probs
                        } else {
                            win_speaker_probs = (0..(state_frames * ev_speakers))
                                .map(|i| {
                                    let t = i / ev_speakers;
                                    let spk = i % ev_speakers;
                                    encoder_output.speaker_probs
                                        [spk * encoder_output.frames + activity_from_frame + t]
                                })
                                .collect();
                            &win_speaker_probs
                        };
                        let win_activity10: Vec<f32>;
                        let activity_ref: &[f32] = if state_frames == encoder_output.frames
                            && activity_from_frame == 0
                        {
                            &encoder_output.speaker_probs10
                        } else {
                            let end10 = (activity_from_frame + state_frames)
                                .min(encoder_output.frames)
                                * 8;
                            win_activity10 = encoder_output.speaker_probs10
                                [activity_from_frame * 8 * ev_speakers..end10 * ev_speakers]
                                .to_vec();
                            &win_activity10
                        };
                        // `align_record` derives the CTC frame stride as
                        // `duration / frames`: `duration` is the whole slice's
                        // seconds, so a windowed state range (any range other
                        // than the full slice) must scale it to the range's
                        // own frames, or every word anchor lands stretched by
                        // slice_seconds / window_seconds.
                        let align_duration = f64::from(duration) * state_frames as f64
                            / encoder_output.frames.max(1) as f64;
                        let inputs = AlignmentInputs {
                            log_probs: &emissions,
                            frames: ctc_frames,
                            speaker_probs: Some(speaker_ref),
                            speaker_frames: state_frames,
                            speakers: ev_speakers,
                            activity10: Some(activity_ref),
                            // The activity grid counts 10 ms rows (8 per 80 ms
                            // frame); the reference passes `activity10_frames
                            // = probs10.size() / n_spk` (ctc_timestamp.cpp).
                            label_frames: state_frames * 8,
                            label_speakers: ev_speakers,
                            label_seconds: 0.01,
                            duration: align_duration,
                            time_offset,
                        };
                        let aligned = match align_record(&targets, &inputs, &ev_config) {
                            Ok(a) => a,
                            Err(reason) => {
                                eprintln!(
                                    "openasr_nemotron_transcribe stage=ctc_evidence event=align_failed reason={reason} state_frames={state_frames} text_chars={}",
                                    transcript.chars().count()
                                );
                                return None;
                            }
                        };
                        // The Viterbi score accumulates a term on EVERY frame
                        // (mostly blank), so normalising by label count rewards
                        // short hallucinated texts. Per-frame normalisation keeps
                        // the denominator fixed across candidate texts.
                        let total: f32 = aligned.scores.iter().sum();
                        let mean = total / ctc_frames as f32;
                        // Density: the same total restricted to the frames the
                        // words anchor to. A genuine recovery keeps strong
                        // emission where its words sit; hallucinated text over a
                        // music bed anchors to few weak-emission frames, so its
                        // density stays near its (low) mean.
                        let mut anchor_mask = vec![false; ctc_frames];
                        let mut anchored_frames = 0usize;
                        for word in &aligned.words {
                            let start = word.start_frame.max(0).min(ctc_frames as i32 - 1);
                            let end = word.end_frame.max(start).min(ctc_frames as i32 - 1);
                            for t in start..=end {
                                if !anchor_mask[t as usize] {
                                    anchor_mask[t as usize] = true;
                                    anchored_frames += 1;
                                }
                            }
                        }
                        let density = if anchored_frames > 0 {
                            total / anchored_frames as f32
                        } else {
                            f32::NEG_INFINITY
                        };
                        let failed = aligned.failed_streams.len()
                            + aligned.refinement.unmatched_words.max(0) as usize;
                        if std::env::var("OPENASR_NEMOTRON_GUARD_TAIL_DEBUG").is_ok() {
                            for w in aligned.words.iter().take(6) {
                                eprintln!(
                                    "openasr_nemotron_transcribe stage=ctc_evidence event=word w={:?} start={:.3} end={:.3} col={}",
                                    w.word, w.start, w.end, w.column
                                );
                            }
                            for seg in aligned.diarization.iter().take(6) {
                                eprintln!(
                                    "openasr_nemotron_transcribe stage=ctc_evidence event=seg spk={} start={:.3} end={:.3}",
                                    seg.speaker, seg.start, seg.end
                                );
                            }
                            eprintln!(
                                "openasr_nemotron_transcribe stage=ctc_evidence event=detail state_frames={state_frames} offset={time_offset} words={} failed_streams={} unmatched={} diarization_segments={} mean={mean:.3} density={density:.3}",
                                aligned.words.len(),
                                aligned.failed_streams.len(),
                                aligned.refinement.unmatched_words,
                                aligned.diarization.len(),
                            );
                        }
                        Some(NemotronCtcEvidence {
                            mean,
                            density,
                            words: aligned.words.len(),
                            failed,
                            coverage: anchored_frames as f32 / ctc_frames as f32,
                        })
                    };

                // One scratch allocation for every decode pass in this slice
                // (primary, ladder rounds and the fallback prompt). Reusing
                // it avoids the repeated large prompt-embedding allocations
                // that churn GPU-backed host memory across ladder rounds.
                let mut decode_scratch = NemotronDecodeScratch::default();
                let decode_pass =
                    |decoder: &mut NemotronTranscribeDecodeSession,
                     embed_table: &MappedTokenEmbeddingTable,
                     plan: &prompt::NemotronTranscribePromptPlan,
                     projections: &[f32],
                     scratch: &mut NemotronDecodeScratch,
                     temperature: f32,
                     sample_seed: u64,
                     budget_seconds: f32,
                     plan_audio_rows: usize|
                     -> Result<crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeResult,
                               NemotronTranscribeGgmlExecutorError> {
                    let decode_config = BuiltinSeq2SeqDecodePolicyConfigInput {
                        initial_prompt_tokens: plan.prompt_token_ids(plan_audio_rows),
                        eot_token_id: NEMOTRON_TRANSCRIBE_EOT_TOKEN_ID,
                        vocab_size: 131_072,
                        // Match the KV topology's duration-scaled budget: the
                        // resident self-KV span is planned from
                        // `output_budget_for_seconds` for the envelope, so a
                        // larger driver cap would let a long decode walk off
                        // the end of the allocated KV positions. A continuation
                        // pass budgets its own (shorter) window so the guard's
                        // own tail logic can never walk off the KV span either.
                        max_generated_tokens: prompt::output_budget_for_seconds(budget_seconds),
                    };
                    let prompt_len = decode_config.initial_prompt_tokens.len();
                    // The resident session resets its arenas itself at prefill.
                    let mut step_executor = NemotronTranscribeResidentAudioDecodeStepExecutor::new(
                        decoder,
                        embed_table,
                        plan.prefix_ids.as_slice(),
                        plan.suffix_ids.as_slice(),
                        projections,
                        scratch,
                        2688,
                        prompt_len,
                        temperature,
                        sample_seed,
                    );
                    let decoded = run_builtin_seq2seq_decode_policy(
                        crate::arch::NEMOTRON_TRANSCRIBE_DECODE_POLICY_ID,
                        &decode_config,
                        &(),
                        None,
                        &mut step_executor,
                        &decode_text_token_ids,
                        &control,
                        decode_work_progress.as_ref(),
                        unstable_decode_text.as_ref(),
                    );
                    match decoded {
                        Ok(result) => Ok(result),
                        Err(Seq2SeqGreedyDecodeError::EotNotReachedBeforeMaxTokens {
                            generated_tokens,
                            generated_probabilities,
                            ..
                        }) => {
                            // Reaching the budget is a degraded decode, not a
                            // failed request: keep the generated prefix and
                            // report the shortfall as a budget truncation (the
                            // same salvage the other seq2seq families use).
                            let text = decode_text_token_ids(&generated_tokens).map_err(|error| {
                                NemotronTranscribeGgmlExecutorError::DecodeFailed {
                                    reason: error.to_string(),
                                }
                            })?;
                            Ok(crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeResult {
                                generated_tokens,
                                generated_probabilities,
                                text,
                                stop_reason:
                                    crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeStopReason::BudgetExhausted,
                                guard_trip_ngram_len: None,
                            })
                        }
                        Err(error) => Err(NemotronTranscribeGgmlExecutorError::DecodeFailed {
                            reason: error.to_string(),
                        }),
                    }
                };
                let mut result = decode_pass(
                    &mut prepared.decoder,
                    &prepared.embed_table,
                    &plan,
                    projections,
                    &mut decode_scratch,
                    0.0,
                    0,
                    audio_duration_seconds,
                    audio_rows,
                )?;
                // Strip SALM scaffolding before the emptiness check. A decode
                // that emitted only event markup carries no transcript, so it
                // must take the same recovery as a step-0 stop token; checking
                // before the strip left those slices empty with no fallback.
                // Owned so the borrow of `result.text` does not outlive the
                // later `result = ...` recovery assignments.
                let raw_text = result.text.trim().to_owned();
                let mut text = strip_scaffolding_markup(&raw_text, in_decoder_speakers);
                // Remember whether the PRIMARY decode tripped the guard: the
                // tail gate below must see the primary's stop reason even when
                // a later recovery pass (ladder round or empty-output
                // fallback) replaced `result` with a different stop reason.
                let primary_stop_was_guard_cut =
                    result.stop_reason
                        == crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard;
                // Same memory for the budget cut: a later recovery pass that
                // ends clean would otherwise hide the cut from the tail gate
                // (the gate reads the PRIMARY stop reason, not the surviving
                // result's). P0 #1: a budget cut keeps its placed prefix and
                // gets the same tail continuation the guard cut has.
                let primary_stop_was_budget_cut =
                    result.stop_reason
                        == crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeStopReason::BudgetExhausted;
                // A clean stop with no output is the model saying "nothing
                // here" (music, room tone): the fallback prompt would invent
                // a transcript. Recover only when the decode was cut short or
                // its entire output was scaffolding that stripped to empty.
                //
                // A clean empty stop on a *broadly voiced* slice is a
                // decode failure, not silence -- the no-voice gate only needs
                // one active frame, so real speech can clean-stop empty when
                // the decode collapses (measured: lobster's sung hook, slices
                // [95,115] and [114,134], clean-stop empty over fully voiced
                // audio while the truth carried the hook). Such a slice
                // re-enters the ladder by default; the CTC evidence gate still
                // decides adoption, so a music bed (low speech fraction) stays
                // empty. `OPENASR_NEMOTRON_NO_CLEAN_STOP_RECOVERY=1` restores
                // the historical "nothing here" behavior.
                let clean_stop_empty = result.stop_reason == crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeStopReason::StopToken
                    && text.is_empty();
                let speech_fraction = speaker_activity_fraction(
                    &encoder_output.speaker_probs,
                    encoder_output.frames,
                );
                let clean_stop_has_speech = clean_stop_empty
                    && nemotron_clean_stop_recovery_enabled()
                    // P1 #8: an audible slice joins the broadly-voiced shape.
                    // Sortformer under-reads singing, so coming's sung tail
                    // chunk [20,35.2] clean-stopped empty with a speech
                    // fraction under the bar while 15.2 s of sung words sat
                    // in truth; the slice's own energy is the trigger and the
                    // CTC evidence floors stay the adoption gate, so a quiet
                    // slice's "nothing here" still stands.
                    && (speech_fraction >= NEMOTRON_CLEAN_STOP_SPEECH_FRACTION
                        || slice_is_audible(audible_samples.as_ref()));
                if clean_stop_has_speech {
                    eprintln!(
                        "openasr_nemotron_transcribe stage=decode event=clean_stop_recovery status=fired speech_fraction={speech_fraction:.3}"
                    );
                }
                let needs_recovery = result.stop_reason.is_truncated()
                    || (!raw_text.is_empty() && text.is_empty())
                    || clean_stop_has_speech;

                // Whether the SURVIVING decode ended on a hard stop. The
                // empty-transcript fallback's adoption tier reads it (its
                // comment records why), so it is computed here even though
                // the guard-cut gate further down also uses it.
                let primary_cut = matches!(
                    result.stop_reason,
                    crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard
                        | crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeStopReason::BudgetExhausted
                );

                // Short CTC-scored recovery ladder. A sampled round replaces
                // the incumbent only if forced alignment says it fits the
                // SAME audio better (higher mean per-label path score) without
                // losing placed words or adding failed streams: unlike text
                // length, that signal cannot be gamed by fluent hallucination.
                let rungs = nemotron_temperature_ladder();
                if needs_recovery && !rungs.is_empty() && decode_recovery_enabled(task, in_decoder_speakers)
                {
                    let incumbent = ctc_evidence(
                        &mut prepared.ctc_head,
                        &prepared.ctc_spm,
                        &text,
                        &encoder_output.asr_states,
                        encoder_output.frames,
                        audio_duration_seconds,
                        0.0,
                        0,
                    );
                    eprintln!(
                        "openasr_nemotron_transcribe stage=temperature_ladder event=ladder_start stop_reason={:?} incumbent={:?}",
                        result.stop_reason,
                        incumbent
                    );
                    // Evaluate every rung before choosing: single-word
                    // fillers can win an early race on a noisy score, and a
                    // later rung may carry the real recovery.
                    let mut best_round: Option<(
                        crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeResult,
                        String,
                        NemotronCtcEvidence,
                    )> = None;
                    for (i, &temperature) in rungs.iter().enumerate() {
                        let seed = NEMOTRON_LADDER_BASE_SEED
                            .wrapping_add(i as u64)
                            .wrapping_mul(0x2545_F491_4F6C_DD1D);
                        let round = match decode_pass(
                            &mut prepared.decoder,
                            &prepared.embed_table,
                            &plan,
                            projections,
                            &mut decode_scratch,
                            temperature,
                            seed,
                            audio_duration_seconds,
                            audio_rows,
                        ) {
                            Ok(round) if !round.stop_reason.is_truncated() => round,
                            Ok(round) => {
                                eprintln!(
                                    "openasr_nemotron_transcribe stage=temperature_ladder event=round_skipped round={} temperature={} reason=truncated stop_reason={:?}",
                                    i + 2,
                                    temperature,
                                    round.stop_reason
                                );
                                continue;
                            }
                            Err(error) => {
                                eprintln!(
                                    "openasr_nemotron_transcribe stage=temperature_ladder event=round_skipped round={} temperature={} reason=error error={error}",
                                    i + 2,
                                    temperature
                                );
                                continue;
                            }
                        };
                        let round_text = strip_scaffolding_markup(round.text.trim(), false);
                        if round_text.is_empty() {
                            continue;
                        }
                        // Cheap textual gate first: a one-word filler
                        // ("Yeah.", "electronic", "Um") cannot be a recovery
                        // of a dropped phrase. Skipping it here avoids
                        // building a CTC graph for a round we cannot adopt.
                        if round_text.split_whitespace().count() < 3 {
                            eprintln!(
                                "openasr_nemotron_transcribe stage=temperature_ladder event=round_skipped round={} temperature={} reason=too_few_words text={:?}",
                                i + 2,
                                temperature,
                                round_text
                            );
                            continue;
                        }
                        let Some(evidence) = ctc_evidence(
                            &mut prepared.ctc_head,
                            &prepared.ctc_spm,
                            &round_text,
                            &encoder_output.asr_states,
                            encoder_output.frames,
                            audio_duration_seconds,
                            0.0,
                            0,
                        ) else {
                            continue;
                        };
                        let eligible = nemotron_recovery_adoptable(
                            evidence,
                            incumbent.map(|inc| (inc.mean, inc.words)),
                        );
                        let better = eligible
                            && best_round
                                .as_ref()
                                .is_none_or(|(_, _, best)| evidence.mean > best.mean);
                        eprintln!(
                            "openasr_nemotron_transcribe stage=temperature_ladder event=round_evidence round={} temperature={} score={:.3} density={:.3} words={} failed={} eligible={} text={:?}",
                            i + 2,
                            temperature,
                            evidence.mean,
                            evidence.density,
                            evidence.words,
                            evidence.failed,
                            eligible,
                            round_text
                        );
                        if better {
                            best_round = Some((round, round_text, evidence));
                        }
                    }
                    if let Some((round, round_text, evidence)) = best_round {
                        eprintln!(
                            "openasr_nemotron_transcribe stage=temperature_ladder event=round_adopted score={:.3} density={:.3} words={} text={:?}",
                            evidence.mean,
                            evidence.density,
                            evidence.words,
                            round_text
                        );
                        result = round;
                        text = round_text;
                    }
                }

                // P0 #1b: a budget cut whose prefix placed no words (no honest
                // coverage anchor: `covers_up_to_seconds` absent) spent its
                // whole token budget on a loop or scaffolding -- committing
                // that prefix keeps nothing. Route it into the fallback-prompt
                // retry below instead, so the music/noise-tolerant prompt gets
                // one shot at the whole slice (the CTC evidence gate still
                // decides adoption; a music bed stays rejected).
                let budget_cut_placed_no_words = task != TranscriptionTask::Translate
                    && primary_stop_was_budget_cut
                    && truncated_coverage_seconds(
                        &nemotron_transcript_words(
                            &mut prepared.ctc_head,
                            &prepared.ctc_spm,
                            &speaker_probs,
                            encoder_output.frames,
                            &encoder_output.speaker_probs10,
                            &text,
                            &encoder_output.asr_states,
                            encoder_output.frames,
                            0.0,
                            audio_duration_seconds,
                        )
                        .unwrap_or_default(),
                        true,
                    )
                    .is_none();
                if budget_cut_placed_no_words {
                    eprintln!(
                        "openasr_nemotron_transcribe stage=decode event=budget_cut_no_word_retry status=fired text_is_empty={}",
                        text.is_empty()
                    );
                    // The incumbent `text` spent the whole budget on a loop or
                    // fluent music description that the aligner placed NO
                    // words for. It describes nothing honest. Clearing it
                    // matters when the fallback below is rejected by CTC
                    // evidence: without this, `merged_text = text.clone()`
                    // at assembly emits that unalignable narrative as a
                    // text-only segment with zero words (bonnie's "The audio
                    // contains a loud, distorted electric guitar riff..."
                    // over a music bed). The fallback/ladder can still adopt
                    // their own evidence-passing text; if none passes, the
                    // slice honestly stays empty.
                    text.clear();
                }

                if (text.is_empty() || budget_cut_placed_no_words)
                    && decode_recovery_enabled(task, in_decoder_speakers)
                {
                    if !needs_recovery && !budget_cut_placed_no_words {
                        // Clean stop token with no output: respect the model's
                        // "nothing here" rather than inventing music/noise text.
                        eprintln!(
                            "openasr_nemotron_transcribe stage=decode event=empty_transcript_fallback status=skipped_clean_stop"
                        );
                    } else {
                        // The reference's one-shot empty-transcript fallback:
                        // the decode was cut short or emitted only scaffolding,
                        // so re-decode the same encoder output once under the
                        // music/noise-tolerant prompt. At most once: if this
                        // also comes back empty the result stands, now reported
                        // as a stop-token-before-content truncation. A
                        // no-word budget cut joins (P0 #1b): its prefix is
                        // scaffolding/loop tokens, and adoption below keeps it
                        // only when its own evidence passes.
                        eprintln!(
                            "openasr_nemotron_transcribe stage=decode event=empty_transcript_fallback status=fired"
                        );
                        let fallback_plan = prompt::build_served_prompt(
                            &prepared.tokenizer,
                            prompt::NEMOTRON_TRANSCRIBE_FALLBACK_PROMPT,
                            prompt::served_language_hint(task, language.as_deref()),
                        )?;
                        let fallback_result = decode_pass(
                            &mut prepared.decoder,
                            &prepared.embed_table,
                            &fallback_plan,
                            projections,
                            &mut decode_scratch,
                            0.0,
                            0,
                            audio_duration_seconds,
                            audio_rows,
                        )?;
                        let fallback_text =
                            strip_scaffolding_markup(fallback_result.text.trim(), in_decoder_speakers);
                        // Same acoustic-evidence test the ladder uses: a clean
                        // decode of music/noise can be fluent but its words do
                        // not sit on voiced frames. Without evidence (no word
                        // timestamps requested) keep the historical behavior.
                        let accept = match ctc_evidence(
                            &mut prepared.ctc_head,
                            &prepared.ctc_spm,
                            &fallback_text,
                            &encoder_output.asr_states,
                            encoder_output.frames,
                            audio_duration_seconds,
                            0.0,
                            0,
                        ) {
                            Some(evidence) => {
                                // This block runs when the incumbent text is
                                // empty, or when it is a no-word budget cut
                                // whose prefix placed nothing (P0 #1b), so the
                                // fallback re-decodes the ENTIRE slice: the
                                // anchorless shape the guard-tail rescue uses,
                                // gated on the same concentrated signature. A
                                // genuine short hook
                                // swallowed by a hard cut ("Tap, tap": mean
                                // 1.884, density 31.5, coverage 0.06)
                                // otherwise dies on the ordinary 3-word floor;
                                // flat task-meta text over a bed (mean 2.455,
                                // density 9.5, spread over the whole window)
                                // still fails the concentrated gate.
                                //
                                // Hard-cut shapes (guard or budget) join:
                                // their fallback re-decode of the whole
                                // window is the same anchorless rescue the
                                // tail walk runs, and the walk's 10-15 s
                                // windows measurably collapse the tap-bed
                                // shape to markup while the whole-window
                                // fallback prompt decodes it cleanly. A
                                // clean-stop-empty shape only joins when the
                                // slice is broadly voiced
                                // (`clean_stop_has_speech`): that gate is
                                // what keeps a music bed's invented text out.
                                let ok = nemotron_recovery_adoptable_with(
                                    evidence,
                                    None,
                                    clean_stop_has_speech || primary_cut,
                                );
                                if ok {
                                    eprintln!(
                                        "openasr_nemotron_transcribe stage=decode event=empty_transcript_fallback status=accepted_evidence score={:.3} density={:.3} words={} failed={} text={fallback_text:?}",
                                        evidence.mean,
                                        evidence.density,
                                        evidence.words,
                                        evidence.failed
                                    );
                                } else {
                                    eprintln!(
                                        "openasr_nemotron_transcribe stage=decode event=empty_transcript_fallback status=rejected_evidence score={:.3} density={:.3} words={} failed={} text={fallback_text:?}",
                                        evidence.mean,
                                        evidence.density,
                                        evidence.words,
                                        evidence.failed
                                    );
                                }
                                ok
                            }
                            None => {
                                if !fallback_text.is_empty() {
                                    eprintln!(
                                        "openasr_nemotron_transcribe stage=decode event=empty_transcript_fallback status=accepted_no_evidence text={fallback_text:?}"
                                    );
                                }
                                !fallback_text.is_empty()
                            }
                        };
                        if accept && !fallback_text.is_empty() {
                            result = fallback_result;
                            text = fallback_text;
                        }
                    }
                }
                // The guard-cut tail gate reads the PRIMARY decode's stop
                // reason: a later recovery pass (ladder round, empty-output
                // fallback) that ends clean would otherwise hide the cut --
                // the fallback's loop tokens are stripped, its result can
                // carry a clean stop, and the slice's uncovered tail would
                // then skip the window-ladder rescue entirely (gilbert's
                // [38,58] slice: primary collapsed into scaffolding markup
                // and exhausted its budget, the ladder round tripped the
                // guard but was discarded as truncated, and the gate saw
                // only the surviving clean-stop result and never ran).
                // A hard cut whose text strips to empty joins the gate on
                // either hard-stop reason: nothing was placed, the whole
                // window is uncovered, and the walk's per-window
                // CTC-evidence gates are what keep a bed from being
                // re-decoded into text.
                // (`primary_cut` itself is computed above, next to
                // `needs_recovery`, because the empty-transcript fallback's
                // adoption tier reads it too.)
                //
                // The clean-stop-empty shape joins the same gate: a clean
                // stop that placed no word on a broadly-voiced slice is a
                // decode collapse (measured: lobster's sung hook, slices
                // [95,115] and [114,134] -- the whole-window fallback prompt
                // also collapses there, exactly the geometry the window
                // ladder below exists for), and the walk's 15/10 s windows
                // are the untried lever. A music bed stays out: the walk's
                // per-window CTC-evidence gates are what keep a bed from
                // being re-decoded into text.
                // A budget cut joins the gate on either shape (P0 #1, same
                // walk the guard cut uses): with non-empty text its placed
                // prefix keeps the head and the walk fills the uncovered tail
                // (thriller's [38,58] slice lost 5 truth words past its
                // 17.81 s cover); with empty text the whole slice is the
                // anchorless tail, exactly the guard's empty-cut shape.
                // P1 #7: a CLEAN stop with text can still leave a large
                // uncovered tail (flip: clean stop at 8.97 s, truth carries
                // 16 "flip" repeats to 14.12 s). The whole-slice re-decodes
                // above do not fire for a clean stop with text (the model
                // said what it had), and no mid-span refill exists when the
                // recording fits one decode, so the tail had no recovery at
                // all. The early-tail gate joins the same window walk: its
                // head coverage anchors the walk exactly like a cut's, and
                // the per-window CTC-evidence gates decide adoption.
                //
                // The coverage anchor comes from the primary decode's own
                // text, aligned over the whole slice here: the head alignment
                // below has not run yet at this point, and a CTC pass is far
                // cheaper than a decoder pass, so the extra alignment is the
                // price of an honest anchor. It serves both the gate and the
                // walk (computed once, read twice).
                let head_text_for_coverage = text.clone();
                let mut continuation_words: Vec<crate::api::backend::WordTimestamp> = Vec::new();
                let mut continuation_text = String::new();
                let head_words_coverage_for_tail = if alignment_enabled {
                    nemotron_transcript_words(
                        &mut prepared.ctc_head,
                        &prepared.ctc_spm,
                        &speaker_probs,
                        encoder_output.frames,
                        &encoder_output.speaker_probs10,
                        &head_text_for_coverage,
                        &encoder_output.asr_states,
                        encoder_output.frames,
                        0.0,
                        audio_duration_seconds,
                    )
                    .and_then(|words| {
                        truncated_coverage_seconds(
                            &words,
                            result.stop_reason.is_truncated(),
                        )
                    })
                } else {
                    None
                };
                let clean_stop_early_tail = nemotron_clean_stop_tail_enabled()
                    && clean_stop_early_tail_seconds(
                        result.stop_reason,
                        &text,
                        audio_duration_seconds,
                        head_words_coverage_for_tail,
                    )
                    .is_some();
                let guard_cut = primary_stop_was_guard_cut
                    || (primary_cut && text.is_empty())
                    || primary_stop_was_budget_cut
                    || clean_stop_has_speech
                    || clean_stop_early_tail;

                // --- Guard-cut tail continuation (P0 step 1) ---
                // When the shared driver's degenerate-repeat guard cut the
                // decode short, the uncovered tail was never transcribed at
                // all: the whole-slice ladder above re-decodes the SAME
                // window and collapses into the same loop, and the fallback
                // prompt only fires on fully-empty output. Re-decode only the
                // uncovered tail (the frame range after the last placed
                // word's coverage anchor) under the fallback prompt, and
                // append it to the transcript when the tail's own CTC evidence
                // says its words sit on real emission there. The tail decode
                // never replaces the incumbent head; it only fills the hole.
                eprintln!(
                    "openasr_nemotron_transcribe stage=guard_tail event=gate stop_reason={:?} in_decoder_speakers={in_decoder_speakers} alignment_enabled={alignment_enabled} text_is_empty={}",
                    result.stop_reason,
                    text.is_empty()
                );
                if guard_cut && !in_decoder_speakers && alignment_enabled {
                    let head_coverage = head_words_coverage_for_tail;
                    let tail_seconds = match head_coverage {
                        Some(covered) => audio_duration_seconds - covered,
                        // No honest anchor (guard cut before any word placed):
                        // the whole slice is the tail; decoding it is exactly
                        // the fallback the empty-output path would have run.
                        None => audio_duration_seconds,
                    };
                    if tail_seconds < NEMOTRON_CONTINUATION_MIN_TAIL_SECONDS {
                        eprintln!(
                            "openasr_nemotron_transcribe stage=guard_tail event=skipped reason=tail_too_short tail_seconds={tail_seconds:.2}"
                        );
                    } else {
                        // Frame range the primary decode did not cover. The
                        // encoder grid is 80 ms per frame; the tail starts at
                        // the coverage anchor's frame (floor), so the boundary
                        // word's own frame is included. The merge below drops
                        // head words the tail decode re-places.
                        let frame_seconds = 0.08f32;
                        let tail_from = head_coverage
                            .map(|covered| (covered / frame_seconds).floor() as usize)
                            .unwrap_or(0)
                            .min(encoder_output.frames.saturating_sub(1));
                        let tail_duration =
                            audio_duration_seconds - tail_from as f32 * frame_seconds;
                        eprintln!(
                            "openasr_nemotron_transcribe stage=guard_tail event=fired head_coverage={:?} tail_from_frame={tail_from} tail_seconds={tail_duration:.2}",
                            head_coverage,
                        );
                        let tail_plan = prompt::build_served_prompt(
                            &prepared.tokenizer,
                            prompt::NEMOTRON_TRANSCRIBE_FALLBACK_PROMPT,
                            prompt::served_language_hint(task, language.as_deref()),
                        )?;
                        // Splice only the tail's encoder rows into the prompt:
                        // the decoder sees the uncovered audio from its first
                        // frame, so it cannot collapse into the head's loop.
                        // The plan's audio-row placeholder must match the
                        // spliced row count, or the prefill embedding has
                        // fewer rows than the prompt token ids expect.
                        // Window-size ladder: a long uncovered tail can still
                        // loop into the guard even when spliced without the
                        // head's frames (gilbert's [38,58] tail is 21 s of
                        // four fast back-to-back sentences; every full-tail
                        // pass collapses into the same n-gram cycle before a
                        // word is placed). The onboarding probes measured the
                        // same shape decoding cleanly at ~15 s windows, so the
                        // walk decodes from a moving start in fixed-length
                        // windows, splicing exactly one ladder step of encoder
                        // rows per pass (no more: the guard is a function of
                        // the audio the decoder actually sees), advancing past
                        // each window's last adopted word, and repeating until
                        // the remaining tail is below one ladder step. A
                        // window whose decode comes back empty or fails its
                        // evidence gate still advances by the full step, so a
                        // stubborn sub-window can never stall the rest of the
                        // tail. When the tail fits one step the first window
                        // IS the whole tail and this is the pre-ladder
                        // behavior.
                        let ladder = prompt::NEMOTRON_GUARD_TAIL_LADDER_STEPS;
                        // Tail-relative start: the first window covers the
                        // tail's own first frames. (Initializing with
                        // `tail_from` made the walk start past `tail_frames`
                        // whenever a coverage anchor landed in the second
                        // half of the slice -- flip's 8.97 s anchor on a
                        // 14.12 s slice -- so the loop never ran and the
                        // fired gate recovered nothing.)
                        let mut win_from = 0;
                        // The guard-tail walk runs on the TAIL's own frame
                        // index: `win_from` counts encoder frames from
                        // `tail_from`, and every splice/evidence/alignment
                        // offset adds `tail_from` back to reach slice /
                        // absolute time. (Slicing `asr_states`/`projections`
                        // with the tail-relative index would read past the
                        // tail's end into whatever follows in memory.)
                        let tail_frame_offset = tail_from;
                        let tail_frames = encoder_output.frames - tail_from;
                        // The CTC head's state width (the ASR tap's d_model),
                        // NOT the decoder's 2688 embedding width: slicing
                        // `asr_states` with the decoder width would misalign
                        // every window's state range.
                        let d_model = CTC_D_MODEL;
                        while win_from < tail_frames {
                            let target_rows = tail_frames - win_from;
                            // The largest ladder step that fits the remaining
                            // tail: the last window terminates the walk inside
                            // the slice, and the retry ladder below only
                            // shrinks from there.
                            let win_seconds = target_rows as f32 * frame_seconds;
                            let mut step_index = ladder
                                .iter()
                                .position(|&step| win_seconds >= step)
                                .unwrap_or(ladder.len() - 1);
                            loop {
                            let step_seconds = ladder[step_index];
                            let win_rows = ((step_seconds / frame_seconds) as usize)
                                .min(target_rows)
                                .max(1);
                            let abs_from = tail_frame_offset + win_from;
                            let win_projections: Vec<f32> = projections
                                [abs_from * 2688..(abs_from + win_rows) * 2688]
                                .to_vec();
                            eprintln!(
                                "openasr_nemotron_transcribe stage=guard_tail event=window from_frame={win_from} tail_seconds={win_seconds:.2} step={step_seconds:.1} rows={win_rows}"
                            );
                            let tail_result = decode_pass(
                                &mut prepared.decoder,
                                &prepared.embed_table,
                                &tail_plan,
                                win_projections.as_slice(),
                                &mut decode_scratch,
                                0.0,
                                0,
                                (win_rows as f32) * frame_seconds,
                                win_rows,
                            )?;
                            let tail_text =
                                strip_scaffolding_markup(tail_result.text.trim(), in_decoder_speakers);
                            if std::env::var("OPENASR_NEMOTRON_GUARD_TAIL_DEBUG").is_ok() {
                                eprintln!(
                                    "openasr_nemotron_transcribe stage=guard_tail event=window_raw from_frame={win_from} stop={:?} raw={:?} stripped={:?}",
                                    tail_result.stop_reason,
                                    tail_result.text.chars().take(120).collect::<String>(),
                                    tail_text.chars().take(120).collect::<String>()
                                );
                            }
                            let window_end = win_from + win_rows;
                            let mut recovered = false;
                            if tail_text.is_empty() {
                                eprintln!(
                                    "openasr_nemotron_transcribe stage=guard_tail event=empty_window stop_reason={:?} from_frame={win_from} raw={:?}",
                                    tail_result.stop_reason,
                                    tail_result.text.chars().take(60).collect::<String>()
                                );
                            } else if tail_text.split_whitespace().count()
                                < NEMOTRON_CONTINUATION_MIN_WORDS
                            {
                                eprintln!(
                                    "openasr_nemotron_transcribe stage=guard_tail event=rejected reason=too_few_words text={tail_text:?}"
                                );
                            } else {
                                // Window-restricted evidence: the CTC head
                                // scores the window text against ONLY the
                                // window's encoder frames, so a hallucination
                                // over the head's music bed cannot borrow
                                // score from frames this decode never saw.
                                // Adoption keeps the calibrated gates (word
                                // floor, score floor, failed-anchor rule); the
                                // incumbent margin is meaningless here (the
                                // head and tail cover disjoint audio).
                                let win_time_offset =
                                    (tail_frame_offset + win_from) as f64 * f64::from(frame_seconds);
                                let tail_evidence = ctc_evidence(
                                    &mut prepared.ctc_head,
                                    &prepared.ctc_spm,
                                    &tail_text,
                                    &encoder_output.asr_states[abs_from * d_model
                                        ..(abs_from + win_rows) * d_model],
                                    win_rows,
                                    audio_duration_seconds,
                                    win_time_offset,
                                    abs_from,
                                );
                                let adoptable = match tail_evidence {
                                    Some(evidence) => {
                                        // The whole-window shape is anchorless
                                        // when the primary decode placed no
                                        // word at all (`head_coverage` None):
                                        // its tail re-decode covers the entire
                                        // slice. Only that shape opts into the
                                        // wider diluted-mean ceiling; an
                                        // anchored cut keeps the strict bar.
                                        let ok = nemotron_recovery_adoptable_with(
                                            evidence,
                                            None,
                                            head_coverage.is_none(),
                                        );
                                        if ok {
                                            eprintln!(
                                                "openasr_nemotron_transcribe stage=guard_tail event=accepted_evidence score={:.3} density={:.3} coverage={:.3} words={} failed={} text={tail_text:?}",
                                                evidence.mean,
                                                evidence.density,
                                                evidence.coverage,
                                                evidence.words,
                                                evidence.failed
                                            );
                                        } else {
                                            eprintln!(
                                                "openasr_nemotron_transcribe stage=guard_tail event=rejected_evidence score={:.3} density={:.3} coverage={:.3} words={} failed={} text={tail_text:?}",
                                                evidence.mean,
                                                evidence.density,
                                                evidence.coverage,
                                                evidence.words,
                                                evidence.failed
                                            );
                                        }
                                        ok
                                    }
                                    None => {
                                        eprintln!(
                                            "openasr_nemotron_transcribe stage=guard_tail event=evidence_unavailable from_frame={win_from} text={tail_text:?}"
                                        );
                                        false
                                    }
                                };
                                if adoptable {
                                    // Align the window text against the
                                    // window's frames and offset the word
                                    // times into slice time. The head text
                                    // keeps its own whole-slice alignment
                                    // below (the appended text is re-aligned
                                    // there and would double-count the tail),
                                    // so only the window's own words are kept
                                    // here; the merge after that alignment
                                    // joins them with the head's.
                                    // Windowed speaker/activity grids: the
                                    // encoder's 80 ms `speaker_probs` is
                                    // speaker-major, so its sub-range is a
                                    // strided copy per speaker into the
                                    // aligner's frame-major layout; the 10 ms
                                    // `speaker_probs10` is frame-major
                                    // (`[t10 * speakers + spk]`, 8 rows of 8
                                    // speakers per 80 ms frame), so the
                                    // window's sub-range is one contiguous
                                    // slice (same shape the evidence closure
                                    // builds for its own alignment). A
                                    // whole-slice window passes the prebuilt
                                    // arrays through unchanged.
                                    let win_speaker_probs: Vec<f32>;
                                    let speaker_ref: &[f32] = if win_rows == tail_frames
                                        && tail_frame_offset == 0
                                    {
                                        &speaker_probs
                                    } else {
                                        let ev_speakers =
                                            super::encoder_graph::NEMOTRON_TRANSCRIBE_NUM_SPEAKERS;
                                        win_speaker_probs = (0..(win_rows * ev_speakers))
                                            .map(|i| {
                                                let t = i / ev_speakers;
                                                let spk = i % ev_speakers;
                                                encoder_output.speaker_probs
                                                    [spk * encoder_output.frames + abs_from + t]
                                            })
                                            .collect();
                                        &win_speaker_probs
                                    };
                                    let win_activity10: Vec<f32>;
                                    let activity10_ref: &[f32] =
                                        if win_rows == tail_frames && tail_frame_offset == 0 {
                                            &encoder_output.speaker_probs10
                                        } else {
                                            let ev_speakers =
                                                super::encoder_graph::NEMOTRON_TRANSCRIBE_NUM_SPEAKERS;
                                            let end10 = (abs_from + win_rows)
                                                .min(encoder_output.frames)
                                                * 8;
                                            win_activity10 = encoder_output.speaker_probs10
                                                [abs_from * 8 * ev_speakers..end10 * ev_speakers]
                                                .to_vec();
                                            &win_activity10
                                        };
                                    let tail_words = nemotron_transcript_words(
                                        &mut prepared.ctc_head,
                                        &prepared.ctc_spm,
                                        speaker_ref,
                                        encoder_output.frames,
                                        activity10_ref,
                                        &tail_text,
                                        &encoder_output.asr_states[abs_from * d_model
                                            ..(abs_from + win_rows) * d_model],
                                        win_rows,
                                        win_time_offset,
                                        audio_duration_seconds,
                                    );
                                    match tail_words {
                                        Some(window_words) => {
                                            // The head's whole-slice alignment
                                            // below runs on the head text
                                            // alone; appending the window text
                                            // there would make the aligner
                                            // double-place it, so each window's
                                            // own words (aligned here against
                                            // its frames) are merged in after
                                            // that alignment instead.
                                            if !continuation_text.is_empty() {
                                                continuation_text.push(' ');
                                            }
                                            continuation_text.push_str(&tail_text);
                                            // The window's words stay as
                                            // placed; the walk advances by the
                                            // window's own row count below, so
                                            // the next window picks up exactly
                                            // the frames this one did not
                                            // cover. The aligner may stretch
                                            // the window's text over frames
                                            // beyond the window (its emission
                                            // grid bounds the path, not where
                                            // the text sits), so advancing past
                                            // the last placed word instead
                                            // would skip the remaining tail
                                            // (gilbert's window 1 placed words
                                            // to ~58 s of a 15 s window and the
                                            // walk jumped straight past window
                                            // 2's audio).
                                            continuation_words.extend(window_words);
                                            recovered = true;
                                        }
                                        None => {
                                            eprintln!(
                                                "openasr_nemotron_transcribe stage=guard_tail event=alignment_unavailable status=degraded from_frame={win_from}"
                                            );
                                        }
                                    }
                                }
                            }
                            // A rejected window is retried once at the next
                            // smaller ladder step before the walk moves on:
                            // the same audio at a shorter window is a
                            // different decode (the guard is a function of
                            // the audio the decoder sees), and the onboarding
                            // probes measured the shorter windows decoding
                            // cleanly where the full tail collapsed. The
                            // retry never stalls the walk -- after the
                            // smallest step it advances by the window.
                            if recovered || step_index + 1 >= ladder.len() {
                                win_from = window_end;
                                break;
                            }
                            eprintln!(
                                "openasr_nemotron_transcribe stage=guard_tail event=window_retry from_frame={win_from} rejected_step={step_seconds:.1} retry_step={:.1}",
                                ladder[step_index + 1]
                            );
                            step_index += 1;
                            }
                        }
                        // Sort the adopted words once, after the walk
                        // finished; the merge after the head alignment joins
                        // them with the head's.
                        if !continuation_words.is_empty() {
                            continuation_words.sort_by(|a, b| {
                                a.start
                                    .total_cmp(&b.start)
                                    .then(a.end.total_cmp(&b.end))
                            });
                        }
                    }
                }

                // --- CTC word timestamps (transcript-independent head + host aligner) ---
                // Alignment is a best-effort enhancement: the reference returns
                // the transcript with timestamps unavailable when the head or
                // the aligner fails (a long/recovering decode can outgrow the
                // CTC grid), so a failure here must never fail the transcription.
                // The aligner's per-word speaker evidence (tag -> Sortformer
                // column, confidence) and its 10 ms diarization turns are kept:
                // the turn normalizer below consumes them instead of dropping
                // them after the diagnostic counters.
                struct NemotronSliceAlignment {
                    words: Vec<crate::api::backend::WordTimestamp>,
                    targets: Vec<super::ctc_align::TranscriptWord>,
                    rows: Vec<super::ctc_align::WordRow>,
                    diarization: Vec<super::ctc_align::Segment>,
                    mapping: Vec<(i32, i32)>,
                    failed_streams: usize,
                }
                let no_alignment = || NemotronSliceAlignment {
                    words: Vec::new(),
                    targets: Vec::new(),
                    rows: Vec::new(),
                    diarization: Vec::new(),
                    mapping: Vec::new(),
                    failed_streams: 0,
                };
                let aligned_slice = (|| -> Result<
                    NemotronSliceAlignment,
                    NemotronTranscribeGgmlExecutorError,
                > {
                    if !alignment_enabled {
                        return Ok(no_alignment());
                    }
                    let transcript = clean_sot_transcript(&text, &[]);
                    if transcript.is_empty() {
                        return Ok(no_alignment());
                    }
                    // `speaker_probs` (frame-major, built above) is the
                    // aligner's expected layout.
                    let ctc_frames = encoder_output.frames * CTC_UPSAMPLING;
                    let targets = alignment_targets(
                        &prepared.ctc_spm,
                        &transcript,
                        CTC_BLANK_ID,
                        ctc_frames,
                    )
                    .map_err(|reason| NemotronTranscribeGgmlExecutorError::WordTimestampsFailed {
                        reason: format!("CTC alignment targets: {reason}"),
                    })?;
                    let logits = prepared.ctc_head.logits(
                        &encoder_output.asr_states,
                        encoder_output.frames,
                        &targets.columns,
                    )
                    .map_err(|error| NemotronTranscribeGgmlExecutorError::WordTimestampsFailed {
                        reason: error.to_string(),
                    })?;
                    prepared.ctc_head.release_transient_compute_memory().map_err(|error| {
                        NemotronTranscribeGgmlExecutorError::WordTimestampsFailed {
                            reason: error.to_string(),
                        }
                    })?;
                    let emissions: Vec<f32> = logits.iter().map(|&v| bf16_round(v)).collect();
                    let config = AlignmentConfig {
                        max_word_frames: 12 * CTC_UPSAMPLING,
                        speaker_logprob_weight: timestamp_prior_weight(targets.streams.len()),
                        ..Default::default()
                    };
                    let inputs = AlignmentInputs {
                        log_probs: &emissions,
                        frames: ctc_frames,
                        speaker_probs: Some(&speaker_probs),
                        speaker_frames: encoder_output.frames,
                        speakers: super::encoder_graph::NEMOTRON_TRANSCRIBE_NUM_SPEAKERS,
                        activity10: Some(&encoder_output.speaker_probs10),
                        // The activity grid counts 10 ms rows: 8 per 80 ms
                        // encoder frame (`probs10.size() / n_spk` in the
                        // reference).
                        label_frames: 8 * encoder_output.frames,
                        label_speakers: super::encoder_graph::NEMOTRON_TRANSCRIBE_NUM_SPEAKERS,
                        label_seconds: 0.01,
                        duration: f64::from(audio_duration_seconds),
                        time_offset: 0.0,
                    };
                    let aligned = align_record(&targets, &inputs, &config).map_err(|reason| {
                        NemotronTranscribeGgmlExecutorError::WordTimestampsFailed {
                            reason: format!("CTC alignment: {reason}"),
                        }
                    })?;
                    let failed_streams = aligned.failed_streams.len();
                    let mapping = aligned.mapping.clone();
                    let diarization = aligned.diarization.clone();
                    let rows = aligned.words;
                    let words = public_words(&rows)
                        .into_iter()
                        .map(|row| {
                            let unit = &targets.words[row.word];
                            crate::api::backend::WordTimestamp {
                                word: if unit.display.is_empty() {
                                    unit.word.clone()
                                } else {
                                    unit.display.clone()
                                },
                                start: row.start as f32,
                                end: row.end as f32,
                                confidence: row.confidence,
                                speaker: (in_decoder_speakers && row.tag >= 0).then(|| {
                                    crate::diarize::contract::SpeakerId(row.tag as u32).label()
                                }),
                            }
                        })
                        .collect();
                    Ok(NemotronSliceAlignment {
                        words,
                        targets: targets.words,
                        rows,
                        diarization,
                        mapping,
                        failed_streams,
                    })
                })();
                let mut words = match &aligned_slice {
                    Ok(aligned) => aligned.words.clone(),
                    Err(error) => {
                        eprintln!(
                            "openasr_nemotron_transcribe stage=word_timestamps event=alignment_unavailable status=degraded reason={error}"
                        );
                        Vec::new()
                    }
                };
                // P1 #8 safety: a slice admitted ONLY because its waveform was
                // audible (Sortformer read it as no-voice) must earn its
                // transcript with acoustic evidence, as the override's own
                // comment promises. The fallback/ladder/tail paths vet their
                // text with CTC evidence, but the PRIMARY decode never was:
                // a loud music bed can prompt a fluent description ("The
                // audio contains a loud, distorted electric guitar riff...")
                // that the aligner places on ZERO voiced frames. Emit nothing
                // instead of a fabricated text-only segment. Genuine sung
                // words (coming's hook) place high-confidence words and pass.
                if audible_override && !text.is_empty() && words.is_empty() && continuation_words.is_empty() {
                    eprintln!(
                        "openasr_nemotron_transcribe stage=decode event=audible_override status=rejected_no_alignment reason=music_bed_text"
                    );
                    text.clear();
                }
                // The adopted tail words were aligned against the tail's own
                // encoder frames (offset into slice time). The head's
                // whole-slice alignment above ran on the head text alone (the
                // tail text is never appended there -- re-aligning the
                // combined text would double-place the tail). Merge: drop
                // head words that sit inside the adopted tail span so the
                // seam does not double-place the boundary word, then sort.
                let mut merged_text = text.clone();
                if !continuation_words.is_empty() {
                    merged_text = format!("{merged_text} {continuation_text}");
                    if let Some(first_tail) =
                        continuation_words.iter().map(|w| w.start).reduce(f32::min)
                    {
                        words.retain(|word| word.end < first_tail);
                    }
                    words.extend(std::mem::take(&mut continuation_words));
                    words.sort_by(|a, b| {
                        a.start
                            .total_cmp(&b.start)
                            .then(a.end.total_cmp(&b.end))
                    });
                }

                // P0 #3: on a slice whose decode ended truncated, drop the
                // trailing low-confidence run (the aligner can place a cut
                // decode's last hallucinated tokens ~20 s past real speech;
                // claire-uvr's 0.002-confidence "person" did exactly that and
                // stretched the fit). Runs before the coverage anchor below so
                // the dropped words cannot anchor it.
                let slice_truncated = result.stop_reason.is_truncated();
                let dropped_tail =
                    drop_truncated_tail_low_confidence(&mut words, slice_truncated, audio_duration_seconds);
                // The segment text must not keep words the timeline no longer
                // places: strip the dropped words' tokens (whitespace-split,
                // punctuation-stripped match -- the aligner's units and the
                // text's tokens differ in punctuation) from the tail end.
                if !dropped_tail.is_empty() {
                    let mut remaining: Vec<&str> = merged_text.split_whitespace().collect();
                    for dropped in &dropped_tail {
                        let needle = dropped
                            .word
                            .trim_matches(|c: char| !c.is_alphanumeric())
                            .to_ascii_lowercase();
                        if needle.is_empty() {
                            continue;
                        }
                        if let Some(position) = remaining.iter().rposition(|token| {
                            token
                                .trim_matches(|c: char| !c.is_alphanumeric())
                                .eq_ignore_ascii_case(&needle)
                        }) {
                            remaining.remove(position);
                        }
                    }
                    merged_text = remaining.join(" ");
                }

                // Compute the anchor before the word list moves into the
                // segment below. A guard-cut slice whose tail was recovered
                // anchors at the tail's coverage, not the head's: the slice's
                // transcript now reaches the recovered tail.
                let coverage_seconds = truncated_coverage_seconds(&words, slice_truncated);
                let (segments, plain_text, diarization) = match aligned_slice {
                    Ok(aligned) => {
                        if std::env::var("OPENASR_NEMOTRON_GUARD_TAIL_DEBUG").is_ok() {
                            eprintln!(
                                "openasr_nemotron_transcribe stage=alignment event=detail mapping={:?} failed_streams={} rows={} diarization_segments={}",
                                aligned.mapping,
                                aligned.failed_streams,
                                aligned.rows.len(),
                                aligned.diarization.len(),
                            );
                        }
                        // Turns come from the tag stream the decoder wrote;
                        // labels survive only when speakers were requested
                        // (the text is tag-free either way).
                        let normalized = super::speaker_turns::normalize_speaker_turns(
                            &merged_text,
                            &aligned.targets,
                            &aligned.rows,
                            audio_duration_seconds,
                            in_decoder_speakers,
                        );
                        let mut segments = normalized.segments;
                        super::speaker_turns::attach_words_to_turns(&mut segments, words);
                        let diarization = if in_decoder_speakers || speaker_timeline_requested {
                            super::speaker_turns::diarization_turns(
                                &aligned.diarization,
                                &aligned.mapping,
                            )
                        } else {
                            Vec::new()
                        };
                        (segments, normalized.text, diarization)
                    }
                    // No alignment to key turns on: keep the historical single
                    // segment and its text verbatim.
                    Err(_) => (
                        vec![Segment {
                            start: 0.0,
                            end: audio_duration_seconds,
                            text: merged_text.clone(),
                            speaker: None,
                            speaker_label: None,
                            speaker_person_id: None,
                            speaker_snapshot_label: None,
                            words,
                        }],
                        merged_text,
                        Vec::new(),
                    ),
                };
                Ok(GgmlAsrExecutionResult {
                    transcription: Transcription {
                        truncated_decodes: Vec::new(),
                        unnamed_speakers: Vec::new(),
                        text: plain_text,
                        segments,
                        diarization,
                        longform: None,
                        language: None,
                        ..Default::default()
                    },
                    carry_context: None,
                    decode_truncation: result
                        .stop_reason
                        .into_decode_truncation(coverage_seconds),
                })
            })
            .map_err(Self::map_unified_actor_error)?
    }
}

impl GgmlAsrViewExecutor for NemotronTranscribeGgmlExecutor {
    fn evict_prepared_runtime_content_id(&self, pack_content_id: &str) {
        // Drop the idle resident actors for this pack (any lane/span bucket).
        self.unified_runtimes
            .evict_where(|key| key.content.pack_content_id == pack_content_id);
    }

    fn executor_id(&self) -> &'static str {
        NEMOTRON_TRANSCRIBE_EXECUTOR_ID
    }

    fn supports_phrase_bias(&self) -> bool {
        // No phrase-bias plumbing for this family (Unsupported in the
        // descriptor); a hotword set must be silently ignored rather than
        // falsely acknowledged.
        false
    }

    fn decoder_state_contract(
        &self,
        _selected_family: &crate::GgmlFamilyAdapterDescriptor,
    ) -> Result<crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract, GgmlAsrExecutionError>
    {
        Ok(
            crate::models::ggml_asr_executor::GgmlAsrDecoderStateContract::planned(
                super::capacity::plan_nemotron_transcribe_decoder_state,
                super::capacity::NEMOTRON_TRANSCRIBE_DECODER_STATE_STREAMS,
            ),
        )
    }

    fn execute_view(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request)
            .map_err(|error| GgmlAsrExecutionError::ExecutorFailed {
                executor_id: GgmlAsrViewExecutor::executor_id(self),
                adapter_id: request.selected_family.adapter_id,
                reason: error.to_string(),
            })
    }

    fn unload_idle_state(&self) {
        // Drop every idle resident actor (all pack/lane/span buckets).
        self.unified_runtimes.clear();
    }
}

impl NemotronTranscribeGgmlExecutor {
    fn execute_streaming(
        &self,
        request: &GgmlAsrExecutionViewRequest,
    ) -> Result<GgmlAsrExecutionResult, GgmlAsrExecutionError> {
        self.execute_inner(request)
            .map_err(|error| GgmlAsrExecutionError::ExecutorFailed {
                executor_id: GgmlAsrViewExecutor::executor_id(self),
                adapter_id: request.selected_family.adapter_id,
                reason: error.to_string(),
            })
    }
}

const NEMOTRON_TRANSCRIBE_STREAMING_EXECUTOR_ID: &str =
    "nemotron-transcribe-ggml-snapshot-streaming-executor-v1";

impl crate::models::ggml_asr_executor::GgmlAsrStreamingExecutor for NemotronTranscribeGgmlExecutor {
    fn executor_id(&self) -> &'static str {
        NEMOTRON_TRANSCRIBE_STREAMING_EXECUTOR_ID
    }

    fn start_streaming_session(
        &self,
        request: &crate::models::ggml_asr_executor::GgmlAsrStreamingSessionRequest,
    ) -> Result<Box<dyn crate::NativeAsrSession>, GgmlAsrExecutionError> {
        crate::models::incremental_streaming_driver::build_seq2seq_streaming_session(
            self.clone(),
            NEMOTRON_TRANSCRIBE_STREAMING_EXECUTOR_ID,
            NEMOTRON_TRANSCRIBE_GGML_ADAPTER_ID,
            "nemotron-transcribe",
            request,
            crate::models::incremental_streaming_driver::STREAMING_PARTIAL_TUNING_HEAVY_SEQ2SEQ,
            NemotronTranscribeGgmlExecutor::execute_streaming,
        )
    }

    fn unload_idle_state(&self) {
        // Drop every idle resident actor (all pack/lane/span buckets).
        self.unified_runtimes.clear();
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    use crate::arch::builtin_adapter_descriptor;
    use crate::ggml_runtime::install_request_backend_override;
    use crate::models::ggml_asr_executor::{
        GgmlAsrBackendPreference, GgmlAsrDecoderState, GgmlAsrDecoderStatePlanningInput,
        GgmlAsrExecutionOptions, GgmlAsrPreparedAudioView,
    };

    use super::*;

    /// A translation keeps the transcript but loses every CTC-derived path:
    /// alignment/evidence, the guard-tail rescue, and the decode recovery
    /// ladder/fallback. Transcription keeps the historical behavior.
    #[test]
    fn translation_disables_ctc_alignment_and_decode_recovery() {
        use crate::api::backend::TranscriptionTask;
        assert!(ctc_alignment_enabled(TranscriptionTask::Transcribe, true));
        assert!(!ctc_alignment_enabled(TranscriptionTask::Transcribe, false));
        assert!(!ctc_alignment_enabled(TranscriptionTask::Translate, true));
        assert!(!ctc_alignment_enabled(TranscriptionTask::Translate, false));

        assert!(decode_recovery_enabled(
            TranscriptionTask::Transcribe,
            false
        ));
        assert!(!decode_recovery_enabled(
            TranscriptionTask::Transcribe,
            true
        ));
        assert!(!decode_recovery_enabled(
            TranscriptionTask::Translate,
            false
        ));
        assert!(!decode_recovery_enabled(TranscriptionTask::Translate, true));
    }

    /// Translate cannot be combined with in-decoder diarization or word
    /// timestamps; both are rejected by name before any runtime work.
    #[test]
    fn translation_rejects_diarization_and_word_timestamps() {
        use crate::api::backend::TranscriptionTask;
        use crate::models::ggml_asr_executor::GgmlAsrExecutionOptions;
        let mut options = GgmlAsrExecutionOptions {
            task: TranscriptionTask::Translate,
            ..GgmlAsrExecutionOptions::default()
        };
        assert!(reject_unsupported_request_options(&options).is_ok());

        options.in_decoder_speakers = true;
        assert!(matches!(
            reject_unsupported_request_options(&options),
            Err(NemotronTranscribeGgmlExecutorError::RequestOptionUnsupported {
                option,
                ..
            }) if option == "task=translate with diarization"
        ));

        options.in_decoder_speakers = false;
        options.word_timestamps = true;
        assert!(matches!(
            reject_unsupported_request_options(&options),
            Err(NemotronTranscribeGgmlExecutorError::RequestOptionUnsupported {
                option,
                ..
            }) if option == "task=translate with word timestamps"
        ));

        // Transcription keeps accepting both combinations.
        options.task = TranscriptionTask::Transcribe;
        assert!(reject_unsupported_request_options(&options).is_ok());
    }

    /// Retention is the default; either documented switch can turn it off and
    /// the disable switch wins over the enable one.
    #[test]
    fn retain_encode_scratch_defaults_on_with_off_switches() {
        let vars = [
            "OPENASR_NEMOTRON_RETAIN_ENCODE_SCRATCH",
            "OPENASR_NEMOTRON_NO_RETAIN_ENCODE_SCRATCH",
        ];
        crate::test_process_env::with_test_process_env(vars.map(|name| (name, None)), || {
            assert!(nemotron_retain_encode_scratch())
        });
        crate::test_process_env::with_test_process_env(
            [(
                "OPENASR_NEMOTRON_NO_RETAIN_ENCODE_SCRATCH",
                Some("1".into()),
            )],
            || assert!(!nemotron_retain_encode_scratch()),
        );
        crate::test_process_env::with_test_process_env(
            [("OPENASR_NEMOTRON_RETAIN_ENCODE_SCRATCH", Some("0".into()))],
            || assert!(!nemotron_retain_encode_scratch()),
        );
        crate::test_process_env::with_test_process_env(
            [
                (
                    "OPENASR_NEMOTRON_NO_RETAIN_ENCODE_SCRATCH",
                    Some("1".into()),
                ),
                ("OPENASR_NEMOTRON_RETAIN_ENCODE_SCRATCH", Some("1".into())),
            ],
            || assert!(!nemotron_retain_encode_scratch()),
        );
    }

    #[test]
    fn short_clip_spans_share_one_resident_runtime_bucket() {
        // 11 s and 13 s clips differ by a few KV rows. They must map to one
        // bucket so a second file in one process reuses the first runtime
        // instead of building a second pack-wide runtime on the same GPU.
        let short = stable_kv_span(700);
        let longer = stable_kv_span(725);
        assert_eq!(short, longer);
        assert!(short >= 700 + NEMOTRON_TRANSCRIBE_KV_SPAN_MARGIN);
        assert_eq!(short % NEMOTRON_TRANSCRIBE_KV_SPAN_BUCKET, 0);
        assert_eq!(stable_kv_span(1), 768);
    }

    #[test]
    fn scaffolding_strip_removes_event_and_metadata_tags() {
        let text = "<ev:audio> Hello, <ev:ev-step end=\"true\" start=\"true\" type=\"text\"> \
                    world </ev:audio> <voice> again </ev:segment>";
        assert_eq!(strip_scaffolding_markup(text, false), "Hello, world again");
    }

    #[test]
    fn scaffolding_strip_handles_misspellings_and_split_tags() {
        let text = "<ev:asistant> Hi <ev:window-message>Two minute</ev:window-message> \
                    </ev:asistant> there";
        assert_eq!(strip_scaffolding_markup(text, false), "Hi Two minute there");
    }

    #[test]
    fn scaffolding_strip_preserves_speaker_tags_only_for_diarize() {
        let text = "<spk:0> Hello <ev:voice> world </spk:0>";
        assert_eq!(
            strip_scaffolding_markup(text, true),
            "<spk:0> Hello world </spk:0>"
        );
        assert_eq!(strip_scaffolding_markup(text, false), "Hello world");
    }

    #[test]
    fn scaffolding_strip_leaves_clean_transcripts_untouched() {
        let clean = "And so my fellow Americans, ask not what your country can do for you.";
        assert_eq!(strip_scaffolding_markup(clean, false), clean);
    }

    #[test]
    fn scaffolding_only_decode_is_an_empty_transcript() {
        // A decode that emitted nothing but event markup is empty content. The
        // executor decides the empty-transcript fallback on the stripped text,
        // so this shape takes the same recovery as a step-zero stop token.
        let raw = "<ev:audio> <ev:ev-step end=\"true\" type=\"text\"> </ev:ev-step> </ev:audio>";
        assert_eq!(strip_scaffolding_markup(raw, false), "");
    }

    #[test]
    fn scaffolding_strip_removes_unterminated_tag_fragments() {
        // Measured shapes the closed-tag pass missed because the decode was
        // cut off before the `>`: ali/thriller `</ev:`, tequila/lobster-uvr/
        // claire-uvr `<ev:` / `<ev`, bibi `<ev:aside`.
        assert_eq!(
            strip_scaffolding_markup("00:00.00-00:00.10 </ev:", false),
            ""
        );
        assert_eq!(strip_scaffolding_markup("<ev:", false), "");
        assert_eq!(
            strip_scaffolding_markup("show us this Mario. <ev:aside", false),
            "show us this Mario."
        );
        // Diarize mode keeps well-formed speaker tags but still drops
        // unterminated non-speaker fragments.
        assert_eq!(
            strip_scaffolding_markup("<spk:0> hello </ev:", true),
            "<spk:0> hello"
        );
        // A lone '<' (the decode emitted the tag opener but nothing of its
        // key) and a bare '<noise' SALM event marker are scaffolding too.
        assert_eq!(
            strip_scaffolding_markup("and then < did not.", false),
            "and then did not."
        );
        assert_eq!(
            strip_scaffolding_markup("<noise I'm here to relax you.", false),
            "I'm here to relax you."
        );
        // A lone '<' as the whole transcript strips to empty (fallback
        // territory), not to a stray punctuation word.
        assert_eq!(strip_scaffolding_markup("<", false), "");
    }

    #[test]
    fn scaffolding_strip_removes_timing_stamps() {
        // ali's slice: the whole segment was an event timeline.
        let ali = "00:00.00-00:00.10 00:00.44-00:00.73 00:01.77-00:02.04 </ev:";
        assert_eq!(strip_scaffolding_markup(ali, false), "");
        // ploomet: a stamp range appended after real speech, and a leading
        // stamp run in front of real speech.
        assert_eq!(
            strip_scaffolding_markup(
                "Get some sleep. I'm only here to relax you. 00:00.00-00:17.00",
                false
            ),
            "Get some sleep. I'm only here to relax you."
        );
        assert_eq!(
            strip_scaffolding_markup("00:00.00 00:01.00 00:02.00 Yeah, I really love you.", false),
            "Yeah, I really love you."
        );
        // Single stamps and en-dash ranges (tequila-uvr, claire-uvr).
        assert_eq!(
            strip_scaffolding_markup("00:06.84 Music playing.", false),
            "Music playing."
        );
        assert_eq!(
            strip_scaffolding_markup("00:00.0\u{2013}00:19.0 Tequila.", false),
            "Tequila."
        );
        // Real speech that merely contains digits and dashes survives. A
        // bare `MM:SS` in prose is indistinguishable from a timing stamp
        // and is dropped (one token, not a sentence); the clock-range shapes
        // (`MM:SS.mm-MM:SS.mm`) never occur in speech.
        let clean = "Room 101 was 200-202 on the map.";
        assert_eq!(strip_scaffolding_markup(clean, false), clean);
    }

    #[test]
    fn scaffolding_strip_removes_leading_language_echo() {
        // sakuracon's decode opened with the language annotation, then speech.
        assert_eq!(
            strip_scaffolding_markup("American English I love sushi. I love Japan.", false),
            "I love sushi. I love Japan."
        );
        // The served prompt's own hint sentence, echoed as text.
        assert_eq!(
            strip_scaffolding_markup("The speech is in Japanese. Sakura Con!", false),
            "Sakura Con!"
        );
        // A lone leading language word is ordinary speech, not an echo.
        let prose = "English is hard.";
        assert_eq!(strip_scaffolding_markup(prose, false), prose);
        // An echo with nothing after it is the whole transcript: keep it.
        assert_eq!(
            strip_scaffolding_markup("American English", false),
            "American English"
        );
        // A language name inside speech is untouched.
        let inside = "I study American English at school.";
        assert_eq!(strip_scaffolding_markup(inside, false), inside);
    }

    #[test]
    fn scaffolding_strip_removes_leading_voice_attribute_runs() {
        // bonnie's slice 3, exactly as decoded: the `<ev:voice>` tag is
        // stripped by the closed-tag pass, leaving the descriptor list
        // ("Female, young," demographics then vocal qualities) in front of the
        // speech. The whole leading run must go.
        let bonnie = "<ev:voice> Female, young, high-pitched, excited, fast, \
                      playful, energetic, enthusiastic, childlike, high-pitched \
                      Happy Independence Day. Oh, where's my face gone?";
        assert_eq!(
            strip_scaffolding_markup(bonnie, false),
            "Happy Independence Day. Oh, where's my face gone?"
        );
        // The same list without the tag (the tag may be truncated away).
        let bonnie_no_tag = "Female, young, high-pitched, excited, fast, \
                             playful, energetic, enthusiastic, childlike, \
                             high-pitched Independence Day.";
        assert_eq!(
            strip_scaffolding_markup(bonnie_no_tag, false),
            "Independence Day."
        );
        // A single attribute word is not the annotation shape: kept.
        let single = "Excited, she ran to the door.";
        assert_eq!(strip_scaffolding_markup(single, false), single);
        // A demographic descriptor followed by a non-descriptor is not a run:
        // "young children" keeps both words.
        let prose_young = "Young children were playing in the yard.";
        assert_eq!(strip_scaffolding_markup(prose_young, false), prose_young);
        // An attribute word inside speech is kept: the run must start at the
        // very head of the transcript.
        let prose = "The childlike, wonder-struck look on her face was rare.";
        assert_eq!(strip_scaffolding_markup(prose, false), prose);
        // An annotation-only decode strips to empty (fallback territory).
        assert_eq!(
            strip_scaffolding_markup("whispering, excited, playful", false),
            ""
        );
        // lobster's slice 1 fallback decode: the same annotation shape with
        // group-descriptor nouns ("Female, child, male, adult, elderly,
        // group, crowd"). The whole leading run is scaffolding, not speech.
        let lobster = "Female, child, male, adult, elderly, group, crowd";
        assert_eq!(strip_scaffolding_markup(lobster, false), "");
        // A run of group descriptors followed by speech: only the run goes.
        let lobster_mixed = "Female, child, male, adult, elderly, group, crowd \
                             and there they saw a rock.";
        assert_eq!(
            strip_scaffolding_markup(lobster_mixed, false),
            "and there they saw a rock."
        );
        // A single group descriptor in prose is not a run.
        let prose_crowd = "The crowd, excited, gathered at the dock.";
        assert_eq!(strip_scaffolding_markup(prose_crowd, false), prose_crowd);
    }

    #[test]
    fn scaffolding_strip_removes_metadata_blocks_and_json_tails() {
        // claire-uvr's format-metadata block, cut off before its last `>`.
        // The `<ev:key>value</ev:key>` values are annotation data, not speech;
        // the truncated `1</ev:` is an embedded fragment. Whole slice -> empty.
        let claire = "<ev:audio> <ev:segment> <ev:channel>0</ev:channel> \
                      <ev:start>00:00.00</ev:start> <ev:end>00:20.00</ev:end> \
                      <ev:source>synthetic</ev:source> <ev:modality>audio</ev:modality> \
                      <ev:format>wav</ev:format> <ev:encoding>linear-pcm</ev:encoding> \
                      <ev:bitdepth>16</ev:bitdepth> <ev:channels>1</ev:";
        assert_eq!(strip_scaffolding_markup(claire, false), "");
        // The other measured shape ends in `audio</ev:source-modality` (tag
        // truncated before its closing `y>`).
        let claire2 = "<ev:audio> <ev:segment> <ev:channel>0</ev:channel> \
                       <ev:source-channel>0</ev:source-channel> \
                       <ev:source-modality>audio</ev:source-modality";
        assert_eq!(strip_scaffolding_markup(claire2, false), "");
        // Real speech that merely contains a '<' unrelated to SALM markup is
        // kept (the marker scan is narrow).
        let speech = "I'm sorry I sound really high-pitched all the time, okay?";
        assert_eq!(strip_scaffolding_markup(speech, false), speech);
        // ali's JSON metadata tail: the model appended response fields after
        // the transcript. Only the JSON fields are dropped, not the speech.
        let ali = "Hey. Hey. Hey, I know that you're awake. No, no, no, it's okay. \
                   I can smell those nightmares a mile away. recording.\", \
                   \"duration\": \"00:17.52\", \"speaker\": \"female\", \"transcript\":";
        assert_eq!(
            strip_scaffolding_markup(ali, false),
            "Hey. Hey. Hey, I know that you're awake. No, no, no, it's okay. \
             I can smell those nightmares a mile away. recording."
        );
    }

    /// A guard-cut recovery whose text sits on the audio must not be rejected
    /// just because the speaker-activity intervals are sparse. These are the
    /// measured bibi / rye / coming rounds that the flat failed budget dropped.
    #[test]
    fn recovery_adoption_ignores_activity_interval_sparsity() {
        // bibi's fallback: the whole 18 s "Your Mario's in prison" passage.
        assert!(nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 7.901,
                density: 7.901,
                words: 69,
                failed: 4,
                coverage: 0.0,
            },
            None
        ));
        // rye's fallback: the "kelp from Spongebob" passage past the "beeky" cut.
        assert!(nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 7.367,
                density: 7.367,
                words: 39,
                failed: 4,
                coverage: 0.0,
            },
            None
        ));
        // coming's ladder rung: "and they don't stop coming" x8; most of the
        // sung words fall outside a Sortformer activity interval.
        assert!(nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 9.654,
                density: 9.654,
                words: 61,
                failed: 40,
                coverage: 0.0,
            },
            Some((8.835, 30))
        ));
    }

    /// The per-frame score floor, not the failed count, rejects hallucinations.
    #[test]
    fn recovery_adoption_rejects_hallucinations_and_unanchored_rounds() {
        // ali's fallbacks over the tap bed: fluent text, negative CTC scores.
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: -0.904,
                density: -0.904,
                words: 106,
                failed: 24,
                coverage: 0.0,
            },
            None
        ));
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: -2.849,
                density: -2.849,
                words: 101,
                failed: 40,
                coverage: 0.0,
            },
            None
        ));
        // A music-bed hallucination measured below the adoption floor.
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 1.86,
                density: 1.86,
                words: 20,
                failed: 1,
                coverage: 0.0,
            },
            None
        ));
        // Nothing anchored to the audio: no word to adopt.
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 5.0,
                density: f32::NEG_INFINITY,
                words: 10,
                failed: 10,
                coverage: 0.0,
            },
            None
        ));
        // The short-text and incumbent guards still hold.
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 5.0,
                density: 5.0,
                words: 2,
                failed: 0,
                coverage: 0.0,
            },
            None
        ));
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 5.0,
                density: 5.0,
                words: 4,
                failed: 0,
                coverage: 0.0,
            },
            Some((4.0, 10))
        ));
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 4.02,
                density: 4.02,
                words: 10,
                failed: 0,
                coverage: 0.0,
            },
            Some((4.0, 10))
        ));
        assert!(nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 4.1,
                density: 4.1,
                words: 10,
                failed: 0,
                coverage: 0.0,
            },
            Some((4.0, 10))
        ));
    }

    /// A genuine recovery on a music-bed window: the mean dilutes below the
    /// floor, but the frames its words anchor to carry strong emission, so the
    /// density tier admits it. Two hallucination shapes stay rejected: flat
    /// emission over its few anchored frames, and a near-floor mean (fluent
    /// task-meta-text that aligns well across the whole window).
    #[test]
    fn recovery_adoption_density_tier_admits_diluted_genuine_recoveries() {
        // lobster slice 2's hook: "What the what? Rock lobster. x3", mean 1.106
        // over a 20 s window whose music-bed blanks dilute it; the anchored
        // frames (the sung hook) carry the real emission.
        assert!(nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 1.106,
                density: 7.212,
                words: 9,
                failed: 2,
                coverage: 0.0,
            },
            None
        ));
        // lobster slice 10's mermaid verse: mean 1.936, density 10.922.
        assert!(nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 1.936,
                density: 10.922,
                words: 15,
                failed: 1,
                coverage: 0.0,
            },
            None
        ));
        // The flat-emission hallucination the mean floor must keep rejecting:
        // density stays near its low mean (the lobster-uvr 1.86 case).
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 1.86,
                density: 1.86,
                words: 20,
                failed: 1,
                coverage: 0.0,
            },
            None
        ));
        // ali's task-meta-text fallback: mean 2.455 / density 9.481. High
        // emission, but the mean is far above every genuine diluted recovery,
        // the signature of fluent text aligned across the whole window. The
        // mean bound keeps it out of the density tier.
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 2.455,
                density: 9.481,
                words: 10,
                failed: 2,
                coverage: 0.0,
            },
            None
        ));
        // Density above the floor but not a clear gain over the mean: the
        // blanks are not diluting a strong signal, so do not admit it.
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 1.5,
                density: 2.2,
                words: 12,
                failed: 1,
                coverage: 0.0,
            },
            None
        ));
        // A density-tier adoption still cannot beat a stronger incumbent.
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 1.5,
                density: 7.2,
                words: 9,
                failed: 2,
                coverage: 0.0,
            },
            Some((4.0, 10))
        ));
        // ... but it can when it is genuinely the better fit.
        assert!(nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 4.2,
                density: 6.0,
                words: 11,
                failed: 1,
                coverage: 0.0,
            },
            Some((4.0, 10))
        ));
    }

    /// The partial-coverage tier relaxes ONLY the `failed < words` rule: it
    /// admits a candidate whose failed count exceeds its word count when the
    /// text anchors to a small, strongly-voiced slice of the frames (a buried
    /// hook over a music bed, where the sung audio's activity intervals are
    /// unreliable). The score floor, the coverage ceiling, the density floor
    /// and the incumbent margin are never relaxed, so the same shape spread
    /// over the whole window (fluent text), anchored to weak frames, or losing
    /// to a stronger incumbent stays rejected. Every case here has
    /// `failed >= words`, so only the partial branch can admit it.
    #[test]
    fn recovery_adoption_partial_coverage_tier_admits_buried_hooks() {
        // A buried hook: the anchored frames cover a small fraction of the
        // window, the anchored density is strong, and 65 failures (failed CTC
        // streams + unmatched sung words) exceed the 61 aligned words. The
        // partial-coverage tier admits it.
        assert!(nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 3.5,
                density: 8.0,
                words: 61,
                failed: 65,
                coverage: 0.1,
            },
            None
        ));
        // The same failed count, but the text anchors across the whole window
        // (fluent text, not a buried hook): the coverage ceiling rejects it.
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 3.5,
                density: 8.0,
                words: 61,
                failed: 65,
                coverage: 0.9,
            },
            None
        ));
        // Partial coverage but weak anchored emission: hallucinated text over
        // a music bed anchors to few weak frames. The density floor rejects it.
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 3.5,
                density: 4.0,
                words: 61,
                failed: 65,
                coverage: 0.1,
            },
            None
        ));
        // No anchored frames at all: the density is not finite, so there is no
        // real anchor to adopt even with a strong mean.
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 3.5,
                density: f32::NEG_INFINITY,
                words: 10,
                failed: 15,
                coverage: 0.0,
            },
            None
        ));
        // The score floor still binds on the partial-coverage path: a mean in
        // the band the density tier cannot reach (>= 2.2, < 3.0) is rejected at
        // any coverage, so the tier never lowers the calibrated mean floor.
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 2.5,
                density: 8.0,
                words: 61,
                failed: 65,
                coverage: 0.1,
            },
            None
        ));
        // The incumbent margin still binds: a partial-coverage candidate that
        // does not beat the incumbent's mean by the margin stays out.
        assert!(!nemotron_recovery_adoptable(
            NemotronCtcEvidence {
                mean: 3.5,
                density: 8.0,
                words: 61,
                failed: 65,
                coverage: 0.1,
            },
            Some((5.0, 30))
        ));
    }

    /// The anchorless whole-window rescue may reach into the 2.2-3.0 mean
    /// band, but only when the text anchors to a small voiced slice of the
    /// frames. That is the measured ploomet recovery; the hallucinations the
    /// band ceiling excludes spread flat over the window.
    #[test]
    fn anchorless_gate_admits_concentrated_recovery_but_not_flat_meta_text() {
        // ploomet slice 10: verbatim truth "I'm glad you like it. Look at me.
        // Get some sleep." -- diluted mean 2.49, strong density 20.2, anchored
        // to 12.4% of frames.
        assert!(nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 2.490,
                density: 20.159,
                words: 11,
                failed: 1,
                coverage: 0.124,
            },
            None,
            true,
        ));
        // The same evidence without the anchorless opt-in stays rejected: the
        // ordinary recovery paths keep the strict 2.2 ceiling.
        assert!(!nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 2.490,
                density: 20.159,
                words: 11,
                failed: 1,
                coverage: 0.124,
            },
            None,
            false,
        ));
        // ploomet's "Female, soft, slow..." meta text: similar mean, weaker
        // density, and anchored across 22% of frames -> rejected even with the
        // opt-in (coverage above the partial-coverage ceiling).
        assert!(!nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 2.278,
                density: 10.302,
                words: 10,
                failed: 3,
                coverage: 0.221,
            },
            None,
            true,
        ));
        // ali's task-meta text: mean just below the genuine recovery, flat
        // emission (density near the mean), spread over the window -> rejected.
        assert!(!nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 2.455,
                density: 9.481,
                words: 10,
                failed: 2,
                coverage: 0.6,
            },
            None,
            true,
        ));
        // A concentrated candidate whose mean is at or above the hard floor is
        // admitted through the ordinary tier regardless of the opt-in.
        assert!(nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 3.1,
                density: 20.0,
                words: 11,
                failed: 1,
                coverage: 0.124,
            },
            None,
            false,
        ));
    }

    /// The anchorless rescue's short-phrase floor: on the concentrated
    /// partial-coverage signature a 2-word candidate may be adopted (ali's
    /// "Tap, tap", lobster-uvr's "Down down."), while the ordinary paths and
    /// the flat-over-the-window shapes keep the 3-word floor.
    #[test]
    fn anchorless_gate_admits_two_word_short_repeated_hooks() {
        // ali "Tap, tap": diluted mean 1.884, strong density 31.5, anchored to
        // 6% of the frames. Measured rejected by the 3-word floor before this
        // relaxation; it is the genuine 2-word truth.
        assert!(nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 1.884,
                density: 31.5,
                words: 2,
                failed: 1,
                coverage: 0.06,
            },
            None,
            true,
        ));
        // lobster-uvr "Down down.": mean 4.58 clears the hard floor outright,
        // density 82.1; only the word floor stood in the way.
        assert!(nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 4.58,
                density: 82.1,
                words: 2,
                failed: 0,
                coverage: 0.03,
            },
            None,
            true,
        ));
        // The same ali evidence WITHOUT the anchorless opt-in keeps the
        // ordinary 3-word floor.
        assert!(!nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 1.884,
                density: 31.5,
                words: 2,
                failed: 1,
                coverage: 0.06,
            },
            None,
            false,
        ));
        // Anchorless but NOT concentrated (coverage above the partial-coverage
        // ceiling): the lower floor does not reach, the ordinary floor holds.
        assert!(!nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 1.884,
                density: 31.5,
                words: 2,
                failed: 1,
                coverage: 0.6,
            },
            None,
            true,
        ));
        // A single word never clears either floor: tequila's "Tequila."
        // (1 word) stays out.
        assert!(!nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 4.5,
                density: 40.0,
                words: 1,
                failed: 0,
                coverage: 0.02,
            },
            None,
            true,
        ));
    }

    /// The diluted tier's coverage ceiling: a candidate whose words spread
    /// over a broad span of frames is not the buried-hook shape the tier
    /// exists for, even when its mean and density clear the floors. Measured
    /// on claire-uvr's truth-silent slice [95,115]: the task-meta decode
    /// "Considering the limited time by the user..." scored mean 2.189
    /// (just below the 2.2 ceiling), density 5.849 (above the 3.0 floor),
    /// but coverage 0.374 -- flat text aligned across the window, not a
    /// small voiced hook. Every genuine diluted recovery measured on
    /// ali/ploomet/lobster anchors to coverage 0.024-0.155.
    #[test]
    fn diluted_tier_coverage_ceiling_rejects_flat_window_spread_text() {
        // The claire-uvr shape: diluted mean + passing density, but the text
        // spreads over 37% of the window -> rejected by the coverage ceiling.
        assert!(!nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 2.189,
                density: 5.849,
                words: 19,
                failed: 1,
                coverage: 0.374,
            },
            None,
            true,
        ));
        // The same evidence anchored to a small slice (the buried-hook
        // shape) is admitted: the ceiling is about WHERE the text sits.
        assert!(nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 2.189,
                density: 5.849,
                words: 19,
                failed: 1,
                coverage: 0.15,
            },
            None,
            true,
        ));
        // The ceiling applies on the ordinary (non-anchorless) path too:
        // a mean just below 2.2 spread over the window stays out.
        assert!(!nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 2.1,
                density: 8.0,
                words: 12,
                failed: 1,
                coverage: 0.3,
            },
            None,
            false,
        ));
        // A candidate at or above the hard mean floor is judged on its own
        // and never reaches the diluted tier, ceiling or not.
        assert!(nemotron_recovery_adoptable_with(
            NemotronCtcEvidence {
                mean: 3.2,
                density: 12.079,
                words: 15,
                failed: 5,
                coverage: 0.265,
            },
            None,
            true,
        ));
    }

    /// The speech-activity fraction measures how broadly voiced a slice is:
    /// the fraction of 80 ms frames whose max speaker probability
    /// crosses the activity threshold. A music bed with one vocal burst sits
    /// near 0; a speech slice sits near 1.
    #[test]
    fn speaker_activity_fraction_measures_voiced_coverage() {
        // 4 frames, 2 speakers, speaker-major layout ([spk * frames + t]).
        // spk0 active at frames 0 and 2, spk1 at frame 1: 3 of 4 frames voiced.
        let probs = [
            0.9, 0.1, 0.9, 0.1, // spk0: active at frames 0, 2
            0.1, 0.9, 0.1, 0.1, // spk1: active at frame 1
        ];
        let fraction = speaker_activity_fraction(&probs, 4);
        assert!(
            (fraction - 0.75).abs() < 1e-6,
            "3 of 4 frames voiced, got {fraction}"
        );
        // All frames voiced.
        let all = [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9];
        assert!((speaker_activity_fraction(&all, 4) - 1.0).abs() < 1e-6);
        // No frames voiced.
        let none = [0.1; 8];
        assert_eq!(speaker_activity_fraction(&none, 4), 0.0);
        // Degenerate inputs.
        assert_eq!(speaker_activity_fraction(&[], 4), 0.0);
        assert_eq!(speaker_activity_fraction(&probs, 0), 0.0);
    }

    #[test]
    fn truncated_coverage_uses_the_last_placed_word_end_when_continuous() {
        let word = |start: f32, end: f32| crate::api::backend::WordTimestamp {
            speaker: None,
            word: "word".to_string(),
            start,
            end,
            confidence: Some(1.0),
        };
        // The third span is inverted (end < start) and is not a usable word.
        let words = [word(0.0, 1.0), word(2.5, 7.75), word(8.0, 3.0)];
        assert_eq!(truncated_coverage_seconds(&words, false), Some(7.75));
    }

    /// B-i: on a truncated decode, a word placed after a hole says nothing
    /// about the audio inside it. The anchor is the start of the largest
    /// uncovered gap (when it is worth continuing), never a bare `max(end)`.
    /// A clean decode keeps the last word's end.
    #[test]
    fn truncated_coverage_stops_at_the_largest_uncovered_gap() {
        let word = |start: f32, end: f32| crate::api::backend::WordTimestamp {
            speaker: None,
            word: "word".to_string(),
            start,
            end,
            confidence: Some(1.0),
        };
        // One word after a long interior hole does not certify the hole.
        let words = [word(2.0, 5.0), word(28.0, 29.0)];
        assert_eq!(truncated_coverage_seconds(&words, true), Some(5.0));
        // Largest, not first: an ordinary pause before a huge hole anchors at
        // the huge hole's start, keeping the head before the pause.
        let words = [word(0.0, 5.0), word(8.0, 10.0), word(28.0, 29.0)];
        assert_eq!(truncated_coverage_seconds(&words, true), Some(10.0));
        // Short pauses are ordinary speech rhythm: the last word still anchors.
        let words = [word(0.0, 5.0), word(6.0, 9.0)];
        assert_eq!(truncated_coverage_seconds(&words, true), Some(9.0));
        // Leading silence is not a hole -- the transcript starts with speech.
        let words = [word(10.0, 11.0)];
        assert_eq!(truncated_coverage_seconds(&words, true), Some(11.0));
        // A clean decode is trusted as-is: the same hole keeps its last end
        // (the bibi regression: re-anchoring a clean stop at a pause let the
        // early-tail walk replace 67 good words).
        let words = [word(2.0, 5.0), word(28.0, 29.0)];
        assert_eq!(truncated_coverage_seconds(&words, false), Some(29.0));
    }

    /// B-ii: the trailing low-confidence run is text, not coverage. Same
    /// "last confident word" rule as the truncated-tail drop.
    #[test]
    fn truncated_coverage_ignores_the_trailing_low_confidence_run() {
        let word =
            |start: f32, end: f32, confidence: Option<f32>| crate::api::backend::WordTimestamp {
                speaker: None,
                word: "word".to_string(),
                start,
                end,
                confidence,
            };
        // ploomet's shape: one 0.0-confidence word at the slice end certifies
        // nothing on a truncated slice...
        let words = [word(29.44, 30.0, Some(0.0))];
        assert_eq!(truncated_coverage_seconds(&words, true), None);
        // ...but it is still text: on a clean slice it anchors normally...
        assert_eq!(truncated_coverage_seconds(&words, false), Some(30.0));
        // ...and a confident boundary word is a real anchor even on a cut.
        let words = [word(29.44, 30.0, Some(0.8))];
        assert_eq!(truncated_coverage_seconds(&words, true), Some(30.0));
        // Everything up to the last confident word still anchors; only the
        // run after it is ignored (the drop keeps it that way too).
        let words = [
            word(0.0, 5.0, Some(0.9)),
            word(5.0, 6.0, Some(0.0)),
            word(6.0, 7.0, Some(0.9)),
            word(7.0, 8.0, Some(0.0)),
        ];
        assert_eq!(truncated_coverage_seconds(&words, true), Some(7.0));
        // A lone low-confidence word is the hallucinated-tail shape: no anchor.
        let words = [word(10.0, 12.0, Some(0.0))];
        assert_eq!(truncated_coverage_seconds(&words, true), None);
    }

    #[test]
    fn truncated_coverage_without_usable_words_is_unknown() {
        assert_eq!(truncated_coverage_seconds(&[], false), None);
        let word = |start: f32, end: f32| crate::api::backend::WordTimestamp {
            speaker: None,
            word: "word".to_string(),
            start,
            end,
            confidence: Some(1.0),
        };
        // A failed alignment can leave non-finite or zero-span words; none of
        // them is an honest coverage point.
        assert_eq!(
            truncated_coverage_seconds(&[word(0.0, f32::NAN)], false),
            None
        );
        assert_eq!(truncated_coverage_seconds(&[word(0.0, 0.0)], false), None);
    }

    /// P0 #3: on a TRUNCATED slice, drop the trailing low-confidence run
    /// (claire-uvr's 0.002-confidence "person" ~21 s past truth's last word);
    /// a clean slice keeps every word; a confident word anchors the tail, so
    /// only the run AFTER the last confident word is judged; mid-phrase cut
    /// fragments at the slice boundary are exempt (coming's "and"/"they").
    #[test]
    fn truncated_tail_drop_removes_only_the_trailing_low_confidence_run() {
        // Words sit at 1 s each; `slice_seconds` 20 keeps every test word far
        // from the boundary exemption unless stated otherwise.
        let word = |text: &str, confidence: Option<f32>| crate::api::backend::WordTimestamp {
            speaker: None,
            word: text.to_string(),
            start: 0.0,
            end: 1.0,
            confidence,
        };
        // claire-uvr's shape: a confident "Claire." anchors the tail, and the
        // 0.002-confidence "person" after it goes.
        let mut words = vec![word("Claire.", Some(0.36)), word("person", Some(0.002))];
        let dropped = drop_truncated_tail_low_confidence(&mut words, true, 20.0);
        assert_eq!(words.len(), 1);
        assert_eq!(words[0].word, "Claire.");
        assert_eq!(dropped.len(), 1);
        assert_eq!(dropped[0].word, "person");
        // A clean slice is untouched even with a low-confidence tail word.
        let mut words = vec![word("last.", Some(0.0)), word("okay?", Some(0.9))];
        let dropped = drop_truncated_tail_low_confidence(&mut words, false, 20.0);
        assert_eq!(words.len(), 2);
        assert!(dropped.is_empty());
        // A confident tail word anchors: nothing after it can drop, and the
        // low-confidence words BEFORE the anchor stay (they are not trailing).
        let mut words = vec![
            word("weak", Some(0.0)),
            word("strong", Some(0.9)),
            word("weak2", Some(0.005)),
        ];
        drop_truncated_tail_low_confidence(&mut words, true, 20.0);
        assert_eq!(words.len(), 2);
        assert_eq!(words[1].word, "strong");
        // No confident word at all but the run is NOT at the boundary: the
        // whole slice is one low-confidence hallucination run (claire-uvr's
        // "person" shape), so it drops.
        let mut words = vec![word("a", Some(0.0)), word("b", None)];
        let dropped = drop_truncated_tail_low_confidence(&mut words, true, 20.0);
        assert_eq!(words.len(), 0);
        assert_eq!(dropped.len(), 2);
        // ... but a no-anchor run that ends AT the boundary is a mid-phrase
        // cut fragment and stays (the boundary exemption covers it).
        let mut words = vec![word("cut", Some(0.0))];
        words[0].end = 20.0;
        let dropped = drop_truncated_tail_low_confidence(&mut words, true, 20.0);
        assert_eq!(words.len(), 1);
        assert!(dropped.is_empty());
        // A missing confidence counts as below the floor: the trailing
        // None-confidence word after a confident one drops.
        let mut words = vec![word("real.", Some(0.8)), word("ghost", None)];
        drop_truncated_tail_low_confidence(&mut words, true, 20.0);
        assert_eq!(words.len(), 1);
        // Empty and all-confident inputs are no-ops.
        let mut words = Vec::new();
        drop_truncated_tail_low_confidence(&mut words, true, 20.0);
        let mut words = vec![word("fine.", Some(1.0))];
        drop_truncated_tail_low_confidence(&mut words, true, 20.0);
        assert_eq!(words.len(), 1);
    }

    /// P0 #3 boundary exemption: a trailing low-confidence word that ends
    /// within the exemption window of the slice end is a mid-phrase cut
    /// fragment (coming's "and"/"they" at 19.88-20.0 s of a [0,20] slice,
    /// both in truth), not a hallucinated tail. It stays, and it also anchors
    /// the keep-run so nothing after a low-confidence word before it drops.
    #[test]
    fn truncated_tail_drop_exempts_boundary_cut_fragments() {
        let word = |text: &str, start: f32, end: f32, confidence: Option<f32>| {
            crate::api::backend::WordTimestamp {
                speaker: None,
                word: text.to_string(),
                start,
                end,
                confidence,
            }
        };
        // coming's shape: "coming"(0.507) anchors, then "and"/"they" at
        // conf 0.0 END at the slice end (20.0) -- mid-phrase cut fragments,
        // exempt.
        let mut words = vec![
            word("coming", 19.76, 19.88, Some(0.507)),
            word("and", 19.88, 19.92, Some(0.0)),
            word("they", 19.92, 20.0, Some(0.0)),
        ];
        let dropped = drop_truncated_tail_low_confidence(&mut words, true, 20.0);
        assert_eq!(words.len(), 3);
        assert!(dropped.is_empty());
        // The hallucination shape stays dropped: "person" ends 6.2 s before
        // the slice end, well outside the exemption window.
        let mut words = vec![
            word("Claire.", 4.0, 5.0, Some(0.36)),
            word("person", 26.0, 27.0, Some(0.002)),
        ];
        let dropped = drop_truncated_tail_low_confidence(&mut words, true, 33.0);
        assert_eq!(words.len(), 1);
        assert_eq!(dropped.len(), 1);
        // A low-confidence word BETWEEN the anchor and the boundary run is
        // not exempt: only the boundary words themselves stay. "mild"
        // (ends 19.0, 0.75 s before the slice end) drops; "cut" (ends at
        // the boundary) stays.
        let mut words = vec![
            word("real.", 17.0, 18.0, Some(0.9)),
            word("mild", 18.0, 19.0, Some(0.005)),
            word("cut", 19.5, 20.0, Some(0.0)),
        ];
        let dropped = drop_truncated_tail_low_confidence(&mut words, true, 20.0);
        assert_eq!(words.len(), 2);
        assert_eq!(words[1].word, "cut");
        assert_eq!(dropped.len(), 1);
        assert_eq!(dropped[0].word, "mild");
    }

    /// P1 #7: a CLEAN stop with text that left a large uncovered tail joins
    /// the guard-tail walk (flip: clean stop at 8.97 s, 5.15 s of "flip"
    /// repeats never decoded). A cut's stop reason, empty text, a short tail,
    /// or a missing coverage anchor all keep the gate out.
    #[test]
    fn clean_stop_early_tail_gates_on_a_large_voiced_tail() {
        use crate::models::seq2seq_greedy_decode::Seq2SeqGreedyDecodeStopReason as stop;
        // flip's shape: clean stop, text present, 14.12 s slice covered to
        // 8.97 s -> a ~5.15 s tail qualifies.
        let tail = clean_stop_early_tail_seconds(
            stop::StopToken,
            "No, I don't have it.",
            14.12,
            Some(8.97),
        )
        .expect("flip's tail qualifies");
        assert!((tail - 5.15).abs() < 1e-3, "tail {tail}");
        // A guard/budget cut is the existing gate's shape, not this one.
        assert_eq!(
            clean_stop_early_tail_seconds(stop::DegenerateRepeatGuard, "text", 14.12, Some(8.97)),
            None
        );
        // An empty transcript has no head to anchor a tail walk.
        assert_eq!(
            clean_stop_early_tail_seconds(stop::StopToken, "  ", 14.12, Some(8.97)),
            None
        );
        // A late stop (tail under the 2 s bar) is normal-ending jitter.
        assert_eq!(
            clean_stop_early_tail_seconds(stop::StopToken, "text", 14.12, Some(13.0)),
            None
        );
        // No placed word / no timestamps: no honest anchor, no gate.
        assert_eq!(
            clean_stop_early_tail_seconds(stop::StopToken, "text", 14.12, None),
            None
        );
    }

    /// P1 #8: audibility is the peak sample magnitude over the slice's PCM.
    /// The near-digital-silence gate upstream already rejects true silence;
    /// this bar separates room tone from audible audio (coming's sung tail
    /// chunk is loud while Sortformer reads it silent).
    #[test]
    fn slice_audibility_measures_peak_energy() {
        assert!(!slice_is_audible(&[]));
        assert!(!slice_is_audible(&vec![0.0; 1600]));
        // Room tone below the bar stays "silent" for the gate.
        assert!(!slice_is_audible(&vec![0.03; 1600]));
        // Audible audio (either polarity) crosses it.
        assert!(slice_is_audible(&[-0.2, 0.0, 0.0]));
        assert!(slice_is_audible(&[
            0.0,
            0.0,
            NEMOTRON_AUDIBLE_SLICE_PEAK + 1e-4
        ]));
    }

    /// Real pack for the opt-in scaling probe; never committed (a 15-37 GB
    /// weight-bearing fixture). Same skip-if-absent convention as the other
    /// families' dev-pack tests.
    fn dev_pack_path() -> Option<PathBuf> {
        match crate::testing::external_test_fixture_path(
            "OPENASR_NEMOTRON_TRANSCRIBE_PACK",
            "nemotron-transcribe .oasr pack",
        ) {
            Ok(path) => Some(path),
            Err(skip) => {
                eprintln!("skipping: {skip}");
                None
            }
        }
    }

    fn jfk_samples() -> Vec<f32> {
        crate::api::audio_io::load_wav_16khz_mono_f32_v0(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/jfk.wav"),
            "nemotron slice scaling probe",
            "nemotron slice scaling probe",
        )
        .expect("load jfk.wav fixture")
    }

    /// Speech-like filler: loop the JFK fixture so the clip clears both the
    /// near-digital-silence gate and the no-voice speaker-activity gate,
    /// otherwise the executor would short-circuit before the encoder runs.
    fn looped_samples(seconds: f32, base: &[f32]) -> Vec<f32> {
        let target = (seconds * 16_000.0).ceil() as usize;
        let mut samples = Vec::with_capacity(target);
        while samples.len() < target {
            samples
                .extend_from_slice(&base[..target.saturating_sub(samples.len()).min(base.len())]);
        }
        samples
    }

    fn plan_test_request_decoder_state(
        executor: &NemotronTranscribeGgmlExecutor,
        request: &mut GgmlAsrExecutionViewRequest<'_>,
    ) {
        let decoder_state = {
            let planning_input = GgmlAsrDecoderStatePlanningInput::for_offline_view_request(
                request.runtime_source_preflight(),
                &request.prepared_audio,
                &request.request_options,
                request.resolved_runtime.backend(),
            )
            .expect("build nemotron decoder-state planning input");
            executor
                .decoder_state_contract(&request.selected_family)
                .expect("load nemotron decoder-state contract")
                .plan(&planning_input)
                .expect("plan nemotron decoder state")
        };
        request.decoder_state = decoder_state;
    }

    /// One direct invocation of the given length; the longform slicer is
    /// deliberately bypassed so the measurement is the cost of one slice,
    /// which is exactly the window `NEMOTRON_TRANSCRIBE_LONGFORM_SLICE_SECONDS`
    /// is meant to bound.
    fn transcribe_single_pass(
        executor: &NemotronTranscribeGgmlExecutor,
        samples: Vec<f32>,
        pack_path: &Path,
    ) -> Option<(String, std::time::Duration, f32)> {
        let runtime_source_preflight =
            crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index(
                pack_path,
            )
            .expect("nemotron runtime must pass preflight");
        // `Accelerated` would try a 14.5 GiB device allocation here: the bare
        // harness lacks the production exact-route lane that shares one weight
        // context between encoder and decoder, so it OOMs. Keep `Auto` and
        // report the resolved backend so a CPU-lane run cannot be mistaken for
        // a VRAM measurement. For the real GPU number use the CLI with
        // OPENASR_MEASURE_VRAM=1.
        let backend_preference = GgmlAsrBackendPreference::Auto;
        // A direct execute_view bypasses dispatch, so the backend preference
        // must be installed here for the thread-local readers (same as the
        // other families' real-pack dev tests).
        let _backend_override_guard =
            install_request_backend_override(backend_preference.request_backend_override());
        let resolved_runtime = crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
            backend_preference.request_backend_override(),
            crate::arch::family_auto_gpu_policy_for_model_architecture(
                crate::arch::NEMOTRON_TRANSCRIBE_GGML_ARCHITECTURE_ID,
            ),
        );
        eprintln!(
            "nemotron slice probe: resolved_backend={:?}",
            resolved_runtime.backend()
        );
        let audio_duration_seconds = samples.len() as f32 / 16_000.0;
        let mut request = GgmlAsrExecutionViewRequest {
            execution_services:
                crate::models::native_execution_services::test_native_execution_services(),
            decoder_state: GgmlAsrDecoderState::NoPersistentState,
            verified_pack: crate::models::runtime_preflight::verified_pack_from_preflight_for_test(
                runtime_source_preflight,
                crate::arch::NEMOTRON_TRANSCRIBE_GGML_ARCHITECTURE_ID,
            ),
            selected_family: builtin_adapter_descriptor(
                crate::arch::NEMOTRON_TRANSCRIBE_GGML_ARCHITECTURE_ID,
            ),
            prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(samples),
            request_options: Default::default(),
            backend_preference,
            resolved_runtime,
            execution_context: std::sync::Arc::new(crate::RequestExecutionContext::uncancellable(
                "nemotron slice scaling probe",
            )),
        };
        plan_test_request_decoder_state(executor, &mut request);

        let started_at = Instant::now();
        let result = executor
            .execute_view(&request)
            .expect("nemotron transcribe");
        Some((
            result.transcription.text,
            started_at.elapsed(),
            audio_duration_seconds,
        ))
    }

    /// Verbatim golden parity on the shortest fixture: pins the oracle
    /// transcript text so a future graph change cannot drift silently.
    #[test]
    #[ignore = "host-local: needs OPENASR_NEMOTRON_TRANSCRIBE_PACK + fixtures/jfk.wav"]
    fn jfk_transcript_matches_the_oracle_golden() {
        let Some(pack_path) = dev_pack_path() else {
            return;
        };
        let executor = NemotronTranscribeGgmlExecutor::default();
        let Some((text, _, _)) = transcribe_single_pass(&executor, jfk_samples(), &pack_path)
        else {
            return;
        };
        assert_eq!(
            text,
            "And so my fellow Americans, ask not what your country can do for you, \
             ask what you can do for your country."
        );
    }

    /// Whole-recording speaker pass: a 95 s clip spans three 40 s windows, so
    /// the cache/FIFO/compress path runs. The request must return a timeline
    /// and no transcript, with no decoder work.
    #[test]
    #[ignore = "host-local: needs OPENASR_NEMOTRON_TRANSCRIBE_PACK + fixtures/jfk.wav"]
    fn diarization_only_streams_a_long_recording_without_decoding() {
        let Some(pack_path) = dev_pack_path() else {
            return;
        };
        let samples = looped_samples(95.0, &jfk_samples());
        let runtime_source_preflight =
            crate::models::runtime_preflight::load_runtime_source_metadata_and_tensor_index(
                &pack_path,
            )
            .expect("nemotron runtime must pass preflight");
        let backend_preference = GgmlAsrBackendPreference::Auto;
        let _backend_override_guard =
            install_request_backend_override(backend_preference.request_backend_override());
        let resolved_runtime = crate::ggml_runtime::ResolvedFamilyRuntimeInput::resolve(
            backend_preference.request_backend_override(),
            crate::arch::family_auto_gpu_policy_for_model_architecture(
                crate::arch::NEMOTRON_TRANSCRIBE_GGML_ARCHITECTURE_ID,
            ),
        );
        let executor = NemotronTranscribeGgmlExecutor::default();
        let duration = samples.len() as f32 / 16_000.0;
        let mut request = GgmlAsrExecutionViewRequest {
            execution_services:
                crate::models::native_execution_services::test_native_execution_services(),
            decoder_state: GgmlAsrDecoderState::NoPersistentState,
            verified_pack: crate::models::runtime_preflight::verified_pack_from_preflight_for_test(
                runtime_source_preflight,
                crate::arch::NEMOTRON_TRANSCRIBE_GGML_ARCHITECTURE_ID,
            ),
            selected_family: builtin_adapter_descriptor(
                crate::arch::NEMOTRON_TRANSCRIBE_GGML_ARCHITECTURE_ID,
            ),
            prepared_audio: GgmlAsrPreparedAudioView::mono_16khz(samples),
            request_options: GgmlAsrExecutionOptions {
                diarization_only: true,
                ..Default::default()
            },
            backend_preference,
            resolved_runtime,
            execution_context: std::sync::Arc::new(crate::RequestExecutionContext::uncancellable(
                "nemotron diarization-only probe",
            )),
        };
        plan_test_request_decoder_state(&executor, &mut request);
        let result = executor
            .execute_view(&request)
            .expect("nemotron diarization-only");
        assert!(result.transcription.text.is_empty());
        assert!(result.transcription.segments.is_empty());
        assert!(
            !result.transcription.diarization.is_empty(),
            "looped speech must produce speaker turns"
        );
        for turn in &result.transcription.diarization {
            assert!(turn.end > turn.start, "{turn:?}");
            assert!(turn.end <= duration + 0.01, "{turn:?} past {duration}");
            assert!(turn.speaker.starts_with("SPEAKER_"));
        }
    }

    /// Slice-length scaling probe: reports a single-pass transcription's RTF,
    /// peak RSS and sampled peak VRAM at each candidate window. This is the
    /// evidence owed by `NEMOTRON_TRANSCRIBE_LONGFORM_SLICE_SECONDS` (a
    /// measured per-family peak-activation coefficient); the assertions only
    /// check the call completed (an empty transcript is reported, not failed,
    /// since the gates can legitimately produce one). Peak RSS is a process
    /// high-water mark (run one candidate per
    /// process for an isolated reading); VRAM is sampled per call and is
    /// device-wide, so it is only attributable to this process on an idle
    /// GPU. VRAM reading requires building the test with `--features hip`.
    /// `OPENASR_NEMOTRON_SLICE_PROBE_WINDOWS` overrides the comma-separated
    /// candidate windows (seconds) for a quick smoke run.
    #[test]
    #[ignore = "host-local: needs OPENASR_NEMOTRON_TRANSCRIBE_PACK + fixtures/jfk.wav; \
                measures per-slice activation headroom to pin \
                NEMOTRON_TRANSCRIBE_LONGFORM_SLICE_SECONDS; run via --run-ignored on the target class"]
    fn longform_slice_scaling_probe() {
        let Some(pack_path) = dev_pack_path() else {
            return;
        };
        let base = jfk_samples();
        let executor = NemotronTranscribeGgmlExecutor::default();
        let windows: Vec<f32> = match std::env::var("OPENASR_NEMOTRON_SLICE_PROBE_WINDOWS") {
            Ok(value) => value
                .split(',')
                .filter_map(|part| part.trim().parse::<f32>().ok())
                .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
                .collect(),
            Err(_) => vec![120.0, 300.0, 600.0, 1200.0],
        };
        if windows.is_empty() {
            eprintln!("skipping: no positive windows in OPENASR_NEMOTRON_SLICE_PROBE_WINDOWS");
            return;
        }
        for window_seconds in windows {
            let samples = looped_samples(window_seconds + 1.0, &base);
            // VRAM can fall between windows (unlike the RSS high-water mark),
            // so each candidate gets its own per-call sampled peak.
            let vram_sampler = crate::metrics::VramPeakSampler::start(Duration::from_millis(50));
            let outcome = transcribe_single_pass(&executor, samples, &pack_path);
            let peak_vram_bytes = vram_sampler.stop();
            let Some((text, elapsed, audio_duration_seconds)) = outcome else {
                return;
            };
            // An empty transcript is a legitimate outcome (silence / no-voice
            // gate) and does not invalidate the memory measurement.
            if text.trim().is_empty() {
                eprintln!(
                    "nemotron slice probe: window={window_seconds:.0}s produced no transcript"
                );
            }
            let rtf = elapsed.as_secs_f32() / audio_duration_seconds.max(0.001);
            let peak_rss_mb = crate::metrics::peak_rss_bytes()
                .map(|bytes| bytes as f64 / 1.0e6)
                .unwrap_or(0.0);
            let peak_vram_mb = peak_vram_bytes
                .map(|bytes| bytes as f64 / 1.0e6)
                .unwrap_or(0.0);
            eprintln!(
                "nemotron slice probe: window={window_seconds:.0}s \
                 audio={audio_duration_seconds:.2}s elapsed={elapsed:?} \
                 RTF={rtf:.3} peak_rss={peak_rss_mb:.0}MB peak_vram={peak_vram_mb:.0}MB"
            );
        }
    }
}
