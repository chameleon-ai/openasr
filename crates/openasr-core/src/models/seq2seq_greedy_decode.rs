use std::fmt;

use crate::api::backend::{DecodeTruncation, DecodeTruncationReason};
use crate::api::backend::{UnstableDecodeTextObserver, WorkProgressObserver};
use crate::models::phrase_bias_decode::{TokenPhraseBias, apply_phrase_bias_to_logits};

/// Largest token n-gram the degenerate-loop guard inspects (token ids, not
/// characters). Most observed greedy loops are very short cycles - a single
/// stuttered token, or a 2-4 token phrase emitted back to back - but a locked
/// cycle can also be a whole clause (a 9+ token phrase), and such a unit is
/// structurally invisible to a smaller cap: a loop whose cycle has minimal
/// period `L` is only n-periodic for n that are multiples of `L`, so any
/// aperiodic unit longer than the cap can never satisfy a block test at
/// n <= cap. An unbounded clause loop therefore ran to the token budget, and
/// the budget salvage left many verbatim copies in the transcript (with every
/// word stamped to the same slice edge) instead of a guard cut. 64 covers
/// clause- and sentence-length attractors while the per-step tail scan stays
/// tiny: per n it is one short block compare that stops at the first mismatch,
/// so a healthy tail costs a linear fraction of cap^2 token compares per
/// step, negligible next to one decoder step. What still keeps legitimate
/// short human repetition out is the per-length bound, not the cap (see
/// [`default_max_consecutive_ngram_repeats`]).
pub(crate) const MAX_REPEAT_NGRAM: usize = 64;

/// Consecutive identical cycles that mark a multi-token phrase loop as
/// degenerate. This is the shape the original field degeneration took (a ~5
/// token CJK phrase emitted back to back). The 3+ token tier trips at 12
/// consecutive cycles: a true loop is unbounded so it still trips (eight
/// cycles later, with a byte-identical truncated transcript), while a human
/// repeating a phrase four to eleven times and stopping is left intact.
/// Short cycles get their own room - see
/// [`default_max_consecutive_ngram_repeats`]. This const feeds ONLY the 3+
/// tier there (the 1- and 2-cycle tiers are separate literals).
pub(crate) const MAX_CONSECUTIVE_NGRAM_REPEATS: usize = 12;

/// Consecutive identical cycles that mark a greedy loop as degenerate, as a
/// function of the cycle length `ngram_len`. Returning 0 for a length disables
/// the guard for that length (fail-safe).
///
/// WHY THIS IS TIERED, AND WHY RAISING A BOUND IS SAFE - read this before
/// tightening any number here:
///
/// A true degenerate loop is *unbounded*: greedy argmax has no escape, so it
/// repeats until the token cap. Legitimate human repetition is *bounded* - the
/// speaker stops. The guard truncates a tripped run back to a single
/// occurrence (`keep_len = len - (repeats - 1) * ngram_len`, where `repeats` is
/// the count actually observed, not the threshold), so on an unbounded loop the
/// emitted transcript is byte-identical whether the bound is 4 or 8; raising it
/// only delays the trip by `ngram_len * delta` decode steps. The only sequences
/// a higher bound changes are those that stop repeating on their own between
/// the old and the new bound, which by definition are not degenerate loops.
///
/// The risk is therefore sharply asymmetric. Tripping late on a real loop costs
/// a few tokens of wasted compute and nothing in the output. Tripping early on
/// real speech ends the decode outright and abandons every remaining second of
/// the audio - on four Mandarin meeting sessions the flat bound of 4 cost 18.1
/// points of diarization Miss, the single largest error source, by cutting
/// "对对对对" / "嗯嗯嗯嗯" backchannel. Surviving transcripts showed "对对对"
/// eight times at exactly three cycles and never at four: a censored
/// distribution, clipped precisely at the bound rather than by how people
/// speak.
///
/// Hence single-token stutters and two-token cycles - where Mandarin
/// backchannel, laughter and emphatic agreement routinely run four to six
/// cycles - get room, and longer cycles trip at twelve rather than four, so a
/// human repeating a phrase up to eleven times is left intact while an
/// unbounded loop still trips. The 3+ tier (the flat 12) therefore also governs
/// clause-length cycles of 9-64 tokens up to [`MAX_REPEAT_NGRAM`]: a loop
/// that never stops is degenerate at any bound, and the truncation keeps one
/// occurrence either way.
pub(crate) fn default_max_consecutive_ngram_repeats(ngram_len: usize) -> usize {
    match ngram_len {
        0 => 0,
        1 => 8,
        2 => 6,
        _ => MAX_CONSECUTIVE_NGRAM_REPEATS,
    }
}

/// A family-declared relaxation of the shared driver's repeat-guard tiers,
/// carried on the decode-policy descriptor and consumed by the shared driver
/// (never a hand-rolled loop; the driver stays the one implementation).
///
/// WHY A TIER EXISTS AND WHY IT IS BOUNDED: the default bounds (1 token: 8
/// cycles, 2 tokens: 6, 3+ tokens: 12) are deliberately tight for a *blanket*
/// rule because every decode pays for a trip, but a family whose audio is
/// song-hook / spoken-repetition heavy can lose whole slices to a guard cut on
/// a BOUNDED run: a sung hook the speaker stops at 13-24 cycles is not a
/// degenerate loop, and the cut abandons every second of audio past the trip
/// (the suite's measured recall loss on ali / lobster / tenma-shaped clips).
/// The guard's own truncation invariant makes the risk asymmetric: on an
/// UNBOUNDED loop the emitted transcript is byte-identical at any bound (the
/// trip only arrives `ngram_len * delta` steps later), so the only real cost
/// of a higher bound is wasted compute on true loops. `max_extra_steps` caps
/// exactly that: once a single decode has spent that many steps inside the
/// relaxed bound, the default bound resumes for the rest of the decode, so a
/// runaway loop can never spin more than `max_extra_steps` steps past the
/// default trip point.
///
/// Each tier relaxes independently and only upward: a `None` field keeps the
/// default bound for that tier. The 1- and 2-token tiers exist for Mandarin
/// backchannel ("对对对" at three cycles must survive), so a declaring family
/// widens them deliberately (nemotron does, for single-token sung hooks and
/// two-token hook cycles -- the tiers the suite's `flip` / `bibi`-shaped cuts
/// trip) and every other family keeps them untouched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Seq2SeqRepeatGuardRelaxation {
    /// Consecutive cycles the 3+ tier tolerates while the extra-step budget
    /// lasts (must exceed [`MAX_CONSECUTIVE_NGRAM_REPEATS`] to relax anything).
    pub max_consecutive_repeats: usize,
    /// Consecutive cycles the single-token tier tolerates while the extra-step
    /// budget lasts (must exceed the default single-token bound to relax
    /// anything). `None` keeps the default.
    pub max_single_token_repeats: Option<usize>,
    /// Consecutive cycles the two-token tier tolerates while the extra-step
    /// budget lasts (must exceed the default two-token bound to relax
    /// anything). `None` keeps the default.
    pub max_two_token_repeats: Option<usize>,
    /// Decoder steps one decode may spend inside any relaxed bound before the
    /// default bounds resume (see the struct doc for why this caps the cost).
    pub max_extra_steps: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Seq2SeqGreedyDecodeConfig {
    pub initial_prompt_tokens: Vec<u32>,
    pub eot_token_id: u32,
    pub stop_token_ids: Vec<u32>,
    pub vocab_size: usize,
    pub max_generated_tokens: usize,
    pub suppress_first_step_token_ids: Vec<u32>,
    pub suppress_token_ids: Vec<u32>,
    pub phrase_biases: Vec<TokenPhraseBias>,
    /// Optional family-declared relaxation of the 3+ repeat tier (see
    /// [`Seq2SeqRepeatGuardRelaxation`]); `None` keeps the default bounds for
    /// every family, so this is inert everywhere except the declaring family.
    pub repeat_guard_relaxation: Option<Seq2SeqRepeatGuardRelaxation>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Seq2SeqGreedyDecodeStepInput<'a> {
    pub initial_prompt_tokens: &'a [u32],
    pub generated_tokens: &'a [u32],
    pub step_index: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Seq2SeqGreedyDecodeStepLogitsOutput {
    pub logits: Vec<f32>,
    pub greedy_token_hint: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Seq2SeqGreedyStepSelection {
    pub token_id: u32,
    pub reached_eot: bool,
    /// Softmax probability of the selected token over this step's logit row
    /// (the suppressed/biased row on the host-argmax path; the raw row on the
    /// device-hint path — suppress lists are a handful of special tokens, so
    /// the denominators differ negligibly).
    pub probability: f32,
}

/// Why a greedy decode stopped.
///
/// The two are not interchangeable and a family must be able to tell them
/// apart: one means the model said it was finished, the other means the driver
/// cut it off and everything the audio contained past that point is simply
/// missing from the transcript. Reporting the second as the first is what lets
/// a family's end-of-stream handling (which assumes "no more text" means "no
/// more speech") stretch its last segment over audio the decode never saw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Seq2SeqGreedyDecodeStopReason {
    /// The model emitted its own stop token. The transcript is as complete as
    /// this model can make it.
    StopToken,
    /// The degenerate-repeat guard ended the decode and dropped the looping
    /// tail. The transcript covers the audio only up to wherever the loop
    /// began; the rest was never transcribed.
    DegenerateRepeatGuard,
    /// The generation budget ran out before any stop token. The driver itself
    /// fails closed on this (`EotNotReachedBeforeMaxTokens`); a family that
    /// deliberately salvages the generated prefix instead of erroring builds
    /// its result with this reason, so "we kept a partial" stays visible rather
    /// than being laundered into a normal completion.
    BudgetExhausted,
    /// The model emitted its stop token as the very first token, so no content
    /// token was kept: the transcript is empty and the decode described none
    /// of the audio it was given. The model stopped itself (unlike a guard or
    /// budget cut), but it did so before transcribing anything, so a family
    /// that keeps the empty result must report it as a truncation, not as a
    /// clean [`Self::StopToken`] completion.
    StopTokenBeforeContent,
}

impl Seq2SeqGreedyDecodeStopReason {
    /// Whether the transcript stops short of the audio it was given.
    pub fn is_truncated(self) -> bool {
        !matches!(self, Self::StopToken)
    }

    /// Lift this stop reason into the API-boundary truncation signal that
    /// [`crate::api::backend::Transcription`] carries, or `None` when the
    /// decode ended on its own terms.
    ///
    /// Every family funnels through this one mapping so no family re-derives
    /// "does this reason mean the caller lost audio" -- getting that wrong in
    /// one family is what produced a silently short transcript with a success
    /// status. `transcript_covers_up_to_seconds` is the family's own time
    /// anchor: pass `None` unless the family emits real intra-decode
    /// timestamps (see the field's doc for why a whole-buffer span is not an
    /// acceptable substitute).
    pub(crate) fn into_decode_truncation(
        self,
        transcript_covers_up_to_seconds: Option<f32>,
    ) -> Option<DecodeTruncation> {
        let reason = match self {
            Self::StopToken => return None,
            Self::StopTokenBeforeContent => DecodeTruncationReason::StopTokenBeforeContent,
            Self::DegenerateRepeatGuard => DecodeTruncationReason::DegenerateRepeatGuard,
            Self::BudgetExhausted => DecodeTruncationReason::BudgetExhausted,
        };
        Some(DecodeTruncation {
            reason,
            transcript_covers_up_to_seconds,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Seq2SeqGreedyDecodeResult {
    pub generated_tokens: Vec<u32>,
    /// Per-token softmax probability, parallel to `generated_tokens`.
    pub generated_probabilities: Vec<f32>,
    pub text: String,
    pub stop_reason: Seq2SeqGreedyDecodeStopReason,
    /// The repeated cycle length (`ngram_len`) when the degenerate-repeat
    /// guard ended this decode: the last `n` tokens of `generated_tokens` are
    /// the single kept occurrence of the loop. The guard truncates the stream
    /// down to one occurrence, so the repeat is undetectable in the result
    /// itself -- families that forward stream tails into the next decode's
    /// prompt (longform carry) need this to strip the attractor. `None` when
    /// the decode did not trip the guard.
    pub guard_trip_ngram_len: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Seq2SeqGreedyDecodeError {
    EmptyInitialPrompt,
    EmptyVocab,
    EmptyMaxGeneratedTokens,
    EmptyStepLogits {
        step_index: usize,
    },
    StepLogitsVocabMismatch {
        step_index: usize,
        got: usize,
        expected: usize,
    },
    NonFiniteStepLogits {
        step_index: usize,
    },
    SelectedTokenOutOfVocab {
        step_index: usize,
        token_id: u32,
        vocab_size: usize,
    },
    EotNotReachedBeforeMaxTokens {
        max_generated_tokens: usize,
        generated_tokens: Vec<u32>,
        /// Parallel to `generated_tokens`: callers that degrade to the partial
        /// prefix keep its word confidence instead of discarding real scores.
        generated_probabilities: Vec<f32>,
    },
    DecoderStepFailed {
        reason: String,
    },
    TokenizerDecodeFailed {
        reason: String,
    },
    /// Cooperative cancel observed at a token-step boundary via the active
    /// [`crate::api::backend::TranscriptionControl`]. Distinct from a
    /// graph/compute failure so callers can map it to
    /// [`crate::BackendError::TranscriptionCanceled`] rather than a generic
    /// fail-closed refusal. Pause is intentionally NOT handled here -- pause
    /// still only blocks at the long-form slice boundary (L0) so a live
    /// decode does not hold GPU/CPU arenas mid-utterance.
    Canceled,
}

impl Seq2SeqGreedyDecodeError {
    /// Keep the family label at the presentation boundary. The decode loop
    /// and the tokenizer pass the same structured error in both directions.
    pub(crate) fn display_for(&self, model: &'static str) -> impl fmt::Display + '_ {
        fmt::from_fn(move |f| {
            write!(f, "{model} greedy decode ")?;
            match self {
                Self::EmptyInitialPrompt => {
                    f.write_str("requires at least one initial prompt token")
                }
                Self::EmptyVocab => f.write_str("requires vocab_size > 0"),
                Self::EmptyMaxGeneratedTokens => f.write_str("requires max_generated_tokens > 0"),
                Self::EmptyStepLogits { step_index } => {
                    write!(f, "step {step_index} produced no logits")
                }
                Self::StepLogitsVocabMismatch {
                    step_index,
                    got,
                    expected,
                } => write!(
                    f,
                    "step {step_index} logits width mismatch: got {got}, expected vocab_size={expected}"
                ),
                Self::NonFiniteStepLogits { step_index } => {
                    write!(f, "step {step_index} logits contain non-finite values")
                }
                Self::SelectedTokenOutOfVocab {
                    step_index,
                    token_id,
                    vocab_size,
                } => write!(
                    f,
                    "step {step_index} selected token id {token_id} not in vocab_size={vocab_size}"
                ),
                Self::EotNotReachedBeforeMaxTokens {
                    max_generated_tokens,
                    ..
                } => {
                    write!(
                        f,
                        "reached max_generated_tokens={max_generated_tokens} before EOT"
                    )
                }
                Self::DecoderStepFailed { reason } => write!(f, "decoder step failed: {reason}"),
                Self::TokenizerDecodeFailed { reason } => {
                    write!(f, "tokenizer decode failed: {reason}")
                }
                Self::Canceled => f.write_str("canceled by transcription control"),
            }
        })
    }
}

impl fmt::Display for Seq2SeqGreedyDecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.display_for("seq2seq").fmt(f)
    }
}

impl std::error::Error for Seq2SeqGreedyDecodeError {}

pub(crate) trait Seq2SeqGreedyDecodeStepExecutor {
    fn decode_step_logits(
        &mut self,
        input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError>;

    /// Optional multi-token capability: return several already-verified target
    /// rows for this step instead of one. The default keeps the historical
    /// single-token path, so only executors with a speculative drafter
    /// implement it.
    ///
    /// `rows` are in selection order: `rows[i]` is compared against
    /// `drafted[i]`, and the final row is the bonus row (never compared). The
    /// driver still owns argmax, suppression, stop tokens and the repeat
    /// guard, and feeds every row through them in order; it stops consuming
    /// the batch at the first row whose selection differs from its draft.
    fn decode_step_speculative(
        &mut self,
        _input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Option<Seq2SeqGreedyDecodeSpeculativeBatch>, Seq2SeqGreedyDecodeError> {
        Ok(None)
    }

    /// Text-only adapters can omit token confidence scores. Token choice and
    /// execution receipts always use the same decoder output.
    fn needs_token_probabilities(&self) -> bool {
        true
    }

    /// Consume proof for the immediately preceding successful decoder step.
    /// The default keeps uninstrumented families usable, while formal GPU
    /// evidence fails closed when no ref minted by a graph output read exists.
    fn take_compute_evidence(&mut self) -> Option<crate::ggml_runtime::GgmlSelectionEvidenceRef> {
        None
    }
}

/// One speculative verify batch from a step executor.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Seq2SeqGreedyDecodeSpeculativeBatch {
    /// Target logit rows in selection order; the last row is the bonus.
    pub rows: Vec<Seq2SeqGreedyDecodeStepLogitsOutput>,
    /// Draft tokens `rows[i]` is checked against, for `i < drafted.len()`.
    pub drafted: Vec<u32>,
}

impl<M: crate::nn::causal_lm::audio_decoder::AudioDecoderMetadata> Seq2SeqGreedyDecodeStepExecutor
    for crate::nn::causal_lm::audio_decoder::AudioGreedySteps<'_, M>
{
    fn decode_step_logits(
        &mut self,
        input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
        let output = self
            .next_logits(input.generated_tokens)
            .map_err(|reason| Seq2SeqGreedyDecodeError::DecoderStepFailed { reason })?;
        Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
            logits: output.logits,
            greedy_token_hint: output.greedy_token_hint,
        })
    }

    fn take_compute_evidence(&mut self) -> Option<crate::ggml_runtime::GgmlSelectionEvidenceRef> {
        self.take_compute_evidence()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_seq2seq_greedy_decode_loop_with_adapter_v0(
    config: &Seq2SeqGreedyDecodeConfig,
    step_executor: &mut dyn Seq2SeqGreedyDecodeStepExecutor,
    decode_text_token_ids: &dyn Fn(&[u32]) -> Result<String, Seq2SeqGreedyDecodeError>,
    normalize_text: &dyn Fn(String) -> String,
    trace_token: &mut dyn FnMut(usize, u32, bool),
    on_topk: &mut dyn FnMut(usize, &[f32]),
    control: &std::sync::Arc<crate::api::backend::TranscriptionControl>,
    decode_work_progress: Option<&WorkProgressObserver>,
    unstable_decode_text: Option<&UnstableDecodeTextObserver>,
) -> Result<Seq2SeqGreedyDecodeResult, Seq2SeqGreedyDecodeError> {
    let mut last_unstable = String::new();
    let mut on_generated_tokens = |tokens: &[u32]| {
        let Some(observer) = unstable_decode_text else {
            return;
        };
        let Ok(raw) = decode_text_token_ids(tokens) else {
            return;
        };
        let text = normalize_text(raw);
        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed == last_unstable {
            return;
        }
        last_unstable.clear();
        last_unstable.push_str(trimmed);
        observer.report(&last_unstable);
    };
    let mut on_generated_tokens_ref: Option<&mut dyn FnMut(&[u32])> = None;
    if unstable_decode_text.is_some() {
        on_generated_tokens_ref = Some(&mut on_generated_tokens);
    }
    let output = run_seq2seq_greedy_decode_loop_v0(
        config,
        step_executor,
        decode_text_token_ids,
        trace_token,
        on_topk,
        control,
        decode_work_progress,
        on_generated_tokens_ref,
    )?;
    Ok(Seq2SeqGreedyDecodeResult {
        generated_tokens: output.generated_tokens,
        generated_probabilities: output.generated_probabilities,
        text: normalize_text(output.text),
        stop_reason: output.stop_reason,
        guard_trip_ngram_len: output.guard_trip_ngram_len,
    })
}

/// The single greedy autoregressive decode driver for every AED / seq2seq
/// family (whisper, cohere, qwen, moonshine, firered-aed, ...). It owns the step
/// loop, argmax selection, suppression/phrase-bias/stop-token handling, and the
/// degenerate-loop guard, so every family shares one hardened implementation.
///
/// INVARIANT (see the repo AGENTS.md "One greedy decode driver"): a new autoregressive family
/// MUST reach greedy decode through this driver -- provide a
/// [`Seq2SeqGreedyDecodeStepExecutor`] and declare a decode-policy descriptor in
/// `decode_policy_component_registry` (route via `run_builtin_seq2seq_decode_policy`)
/// -- and MUST NOT hand-write its own argmax step loop. Hand-rolled loops miss the
/// shared guard and drift the semantics this driver centralizes.
pub(crate) fn run_seq2seq_greedy_decode_loop_v0(
    config: &Seq2SeqGreedyDecodeConfig,
    step_executor: &mut dyn Seq2SeqGreedyDecodeStepExecutor,
    decode_text_token_ids: &dyn Fn(&[u32]) -> Result<String, Seq2SeqGreedyDecodeError>,
    trace_token: &mut dyn FnMut(usize, u32, bool),
    on_topk: &mut dyn FnMut(usize, &[f32]),
    control: &std::sync::Arc<crate::api::backend::TranscriptionControl>,
    decode_work_progress: Option<&WorkProgressObserver>,
    on_generated_tokens: Option<&mut dyn FnMut(&[u32])>,
) -> Result<Seq2SeqGreedyDecodeResult, Seq2SeqGreedyDecodeError> {
    if config.initial_prompt_tokens.is_empty() {
        return Err(Seq2SeqGreedyDecodeError::EmptyInitialPrompt);
    }
    if config.vocab_size == 0 {
        return Err(Seq2SeqGreedyDecodeError::EmptyVocab);
    }
    if config.max_generated_tokens == 0 {
        return Err(Seq2SeqGreedyDecodeError::EmptyMaxGeneratedTokens);
    }

    let stop_token_ids = build_seq2seq_greedy_stop_token_ids(config);
    let score_tokens = step_executor.needs_token_probabilities();
    let mut cursor = Seq2SeqGreedyDecodeCursor::new(config.repeat_guard_relaxation);
    let mut on_generated_tokens = on_generated_tokens;
    let mut step_index = 0usize;

    'decode: while step_index < config.max_generated_tokens {
        // L1 cooperative cancel: poll the request's control before each
        // decoder step so cancel lands at a token boundary instead of waiting
        // for the long-form slice boundary (L0). Pause is not blocked here --
        // holding the decode mid-token with live arenas is unsafe / wasteful;
        // pause stays L0-only.
        if control.is_canceled() {
            return Err(Seq2SeqGreedyDecodeError::Canceled);
        }
        let step_input = Seq2SeqGreedyDecodeStepInput {
            initial_prompt_tokens: &config.initial_prompt_tokens,
            generated_tokens: &cursor.generated,
            step_index,
        };
        if let Some(batch) = step_executor.decode_step_speculative(step_input.clone())? {
            let Seq2SeqGreedyDecodeSpeculativeBatch { rows, drafted } = batch;
            if rows.is_empty() || drafted.len() + 1 != rows.len() {
                return Err(Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: format!(
                        "speculative batch at step {step_index} must carry drafts + 1 rows, got {} rows and {} drafts",
                        rows.len(),
                        drafted.len()
                    ),
                });
            }
            for (row_offset, row) in rows.into_iter().enumerate() {
                // One graph execution mints one evidence ref: attach it to the
                // first committed row of the batch.
                let compute_evidence = if row_offset == 0 {
                    step_executor.take_compute_evidence()
                } else {
                    None
                };
                let logits_for_receipt = row.logits.clone();
                let receipt =
                    crate::models::native_execution_services::current_execution_receipt_collector()
                        .map(|collector| (collector, logits_for_receipt));
                let result = cursor.consume_row(
                    config,
                    step_index,
                    row,
                    stop_token_ids.as_slice(),
                    score_tokens,
                    on_topk,
                    trace_token,
                    &mut on_generated_tokens,
                    decode_text_token_ids,
                )?;
                if let Some((receipt, logits_for_receipt)) = receipt {
                    receipt.commit_decode_step(
                        compute_evidence,
                        result.selection.token_id,
                        result.selection.reached_eot,
                        &logits_for_receipt,
                    );
                }
                if let Some(observer) = decode_work_progress {
                    observer.report(step_index + 1, config.max_generated_tokens);
                }
                step_index += 1;
                let rejected =
                    row_offset < drafted.len() && result.selection.token_id != drafted[row_offset];
                if matches!(result.outcome, Seq2SeqGreedyRowOutcome::Stop) {
                    // A stop token or a guard trip ends the whole decode, not
                    // just this batch.
                    break 'decode;
                }
                if rejected {
                    // The correction token is already generated; the next step
                    // feeds it through the single-token path.
                    break;
                }
                if step_index >= config.max_generated_tokens {
                    // The batch may carry more rows than the generation budget.
                    break;
                }
            }
            continue;
        }
        let row = step_executor.decode_step_logits(step_input)?;
        let compute_evidence = step_executor.take_compute_evidence();
        let logits_for_receipt = row.logits.clone();
        let receipt =
            crate::models::native_execution_services::current_execution_receipt_collector()
                .map(|collector| (collector, logits_for_receipt));
        let result = cursor.consume_row(
            config,
            step_index,
            row,
            stop_token_ids.as_slice(),
            score_tokens,
            on_topk,
            trace_token,
            &mut on_generated_tokens,
            decode_text_token_ids,
        )?;
        if let Some((receipt, logits_for_receipt)) = receipt {
            receipt.commit_decode_step(
                compute_evidence,
                result.selection.token_id,
                result.selection.reached_eot,
                &logits_for_receipt,
            );
        }
        if let Some(observer) = decode_work_progress {
            observer.report(step_index + 1, config.max_generated_tokens);
        }
        step_index += 1;
        if matches!(result.outcome, Seq2SeqGreedyRowOutcome::Stop) {
            break;
        }
    }

    let Seq2SeqGreedyDecodeCursor {
        generated,
        generated_probabilities,
        stop_reason,
        guard_trip_ngram_len,
        ..
    } = cursor;
    let Some(stop_reason) = stop_reason else {
        return Err(Seq2SeqGreedyDecodeError::EotNotReachedBeforeMaxTokens {
            max_generated_tokens: config.max_generated_tokens,
            generated_tokens: generated,
            generated_probabilities,
        });
    };

    let text = decode_text_token_ids(&generated)?;
    Ok(Seq2SeqGreedyDecodeResult {
        generated_tokens: generated,
        generated_probabilities,
        text,
        stop_reason,
        guard_trip_ngram_len,
    })
}

/// Mutable state the shared step loop carries across rows, single-token or
/// speculative. Keeping it in one place lets a speculative batch run the exact
/// same selection/stop/guard path once per row.
struct Seq2SeqGreedyDecodeCursor {
    generated: Vec<u32>,
    generated_probabilities: Vec<f32>,
    stop_reason: Option<Seq2SeqGreedyDecodeStopReason>,
    guard_trip_ngram_len: Option<usize>,
    /// Budget-tracked state for a family-declared repeat-guard relaxation
    /// (see [`Seq2SeqRepeatGuardRelaxation`]): the first step whose trailing
    /// cycle sits past ANY relaxed tier's default bound opens the relaxed
    /// window, and the window's length is the number of extra steps spent
    /// inside it. Once the budget is spent the default bounds resume for the
    /// rest of the decode.
    relaxed_window_start: Option<usize>,
}

enum Seq2SeqGreedyRowOutcome {
    Continue,
    Stop,
}

struct Seq2SeqGreedyRowResult {
    selection: Seq2SeqGreedyStepSelection,
    outcome: Seq2SeqGreedyRowOutcome,
}

impl Seq2SeqGreedyDecodeCursor {
    fn new(_relaxation: Option<Seq2SeqRepeatGuardRelaxation>) -> Self {
        Self {
            generated: Vec::new(),
            generated_probabilities: Vec::new(),
            stop_reason: None,
            guard_trip_ngram_len: None,
            relaxed_window_start: None,
        }
    }

    /// Run one target row through selection, stop-token handling, the
    /// generated-token hook and the degenerate-repeat guard.
    #[allow(clippy::too_many_arguments)]
    fn consume_row(
        &mut self,
        config: &Seq2SeqGreedyDecodeConfig,
        step_index: usize,
        step_logits: Seq2SeqGreedyDecodeStepLogitsOutput,
        stop_token_ids: &[u32],
        score_tokens: bool,
        on_topk: &mut dyn FnMut(usize, &[f32]),
        trace_token: &mut dyn FnMut(usize, u32, bool),
        on_generated_tokens: &mut Option<&mut dyn FnMut(&[u32])>,
        decode_text_token_ids: &dyn Fn(&[u32]) -> Result<String, Seq2SeqGreedyDecodeError>,
    ) -> Result<Seq2SeqGreedyRowResult, Seq2SeqGreedyDecodeError> {
        let selection = select_step_token(
            config,
            &self.generated,
            step_index,
            step_logits,
            stop_token_ids,
            score_tokens,
            on_topk,
        )?;
        trace_token(step_index, selection.token_id, selection.reached_eot);
        if selection.reached_eot {
            // A stop token with no content behind it is not a completed
            // transcript: `generated` is empty exactly when the first selected
            // token already stopped the decode, so keep that distinct from a
            // clean stop instead of labeling an empty decode `StopToken`.
            self.stop_reason = Some(if self.generated.is_empty() {
                Seq2SeqGreedyDecodeStopReason::StopTokenBeforeContent
            } else {
                Seq2SeqGreedyDecodeStopReason::StopToken
            });
            return Ok(Seq2SeqGreedyRowResult {
                selection,
                outcome: Seq2SeqGreedyRowOutcome::Stop,
            });
        }
        self.generated.push(selection.token_id);
        if score_tokens {
            self.generated_probabilities.push(selection.probability);
        }
        if let Some(hook) = on_generated_tokens.as_mut() {
            hook(&self.generated);
        }

        // Degenerate greedy loops (the same short phrase emitted back to
        // back forever - "gugugu", or a phrase repeated 5+ times) are not
        // honest transcription. When the tail turns into such a loop, keep a
        // single occurrence of the cycle and finish here instead of letting
        // argmax spin to the token cap.
        if let Some(loop_hit) = self.detect_degenerate_repeat(config, step_index) {
            if std::env::var_os("OPENASR_SEQ2SEQ_GUARD_TRIP_DUMP").is_some() {
                let head_to = self.generated.len().min(60);
                if let Ok(head_text) = decode_text_token_ids(&self.generated[..head_to]) {
                    eprintln!(
                        "openasr_seq2seq_greedy_decode stage=greedy_decode event=guard_trip_head text={head_text:?}"
                    );
                }
                let dump_from = self.generated.len().saturating_sub(120);
                if let Ok(full_text) = decode_text_token_ids(&self.generated[dump_from..]) {
                    eprintln!(
                        "openasr_seq2seq_greedy_decode stage=greedy_decode event=guard_trip_full_tail text={full_text:?}"
                    );
                }
            }
            self.generated.truncate(loop_hit.keep_len);
            self.generated_probabilities.truncate(loop_hit.keep_len);
            if let Some(hook) = on_generated_tokens.as_mut() {
                hook(&self.generated);
            }
            // Reported as its own stop reason, never as a stop token: the
            // decode ends here, but the audio past the loop was never
            // transcribed and callers must be able to see that.
            self.stop_reason = Some(Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard);
            self.guard_trip_ngram_len = Some(loop_hit.ngram_len);
            return Ok(Seq2SeqGreedyRowResult {
                selection,
                outcome: Seq2SeqGreedyRowOutcome::Stop,
            });
        }
        Ok(Seq2SeqGreedyRowResult {
            selection,
            outcome: Seq2SeqGreedyRowOutcome::Continue,
        })
    }

    /// Degenerate greedy loops (the same short phrase emitted back to back
    /// forever - "gugugu", or a phrase repeated 5+ times) are not honest
    /// transcription. When the tail turns into such a loop, keep a single
    /// occurrence of the cycle and finish here instead of letting argmax spin
    /// to the token cap. Unreachable on healthy decodes (golden_diff), so the
    /// log below fires only on a real field loop.
    ///
    /// A family-declared relaxation (see [`Seq2SeqRepeatGuardRelaxation`])
    /// widens the declared tiers while its extra-step budget lasts: on an
    /// unbounded loop the trip only arrives later with a byte-identical
    /// transcript, and once the budget is spent the default bounds resume, so
    /// the relaxation can never let a runaway loop run away.
    fn detect_degenerate_repeat(
        &mut self,
        config: &Seq2SeqGreedyDecodeConfig,
        step_index: usize,
    ) -> Option<DegenerateNgramRepeat> {
        let generated_len = self.generated.len();
        let relaxation = config.repeat_guard_relaxation;
        let default_three_plus = default_max_consecutive_ngram_repeats(3);
        let relaxed_three_plus = relaxation
            .filter(|r| r.max_consecutive_repeats > default_three_plus)
            .map(|r| r.max_consecutive_repeats);
        let relaxed_single = relaxation
            .and_then(|r| r.max_single_token_repeats)
            .filter(|&relaxed| relaxed > default_max_consecutive_ngram_repeats(1));
        let relaxed_two = relaxation
            .and_then(|r| r.max_two_token_repeats)
            .filter(|&relaxed| relaxed > default_max_consecutive_ngram_repeats(2));
        // Per-tier open points: each tier's relaxed bound takes over at its
        // own tier_length * default_bound -- the generated length at which
        // the DEFAULT bound would first trip and only the relaxed bound can
        // still keep a bounded run alive. Opening any later would let the
        // default bound cut the run before the relaxation gets a say.
        let single_open_at =
            relaxed_single.map(|_| default_max_consecutive_ngram_repeats(1).saturating_mul(1));
        let two_open_at =
            relaxed_two.map(|_| default_max_consecutive_ngram_repeats(2).saturating_mul(2));
        let three_plus_open_at = relaxed_three_plus.map(|_| default_three_plus.saturating_mul(3));
        let mut single_bound = default_max_consecutive_ngram_repeats(1);
        let mut two_bound = default_max_consecutive_ngram_repeats(2);
        let mut three_plus_bound = default_three_plus;
        if let Some(max_extra) = relaxation.map(|r| r.max_extra_steps) {
            // One shared budget window across all relaxed tiers: it opens at
            // the earliest per-tier open point and its length is the number
            // of extra steps spent inside it. Once the budget is spent the
            // default bounds resume for the rest of the decode.
            let open_at = [single_open_at, two_open_at, three_plus_open_at]
                .into_iter()
                .flatten()
                .min();
            if let Some(open_at) = open_at
                && generated_len >= open_at
            {
                let start = *self.relaxed_window_start.get_or_insert(generated_len);
                let extra_steps_spent = generated_len.saturating_sub(start);
                if extra_steps_spent < max_extra {
                    if let (Some(relaxed), Some(open_at)) = (relaxed_single, single_open_at)
                        && generated_len >= open_at
                    {
                        single_bound = relaxed;
                    }
                    if let (Some(relaxed), Some(open_at)) = (relaxed_two, two_open_at)
                        && generated_len >= open_at
                    {
                        two_bound = relaxed;
                    }
                    if let (Some(relaxed), Some(open_at)) = (relaxed_three_plus, three_plus_open_at)
                        && generated_len >= open_at
                    {
                        three_plus_bound = relaxed;
                    }
                }
            }
        }
        let loop_hit =
            detect_degenerate_ngram_repeat(&self.generated, MAX_REPEAT_NGRAM, |ngram_len| {
                match ngram_len {
                    1 => single_bound,
                    2 => two_bound,
                    3.. => three_plus_bound,
                    _ => default_max_consecutive_ngram_repeats(ngram_len),
                }
            })?;
        eprintln!(
            "openasr_seq2seq_greedy_decode stage=greedy_decode event=degenerate_ngram_repeat status=tripped step_index={step_index} ngram_len={} repeats={} kept_tokens={} dropped_tokens={}",
            loop_hit.ngram_len,
            loop_hit.repeats,
            loop_hit.keep_len,
            generated_len.saturating_sub(loop_hit.keep_len),
        );
        Some(loop_hit)
    }
}

pub(crate) fn select_seq2seq_greedy_step_token(
    config: &Seq2SeqGreedyDecodeConfig,
    generated_tokens: &[u32],
    step_index: usize,
    step_logits: Seq2SeqGreedyDecodeStepLogitsOutput,
    stop_token_ids: &[u32],
    on_topk: &mut dyn FnMut(usize, &[f32]),
) -> Result<Seq2SeqGreedyStepSelection, Seq2SeqGreedyDecodeError> {
    select_step_token(
        config,
        generated_tokens,
        step_index,
        step_logits,
        stop_token_ids,
        true,
        on_topk,
    )
}

fn select_step_token(
    config: &Seq2SeqGreedyDecodeConfig,
    generated_tokens: &[u32],
    step_index: usize,
    step_logits: Seq2SeqGreedyDecodeStepLogitsOutput,
    stop_token_ids: &[u32],
    score_tokens: bool,
    on_topk: &mut dyn FnMut(usize, &[f32]),
) -> Result<Seq2SeqGreedyStepSelection, Seq2SeqGreedyDecodeError> {
    let token_probability = |logits: &[f32], token: usize| {
        if score_tokens {
            token_softmax_probability(logits, token)
        } else {
            0.0
        }
    };
    if step_logits.logits.is_empty() {
        // Hint-only step: executors whose decode step ends in a fused
        // device-side argmax never
        // materialize a host logit row, and forcing one per step would regress
        // the very kernel that fusion exists for. Honor the hint when nothing
        // about this step needs the row (no phrase bias, hint not suppressed);
        // otherwise fail closed on the existing empty-logits error, because a
        // suppressed hint has no row to fall back to.
        if config.phrase_biases.is_empty()
            && let Some(next_token) = step_logits.greedy_token_hint
        {
            validate_selected_token(step_index, next_token, config.vocab_size)?;
            let is_suppressed = config.suppress_token_ids.contains(&next_token)
                || (step_index == 0 && config.suppress_first_step_token_ids.contains(&next_token));
            if !is_suppressed {
                return Ok(Seq2SeqGreedyStepSelection {
                    token_id: next_token,
                    reached_eot: is_stop_token(next_token, stop_token_ids),
                    // No host row to score against: report zero probability
                    // (hint-only families do not consume per-token scores).
                    probability: 0.0,
                });
            }
        }
        return Err(Seq2SeqGreedyDecodeError::EmptyStepLogits { step_index });
    }
    if step_logits.logits.len() != config.vocab_size {
        return Err(Seq2SeqGreedyDecodeError::StepLogitsVocabMismatch {
            step_index,
            got: step_logits.logits.len(),
            expected: config.vocab_size,
        });
    }
    if config.phrase_biases.is_empty()
        && let Some(next_token) = step_logits.greedy_token_hint
    {
        validate_selected_token(step_index, next_token, config.vocab_size)?;
        let is_suppressed = config.suppress_token_ids.contains(&next_token)
            || (step_index == 0 && config.suppress_first_step_token_ids.contains(&next_token));
        if !is_suppressed {
            if step_logits.logits.len() == config.vocab_size {
                on_topk(step_index, &step_logits.logits);
            }
            return Ok(Seq2SeqGreedyStepSelection {
                token_id: next_token,
                reached_eot: is_stop_token(next_token, stop_token_ids),
                probability: token_probability(&step_logits.logits, next_token as usize),
            });
        }
    }

    let mut logits = step_logits.logits;
    suppress_logits(&mut logits, &config.suppress_token_ids);
    if step_index == 0 {
        suppress_logits(&mut logits, &config.suppress_first_step_token_ids);
    }
    apply_phrase_bias_to_logits(&mut logits, generated_tokens, &config.phrase_biases);
    if logits.iter().any(|value| !value.is_finite()) {
        return Err(Seq2SeqGreedyDecodeError::NonFiniteStepLogits { step_index });
    }
    on_topk(step_index, &logits);
    let next_token_idx =
        argmax_index(&logits).ok_or(Seq2SeqGreedyDecodeError::EmptyStepLogits { step_index })?;
    let next_token = u32::try_from(next_token_idx).map_err(|_| {
        Seq2SeqGreedyDecodeError::SelectedTokenOutOfVocab {
            step_index,
            token_id: u32::MAX,
            vocab_size: config.vocab_size,
        }
    })?;
    validate_selected_token(step_index, next_token, config.vocab_size)?;
    Ok(Seq2SeqGreedyStepSelection {
        token_id: next_token,
        reached_eot: is_stop_token(next_token, stop_token_ids),
        probability: token_probability(&logits, next_token_idx),
    })
}

/// Softmax probability of `token` over a host logit row (one max + one
/// sum-exp pass — negligible next to the matmul that produced the row).
/// Suppressed entries are `-inf`, so they contribute zero mass. Shared by the
/// seq2seq selection above and the transducer greedy loop (xasr).
pub(crate) fn token_softmax_probability(logits: &[f32], token: usize) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return 0.0;
    }
    let denominator: f32 = logits.iter().map(|value| (value - max).exp()).sum();
    if denominator <= 0.0 || !denominator.is_finite() {
        return 0.0;
    }
    ((logits[token] - max).exp() / denominator).clamp(0.0, 1.0)
}

fn validate_selected_token(
    step_index: usize,
    token_id: u32,
    vocab_size: usize,
) -> Result<(), Seq2SeqGreedyDecodeError> {
    if usize::try_from(token_id)
        .ok()
        .is_none_or(|token| token >= vocab_size)
    {
        return Err(Seq2SeqGreedyDecodeError::SelectedTokenOutOfVocab {
            step_index,
            token_id,
            vocab_size,
        });
    }
    Ok(())
}

fn suppress_logits(logits: &mut [f32], token_ids: &[u32]) {
    const SUPPRESSED_LOGIT: f32 = -1.0e30;
    for token_id in token_ids {
        let Some(index) = usize::try_from(*token_id).ok() else {
            continue;
        };
        if let Some(logit) = logits.get_mut(index) {
            *logit = SUPPRESSED_LOGIT;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DegenerateNgramRepeat {
    /// Number of leading tokens to keep: the sequence truncated to a single
    /// occurrence of the repeated n-gram (loop start + one cycle).
    pub(crate) keep_len: usize,
    pub(crate) ngram_len: usize,
    pub(crate) repeats: usize,
}

/// Detect a degenerate consecutive-n-gram loop in the tail of `tokens`.
///
/// Returns `Some` when the tail ends in the SAME `n`-token group repeated at
/// least `max_consecutive_repeats` times in a row, for some `n` in
/// `1..=max_ngram`; the smallest such `n` wins, so a single-token stutter is
/// reported as `n = 1` rather than a longer coincidental period. The reported
/// `keep_len` truncates the run back to its first occurrence. Returns `None`
/// (guard inert) when either bound is 0, so callers can disable the guard.
///
/// Pure over the token-id tail: no logits, no tokenizer, unit-testable in
/// isolation and shared by every seq2seq family that routes through the loop.
/// Also reused by the serve-batch selection helper so the continuous-batching
/// slots trip the exact same guard as the single-utterance loop.
pub(crate) fn detect_degenerate_ngram_repeat(
    tokens: &[u32],
    max_ngram: usize,
    max_consecutive_repeats: impl Fn(usize) -> usize,
) -> Option<DegenerateNgramRepeat> {
    if max_ngram == 0 {
        return None;
    }
    let len = tokens.len();
    for n in 1..=max_ngram {
        // Per-length bound: a length whose bound is 0 has the guard disabled
        // (fail-safe), and is skipped rather than tripping on every tail.
        let max_consecutive_repeats = max_consecutive_repeats(n);
        if max_consecutive_repeats == 0 {
            continue;
        }
        // Not enough tail yet to hold the required number of cycles.
        if len < n.saturating_mul(max_consecutive_repeats) {
            continue;
        }
        let ngram = &tokens[len - n..];
        // Walk backwards in blocks of `n`, counting trailing blocks equal to
        // the final n-gram (the last block is the first repeat).
        let mut repeats = 1usize;
        while (repeats + 1).saturating_mul(n) <= len
            && &tokens[len - (repeats + 1) * n..len - repeats * n] == ngram
        {
            repeats += 1;
        }
        if repeats >= max_consecutive_repeats {
            return Some(DegenerateNgramRepeat {
                keep_len: len - (repeats - 1) * n,
                ngram_len: n,
                repeats,
            });
        }
    }
    None
}

fn argmax_index(values: &[f32]) -> Option<usize> {
    let mut best_index = None::<usize>;
    let mut best_value = f32::NEG_INFINITY;
    for (idx, value) in values.iter().copied().enumerate() {
        if value > best_value {
            best_value = value;
            best_index = Some(idx);
        }
    }
    best_index
}

pub(crate) fn build_seq2seq_greedy_stop_token_ids(config: &Seq2SeqGreedyDecodeConfig) -> Vec<u32> {
    let mut stop = Vec::with_capacity(config.stop_token_ids.len().saturating_add(1));
    stop.push(config.eot_token_id);
    for token_id in &config.stop_token_ids {
        if *token_id != config.eot_token_id && !stop.contains(token_id) {
            stop.push(*token_id);
        }
    }
    stop
}

fn is_stop_token(token_id: u32, stop_token_ids: &[u32]) -> bool {
    stop_token_ids.contains(&token_id)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    struct SyntheticStepExecutor {
        vocab_size: usize,
        sequence: Vec<u32>,
        logits_calls: usize,
    }

    impl Seq2SeqGreedyDecodeStepExecutor for SyntheticStepExecutor {
        fn decode_step_logits(
            &mut self,
            input: Seq2SeqGreedyDecodeStepInput<'_>,
        ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
            self.logits_calls = self.logits_calls.saturating_add(1);
            let token_id = self
                .sequence
                .get(input.step_index)
                .copied()
                .ok_or_else(|| Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: format!("missing synthetic token for step {}", input.step_index),
                })?;
            let token_idx = usize::try_from(token_id).map_err(|_| {
                Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: format!("synthetic token {token_id} cannot fit usize"),
                }
            })?;
            if token_idx >= self.vocab_size {
                return Err(Seq2SeqGreedyDecodeError::DecoderStepFailed {
                    reason: format!("synthetic token {token_id} out of vocab"),
                });
            }
            let mut logits = vec![-1000.0_f32; self.vocab_size];
            logits[token_idx] = 1000.0;
            Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
                logits,
                greedy_token_hint: None,
            })
        }
    }

    fn synthetic_token_decoder(
        table: BTreeMap<u32, &'static str>,
    ) -> impl Fn(&[u32]) -> Result<String, Seq2SeqGreedyDecodeError> {
        move |token_ids| {
            let mut out = String::new();
            for token_id in token_ids {
                let Some(piece) = table.get(token_id) else {
                    return Err(Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                        reason: format!("token {token_id} missing from synthetic decoder table"),
                    });
                };
                out.push_str(piece);
            }
            Ok(out)
        }
    }

    #[test]
    fn seq2seq_greedy_decode_turns_token_sequence_into_text() {
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: vec![1, 2, 7],
            logits_calls: 0,
        };
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(1, "he"), (2, "llo")]));
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42, 43],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};

        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .unwrap();

        assert_eq!(output.generated_tokens, vec![1, 2]);
        assert_eq!(output.text, "hello");
        assert_eq!(step_executor.logits_calls, 3);
        assert_eq!(output.stop_reason, Seq2SeqGreedyDecodeStopReason::StopToken);
        assert!(!output.stop_reason.is_truncated());
        assert_eq!(output.guard_trip_ngram_len, None);
    }

    #[test]
    fn budget_exhaustion_never_feeds_the_final_sampled_token_back_into_kv() {
        struct RecordingStepExecutor {
            observations: Vec<(usize, usize)>,
        }

        impl Seq2SeqGreedyDecodeStepExecutor for RecordingStepExecutor {
            fn decode_step_logits(
                &mut self,
                input: Seq2SeqGreedyDecodeStepInput<'_>,
            ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
                self.observations
                    .push((input.step_index, input.generated_tokens.len()));
                let mut logits = vec![-1000.0; 8];
                logits[input.step_index + 1] = 1000.0;
                Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
                    logits,
                    greedy_token_hint: None,
                })
            }
        }

        let prompt_len = 3;
        let generated_budget = 3;
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![40, 41, 42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 8,
            max_generated_tokens: generated_budget,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut executor = RecordingStepExecutor {
            observations: Vec::new(),
        };
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(1, "a"), (2, "b"), (3, "c")]));
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};

        let error = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .unwrap_err();

        assert!(matches!(
            error,
            Seq2SeqGreedyDecodeError::EotNotReachedBeforeMaxTokens { .. }
        ));
        // Step zero writes the P-row prefill. Each later step writes exactly
        // the previously sampled token, so G steps observe generated lengths
        // 0..G-1 and consume only G-1 incremental rows.
        assert_eq!(executor.observations, vec![(0, 0), (1, 1), (2, 2)]);
        let required_rows = crate::capacity::decode_schedule::greedy_self_kv_positions(
            prompt_len,
            generated_budget,
        )
        .unwrap();
        assert_eq!(required_rows, 5);
        assert_eq!(prompt_len + generated_budget - 2, required_rows - 1);
    }

    /// A decode the guard cut short must not report itself as a normal
    /// completion. Families use this to decide what an unterminated tail means:
    /// mistaking "we stopped it" for "the model finished" is what lets a family
    /// stretch its final segment across audio the decode never transcribed.
    #[test]
    fn a_guard_stopped_decode_reports_truncation_not_a_stop_token() {
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            // Never reaches the stop token: stutters until the guard trips.
            sequence: vec![5; default_max_consecutive_ngram_repeats(1)],
            logits_calls: 0,
        };
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(5, "gu")]));
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: default_max_consecutive_ngram_repeats(1),
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};

        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .unwrap();

        assert_eq!(
            output.stop_reason,
            Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard
        );
        assert!(output.stop_reason.is_truncated());
        // The kept tail is the trip's single cycle; its length is the only
        // way a caller can identify the attractor in the truncated stream.
        assert_eq!(output.guard_trip_ngram_len, Some(1));
    }

    /// A stop token at step zero is not a completed transcript: the decode
    /// kept no tokens, so it must surface as a stop-token-before-content
    /// truncation, never as a clean stop. The shared driver owns the
    /// distinction so no family can launder a step-zero stop back into a
    /// `StopToken` success.
    #[test]
    fn a_stop_token_before_any_content_reports_truncation_not_a_stop_token() {
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            // The first (and only) selection is the stop token itself.
            sequence: vec![7],
            logits_calls: 0,
        };
        let token_decoder =
            |_: &[u32]| -> Result<String, Seq2SeqGreedyDecodeError> { Ok(String::new()) };
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};

        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .unwrap();

        assert!(output.generated_tokens.is_empty());
        assert_eq!(output.text, "");
        assert_eq!(
            output.stop_reason,
            Seq2SeqGreedyDecodeStopReason::StopTokenBeforeContent
        );
        assert!(output.stop_reason.is_truncated());
        // Presence of the truncation is the load-bearing signal: it is what
        // puts a `truncated` entry on the transcript and keeps the quality
        // label off a decode that described none of its audio.
        let truncation = output
            .stop_reason
            .into_decode_truncation(None)
            .expect("a stop before content must surface as a truncation");
        assert_eq!(
            truncation.reason,
            crate::api::backend::DecodeTruncationReason::StopTokenBeforeContent
        );
        assert_eq!(truncation.reason.as_str(), "stop-token-before-content");
        assert!(truncation.transcript_covers_up_to_seconds.is_none());
    }

    #[test]
    fn decode_work_progress_is_a_no_op_when_no_observer_is_supplied() {
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: vec![1, 2, 7],
            logits_calls: 0,
        };
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(1, "he"), (2, "llo")]));
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42, 43],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};

        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .unwrap();

        assert_eq!(output.generated_tokens, vec![1, 2]);
        assert_eq!(output.text, "hello");
    }

    #[test]
    fn decode_work_progress_receives_one_completed_unit_per_step() {
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: vec![1, 2, 7],
            logits_calls: 0,
        };
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(1, "he"), (2, "llo")]));
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42, 43],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};

        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed_for_observer = std::sync::Arc::clone(&observed);
        let observer = WorkProgressObserver::new(move |completed_work, total_work| {
            observed_for_observer
                .lock()
                .expect("progress observations")
                .push((completed_work, total_work));
        });

        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            Some(&observer),
            None,
        )
        .unwrap();

        assert_eq!(output.generated_tokens, vec![1, 2]);
        // One report per decode step, including the terminal EOT step (3
        // `decode_step_logits` calls for a 2-token result), each carrying the
        // driver's own `config.max_generated_tokens` -- not something the
        // sink has to compute or guess.
        assert_eq!(
            *observed.lock().expect("progress observations"),
            vec![(1, 8), (2, 8), (3, 8)]
        );
    }

    #[test]
    fn seq2seq_step_selection_emits_topk_for_unsuppressed_hint_with_logits() {
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let stop = build_seq2seq_greedy_stop_token_ids(&config);
        let mut topk_calls = 0usize;
        let mut on_topk = |_: usize, _: &[f32]| {
            topk_calls += 1;
        };

        let selection = select_seq2seq_greedy_step_token(
            &config,
            &[],
            0,
            Seq2SeqGreedyDecodeStepLogitsOutput {
                logits: vec![0.0; 16],
                greedy_token_hint: Some(3),
            },
            &stop,
            &mut on_topk,
        )
        .expect("hint should select");

        assert_eq!(
            selection,
            Seq2SeqGreedyStepSelection {
                token_id: 3,
                reached_eot: false,
                // Uniform logits over 16 tokens -> exactly 1/16.
                probability: 1.0 / 16.0,
            }
        );
        assert_eq!(topk_calls, 1);
    }

    #[test]
    fn seq2seq_step_selection_accepts_hint_only_step_without_logits() {
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let stop = build_seq2seq_greedy_stop_token_ids(&config);
        let mut on_topk = |_: usize, _: &[f32]| panic!("hint-only step must not emit topk");

        let selection = select_seq2seq_greedy_step_token(
            &config,
            &[],
            1,
            Seq2SeqGreedyDecodeStepLogitsOutput {
                logits: Vec::new(),
                greedy_token_hint: Some(3),
            },
            &stop,
            &mut on_topk,
        )
        .expect("hint-only step should select");

        assert_eq!(
            selection,
            Seq2SeqGreedyStepSelection {
                token_id: 3,
                reached_eot: false,
                probability: 0.0,
            }
        );

        let eot_selection = select_seq2seq_greedy_step_token(
            &config,
            &[3],
            2,
            Seq2SeqGreedyDecodeStepLogitsOutput {
                logits: Vec::new(),
                greedy_token_hint: Some(7),
            },
            &stop,
            &mut on_topk,
        )
        .expect("hint-only eot should select");
        assert!(eot_selection.reached_eot);
    }

    #[test]
    fn seq2seq_step_selection_hint_only_fails_closed_without_a_fallback_row() {
        let biased_config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: vec![TokenPhraseBias::new(vec![vec![1, 2]], 0.2).unwrap()],
            repeat_guard_relaxation: None,
        };
        let suppressed_config = Seq2SeqGreedyDecodeConfig {
            suppress_token_ids: vec![3],
            phrase_biases: Vec::new(),
            ..biased_config.clone()
        };
        let no_hint_config = Seq2SeqGreedyDecodeConfig {
            suppress_token_ids: Vec::new(),
            ..suppressed_config.clone()
        };
        let out_of_vocab_config = no_hint_config.clone();
        let mut on_topk = |_: usize, _: &[f32]| {};

        // Phrase bias needs the logit row: empty logits must fail closed.
        let biased = select_seq2seq_greedy_step_token(
            &biased_config,
            &[],
            0,
            Seq2SeqGreedyDecodeStepLogitsOutput {
                logits: Vec::new(),
                greedy_token_hint: Some(3),
            },
            &build_seq2seq_greedy_stop_token_ids(&biased_config),
            &mut on_topk,
        )
        .unwrap_err();
        assert!(matches!(
            biased,
            Seq2SeqGreedyDecodeError::EmptyStepLogits { step_index: 0 }
        ));

        // A suppressed hint has no row to fall back to: fail closed.
        let suppressed = select_seq2seq_greedy_step_token(
            &suppressed_config,
            &[],
            0,
            Seq2SeqGreedyDecodeStepLogitsOutput {
                logits: Vec::new(),
                greedy_token_hint: Some(3),
            },
            &build_seq2seq_greedy_stop_token_ids(&suppressed_config),
            &mut on_topk,
        )
        .unwrap_err();
        assert!(matches!(
            suppressed,
            Seq2SeqGreedyDecodeError::EmptyStepLogits { step_index: 0 }
        ));

        // Empty logits without a hint keeps the pre-existing error.
        let no_hint = select_seq2seq_greedy_step_token(
            &no_hint_config,
            &[],
            0,
            Seq2SeqGreedyDecodeStepLogitsOutput {
                logits: Vec::new(),
                greedy_token_hint: None,
            },
            &build_seq2seq_greedy_stop_token_ids(&no_hint_config),
            &mut on_topk,
        )
        .unwrap_err();
        assert!(matches!(
            no_hint,
            Seq2SeqGreedyDecodeError::EmptyStepLogits { step_index: 0 }
        ));

        // A hint outside the declared vocab is rejected, not trusted.
        let out_of_vocab = select_seq2seq_greedy_step_token(
            &out_of_vocab_config,
            &[],
            0,
            Seq2SeqGreedyDecodeStepLogitsOutput {
                logits: Vec::new(),
                greedy_token_hint: Some(16),
            },
            &build_seq2seq_greedy_stop_token_ids(&out_of_vocab_config),
            &mut on_topk,
        )
        .unwrap_err();
        assert!(matches!(
            out_of_vocab,
            Seq2SeqGreedyDecodeError::SelectedTokenOutOfVocab { token_id: 16, .. }
        ));
    }

    #[test]
    fn seq2seq_step_selection_falls_back_when_hint_is_suppressed() {
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: vec![3],
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let stop = build_seq2seq_greedy_stop_token_ids(&config);
        let mut topk_calls = 0usize;
        let mut on_topk = |_: usize, logits: &[f32]| {
            topk_calls += 1;
            assert_eq!(logits[3], -1.0e30);
        };
        let mut logits = vec![-1000.0_f32; 16];
        logits[3] = 1000.0;
        logits[4] = 900.0;

        let selection = select_seq2seq_greedy_step_token(
            &config,
            &[],
            0,
            Seq2SeqGreedyDecodeStepLogitsOutput {
                logits,
                greedy_token_hint: Some(3),
            },
            &stop,
            &mut on_topk,
        )
        .expect("suppressed hint should fall back to logits");

        assert_eq!(
            selection,
            Seq2SeqGreedyStepSelection {
                token_id: 4,
                reached_eot: false,
                // The runner-up dominates after the hint is suppressed: every
                // other exp() term underflows to zero in f32.
                probability: 1.0,
            }
        );
        assert_eq!(topk_calls, 1);
    }

    #[test]
    fn seq2seq_truncation_error_keeps_probabilities_parallel_to_tokens() {
        // Callers degrade a no-EOT decode to the generated prefix; the error
        // must carry the per-token scores so that prefix keeps its confidence.
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: vec![1, 2],
            logits_calls: 0,
        };
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(1, "he"), (2, "llo")]));
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 2,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};

        let error = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .unwrap_err();

        let Seq2SeqGreedyDecodeError::EotNotReachedBeforeMaxTokens {
            generated_tokens,
            generated_probabilities,
            ..
        } = error
        else {
            panic!("expected truncation error, got {error:?}");
        };
        assert_eq!(generated_tokens, vec![1, 2]);
        assert_eq!(generated_probabilities.len(), generated_tokens.len());
        // One-hot synthetic logits: the winner's softmax saturates to 1.
        assert!(generated_probabilities.iter().all(|p| *p > 0.99));
    }

    #[test]
    fn seq2seq_stop_tokens_include_eot_once() {
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: vec![9, 7, 9],
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };

        assert_eq!(build_seq2seq_greedy_stop_token_ids(&config), vec![7, 9]);
    }

    #[test]
    fn seq2seq_greedy_decode_stops_on_additional_stop_token() {
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: vec![1, 9, 7],
            logits_calls: 0,
        };
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(1, "he"), (2, "llo")]));
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42, 43],
            eot_token_id: 7,
            stop_token_ids: vec![9],
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};

        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .unwrap();

        assert_eq!(output.generated_tokens, vec![1]);
        assert_eq!(output.text, "he");
        assert_eq!(step_executor.logits_calls, 2);
    }

    #[test]
    fn seq2seq_phrase_bias_can_change_first_and_continuation_argmax() {
        struct FixedLogitsExecutor {
            rows: Vec<Vec<f32>>,
        }

        impl Seq2SeqGreedyDecodeStepExecutor for FixedLogitsExecutor {
            fn decode_step_logits(
                &mut self,
                input: Seq2SeqGreedyDecodeStepInput<'_>,
            ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
                Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
                    logits: self.rows[input.step_index].clone(),
                    greedy_token_hint: None,
                })
            }
        }

        let mut step_executor = FixedLogitsExecutor {
            rows: vec![
                vec![0.0, 0.9, 0.0, 1.0, 0.0],
                vec![0.0, 0.0, 0.9, 1.0, 0.0],
                vec![0.0, 0.0, 0.0, 0.0, 1.0],
            ],
        };
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(1, "hot"), (2, "word")]));
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 4,
            stop_token_ids: Vec::new(),
            vocab_size: 5,
            max_generated_tokens: 4,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: vec![TokenPhraseBias::new(vec![vec![1, 2]], 0.2).unwrap()],
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};

        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .unwrap();

        assert_eq!(output.generated_tokens, vec![1, 2]);
        assert_eq!(output.text, "hotword");
    }

    #[test]
    fn seq2seq_phrase_bias_uses_logits_instead_of_greedy_hint() {
        struct HintingExecutor;

        impl Seq2SeqGreedyDecodeStepExecutor for HintingExecutor {
            fn decode_step_logits(
                &mut self,
                input: Seq2SeqGreedyDecodeStepInput<'_>,
            ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
                let mut logits = vec![0.0, 0.9, 1.0, 0.0];
                if input.step_index == 1 {
                    logits = vec![0.0, 0.0, 0.0, 1.0];
                }
                Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
                    logits,
                    greedy_token_hint: Some(2),
                })
            }
        }

        let token_decoder = synthetic_token_decoder(BTreeMap::from([(1, "hot")]));
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 3,
            stop_token_ids: Vec::new(),
            vocab_size: 4,
            max_generated_tokens: 3,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: vec![TokenPhraseBias::new(vec![vec![1]], 0.2).unwrap()],
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};
        let mut step_executor = HintingExecutor;

        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .unwrap();

        assert_eq!(output.generated_tokens, vec![1]);
    }

    #[test]
    fn degenerate_repeat_guard_leaves_non_repeating_tail_untouched() {
        assert_eq!(
            detect_degenerate_ngram_repeat(&[1, 2, 3, 4, 5], 8, |_| 4),
            None
        );
    }

    #[test]
    fn degenerate_repeat_guard_leaves_a_few_cycles_untouched() {
        // Two or three cycles are legitimate human repetition, not a loop.
        assert_eq!(detect_degenerate_ngram_repeat(&[7, 7], 8, |_| 4), None);
        assert_eq!(detect_degenerate_ngram_repeat(&[7, 7, 7], 8, |_| 4), None);
        // Multi-token phrase repeated three times ("好好好"-style emphasis).
        assert_eq!(
            detect_degenerate_ngram_repeat(&[1, 2, 1, 2, 1, 2], 8, |_| 4),
            None
        );
    }

    #[test]
    fn degenerate_repeat_guard_catches_single_token_stutter() {
        // n = 1: "gugugu" - the same token id four times in a row.
        assert_eq!(
            detect_degenerate_ngram_repeat(&[5, 5, 5, 5], 8, |_| 4),
            Some(DegenerateNgramRepeat {
                keep_len: 1,
                ngram_len: 1,
                repeats: 4,
            })
        );
        // Extra copies past the threshold still truncate to one occurrence.
        assert_eq!(
            detect_degenerate_ngram_repeat(&[9, 5, 5, 5, 5, 5], 8, |_| 4),
            Some(DegenerateNgramRepeat {
                keep_len: 2,
                ngram_len: 1,
                repeats: 5,
            })
        );
    }

    #[test]
    fn degenerate_repeat_guard_catches_multi_token_cycle() {
        // n = 3: a 3-token phrase repeated five times back to back.
        // ["感","觉","的"] x5 -> keep one occurrence (first 3 tokens).
        let tokens = [11, 12, 13, 11, 12, 13, 11, 12, 13, 11, 12, 13, 11, 12, 13];
        assert_eq!(
            detect_degenerate_ngram_repeat(&tokens, 8, |_| 4),
            Some(DegenerateNgramRepeat {
                keep_len: 3,
                ngram_len: 3,
                repeats: 5,
            })
        );
    }

    #[test]
    fn degenerate_repeat_guard_catches_field_shape_five_token_phrase() {
        // The observed field insert: a ~5-token CJK phrase (6 chars / 18 bytes)
        // repeated exactly 4 times back to back (72 bytes). R = 4 trips and
        // truncates to a single occurrence; the 2x case (36 bytes) must not.
        let phrase = [21, 22, 23, 24, 25];
        let mut x4 = Vec::new();
        for _ in 0..4 {
            x4.extend_from_slice(&phrase);
        }
        assert_eq!(
            detect_degenerate_ngram_repeat(&x4, 8, |_| 4),
            Some(DegenerateNgramRepeat {
                keep_len: 5,
                ngram_len: 5,
                repeats: 4,
            })
        );
        let mut x2 = Vec::new();
        for _ in 0..2 {
            x2.extend_from_slice(&phrase);
        }
        assert_eq!(detect_degenerate_ngram_repeat(&x2, 8, |_| 4), None);
    }

    #[test]
    fn degenerate_repeat_guard_covers_ngram_sizes_one_through_eight() {
        for n in 1..=8usize {
            // Build a distinct n-gram, then repeat it exactly the threshold.
            let ngram: Vec<u32> = (0..n as u32).map(|i| i + 100).collect();
            let mut tokens = Vec::new();
            for _ in 0..4 {
                tokens.extend_from_slice(&ngram);
            }
            assert_eq!(
                detect_degenerate_ngram_repeat(&tokens, 8, |_| 4),
                Some(DegenerateNgramRepeat {
                    keep_len: n,
                    ngram_len: n,
                    repeats: 4,
                }),
                "n-gram size {n} should trip and truncate to one cycle"
            );
        }
    }

    #[test]
    fn degenerate_repeat_guard_resets_on_interleaved_tail() {
        // A near-loop that is broken by a fresh token at the tail must not trip.
        let tokens = [1, 2, 1, 2, 1, 2, 1, 2, 9];
        assert_eq!(detect_degenerate_ngram_repeat(&tokens, 8, |_| 4), None);
    }

    /// The tier boundaries themselves: one below each length's bound must not
    /// trip, exactly at it must. Pins the numbers the production policy ships
    /// so a silent edit to one tier fails here.
    #[test]
    fn degenerate_repeat_guard_tiers_bound_each_cycle_length() {
        for (ngram_len, bound) in [(1usize, 8usize), (2, 6), (3, 12), (5, 12)] {
            let ngram: Vec<u32> = (0..ngram_len as u32).map(|i| i + 100).collect();
            let repeat = |times: usize| -> Vec<u32> {
                std::iter::repeat_n(ngram.as_slice(), times)
                    .flatten()
                    .copied()
                    .collect()
            };

            let just_under = repeat(bound - 1);
            assert_eq!(
                detect_degenerate_ngram_repeat(
                    &just_under,
                    MAX_REPEAT_NGRAM,
                    default_max_consecutive_ngram_repeats,
                ),
                None,
                "n={ngram_len}: {} cycles is one under the bound and must survive",
                bound - 1
            );

            let at_bound = repeat(bound);
            let hit = detect_degenerate_ngram_repeat(
                &at_bound,
                MAX_REPEAT_NGRAM,
                default_max_consecutive_ngram_repeats,
            )
            .unwrap_or_else(|| panic!("n={ngram_len}: {bound} cycles must trip"));
            assert_eq!(hit.ngram_len, ngram_len);
            assert_eq!(hit.repeats, bound);
            assert_eq!(hit.keep_len, ngram_len, "must keep exactly one cycle");
        }
    }

    /// Mandarin backchannel is what the flat bound of 4 was cutting: four to
    /// seven identical single-token chars ("对对对对", "嗯嗯嗯嗯") is speech,
    /// not a loop, and must reach the transcript intact.
    #[test]
    fn degenerate_repeat_guard_leaves_mandarin_backchannel_untouched() {
        for cycles in 3..=7usize {
            let tokens = vec![42u32; cycles];
            assert_eq!(
                detect_degenerate_ngram_repeat(
                    &tokens,
                    MAX_REPEAT_NGRAM,
                    default_max_consecutive_ngram_repeats,
                ),
                None,
                "{cycles} consecutive identical chars is human repetition"
            );
        }
        // A two-token cycle ("好的好的好的好的", "哈哈" x5) likewise.
        for cycles in 3..=5usize {
            let tokens: Vec<u32> = std::iter::repeat_n([7u32, 8u32].as_slice(), cycles)
                .flatten()
                .copied()
                .collect();
            assert_eq!(
                detect_degenerate_ngram_repeat(
                    &tokens,
                    MAX_REPEAT_NGRAM,
                    default_max_consecutive_ngram_repeats,
                ),
                None,
                "{cycles} two-token cycles is human repetition"
            );
        }
    }

    /// Clause-length cycles (9-64 token units) are the same degenerate shape:
    /// a locked loop of one phrase is not "a human repeating a sentence eight
    /// times running", so the scan cap must reach over them. The per-length
    /// bound (the flat 8 for 3+) is what still lets legitimate shorter human
    /// repetition survive.
    #[test]
    fn degenerate_repeat_guard_catches_clause_length_cycles() {
        for ngram_len in [9usize, 16, 32, 64] {
            let ngram: Vec<u32> = (0..ngram_len as u32).map(|i| i + 100).collect();
            let repeat = |times: usize| -> Vec<u32> {
                std::iter::repeat_n(ngram.as_slice(), times)
                    .flatten()
                    .copied()
                    .collect()
            };

            assert_eq!(
                detect_degenerate_ngram_repeat(
                    &repeat(11),
                    MAX_REPEAT_NGRAM,
                    default_max_consecutive_ngram_repeats,
                ),
                None,
                "n={ngram_len}: 11 cycles is one under the bound and must survive"
            );

            let hit = detect_degenerate_ngram_repeat(
                &repeat(12),
                MAX_REPEAT_NGRAM,
                default_max_consecutive_ngram_repeats,
            )
            .unwrap_or_else(|| panic!("n={ngram_len}: 12 cycles must trip"));
            assert_eq!(hit.ngram_len, ngram_len);
            assert_eq!(hit.repeats, 12);
            assert_eq!(hit.keep_len, ngram_len, "must keep exactly one cycle");
        }
    }

    /// The locked-loop field shape: healthy decode prefix, then the model locks
    /// onto one phrase and re-emits it until the budget. Whatever the copy
    /// count has stacked up, the guard truncates the tail to the prefix plus
    /// a single cycle.
    #[test]
    fn degenerate_repeat_guard_keeps_prefix_plus_one_cycle_on_a_locked_phrase_loop() {
        let prefix: Vec<u32> = (1..=40).collect();
        let ngram: Vec<u32> = (0..9u32).map(|i| i + 100).collect();
        let mut tokens = prefix.clone();
        for _ in 0..13 {
            tokens.extend_from_slice(&ngram);
        }

        let mut kept = prefix.clone();
        kept.extend_from_slice(&ngram);

        let hit = detect_degenerate_ngram_repeat(
            &tokens,
            MAX_REPEAT_NGRAM,
            default_max_consecutive_ngram_repeats,
        )
        .expect("13 locked 9-token cycles must trip");
        assert_eq!(hit.ngram_len, 9);
        assert_eq!(hit.repeats, 13);
        assert_eq!(
            &tokens[..hit.keep_len],
            &kept,
            "keep the prefix plus one cycle"
        );
    }

    /// Pin the scan edge: a cycle whose minimal period sits just above the cap
    /// is structurally out of scan range (an L-periodic loop is n-periodic
    /// only for n multiples of L). Its damage is still bounded by the token
    /// budget itself, so the cap is a scan-cost trade-off, not a safety bound.
    #[test]
    fn degenerate_repeat_guard_scan_cap_bounds_the_period_reached() {
        let ngram: Vec<u32> = (0..(MAX_REPEAT_NGRAM + 1) as u32)
            .map(|i| i + 100)
            .collect();
        let tokens: Vec<u32> = std::iter::repeat_n(ngram.as_slice(), 4)
            .flatten()
            .copied()
            .collect();
        assert_eq!(
            detect_degenerate_ngram_repeat(
                &tokens,
                MAX_REPEAT_NGRAM,
                default_max_consecutive_ngram_repeats,
            ),
            None,
            "a period above the cap is out of scan range"
        );
    }

    /// The safety argument the tiering rests on, made executable: an unbounded
    /// loop (what a real degenerate decode produces, since greedy argmax never
    /// escapes it) is truncated to the SAME prefix under the relaxed bound as
    /// under the original flat 4. Raising a bound cannot let a real loop
    /// through - it only delays the trip. If this ever fails, the relaxation
    /// is no longer free and the tiering must be revisited.
    #[test]
    fn relaxing_the_bound_keeps_the_same_prefix_on_an_unbounded_loop() {
        for ngram_len in 1..=MAX_REPEAT_NGRAM {
            let prefix: Vec<u32> = (0..7u32).collect();
            let ngram: Vec<u32> = (0..ngram_len as u32).map(|i| i + 100).collect();
            // Far past every bound, the way a real greedy loop runs to the cap.
            let mut tokens = prefix.clone();
            for _ in 0..64 {
                tokens.extend_from_slice(&ngram);
            }

            let strict = detect_degenerate_ngram_repeat(&tokens, MAX_REPEAT_NGRAM, |_| 4)
                .expect("flat bound of 4 trips on an unbounded loop");
            let tiered = detect_degenerate_ngram_repeat(
                &tokens,
                MAX_REPEAT_NGRAM,
                default_max_consecutive_ngram_repeats,
            )
            .expect("tiered bound trips on an unbounded loop");

            assert_eq!(
                &tokens[..strict.keep_len],
                &tokens[..tiered.keep_len],
                "n={ngram_len}: relaxed bound must keep a byte-identical prefix"
            );
        }
    }

    #[test]
    fn degenerate_repeat_guard_is_disabled_when_threshold_is_zero() {
        // Fail-safe: either bound at 0 disables the guard entirely.
        assert_eq!(
            detect_degenerate_ngram_repeat(&[5, 5, 5, 5, 5], 8, |_| 0),
            None
        );
        assert_eq!(
            detect_degenerate_ngram_repeat(&[5, 5, 5, 5, 5], 0, |_| 4),
            None
        );
    }

    #[test]
    fn guard_leaves_a_bounded_hook_run_intact_but_trips_a_longer_one() {
        // Nine cycles of a 6-token phrase (the coming-hook shape) stop on
        // their own inside the 3+ tier floor of 12 and must not trip;
        // thirteen cycles exceed it and trip, keeping the same
        // single-occurrence prefix either way.
        let mut nine: Vec<u32> = Vec::new();
        for _ in 0..9 {
            nine.extend_from_slice(&[5, 5, 5, 5, 5, 6]);
        }
        assert_eq!(
            detect_degenerate_ngram_repeat(
                &nine,
                MAX_REPEAT_NGRAM,
                default_max_consecutive_ngram_repeats
            ),
            None,
            "nine 6-cycles stop inside the 12 floor"
        );
        let mut thirteen: Vec<u32> = Vec::new();
        for _ in 0..13 {
            thirteen.extend_from_slice(&[5, 5, 5, 5, 5, 6]);
        }
        let tripped = detect_degenerate_ngram_repeat(
            &thirteen,
            MAX_REPEAT_NGRAM,
            default_max_consecutive_ngram_repeats,
        )
        .expect("thirteen 6-cycles exceed the 12 floor");
        assert_eq!(tripped.ngram_len, 6);
        assert_eq!(tripped.repeats, 13);
        assert_eq!(tripped.keep_len, 6);
    }

    #[test]
    fn seq2seq_greedy_decode_guard_terminates_a_degenerate_loop() {
        // Argmax would emit token 5 forever (EOT id 7 never appears) and today
        // hit the token cap with EotNotReachedBeforeMaxTokens. The guard must
        // instead finish with a single occurrence of the stuttered token.
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: vec![5; 10],
            logits_calls: 0,
        };
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(5, "gu")]));
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 10,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};

        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .expect("guard should finish the decode, not error out");

        // Truncated to the first occurrence of the loop cycle.
        assert_eq!(output.generated_tokens, vec![5]);
        assert_eq!(output.generated_probabilities.len(), 1);
        assert_eq!(output.text, "gu");
        // Tripped at the single-token cycle bound from the shared policy, so
        // no further steps. Asserting the policy value rather than a literal
        // keeps this test about "the driver stops at the bound", not about
        // what the bound currently is.
        assert_eq!(
            step_executor.logits_calls,
            default_max_consecutive_ngram_repeats(1)
        );
    }

    /// The clause-length counterpart: a decode locked onto a 9-token phrase.
    /// Without the scan reaching over 8-token cycles this runs to
    /// `max_generated_tokens` and reports `EotNotReachedBeforeMaxTokens` - the
    /// family then salvages the prefix with many verbatim copies of the cycle
    /// intact. The guard must instead end the decode on one cycle.
    #[test]
    fn seq2seq_greedy_decode_guard_terminates_a_clause_length_loop() {
        let cycle: Vec<u32> = (100..=108).collect();
        let pieces: [&str; 9] = ["a", "b", "c", "d", "e", "f", "g", "h", "i"];
        let mut sequence = Vec::new();
        for _ in 0..40 {
            sequence.extend_from_slice(&cycle);
        }
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 200,
            sequence,
            logits_calls: 0,
        };
        let mut table = BTreeMap::new();
        for (&token, piece) in cycle.iter().zip(pieces) {
            table.insert(token, piece);
        }
        let token_decoder = |token_ids: &[u32]| -> Result<String, Seq2SeqGreedyDecodeError> {
            let mut out = String::new();
            for token_id in token_ids {
                let Some(piece) = table.get(token_id) else {
                    return Err(Seq2SeqGreedyDecodeError::TokenizerDecodeFailed {
                        reason: format!("token {token_id} missing from synthetic decoder table"),
                    });
                };
                out.push_str(piece);
            }
            Ok(out)
        };
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 200,
            max_generated_tokens: 200,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};

        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .expect("guard should finish the decode, not error out");

        assert_eq!(
            output.stop_reason,
            Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard
        );
        // Truncated to a single occurrence of the 9-token cycle.
        assert_eq!(output.generated_tokens, cycle);
        assert_eq!(output.text, "abcdefghi");
        // Four full 9-token cycles at the 3+ tier bound.
        assert_eq!(
            step_executor.logits_calls,
            default_max_consecutive_ngram_repeats(9) * 9
        );
    }

    /// A family-declared relaxation lets a BOUNDED 3+ cycle run past the
    /// default 12-cycle trip and still complete: the tenma/ali/lobster sung-hook
    /// shape stops at 13-24 repeats, which is not a degenerate loop, and the
    /// default bound abandons every second of audio past the trip. With the
    /// relaxation declared, a 16-cycle 5-token hook decodes to its full text
    /// instead of being cut.
    #[test]
    fn relaxation_admits_a_bounded_hook_run_past_the_default_trip() {
        let cycle: Vec<u32> = vec![5, 5, 5, 5, 6];
        // 16 cycles: past the default 3+ bound of 12, inside the relaxed 24.
        let mut sequence = Vec::new();
        for _ in 0..16 {
            sequence.extend_from_slice(&cycle);
        }
        // The EOT token ends the decode cleanly after the hook.
        sequence.push(7);
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence,
            logits_calls: 0,
        };
        let token_decoder =
            synthetic_token_decoder(BTreeMap::from([(5, "tap"), (6, ","), (7, "")]));
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 200,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: Some(Seq2SeqRepeatGuardRelaxation {
                max_consecutive_repeats: 24,
                max_single_token_repeats: None,
                max_two_token_repeats: None,
                max_extra_steps: 256,
            }),
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};
        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .expect("relaxed bounded hook should decode, not cut");
        // The full hook survived: 16 cycles then the EOT, no truncation.
        assert_eq!(output.stop_reason, Seq2SeqGreedyDecodeStopReason::StopToken);
        assert_eq!(output.guard_trip_ngram_len, None);
        let mut expected = Vec::new();
        for _ in 0..16 {
            expected.extend_from_slice(&cycle);
        }
        assert_eq!(output.generated_tokens, expected);
    }

    /// The relaxation is budgeted: an UNBOUNDED 3+ loop still trips, and the
    /// extra steps it wastes are capped at `max_extra_steps` past the default
    /// trip point. With the default bound 12 and a 5-token cycle, the default
    /// trip lands at 12 cycles; a small budget forces the trip back near the
    /// default point rather than letting the relaxed 24-cycle bound run to 120
    /// tokens.
    #[test]
    fn relaxation_still_trips_an_unbounded_loop_within_its_budget() {
        let cycle: Vec<u32> = vec![5, 5, 5, 5, 6];
        // Far more cycles than any bound: a true runaway loop.
        let mut sequence = Vec::new();
        for _ in 0..200 {
            sequence.extend_from_slice(&cycle);
        }
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence,
            logits_calls: 0,
        };
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(5, "tap"), (6, ",")]));
        // A budget smaller than the default-to-relaxed detour (12 cycles * 5
        // tokens = 60): the budget expires before the relaxed bound of 24 is
        // reached, so the decode trips at the default-bound trip point plus the
        // budget, never at the full relaxed bound.
        let max_extra = 20usize;
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            // Generous cap so the guard, not the budget, ends the decode.
            max_generated_tokens: 1000,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: Some(Seq2SeqRepeatGuardRelaxation {
                max_consecutive_repeats: 24,
                max_single_token_repeats: None,
                max_two_token_repeats: None,
                max_extra_steps: max_extra,
            }),
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};
        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .expect("guard should finish the runaway decode, not error out");
        assert_eq!(
            output.stop_reason,
            Seq2SeqGreedyDecodeStopReason::DegenerateRepeatGuard
        );
        // Truncated to a single occurrence of the cycle (plus at most the
        // partial next cycle the budget allowed before the default bound
        // re-tripped). The key property: the runaway loop is bounded well short
        // of the full relaxed bound of 24 cycles (120 tokens).
        assert!(
            output.generated_tokens.len() <= cycle.len() * 2,
            "runaway loop must trip near the default point, got {} tokens",
            output.generated_tokens.len()
        );
        assert!(
            step_executor.logits_calls <= 12 * 5 + max_extra + 5,
            "runaway loop must trip within its budget, got {} steps",
            step_executor.logits_calls
        );
    }

    /// Step executor that emits a non-stop token every call and records how many
    /// times the driver entered `decode_step_logits`. Used to prove L1 cancel
    /// aborts at a token boundary well before `max_generated_tokens`.
    struct CountingNonStopStepExecutor {
        vocab_size: usize,
        token_id: u32,
        logits_calls: usize,
    }

    impl Seq2SeqGreedyDecodeStepExecutor for CountingNonStopStepExecutor {
        fn decode_step_logits(
            &mut self,
            _input: Seq2SeqGreedyDecodeStepInput<'_>,
        ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
            self.logits_calls = self.logits_calls.saturating_add(1);
            let token_idx = usize::try_from(self.token_id).expect("token fits usize");
            let mut logits = vec![-1000.0_f32; self.vocab_size];
            logits[token_idx] = 1000.0;
            Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
                logits,
                greedy_token_hint: None,
            })
        }
    }

    #[test]
    fn seq2seq_greedy_decode_cancels_at_token_boundary_when_control_requests_cancel() {
        use std::sync::Arc;
        use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
        use std::thread;
        use std::time::Duration;

        use crate::api::backend::TranscriptionControl;

        let max_generated_tokens = 64usize;
        let cancel_after_steps = 3usize;
        let control = Arc::new(TranscriptionControl::new());
        let (step_sender, step_receiver) = sync_channel::<usize>(0);
        let (continue_sender, continue_receiver) = sync_channel::<()>(0);

        let worker_control = Arc::clone(&control);
        let worker = thread::spawn(move || {
            let mut step_executor = CountingNonStopStepExecutor {
                vocab_size: 16,
                token_id: 1,
                logits_calls: 0,
            };
            // Wrap the counting executor so each successful step publishes the
            // observed call count to the shared atomic (the cancel thread
            // waits on that signal).
            struct PublishingExecutor<'a> {
                inner: &'a mut CountingNonStopStepExecutor,
                step_sender: &'a SyncSender<usize>,
                continue_receiver: &'a Receiver<()>,
            }
            impl Seq2SeqGreedyDecodeStepExecutor for PublishingExecutor<'_> {
                fn decode_step_logits(
                    &mut self,
                    input: Seq2SeqGreedyDecodeStepInput<'_>,
                ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError>
                {
                    let out = self.inner.decode_step_logits(input)?;
                    self.step_sender
                        .send(self.inner.logits_calls)
                        .expect("test coordinator receives every completed step");
                    self.continue_receiver
                        .recv()
                        .expect("test coordinator releases every completed step");
                    Ok(out)
                }
            }
            let mut publisher = PublishingExecutor {
                inner: &mut step_executor,
                step_sender: &step_sender,
                continue_receiver: &continue_receiver,
            };
            let token_decoder = synthetic_token_decoder(BTreeMap::from([(1, "a")]));
            let config = Seq2SeqGreedyDecodeConfig {
                initial_prompt_tokens: vec![42],
                eot_token_id: 7,
                stop_token_ids: Vec::new(),
                vocab_size: 16,
                max_generated_tokens,
                suppress_first_step_token_ids: Vec::new(),
                suppress_token_ids: Vec::new(),
                phrase_biases: Vec::new(),
                repeat_guard_relaxation: None,
            };
            let mut no_token_trace = |_: usize, _: u32, _: bool| {};
            let mut no_topk_trace = |_: usize, _: &[f32]| {};
            let result = run_seq2seq_greedy_decode_loop_v0(
                &config,
                &mut publisher,
                &token_decoder,
                &mut no_token_trace,
                &mut no_topk_trace,
                &worker_control,
                None,
                None,
            );
            (result, step_executor.logits_calls)
        });

        // Coordinate exact token boundaries rather than depending on host
        // scheduling speed under the full parallel workspace suite.
        for expected_step in 1..=cancel_after_steps {
            assert_eq!(
                step_receiver
                    .recv_timeout(Duration::from_secs(30))
                    .expect("decode must reach the coordinated token boundary"),
                expected_step
            );
            if expected_step == cancel_after_steps {
                control.request_cancel();
            }
            continue_sender
                .send(())
                .expect("decode worker must still be waiting at the boundary");
        }

        let (result, logits_calls) = worker.join().expect("decode worker");
        assert_eq!(
            result,
            Err(Seq2SeqGreedyDecodeError::Canceled),
            "active cancel must surface as typed Canceled"
        );
        assert!(
            logits_calls < max_generated_tokens,
            "cancel must abort well before the token budget: logits_calls={logits_calls} max={max_generated_tokens}"
        );
        // Poll is before each step, so after cancel the next loop iteration
        // returns without another decode_step_logits. Bound is loose so a slow
        // scheduler that lets a few extra steps slip through still passes.
        assert!(
            logits_calls == cancel_after_steps,
            "cancel at a coordinated token boundary must not execute another step: logits_calls={logits_calls}"
        );
    }

    #[test]
    fn seq2seq_greedy_decode_without_control_is_unchanged() {
        // Sanity: with no control installed the loop still runs to EOT as before.
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: vec![1, 2, 7],
            logits_calls: 0,
        };
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(1, "hel"), (2, "lo")]));
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};
        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .expect("no-control path stays successful");
        assert_eq!(output.text, "hello");
        assert_eq!(step_executor.logits_calls, 3);
    }

    #[test]
    fn greedy_loop_reports_postprocessed_unstable_prefixes_before_eot() {
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: vec![1, 2, 7],
            logits_calls: 0,
        };
        let token_decoder_table = BTreeMap::from([(1_u32, "/sil"), (2_u32, " hello")]);
        let decode_text_token_ids = move |token_ids: &[u32]| {
            let mut out = String::new();
            for token_id in token_ids {
                out.push_str(token_decoder_table.get(token_id).copied().unwrap_or("?"));
            }
            Ok::<String, Seq2SeqGreedyDecodeError>(out)
        };
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};
        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed_for_observer = std::sync::Arc::clone(&observed);
        let observer = UnstableDecodeTextObserver::new(move |text: &str| {
            observed_for_observer
                .lock()
                .expect("unstable observations")
                .push(text.to_string());
        });

        let output = run_seq2seq_greedy_decode_loop_with_adapter_v0(
            &config,
            &mut step_executor,
            &decode_text_token_ids,
            &|text| {
                crate::models::decode_policy_component_registry::apply_seq2seq_text_postprocess(
                    crate::models::decode_policy_component_registry::BuiltinDecodePolicySeq2SeqTextPostprocessKind::FunAsrNanoStripControlMarkersV0,
                    &text,
                )
            },
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            Some(&observer),
        )
        .unwrap();

        assert_eq!(output.text, "hello");
        assert_eq!(
            *observed.lock().expect("unstable observations"),
            vec!["hello".to_string()]
        );
    }

    #[test]
    fn greedy_loop_emits_each_new_displayable_prefix_before_the_final_text() {
        let mut step_executor = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: vec![1, 2, 7],
            logits_calls: 0,
        };
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(1, "he"), (2, "llo")]));
        let config = Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![42],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size: 16,
            max_generated_tokens: 8,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        };
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};
        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed_for_observer = std::sync::Arc::clone(&observed);
        let observer = UnstableDecodeTextObserver::new(move |text: &str| {
            observed_for_observer
                .lock()
                .expect("unstable observations")
                .push(text.to_string());
        });
        let output = run_seq2seq_greedy_decode_loop_with_adapter_v0(
            &config,
            &mut step_executor,
            &token_decoder,
            &|text| text,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            Some(&observer),
        )
        .unwrap();

        assert_eq!(output.generated_tokens, vec![1, 2]);
        assert_eq!(output.text, "hello");
        assert_eq!(
            *observed.lock().expect("unstable observations"),
            vec!["he".to_string(), "hello".to_string()]
        );
    }
    #[test]
    fn speculative_batches_never_exceed_the_generation_budget() {
        let target = vec![1, 2, 3, 4, 5, 7, 7, 7];
        let mut executor = SyntheticSpeculativeExecutor {
            target,
            vocab_size: 16,
            draft_len: 3,
            corrupt_at: None,
            logits_calls: 0,
            speculative_calls: 0,
        };
        let config = speculative_config(16, 3);
        let token_decoder = synthetic_token_decoder(BTreeMap::from([
            (1, "a"),
            (2, "b"),
            (3, "c"),
            (4, "d"),
            (5, "e"),
        ]));
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};
        let error = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .expect_err("budget must end the decode");
        match error {
            Seq2SeqGreedyDecodeError::EotNotReachedBeforeMaxTokens {
                generated_tokens, ..
            } => assert_eq!(generated_tokens.len(), 3),
            other => panic!("unexpected error {other:?}"),
        }
    }

    #[test]
    fn speculative_rows_trip_the_same_guard_as_scalar_steps() {
        // A degenerate single-token loop must be cut at the same length whether
        // the rows arrive one at a time or in a verified batch: the guard sees
        // every accepted token in order either way.
        let sequence = vec![5u32; 40];
        let config = speculative_config(16, 40);
        let token_decoder = synthetic_token_decoder(BTreeMap::from([(5, "gu")]));
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};
        let control = std::sync::Arc::new(crate::api::backend::TranscriptionControl::new());

        let mut scalar = SyntheticStepExecutor {
            vocab_size: 16,
            sequence: sequence.clone(),
            logits_calls: 0,
        };
        let scalar_output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut scalar,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &control,
            None,
            None,
        )
        .expect("scalar decode");

        let mut speculative = SyntheticSpeculativeExecutor {
            target: sequence,
            vocab_size: 16,
            draft_len: 2,
            corrupt_at: None,
            logits_calls: 0,
            speculative_calls: 0,
        };
        let speculative_output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut speculative,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &control,
            None,
            None,
        )
        .expect("speculative decode");

        assert_eq!(
            scalar_output.generated_tokens,
            speculative_output.generated_tokens
        );
        assert_eq!(scalar_output.stop_reason, speculative_output.stop_reason);
        assert_eq!(
            scalar_output.guard_trip_ngram_len,
            speculative_output.guard_trip_ngram_len
        );
        assert!(speculative.speculative_calls > 0);
    }

    /// Speculative executor for the driver tests: each round proposes the next
    /// `draft_len` tokens of `target` and hands back one target row per
    /// proposal plus the bonus row. `corrupt_at` makes one proposed token
    /// disagree with its row so the rejection path is exercised.
    struct SyntheticSpeculativeExecutor {
        target: Vec<u32>,
        vocab_size: usize,
        draft_len: usize,
        corrupt_at: Option<usize>,
        logits_calls: usize,
        speculative_calls: usize,
    }

    impl SyntheticSpeculativeExecutor {
        fn one_hot(&self, token: u32) -> Seq2SeqGreedyDecodeStepLogitsOutput {
            let mut logits = vec![-1000.0_f32; self.vocab_size];
            logits[token as usize] = 1000.0;
            Seq2SeqGreedyDecodeStepLogitsOutput {
                logits,
                greedy_token_hint: None,
            }
        }
    }

    impl Seq2SeqGreedyDecodeStepExecutor for SyntheticSpeculativeExecutor {
        fn decode_step_logits(
            &mut self,
            input: Seq2SeqGreedyDecodeStepInput<'_>,
        ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
            self.logits_calls += 1;
            let token = self.target[input.generated_tokens.len()];
            Ok(self.one_hot(token))
        }

        fn decode_step_speculative(
            &mut self,
            input: Seq2SeqGreedyDecodeStepInput<'_>,
        ) -> Result<Option<Seq2SeqGreedyDecodeSpeculativeBatch>, Seq2SeqGreedyDecodeError> {
            if input.generated_tokens.is_empty() {
                // No pending row to draft from on the very first step.
                return Ok(None);
            }
            self.speculative_calls += 1;
            let start = input.generated_tokens.len();
            let mut drafted = Vec::new();
            let mut rows = Vec::new();
            for offset in 0..self.draft_len {
                let token = self.target[start + offset];
                drafted.push(token);
                rows.push(self.one_hot(token));
            }
            // The bonus row is the target's next token after the drafts.
            rows.push(self.one_hot(self.target[start + self.draft_len]));
            if self.speculative_calls == 1
                && let Some(index) = self.corrupt_at
                && index < drafted.len()
            {
                // The row disagrees with its draft: the driver rejects it.
                rows[index] = self.one_hot(10);
            }
            Ok(Some(Seq2SeqGreedyDecodeSpeculativeBatch { rows, drafted }))
        }
    }

    fn speculative_config(
        vocab_size: usize,
        max_generated_tokens: usize,
    ) -> Seq2SeqGreedyDecodeConfig {
        Seq2SeqGreedyDecodeConfig {
            initial_prompt_tokens: vec![40, 41],
            eot_token_id: 7,
            stop_token_ids: Vec::new(),
            vocab_size,
            max_generated_tokens,
            suppress_first_step_token_ids: Vec::new(),
            suppress_token_ids: Vec::new(),
            phrase_biases: Vec::new(),
            repeat_guard_relaxation: None,
        }
    }

    #[test]
    fn speculative_batch_generates_every_accepted_row() {
        let target = vec![1, 2, 3, 4, 5, 7, 7, 7, 7, 7];
        let mut executor = SyntheticSpeculativeExecutor {
            target: target.clone(),
            vocab_size: 16,
            draft_len: 2,
            corrupt_at: None,
            logits_calls: 0,
            speculative_calls: 0,
        };
        let config = speculative_config(16, 8);
        let token_decoder = synthetic_token_decoder(BTreeMap::from([
            (1, "a"),
            (2, "b"),
            (3, "c"),
            (4, "d"),
            (5, "e"),
        ]));
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};
        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .expect("speculative decode");
        assert_eq!(output.generated_tokens, vec![1, 2, 3, 4, 5]);
        assert_eq!(output.stop_reason, Seq2SeqGreedyDecodeStopReason::StopToken);
        // One prefill-style single step (the empty-prompt guard) plus rounds.
        assert!(
            executor.speculative_calls >= 2,
            "rounds {}",
            executor.speculative_calls
        );
    }

    #[test]
    fn speculative_rejection_stops_the_batch_and_keeps_the_correction() {
        // The row for the second draft selects 10 instead of the proposed 3.
        let target = vec![1, 2, 3, 4, 5, 7, 7, 7, 7, 7];
        let mut executor = SyntheticSpeculativeExecutor {
            target: target.clone(),
            vocab_size: 16,
            draft_len: 2,
            corrupt_at: Some(1),
            logits_calls: 0,
            speculative_calls: 0,
        };
        let config = speculative_config(16, 8);
        let token_decoder = synthetic_token_decoder(BTreeMap::from([
            (1, "a"),
            (2, "b"),
            (3, "c"),
            (4, "d"),
            (5, "e"),
            (10, "x"),
        ]));
        let mut no_token_trace = |_: usize, _: u32, _: bool| {};
        let mut no_topk_trace = |_: usize, _: &[f32]| {};
        let output = run_seq2seq_greedy_decode_loop_v0(
            &config,
            &mut executor,
            &token_decoder,
            &mut no_token_trace,
            &mut no_topk_trace,
            &std::sync::Arc::new(crate::api::backend::TranscriptionControl::new()),
            None,
            None,
        )
        .expect("speculative decode");
        // 1 accepted, then the correction 10 (the draft 3 is dropped); the
        // single-token path resumes from the correction.
        assert_eq!(output.generated_tokens, vec![1, 2, 10, 4, 5]);
    }
}
