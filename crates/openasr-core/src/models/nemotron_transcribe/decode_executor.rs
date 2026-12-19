//! Nemotron-transcribe decode-step executors: wire the recurrent
//! `decoder_graph::NemotronTranscribeDecoderRuntime` (Mamba-2/MoE/attention
//! trunk with a resident KV span) into the shared greedy-decode driver.
//! This module never picks a token itself; `decode_step_logits` only returns
//! a logits row, and the shared driver owns argmax, suppression, stop-token,
//! and the degenerate-loop guard.
//!
//! Prompt layout: `[prefix tokens][audio rows][suffix tokens]`. The prefix
//! and suffix are text rows gathered from the mmap'd embedding table; the
//! audio rows are the PE encoder's `fusion.proj` output (2688-dim), spliced
//! in at the `<|audio|>` locator position. The token-id sequence passed to
//! the shared driver uses placeholder ids in the audio range (never read:
//! the executor embeds from `initial_audio_embeddings` directly).

use crate::ggml_runtime::GgmlSelectionEvidenceRef;
use crate::models::mapped_token_embedding::{MappedTokenEmbeddingError, MappedTokenEmbeddingTable};
use crate::models::seq2seq_greedy_decode::{
    Seq2SeqGreedyDecodeError, Seq2SeqGreedyDecodeSpeculativeBatch, Seq2SeqGreedyDecodeStepExecutor,
    Seq2SeqGreedyDecodeStepInput, Seq2SeqGreedyDecodeStepLogitsOutput,
};

/// Deterministic splitmix64 stream for the temperature ladder's sampled rounds.
struct NemotronLadderRng {
    state: u64,
}

impl NemotronLadderRng {
    fn next_unit_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        value ^= value >> 31;
        let unit = (value >> 11) as f64 * (1.0f64 / (1u64 << 53) as f64);
        (unit as f32 + 1.0e-6).min(1.0f32 - 1.0e-7)
    }
    fn gumbel(&mut self) -> f32 {
        -(-self.next_unit_f32().ln()).ln()
    }
}

/// Gumbel-max sampling reduces to argmax over `logit / T + Gumbel(0,1)`, so the
/// shared driver's argmax samples from softmax(logits/T) with no driver change.
fn temper_logits(rng: &mut NemotronLadderRng, temperature: f32, logits: Vec<f32>) -> Vec<f32> {
    if temperature <= 0.0 {
        return logits;
    }
    let inv_temperature = 1.0f32 / temperature;
    logits
        .into_iter()
        .map(|logit| logit * inv_temperature + rng.gumbel())
        .collect()
}

use super::decoder_graph::{
    MambaStateSnapshot, NemotronTranscribeDecoderError, NemotronTranscribeDecoderRuntime,
};

fn map_step_error(
    step_index: usize,
    label: &'static str,
) -> impl Fn(NemotronTranscribeDecoderError) -> Seq2SeqGreedyDecodeError {
    move |error| Seq2SeqGreedyDecodeError::DecoderStepFailed {
        reason: format!("nemotron-transcribe {label} decoder step {step_index}: {error}"),
    }
}

fn map_embedding_error(
    step_index: usize,
) -> impl Fn(MappedTokenEmbeddingError) -> Seq2SeqGreedyDecodeError {
    move |error| Seq2SeqGreedyDecodeError::DecoderStepFailed {
        reason: format!(
            "nemotron-transcribe decoder step {step_index} token embedding gather failed: {error}"
        ),
    }
}

/// Most MTP draft tokens one speculative round may chain. The actual count is
/// adaptive: it grows after a fully accepted round and drops back on a reject.
const NEMOTRON_MTP_MAX_DRAFTS: usize = 3;

/// One in-flight speculative round. The trunk has already been advanced over
/// `fed_tokens`, so the next driver call reconciles what the driver kept
/// against this record before any further model work.
struct SpeculativeRound {
    /// Absolute KV position before the verify batch (where `fed_tokens[0]`
    /// writes); the Mamba snapshot is taken at this state.
    base_positions: usize,
    /// `generated_tokens.len()` when the round was created.
    base_generated: usize,
    /// Tokens the verify forward consumed: the driver-selected token plus the
    /// MTP drafts.
    fed_tokens: Vec<u32>,
    /// The embedding rows fed to the verify forward, parallel to `fed_tokens`.
    /// Kept so a rejected round can replay its accepted prefix after the
    /// Mamba snapshot is restored (the state is recurrent, so restoring the
    /// snapshot alone would drop the accepted tokens' contribution).
    fed_embeddings: Vec<f32>,
    /// MTP drafts, compared against rows `0..drafted.len()`.
    drafted: Vec<u32>,
    snapshot: MambaStateSnapshot,
    /// Verify output, row-major: `fed_tokens.len()` rows each.
    logits_rows: Vec<f32>,
    hidden_rows: Vec<f32>,
}

/// Resident decode session. Owns the runtime once the executor checks it
/// out; `prefill` embeds the audio-spliced prompt and seeds both the KV
/// span and the mamba recurrent state (zeroed first).
pub(crate) struct NemotronTranscribeDecodeSession {
    runtime: NemotronTranscribeDecoderRuntime,
    last_evidence: Option<GgmlSelectionEvidenceRef>,
    round: Option<SpeculativeRound>,
    /// Adaptive MTP chain length (drafts per round).
    draft_length: usize,
    drafts_accepted: u64,
    drafts_proposed: u64,
}

impl NemotronTranscribeDecodeSession {
    pub(crate) fn new(runtime: NemotronTranscribeDecoderRuntime) -> Self {
        Self {
            runtime,
            last_evidence: None,
            round: None,
            draft_length: 1,
            drafts_accepted: 0,
            drafts_proposed: 0,
        }
    }

    /// Prefill `t` already-materialized embedding rows (2688 floats each,
    /// row-major) and return the last position's logits.
    pub(crate) fn prefill(
        &mut self,
        embeddings: &[f32],
        t: usize,
    ) -> Result<Vec<f32>, NemotronTranscribeDecoderError> {
        self.round = None;
        let (logits, evidence) = self.runtime.prefill(embeddings, t)?;
        self.last_evidence = evidence;
        Ok(logits)
    }

    pub(crate) fn decode_step(
        &mut self,
        embedding: &[f32],
    ) -> Result<Vec<f32>, NemotronTranscribeDecoderError> {
        let (logits, evidence) = self.runtime.decode_step(embedding)?;
        self.last_evidence = evidence;
        Ok(logits)
    }

    pub(crate) fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.last_evidence.take()
    }

    pub(crate) fn cached_positions(&self) -> usize {
        self.runtime.cached_positions()
    }

    fn mtp_available(&self) -> bool {
        self.runtime.mtp_enabled()
    }

    fn last_hidden(&self) -> &[f32] {
        self.runtime.last_hidden()
    }

    /// Rows one verify batch may carry, bounded by the KV span left and the
    /// adaptive draft length.
    fn max_speculative_rows(&self) -> usize {
        (1 + self.draft_length)
            .min(1 + NEMOTRON_MTP_MAX_DRAFTS)
            .min(self.runtime.remaining_kv_positions())
    }

    fn mtp_draft(
        &mut self,
        hidden: &[f32],
        embedding: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), NemotronTranscribeDecoderError> {
        self.runtime.mtp_draft_step(hidden, embedding)
    }

    fn mtp_reset_round(&mut self) {
        self.runtime.mtp_reset_round();
    }

    /// Run one batched trunk forward over `embeddings` after snapshotting the
    /// Mamba state. The round record keeps the rows for reconciliation.
    fn verify_batch(
        &mut self,
        embeddings: &[f32],
        fed_tokens: Vec<u32>,
        drafted: Vec<u32>,
        base_generated: usize,
    ) -> Result<(), NemotronTranscribeDecoderError> {
        let rows = fed_tokens.len();
        let snapshot = self.runtime.snapshot_mamba_state()?;
        let base_positions = self.runtime.cached_positions();
        let (logits_rows, hidden_rows, evidence) = self.runtime.decode_rows(embeddings, rows)?;
        self.last_evidence = evidence;
        self.round = Some(SpeculativeRound {
            base_positions,
            base_generated,
            fed_tokens,
            fed_embeddings: embeddings.to_vec(),
            drafted,
            snapshot,
            logits_rows,
            hidden_rows,
        });
        Ok(())
    }

    /// Reconcile an outstanding round with the tokens the driver kept. Called
    /// at the start of every decode step, before the incremental-order check:
    /// after this the session is exactly one position behind `generated`.
    fn reconcile_round(&mut self, generated: &[u32]) -> Result<(), NemotronTranscribeDecoderError> {
        let Some(round) = self.round.take() else {
            return Ok(());
        };
        // The MTP chain's KV is round-local by design; nothing to restore.
        self.mtp_reset_round();
        let hidden = round.hidden_rows.len() / round.fed_tokens.len();
        let reconciliation = reconcile_round_plan(
            round.base_positions,
            round.base_generated,
            round.fed_tokens.len(),
            generated.len(),
        );
        let consumed = reconciliation.consumed;
        if reconciliation.fully_accepted {
            let row = round.fed_tokens.len() - 1;
            self.runtime
                .set_last_hidden(&row_of(&round.hidden_rows, hidden, row));
            self.drafts_accepted += round.drafted.len() as u64;
            self.draft_length = (self.draft_length + 1).min(NEMOTRON_MTP_MAX_DRAFTS);
        } else {
            // Positions kept: the driver-selected token that opened the batch
            // plus every draft accepted before the rejection.
            self.runtime.restore_mamba_state(&round.snapshot)?;
            // The Mamba state is recurrent: restoring the snapshot drops the
            // accepted prefix's contribution, so replay that prefix from the
            // snapshot before continuing. Replay one row per graph so the
            // rebuilt state cannot depend on a batched scan.
            for row in 0..consumed {
                let start = row * hidden;
                let _ = self
                    .runtime
                    .decode_rows(&round.fed_embeddings[start..start + hidden], 1)?;
            }
            self.last_evidence = None;
            self.runtime
                .truncate_positions(reconciliation.committed_positions);
            if consumed > 0 {
                let row = consumed - 1;
                self.runtime
                    .set_last_hidden(&row_of(&round.hidden_rows, hidden, row));
            }
            self.drafts_accepted += consumed.saturating_sub(1) as u64;
            self.draft_length = 1;
        }
        self.drafts_proposed += round.drafted.len() as u64;
        if std::env::var_os("OPENASR_NEMOTRON_MTP_DEBUG").is_some() {
            eprintln!(
                "openasr_nemotron_mtp stage=reconcile base_positions={} base_generated={} fed_rows={} generated_len={} consumed={consumed} committed={} full={}",
                round.base_positions,
                round.base_generated,
                round.fed_tokens.len(),
                generated.len(),
                reconciliation.committed_positions,
                reconciliation.fully_accepted,
            );
        }
        crate::stage_timing::log_detail_event(
            "nemotron_mtp",
            format_args!(
                "stage=speculation rows={} drafts={} consumed={consumed} accepted_total={} draft_length={}",
                round.fed_tokens.len(),
                round.drafted.len(),
                self.drafts_accepted,
                self.draft_length,
            ),
        );
        Ok(())
    }
}

/// What one speculative round left committed once the driver stopped consuming
/// its rows. `consumed` rows were kept (the first token plus accepted drafts),
/// so `committed_positions = base_positions + consumed`; the row that ended the
/// batch, when it was a rejection, is the correction token and has NOT been fed
/// yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RoundReconciliation {
    consumed: usize,
    fully_accepted: bool,
    committed_positions: usize,
}

fn reconcile_round_plan(
    base_positions: usize,
    base_generated: usize,
    fed_rows: usize,
    generated_len: usize,
) -> RoundReconciliation {
    let consumed = generated_len.saturating_sub(base_generated).min(fed_rows);
    RoundReconciliation {
        consumed,
        fully_accepted: consumed >= fed_rows,
        committed_positions: base_positions + consumed,
    }
}

/// One `width`-wide row out of a row-major buffer. The end bound is explicit
/// so a partially consumed round can never slice the remaining rows by
/// accident.
fn row_of(rows: &[f32], width: usize, index: usize) -> Vec<f32> {
    rows[index * width..(index + 1) * width].to_vec()
}

/// Assert the shared greedy driver calls us in the strict order the
/// incremental session assumes: step 0 with no generated tokens (prefill
/// covers the whole prompt), then exactly one new token per step.
fn incremental_new_token(
    session: &NemotronTranscribeDecodeSession,
    prompt_len: usize,
    input: &Seq2SeqGreedyDecodeStepInput<'_>,
) -> Result<u32, Seq2SeqGreedyDecodeError> {
    let expected_cached = prompt_len + input.generated_tokens.len().saturating_sub(1);
    let new_token = input.generated_tokens.last().copied();
    match new_token {
        Some(token) if session.cached_positions() == expected_cached => Ok(token),
        _ => Err(Seq2SeqGreedyDecodeError::DecoderStepFailed {
            reason: format!(
                "nemotron-transcribe decoder step {} out of incremental order: cached {} positions, \
                 {} generated tokens, prompt {prompt_len}",
                input.step_index,
                session.cached_positions(),
                input.generated_tokens.len(),
            ),
        }),
    }
}

/// Expand the `[prefix][audio rows][suffix]` prompt into embedding rows into
/// a caller-owned buffer. The recovery ladder reuses
/// one scratch across all sampled rounds, so the large prompt-embedding row
/// is allocated once per slice instead of once per decode pass.
pub(crate) fn materialize_audio_prompt_embeddings_into(
    embedding_table: &MappedTokenEmbeddingTable,
    prefix_ids: &[u32],
    audio_embeddings: &[f32],
    suffix_ids: &[u32],
    hidden: usize,
    out: &mut Vec<f32>,
) -> Result<(), Seq2SeqGreedyDecodeError> {
    out.clear();
    out.reserve((prefix_ids.len() + audio_embeddings.len() / hidden + suffix_ids.len()) * hidden);
    let prefix = embedding_table
        .gather_rows(prefix_ids)
        .map_err(map_embedding_error(0))?;
    out.extend_from_slice(&prefix);
    out.extend_from_slice(audio_embeddings);
    let suffix = embedding_table
        .gather_rows(suffix_ids)
        .map_err(map_embedding_error(0))?;
    out.extend_from_slice(&suffix);
    Ok(())
}

/// Reusable per-slice scratch for the decode ladder. Owned by the caller so
/// every sampled round writes into the same allocation.
#[derive(Debug, Default)]
pub(crate) struct NemotronDecodeScratch {
    prompt_embeddings: Vec<f32>,
}

/// Keep-quantized audio-prompt step executor. The session's runner, weight
/// context, and resident arenas are already built; this only materializes
/// the per-request audio prompt and drives the decode.
pub(crate) struct NemotronTranscribeResidentAudioDecodeStepExecutor<'s> {
    session: &'s mut NemotronTranscribeDecodeSession,
    embedding_table: &'s MappedTokenEmbeddingTable,
    prefix_ids: &'s [u32],
    suffix_ids: &'s [u32],
    initial_audio_embeddings: &'s [f32],
    prompt_scratch: &'s mut NemotronDecodeScratch,
    hidden: usize,
    prompt_len: usize,
    prefilled: bool,
    temperature: f32,
    rng: NemotronLadderRng,
}

impl<'s> NemotronTranscribeResidentAudioDecodeStepExecutor<'s> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        session: &'s mut NemotronTranscribeDecodeSession,
        embedding_table: &'s MappedTokenEmbeddingTable,
        prefix_ids: &'s [u32],
        suffix_ids: &'s [u32],
        initial_audio_embeddings: &'s [f32],
        prompt_scratch: &'s mut NemotronDecodeScratch,
        hidden: usize,
        prompt_len: usize,
        temperature: f32,
        sample_seed: u64,
    ) -> Self {
        Self {
            session,
            embedding_table,
            prefix_ids,
            suffix_ids,
            initial_audio_embeddings,
            prompt_scratch,
            hidden,
            prompt_len,
            prefilled: false,
            temperature,
            rng: NemotronLadderRng { state: sample_seed },
        }
    }
}

impl Seq2SeqGreedyDecodeStepExecutor for NemotronTranscribeResidentAudioDecodeStepExecutor<'_> {
    fn decode_step_logits(
        &mut self,
        input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Seq2SeqGreedyDecodeStepLogitsOutput, Seq2SeqGreedyDecodeError> {
        if self.prefilled {
            // A speculative round advanced the model over drafts the driver may
            // not have kept; reconcile before the incremental-order check.
            self.session
                .reconcile_round(input.generated_tokens)
                .map_err(map_step_error(input.step_index, "speculation reconcile"))?;
            let new_token = incremental_new_token(self.session, self.prompt_len, &input)?;
            let embedding = self
                .embedding_table
                .gather_rows(&[new_token])
                .map_err(map_embedding_error(input.step_index))?;
            let logits = self
                .session
                .decode_step(&embedding)
                .map_err(map_step_error(input.step_index, "audio"))?;
            return Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
                logits: temper_logits(&mut self.rng, self.temperature, logits),
                greedy_token_hint: None,
            });
        }

        if input.initial_prompt_tokens.len() != self.prompt_len {
            return Err(Seq2SeqGreedyDecodeError::DecoderStepFailed {
                reason: format!(
                    "nemotron-transcribe initial prompt length changed before prefill: {} != {}",
                    input.initial_prompt_tokens.len(),
                    self.prompt_len
                ),
            });
        }
        materialize_audio_prompt_embeddings_into(
            self.embedding_table,
            self.prefix_ids,
            self.initial_audio_embeddings,
            self.suffix_ids,
            self.hidden,
            &mut self.prompt_scratch.prompt_embeddings,
        )?;
        let logits = self
            .session
            .prefill(
                &self.prompt_scratch.prompt_embeddings,
                input.initial_prompt_tokens.len(),
            )
            .map_err(map_step_error(input.step_index, "prefill"))?;
        self.prefilled = true;
        Ok(Seq2SeqGreedyDecodeStepLogitsOutput {
            logits: temper_logits(&mut self.rng, self.temperature, logits),
            greedy_token_hint: None,
        })
    }

    fn decode_step_speculative(
        &mut self,
        input: Seq2SeqGreedyDecodeStepInput<'_>,
    ) -> Result<Option<Seq2SeqGreedyDecodeSpeculativeBatch>, Seq2SeqGreedyDecodeError> {
        if !self.prefilled {
            return Ok(None);
        }
        self.session
            .reconcile_round(input.generated_tokens)
            .map_err(map_step_error(input.step_index, "speculation reconcile"))?;
        // Only exact greedy rounds speculate: the sampled path applies Gumbel
        // noise per step and speculation would reorder that stream.
        if self.temperature > 0.0 || !self.session.mtp_available() {
            return Ok(None);
        }
        let last = incremental_new_token(self.session, self.prompt_len, &input)?;
        let max_rows = self.session.max_speculative_rows();
        if max_rows < 2 {
            return Ok(None);
        }
        // Chain MTP drafts: each pass consumes the previous hidden state and the
        // embedding of the last token, and produces the next draft.
        let mut hidden = self.session.last_hidden().to_vec();
        let mut fed = vec![last];
        let mut drafted = Vec::new();
        self.session.mtp_reset_round();
        while fed.len() < max_rows {
            let token = *fed.last().expect("non-empty");
            let embedding = self
                .embedding_table
                .gather_rows(&[token])
                .map_err(map_embedding_error(input.step_index))?;
            let (logits, next_hidden) = self
                .session
                .mtp_draft(&hidden, &embedding)
                .map_err(map_step_error(input.step_index, "mtp draft"))?;
            let next = argmax_token(&logits);
            drafted.push(next);
            fed.push(next);
            hidden = next_hidden;
        }
        if drafted.is_empty() {
            return Ok(None);
        }
        // One batched trunk forward over the whole candidate prefix.
        let mut embeddings = Vec::with_capacity(fed.len() * self.hidden);
        for token in &fed {
            embeddings.extend(
                self.embedding_table
                    .gather_rows(&[*token])
                    .map_err(map_embedding_error(input.step_index))?,
            );
        }
        let base_generated = input.generated_tokens.len();
        self.session
            .verify_batch(&embeddings, fed, drafted, base_generated)
            .map_err(map_step_error(input.step_index, "mtp verify"))?;
        let round = self.session.round.as_ref().expect("round just stored");
        if std::env::var_os("OPENASR_NEMOTRON_MTP_DEBUG").is_some() {
            eprintln!(
                "openasr_nemotron_mtp stage=round step_index={} base_generated={} base_positions={} fed={:?} drafted={:?}",
                input.step_index,
                round.base_generated,
                round.base_positions,
                round.fed_tokens,
                round.drafted,
            );
        }
        let vocab = round.logits_rows.len() / round.fed_tokens.len();
        let rows = (0..round.fed_tokens.len())
            .map(|row| Seq2SeqGreedyDecodeStepLogitsOutput {
                logits: round.logits_rows[row * vocab..(row + 1) * vocab].to_vec(),
                greedy_token_hint: None,
            })
            .collect();
        let drafted = round.drafted.clone();
        Ok(Some(Seq2SeqGreedyDecodeSpeculativeBatch { rows, drafted }))
    }

    fn take_compute_evidence(&mut self) -> Option<GgmlSelectionEvidenceRef> {
        self.session.take_compute_evidence()
    }
}

/// Argmax over a raw draft logit row; ties keep the lowest index like the
/// driver's selection.
fn argmax_token(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (index, value) in logits.iter().copied().enumerate() {
        if value > logits[best] {
            best = index;
        }
    }
    u32::try_from(best).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speculative_reconciliation_keeps_exactly_the_accepted_prefix() {
        // base=100 positions committed, 10 tokens generated when the round
        // opened, 3 rows fed as [d1, d2, d3].
        let full = reconcile_round_plan(100, 10, 3, 13);
        assert_eq!(
            full,
            RoundReconciliation {
                consumed: 3,
                fully_accepted: true,
                committed_positions: 103,
            }
        );
        // First draft rejected: only d1 stayed; the correction token is
        // generated but not fed, so the committed prefix is one row.
        let first = reconcile_round_plan(100, 10, 3, 11);
        assert_eq!(
            first,
            RoundReconciliation {
                consumed: 1,
                fully_accepted: false,
                committed_positions: 101,
            }
        );
        // Second draft rejected: d1 + one accepted draft.
        let second = reconcile_round_plan(100, 10, 3, 12);
        assert_eq!(
            second,
            RoundReconciliation {
                consumed: 2,
                fully_accepted: false,
                committed_positions: 102,
            }
        );
    }

    #[test]
    fn row_extraction_stops_at_the_requested_row() {
        let rows = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(row_of(&rows, 2, 0), vec![1.0, 2.0]);
        assert_eq!(row_of(&rows, 2, 1), vec![3.0, 4.0]);
        assert_eq!(row_of(&rows, 2, 2), vec![5.0, 6.0]);
    }

    #[test]
    fn zero_temperature_leaves_logits_untouched() {
        let mut rng = NemotronLadderRng { state: 7 };
        let logits = vec![1.0, 3.0, -2.0];
        assert_eq!(temper_logits(&mut rng, 0.0, logits.clone()), logits);
    }

    #[test]
    fn tempering_is_deterministic_for_a_seed() {
        let row = vec![1.0, 1.05, 0.4];
        let mut a = NemotronLadderRng { state: 42 };
        let mut b = NemotronLadderRng { state: 42 };
        assert_eq!(
            temper_logits(&mut a, 0.7, row.clone()),
            temper_logits(&mut b, 0.7, row)
        );
    }

    #[test]
    fn a_ladder_seed_can_break_an_argmax_tie() {
        let row = vec![1.0, 1.01];
        let mut moved = false;
        for seed in 0..64u64 {
            let mut rng = NemotronLadderRng { state: seed };
            let tempered = temper_logits(&mut rng, 1.0, row.clone());
            if tempered[0] > tempered[1] {
                moved = true;
            }
        }
        assert!(moved, "no sampled round moved off the greedy token");
    }
}
