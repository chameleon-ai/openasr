//! Streaming speaker state for nemotron-transcribe's Sortformer branch.
//!
//! Above one 40 s window the reference no longer encodes the speaker branch
//! window-by-window independently: it carries a cache of pre-encoded diar rows
//! plus their 80 ms probabilities, a FIFO of recent rows, and compresses the
//! cache when it outgrows 188 rows
//! (`speaker_steps_host` / `compress_cache`, `pee_model.cpp`). This module is
//! the host half of that port: pure Rust over host buffers, no weights.
//!
//! Window geometry is the reference's: 500 output frames of core (40 s) with
//! 50 output frames (4 s) of left and right context, in mel frames
//! (`plan_windows`).
//!
//! The state machine is deliberately exact about float order and tie breaks:
//! the reference's device and host paths had to agree bit-for-bit at near
//! ties, so the product-domain score here multiplies in the same order and
//! `top_k` breaks ties to the lower index.

use super::encoder_graph::NEMOTRON_TRANSCRIBE_DIAR_CONFIG;

/// 80 ms output frames per window core (40 s).
pub(crate) const SPEAKER_CORE_FRAMES: usize = 500;
/// 80 ms output frames of left/right context (4 s each).
pub(crate) const SPEAKER_CONTEXT_FRAMES: usize = 50;
/// Mel frames per 80 ms output frame.
pub(crate) const SPEAKER_SUBSAMPLING: usize = 8;

pub(crate) const SPEAKER_FIFO_LEN: usize = 40;
pub(crate) const SPEAKER_CACHE_LEN: usize = 188;
pub(crate) const SPEAKER_UPDATE_PERIOD: usize = 300;
pub(crate) const SPEAKER_SIL_FRAMES_PER_SPK: usize = 1;
pub(crate) const SPEAKER_PRED_SCORE_THRESHOLD: f32 = 0.25;
pub(crate) const SPEAKER_SCORES_BOOST_LATEST: f32 = 0.05;
pub(crate) const SPEAKER_STRONG_BOOST_RATE: f32 = 0.75;
pub(crate) const SPEAKER_WEAK_BOOST_RATE: f32 = 1.5;
pub(crate) const SPEAKER_MIN_POS_SCORES_RATE: f32 = 0.5;
pub(crate) const SPEAKER_NUM_SPEAKERS: usize = 8;

/// One window of the reference `plan_windows` geometry, in mel frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SpeakerWindow {
    /// First mel frame of the window (context included).
    pub(crate) enc_stt: usize,
    /// One past the last mel frame of the window.
    pub(crate) enc_end: usize,
    /// Output frames dropped at the front (left context).
    pub(crate) left_drop: usize,
    /// Mel frames of right context.
    pub(crate) right: usize,
    /// Output frames of this window that belong to the core.
    pub(crate) core: usize,
}

impl SpeakerWindow {
    pub(crate) fn len(&self) -> usize {
        self.enc_end - self.enc_stt
    }
}

/// The reference window plan: 40 s cores with 4 s context on both sides.
pub(crate) fn plan_speaker_windows(t_mel: usize) -> Vec<SpeakerWindow> {
    let sub = SPEAKER_SUBSAMPLING;
    let chunk_feat = SPEAKER_CORE_FRAMES * sub;
    let context = SPEAKER_CONTEXT_FRAMES * sub;
    if t_mel <= chunk_feat {
        return vec![SpeakerWindow {
            enc_stt: 0,
            enc_end: t_mel,
            left_drop: 0,
            right: 0,
            core: t_mel.div_ceil(sub),
        }];
    }
    let n = t_mel.div_ceil(chunk_feat);
    let mut plan = Vec::with_capacity(n);
    for chunk in 0..n {
        let stt = chunk * chunk_feat;
        let end = (stt + chunk_feat).min(t_mel);
        let enc_stt = stt.saturating_sub(context);
        let enc_end = (end + context).min(t_mel);
        let left_drop = (stt - enc_stt) / sub;
        let right = enc_end - end;
        let mut core = end.div_ceil(sub) - stt.div_ceil(sub);
        core = core.min((enc_end - enc_stt).div_ceil(sub).saturating_sub(left_drop));
        plan.push(SpeakerWindow {
            enc_stt,
            enc_end,
            left_drop,
            right,
            core,
        });
    }
    plan
}

/// The speaker timeline's 10 ms activity, frame-major
/// (`[t10 * speakers + speaker]`), one entry per 10 ms row of the recording.
pub(crate) struct SpeakerActivity {
    pub(crate) activity10: Vec<f32>,
    /// 10 ms rows (80 ms output frames * 8).
    pub(crate) frames10: usize,
}

/// One window's graph output, as the driver consumes it.
pub(crate) struct SpeakerWindowProbs {
    /// Pre-encoded diar rows for the window (`d * T'`).
    pub(crate) chunk: Vec<f32>,
    /// 80 ms probabilities over `[previous | window]`, speaker-major
    /// (`[spk * L + row]`).
    pub(crate) p80: Vec<f32>,
    /// 10 ms probabilities over `[previous | window]`, frame-major
    /// (`[t10 * 8 + spk]`).
    pub(crate) p10: Vec<f32>,
}

/// Streaming state of one recording: the cache and FIFO rows with their 80 ms
/// probabilities, exactly as the reference carries them.
#[derive(Debug, Clone)]
pub(crate) struct SpeakerStreamState {
    pub(crate) cache: Vec<f32>,
    pub(crate) cache_preds: Vec<f32>,
    pub(crate) fifo: Vec<f32>,
    pub(crate) fifo_preds: Vec<f32>,
    pub(crate) compressed: bool,
    d: usize,
}

impl SpeakerStreamState {
    pub(crate) fn new(d_model: usize) -> Self {
        Self {
            cache: Vec::new(),
            cache_preds: Vec::new(),
            fifo: Vec::new(),
            fifo_preds: Vec::new(),
            compressed: false,
            d: d_model,
        }
    }

    pub(crate) fn cache_rows(&self) -> usize {
        self.cache.len() / self.d
    }

    pub(crate) fn fifo_rows(&self) -> usize {
        self.fifo.len() / self.d
    }

    /// `[cache | FIFO]`, the rows fed back into the next window's graph.
    pub(crate) fn previous_rows(&self) -> Vec<f32> {
        let mut rows = Vec::with_capacity(self.cache.len() + self.fifo.len());
        rows.extend_from_slice(&self.cache);
        rows.extend_from_slice(&self.fifo);
        rows
    }

    /// SortformerModules.streaming_update (sync), the host path.
    ///
    /// `chunk`/`p80` describe the window just encoded (`p80` frame-major,
    /// `[row * n_spk + spk]`, the reference's state layout); `left_drop` and
    /// `core` select its core rows inside the `[previous | window]`
    /// concatenation.
    pub(crate) fn update(
        &mut self,
        chunk: &[f32],
        p80: &[f32],
        left_drop: usize,
        core: usize,
        silence_embedding: &[f32],
    ) {
        let d = self.d;
        let n_spk = SPEAKER_NUM_SPEAKERS;
        let s = self.cache_rows();
        let f = self.fifo_rows();
        // The FIFO's probabilities are the current pass's p80 for those rows:
        // they were just re-encoded with the full context.
        self.fifo_preds.clear();
        self.fifo_preds
            .extend_from_slice(&p80[s * n_spk..(s + f) * n_spk]);
        self.fifo
            .extend_from_slice(&chunk[left_drop * d..(left_drop + core) * d]);
        self.fifo_preds.extend_from_slice(
            &p80[(s + f + left_drop) * n_spk..(s + f + left_drop + core) * n_spk],
        );
        if f + core <= SPEAKER_FIFO_LEN {
            return;
        }
        // Reference arithmetic is signed (`c - kFifoLen + F` may be
        // negative); the clamp to kUpdatePeriod makes the sign irrelevant,
        // but the subtraction must not underflow.
        let candidate = (core as isize - SPEAKER_FIFO_LEN as isize + f as isize)
            .max(SPEAKER_UPDATE_PERIOD as isize) as usize;
        let pop = candidate.min(f + core);
        if !self.compressed {
            self.cache_preds.clear();
            self.cache_preds.extend_from_slice(&p80[..s * n_spk]);
        }
        self.cache.extend_from_slice(&self.fifo[..pop * d]);
        self.cache_preds
            .extend_from_slice(&self.fifo_preds[..pop * n_spk]);
        self.fifo.drain(..pop * d);
        self.fifo_preds.drain(..pop * n_spk);
        if self.cache_rows() > SPEAKER_CACHE_LEN {
            let n = self.cache_rows();
            compress_cache(
                &mut self.cache,
                &mut self.cache_preds,
                n,
                d,
                n_spk,
                silence_embedding,
            );
            self.compressed = true;
        }
    }
}

/// Transposes the graph's 80 ms speaker probabilities from speaker-major
/// (`[spk * rows + row]`, the layout the fused executor's consumer expects) to
/// the reference state machine's frame-major layout
/// (`[row * n_spk + spk]`). Getting this wrong silently mis-scores the cache
/// compressor and rotates speaker slots every window.
fn speaker_major_to_rows(p80: &[f32], rows: usize, n_spk: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * n_spk];
    for spk in 0..n_spk {
        for row in 0..rows {
            out[row * n_spk + spk] = p80[spk * rows + row];
        }
    }
    out
}

/// Indices of the `k` largest values, ties to the lower index (the reference's
/// `topk` with its `v[a] > v[b] || (v[a] == v[b] && a < b)` order).
fn top_k(values: &[f32], k: usize) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..values.len()).collect();
    let k = k.min(indices.len());
    indices.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then_with(|| a.cmp(&b)));
    indices.truncate(k);
    indices
}

/// SortformerModules._compress_spkcache for inference (no speaker
/// permutation): keep [`SPEAKER_CACHE_LEN`] rows of the `n`-row cache,
/// speaker-major, each speaker block ending with its silence row.
///
/// Scores live in the product domain (`exp` of NeMo's log score):
/// `2 * max(p_s, thr) * prod_{j != s} max(1 - p_j, thr)`, with the additive
/// boosts as factors (`exp(.05)` for newly added frames, 4 and 2 for the
/// strong/weak top-k). Non-speech rows score zero (disabled); silence rows
/// score `+inf` so they are always selected.
pub(crate) fn compress_cache(
    emb: &mut Vec<f32>,
    preds: &mut Vec<f32>,
    n: usize,
    d: usize,
    n_spk: usize,
    silence_embedding: &[f32],
) {
    let per_spk = SPEAKER_CACHE_LEN / n_spk - SPEAKER_SIL_FRAMES_PER_SPK;
    let strong = (per_spk as f32 * SPEAKER_STRONG_BOOST_RATE).floor() as usize;
    let weak = (per_spk as f32 * SPEAKER_WEAK_BOOST_RATE).floor() as usize;
    let min_pos = (per_spk as f32 * SPEAKER_MIN_POS_SCORES_RATE).floor() as usize;
    let disabled = 0.0f32;
    let latest = SPEAKER_SCORES_BOOST_LATEST.exp();
    let nt = n + SPEAKER_SIL_FRAMES_PER_SPK;
    let mut scores: Vec<Vec<f32>> = vec![vec![f32::INFINITY; nt]; n_spk];
    for t in 0..n {
        let p = &preds[t * n_spk..(t + 1) * n_spk];
        for s in 0..n_spk {
            let mut prod = 1.0f32;
            for (j, &value) in p.iter().enumerate() {
                if j != s {
                    prod *= (1.0 - value).max(SPEAKER_PRED_SCORE_THRESHOLD);
                }
            }
            prod *= p[s].max(SPEAKER_PRED_SCORE_THRESHOLD);
            scores[s][t] = prod * 2.0;
        }
    }
    for s in 0..n_spk {
        let mut n_pos = 0usize;
        for (t, score) in scores[s].iter_mut().take(n).enumerate() {
            // `!(p > 0.5)`, NaN included, exactly as the reference C++.
            if preds[t * n_spk + s].partial_cmp(&0.5) != Some(std::cmp::Ordering::Greater) {
                *score = disabled;
            }
            n_pos += usize::from(*score > 1.0);
        }
        if n_pos >= min_pos {
            for score in scores[s].iter_mut().take(n) {
                if (*score).partial_cmp(&1.0) != Some(std::cmp::Ordering::Greater) {
                    *score = disabled;
                }
            }
        }
        for score in scores[s].iter_mut().take(n).skip(SPEAKER_CACHE_LEN) {
            *score *= latest;
        }
        let row = &scores[s][..n];
        for t in top_k(row, strong) {
            scores[s][t] *= 4.0;
        }
        let row = &scores[s][..n];
        for t in top_k(row, weak) {
            scores[s][t] *= 2.0;
        }
    }
    let mut flat: Vec<f32> = Vec::with_capacity(n_spk * nt);
    for speaker_scores in &scores {
        flat.extend_from_slice(speaker_scores);
    }
    let mut pick = top_k(&flat, SPEAKER_CACHE_LEN);
    let placeholder = flat.len();
    for index in &mut pick {
        if flat[*index] == disabled {
            *index = placeholder;
        }
    }
    pick.sort_unstable();
    let mut out_emb = vec![0.0f32; SPEAKER_CACHE_LEN * d];
    let mut out_preds = vec![0.0f32; SPEAKER_CACHE_LEN * n_spk];
    for (i, &picked) in pick.iter().enumerate() {
        let t = if picked == placeholder {
            None
        } else {
            Some(picked % nt)
        };
        match t {
            Some(t) if t < n => {
                out_emb[i * d..(i + 1) * d].copy_from_slice(&emb[t * d..(t + 1) * d]);
                out_preds[i * n_spk..(i + 1) * n_spk]
                    .copy_from_slice(&preds[t * n_spk..(t + 1) * n_spk]);
            }
            _ => {
                out_emb[i * d..(i + 1) * d].copy_from_slice(silence_embedding);
            }
        }
    }
    *emb = out_emb;
    *preds = out_preds;
}

/// Runs the whole-recording streaming speaker pass.
///
/// `mel` is frame-major log-mel (`[frame * n_mels + bin]`), `encode` runs one
/// window graph over `(previous rows, window mel, window mel frames)` and
/// returns its probabilities. The returned activity is on the recording's
/// 10 ms grid, exactly what `diarization_segments` consumes.
pub(crate) fn run_speaker_stream<E>(
    mel: &[f32],
    t_mel: usize,
    n_mels: usize,
    silence_embedding: &[f32],
    mut encode: impl FnMut(&[f32], &[f32], usize) -> Result<SpeakerWindowProbs, E>,
) -> Result<SpeakerActivity, E> {
    let d = NEMOTRON_TRANSCRIBE_DIAR_CONFIG.d_model;
    let n_spk = SPEAKER_NUM_SPEAKERS;
    let sub = SPEAKER_SUBSAMPLING;
    // Diagnostic ablation: `OPENASR_NEMOTRON_SPEAKER_NO_STATE=1` runs every
    // window with empty previous rows (no cache/FIFO), which is what the
    // reference does for single-window utterances. Used to measure whether the
    // streaming state helps on a recording; never a production mode.
    let no_state = std::env::var("OPENASR_NEMOTRON_SPEAKER_NO_STATE").is_ok();
    // Diagnostic dump (same binary shape as the reference's PEE_SPEAKER_DUMP):
    // the full 10 ms activity grid plus one manifest line per window with the
    // state row counts it started from.
    let dump_prefix = std::env::var("OPENASR_NEMOTRON_SPEAKER_DUMP").ok();
    let mut window_log: Vec<String> = Vec::new();
    // Same state format as the reference's PEE_SPEAKER_STATE_DUMP: header
    // (d, n_spk, silence row), then per window (w, cache rows, FIFO rows,
    // compressed) followed by cache, FIFO, cache preds and FIFO preds.
    let mut state_dump: Option<Vec<u8>> = dump_prefix.as_ref().map(|_| {
        let mut bytes = Vec::new();
        for value in [d as i32, n_spk as i32] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for value in silence_embedding {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    });
    let total_out = t_mel.div_ceil(sub);
    let frames10 = total_out * 8;
    let mut activity10 = vec![0.0f32; frames10 * n_spk];
    let plan = plan_speaker_windows(t_mel);
    let mut state = SpeakerStreamState::new(d);
    for (index, window) in plan.iter().enumerate() {
        let previous = state.previous_rows();
        let previous_rows = previous.len() / d;
        let mel_start = window.enc_stt * n_mels;
        let mel_end = window.enc_end * n_mels;
        // The graph pads to a whole number of 80 ms frames (the reference's
        // bucket_len); the tail padding is zero mel, exactly as the frontend
        // pads a whole-utterance encode.
        let window_frames = window.len();
        let padded_frames = window_frames.div_ceil(sub) * sub;
        let mut window_mel = vec![0.0f32; padded_frames * n_mels];
        window_mel[..window_frames * n_mels].copy_from_slice(&mel[mel_start..mel_end]);
        let probs = encode(&previous, &window_mel, padded_frames)?;
        let t_out = probs.chunk.len() / d;
        let rows = previous_rows + t_out;
        if probs.p80.len() != rows * n_spk || probs.p10.len() != rows * 8 * n_spk {
            continue;
        }
        let s = state.cache_rows() + state.fifo_rows();
        let left = window.left_drop;
        let right = window.right.div_ceil(sub);
        let c = t_out.saturating_sub(left + right);
        let start_out = window.enc_stt.div_ceil(sub) + left;
        window_log.push(format!(
            "{} {} {} {} {} {} {} {}",
            index,
            window.enc_stt,
            window.len(),
            left,
            window.right,
            window.core,
            state.cache_rows(),
            state.fifo_rows()
        ));
        for t in 0..window.core {
            if c == 0 {
                break;
            }
            let src = s + left + t.min(c - 1);
            let frame = start_out + t;
            if frame >= total_out {
                break;
            }
            for k in 0..8 {
                let row10 = frame * 8 + k;
                for spk in 0..n_spk {
                    activity10[row10 * n_spk + spk] = probs.p10[(src * 8 + k) * n_spk + spk];
                }
            }
        }
        if index + 1 < plan.len() && !no_state {
            let p80_rows = speaker_major_to_rows(&probs.p80, rows, n_spk);
            state.update(
                &probs.chunk,
                &p80_rows,
                left,
                window.core,
                silence_embedding,
            );
            if let Some(bytes) = state_dump.as_mut() {
                for value in [
                    index as i32,
                    state.cache_rows() as i32,
                    state.fifo_rows() as i32,
                    i32::from(state.compressed),
                ] {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
                for slice in [
                    &state.cache,
                    &state.fifo,
                    &state.cache_preds,
                    &state.fifo_preds,
                ] {
                    for value in slice {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
    }
    if let Some(prefix) = dump_prefix {
        let mut bytes = Vec::with_capacity(activity10.len() * 4);
        for value in &activity10 {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(format!("{prefix}.f32"), bytes)
            .expect("write OPENASR_NEMOTRON_SPEAKER_DUMP data");
        std::fs::write(
            format!("{prefix}.txt"),
            format!(
                "# t_mel {t_mel} frames10 {frames10} n_spk {n_spk} sub {sub}\n# w enc_stt len left right core cache fifo\n{}\n",
                window_log.join("\n")
            ),
        )
        .expect("write OPENASR_NEMOTRON_SPEAKER_DUMP manifest");
        if let Some(bytes) = state_dump {
            std::fs::write(format!("{prefix}.state.f32"), bytes)
                .expect("write OPENASR_NEMOTRON_SPEAKER_DUMP state");
        }
    }
    Ok(SpeakerActivity {
        activity10,
        frames10,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn window_plan_covers_every_frame() {
        for t_mel in [1usize, 100, 4000, 4001, 8000, 12_345, 40_000] {
            let plan = plan_speaker_windows(t_mel);
            let total: usize = plan.iter().map(|window| window.core).sum();
            assert_eq!(total, t_mel.div_ceil(SPEAKER_SUBSAMPLING), "t_mel {t_mel}");
            assert_eq!(plan[0].enc_stt, 0);
            assert_eq!(plan.last().unwrap().enc_end, t_mel);
            for window in &plan {
                assert!(window.enc_stt < window.enc_end);
                assert_eq!(window.enc_stt, window.enc_end - window.len());
                assert!(window.core > 0);
            }
        }
    }

    #[test]
    fn window_plan_matches_reference_geometry() {
        window_plan_covers_every_frame();
        // One short utterance: a single unpadded window.
        let plan = plan_speaker_windows(3000);
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].left_drop, 0);
        assert_eq!(plan[0].right, 0);
        assert_eq!(plan[0].core, 3000usize.div_ceil(8));
        // Two full chunks + context: the middle window keeps 500 core frames
        // and 50+50 context frames.
        let plan = plan_speaker_windows(9000);
        assert_eq!(plan.len(), 3);
        assert_eq!(plan[1].enc_stt, 4000 - 400);
        assert_eq!(plan[1].left_drop, 50);
        assert_eq!(plan[1].core, 500);
        // Last window: remainder core, right context clipped.
        let plan = plan_speaker_windows(9000);
        assert_eq!(plan[2].enc_stt, 8000 - 400);
        assert_eq!(plan[2].enc_end, 9000);
    }

    #[test]
    fn derived_constants_match_the_reference_formula() {
        // kCacheLen / n_spk - kSilFramesPerSpk = 188/8 - 1 = 22.
        let per_spk = SPEAKER_CACHE_LEN / SPEAKER_NUM_SPEAKERS - SPEAKER_SIL_FRAMES_PER_SPK;
        assert_eq!(per_spk, 22);
        assert_eq!(
            (per_spk as f32 * SPEAKER_STRONG_BOOST_RATE).floor() as usize,
            16
        );
        assert_eq!(
            (per_spk as f32 * SPEAKER_WEAK_BOOST_RATE).floor() as usize,
            33
        );
        assert_eq!(
            (per_spk as f32 * SPEAKER_MIN_POS_SCORES_RATE).floor() as usize,
            11
        );
    }

    #[test]
    fn speaker_major_probabilities_are_transposed_for_the_state_machine() {
        // rows=3, spk=2: flat is [spk0: r0 r1 r2 | spk1: r0 r1 r2].
        let flat = [10.0, 11.0, 12.0, 20.0, 21.0, 22.0];
        assert_eq!(
            speaker_major_to_rows(&flat, 3, 2),
            vec![10.0, 20.0, 11.0, 21.0, 12.0, 22.0]
        );
    }

    #[test]
    fn top_k_breaks_ties_to_the_lower_index() {
        assert_eq!(top_k(&[1.0, 3.0, 3.0, 2.0], 2), vec![1, 2]);
        assert_eq!(top_k(&[1.0, 3.0, 3.0, 2.0], 10).len(), 4);
    }

    /// One row per speaker active for a long block: every selected frame is a
    /// real frame of that speaker and the rest is silence fill.
    #[test]
    fn compress_cache_keeps_speaker_rows_and_fills_silence() {
        let d = 4;
        let n = 240;
        let sil = vec![9.0f32; d];
        let mut emb = Vec::new();
        let mut preds = Vec::new();
        for t in 0..n {
            for i in 0..d {
                emb.push((t * d + i) as f32);
            }
            // Dense, varied activity: every speaker is above the 0.5
            // activity bar on most frames with a deterministic pattern.
            for s in 0..SPEAKER_NUM_SPEAKERS {
                preds.push(0.55 + 0.4 * (((t * 7 + s * 3) % 5) as f32 / 4.0));
            }
        }
        let original = emb.clone();
        compress_cache(&mut emb, &mut preds, n, d, SPEAKER_NUM_SPEAKERS, &sil);
        assert_eq!(emb.len(), SPEAKER_CACHE_LEN * d);
        assert_eq!(preds.len(), SPEAKER_CACHE_LEN * SPEAKER_NUM_SPEAKERS);
        let silence_rows = (0..SPEAKER_CACHE_LEN)
            .filter(|&i| emb[i * d..(i + 1) * d] == sil[..])
            .count();
        // At most one silence row per speaker.
        assert!(silence_rows <= SPEAKER_NUM_SPEAKERS, "{silence_rows}");
        // Every non-silence row is an original row (never fabricated).
        for i in 0..SPEAKER_CACHE_LEN {
            let row = &emb[i * d..(i + 1) * d];
            if row == &sil[..] {
                continue;
            }
            assert!(
                (0..n).any(|t| original[t * d..(t + 1) * d] == *row),
                "row {i} is not an original row"
            );
        }
    }

    #[test]
    fn compress_cache_is_deterministic_and_ties_keep_low_indices() {
        let d = 2;
        let n = 200;
        let sil = vec![0.0f32; d];
        let mut emb: Vec<f32> = (0..n * d).map(|i| i as f32).collect();
        // Every frame equally probable -> every score ties.
        let mut preds = vec![0.5f32; n * SPEAKER_NUM_SPEAKERS];
        let mut emb2 = emb.clone();
        let mut preds2 = preds.clone();
        compress_cache(&mut emb, &mut preds, n, d, SPEAKER_NUM_SPEAKERS, &sil);
        compress_cache(&mut emb2, &mut preds2, n, d, SPEAKER_NUM_SPEAKERS, &sil);
        assert_eq!(emb, emb2);
        assert_eq!(preds, preds2);
    }

    fn chunk(tag: f32, rows: usize, d: usize) -> Vec<f32> {
        (0..rows * d).map(|i| tag + i as f32).collect()
    }

    /// FIFO arithmetic: nothing is popped until the FIFO exceeds 40 rows, then
    /// `min(max(300, core - 40 + fifo), fifo + core)` rows move to the cache.
    #[test]
    fn fifo_pop_arithmetic() {
        let d = 2;
        let n_spk = SPEAKER_NUM_SPEAKERS;
        let sil = vec![0.0f32; d];
        let mut state = SpeakerStreamState::new(d);

        // First window: core 500. FIFO becomes 40 (500 popped? no: pop
        // min(max(300, 500-40+0), 500) = 460 -> FIFO keeps 40, cache 460 ->
        // compressed to 188).
        let rows = 500;
        let p80: Vec<f32> = (0..rows * n_spk).map(|i| ((i % 7) as f32) / 7.0).collect();
        state.update(&chunk(0.0, rows, d), &p80, 0, rows, &sil);
        assert_eq!(state.fifo_rows(), 40);
        assert_eq!(state.cache_rows(), SPEAKER_CACHE_LEN);

        // Second window: FIFO 40 + core 500 > 40 -> pop
        // min(max(300, 500-40+40), 540) = 500 -> FIFO stays 40.
        let p80: Vec<f32> = (0..(SPEAKER_CACHE_LEN + 40 + rows) * n_spk)
            .map(|i| ((i % 5) as f32) / 5.0)
            .collect();
        let before = state.cache.clone();
        state.update(&chunk(1000.0, rows, d), &p80, 0, rows, &sil);
        assert_eq!(state.fifo_rows(), 40);
        assert_eq!(state.cache_rows(), SPEAKER_CACHE_LEN);
        // The cache changed: it absorbed 500 FIFO rows and recompressed.
        assert_ne!(state.cache, before);

        // A small window (core 10) with FIFO 40: pop max(300, 10-40+40)=300,
        // min(fifo+core=50) -> 50 -> FIFO empties.
        let p80: Vec<f32> = vec![0.5; (SPEAKER_CACHE_LEN + 40 + 10) * n_spk];
        state.update(&chunk(2000.0, 10, d), &p80, 0, 10, &sil);
        assert_eq!(state.fifo_rows(), 0);
    }

    /// End to end on a fake encoder: every core frame is filled from the
    /// window's own p10, and a multi-window run is deterministic.
    #[test]
    fn driver_fills_every_core_frame() {
        let n_mels = 4;
        let t_mel = 9000;
        let mel = vec![0.1f32; t_mel * n_mels];
        let d = NEMOTRON_TRANSCRIBE_DIAR_CONFIG.d_model;
        let sil = vec![0.0f32; d];
        let encode = |previous: &[f32], _mel: &[f32], len: usize| {
            let previous_rows = previous.len() / d;
            let t_out = len.div_ceil(SPEAKER_SUBSAMPLING);
            let rows = previous_rows + t_out;
            Ok::<_, ()>(SpeakerWindowProbs {
                chunk: vec![0.0; t_out * d],
                p80: vec![0.25; rows * SPEAKER_NUM_SPEAKERS],
                p10: (0..rows * 8 * SPEAKER_NUM_SPEAKERS)
                    .map(|i| (i % 11) as f32 / 11.0)
                    .collect(),
            })
        };
        let first = run_speaker_stream(&mel, t_mel, n_mels, &sil, encode).unwrap();
        assert_eq!(first.frames10, t_mel.div_ceil(8) * 8);
        assert!(
            first
                .activity10
                .chunks(8)
                .all(|row| row.iter().any(|&v| v > 0.0)),
            "every 10 ms row must be filled"
        );
        let second = run_speaker_stream(&mel, t_mel, n_mels, &sil, encode).unwrap();
        assert_eq!(first.activity10, second.activity10);
    }
}
