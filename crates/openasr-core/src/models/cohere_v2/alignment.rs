//! Host-side Cohere v2 CTC forced alignment and word-boundary placement.
//!
//! All buffers are flat and row-major.  CTC logits have shape
//! `[frames, classes]`; boundary scores have shape `[frames, 2]` (start/end).
//! The implementation mirrors torchaudio's CPU `forced_align`/`merge_tokens`
//! and the processor's windowed boundary dynamic program.  It is pure host
//! code: no tensor library, device transfer, or tokenizer runtime is needed.

use super::alignment_tokenizer::{
    CohereV2AlignmentTokenizer, CohereV2DecoderTokenizer, CohereV2TokenizerError, WORD_START,
    WORD_START_TOKEN, alignment_normalize, cjk_fallback_units, is_chinese_or_japanese_script,
    metaspace_units, nfkc_casefold,
};

#[derive(Debug, Clone, PartialEq)]
pub(super) enum CohereV2AlignmentError {
    Tokenizer(CohereV2TokenizerError),
    InvalidShape(String),
    TooFewFrames {
        frames: usize,
        labels: usize,
        repeats: usize,
    },
    NoAlignment,
    InfeasibleBoundaries,
}

impl std::fmt::Display for CohereV2AlignmentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tokenizer(error) => error.fmt(f),
            Self::InvalidShape(reason) => write!(f, "invalid alignment shape: {reason}"),
            Self::TooFewFrames {
                frames,
                labels,
                repeats,
            } => write!(
                f,
                "{frames} CTC frames are too few for {labels} labels with {repeats} adjacent repeats"
            ),
            Self::NoAlignment => write!(f, "no valid CTC alignment"),
            Self::InfeasibleBoundaries => write!(f, "infeasible word boundary placement"),
        }
    }
}

impl std::error::Error for CohereV2AlignmentError {}

impl From<CohereV2TokenizerError> for CohereV2AlignmentError {
    fn from(value: CohereV2TokenizerError) -> Self {
        Self::Tokenizer(value)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CohereV2TokenSpan {
    pub token: u32,
    /// Inclusive start frame.
    pub start: usize,
    /// Exclusive end frame.
    pub end: usize,
    /// Mean chosen-path log probability over the span.
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct CohereV2CtcAlignment {
    /// One class id per (possibly split) frame.
    pub path: Vec<u32>,
    /// Chosen log probability per frame.
    pub scores: Vec<f64>,
    /// Non-blank runs, with end-exclusive frame spans.
    pub spans: Vec<CohereV2TokenSpan>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CohereV2FrameSpan {
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CohereV2AlignmentWord {
    pub text: String,
    pub labels: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CohereV2TokenizationKind {
    ExactDecoderBpe,
    ConservativeCjkFallback,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct CohereV2AlignmentTargets {
    pub words: Vec<CohereV2AlignmentWord>,
    pub labels: Vec<u32>,
    pub repeats: usize,
    pub kind: CohereV2TokenizationKind,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct CohereV2BoundaryConfig {
    pub window_frames: f64,
    pub penalty: f64,
    pub min_duration_frames: usize,
}

impl Default for CohereV2BoundaryConfig {
    fn default() -> Self {
        Self {
            window_frames: 48.0,
            penalty: 0.05,
            min_duration_frames: 6,
        }
    }
}

/// Apply log-softmax independently to every frame of a `[frames, classes]`
/// buffer.  Non-finite rows and empty class dimensions are rejected.
pub(super) fn log_softmax_frames(
    logits: &[f32],
    frames: usize,
    classes: usize,
) -> Result<Vec<f64>, CohereV2AlignmentError> {
    validate_matrix(logits, frames, classes, "CTC logits")?;
    let mut output = Vec::with_capacity(logits.len());
    for row in logits.chunks_exact(classes) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return Err(CohereV2AlignmentError::InvalidShape(
                "CTC logits contain a non-finite frame".to_string(),
            ));
        }
        let mut sum = 0.0f32;
        for &value in row {
            sum += (value - max).exp();
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(CohereV2AlignmentError::InvalidShape(
                "CTC log-softmax has no finite mass".to_string(),
            ));
        }
        let normalizer = max + sum.ln();
        output.extend(row.iter().map(|&value| f64::from(value - normalizer)));
    }
    Ok(output)
}

fn validate_matrix(
    values: &[f32],
    rows: usize,
    columns: usize,
    name: &str,
) -> Result<(), CohereV2AlignmentError> {
    if columns == 0 || values.len() != rows.saturating_mul(columns) {
        return Err(CohereV2AlignmentError::InvalidShape(format!(
            "{name} must have shape [{rows}, {columns}], got {} values",
            values.len()
        )));
    }
    Ok(())
}

/// torchaudio-compatible single-sequence CTC forced alignment.
///
/// `log_probs` is `[frames, classes]` and `targets` contains no blank id.
/// The DP uses extended blank/label states and torchaudio's exact strict
/// predecessor comparisons.  Equal predecessors therefore choose stay, then
/// previous label, then skip-label; the final state chooses the last label on
/// a tie.  Repeated labels require an intervening blank.
pub(super) fn forced_align(
    log_probs: &[f64],
    frames: usize,
    classes: usize,
    targets: &[u32],
    blank: u32,
) -> Result<CohereV2CtcAlignment, CohereV2AlignmentError> {
    validate_matrix_f64(log_probs, frames, classes, "CTC log probabilities")?;
    if frames == 0 {
        return Err(CohereV2AlignmentError::NoAlignment);
    }
    if blank as usize >= classes {
        return Err(CohereV2AlignmentError::InvalidShape(format!(
            "blank id {blank} is outside class count {classes}"
        )));
    }
    if targets
        .iter()
        .any(|&target| target == blank || target as usize >= classes)
    {
        return Err(CohereV2AlignmentError::InvalidShape(
            "targets must be non-blank and inside the CTC class range".to_string(),
        ));
    }
    let repeats = targets.windows(2).filter(|pair| pair[0] == pair[1]).count();
    if frames < targets.len() + repeats {
        return Err(CohereV2AlignmentError::TooFewFrames {
            frames,
            labels: targets.len(),
            repeats,
        });
    }
    if targets.is_empty() {
        // torchaudio does not define a useful empty-target path.  Return the
        // all-blank path without indexing empty target storage.
        let path = vec![blank; frames];
        let scores = (0..frames)
            .map(|frame| log_probs[frame * classes + blank as usize])
            .collect::<Vec<_>>();
        return Ok(CohereV2CtcAlignment {
            path,
            scores,
            spans: Vec::new(),
        });
    }

    let states = 2 * targets.len() + 1;
    let mut previous = vec![f64::NEG_INFINITY; states];
    let mut current = vec![f64::NEG_INFINITY; states];
    let mut back = vec![vec![0u8; states]; frames];
    let state_label = |state: usize| -> u32 {
        if state % 2 == 0 {
            blank
        } else {
            targets[state / 2]
        }
    };
    // Direct port of torchaudio's CPU forced_align_impl: band initialization,
    // band advance, and strict `>` predecessor comparisons with stay on ties.
    let mut start = if frames > targets.len() + repeats {
        0
    } else {
        1
    };
    let mut end = if states == 1 { 1 } else { 2 };
    for state in start..end {
        previous[state] = log_probs[state_label(state) as usize];
    }
    for frame in 1..frames {
        if frames - frame <= targets.len() + repeats {
            if start % 2 == 1
                && start / 2 + 1 < targets.len()
                && targets[start / 2] != targets[start / 2 + 1]
            {
                start += 1;
            }
            start += 1;
        }
        if frame <= targets.len() + repeats {
            if end % 2 == 0 && end < 2 * targets.len() && targets[end / 2 - 1] != targets[end / 2] {
                end += 1;
            }
            end += 1;
        }
        start = start.min(states);
        end = end.min(states);
        current.fill(f64::NEG_INFINITY);
        let mut start_loop = start;
        if start == 0 {
            current[0] = previous[0] + log_probs[frame * classes + blank as usize];
            back[frame][0] = 0;
            start_loop = 1;
        }
        for state in start_loop..end {
            let stay = previous[state];
            let previous_label = previous[state - 1];
            let skip =
                if state % 2 == 1 && state != 1 && targets[state / 2] != targets[state / 2 - 1] {
                    previous[state - 2]
                } else {
                    f64::NEG_INFINITY
                };
            let (best, pointer) = if skip > previous_label && skip > stay {
                (skip, 2)
            } else if previous_label > stay && previous_label > skip {
                (previous_label, 1)
            } else {
                (stay, 0)
            };
            current[state] = best + log_probs[frame * classes + state_label(state) as usize];
            back[frame][state] = pointer;
        }
        std::mem::swap(&mut previous, &mut current);
    }
    let last = states - 1;
    // The final blank wins ties against the final label.
    let mut state = if previous[last] > previous[last - 1] {
        last
    } else {
        last - 1
    };
    let mut path = vec![blank; frames];
    for frame in (0..frames).rev() {
        path[frame] = state_label(state);
        state = state.saturating_sub(back[frame][state] as usize);
    }
    let scores = path
        .iter()
        .enumerate()
        .map(|(frame, &label)| log_probs[frame * classes + label as usize])
        .collect::<Vec<_>>();
    let spans = merge_tokens(&path, &scores, blank)?;
    Ok(CohereV2CtcAlignment {
        path,
        scores,
        spans,
    })
}

fn validate_matrix_f64(
    values: &[f64],
    rows: usize,
    columns: usize,
    name: &str,
) -> Result<(), CohereV2AlignmentError> {
    if columns == 0 || values.len() != rows.saturating_mul(columns) {
        return Err(CohereV2AlignmentError::InvalidShape(format!(
            "{name} must have shape [{rows}, {columns}], got {} values",
            values.len()
        )));
    }
    if values.iter().any(|value| value.is_nan()) {
        return Err(CohereV2AlignmentError::InvalidShape(format!(
            "{name} contains NaN"
        )));
    }
    Ok(())
}

/// Merge repeated non-blank path runs, dropping blanks and averaging scores
/// over each run.  Spans are end-exclusive.
pub(super) fn merge_tokens(
    path: &[u32],
    scores: &[f64],
    blank: u32,
) -> Result<Vec<CohereV2TokenSpan>, CohereV2AlignmentError> {
    if path.len() != scores.len() {
        return Err(CohereV2AlignmentError::InvalidShape(
            "path and scores must have the same length".to_string(),
        ));
    }
    let mut spans = Vec::new();
    let mut start = 0usize;
    while start < path.len() {
        let token = path[start];
        let mut end = start + 1;
        while end < path.len() && path[end] == token {
            end += 1;
        }
        if token != blank {
            let sum = scores[start..end].iter().sum::<f64>();
            spans.push(CohereV2TokenSpan {
                token,
                start,
                end,
                score: sum / (end - start) as f64,
            });
        }
        start = end;
    }
    Ok(spans)
}

/// Convert forced-alignment spans from split CTC frames to spectrogram frames.
/// `subsampling_factor` is normally 8 and `split` is 1 or 2.
pub(super) fn spans_to_spectrogram(
    spans: &[CohereV2TokenSpan],
    subsampling_factor: usize,
    split: usize,
) -> Result<Vec<CohereV2FrameSpan>, CohereV2AlignmentError> {
    if subsampling_factor == 0 || split == 0 || subsampling_factor % split != 0 {
        return Err(CohereV2AlignmentError::InvalidShape(
            "subsampling factor must be divisible by split".to_string(),
        ));
    }
    let step = subsampling_factor / split;
    spans
        .iter()
        .map(|span| {
            span.start
                .checked_mul(step)
                .and_then(|start| {
                    span.end
                        .checked_mul(step)
                        .map(|end| CohereV2FrameSpan { start, end })
                })
                .ok_or_else(|| {
                    CohereV2AlignmentError::InvalidShape("span frame overflow".to_string())
                })
        })
        .collect()
}

/// Choose split=1 when possible, otherwise split=2, matching the processor's
/// faster-speech fallback.  Returns the repeated-frame log-probability buffer
/// and the spans on spectrogram frames.
pub(super) fn align_ctc_with_split(
    logits: &[f32],
    frames: usize,
    classes: usize,
    labels: &[u32],
    blank: u32,
    subsampling_factor: usize,
) -> Result<(CohereV2CtcAlignment, Vec<CohereV2FrameSpan>, usize), CohereV2AlignmentError> {
    if subsampling_factor == 0 {
        return Err(CohereV2AlignmentError::InvalidShape(
            "subsampling factor must be positive".to_string(),
        ));
    }
    let repeats = labels.windows(2).filter(|pair| pair[0] == pair[1]).count();
    let required = labels.len().saturating_add(repeats);
    let split = if frames.saturating_mul(1) >= required {
        1
    } else if frames.saturating_mul(2) >= required {
        2
    } else {
        return Err(CohereV2AlignmentError::TooFewFrames {
            frames,
            labels: labels.len(),
            repeats,
        });
    };
    let log_probs = log_softmax_frames(logits, frames, classes)?;
    let split_probs = if split == 1 {
        log_probs
    } else {
        let mut repeated = Vec::with_capacity(frames * 2 * classes);
        for frame in log_probs.chunks_exact(classes) {
            repeated.extend_from_slice(frame);
            repeated.extend_from_slice(frame);
        }
        repeated
    };
    let aligned = forced_align(&split_probs, frames * split, classes, labels, blank)?;
    let spans = spans_to_spectrogram(&aligned.spans, subsampling_factor, split)?;
    Ok((aligned, spans, split))
}

/// Build CTC targets from display text.  With a decoder tokenizer, words are
/// split using Metaspace and each display unit is encoded by decoder BPE;
/// CTC labels are then produced by the alignment tokenizer after NFKC +
/// full casefold.  Without a decoder tokenizer, CJK text uses a conservative
/// per-character fallback and is explicitly marked as such.
pub(super) fn alignment_targets(
    text: &str,
    language: Option<&str>,
    decoder: Option<&CohereV2DecoderTokenizer>,
    alignment: &CohereV2AlignmentTokenizer,
) -> Result<CohereV2AlignmentTargets, CohereV2AlignmentError> {
    let no_space = matches!(language, Some("ja" | "zh"))
        || (language.is_none() && is_chinese_or_japanese_script(text));
    let (units, kind) = if no_space {
        match decoder {
            Some(decoder) => {
                let normalized = decoder_normalize(text);
                let ids = decoder.encode_normalized(&normalized)?;
                let mut units = Vec::new();
                let mut current = String::new();
                for id in ids {
                    let piece = decoder.token(id).ok_or_else(|| {
                        CohereV2AlignmentError::InvalidShape(format!(
                            "decoder id {id} is unavailable"
                        ))
                    })?;
                    if piece == WORD_START_TOKEN {
                        if !current.is_empty() {
                            units.push(std::mem::take(&mut current));
                        }
                        continue;
                    }
                    current.push_str(&decoder.decode_piece(piece));
                }
                if !current.is_empty() {
                    units.push(current);
                }
                (units, CohereV2TokenizationKind::ExactDecoderBpe)
            }
            None => (
                cjk_fallback_units(text),
                CohereV2TokenizationKind::ConservativeCjkFallback,
            ),
        }
    } else {
        let normalized = decoder_normalize(text);
        let pieces = metaspace_units(&normalized);
        let mut units = Vec::new();
        for piece in pieces {
            let display = match decoder {
                Some(decoder) => {
                    // The Python code tokenizes the normalized text first and
                    // then converts each Metaspace pre-token to display text;
                    // it does not re-encode each display word for splitting.
                    decoder.decode_piece(&piece)
                }
                None => decode_piece_display(&piece),
            };
            if !display.is_empty() {
                units.push(display);
            }
        }
        (
            units,
            if decoder.is_some() {
                CohereV2TokenizationKind::ExactDecoderBpe
            } else {
                CohereV2TokenizationKind::ConservativeCjkFallback
            },
        )
    };
    let mut words = Vec::new();
    let mut labels = Vec::new();
    for unit in units {
        let normalized = nfkc_casefold(&unit);
        let normalized = alignment_normalize(&normalized);
        let ids = alignment.encode_normalized(&normalized)?;
        let word_labels = alignment.labels_without_blank(&ids);
        labels.extend_from_slice(&word_labels);
        words.push(CohereV2AlignmentWord {
            text: unit,
            labels: word_labels,
        });
    }
    let repeats = labels.windows(2).filter(|pair| pair[0] == pair[1]).count();
    Ok(CohereV2AlignmentTargets {
        words,
        labels,
        repeats,
        kind,
    })
}

fn decoder_normalize(text: &str) -> String {
    // The checkpoint decoder normalizer is SentencePiece nmt_nfkc followed by
    // a dummy prefix and space→▁ replacement.  It intentionally preserves
    // case and does not collapse repeated spaces.
    let nmt = super::alignment_tokenizer::sentencepiece_nmt_nfkc_for_decoder(text);
    let mut output = String::with_capacity(nmt.len() + WORD_START_TOKEN.len());
    output.push(WORD_START);
    output.push_str(&nmt.replace(' ', WORD_START_TOKEN));
    output
}

fn decode_piece_display(piece: &str) -> String {
    super::alignment_tokenizer::decode_piece_display(piece)
}

/// Place ordered word boundaries near CTC anchors.  Scores are log-sigmoid
/// start/end values, with a repeated final position for the last word end.
/// Returns `None` when no placement satisfies the windows/duration constraints.
pub(super) fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(usize, usize)],
    config: CohereV2BoundaryConfig,
) -> Option<Vec<CohereV2FrameSpan>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    if start_scores.len() != end_scores.len()
        || start_scores.is_empty()
        || !config.window_frames.is_finite()
        || !config.penalty.is_finite()
        || config.window_frames < 0.0
        || config.penalty < 0.0
    {
        return None;
    }
    let positions = start_scores.len();
    let unreachable = -1.0e18f64;
    let mut previous_start = 0usize;
    let mut previous_values: Option<Vec<f64>> = None;
    let mut previous_best: Vec<f64> = Vec::new();
    let mut previous_best_index: Vec<usize> = Vec::new();
    let mut backpointers: Vec<Option<(usize, Vec<usize>)>> = Vec::new();
    for boundary in 0..2 * anchors.len() {
        let anchor = if boundary % 2 == 0 {
            anchors[boundary / 2].0
        } else {
            anchors[boundary / 2].1
        } as f64;
        let low_f = (anchor - config.window_frames).floor().max(0.0);
        let high_f = (anchor + config.window_frames)
            .ceil()
            .min((positions - 1) as f64);
        if low_f > high_f || !low_f.is_finite() || !high_f.is_finite() {
            return None;
        }
        let low = low_f as usize;
        let high = high_f as usize;
        if low > high {
            return None;
        }
        let scores = if boundary % 2 == 0 {
            start_scores
        } else {
            end_scores
        };
        let mut values = Vec::with_capacity(high - low + 1);
        let mut pointers = Vec::with_capacity(high - low + 1);
        if previous_values.is_none() {
            for position in low..=high {
                values.push(scores[position] - config.penalty * (position as f64 - anchor).abs());
            }
            backpointers.push(None);
        } else {
            let gap = if boundary % 2 == 1 {
                config.min_duration_frames
            } else {
                0
            };
            let previous_len = previous_values.as_ref()?.len();
            for position in low..=high {
                let latest = (position as isize - gap as isize)
                    .min(previous_start as isize + previous_len as isize - 1)
                    - previous_start as isize;
                if latest < 0 {
                    values.push(unreachable);
                    pointers.push(0);
                    continue;
                }
                let latest = latest as usize;
                let best = previous_best[latest];
                if best > unreachable / 2.0 {
                    values.push(
                        scores[position] - config.penalty * (position as f64 - anchor).abs() + best,
                    );
                    pointers.push(previous_best_index[latest]);
                } else {
                    values.push(unreachable);
                    pointers.push(0);
                }
            }
            backpointers.push(Some((previous_start, pointers)));
        }
        if values.iter().copied().fold(f64::NEG_INFINITY, f64::max) < unreachable / 2.0 {
            return None;
        }
        previous_start = low;
        previous_values = Some(values.clone());
        let mut best = f64::NEG_INFINITY;
        let mut best_index = 0usize;
        let mut running_best = Vec::with_capacity(values.len());
        let mut running_index = Vec::with_capacity(values.len());
        for (index, &value) in values.iter().enumerate() {
            if value >= best {
                best = value;
                best_index = index;
            }
            running_best.push(best);
            running_index.push(best_index);
        }
        previous_best = running_best;
        previous_best_index = running_index;
    }
    let values = previous_values?;
    let mut final_index = 0usize;
    for index in 1..values.len() {
        // np.argmax chooses the first maximum.
        if values[index] > values[final_index] {
            final_index = index;
        }
    }
    let mut position = previous_start + final_index;
    let mut path = vec![position];
    let mut window_start = previous_start;
    for boundary in (1..2 * anchors.len()).rev() {
        let (start, indices) = backpointers[boundary].as_ref()?;
        let relative = position.checked_sub(window_start)?;
        let index = *indices.get(relative)?;
        position = (*start).checked_add(index)?;
        window_start = *start;
        path.push(position);
    }
    path.reverse();
    let mut result = Vec::with_capacity(anchors.len());
    for word in 0..anchors.len() {
        result.push(CohereV2FrameSpan {
            start: *path.get(2 * word)?,
            end: *path.get(2 * word + 1)?,
        });
    }
    Some(result)
}

/// CTC fallback timing for words whose labels have spans.  Ends are capped at
/// `total_spectrogram_frames`; words with no labels are omitted.
pub(super) fn ctc_word_spans(
    words: &[CohereV2AlignmentWord],
    label_spans: &[CohereV2FrameSpan],
    total_spectrogram_frames: usize,
    hop_seconds: f64,
) -> Result<Vec<(String, f64, f64)>, CohereV2AlignmentError> {
    if hop_seconds < 0.0 || !hop_seconds.is_finite() {
        return Err(CohereV2AlignmentError::InvalidShape(
            "invalid hop duration".to_string(),
        ));
    }
    let mut span_index = 0usize;
    let mut output = Vec::new();
    for word in words {
        if word.labels.is_empty() {
            continue;
        }
        let first = *label_spans
            .get(span_index)
            .ok_or(CohereV2AlignmentError::NoAlignment)?;
        span_index += 1;
        let mut last = first;
        for _ in 1..word.labels.len() {
            last = *label_spans
                .get(span_index)
                .ok_or(CohereV2AlignmentError::NoAlignment)?;
            span_index += 1;
        }
        let start = first.start as f64 * hop_seconds;
        let end = (last.end.min(total_spectrogram_frames)) as f64 * hop_seconds;
        output.push((word.text.clone(), start, end));
    }
    if span_index != label_spans.len() {
        return Err(CohereV2AlignmentError::InvalidShape(
            "label span count does not match target labels".to_string(),
        ));
    }
    Ok(output)
}

/// Convert alignment-head logits to measured word timestamps, degrading to no
/// words on any tokenizer, CTC, or boundary failure.
///
/// `ctc_logits` is `[encoder_frames, ctc_classes]` with each frame's
/// classes contiguous, and `boundary_logits`, when present, is
/// `[2, mel_frames]` with each frame's start/end pair contiguous.
#[allow(clippy::too_many_arguments)]
pub(super) fn word_timestamps(
    text: &str,
    language: Option<&str>,
    alignment: &CohereV2AlignmentTokenizer,
    decoder: Option<&CohereV2DecoderTokenizer>,
    ctc_logits: &[f32],
    ctc_frames: usize,
    ctc_classes: usize,
    boundary_logits: Option<&[f32]>,
    mel_frames: usize,
    hop_seconds: f64,
    subsampling_factor: usize,
) -> Vec<crate::api::backend::WordTimestamp> {
    let result = try_word_timestamps(
        text,
        language,
        alignment,
        decoder,
        ctc_logits,
        ctc_frames,
        ctc_classes,
        boundary_logits,
        mel_frames,
        hop_seconds,
        subsampling_factor,
    );
    result.unwrap_or_default()
}

#[allow(clippy::too_many_arguments)]
fn try_word_timestamps(
    text: &str,
    language: Option<&str>,
    alignment: &CohereV2AlignmentTokenizer,
    decoder: Option<&CohereV2DecoderTokenizer>,
    ctc_logits: &[f32],
    ctc_frames: usize,
    ctc_classes: usize,
    boundary_logits: Option<&[f32]>,
    mel_frames: usize,
    hop_seconds: f64,
    subsampling_factor: usize,
) -> Result<Vec<crate::api::backend::WordTimestamp>, CohereV2AlignmentError> {
    use crate::api::backend::WordTimestamp;
    if text.trim().is_empty() || ctc_frames == 0 || mel_frames == 0 {
        return Ok(Vec::new());
    }
    let no_space = matches!(language, Some("ja" | "zh"))
        || (language.is_none() && is_chinese_or_japanese_script(text));
    // Exact CJK token timestamps need the decoder BPE merge table, which the
    // published packs do not carry. Degrade to no words rather than inventing
    // token spans from a different tokenizer.
    if no_space && decoder.is_none() {
        return Ok(Vec::new());
    }
    let targets = alignment_targets(text, language, decoder, alignment)?;
    if targets.labels.is_empty() {
        return Ok(Vec::new());
    }
    let (_aligned, label_spans, _split) = align_ctc_with_split(
        ctc_logits,
        ctc_frames,
        ctc_classes,
        &targets.labels,
        alignment.blank_id(),
        subsampling_factor,
    )?;
    if label_spans.len() != targets.labels.len() {
        return Err(CohereV2AlignmentError::NoAlignment);
    }
    let ctc_timed = ctc_word_spans(&targets.words, &label_spans, mel_frames, hop_seconds)?;
    let Some(boundary_logits) = boundary_logits else {
        return Ok(to_word_timestamps(ctc_timed));
    };
    if boundary_logits.len() != mel_frames * 2 {
        return Ok(to_word_timestamps(ctc_timed));
    }
    // Reference appends a repeated last position so a word may end at
    // `mel_frames`, and uses log-sigmoid f32 scores in f64 DP arithmetic.
    let mut start_scores = Vec::with_capacity(mel_frames + 1);
    let mut end_scores = Vec::with_capacity(mel_frames + 1);
    // Boundary logits are `[2, mel_frames]` with channel as ne0, so each
    // frame's start/end pair is contiguous.
    for frame in 0..mel_frames {
        let start = boundary_logits[frame * 2];
        let end = boundary_logits[frame * 2 + 1];
        start_scores.push(log_sigmoid_f32(start));
        end_scores.push(log_sigmoid_f32(end));
    }
    start_scores.push(start_scores[mel_frames - 1]);
    end_scores.push(end_scores[mel_frames - 1]);
    let mut anchors = Vec::new();
    let mut span_index = 0usize;
    for word in &targets.words {
        if word.labels.is_empty() {
            continue;
        }
        let first = label_spans[span_index];
        span_index += word.labels.len() - 1;
        let last = label_spans[span_index];
        span_index += 1;
        anchors.push((first.start, last.end.min(mel_frames)));
    }
    let Some(placed) = place_word_boundaries(
        &start_scores,
        &end_scores,
        &anchors,
        CohereV2BoundaryConfig::default(),
    ) else {
        return Ok(to_word_timestamps(ctc_timed));
    };
    let labeled_words = targets
        .words
        .iter()
        .filter(|word| !word.labels.is_empty())
        .map(|word| word.text.as_str());
    let mut timed = Vec::with_capacity(placed.len());
    for ((word, (_, _, _)), span) in labeled_words.zip(&ctc_timed).zip(&placed) {
        timed.push(WordTimestamp {
            word: word.to_owned(),
            start: (span.start as f64 * hop_seconds) as f32,
            end: (span.end as f64 * hop_seconds) as f32,
            confidence: None,
            speaker: None,
        });
    }
    Ok(timed)
}

fn to_word_timestamps(timed: Vec<(String, f64, f64)>) -> Vec<crate::api::backend::WordTimestamp> {
    timed
        .into_iter()
        .map(|(word, start, end)| crate::api::backend::WordTimestamp {
            word,
            start: start as f32,
            end: end as f32,
            confidence: None,
            speaker: None,
        })
        .collect()
}

fn log_sigmoid_f32(value: f32) -> f64 {
    if value >= 0.0 {
        -(1.0 + (-value).exp()).ln() as f64
    } else {
        (value - (1.0 + value.exp()).ln()) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn logits(rows: &[&[f32]]) -> Vec<f32> {
        rows.iter().flat_map(|row| row.iter().copied()).collect()
    }

    fn zero_rows(frames: usize) -> Vec<f32> {
        vec![0.0; frames * 3]
    }

    #[test]
    fn log_softmax_and_shape_validation() {
        let values = log_softmax_frames(&logits(&[&[0.0, 0.0], &[1.0, -1.0]]), 2, 2).unwrap();
        assert!((values[0] + std::f64::consts::LN_2).abs() < 1e-6);
        assert!(log_softmax_frames(&[0.0], 1, 2).is_err());
        assert!(log_softmax_frames(&[f32::NAN, 0.0], 1, 2).is_err());
    }

    #[test]
    fn synthetic_ctc_paths_and_repeated_labels() {
        let zeros = zero_rows(4);
        let probs = log_softmax_frames(&zeros, 4, 3).unwrap();
        let aligned = forced_align(&probs, 4, 3, &[0, 0], 2).unwrap();
        assert_eq!(aligned.path, vec![0, 2, 0, 0]);
        assert_eq!(aligned.spans.len(), 2);
        assert_eq!((aligned.spans[0].start, aligned.spans[0].end), (0, 1));
        assert_eq!((aligned.spans[1].start, aligned.spans[1].end), (2, 4));

        let zeros = zero_rows(3);
        let probs = log_softmax_frames(&zeros, 3, 3).unwrap();
        let aligned = forced_align(&probs, 3, 3, &[0, 1], 2).unwrap();
        assert_eq!(aligned.path, vec![0, 1, 1]);
        assert_eq!(aligned.spans.len(), 2);
    }

    #[test]
    fn ctc_rejects_bad_targets_and_short_inputs() {
        let probs = vec![0.0; 3 * 3];
        assert!(forced_align(&probs, 3, 3, &[2], 2).is_err());
        assert!(forced_align(&probs, 3, 3, &[3], 2).is_err());
        assert!(forced_align(&probs, 3, 3, &[0, 0, 0], 2).is_err());
        assert!(forced_align(&[], 0, 3, &[], 2).is_err());
    }

    #[test]
    fn split_two_repeats_interleave_log_probs() {
        let zeros = zero_rows(2);
        let (aligned, spans, split) = align_ctc_with_split(&zeros, 2, 3, &[0, 0], 2, 8).unwrap();
        assert_eq!(split, 2);
        assert_eq!(aligned.path.len(), 4);
        assert_eq!(spans.len(), 2);
        assert!(spans_to_spectrogram(&aligned.spans, 8, 2).is_ok());
        assert!(spans_to_spectrogram(&aligned.spans, 7, 2).is_err());
    }

    #[test]
    fn merge_tokens_drops_blanks_and_averages() {
        let spans = merge_tokens(&[0, 0, 1, 1, 0, 2], &[1.0, 3.0, 2.0, 4.0, 8.0, 6.0], 2).unwrap();
        assert_eq!(spans.len(), 3);
        assert_eq!(spans[0].score, 2.0);
        assert_eq!((spans[0].start, spans[0].end), (0, 2));
        assert_eq!(spans[1].score, 3.0);
        assert_eq!(spans[2].token, 0);
        assert!(merge_tokens(&[0], &[], 1).is_err());
    }

    #[test]
    fn boundary_dp_respects_order_windows_and_duration() {
        let starts = vec![0.0; 12];
        let ends = vec![0.0; 12];
        let anchors = [(2, 5), (7, 10)];
        let config = CohereV2BoundaryConfig {
            window_frames: 2.0,
            penalty: 0.05,
            min_duration_frames: 2,
        };
        let placed = place_word_boundaries(&starts, &ends, &anchors, config).unwrap();
        assert_eq!(placed.len(), 2);
        assert!(placed[0].end >= placed[0].start + 2);
        assert!(placed[1].start >= placed[0].end);
        assert!(
            place_word_boundaries(
                &starts,
                &ends,
                &anchors,
                CohereV2BoundaryConfig {
                    window_frames: 0.0,
                    penalty: 0.0,
                    min_duration_frames: 20,
                }
            )
            .is_none()
        );
        assert!(
            place_word_boundaries(&[], &[], &[], config)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn boundary_dp_exact_tie_uses_latest_running_max() {
        let starts = vec![0.0; 5];
        let ends = vec![0.0; 5];
        let placed = place_word_boundaries(
            &starts,
            &ends,
            &[(1, 3)],
            CohereV2BoundaryConfig {
                window_frames: 2.0,
                penalty: 0.0,
                min_duration_frames: 1,
            },
        )
        .unwrap();
        assert_eq!(placed, vec![CohereV2FrameSpan { start: 0, end: 1 }]);
    }

    #[test]
    fn ctc_word_spans_cap_end_and_skip_unlabelled_words() {
        let words = vec![
            CohereV2AlignmentWord {
                text: "a".into(),
                labels: vec![1, 2],
            },
            CohereV2AlignmentWord {
                text: "!".into(),
                labels: vec![],
            },
            CohereV2AlignmentWord {
                text: "b".into(),
                labels: vec![3],
            },
        ];
        let spans = vec![
            CohereV2FrameSpan { start: 1, end: 2 },
            CohereV2FrameSpan { start: 3, end: 4 },
            CohereV2FrameSpan { start: 8, end: 12 },
        ];
        let timed = ctc_word_spans(&words, &spans, 10, 0.01).unwrap();
        assert_eq!(timed.len(), 2);
        assert_eq!(timed[0].1, 0.01);
        assert_eq!(timed[0].2, 0.04);
        assert_eq!(timed[1].2, 0.10);
    }

    #[test]
    fn tokenizer_targets_report_fallback_kind() {
        let alignment = CohereV2AlignmentTokenizer::from_sparse_tables(
            vec!["<unk>".into(), "a".into(), "b".into(), "▁".into()],
            &[],
        )
        .unwrap();
        let targets = alignment_targets("你好", None, None, &alignment).unwrap();
        assert_eq!(
            targets.kind,
            CohereV2TokenizationKind::ConservativeCjkFallback
        );
        assert!(!targets.labels.is_empty());
    }
}
