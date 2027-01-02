use super::*;

pub(super) fn longform_planning_error_to_backend(
    error: LongFormSlicePlanningError<BackendError>,
) -> BackendError {
    match error {
        LongFormSlicePlanningError::Planning(LongFormSliceError::Canceled) => {
            BackendError::TranscriptionCanceled
        }
        LongFormSlicePlanningError::Planning(error) => BackendError::NativeFailClosed {
            reason: format!("could not build longform slice plan: {error}"),
        },
        LongFormSlicePlanningError::PackedAudioAdmission(error) => error,
    }
}

/// Render one truncated slice for the `core.native.decode.truncated`
/// provenance string: `<index>@<seconds>s:<reason>:input=[<start>s,<end>s)`, or `<index>@?:<reason>:input=[<start>s,<end>s)`
/// when the family emits no intra-decode timestamps to anchor it (see
/// [`DecodeTruncation::transcript_covers_up_to_seconds`]). Reporting `?` keeps
/// the missing anchor legible instead of substituting the clip length, which
/// would read as "nothing was lost".
pub(super) fn format_truncated_slice_provenance(
    slice_index: usize,
    truncation: &DecodeTruncation,
    source_audio_range: DecodeSourceAudioRange,
) -> String {
    format!(
        "{slice_index}@{}:{}:input=[{}s,{}s)",
        format_truncation_anchor(truncation),
        truncation.reason.as_str(),
        source_audio_range.start_seconds,
        source_audio_range.end_seconds,
    )
}

pub(super) fn format_truncated_slice_provenance_for_single_pass(
    truncation: &DecodeTruncation,
    source_audio_range: DecodeSourceAudioRange,
) -> String {
    format!(
        "single-pass@{}:{}:input=[{}s,{}s)",
        format_truncation_anchor(truncation),
        truncation.reason.as_str(),
        source_audio_range.start_seconds,
        source_audio_range.end_seconds,
    )
}

/// Map one decode's processed input window back to its original recording.
/// The range deliberately describes the whole window given to the decoder,
/// including any planner overlap, rather than inventing an exact omitted span.
pub(super) fn source_audio_range_for_slice(
    slice: &crate::longform::AudioSlice,
    timeline: &TimelineMap,
) -> DecodeSourceAudioRange {
    const LONGFORM_SAMPLE_RATE_HZ: f32 = 16_000.0;
    DecodeSourceAudioRange {
        start_seconds: timeline
            .map_processed_to_original_seconds(slice.start_sample as f32 / LONGFORM_SAMPLE_RATE_HZ),
        end_seconds: timeline
            .map_processed_to_original_seconds(slice.end_sample as f32 / LONGFORM_SAMPLE_RATE_HZ),
    }
}

fn format_truncation_anchor(truncation: &DecodeTruncation) -> String {
    truncation
        .transcript_covers_up_to_seconds
        .map(|seconds| format!("{seconds:.2}s"))
        .unwrap_or_else(|| "?".to_string())
}

/// Minimum content duration (12 s at 16 kHz) for a `DegenerateRepeatGuard`
/// longform slice to qualify for bounded 1-pass sub-slice tail recovery.
const REPEAT_RECOVERY_MIN_SLICE_SAMPLES: usize = 12 * 16_000;

fn repeat_recovery_sub_slice_options() -> LongFormOptions {
    LongFormOptions {
        mode: LongFormMode::Energy,
        chunk_seconds: 6.0,
        overlap_seconds: 0.0,
        min_chunk_seconds: 2.0,
        max_chunk_seconds: 8.0,
        padding_seconds: 0.0,
        energy_split_search_seconds: 2.0,
        suppress_silent_slices: false,
        carry_prompt_across_slices: false,
        ..LongFormOptions::default()
    }
}

pub(super) struct RepeatRecovery {
    pub(super) parts: Vec<SliceTranscript>,
    // At most one omitted window, since the public range map is keyed by parent index.
    pub(super) gap: Option<crate::longform::AudioSlice>,
}

// Never recurse. Stage all results before committing any text or provenance.
pub(super) fn try_recover_degenerate_repeat_slice(
    audio: &[f32],
    parent: &crate::longform::AudioSlice,
    original: &str,
    truncation: &DecodeTruncation,
    budget: &mut usize,
    mut decode: impl FnMut(&crate::longform::AudioSlice) -> Result<GgmlAsrExecutionResult, BackendError>,
) -> Result<Option<RepeatRecovery>, BackendError> {
    if truncation.reason != DecodeTruncationReason::DegenerateRepeatGuard
        || *budget < 2
        || !(REPEAT_RECOVERY_MIN_SLICE_SAMPLES..=30 * 16000)
            .contains(&parent.content_duration_samples())
    {
        return Ok(None);
    }
    // Preserve signs, decimals, separators and units. Ignore only sentence
    // punctuation and spacing commonly inserted at Chinese slice boundaries.
    let normalize = |text: &str| {
        text.chars()
            .filter(|c| !matches!(c, ' ' | '，' | '。' | '！' | '？'))
            .collect::<String>()
    };
    let prefix = normalize(original);
    if !prefix.chars().any(char::is_alphanumeric) {
        return Ok(None);
    }
    let base = parent.content_start_sample;
    let Some(samples) = audio.get(base..parent.content_end_sample) else {
        return Ok(None);
    };
    let Ok(plan) = plan_longform_slices(samples, 16000, &repeat_recovery_sub_slice_options(), None)
    else {
        return Ok(None);
    };
    if !(2..=(*budget).min(6)).contains(&plan.slices.len()) || plan.processed_audio.is_some() {
        return Ok(None);
    }
    let mut parts = Vec::new();
    let mut text = String::new();
    let mut cursor = base;
    let mut gap = None;
    let mut tail_start = prefix.len();
    for mut slice in plan.slices {
        slice.start_sample += base;
        slice.end_sample += base;
        slice.content_start_sample += base;
        slice.content_end_sample += base;
        if slice.start_sample != cursor || slice.end_sample > parent.content_end_sample {
            return Ok(None);
        }
        cursor = slice.end_sample;
        *budget -= 1;
        let result = decode(&slice)?;
        if let Some(stop) = result.decode_truncation {
            // A single looping middle window may be omitted only after
            // the entire original prefix has been independently recovered.
            if gap.is_some()
                || stop.reason != DecodeTruncationReason::DegenerateRepeatGuard
                || !text.starts_with(&prefix)
            {
                return Ok(None);
            }
            gap = Some(slice);
            tail_start = text.len();
            continue;
        }
        let transcription = result.transcription;
        let part = SliceTranscript {
            slice,
            text: transcription.text,
            segments: transcription.segments,
            time_domain: SegmentTimeDomain::RelativeToSliceInput,
            diarization: Vec::new(),
        };
        let words = if part.segments.is_empty() {
            normalize(&part.text)
        } else {
            part.segments
                .iter()
                .map(|seg| normalize(&seg.text))
                .collect()
        };
        // Across an omitted window the decodes are seconds apart. A
        // shared single character there is not an adjacent seam replay.
        let after_gap = gap.is_some() && text.len() == tail_start;
        if !words.chars().any(char::is_alphanumeric)
            || words.char_indices().skip(1).any(|(i, _)| {
                text.ends_with(&words[..i]) && (!after_gap || words[..i].chars().nth(1).is_some())
            })
            || text.ends_with(&words)
        {
            return Ok(None);
        }
        text.push_str(&words);
        if !prefix.starts_with(&text) && !text.starts_with(&prefix) {
            return Ok(None);
        }
        parts.push(part);
    }
    if cursor != parent.content_end_sample
        || !text.get(tail_start..).is_some_and(|tail| {
            let mut content = tail.chars().filter(|c| c.is_alphanumeric());
            content
                .next()
                .is_some_and(|first| content.any(|c| c != first))
                && !text[..tail_start].contains(tail)
        })
    {
        return Ok(None);
    }
    Ok(Some(RepeatRecovery { parts, gap }))
}

/// Minimum head a clean decode must have skipped before a head refill is
/// worth a decoder pass. Shorter skips are within the planner's overlap and
/// the ordinary seam trim.
const HEAD_REFILL_MIN_SKIPPED_SECONDS: f32 = 4.0;

/// Minimum VAD-attested speech inside the skipped head before it is treated
/// as lost speech rather than a quiet lead-in. A head the VAD does not attest
/// is silence or a bed, and re-decoding it buys hallucinated text.
const HEAD_REFILL_MIN_ATTESTED_SECONDS: f32 = 0.5;

/// The head slice a clean late-start decode turns into a refill re-decode, or
/// `None` when there is nothing to recover.
///
/// A clean decode can place its first word far into its window: the decoder
/// attends to a later region and emits nothing for the opening seconds (bibi's
/// [116,146) slice began at "Wait," 10.69 s in). The next planned window starts
/// at this window's end, so the skipped head is decoded by nobody. The refill
/// re-runs exactly that head as its own slice -- a fresh encode, which is what
/// makes it work where re-decoding the parent's head rows does not: the
/// 30 s encode is what suppressed them -- and the caller pushes it before the
/// parent, whose claimed content start then moves to the first placed word.
///
/// Only the VAD-attested shape spawns: a head the VAD does not cover is a
/// quiet lead-in, not lost speech. `planned_slice_count` refuses a refill of a
/// refill (a recovery slice's index is past the planner's range).
pub(super) fn head_refill_slice(
    parent: &crate::longform::AudioSlice,
    first_word_start_sample: usize,
    sample_rate_hz: u32,
    spans: &[crate::longform::LongFormVadSlice],
    planned_slice_count: usize,
    index: usize,
) -> Option<crate::longform::AudioSlice> {
    if parent.index >= planned_slice_count {
        return None;
    }
    let head_start = parent.content_start_sample;
    if first_word_start_sample <= head_start {
        return None;
    }
    let rate = f64::from(sample_rate_hz);
    let skipped = first_word_start_sample - head_start;
    if (skipped as f64) < f64::from(HEAD_REFILL_MIN_SKIPPED_SECONDS) * rate {
        return None;
    }
    let attested = spans
        .iter()
        .map(|span| {
            span.end_sample
                .min(first_word_start_sample)
                .saturating_sub(span.start_sample.max(head_start))
        })
        .max()
        .unwrap_or(0);
    if (attested as f64) < f64::from(HEAD_REFILL_MIN_ATTESTED_SECONDS) * rate {
        return None;
    }
    Some(crate::longform::AudioSlice {
        index,
        kind: crate::longform::AudioSliceKind::Fixed,
        start_sample: head_start,
        end_sample: first_word_start_sample,
        content_start_sample: head_start,
        content_end_sample: first_word_start_sample,
    })
}

/// Union length, in seconds, of the word windows inside `[from_sample,
/// to_sample]` (relative to the slice input). A head refill must actually
/// retile the skipped audio to count as recovered speech: a decode that drops
/// a filler word or two at the very end of the head covers almost none of it,
/// and adopting that would only add hallucinated text in front of the parent.
pub(super) fn word_window_union_seconds(
    segments: &[crate::Segment],
    from_sample: usize,
    to_sample: usize,
    sample_rate_hz: u32,
) -> f32 {
    let rate = f64::from(sample_rate_hz);
    let mut spans: Vec<(f64, f64)> = segments
        .iter()
        .flat_map(|segment| segment.words.iter())
        .map(|word| {
            (
                (f64::from(word.start) * rate).max(from_sample as f64),
                (f64::from(word.end) * rate).min(to_sample as f64),
            )
        })
        .filter(|(start, end)| end > start)
        .collect();
    spans.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut covered = 0.0f64;
    let mut current: Option<(f64, f64)> = None;
    for (start, end) in spans {
        match current {
            Some((cur_start, cur_end)) if start <= cur_end => {
                current = Some((cur_start, cur_end.max(end)));
            }
            Some((cur_start, cur_end)) => {
                covered += cur_end - cur_start;
                current = Some((start, end));
            }
            None => current = Some((start, end)),
        }
    }
    if let Some((start, end)) = current {
        covered += end - start;
    }
    (covered / rate) as f32
}

/// The sample (in the slice's audio buffer) at which a decode's first placed
/// word starts: the minimum word start across all segments. `None` when the
/// family emitted no words -- a decode without intra-decode timestamps cannot
/// measure where its coverage began.
pub(super) fn first_word_start_sample(
    slice: &crate::longform::AudioSlice,
    transcription: &crate::Transcription,
    sample_rate_hz: u32,
) -> Option<usize> {
    let start_seconds = transcription
        .segments
        .iter()
        .flat_map(|segment| segment.words.iter())
        .map(|word| word.start)
        .fold(f32::INFINITY, f32::min);
    if !start_seconds.is_finite() || start_seconds <= 0.0 {
        return None;
    }
    let start = slice.start_sample as f64 + f64::from(start_seconds) * f64::from(sample_rate_hz);
    Some((start.round() as usize).min(slice.end_sample))
}

/// The sample (in the slice's audio buffer) at which a decode's last placed
/// word ends. `None` when the family emitted no words.
pub(super) fn last_word_end_sample(
    slice: &crate::longform::AudioSlice,
    transcription: &crate::Transcription,
    sample_rate_hz: u32,
) -> Option<usize> {
    let end_seconds = transcription
        .segments
        .iter()
        .flat_map(|segment| segment.words.iter())
        .map(|word| word.end)
        .fold(0.0_f32, f32::max);
    if !end_seconds.is_finite() || end_seconds <= 0.0 {
        return None;
    }
    let end = slice.start_sample as f64 + f64::from(end_seconds) * f64::from(sample_rate_hz);
    Some((end.round() as usize).min(slice.end_sample))
}

/// Whether a refill decode's word stream is a short repeated bigram loop
/// ("Sorry." x8, "da da da") rather than recovered speech: one normalized
/// word pair repeats at least three times and accounts for at least half of
/// all adjacent pairs.
pub(super) fn refill_is_loop_shaped(segments: &[crate::Segment]) -> bool {
    const REFILL_LOOP_MIN_REPEATS: usize = 3;
    const REFILL_LOOP_MIN_PAIR_SHARE: f32 = 0.5;
    let units: Vec<String> = segments
        .iter()
        .flat_map(|segment| segment.words.iter())
        .flat_map(|word| crate::longform::normalize_words(&word.word))
        .collect();
    let pairs = units.len().saturating_sub(1);
    if pairs == 0 {
        return false;
    }
    let mut counts: std::collections::BTreeMap<(&str, &str), usize> =
        std::collections::BTreeMap::new();
    for pair in units.windows(2) {
        *counts
            .entry((pair[0].as_str(), pair[1].as_str()))
            .or_default() += 1;
    }
    counts.values().copied().max().is_some_and(|best| {
        best >= REFILL_LOOP_MIN_REPEATS && best as f32 / pairs as f32 >= REFILL_LOOP_MIN_PAIR_SHARE
    })
}

#[cfg(test)]
mod head_refill_tests {
    use super::*;
    use crate::longform::{AudioSlice, AudioSliceKind, LongFormVadSlice};

    const RATE: u32 = 16_000;

    fn slice(start_seconds: f32, end_seconds: f32) -> AudioSlice {
        let start_sample = (start_seconds * RATE as f32) as usize;
        let end_sample = (end_seconds * RATE as f32) as usize;
        AudioSlice {
            index: 4,
            kind: AudioSliceKind::Energy,
            start_sample,
            end_sample,
            content_start_sample: start_sample,
            content_end_sample: end_sample,
        }
    }

    fn vad_slice(start_seconds: f32, end_seconds: f32) -> LongFormVadSlice {
        LongFormVadSlice {
            start_sample: (start_seconds * RATE as f32) as usize,
            end_sample: (end_seconds * RATE as f32) as usize,
        }
    }

    #[test]
    fn head_refill_spawns_on_attested_skipped_head() {
        // bibi's [116,146) slice: first word at 126.69 s, VAD speech from
        // 117.5 s. The refill is the skipped head, claimed up to that word.
        let parent = slice(116.0, 146.0);
        let first_word_start = (126.69 * RATE as f32) as usize;
        let head = head_refill_slice(
            &parent,
            first_word_start,
            RATE,
            &[vad_slice(117.5, 126.0)],
            6,
            6,
        )
        .expect("a VAD-attested skipped head must spawn a refill");
        assert_eq!(head.start_sample, (116.0 * RATE as f32) as usize);
        assert_eq!(head.end_sample, first_word_start);
        assert_eq!(head.content_start_sample, head.start_sample);
        assert_eq!(head.content_end_sample, head.end_sample);
        assert_eq!(head.index, 6);
        assert!(matches!(head.kind, AudioSliceKind::Fixed));
    }

    #[test]
    fn head_refill_refuses_unattested_or_short_head() {
        let parent = slice(116.0, 146.0);
        let late = (126.69 * RATE as f32) as usize;
        assert!(
            head_refill_slice(&parent, late, RATE, &[], 6, 6).is_none(),
            "no VAD attestation is a quiet lead-in, not lost speech"
        );
        assert!(
            head_refill_slice(&parent, late, RATE, &[vad_slice(117.5, 117.7)], 6, 6).is_none(),
            "a VAD blip is below the attestation floor"
        );
        let early = (118.0 * RATE as f32) as usize;
        assert!(
            head_refill_slice(&parent, early, RATE, &[vad_slice(116.0, 118.0)], 6, 6).is_none(),
            "a skip inside the ordinary overlap is not worth a pass"
        );
    }

    #[test]
    fn head_refill_of_a_refill_is_refused() {
        // A recovery slice (index past the planner's range) must not chain.
        let parent = slice(116.0, 146.0);
        assert!(
            head_refill_slice(
                &parent,
                (126.69 * RATE as f32) as usize,
                RATE,
                &[vad_slice(117.5, 126.0)],
                3,
                3,
            )
            .is_none()
        );
    }

    #[test]
    fn word_window_union_measures_covered_seconds() {
        let segments = vec![crate::Segment {
            start: 0.0,
            end: 5.0,
            text: "x".into(),
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words: vec![
                crate::WordTimestamp {
                    speaker: None,
                    word: "a".into(),
                    start: 0.0,
                    end: 1.0,
                    confidence: None,
                },
                crate::WordTimestamp {
                    speaker: None,
                    word: "b".into(),
                    start: 0.5,
                    end: 1.5,
                    confidence: None,
                },
                crate::WordTimestamp {
                    speaker: None,
                    word: "c".into(),
                    start: 3.0,
                    end: 4.0,
                    confidence: None,
                },
            ],
        }];
        let all = word_window_union_seconds(&segments, 0, (5.0 * RATE as f32) as usize, RATE);
        assert!(
            (all - 2.5).abs() < 1e-3,
            "union of 0-1.5 and 3-4 s, got {all}"
        );
        let clamped = word_window_union_seconds(&segments, 0, (1.0 * RATE as f32) as usize, RATE);
        assert!(
            (clamped - 1.0).abs() < 1e-3,
            "clamped to window, got {clamped}"
        );
    }

    #[test]
    fn refill_is_loop_shaped_detects_bigram_loops_only() {
        let seg = |words: &[&str]| {
            vec![crate::Segment {
                start: 0.0,
                end: 10.0,
                text: words.join(" "),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: words
                    .iter()
                    .enumerate()
                    .map(|(i, w)| crate::WordTimestamp {
                        speaker: None,
                        word: (*w).to_string(),
                        start: i as f32,
                        end: i as f32 + 0.5,
                        confidence: None,
                    })
                    .collect(),
            }]
        };
        assert!(refill_is_loop_shaped(&seg(&[
            "Sorry.", "Sorry.", "Sorry.", "Sorry."
        ])));
        assert!(!refill_is_loop_shaped(&seg(&[
            "Hello", "world", "this", "is", "speech"
        ])));
        assert!(!refill_is_loop_shaped(&seg(&["only"])));
    }
}
