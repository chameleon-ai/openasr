//! Turn normalization for nemotron-transcribe's in-decoder diarization.
//!
//! The diarize prompt asks the decoder to write `<spk:N>` tags as ordinary BPE
//! text, and the CTC aligner already attributes every word to the tag stream
//! (and Sortformer column) it was decoded under. What the executor used to
//! return was the raw tagged text in one speaker-less [`Segment`]; this module
//! turns that transport markup into the engine's shared representation: clean
//! turn segments carrying recording-local `SPEAKER_NN` labels, with the tags
//! removed from every text surface.
//!
//! # Policy
//!
//! - The tags are transport, never content: they are stripped on every path,
//!   including the degrade path below.
//! - A label is only emitted for a tag the model actually asserted. Text
//!   before the first tag is `tag = -1`, which has no speaker: the reference
//!   maps it to `speaker = -1`, and inventing a label from the dominant
//!   Sortformer column would attribute words the model never attributed.
//! - Labels survive only when the request asked for speakers
//!   (`in_decoder_speakers`); the turn segmentation itself is unconditional,
//!   mirroring `moss_transcribe_diarize::speaker_segments`.
//! - Degrade shape: an unparsable tag stream (or a token stream that does not
//!   line up with the aligner's target units) returns one speaker-less
//!   segment spanning the slice with the tags stripped. Words are never
//!   dropped; only the structure overlay is withheld.
//!
//! The 0-based `SPEAKER_{tag:02}` convention is [`SpeakerId::label`]'s, the
//! same one cohere and MOSS emit. The reference transport numbers speakers
//! from 1, but that is a display choice made downstream, not part of the
//! recording-local label.
//!
//! [`SpeakerId::label`]: crate::diarize::contract::SpeakerId::label

use crate::api::backend::Segment;

use super::ctc_align::{TranscriptWord, WordRow, speaker_tag_at, split_whitespace};

/// One decode normalized into turns.
pub(crate) struct NormalizedSpeakerTurns {
    /// Ordered, non-overlapping segments with tag-free text. Labels are
    /// present only when the request asked for speakers and the run asserted
    /// a tag.
    pub(crate) segments: Vec<Segment>,
    /// The flat transcript, tag-free, consistent with `segments`.
    pub(crate) text: String,
}

impl NormalizedSpeakerTurns {
    fn degraded(text: &str, duration: f32) -> Self {
        let text = strip_speaker_tags(text);
        Self {
            segments: vec![Segment {
                start: 0.0,
                end: duration.max(0.0),
                text: text.clone(),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: Vec::new(),
            }],
            text,
        }
    }
}

/// Removes well-formed `<spk:N>` occurrences (the exact rule the aligner uses
/// to recognize them) and collapses the whitespace runs the removal leaves.
/// Malformed fragments such as `<spk:x>` are not speaker tags and stay; the
/// executor's scaffolding stripper already removed those.
pub(crate) fn strip_speaker_tags(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some((end, _)) = speaker_tag_at(bytes, i) {
            out.push_str(&text[cursor..i]);
            cursor = end;
            i = end;
        } else {
            i += text[i..].chars().next().map(char::len_utf8).unwrap_or(1);
        }
    }
    out.push_str(&text[cursor..]);
    split_whitespace(&out).join(" ")
}

struct Run {
    tag: i32,
    text: String,
    target_start: usize,
    target_end: usize,
}

/// Splits tagged text into runs, keeping the tag in force for each span.
fn split_runs(text: &str) -> Vec<(i32, String)> {
    let bytes = text.as_bytes();
    let mut runs = Vec::new();
    let mut tag = -1i32;
    let mut cursor = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some((end, next)) = speaker_tag_at(bytes, i) {
            if cursor < i {
                runs.push((tag, text[cursor..i].to_string()));
            }
            tag = next;
            cursor = end;
            i = end;
        } else {
            i += text[i..].chars().next().map(char::len_utf8).unwrap_or(1);
        }
    }
    if cursor < text.len() {
        runs.push((tag, text[cursor..].to_string()));
    }
    runs
}

/// Consumes the next target units for one whitespace token. Returns the new
/// cursor, or `None` when the token stream and target units disagree.
///
/// Non-CJK tokens are single units (`targets[i].word == token`). CJK text is
/// expanded into per-character units by `timestamp_units`, so one token can
/// own several units: consume while their concatenation is still a prefix of
/// the token, and accept a leftover of punctuation-only characters.
fn consume_token(token: &str, targets: &[TranscriptWord], cursor: usize) -> Option<usize> {
    let mut at = cursor;
    if at >= targets.len() {
        return None;
    }
    if targets[at].word == token {
        return Some(at + 1);
    }
    let mut acc = String::new();
    while at < targets.len() {
        let next = format!("{acc}{}", targets[at].word);
        if !token.starts_with(&next) {
            break;
        }
        acc = next;
        at += 1;
        if acc == token {
            return Some(at);
        }
    }
    if !acc.is_empty()
        && token.starts_with(&acc)
        && token[acc.len()..].chars().all(|c| !c.is_alphanumeric())
    {
        return Some(at);
    }
    None
}

/// Normalizes one decode into turn segments.
///
/// `text` is the final tagged transcript, `targets` the aligner's unit list
/// (one entry per `WordRow::word` index) and `rows` the aligned words. `rows`
/// may cover only part of `targets` (a failed stream leaves units
/// unplaced), in which case that turn simply has no placed words.
pub(crate) fn normalize_speaker_turns(
    text: &str,
    targets: &[TranscriptWord],
    rows: &[WordRow],
    duration: f32,
    keep_labels: bool,
) -> NormalizedSpeakerTurns {
    let raw_runs = split_runs(text);
    let mut runs: Vec<Run> = Vec::with_capacity(raw_runs.len());
    let mut cursor = 0usize;
    for (tag, run_text) in raw_runs {
        // Em dashes separate words exactly as `parse_sot_words` treats them.
        let normalized = run_text.replace('\u{2014}', " ");
        let tokens = split_whitespace(&normalized);
        let target_start = cursor;
        for token in &tokens {
            match consume_token(token, targets, cursor) {
                Some(next) => cursor = next,
                // The unit stream no longer describes this text: withhold the
                // structure rather than guess word ownership.
                None => return NormalizedSpeakerTurns::degraded(text, duration),
            }
        }
        runs.push(Run {
            tag,
            text: run_text,
            target_start,
            target_end: cursor,
        });
    }
    // The unit list may have a tail the final text no longer carries: a
    // truncated decode's trailing low-confidence words can be dropped from
    // the text after alignment. That is not an inconsistency to degrade on.
    let has_tags = runs.iter().any(|run| run.tag >= 0);
    if !has_tags {
        return NormalizedSpeakerTurns::degraded(text, duration);
    }

    let mut segments: Vec<Segment> = Vec::new();
    let mut previous_end = 0.0f32;
    for run in runs {
        let run_text = strip_speaker_tags(&run.text);
        if run_text.is_empty() {
            continue;
        }
        let mut start = f32::INFINITY;
        let mut end = f32::NEG_INFINITY;
        for row in rows
            .iter()
            .filter(|row| row.word >= run.target_start && row.word < run.target_end)
        {
            start = start.min(row.start as f32);
            end = end.max(row.end as f32);
        }
        let (start, end) = if start.is_finite() {
            let start = start.max(previous_end).clamp(0.0, duration.max(0.0));
            let end = end.max(start).clamp(0.0, duration.max(0.0));
            (start, end)
        } else {
            // A turn the aligner placed no word for: it occupies no timeline,
            // but its text is still emitted (never drop words).
            (previous_end, previous_end)
        };
        let label = (keep_labels && run.tag >= 0)
            .then(|| crate::diarize::contract::SpeakerId(run.tag as u32).label());
        // A repeated tag opens one turn, not two: merge into the previous
        // segment when nothing separates them.
        if let Some(previous) = segments.last_mut()
            && previous.speaker_label == label
            && (previous.end - start).abs() <= f32::EPSILON
        {
            if !previous.text.is_empty() {
                previous.text.push(' ');
            }
            previous.text.push_str(&run_text);
            previous.end = end;
            previous_end = end;
            continue;
        }
        segments.push(Segment {
            start,
            end,
            text: run_text,
            speaker: label.clone(),
            speaker_label: label,
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words: Vec::new(),
        });
        previous_end = end;
    }
    if segments.is_empty() {
        return NormalizedSpeakerTurns::degraded(text, duration);
    }
    let text = crate::transcript_text::join_segment_texts(
        segments.iter().map(|segment| segment.text.as_str()),
    );
    NormalizedSpeakerTurns { segments, text }
}

/// Converts the aligner's raw 10 ms diarization runs into public turns.
///
/// Turns keep their overlap flag: a run is marked overlapping when another
/// speaker's run intersects it. Labels follow the tag -> column mapping when a
/// stream mapped, so a turn and the text segment it covers carry the same
/// `SPEAKER_NN`; an unmapped column falls back to its own column label.
pub(crate) fn diarization_turns(
    segments: &[super::ctc_align::Segment],
    mapping: &[(i32, i32)],
) -> Vec<crate::api::backend::DiarizationTurn> {
    use crate::diarize::contract::SpeakerId;
    let label_for = |speaker: usize| -> String {
        let column = speaker as i32;
        mapping
            .iter()
            .find(|(tag, mapped)| *mapped == column && *tag >= 0)
            .map(|(tag, _)| SpeakerId(*tag as u32).label())
            .unwrap_or_else(|| SpeakerId(speaker as u32).label())
    };
    segments
        .iter()
        .map(|segment| {
            let overlap = segments.iter().any(|other| {
                other.speaker != segment.speaker
                    && other.start < segment.end
                    && segment.start < other.end
            });
            crate::api::backend::DiarizationTurn {
                speaker: label_for(segment.speaker),
                start: segment.start as f32,
                end: segment.end as f32,
                overlap,
            }
        })
        .collect()
}

/// Attaches a word timeline to turn segments by maximum overlap, preserving
/// every word exactly once. A word no segment covers joins the nearest
/// segment by gap; a timeline with no segments is returned untouched by the
/// caller.
pub(crate) fn attach_words_to_turns(
    segments: &mut [Segment],
    words: Vec<crate::api::backend::WordTimestamp>,
) {
    if segments.is_empty() {
        return;
    }
    let mut buckets: Vec<Vec<crate::api::backend::WordTimestamp>> =
        segments.iter().map(|_| Vec::new()).collect();
    for word in words {
        let mut best = 0usize;
        let mut best_overlap = 0.0f32;
        for (index, segment) in segments.iter().enumerate() {
            let overlap = (word.end.min(segment.end) - word.start.max(segment.start)).max(0.0);
            if overlap > best_overlap {
                best_overlap = overlap;
                best = index;
            }
        }
        if best_overlap == 0.0 {
            // No segment covers the word: join the nearest one by gap.
            let midpoint = (word.start + word.end) * 0.5;
            let mut best_gap = f32::INFINITY;
            for (index, segment) in segments.iter().enumerate() {
                let gap = if midpoint < segment.start {
                    segment.start - midpoint
                } else {
                    (midpoint - segment.end).max(0.0)
                };
                if gap < best_gap {
                    best_gap = gap;
                    best = index;
                }
            }
        }
        buckets[best].push(word);
    }
    for (segment, bucket) in segments.iter_mut().zip(buckets) {
        segment.words = bucket;
        // Words the family could not attribute (for example a guard-tail
        // continuation word with no tag stream) inherit the turn they landed
        // in; the turn's label is model-asserted, not invented here.
        if let Some(label) = segment.speaker_label.clone() {
            for word in &mut segment.words {
                if word.speaker.is_none() {
                    word.speaker = Some(label.clone());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::backend::WordTimestamp;

    fn target(word: &str, tag: i32, index: usize) -> TranscriptWord {
        TranscriptWord {
            word: word.to_string(),
            tag,
            index,
            kind: super::super::ctc_align::UnitKind::Word,
            display: String::new(),
            joins_previous: false,
        }
    }

    fn row(word: usize, tag: i32, start: f64, end: f64) -> WordRow {
        WordRow {
            word,
            tag,
            start,
            end,
            start_frame: 0,
            end_frame: 0,
            column: if tag < 0 { -1 } else { tag },
            speaker_confidence: 1.0,
            confidence: Some(1.0),
        }
    }

    fn words(text: &str) -> (Vec<TranscriptWord>, Vec<WordRow>) {
        let tokens: Vec<&str> = text
            .split_whitespace()
            .filter(|t| !t.starts_with("<spk:"))
            .collect();
        let targets = tokens
            .iter()
            .enumerate()
            .map(|(i, token)| target(token, 0, i))
            .collect();
        let rows = tokens
            .iter()
            .enumerate()
            .map(|(i, _)| row(i, 0, i as f64, i as f64 + 0.5))
            .collect();
        (targets, rows)
    }

    #[test]
    fn splits_turns_on_tags() {
        let (targets, rows) = words("<spk:0> hello there <spk:1> general kenobi");
        let normalized = normalize_speaker_turns(
            "<spk:0> hello there <spk:1> general kenobi",
            &targets,
            &rows,
            10.0,
            true,
        );
        assert_eq!(normalized.segments.len(), 2);
        assert_eq!(
            normalized.segments[0].speaker_label.as_deref(),
            Some("SPEAKER_00")
        );
        assert_eq!(normalized.segments[0].text, "hello there");
        assert_eq!(
            normalized.segments[1].speaker_label.as_deref(),
            Some("SPEAKER_01")
        );
        assert_eq!(normalized.segments[1].text, "general kenobi");
        assert!(!normalized.text.contains("<spk:"));
        assert_eq!(normalized.text, "hello there general kenobi");
    }

    #[test]
    fn leading_text_before_the_first_tag_gets_no_label() {
        let (targets, rows) = words("intro <spk:2> hello");
        let normalized = normalize_speaker_turns("intro <spk:2> hello", &targets, &rows, 5.0, true);
        assert_eq!(normalized.segments.len(), 2);
        assert!(normalized.segments[0].speaker.is_none());
        assert!(normalized.segments[0].speaker_label.is_none());
        assert_eq!(normalized.segments[0].text, "intro");
        assert_eq!(
            normalized.segments[1].speaker_label.as_deref(),
            Some("SPEAKER_02")
        );
    }

    #[test]
    fn repeated_non_contiguous_tags_stay_separate() {
        let text = "<spk:0> a <spk:1> b <spk:0> c";
        let (targets, rows) = words(text);
        let normalized = normalize_speaker_turns(text, &targets, &rows, 5.0, true);
        assert_eq!(normalized.segments.len(), 3);
        assert_eq!(
            normalized.segments[0].speaker_label.as_deref(),
            Some("SPEAKER_00")
        );
        assert_eq!(
            normalized.segments[1].speaker_label.as_deref(),
            Some("SPEAKER_01")
        );
        assert_eq!(
            normalized.segments[2].speaker_label.as_deref(),
            Some("SPEAKER_00")
        );
    }

    #[test]
    fn malformed_tag_degrades_to_one_speakerless_segment() {
        // `<spk:x>` is not a speaker tag: no tags are found at all.
        let text = "<spk:x> hello";
        let (targets, rows) = words("hello");
        let normalized = normalize_speaker_turns(text, &targets, &rows, 3.0, true);
        assert_eq!(normalized.segments.len(), 1);
        assert!(normalized.segments[0].speaker.is_none());
        assert_eq!(normalized.segments[0].text, "<spk:x> hello");
    }

    #[test]
    fn inconsistent_targets_degrade_without_dropping_text() {
        let targets = vec![target("hello", 0, 0)];
        let rows = vec![row(0, 0, 0.0, 0.5)];
        let normalized = normalize_speaker_turns("<spk:0> hello extra", &targets, &rows, 3.0, true);
        assert_eq!(normalized.segments.len(), 1);
        assert!(normalized.segments[0].speaker.is_none());
        assert_eq!(normalized.segments[0].text, "hello extra");
        assert!(!normalized.text.contains("<spk:"));
    }

    #[test]
    fn a_turn_with_no_aligned_words_keeps_its_text() {
        let targets = vec![target("hello", 0, 0), target("world", 1, 1)];
        // Only the first word has an aligned row.
        let rows = vec![row(0, 0, 0.0, 0.5)];
        let normalized =
            normalize_speaker_turns("<spk:0> hello <spk:1> world", &targets, &rows, 5.0, true);
        assert_eq!(normalized.segments.len(), 2);
        assert_eq!(normalized.segments[1].text, "world");
        assert_eq!(normalized.segments[1].start, normalized.segments[1].end);
        assert_eq!(normalized.text, "hello world");
    }

    #[test]
    fn labels_are_dropped_when_speakers_were_not_requested() {
        let text = "<spk:0> hello <spk:1> world";
        let (targets, rows) = words(text);
        let normalized = normalize_speaker_turns(text, &targets, &rows, 5.0, false);
        assert_eq!(normalized.segments.len(), 2);
        assert!(
            normalized
                .segments
                .iter()
                .all(|segment| segment.speaker.is_none())
        );
        assert!(
            normalized
                .segments
                .iter()
                .all(|segment| segment.speaker_label.is_none())
        );
        assert_eq!(normalized.text, "hello world");
    }

    #[test]
    fn segments_are_monotonic_and_clamped_to_duration() {
        let targets = vec![target("a", 0, 0), target("b", 1, 1)];
        let rows = vec![row(0, 0, 0.0, 4.0), row(1, 1, 1.0, 9.0)];
        let normalized = normalize_speaker_turns("<spk:0> a <spk:1> b", &targets, &rows, 5.0, true);
        assert_eq!(normalized.segments.len(), 2);
        assert!(normalized.segments[0].end <= 5.0);
        assert!(normalized.segments[1].start >= normalized.segments[0].end);
        assert!(normalized.segments[1].end <= 5.0);
    }

    #[test]
    fn attaching_words_keeps_every_word_once() {
        let mut segments = vec![
            Segment {
                start: 0.0,
                end: 1.0,
                text: "a".into(),
                speaker: Some("SPEAKER_00".into()),
                speaker_label: Some("SPEAKER_00".into()),
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: Vec::new(),
            },
            Segment {
                start: 1.0,
                end: 2.0,
                text: "b".into(),
                speaker: Some("SPEAKER_01".into()),
                speaker_label: Some("SPEAKER_01".into()),
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: Vec::new(),
            },
        ];
        let word = |text: &str, start: f32| WordTimestamp {
            word: text.into(),
            start,
            end: start + 0.2,
            confidence: None,
            speaker: None,
        };
        attach_words_to_turns(
            &mut segments,
            vec![word("a", 0.1), word("b", 1.1), word("stray", 5.0)],
        );
        let total: usize = segments.iter().map(|segment| segment.words.len()).sum();
        assert_eq!(total, 3);
        assert_eq!(segments[0].words.len(), 1);
        assert_eq!(segments[1].words.len(), 2);
    }
}
