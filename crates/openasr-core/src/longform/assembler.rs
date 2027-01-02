use crate::{Segment, Transcription, WordTimestamp};

use super::slicing::{AudioSlice, LongFormBenchmarkMetadata};
use super::timeline::TimelineMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SegmentTimeDomain {
    RelativeToSliceContent,
    /// Executor timestamps start at the full input, including context padding.
    RelativeToSliceInput,
    AbsoluteOriginal,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SliceTranscript {
    pub slice: AudioSlice,
    pub text: String,
    pub segments: Vec<Segment>,
    pub time_domain: SegmentTimeDomain,
    /// Overlap-aware speaker turns from a family's own diarization, in the
    /// same time domain as `segments`. Empty when the family did not diarize.
    pub diarization: Vec<crate::api::backend::DiarizationTurn>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SegmentMergePolicy {
    pub max_gap_seconds: f32,
    pub redundant_overlap_ratio: f32,
    pub redundant_min_words: usize,
}

impl Default for SegmentMergePolicy {
    fn default() -> Self {
        Self {
            max_gap_seconds: 1.2,
            redundant_overlap_ratio: 0.8,
            redundant_min_words: 4,
        }
    }
}

/// Coarse level probe over a whole recording, for seam rules that must
/// verify an emitted word corresponds to an audible event (see
/// `drop_unverified_hook_echo`).
///
/// Built once per request on the original timeline: overlapping 100 ms RMS
/// windows at a 50 ms hop, in dBFS against full-scale f32 samples, with
/// digital silence clamped so every query returns a finite level. The bed
/// query reports the 25th percentile of the windows inside a band, which
/// tracks the low floor of steady music or room tone rather than a peak; a
/// word window that sits no more than a few dB above that floor carries no
/// voiced event.
#[derive(Debug, Clone)]
pub struct TimelineAudioLevels {
    window_db: Vec<f32>,
    hop_seconds: f32,
    window_seconds: f32,
    duration_seconds: f32,
}

impl TimelineAudioLevels {
    const WINDOW_SECONDS: f32 = 0.1;
    const HOP_SECONDS: f32 = 0.05;
    /// Digital-silence level so every query returns a finite dB value.
    const SILENCE_DB: f32 = -96.0;

    pub fn from_samples(samples: &[f32], sample_rate_hz: u32) -> Option<Self> {
        if samples.is_empty() || sample_rate_hz == 0 {
            return None;
        }
        let rate = sample_rate_hz as f32;
        let window = super::slicing::seconds_to_samples(Self::WINDOW_SECONDS, sample_rate_hz);
        let hop = super::slicing::seconds_to_samples(Self::HOP_SECONDS, sample_rate_hz);
        if window == 0 || hop == 0 {
            return None;
        }
        let mut window_db = Vec::with_capacity(
            samples
                .len()
                .saturating_sub(window)
                .saturating_div(hop)
                .saturating_add(2),
        );
        let mut index = 0usize;
        while index < samples.len() {
            let end = (index + window).min(samples.len());
            let rms = super::slicing::rms(&samples[index..end]);
            // dBFS against full-scale f32 (samples are normalized to [-1, 1]).
            window_db.push(if rms > 0.0 {
                (20.0_f64 * f64::from(rms).log10()) as f32
            } else {
                Self::SILENCE_DB
            });
            index = index.saturating_add(hop);
        }
        Some(Self {
            hop_seconds: Self::HOP_SECONDS,
            window_seconds: Self::WINDOW_SECONDS,
            duration_seconds: samples.len() as f32 / rate,
            window_db,
        })
    }

    /// Strongest window overlapping `[start, end]`; `None` when less than
    /// half the range sits inside the recording or no window overlaps it.
    pub fn max_window_db(&self, start: f32, end: f32) -> Option<f32> {
        self.overlap_fraction(start, end)?;
        self.windows_overlapping(start, end)
            .into_iter()
            .max_by(|a, b| a.total_cmp(b))
    }

    /// 25th percentile of the windows overlapping `[start, end]`; `None`
    /// when the band holds fewer than `HOOK_ECHO_MIN_BED_WINDOWS` windows.
    pub fn bed_db(&self, start: f32, end: f32) -> Option<f32> {
        self.overlap_fraction(start, end)?;
        let mut levels = self.windows_overlapping(start, end);
        if levels.len() < HOOK_ECHO_MIN_BED_WINDOWS {
            return None;
        }
        levels.sort_by(|a, b| a.total_cmp(b));
        let index = ((levels.len() - 1) * 25) / 100;
        Some(levels[index])
    }

    /// Median level (dBFS) of the windows overlapping `[start, end]`;
    /// `None` when fewer than `SEAM_ECHO_PROBE_MIN_WINDOWS` of them do.
    ///
    /// Word windows overlap their neighbors by the onset pad, so a
    /// neighbor's onset routinely bleeds into the queried range and the
    /// strongest window ([`Self::max_window_db`], the conservative read the
    /// seam-hook veto takes) cannot answer "does this window hold an event?"
    /// on its own. The median can: one bleeding edge is one window, while a
    /// window that holds speech has most of its windows loud.
    pub fn median_window_db(&self, start: f32, end: f32) -> Option<f32> {
        self.overlap_fraction(start, end)?;
        let mut levels = self.windows_overlapping(start, end);
        if levels.len() < SEAM_ECHO_PROBE_MIN_WINDOWS {
            return None;
        }
        levels.sort_by(|a, b| a.total_cmp(b));
        let middle = levels.len() / 2;
        Some(if levels.len() % 2 == 1 {
            levels[middle]
        } else {
            0.5 * (levels[middle - 1] + levels[middle])
        })
    }

    fn windows_overlapping(&self, start: f32, end: f32) -> Vec<f32> {
        self.window_db
            .iter()
            .enumerate()
            .filter(|(index, _)| {
                let t = *index as f32 * self.hop_seconds;
                t < end - 1.0e-3 && t + self.window_seconds > start + 1.0e-3
            })
            .map(|(_, db)| *db)
            .collect()
    }

    /// Fraction of `[start, end]` that lies inside the recorded timeline;
    /// `None` when none of it does or the range is degenerate.
    fn overlap_fraction(&self, start: f32, end: f32) -> Option<f32> {
        let span = end - start;
        if !span.is_finite() || span <= 0.0 {
            return None;
        }
        let lo = start.max(0.0);
        let hi = end.min(self.duration_seconds);
        if hi <= lo {
            return None;
        }
        let fraction = (hi - lo) / span;
        (fraction >= 0.5).then_some(fraction)
    }
}

/// Largest gap (seconds) between the last matched word in the previous segment
/// and the first matched word in the current that the seam-stitch will accept
/// when both segments carry **acoustic** (not interpolated) word timestamps. A
/// true slice-boundary re-read sits inside the inter-slice overlap: for the
/// default 0.5s overlap the two word-instances land within a single word or
/// two, and even a jittery re-read stays under ~2s. Anything wider is a
/// legitimate repeat -- a verse re-sung, a question-and-echo, an ABAB pattern
/// in a song, etc. -- and stitching would consume real words from both
/// segments. Interpolated (`approximate_word_timestamps`) families tile word
/// spans uniformly across the segment, so their regap is a function of the
/// tile rather than acoustic reality; the guard is skipped for them.
const SEGMENT_STITCH_MAX_REGAP_SECONDS: f32 = 2.0;

/// How far past the previous segment's end the current slice's matched seam
/// phrase may still BEGIN and count as a re-read, when both segments carry
/// **acoustic** word timestamps. A true re-read re-emits audio the previous
/// slice already covered, so that audio (and hence the current slice's copy of
/// the phrase) sits inside the inter-slice overlap, i.e. strictly before
/// `previous.end`. A phrase whose first word in the current slice begins
/// after `previous.end` is NOT a re-read: it is NEW audio the previous slice
/// never transcribed. The regap guard above cannot catch this shape, because
/// a deliberate repeat landing right at the cut ("there we go <pause> there
/// we go", a question-and-echo) can have a small regap (under
/// `SEGMENT_STITCH_MAX_REGAP_SECONDS`) while still starting clear after
/// `previous.end`. Stitching that phrase would consume real words from the
/// current segment and lose audible content, so it is refused up to this
/// tolerance (enough for onset-timing jitter on a word straddling the cut).
const SEGMENT_STITCH_REREAD_MAX_PAST_PREV_END_SECONDS: f32 = 0.15;

/// How far inside `previous.end` the earlier word-instance of a
/// single-unit seam may have ended and still count as the word the slice
/// cut landed on (the clamp check in `apply_suffix_prefix_stitch`). A
/// straddling word is clamped at the segment end, or its decode end-estimate
/// lands a few tens of ms short of it. A word that finished clearly before
/// the cut was followed by NEW speech: its same-text successor across the
/// boundary is a genuine back-to-back repeat ("Yeah. Yeah."), not a re-read
/// of the cut word.
const SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS: f32 = 0.1;

/// How far past the end of the committed reading the current slice's copy of
/// the SAME word may BEGIN and still count as a continuation of that word's
/// audio, in the seam re-home of `apply_suffix_prefix_stitch`. A word the
/// cut landed on keeps speaking: the current side's copy begins at the cut,
/// a little past the end of the previous side's clamped reading. A copy that
/// begins well after it has different audio behind it -- the committed
/// phrase ended, a pause, then the phrase AGAIN -- and re-homing onto it
/// would anchor the committed words to a later occurrence of the same text.
/// Half a second is the seam-scale budget (onset jitter plus the slice
/// overlap re-hear); a later utterance of the same phrase sits far beyond
/// it in every observed seam.
const SEGMENT_STITCH_REHOME_MAX_RESTART_GAP_SECONDS: f32 = 0.5;

/// How far back before the trim boundary the committed-overlap trim looks
/// for the previous segment's words a dropped head word could echo
/// (`trim_committed_overlap`, below). The lookback covers the widest
/// inter-slice overlap (the 2 s forced ceiling) plus stamp jitter; anything
/// older cannot be a re-read of audio this seam re-heard.
const TRIM_TAIL_MATCH_LOOKBACK_SECONDS: f32 = 2.5;

/// Minimum confidence for a behind-boundary head word with no committed-tail
/// match to survive the overlap trim (below). A genuinely-new head word
/// collapsed onto the seam by slice-head timestamping can still carry the
/// certainty of the slice that heard it whole (rye "My" at 0.956); a
/// mistranscribed straddle or hallucinated head is decoded weakly (committed
/// fragments at <=0.455, the "If," family by definition). Mirrors the B-side
/// phantom rule's weak/strong split. Strong hallucinations (an "Audi!" at
/// 0.99) still pass this gate -- that leak rate is measured in suite A/Bs
/// via overlaps/MISMATCH, not modeled here. Confidence-less words keep the
/// old positional behavior.
const SEAM_TRIM_HEAD_MIN_CONFIDENCE: f32 = 0.5;

/// Confidence ceiling of the new slice's head word for the B-side seam
/// phantom rule (below). A re-read of audio the previous slice already
/// committed is a second, weaker decode of that same audio, so the artifact
/// carries less confidence than the reading that already owns it. Genuine
/// straddling words are decoded with the whole word's audio in view and
/// sit at or above this value in every observed seam pair, except shapes
/// the committed-word floor and the width gate below already keep.
const SEAM_PHANTOM_HEAD_MAX_CONFIDENCE: f32 = 0.5;

/// Confidence ceiling for the CONTAINED phantom shape: the head word starts
/// and ends inside the committed word's own window. That geometry cannot be
/// new audio at all, so the stretched-width gate does not apply; the ceiling
/// only has to keep the copy from outranking the reading that owns the slot
/// (the committed floor, [`SEAM_PHANTOM_COMMITTED_MIN_CONFIDENCE`]).
const SEAM_PHANTOM_CONTAINED_HEAD_MAX_CONFIDENCE: f32 = SEAM_PHANTOM_COMMITTED_MIN_CONFIDENCE;

/// Confidence floor of the committed word for the B-side seam phantom rule:
/// only a committed word decoded with certainty hands its audio over to be
/// protected. When the committed word is itself uncertain, both readings
/// are live candidates and neither may be eaten, no matter how weak or
/// stretched the re-read looks.
const SEAM_PHANTOM_COMMITTED_MIN_CONFIDENCE: f32 = 0.85;

/// Minimum width of the re-read window for the B-side seam phantom rule.
/// The phantom pads out over the committed tail plus the silence the cut
/// left behind, so its window is far wider than the speech it covers; a
/// genuine straddling word stays close to its spoken duration. Genuine
/// held words (a sung vowel over several seconds of music) are far wider
/// still but carry the confidence of the slice that heard them whole, and
/// the two confidence gates above keep them on the table.
const SEAM_PHANTOM_HEAD_MIN_WIDTH_SECONDS: f32 = 0.9;

/// Maximum width of a displaced same-token seam re-read relative to the
/// committed word it shadows (the B-side seam re-read rule, below): the
/// re-emitted echo is compressed into a fraction of the utterance it
/// shadows, while a genuine second utterance is voiced whole and gets the
/// full width of the slice that heard it.
const SEAM_REREAD_HEAD_MAX_WIDTH_RATIO: f32 = 0.5;

/// Confidence gap by which the A-side head must beat the committed
/// fragment for the trust-flip to eat the fragment. A clear upgrade of
/// the slot's reading owns the audio; a near-tie keeps both copies.
const SEAM_TRUST_FLIP_HEAD_MARGIN: f32 = 0.3;

/// Minimum time-domain overlap between the committed A-side fragment and the
/// B-side head for the trust-flip rule. A seam re-read puts both windows on
/// the SAME audio; two genuinely consecutive words only touch at the seam.
/// Short function words ("a", "is") straddle the cut by only a few tens of
/// milliseconds, so a fixed past-cut margin cannot be the discriminator --
/// overlap of the committed word's own window can.
const SEAM_A_SIDE_MIN_OVERLAP_SECONDS: f32 = 0.03;

/// Minimum normalized-unit length for cross-token similarity (below): short
/// function words collide constantly by edit distance ("a"/"I", "to"/"too",
/// "an"/"and"), so only content-length units participate. The acoustic vet
/// still has to place both copies on the same audio.
const SEAM_SIMILAR_MIN_UNIT_CHARS: usize = 3;

/// True when two normalized overlap units are close enough to be alternative
/// readings of the same audio (`hope`/`hose`, `miss`/`missed`,
/// `relax`/`relaxing`): edit distance <= 1, <= 2 for units of length >= 4,
/// or either a prefix of the other. Same-token pairs return false -- they
/// belong to the stitch/reread/phantom rules, and similarity is the
/// cross-token path only. Pure-numeric units never match (line numbers and
/// counts collide digit-wise), nor do units below
/// [`SEAM_SIMILAR_MIN_UNIT_CHARS`].
fn units_text_similar(left: &str, right: &str) -> bool {
    if left == right {
        return false;
    }
    let (lc, rc) = (left.chars().count(), right.chars().count());
    if lc < SEAM_SIMILAR_MIN_UNIT_CHARS || rc < SEAM_SIMILAR_MIN_UNIT_CHARS {
        return false;
    }
    if left.bytes().all(|b| b.is_ascii_digit()) && right.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    if left.starts_with(right) || right.starts_with(left) {
        return true;
    }
    let dist = edit_distance(
        &left.chars().collect::<Vec<_>>(),
        &right.chars().collect::<Vec<_>>(),
    );
    dist <= 1 || (dist <= 2 && lc.min(rc) >= 4)
}

/// One unit is a strict affix of the other and long enough to be a split word
/// rather than a function-word coincidence ("a" inside "and"). The seam pair
/// merge treats this as the same word decoded twice, independent of which
/// copy the confidence prefers.
fn is_strict_affix_of(fragment: &str, whole: &str) -> bool {
    fragment != whole
        && fragment.chars().count() >= SEAM_FRAGMENT_MIN_UNIT_CHARS
        && (whole.starts_with(fragment) || whole.ends_with(fragment))
}

/// Shortest affix that counts as a word fragment (see
/// [`is_strict_affix_of`]).
const SEAM_FRAGMENT_MIN_UNIT_CHARS: usize = 3;

/// Levenshtein distance over char slices (units here are a few chars; the
/// quadratic table is smaller than the words' own timestamp structs).
fn edit_distance(a: &[char], b: &[char]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            curr[j + 1] = (prev[j] + usize::from(ca != cb))
                .min(prev[j + 1] + 1)
                .min(curr[j] + 1);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LongFormAssembleStats {
    pub skipped_silent_chunks: usize,
    pub duplicate_merge_count: usize,
}

#[derive(Debug)]
pub struct TranscriptAssembler {
    timeline: TimelineMap,
    merge_policy: SegmentMergePolicy,
    segments: Vec<Segment>,
    /// Decode-scope provenance aligned one-for-one with `segments`. This is
    /// intentionally carried beside the public transcript contract: local
    /// speaker counters are meaningful only inside the slice that produced
    /// them, but that implementation detail must not leak into serialized
    /// transcript segments.
    speaker_scope_by_segment: Vec<Option<usize>>,
    stats: LongFormAssembleStats,
    /// End of the audio region (original-timeline seconds) already committed by
    /// prior slices. Consecutive slices overlap at forced/energy cuts, so the
    /// next slice re-decodes that region; anything it emits before this point is
    /// a redundant re-read (or a weak-model hallucination of partial audio) and
    /// is trimmed by time before it can survive into the transcript.
    committed_end_original: Option<f32>,
    // Includes right padding, unlike the committed content frontier.
    prior_input_end: f32,
    approximate_word_timestamps: bool,
    /// Post-timeline-map invariant on word widths, in original seconds. The
    /// per-family processed-time span cap does not survive a packed timeline,
    /// so the assembler re-clamps mapped words to this bound. `None` leaves
    /// word widths unclamped.
    max_word_span_original_seconds: Option<f32>,
    /// Whole-recording level probe for the seam-hook veto (see
    /// `drop_unverified_hook_echo`). `None` stands the rule down: families
    /// or drivers without it assemble exactly as before.
    audio_levels: Option<TimelineAudioLevels>,
    /// Diarization turns from every slice, mapped to the original timeline.
    /// Kept beside `segments` because turns may overlap and carry no text.
    diarization: Vec<crate::api::backend::DiarizationTurn>,
    /// Decode scope (label namespace) of each turn above. Slice-local speaker
    /// counters are only meaningful inside their slice, so they are
    /// disambiguated into one series at the end unless there is a single
    /// scope.
    diarization_scope: Vec<usize>,
    next_turn_scope: usize,
}

impl TranscriptAssembler {
    pub fn new(timeline: TimelineMap, merge_policy: SegmentMergePolicy) -> Self {
        Self {
            timeline,
            merge_policy,
            segments: Vec::new(),
            speaker_scope_by_segment: Vec::new(),
            stats: LongFormAssembleStats::default(),
            committed_end_original: None,
            prior_input_end: 0.0,
            approximate_word_timestamps: false,
            max_word_span_original_seconds: None,
            audio_levels: None,
            diarization: Vec::new(),
            diarization_scope: Vec::new(),
            next_turn_scope: 0,
        }
    }

    /// Only decoders without native word alignment may regenerate estimates
    /// after stitching. Acoustic/native anchors retain their original times.
    pub(crate) fn with_approximate_word_timestamps(mut self, approximate: bool) -> Self {
        self.approximate_word_timestamps = approximate;
        self
    }

    #[cfg(test)]
    pub(crate) fn with_max_word_span_original_seconds(mut self, max_span: Option<f32>) -> Self {
        self.max_word_span_original_seconds = max_span;
        self
    }

    /// Level probe for the seam-hook veto; see `TimelineAudioLevels`.
    pub fn with_audio_levels(mut self, levels: Option<TimelineAudioLevels>) -> Self {
        self.audio_levels = levels;
        self
    }

    pub fn push_slice_result(&mut self, transcript: SliceTranscript) {
        self.push_slice_result_with_scope(transcript, None);
    }

    /// Assemble one independently decoded slice while retaining the exact
    /// scope that owns its local speaker labels. The scope travels through the
    /// same overlap trimming and duplicate suppression as the segment itself,
    /// so callers never need to guess provenance back from final timestamps.
    pub(crate) fn push_slice_result_with_speaker_scope(
        &mut self,
        transcript: SliceTranscript,
        speaker_scope: usize,
    ) {
        self.push_slice_result_with_scope(transcript, Some(speaker_scope));
    }

    fn push_slice_result_with_scope(
        &mut self,
        mut transcript: SliceTranscript,
        speaker_scope: Option<usize>,
    ) {
        // The trim boundary is the region committed by *prior* slices; this
        // slice's own span is folded into the boundary afterwards so the next
        // slice trims against it (even if this slice is silent / emits nothing).
        let trim_boundary = self.committed_end_original;
        let previous_committed_end = self.committed_end_original;
        let prior_input_end = self.prior_input_end;
        self.prior_input_end = prior_input_end.max(
            self.timeline
                .map_processed_to_original_seconds(transcript.slice.end_sample as f32 / 16_000.0),
        );
        let slice_start_original = self.timeline.map_processed_to_original_seconds(
            transcript.slice.content_start_sample as f32 / 16_000.0,
        );
        // Matching text proves a re-read only when both decodes include the
        // same audio. Adjacent windows and same-slice cues may contain genuine
        // repeated speech, even when their text and estimated times match.
        let overlaps_prior_audio =
            trim_boundary.is_some_and(|boundary| slice_start_original < boundary);
        let slice_committed_end = self.slice_content_end_original(&transcript.slice);
        self.committed_end_original = Some(match previous_committed_end {
            Some(previous) => previous.max(slice_committed_end),
            None => slice_committed_end,
        });
        let segment_start_index = self.segments.len();
        transcript.text = transcript.text.trim().to_string();
        if transcript.text.is_empty()
            && transcript.diarization.is_empty()
            && transcript
                .segments
                .iter()
                .all(|segment| segment.text.trim().is_empty())
        {
            self.stats.skipped_silent_chunks += 1;
            return;
        }
        if transcript.segments.is_empty() && transcript.diarization.is_empty() {
            let sample_rate = 16_000.0_f32;
            transcript.segments.push(Segment {
                start: 0.0,
                end: transcript.slice.content_duration_samples() as f32 / sample_rate,
                text: transcript.text.clone(),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: Vec::new(),
            });
            transcript.time_domain = SegmentTimeDomain::RelativeToSliceContent;
        }
        let time_domain = transcript.time_domain;
        let slice = transcript.slice.clone();
        let turn_scope = self.next_turn_scope;
        let mut had_turns = false;
        for turn in std::mem::take(&mut transcript.diarization) {
            had_turns = true;
            self.push_mapped_diarization_turn(&turn, &slice, time_domain, turn_scope);
        }
        if had_turns {
            self.next_turn_scope += 1;
        }
        // Text stitch is a cross-slice seam repair for wordless seq2seq
        // families. Same-slice adjacent cues (Whisper word timestamps, cue
        // splitter output) stay distinct even when their texts share a tail.
        let mut cross_slice_seam = true;
        for mut segment in transcript.segments {
            segment.text = segment.text.trim().to_string();
            if segment.text.is_empty() {
                continue;
            }
            let mut mapped = self.map_segment_time(&segment, &slice, time_domain);
            // Input padding may overlap even though the repeated speech
            // does not. A native onset beyond the previous input and its
            // last word is independent evidence against a textual replay.
            let mut distinct_onset = false;
            if cross_slice_seam
                && overlaps_prior_audio
                && !self.approximate_word_timestamps
                && let Some(previous) = self.segments.last()
                && let Some((last, first)) = previous.words.last().zip(mapped.words.first())
                && first.end > first.start
                && first.start <= mapped.end
                && first.start > prior_input_end.max(previous.end).max(last.end) + 0.1
            {
                distinct_onset = true;
                mapped.start = mapped.start.max(previous.end);
            }
            // Cross-slice stitch first. DecodeInvariant families (qwen/moss/
            // firered/mimo) force interpolated words for cue splitting; those
            // words make a midpoint trim eat the textual re-read prefix and
            // would skip stitch if we required `words.is_empty()`. Same-slice
            // adjacent cues still skip stitch via `cross_slice_seam`.
            if cross_slice_seam
                && !distinct_onset
                && self.try_stitch_seam_overlap(&mut mapped, overlaps_prior_audio)
            {
                self.stats.duplicate_merge_count += 1;
                // The stitch consumes the shared phrase but can leave a head
                // fragment that still re-reads the committed tail: rye stitched
                // "…she's like," against the B-side "And she's like," and the
                // remainder began with a weak "eh." wholly inside the committed
                // "like," window. The phantom rules below never see it because
                // this branch commits the remainder here.
                if self.drop_seam_phantom_head(&mut mapped) {
                    self.stats.duplicate_merge_count += 1;
                }
                if mapped.text.trim().is_empty() {
                    continue;
                }
                self.segments.push(mapped);
                self.speaker_scope_by_segment.push(speaker_scope);
                cross_slice_seam = false;
                continue;
            }
            // Cross-token similar seam pair: same audio read under different
            // tokens with a clear confidence gap (see
            // `try_merge_similar_seam_pair`). Runs between the exact stitch
            // (which found no shared text) and the midpoint trim (which would
            // drop or keep the head before it is compared).
            if cross_slice_seam && self.try_merge_similar_seam_pair(&mut mapped) {
                self.stats.duplicate_merge_count += 1;
                if mapped.text.trim().is_empty() {
                    continue;
                }
            }
            // Identical-token seam duplicates: the exact stitch needs a shared
            // phrase and the cross-token rule above refuses identical units,
            // so a cut-clamped word re-decoded by the next slice survives both
            // (the midpoint trim keeps a head whose majority is past the cut).
            // Keep the higher-confidence copy; abstain on ties.
            if cross_slice_seam
                && overlaps_prior_audio
                && self.try_merge_same_token_seam_duplicate(&mut mapped)
            {
                self.stats.duplicate_merge_count += 1;
                if mapped.text.trim().is_empty() {
                    continue;
                }
            }
            // Time-domain overlap trim: drop any leading words / whole segments
            // whose audio lies in the region a prior slice already committed.
            // Skip when stitch already consumed the re-read; interpolated
            // seq2seq words would otherwise delete the matching prefix.
            // The per-word drop is content-gated on the committed tail (see
            // `trim_committed_overlap`): a genuinely-new head word the slice
            // stamped onto the seam survives.
            let before_trim = mapped.words.len();
            if let Some(boundary) = trim_boundary
                && let Some(previous) = self.segments.last()
                && trim_committed_overlap(
                    &mut mapped,
                    boundary,
                    &prev_tail_match_units(previous, boundary),
                )
            {
                self.stats.duplicate_merge_count += 1;
                continue;
            }
            // B-side seam phantom: the new slice re-read the committed tail
            // as a different low-confidence head word. Runs AFTER the midpoint
            // trim, which may have dropped the leading committed fragments
            // that front a stretched phantom: the head inspected is the first
            // word that survives into the transcript. The midpoint trim keeps
            // such a stretched window (its majority sits past the boundary),
            // so only this rule removes it.
            if cross_slice_seam && self.drop_seam_phantom_head(&mut mapped) {
                self.stats.duplicate_merge_count += 1;
                if mapped.text.trim().is_empty() {
                    continue;
                }
            }
            // B-side seam re-read: the new slice re-emitted the committed
            // tail word verbatim as a head displaced into its own territory
            // -- outside the single-unit stitch's overlap-region vet and
            // beyond the midpoint trim's reach. Same post-trim placement as
            // the phantom rule: the trim may expose the re-read as the
            // surviving head.
            if cross_slice_seam && self.drop_seam_reread_head(trim_boundary, &mut mapped) {
                self.stats.duplicate_merge_count += 1;
                if mapped.text.trim().is_empty() {
                    continue;
                }
            }
            // Seam-hook veto: the committed tail's repeated unit was
            // cap-pinned (still running across the cut) and this head
            // re-echoes the unit, but the echo's window reads unvoiced
            // (primed decode over a gap). Runs after the re-read rule, same
            // post-trim placement.
            if cross_slice_seam && self.drop_unverified_hook_echo(&mut mapped) {
                self.stats.duplicate_merge_count += 1;
                if mapped.text.trim().is_empty() {
                    continue;
                }
            }
            // A-side seam trust-flip: the previous slice's cut-clamped tail
            // word is a mis-decode of audio the new slice heard whole as its
            // head word (different token, overlapping windows). The stitch
            // cannot see it (no shared text) and the B-side rules cannot
            // remove it (their confidence ordering is inverted here: the
            // committed word is uncertain, the head is certain). Drops the
            // previous tail word; the current segment is untouched.
            if cross_slice_seam && self.drop_seam_misdecoded_tail(&mapped) {
                self.stats.duplicate_merge_count += 1;
            }
            // Redundant drops prove a re-read by text alone; without an
            // audio-overlap proxy they would erase genuine repeated speech
            // between abutting windows.
            if cross_slice_seam
                && !distinct_onset
                && overlaps_prior_audio
                && self.try_drop_redundant_segment(&mapped)
            {
                self.stats.duplicate_merge_count += 1;
                continue;
            }
            if cross_slice_seam
                && overlaps_prior_audio
                && !self.approximate_word_timestamps
                && mapped.words.len() < before_trim
                && self.speaker_scope_by_segment.last() == Some(&speaker_scope)
                && let Some(previous) = self.segments.last_mut()
                && discard_clamped_duplicate(previous, &mapped)
            {
                self.stats.duplicate_merge_count += 1;
            }
            cross_slice_seam = false;
            // Distinct segments are kept distinct: the post-ASR cue
            // re-segmentation pass owns subtitle granularity, so the assembler
            // no longer coalesces adjacent same-speaker segments into paragraph
            // blobs. Only exact / high-overlap duplicates from slice overlap are
            // dropped above.
            self.segments.push(mapped);
            self.speaker_scope_by_segment.push(speaker_scope);
        }
        // A cap-pinned tail word is a stretched placement artifact: its
        // stamped window reaches the family max because the edge grant
        // inherited the band tail and the cap clamped it, so the region it
        // claims is padded tail, not speech. Committing that window would
        // let the next slice's midpoint trim eat the head of a genuine
        // re-read whose words begin inside the stretched window. Only
        // advance the boundary over trustworthy extents.
        if let Some(limit) = self.max_word_span_original_seconds
            && let Some(tail) = self.segments[segment_start_index..]
                .iter()
                .flat_map(|segment| segment.words.iter())
                .max_by(|left, right| left.end.total_cmp(&right.end))
            && tail.end - tail.start >= limit - 0.05
        {
            let discounted = tail.start.max(0.0);
            self.committed_end_original = Some(match previous_committed_end {
                Some(previous) => previous.max(discounted),
                None => discounted,
            });
        }
    }

    pub fn into_transcription(self) -> Transcription {
        self.into_parts().0
    }

    pub fn into_parts(self) -> (Transcription, LongFormAssembleStats) {
        let (transcription, stats, _) = self.into_parts_with_speaker_scopes();
        (transcription, stats)
    }

    /// Return the assembled transcript together with exact per-segment decode
    /// scope provenance. The vector is aligned with `transcription.segments`;
    /// `None` denotes a caller that did not opt into local-speaker scopes.
    pub(crate) fn into_parts_with_speaker_scopes(
        mut self,
    ) -> (Transcription, LongFormAssembleStats, Vec<Option<usize>>) {
        // Final word hygiene, after every seam rule has had its say: a word
        // can be stitched in just outside its segment's window (29 words in
        // the nemotron suite, worst 1 s). The words are the acoustic reading;
        // the window is a coarse slice span, so widen it rather than report a
        // word outside its own segment. Word order is left alone (re-sorting
        // measured worse: oregon 'a journey.' -> 'journey. a', 2 WER points),
        // but a crossing pair is clamped in place: the published timeline must
        // not step backwards, and the clamp only moves the later word's
        // boundary by the jitter itself.
        for segment in &mut self.segments {
            crate::api::backend::clamp_words_to_monotonic(&mut segment.words);
            if let Some(first) = segment.words.iter().map(|word| word.start).reduce(f32::min) {
                segment.start = segment.start.min(first.max(0.0));
            }
            if let Some(last) = segment.words.iter().map(|word| word.end).reduce(f32::max) {
                segment.end = segment.end.max(last);
            }
        }
        let text = crate::transcript_text::join_segment_texts(
            self.segments.iter().map(|segment| segment.text.as_str()),
        );
        let diarization = self.finish_diarization();
        let transcription = Transcription {
            truncated_decodes: Vec::new(),
            unnamed_speakers: Vec::new(),
            text,
            segments: self.segments,
            diarization,
            longform: None,
            language: None,
            ..Default::default()
        };
        debug_assert_eq!(
            transcription.segments.len(),
            self.speaker_scope_by_segment.len(),
            "speaker scope provenance must stay aligned with assembled segments"
        );
        (transcription, self.stats, self.speaker_scope_by_segment)
    }

    pub fn benchmark_metadata(&self) -> LongFormBenchmarkMetadata {
        LongFormBenchmarkMetadata {
            chunk_count: self.segments.len(),
            skipped_silent_chunks: self.stats.skipped_silent_chunks,
            duplicate_merge_count: self.stats.duplicate_merge_count,
            provenance: vec!["core.longform.assembler".to_string()],
        }
    }

    /// Map one slice-relative turn onto the original timeline, remembering
    /// the slice as its label namespace.
    fn push_mapped_diarization_turn(
        &mut self,
        turn: &crate::api::backend::DiarizationTurn,
        slice: &AudioSlice,
        time_domain: SegmentTimeDomain,
        scope: usize,
    ) {
        let sample_rate = 16_000.0_f32;
        let relative_offset = match time_domain {
            SegmentTimeDomain::RelativeToSliceContent => slice.content_start_sample,
            SegmentTimeDomain::RelativeToSliceInput => slice.start_sample,
            SegmentTimeDomain::AbsoluteOriginal => 0,
        } as f32
            / sample_rate;
        let start = self
            .timeline
            .map_processed_to_original_seconds(turn.start.max(0.0) + relative_offset);
        let end = self
            .timeline
            .map_processed_to_original_seconds(turn.end.max(turn.start) + relative_offset)
            .max(start);
        if end <= start {
            return;
        }
        self.diarization.push(crate::api::backend::DiarizationTurn {
            speaker: turn.speaker.clone(),
            start,
            end,
            overlap: turn.overlap,
        });
        self.diarization_scope.push(scope);
    }

    /// Renumber slice-local turn labels into one series when more than one
    /// slice produced turns (split only, never merge across scopes), then
    /// coalesce each speaker's overlapping or adjacent spans.
    fn finish_diarization(&mut self) -> Vec<crate::api::backend::DiarizationTurn> {
        use std::collections::{BTreeMap, BTreeSet};
        let mut turns = std::mem::take(&mut self.diarization);
        let scopes: BTreeSet<usize> = self.diarization_scope.iter().copied().collect();
        if scopes.len() > 1 {
            let mut next = 0_u32;
            let mut per_scope: BTreeMap<usize, BTreeMap<String, String>> = BTreeMap::new();
            for (turn, scope) in turns.iter_mut().zip(&self.diarization_scope) {
                let renamed = per_scope.entry(*scope).or_default();
                let global = renamed.entry(turn.speaker.clone()).or_insert_with(|| {
                    let global = crate::diarize::contract::SpeakerId(next).label();
                    next += 1;
                    global
                });
                turn.speaker = global.clone();
            }
        }
        turns.sort_by(|a, b| a.speaker.cmp(&b.speaker).then(a.start.total_cmp(&b.start)));
        let mut merged: Vec<crate::api::backend::DiarizationTurn> = Vec::with_capacity(turns.len());
        for turn in turns {
            if let Some(last) = merged.last_mut()
                && last.speaker == turn.speaker
                && turn.start <= last.end + 0.05
            {
                last.end = last.end.max(turn.end);
                last.overlap |= turn.overlap;
                continue;
            }
            merged.push(turn);
        }
        merged.sort_by(|a, b| {
            a.start
                .total_cmp(&b.start)
                .then(a.end.total_cmp(&b.end))
                .then(a.speaker.cmp(&b.speaker))
        });
        merged
    }

    fn map_segment_time(
        &self,
        segment: &Segment,
        slice: &AudioSlice,
        time_domain: SegmentTimeDomain,
    ) -> Segment {
        let sample_rate = 16_000.0_f32;
        let mut start = segment.start.max(0.0);
        let mut end = segment.end.max(start);
        let relative_offset = match time_domain {
            SegmentTimeDomain::RelativeToSliceContent => slice.content_start_sample,
            SegmentTimeDomain::RelativeToSliceInput => slice.start_sample,
            SegmentTimeDomain::AbsoluteOriginal => 0,
        } as f32
            / sample_rate;
        start += relative_offset;
        end += relative_offset;
        let original_start = self.timeline.map_processed_to_original_seconds(start);
        let original_end = self
            .timeline
            .map_processed_to_original_seconds(end)
            .max(original_start);
        let words = segment
            .words
            .iter()
            .filter_map(|word| {
                map_word_time_to_original(
                    word,
                    relative_offset,
                    time_domain,
                    &self.timeline,
                    original_start,
                    original_end,
                    self.max_word_span_original_seconds,
                )
            })
            .collect();
        Segment {
            start: original_start,
            end: original_end,
            text: segment.text.clone(),
            speaker: segment.speaker.clone(),
            speaker_label: segment.speaker_label.clone(),
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words,
        }
    }

    /// End of this slice's content span in original-timeline seconds. The
    /// `content_end_sample` indexes the same processed/plan audio domain that
    /// [`Self::map_segment_time`] maps from, so mapping it through the timeline
    /// yields the original-time cut point this slice commits up to.
    fn slice_content_end_original(&self, slice: &AudioSlice) -> f32 {
        let sample_rate = 16_000.0_f32;
        let processed_end = slice.content_end_sample as f32 / sample_rate;
        self.timeline
            .map_processed_to_original_seconds(processed_end)
    }

    fn try_drop_redundant_segment(&self, current: &Segment) -> bool {
        let Some(previous) = self.segments.last() else {
            return false;
        };
        if current.start < previous.end {
            return false;
        }
        let gap_seconds = current.start - previous.end;
        if gap_seconds > self.merge_policy.max_gap_seconds {
            return false;
        }
        let previous_words = normalize_words(&previous.text);
        let current_words = normalize_words(&current.text);
        if previous_words.is_empty() || current_words.is_empty() {
            return false;
        }
        if previous_words == current_words {
            return true;
        }
        if current_words.len() >= self.merge_policy.redundant_min_words
            && contains_window(&previous_words, &current_words)
        {
            return true;
        }
        // Fuzzy LCW drop stays ASCII-only. Per-character CJK units make the
        // longform_en_zh fixture (repeated Mandarin blocks plus a new tail)
        // look like an 80% re-read and would delete the continuation.
        if !mostly_ascii_units(&previous_words) || !mostly_ascii_units(&current_words) {
            return false;
        }
        let overlap = longest_common_window_len(&previous_words, &current_words);
        let min_len = previous_words.len().min(current_words.len());
        min_len >= self.merge_policy.redundant_min_words
            && overlap as f32 / min_len as f32 >= self.merge_policy.redundant_overlap_ratio
    }

    /// Stitch a wordless cross-slice re-read by a tail-anchored suffix/prefix
    /// match. Seq2seq families such as Qwen emit one segment spanning the
    /// whole slice and no word timestamps, so the time-domain trim above cannot
    /// see the 0.5–2s energy overlap.
    ///
    /// Thresholds: n ≥ 2 when the windows time-overlap, n ≥ 3 on a mere
    /// abutment. A one-unit match is allowed only for a single non-numeral
    /// CJK char that is not a doubled sentence-initial (「谢谢」), and only
    /// when the segment time-overlap covers that char's estimated duration
    /// -- so 「我 我」 / 「吃饭」+「饭，」 still stitch, while 「八」/「谢」
    /// and English head-words do not (interpolated tile times stay refused).
    /// A one-unit non-CJK match is a further candidate when both segments
    /// carry acoustic word timestamps: the straddling-word shape (the cut
    /// lands mid-word and both slices decode it). It stands only when the
    /// full acoustic vet passes (regap, past-previous-end, seam clamp). The
    /// same candidate also applies when the match sits one or two current
    /// units past leading re-read fragments; then the vet must also place
    /// every fragment word in the committed region.
    /// Matches are always a suffix of `previous`; an interior window is
    /// never searched.
    ///
    /// The stitch rewrites text only. `previous.end` is left alone so a
    /// later slice cannot swallow the earlier segment's boundary.
    fn try_stitch_seam_overlap(
        &mut self,
        current: &mut Segment,
        overlaps_prior_audio: bool,
    ) -> bool {
        let Some(previous) = self.segments.last_mut() else {
            return false;
        };
        let time_overlap = previous.end - current.start;
        let time_overlaps = time_overlap > 1.0e-3;
        let gap_seconds = current.start - previous.end;
        if !time_overlaps && gap_seconds > self.merge_policy.max_gap_seconds {
            return false;
        }
        // Stitching proves a re-read only when the decodes actually re-cover
        // the same audio. When the slice head starts at or past the committed
        // boundary, timestamps alone admit no shared audio, so only the
        // narrow head-joined shape survives: the committed tail unit must
        // re-appear at (or just past) the current head as a straddling word
        // whose cut landed mid-unit. A full prefix match there is aligned
        // genuine repeated speech, not a seam artifact.
        if !overlaps_prior_audio && !rule_gated_head_reread_candidate(previous, current) {
            return false;
        }
        let min_units = if time_overlaps { 2 } else { 3 };
        let stitched = apply_suffix_prefix_stitch(
            previous,
            current,
            min_units,
            time_overlap,
            SEGMENT_STITCH_MAX_REGAP_SECONDS,
            self.approximate_word_timestamps,
            self.max_word_span_original_seconds,
        );
        if stitched && self.approximate_word_timestamps {
            // A prior seam may already have advanced these estimates beyond
            // the original audio window. Preserve that committed boundary
            // when this same segment is stitched to yet another slice.
            let previous_start = previous
                .words
                .first()
                .map_or(previous.start, |word| word.start.max(previous.start))
                .min(previous.end);
            previous.words = crate::subtitle::cues::interpolate_word_timestamps(
                &previous.text,
                previous_start,
                previous.end,
            );
            // Keep both original segment windows for subsequent alignment.
            // Only the approximate remainder starts after committed speech.
            let remainder_start = current.start.max(previous.end).min(current.end);
            current.words = crate::subtitle::cues::interpolate_word_timestamps(
                &current.text,
                remainder_start,
                current.end,
            );
        }
        stitched
    }

    /// Drop the new slice's head word when it is a B-side seam phantom: a
    /// decode artifact re-reading audio the previous slice already committed
    /// as a *different* token. The suffix-prefix stitch cannot remove it
    /// (the texts share no overlap) and the midpoint trim cannot remove it
    /// (the stretched window's majority sits past the boundary), so without
    /// this pass both the committed word and the phantom survive.
    ///
    /// Three signals must agree, or the word stays. The committed word is
    /// the one the cut landed on -- clamped at the previous segment end: a
    /// word that finished clearly before the cut made room for new speech.
    /// Both words carry confidence, with the committed word decoded with
    /// certainty and the re-read weakly. And the re-read window is stretched
    /// wide, padding over the silence the cut left behind -- except for the
    /// CONTAINED shape, a head that begins and ends inside the committed
    /// word's own window: that is the same audio by geometry, so the width
    /// test and the clamp-at-segment-end test are skipped (see the rule
    /// below). Same-token heads
    /// are covered by the single-unit seam stitch and the seam re-read rule
    /// below, and non-Latin heads keep the unit rules, so both stay out of
    /// scope.
    /// Returns `true` when the phantom head word was dropped (the caller
    /// counts the merge and drops the segment when it was left empty).
    fn drop_seam_phantom_head(&self, current: &mut Segment) -> bool {
        if self.approximate_word_timestamps {
            // Interpolated tiles are not acoustic: width is a function of
            // the tile, so the stretch test has no meaning for them.
            return false;
        }
        let Some(previous) = self.segments.last() else {
            return false;
        };
        let (Some(committed), Some(phantom)) = (previous.words.last(), current.words.first())
        else {
            return false;
        };
        // The re-read must reach back over the committed word's audio.
        if phantom.start >= committed.end {
            return false;
        }
        // A head that both starts and ends inside the committed word's window
        // cannot be new audio: the cut-clamp tolerance admits the few frames
        // the B-side estimate may overshoot. For that contained shape the
        // committed word need not be clamped at the segment end -- the head
        // overlaps the word itself, not the room the cut left after it -- and
        // the stretched-width test below is skipped (it exists to separate a
        // wide phantom from a genuine straddler, which by definition reaches
        // past the committed window).
        let contained = phantom.end <= committed.end + SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS;
        if !contained && previous.end - committed.end > SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS
        {
            return false;
        }
        if normalize_words(&committed.word) == normalize_words(&phantom.word)
            || !phantom.word.chars().any(|ch| ch.is_ascii_alphabetic())
        {
            return false;
        }
        let (Some(committed_confidence), Some(phantom_confidence)) =
            (committed.confidence, phantom.confidence)
        else {
            return false;
        };
        let confidence_ceiling = if contained {
            SEAM_PHANTOM_CONTAINED_HEAD_MAX_CONFIDENCE
        } else {
            SEAM_PHANTOM_HEAD_MAX_CONFIDENCE
        };
        if committed_confidence < SEAM_PHANTOM_COMMITTED_MIN_CONFIDENCE
            || phantom_confidence >= confidence_ceiling
        {
            return false;
        }
        if !contained && phantom.end - phantom.start < SEAM_PHANTOM_HEAD_MIN_WIDTH_SECONDS {
            return false;
        }
        let chars: Vec<char> = current.text.chars().collect();
        let new_text = match leading_word_char_offset(&chars, &current.words, 1) {
            Some(offset) => chars[offset..]
                .iter()
                .collect::<String>()
                .trim()
                .to_string(),
            // Words did not align to the text (unexpected): rebuild from the
            // kept tokens rather than mis-slice the string.
            None => crate::transcript_text::join_segment_texts(
                current.words[1..].iter().map(|word| word.word.as_str()),
            ),
        };
        current.words.drain(0..1);
        if let Some(first) = current.words.first() {
            current.start = first.start;
        }
        current.text = new_text;
        // A phantom head was dropped. The remainder (if any) is genuine
        // continuation that still runs the redundancy check before it is
        // pushed.
        true
    }

    /// Drop the new slice's head word when it is a B-side seam re-read of
    /// the committed tail word: the slice re-emitted that word verbatim as
    /// its own head, but displaced the echo into its own territory, so no
    /// earlier pass can reach it. The suffix-prefix stitch never matches a
    /// lone head copy: one shared unit is below its minimum unit count, and
    /// its single-unit vet (which admits only copies placed inside the
    /// inter-slice overlap) applies solely to fragment-fronted seams. The
    /// midpoint trim keeps the echo (its window never reaches back over the
    /// boundary), and the B-side seam phantom rule targets different-token
    /// heads only.
    ///
    /// All signals must agree, or the word stays. The committed word must own
    /// the audio its echo shadows (see `committed_reading_owns_seam_audio`:
    /// either it was decoded with certainty, or the cut landed on it and the
    /// echo carries the evidence instead). The echo sits short-gap
    /// behind it (within the seam, not new speech) and wholly in the
    /// uncommitted region, so it cannot be a genuine straddling occurrence.
    /// It is a compressed echo, at most half the width of the committed
    /// word: a genuine second utterance is voiced whole and gets the slice
    /// that heard it its full width. And a genuine seam repeat continues as
    /// a run (the "America! America!" shape); an isolated echo copy is the
    /// artifact.
    ///
    /// Runs AFTER the midpoint overlap trim, exactly like the phantom rule:
    /// the trim may first drop the leading committed fragments that front
    /// the re-read, exposing it as the surviving head. Returns `true` when
    /// the re-read head word was dropped (the caller counts the merge and
    /// drops the segment when it was left empty).
    fn drop_seam_reread_head(&self, boundary: Option<f32>, current: &mut Segment) -> bool {
        if self.approximate_word_timestamps {
            // Interpolated tiles are not acoustic: the placement of an
            // echo is a function of the tile, not of the audio it shadows.
            return false;
        }
        let Some(boundary) = boundary else {
            return false;
        };
        let Some(previous) = self.segments.last() else {
            return false;
        };
        let (Some(committed), Some(reread)) = (previous.words.last(), current.words.first()) else {
            return false;
        };
        if normalize_words(&committed.word) != normalize_words(&reread.word)
            || !reread.word.chars().any(|ch| ch.is_ascii_alphabetic())
        {
            return false;
        }
        // The echo lies wholly in the uncommitted region: a same-token
        // window reaching back over the boundary is a straddling
        // occurrence owned by the midpoint trim, never an echo.
        if reread.start < boundary {
            return false;
        }
        let gap_seconds = reread.start - committed.end;
        if !(0.0..=SEGMENT_STITCH_MAX_REGAP_SECONDS).contains(&gap_seconds) {
            return false;
        }
        if !self.committed_reading_owns_seam_audio(previous, committed, reread) {
            return false;
        }
        if reread.end - reread.start
            > SEAM_REREAD_HEAD_MAX_WIDTH_RATIO * (committed.end - committed.start)
        {
            return false;
        }
        // A genuine seam repeat continues as a run in the new slice; an
        // isolated echo copy is the artifact.
        if current
            .words
            .get(1)
            .is_some_and(|next| normalize_words(&reread.word) == normalize_words(&next.word))
        {
            return false;
        }
        let chars: Vec<char> = current.text.chars().collect();
        let new_text = match leading_word_char_offset(&chars, &current.words, 1) {
            Some(offset) => chars[offset..]
                .iter()
                .collect::<String>()
                .trim()
                .to_string(),
            // Words did not align to the text (unexpected): rebuild from the
            // kept tokens rather than mis-slice the string.
            None => crate::transcript_text::join_segment_texts(
                current.words[1..].iter().map(|word| word.word.as_str()),
            ),
        };
        current.words.drain(0..1);
        if let Some(first) = current.words.first() {
            current.start = first.start;
        }
        current.text = new_text;
        // A re-read head was dropped. The remainder (if any) is genuine
        // continuation that still runs the redundancy check before it is
        // pushed.
        true
    }

    /// Does the committed tail word own the audio its seam re-read shadows?
    ///
    /// A certain reading owns its audio: a re-read is a second, weaker decode
    /// of what the previous slice already committed, so the committed copy's
    /// confidence is the ownership test (the premise the phantom and
    /// trust-flip rules share).
    ///
    /// A word the cut landed on never earned that ownership. Its window runs
    /// out to `previous.end` because the slice ended mid-word, so the decode
    /// never heard that word end: the window is a placement artifact carrying
    /// the score of a truncated token, not a certain reading of anything. Such
    /// a committed copy cannot veto its echo, so the echo must carry the
    /// evidence itself -- and both of its signals must agree, or the word
    /// stays. A re-read of a word the cut truncated is decoded weakly (the
    /// same weak/strong split the phantom rule uses on the seam), and its
    /// window sits on the bed rather than on speech (the same level call the
    /// seam-hook veto makes). A voiced echo window is a second utterance
    /// whatever its score says, and stays.
    fn committed_reading_owns_seam_audio(
        &self,
        previous: &Segment,
        committed: &WordTimestamp,
        reread: &WordTimestamp,
    ) -> bool {
        if committed
            .confidence
            .is_some_and(|confidence| confidence >= SEAM_PHANTOM_COMMITTED_MIN_CONFIDENCE)
        {
            return true;
        }
        // A word that finished clearly before the cut made room for new
        // speech: its same-token successor across the boundary is a genuine
        // back-to-back repeat, and the cut never truncated this word.
        if previous.end - committed.end > SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS {
            return false;
        }
        if reread
            .confidence
            .is_some_and(|confidence| confidence > SEAM_PHANTOM_HEAD_MAX_CONFIDENCE)
        {
            return false;
        }
        self.seam_reread_window_is_unvoiced(reread)
    }

    /// Does the re-read's window sit on the local bed instead of on speech?
    /// The median of the window's probe windows against the local bed, the
    /// same verdict the seam-hook veto reaches with the strongest window: a
    /// head copy that sits no more than [`HOOK_ECHO_UNVOICED_MARGIN_DB`]
    /// above the bed carries no voiced event. Stands down (the re-read
    /// stands) without the whole-recording level probe.
    fn seam_reread_window_is_unvoiced(&self, reread: &WordTimestamp) -> bool {
        let Some(levels) = self.audio_levels.as_ref() else {
            return false;
        };
        let (Some(window_db), Some(bed_db)) = (
            levels.median_window_db(reread.start, reread.end),
            levels.bed_db(
                reread.start - HOOK_ECHO_BED_BAND_SECONDS,
                reread.end + HOOK_ECHO_BED_BAND_SECONDS,
            ),
        ) else {
            return false;
        };
        window_db <= bed_db + HOOK_ECHO_UNVOICED_MARGIN_DB
    }
}

/// How far inside the new slice a hook-equal head word may sit and still
/// count as the seam echo of the committed tail's repeated unit (the
/// cap-pinned hook rule below). Hook runs repeat a few copies per slice, so
/// a genuine continuation copy lands well inside the slice, but the rule
/// inspects the head region only: anything deeper is intra-slice decode
/// territory, which the seam rules do not touch.
const HOOK_ECHO_HEAD_LIMIT_SECONDS: f32 = 15.0;
/// Band around the head word whose windows estimate the local bed (steady
/// music / room tone) the word would sit on if unvoiced.
const HOOK_ECHO_BED_BAND_SECONDS: f32 = 2.0;
/// Fewer windows in the bed band than this and the bed estimate is
/// unreliable, so the rule stands down.
const HOOK_ECHO_MIN_BED_WINDOWS: usize = 8;
/// The head word's strongest window vs the local bed, in dBFS: a head copy
/// whose window sits no more than this above the bed carries no voiced event,
/// whatever the primed decode claimed. A genuinely-sung copy sits far above
/// the bed in every observed hook clip, and a quiet-but-real copy still
/// clears this line.
const HOOK_ECHO_UNVOICED_MARGIN_DB: f32 = 6.0;

/// Fewest probe windows a seam-echo level call will read before it answers.
/// Below this the median says nothing about the window as a whole, so the
/// call abstains and the echo stands.
const SEAM_ECHO_PROBE_MIN_WINDOWS: usize = 3;

impl TranscriptAssembler {
    /// Deployment override for the seam-hook veto below: default on;
    /// `OPENASR_HOOK_ECHO_VETO=0` (or the `_DISABLE` variant) turns it off
    /// without a rebuild, for A/B.
    fn hook_echo_veto_enabled() -> bool {
        crate::ggml_runtime::env_toggle_with_raw(
            std::env::var("OPENASR_HOOK_ECHO_VETO_DISABLE")
                .ok()
                .as_deref(),
            std::env::var("OPENASR_HOOK_ECHO_VETO").ok().as_deref(),
            true,
        )
    }

    /// Drop the new slice's head word when it is a seam echo of a repeated
    /// unit the committed tail carried cap-pinned, and its own window reads
    /// unvoiced.
    ///
    /// A cap-pinned tail word is a copy the placement could not seat: the
    /// repeated unit was still running when the slice ended, so the next
    /// slice's window starts inside (or just past) the live run, and a
    /// hook-primed carry lets the decode emit the unit again at the slice
    /// head. That head copy is real only if its stamped window still holds
    /// an audible event; a primed decode that lands in a gap stamps its
    /// echo on the music bed, with no voiced content behind it. The
    /// window-vs-bed level call is the discriminator none of the earlier
    /// seam rules have: the committed tail ended well before the current
    /// head (the re-read rule's gap bound refuses it), the tokens match
    /// (the phantom rule is same-token-blind), and the head sits past the
    /// cap-discounted trim boundary (the midpoint trim keeps it).
    ///
    /// A voiced head window always stays, whatever else the shape looks
    /// like: a genuine copy the previous slice under-emitted is exactly the
    /// case where the window does carry an event, and it is the shape the
    /// geometric gates alone would eat. Interpolated tiles carry no usable
    /// level signal, so the rule stands down (with the rest of the seam
    /// rules) for `approximate_word_timestamps`, and likewise without an
    /// audio-level probe or a known family word-span cap.
    ///
    /// Runs after the midpoint overlap trim, the B-side phantom rule, and
    /// the B-side re-read rule, the same post-trim placement the re-read
    /// rule uses: the trim may first expose the echo as the surviving head.
    /// Returns `true` when the head word was dropped (the caller counts the
    /// merge and drops an emptied segment, as with the phantom rule).
    fn drop_unverified_hook_echo(&self, current: &mut Segment) -> bool {
        self.drop_unverified_hook_echo_impl(current, Self::hook_echo_veto_enabled())
    }

    fn drop_unverified_hook_echo_impl(&self, current: &mut Segment, enabled: bool) -> bool {
        if !enabled || self.approximate_word_timestamps {
            return false;
        }
        let Some(levels) = self.audio_levels.as_ref() else {
            return false;
        };
        let Some(max_span) = self.max_word_span_original_seconds else {
            return false;
        };
        let Some(previous) = self.segments.last() else {
            return false;
        };
        let (Some(committed), Some(head)) = (previous.words.last(), current.words.first()) else {
            return false;
        };
        if normalize_words(&committed.word) != normalize_words(&head.word)
            || !head.word.chars().any(|ch| ch.is_ascii_alphabetic())
        {
            return false;
        }
        // The committed tail is a cap-pinned placement: its window reached
        // the family max, i.e. the copy could not be seated and the unit is
        // still running across the cut. (Same width test as the
        // cap-discounted trim boundary above.)
        if committed.end - committed.start < max_span - 0.05 {
            return false;
        }
        if head.start > current.start + HOOK_ECHO_HEAD_LIMIT_SECONDS {
            return false;
        }
        let (Some(window_db), Some(bed_db)) = (
            levels.max_window_db(head.start, head.end),
            levels.bed_db(
                head.start - HOOK_ECHO_BED_BAND_SECONDS,
                head.end + HOOK_ECHO_BED_BAND_SECONDS,
            ),
        ) else {
            return false;
        };
        if window_db > bed_db + HOOK_ECHO_UNVOICED_MARGIN_DB {
            // The window still carries an audible event above the local
            // bed: a voiced copy, whatever else the shape is. Keep it.
            return false;
        }
        crate::stage_timing::log_detail_event(
            "longform_assembler",
            format_args!(
                "stage=longform_hook_echo_veto word={:?} window=[{:.2}..{:.2}]s window_db={:.1} bed_db={:.1} committed=[{:.2}..{:.2}]s",
                head.word, head.start, head.end, window_db, bed_db, committed.start, committed.end,
            ),
        );
        let chars: Vec<char> = current.text.chars().collect();
        let new_text = match leading_word_char_offset(&chars, &current.words, 1) {
            Some(offset) => chars[offset..]
                .iter()
                .collect::<String>()
                .trim()
                .to_string(),
            // Words did not align to the text (unexpected): rebuild from the
            // kept tokens rather than mis-slice the string.
            None => crate::transcript_text::join_segment_texts(
                current.words[1..].iter().map(|word| word.word.as_str()),
            ),
        };
        current.words.drain(0..1);
        if let Some(first) = current.words.first() {
            current.start = first.start;
        }
        current.text = new_text;
        true
    }

    /// Merge a cross-token similar seam pair: the committed tail word and a
    /// head-region word of the new slice that read the same audio under
    /// different tokens (`hope?`/`hose`, `miss`/`missed`). The suffix-prefix
    /// stitch cannot see the pair (no shared text), the midpoint trim keeps
    /// or drops heads without comparing them to the tail, and the B-side
    /// rules refuse it (same-token-only reread; phantom needs a wide weak
    /// head; trust-flip needs an uncertain committed word plus a head that
    /// continues past the cut). This rule covers what those leave: a similar
    /// pair on seam audio with a CLEAR confidence gap, dropping the weaker
    /// reading whichever side it stands on. A near-tie keeps both copies
    /// (status quo ante).
    ///
    /// All signals must agree, or both words stay. The committed copy is the
    /// word the cut landed on (clamped at the previous end within jitter,
    /// not a cap-pinned artifact); the head copy starts inside the seam and
    /// reaches back over the committed word's audio (a similar pair on
    /// disjoint audio is two genuine neighbors, never a re-read). Only the
    /// first similar head-region word is considered, single normalized units
    /// each side (phrase-level similarity is a different project), and a
    /// similar pair that continues as a run is genuine repetition, not a seam
    /// echo (mirrors the re-read rule's run guard).
    ///
    /// Runs between the suffix-prefix stitch (exact matches belong there)
    /// and the midpoint trim (which would otherwise drop or keep the head
    /// before it is compared). Returns `true` when a copy was dropped (the
    /// caller counts the merge; an emptied current segment is dropped by the
    /// caller, as with the phantom rule).
    fn try_merge_similar_seam_pair(&mut self, current: &mut Segment) -> bool {
        if self.approximate_word_timestamps {
            return false;
        }
        let Some(previous) = self.segments.last() else {
            return false;
        };
        let Some(committed) = previous.words.last().cloned() else {
            return false;
        };
        let previous_end = previous.end;
        let committed_units = normalize_words(&committed.word);
        if committed_units.len() != 1 {
            return false;
        }
        if previous_end - committed.end > SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS
            || committed.end - previous_end > SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS
        {
            return false;
        }
        if let Some(limit) = self.max_word_span_original_seconds
            && committed.end - committed.start >= limit - 0.05
        {
            return false;
        }
        let head_idx = current.words.iter().position(|word| {
            word.start < previous_end + SEGMENT_STITCH_REREAD_MAX_PAST_PREV_END_SECONDS
                && word.start < committed.end
                && normalize_words(&word.word).len() == 1
                && units_text_similar(&committed_units[0], &normalize_words(&word.word)[0])
        });
        let Some(head_idx) = head_idx else {
            return false;
        };
        let head = current.words[head_idx].clone();
        let head_units = normalize_words(&head.word);
        if current.words.get(head_idx + 1).is_some_and(|next| {
            normalize_words(&next.word)
                .iter()
                .any(|unit| units_text_similar(unit, &head_units[0]))
        }) {
            return false;
        }
        let (Some(committed_confidence), Some(head_confidence)) =
            (committed.confidence, head.confidence)
        else {
            return false;
        };
        // Fragment shape first: one strict affix of the other is the same word
        // split by the cut, and the two copies rarely differ by the 0.3
        // confidence margin the trust flip needs. The overlap requirement is
        // the `head_idx` gate above (the head starts inside the committed
        // word).
        let committed_fragment = is_strict_affix_of(&committed_units[0], &head_units[0]);
        let head_fragment = is_strict_affix_of(&head_units[0], &committed_units[0]);
        if committed_fragment != head_fragment {
            return if committed_fragment {
                self.drop_committed_seam_tail()
            } else {
                self.drop_seam_head(current, head_idx)
            };
        }
        if head_confidence >= committed_confidence + SEAM_TRUST_FLIP_HEAD_MARGIN {
            return self.drop_committed_seam_tail();
        }
        if committed_confidence >= head_confidence + SEAM_TRUST_FLIP_HEAD_MARGIN {
            return self.drop_seam_head(current, head_idx);
        }
        false
    }

    /// Drop the previous segment's last word (the committed side of a seam)
    /// and re-derive its text. Returns `false` when there is nothing to drop.
    fn drop_committed_seam_tail(&mut self) -> bool {
        let Some(previous) = self.segments.last_mut() else {
            return false;
        };
        if previous.words.len() <= 1 {
            return false;
        }
        let keep = previous.words.len() - 1;
        let chars: Vec<char> = previous.text.chars().collect();
        let new_text = match leading_word_char_offset(&chars, &previous.words, keep) {
            Some(offset) => chars[..offset]
                .iter()
                .collect::<String>()
                .trim()
                .to_string(),
            None => crate::transcript_text::join_segment_texts(
                previous.words[..keep].iter().map(|word| word.word.as_str()),
            ),
        };
        if new_text.trim().is_empty() {
            return false;
        }
        previous.words.pop();
        previous.text = new_text;
        true
    }

    /// Drop the current segment's seam head word at `head_idx` and re-derive
    /// its text. Returns `false` when the text cannot be rewritten.
    fn drop_seam_head(&mut self, current: &mut Segment, head_idx: usize) -> bool {
        let chars: Vec<char> = current.text.chars().collect();
        let start_off = match leading_word_char_offset(&chars, &current.words, head_idx) {
            Some(offset) => offset,
            None => return false,
        };
        let end_off = if head_idx + 1 < current.words.len() {
            match leading_word_char_offset(&chars, &current.words, head_idx + 1) {
                Some(offset) => offset,
                None => return false,
            }
        } else {
            chars.len()
        };
        let new_text: String = chars[..start_off]
            .iter()
            .chain(chars[end_off..].iter())
            .collect::<String>()
            .trim()
            .to_string();
        current.words.drain(head_idx..head_idx + 1);
        if let Some(first) = current.words.first() {
            current.start = first.start;
        }
        current.text = new_text;
        true
    }

    /// Merge two identical readings of one seam word by confidence. The
    /// previous slice's copy is cut-clamped at its window end; the next slice
    /// re-decodes the same word as its head, usually reaching back over the
    /// cut. No other rule owns that shape: the exact stitch needs a shared
    /// phrase, the cross-token rule refuses identical units, the midpoint
    /// trim keeps a head whose majority sits past the boundary, and the
    /// same-token re-read rule refuses a head starting before the boundary.
    /// One of the two copies has to go, so a strict confidence ordering picks
    /// the winner (ties and missing scores abstain, as elsewhere). Geometry
    /// gates keep genuine repeats: the committed word must end at the cut,
    /// the head must begin at the cut (within onset jitter), and there must
    /// be no same-token successor run.
    fn try_merge_same_token_seam_duplicate(&mut self, current: &mut Segment) -> bool {
        if self.approximate_word_timestamps {
            return false;
        }
        let Some(previous) = self.segments.last() else {
            return false;
        };
        let Some(committed) = previous.words.last().cloned() else {
            return false;
        };
        let previous_end = previous.end;
        let committed_units = normalize_words(&committed.word);
        if committed_units.len() != 1
            || (previous_end - committed.end).abs() > SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS
        {
            return false;
        }
        if let Some(limit) = self.max_word_span_original_seconds
            && committed.end - committed.start >= limit - 0.05
        {
            return false;
        }
        let Some(head_idx) = current.words.iter().position(|word| {
            // A head starting a few tens of ms past the cut is still the same
            // word (the A copy was clamped short of the window end); a repeat
            // that begins later is new speech and must survive.
            word.start <= previous_end + SEGMENT_STITCH_REREAD_MAX_PAST_PREV_END_SECONDS
                && word.start < committed.end + SEGMENT_STITCH_REREAD_MAX_PAST_PREV_END_SECONDS
                && normalize_words(&word.word) == committed_units
        }) else {
            return false;
        };
        if current.words.get(head_idx + 1).is_some_and(|next| {
            normalize_words(&next.word)
                .iter()
                .any(|unit| committed_units.contains(unit))
        }) {
            return false;
        }
        let (Some(committed_confidence), Some(head_confidence)) =
            (committed.confidence, current.words[head_idx].confidence)
        else {
            return false;
        };
        if head_confidence > committed_confidence {
            // The head heard the whole word: drop the cut-clamped A copy,
            // keeping the previous segment's text/word lists in sync.
            let Some(previous) = self.segments.last_mut() else {
                return false;
            };
            if previous.words.len() <= 1 {
                return false;
            }
            let keep = previous.words.len() - 1;
            let chars: Vec<char> = previous.text.chars().collect();
            let new_text = match leading_word_char_offset(&chars, &previous.words, keep) {
                Some(offset) => chars[..offset]
                    .iter()
                    .collect::<String>()
                    .trim()
                    .to_string(),
                None => crate::transcript_text::join_segment_texts(
                    previous.words[..keep].iter().map(|word| word.word.as_str()),
                ),
            };
            if new_text.trim().is_empty() {
                return false;
            }
            previous.words.pop();
            previous.text = new_text;
            return true;
        }
        if committed_confidence > head_confidence {
            // The A copy wins: drop the B head and its slice-head start.
            let chars: Vec<char> = current.text.chars().collect();
            let start_off = match leading_word_char_offset(&chars, &current.words, head_idx) {
                Some(offset) => offset,
                None => return false,
            };
            let end_off = if head_idx + 1 < current.words.len() {
                match leading_word_char_offset(&chars, &current.words, head_idx + 1) {
                    Some(offset) => offset,
                    None => return false,
                }
            } else {
                chars.len()
            };
            let new_text: String = chars[..start_off]
                .iter()
                .chain(chars[end_off..].iter())
                .collect::<String>()
                .trim()
                .to_string();
            current.words.drain(head_idx..head_idx + 1);
            if let Some(first) = current.words.first() {
                current.start = first.start;
            }
            current.text = new_text;
            return true;
        }
        false
    }

    /// Drop the previous segment's tail word when it is an A-side seam
    /// mis-decode: the cut landed mid-word, the previous slice emitted a
    /// cut-clamped fragment of it, and the next slice heard the straddling
    /// audio whole as its head word (a different token with overlapping
    /// windows). The suffix-prefix stitch cannot see it (no shared text),
    /// the midpoint trim keeps both copies (the head's majority sits past
    /// the boundary), and both B-side rules refuse it (their confidence
    /// ordering is inverted here).
    ///
    /// All signals must agree, or the word stays. The committed word ends
    /// at the cut (clamped, not run past it); the head starts before the
    /// cut and continues past it (it heard the straddling audio whole).
    /// The committed word is uncertain and the head clearly the better
    /// reading -- the same ownership premise the B-side rules use
    /// ("a certain reading owns its audio"), applied here with the
    /// ownership flipped: a committed fragment below the certainty floor
    /// does not own its audio when the next slice read the same slot
    /// clearly better. A cap-pinned head is refused only when it does
    /// not fully cover the fragile fragment it shadows. Same-token
    /// heads stay with the stitch / re-read rules, and non-Latin heads
    /// with the unit rules. Runs after the B-side rules so existing
    /// behavior keeps first crack at the seam.
    ///
    /// Returns `true` when the previous tail word was dropped (the caller
    /// counts the merge; the current segment is untouched).
    ///
    /// Cross-token similar pairs (`hope?`/`hose`) are handled by
    /// `try_merge_similar_seam_pair` instead: it runs earlier (right after
    /// the suffix-prefix stitch), measures similarity rather than requiring
    /// a token match, and drops whichever copy loses on confidence gap.
    fn drop_seam_misdecoded_tail(&mut self, current: &Segment) -> bool {
        if self.approximate_word_timestamps {
            return false;
        }
        let Some(head) = current.words.first().cloned() else {
            return false;
        };
        // Cascade: dropping one cut fragment can expose the next word as the
        // same shape (thriller's `teeth.` over `between` fronts `your`, also
        // uncertain inside `between`'s audio). The clamp gate bounds the walk
        // to the cut region: the first word ending clearly before the cut
        // stops it.
        let mut dropped = 0;
        while let Some(previous) = self.segments.last() {
            let Some(committed) = previous.words.last().cloned() else {
                break;
            };
            let previous_end = previous.end;
            let word_count = previous.words.len();
            if word_count <= 1 {
                break;
            }
            if !seam_a_side_trust_flip_should_drop(
                &committed,
                &head,
                previous_end,
                self.max_word_span_original_seconds,
            ) {
                break;
            }
            let Some(previous) = self.segments.last_mut() else {
                break;
            };
            let keep = previous.words.len() - 1;
            let chars: Vec<char> = previous.text.chars().collect();
            let new_text = match leading_word_char_offset(&chars, &previous.words, keep) {
                Some(offset) => chars[..offset]
                    .iter()
                    .collect::<String>()
                    .trim()
                    .to_string(),
                None => crate::transcript_text::join_segment_texts(
                    previous.words[..keep].iter().map(|word| word.word.as_str()),
                ),
            };
            if new_text.trim().is_empty() {
                break;
            }
            previous.words.pop();
            previous.text = new_text;
            dropped += 1;
        }
        dropped > 0
    }
}

/// Pure-terms predicate for the A-side seam trust-flip
/// (`TranscriptAssembler::drop_seam_misdecoded_tail`). Separated out so the
/// five recon rows (2 actionable, 3 negative controls) pin it as unit tests
/// the way C1's E1 did: no discriminator visible here means no rule ships.
fn seam_a_side_trust_flip_should_drop(
    committed: &WordTimestamp,
    head: &WordTimestamp,
    previous_end: f32,
    max_word_span_original_seconds: Option<f32>,
) -> bool {
    // The head must reach back over the committed word's audio.
    if head.start >= committed.end {
        return false;
    }
    // The committed word is the one the cut landed on: clamped at the cut,
    // neither finished well before it (new speech followed) nor run past it
    // (a word that owns audio past the cut is not a cut fragment).
    if previous_end - committed.end > SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS
        || committed.end - previous_end > SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS
    {
        return false;
    }
    // The head re-read the committed word's audio, not merely nearby audio:
    // it starts before the cut AND its window reaches the committed word's
    // end (the part the cut clamped). A fixed past-cut margin used to be the
    // gate here, but a short function word whose whole window sits within a
    // few hundredths of a second of the boundary ("a" at 152.878–153.038 for
    // "ap-" ending at 152.97, seam 153.0; "is" at 228.797–229.036 for "does"
    // ending at 229.0) still heard the straddling audio -- it just has little
    // duration on the far side. Requiring coverage of the committed end plus
    // a real overlap of the two windows keeps genuinely consecutive words
    // (which only touch at the seam) out of this rule.
    if head.start >= previous_end || head.end < committed.end {
        return false;
    }
    let overlap = (head.end.min(committed.end) - head.start.max(committed.start)).max(0.0);
    if overlap < SEAM_A_SIDE_MIN_OVERLAP_SECONDS {
        return false;
    }
    if normalize_words(&committed.word) == normalize_words(&head.word)
        || !head.word.chars().any(|ch| ch.is_ascii_alphabetic())
    {
        return false;
    }
    let (Some(committed_confidence), Some(head_confidence)) =
        (committed.confidence, head.confidence)
    else {
        return false;
    };
    // Trust-flip of the B-side premise: the certain reading owns the audio.
    // Here the head is certain and the committed word is not, so the head
    // wins and the committed fragment goes. The head need not reach the
    // 0.85 floor on its own -- when the committed fragment is deeply
    // uncertain (lobster's `progen.` @0.347), a head that is clearly the
    // better reading of the slot owns it. A near-tie keeps both copies
    // (the `Lippers`/`flipping.` near-miss: 0.707 vs 0.59).
    if committed_confidence >= SEAM_PHANTOM_COMMITTED_MIN_CONFIDENCE {
        return false;
    }
    if head_confidence
        < (committed_confidence + SEAM_TRUST_FLIP_HEAD_MARGIN)
            .min(SEAM_PHANTOM_COMMITTED_MIN_CONFIDENCE)
    {
        return false;
    }
    // A cap-pinned head is a stretched placement artifact, not a
    // whole-word reading -- unless its stretched window fully covers the
    // fragile committed fragment it shadows. In that shape the fragment
    // has no audio coverage of its own left: the head already claims the
    // whole slot, and keeping both duplicates one decoded word (lobster's
    // `progen.`/`broken.` over "fruging"). A merely partial overlap stays
    // untrusted: the cap-pinned head says nothing certain about the part
    // of the fragment it does not cover.
    if let Some(limit) = max_word_span_original_seconds
        && head.end - head.start >= limit - 0.05
        && (head.start > committed.start + 0.05 || head.end < committed.end - 0.05)
    {
        return false;
    }
    true
}

/// Head-joined re-read candidate for seams the timestamps cannot prove:
/// the current slice's head starts at or past the committed boundary, so no
/// audio is shared by construction. A seam stitch is then only plausible for
/// the straddling-unit shape, where both slices decoded one unit that the
/// cut split: the committed tail unit re-appears at, or within a few
/// fragments of, the current head. Token equality here is only a gate --
/// the stitch's own regap / seam-clamp vet still decides.
fn rule_gated_head_reread_candidate(previous: &Segment, current: &Segment) -> bool {
    let previous_units = overlap_units(&previous.text);
    let current_units = overlap_units(&current.text);
    let Some(tail) = previous_units.last() else {
        return false;
    };
    current_units
        .iter()
        .take(3)
        .any(|unit| unit.token == tail.token && !is_numeric_unit(&tail.token))
}

// A transducer's final flush can put a character and punctuation
// entirely in padding. Their timestamps collapse onto the input end.
// Prefer the next decode's timed token, without moving either clock.
fn discard_clamped_duplicate(previous: &mut Segment, current: &Segment) -> bool {
    let [first, stop, ..] = current.words.as_slice() else {
        return false;
    };
    let mut chars = first.word.chars();
    if previous.speaker != current.speaker
        || !matches!(chars.next(), Some('㐀'..='䶿' | '一'..='鿿'))
        || chars.next().is_some()
        || is_numeric_unit(&first.word)
        || !matches!(stop.word.as_str(), "。" | "！" | "？")
        || !(0.0..=0.05).contains(&(first.start - previous.end))
        || first.end <= first.start
        || first.end - previous.end > 0.1
        || !current.text.starts_with(&first.word)
    {
        return false;
    }
    let mut n = previous.words.len();
    if n > 0
        && matches!(
            previous.words[n - 1].word.as_str(),
            "，" | "。" | "！" | "？"
        )
    {
        n -= 1
    }
    if n < 2
        || previous.words[n - 1].word != first.word
        || previous.words[n - 2].word == first.word
        || previous.words[n - 2].end >= previous.end
        || previous.words[n - 1..]
            .iter()
            .any(|w| w.start != previous.end || w.end != previous.end)
    {
        return false;
    }
    let suffix = previous.words[n - 1..]
        .iter()
        .map(|w| w.word.as_str())
        .collect::<String>();
    let Some(prefix) = previous.text.strip_suffix(&suffix) else {
        return false;
    };
    if prefix.trim().is_empty() {
        return false;
    }
    previous.text.truncate(prefix.len());
    previous.words.truncate(n - 1);
    true
}

fn speakers_conflict(previous: &Segment, current: &Segment) -> bool {
    match (&previous.speaker, &current.speaker) {
        (Some(left), Some(right)) => left != right,
        _ => false,
    }
}

/// Rewrite seam text when a tail-anchored suffix/prefix overlap exists.
/// Returns `true` when `current` was trimmed (caller drops it if empty).
/// Never extends `previous.end`.
fn apply_suffix_prefix_stitch(
    previous: &mut Segment,
    current: &mut Segment,
    min_units: usize,
    time_overlap_seconds: f32,
    max_seam_regap_seconds: f32,
    approximate_word_timestamps: bool,
    max_word_span_original_seconds: Option<f32>,
) -> bool {
    let Some(overlap) = suffix_prefix_overlap(
        &previous.text,
        &current.text,
        min_units,
        time_overlap_seconds,
        !approximate_word_timestamps,
    ) else {
        return false;
    };
    let consume_end = extend_consumed_current_end(&current.text, overlap.curr_end);
    let prev_prefix = char_prefix(&previous.text, overlap.prev_start);
    let consumed = current
        .text
        .chars()
        .take(consume_end)
        .skip(overlap.curr_start)
        .collect::<String>();
    let consumed = consumed.trim();
    let remainder = char_suffix(&current.text, consume_end).trim().to_string();
    let previous_words = split_words_at_char(&previous.text, &previous.words, overlap.prev_start);
    let current_words = split_words_at_char(&current.text, &current.words, consume_end);
    // Reject the seam when both segments carry acoustic (non-interpolated) word
    // timestamps and the matched word-instances sit several seconds apart in
    // the original audio. A true slice-boundary re-read lands within the
    // inter-slice overlap (~0.5s at `SlicingOptions::default`) so the two
    // word-instances are acoustically adjacent. A legitimate repeat (a verse
    // re-sung seconds later, an ABAB pattern in a song, etc.) sits far beyond
    // that gap; stitching would consume real words from both segments and lose
    // audible content. Interpolated families carry synthetic tile times, so
    // their regap is not acoustically meaningful and the guard is skipped.
    //
    // A single-unit seam additionally needs the whole vet: one shared word is
    // textually unredundant, so it is admitted only because BOTH word-instances
    // are placed on the original timeline, the earlier one is the word the cut
    // landed on (clamped at `previous.end` or within its end-estimate
    // jitter), and the later one begins where the straddling audio restarts
    // (at/before `previous.end` within onset jitter). A word that finished
    // well before the cut, followed by a same-text word after it, is a
    // genuine back-to-back repeat and is refused by the clamp check; a word
    // with no usable times of its own is refused outright.
    //
    // A seam that skipped leading re-read fragments additionally needs every
    // fragment word placed in the committed region (midpoint strictly before
    // `previous.end`: exactly the words the midpoint trim drops). A fragment
    // whose audio lies at/past the boundary is new speech -- a fresh phrase
    // that merely happens to be fronted by the previous tail word -- and must
    // survive.
    let single_unit = overlap.units == 1;
    let unit_token = current
        .text
        .chars()
        .skip(overlap.curr_start)
        .take(overlap.curr_end - overlap.curr_start)
        .collect::<String>();
    let non_cjk_single_unit = single_unit && !is_single_cjk_char(&unit_token);
    let mut acoustic_vet_passed = true;
    if !approximate_word_timestamps {
        acoustic_vet_passed = match (
            previous_words
                .as_ref()
                .and_then(|(_, matched)| matched.last()),
            current_words
                .as_ref()
                .and_then(|(matched, _)| matched.get(overlap.skip_curr_units)),
        ) {
            (Some(prev_match_last), Some(curr_match_first)) => {
                let regap_seconds = curr_match_first.start - prev_match_last.end;
                if regap_seconds > max_seam_regap_seconds {
                    return false;
                }
                // The current copy must restart where the previous reading
                // left off, within the seam-scale budget (onset jitter plus
                // the slice overlap re-hear). A copy restarting well after it
                // sits behind different audio -- the phrase ended, a pause,
                // then the phrase AGAIN -- and stitching would consume real
                // words from the current segment. The regap guard above only
                // bounds gross displacement; a fast genuine repeat (a
                // back-to-back "I need to go") restarts ~1 s after the
                // previous reading while staying under it. Single-unit seams
                // never reach this bound: their clamp and past-end checks
                // already hold the restart under ~0.25 s.
                if regap_seconds > SEGMENT_STITCH_REHOME_MAX_RESTART_GAP_SECONDS {
                    return false;
                }
                // A committed word pinned at the family span cap is a
                // stretched placement artifact (band-final edge grant
                // inherited the band tail, then the cap clamped it), not a
                // genuine re-read anchor. Letting it stand as one makes the
                // overlap look like a seam re-read and lets the stitch eat
                // the current slice's real head.
                if let Some(limit) = max_word_span_original_seconds
                    && prev_match_last.end - prev_match_last.start >= limit - 0.05
                {
                    return false;
                }
                // A re-read is audio the previous slice already covered, so the
                // current slice's copy of the phrase must sit at/before
                // `previous.end` (inside the inter-slice overlap). A phrase
                // that BEGINS after the previous segment's end is new audio the
                // previous slice never transcribed -- a deliberate repeat/echo
                // landing at the cut -- even when its regap is small enough to
                // pass the check above.
                let past_prev_end = curr_match_first.start - previous.end;
                if past_prev_end > SEGMENT_STITCH_REREAD_MAX_PAST_PREV_END_SECONDS {
                    return false;
                }
                if single_unit
                    && previous.end - prev_match_last.end
                        > SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS
                {
                    return false;
                }
                if overlap.skip_curr_units > 0 {
                    let fragments_committed = current_words
                        .as_ref()
                        .map(|(matched, _)| {
                            !matched.is_empty()
                                && matched
                                    .iter()
                                    .take(overlap.skip_curr_units)
                                    .all(|fragment| {
                                        0.5 * (fragment.start + fragment.end) < previous.end
                                    })
                        })
                        .unwrap_or(false);
                    if !fragments_committed {
                        return false;
                    }
                }
                true
            }
            _ => false,
        };
    }
    if non_cjk_single_unit && !acoustic_vet_passed {
        return false;
    }
    let leftover_words = current_words
        .as_ref()
        .map(|(_, leftover)| leftover.clone())
        .unwrap_or_default();
    if speakers_conflict(previous, current) {
        current.text = remainder;
        current.words = leftover_words;
        return true;
    }
    // The overlap phrase is re-homed onto `previous` below: its text becomes
    // `prev_prefix + consumed`, so `previous` keeps every word it already had
    // -- the words before the overlap AND the overlap's own words. Truncating
    // `previous.words` to the pre-overlap prefix (the historical behavior)
    // deleted the overlap's words here while `current.words = leftover` dropped
    // them on the other side, so a phrase whose speech straddled the slice
    // boundary (the overlap re-read) survived in text but lost every word
    // window. Keeping the earlier segment's native acoustic words leaves exactly
    // one timed copy of the phrase in the timeline.
    let mut completed = format!("{prev_prefix}{consumed}");
    // A period sitting on `previous` after the overlap is a truncated-slice
    // hallucination when current continues with content (no punct right after
    // the overlap). Keep it only when the remainder is empty or current
    // already carried immediately-following seam punct. Conversely, the
    // earlier copy's trailing punct is the same artifact once the re-homed
    // text carries the current slice's seam punct ("too." + "too," ->
    // "too,", never "too,.").
    let consumed_ends_punct = consumed.chars().last().is_some_and(is_seam_punctuation);
    let strip_trailing_punct =
        (consume_end == overlap.curr_end && !remainder.is_empty()) || consumed_ends_punct;
    if !strip_trailing_punct {
        let trailing = previous_trailing_punct(&previous.text, overlap.prev_end);
        if !trailing.is_empty() && !completed.ends_with(&trailing) {
            completed.push_str(&trailing);
        }
    }
    // A matched previous-side word clamped at `previous.end` is a text-only
    // continuation: that phrase's audio runs past the previous slice's cut,
    // so the windows stamped there (pinned out to the slice end by the
    // placement tail) cover silence, not speech. The current slice re-decoded
    // the same phrase with its own audio in view, and the acoustic vet above
    // already proved the two copies sit at this seam. Re-home the matched
    // words onto the current slice's windows: the text, word identity, and
    // confidence all stay with `previous`; only the phrase's timing moves to
    // the one reading that actually heard it.
    //
    // The re-home needs the seam geometry, or the words stay: the previous
    // tail clamps at the cut and the current side's copy keeps running past
    // that cut (a re-read of committed audio is compressed into the overlap
    // and stops at the cut). On top of that, EVERY word is judged on its own
    // windows, because text matching cannot tell a continuation from a LATER
    // utterance of the same phrase:
    //
    // - the current side's copy must BEGIN where the previous read left off,
    //   not inside it. A re-read of audio the previous slice already stamped
    //   starts over that audio and the decode stretches it out over the
    //   following gap; adopting it would unplace sound native windows.
    // - the restart must be CONTIGUOUS: the same word's audio keeps running
    //   from the cut, so its copy begins a little past the end of the
    //   committed reading. A copy that begins well past it sits behind
    //   different audio -- the phrase ended, a pause, then the phrase AGAIN
    //   -- and re-homing onto it anchors the committed words to the wrong
    //   occurrence.
    // - the adopted window must not BEGIN past the next word in the final
    //   stream (within the seam clamp tolerance). That successor is the
    //   following matched word -- still on the previous side when it keeps
    //   its own windows -- or the current side's first survivor word when
    //   this pair ends the run. A re-home past it folds the timeline back on
    //   itself.
    let prev_side_clamped = previous_words
        .as_ref()
        .and_then(|(_, matched)| matched.last())
        .is_some_and(|last| previous.end - last.end <= SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS);
    let curr_side_past_cut = current_words
        .as_ref()
        .and_then(|(matched, _)| matched.last())
        .is_some_and(|last| last.end - previous.end > SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS);
    if !approximate_word_timestamps
        && prev_side_clamped
        && curr_side_past_cut
        && let (Some((mut prefix, mut matched_prev)), Some((matched_curr, _))) =
            (previous_words, current_words)
    {
        let rehome = matched_prev
            .iter()
            .enumerate()
            .zip(matched_curr.iter().skip(overlap.skip_curr_units))
            .map(|((index, prev_word), curr_word)| {
                let past_previous_read = curr_word.start > prev_word.end;
                let contiguous_restart = curr_word.start - prev_word.end
                    <= SEGMENT_STITCH_REHOME_MAX_RESTART_GAP_SECONDS;
                let keeps_stream_order = matched_prev
                    .get(index + 1)
                    .map(|next| next.start)
                    .or_else(|| leftover_words.first().map(|next| next.start))
                    .is_none_or(|next_start| {
                        curr_word.start - next_start <= SEGMENT_STITCH_SEAM_CLAMP_TOLERANCE_SECONDS
                    });
                // A cap-pinned committed word is a stretched artifact: its
                // stamped window covers silence-padded tail, not speech, so
                // re-homing it onto the current slice's windows would anchor
                // the text to an occurrence it does not own.
                let stretched_artifact = max_word_span_original_seconds
                    .is_some_and(|limit| prev_word.end - prev_word.start >= limit - 0.05);
                past_previous_read
                    && contiguous_restart
                    && keeps_stream_order
                    && !stretched_artifact
            })
            .collect::<Vec<_>>();
        for ((prev_word, curr_word), do_rehome) in matched_prev
            .iter_mut()
            .zip(matched_curr.iter().skip(overlap.skip_curr_units))
            .zip(rehome)
        {
            if do_rehome {
                prev_word.start = curr_word.start;
                prev_word.end = curr_word.end;
            }
        }
        prefix.extend(matched_prev);
        previous.words = prefix;
    }
    previous.text = completed;
    current.text = remainder;
    current.words = leftover_words;
    true
}

fn map_word_time_to_original(
    word: &WordTimestamp,
    relative_offset: f32,
    time_domain: SegmentTimeDomain,
    timeline: &TimelineMap,
    segment_start: f32,
    segment_end: f32,
    max_word_span_original_seconds: Option<f32>,
) -> Option<WordTimestamp> {
    let text = word.word.trim();
    if text.is_empty() || !word.start.is_finite() || !word.end.is_finite() {
        return None;
    }
    let mut start = word.start.max(0.0);
    let mut end = word.end.max(start);
    if time_domain != SegmentTimeDomain::AbsoluteOriginal {
        start += relative_offset;
        end += relative_offset;
    }
    let mut original_start = timeline
        .map_processed_to_original_seconds(start)
        .clamp(segment_start, segment_end);
    let mut original_end = timeline
        .map_processed_to_original_seconds(end)
        .max(original_start)
        .clamp(original_start, segment_end);
    // Re-clamp the width in original time. A packed timeline stretches a word
    // straddling an elision by the elided length, so first crop the window to
    // the retained flank its processed-time center occupies; then any
    // remaining overflow (a genuinely wide window, or no elision junction) is
    // settled with a plain end trim, mirroring the family cap's
    // `word.end = word.start + limit` semantics.
    if let Some(limit) = max_word_span_original_seconds
        && original_end - original_start > limit
    {
        if let Some((cropped_start, cropped_end)) =
            crop_processed_window_to_elision_flank(start, end, timeline)
        {
            let cropped_original_start = timeline
                .map_processed_to_original_seconds(cropped_start)
                .clamp(segment_start, segment_end);
            let cropped_original_end = timeline
                .map_processed_to_original_seconds(cropped_end)
                .max(cropped_original_start)
                .clamp(cropped_original_start, segment_end);
            if cropped_original_end > cropped_original_start {
                original_start = cropped_original_start;
                original_end = cropped_original_end;
            }
        }
        if original_end - original_start > limit {
            original_end = original_start + limit;
        }
    }
    Some(WordTimestamp {
        speaker: word.speaker.clone(),
        word: text.to_string(),
        start: original_start,
        end: original_end,
        confidence: word.confidence,
    })
}

/// Crop a processed-time window to the retained flank of an eliding
/// (packed-timeline) junction that it straddles. A packed `TimelineMap` lays
/// retained spans back-to-back with a short padding seam at the junction;
/// the anchor pair across that junction has a small processed delta but a
/// large original delta (the elided region). A decoded word window that
/// crosses it would be stretched by the elided region after mapping; its
/// true audio must sit on one of the two flanks, so the window is trimmed
/// to the flank its center occupies.
fn crop_processed_window_to_elision_flank(
    start: f32,
    end: f32,
    timeline: &TimelineMap,
) -> Option<(f32, f32)> {
    let anchors = timeline.anchors();
    let mut best: Option<(f32, f32, f32)> = None;
    for pair in anchors.windows(2) {
        let processed_span = pair[1].processed_seconds - pair[0].processed_seconds;
        let original_span = pair[1].original_seconds - pair[0].original_seconds;
        if original_span < 0.5 || original_span <= 2.0 * processed_span.max(0.0) {
            continue; // not an eliding junction
        }
        if pair[0].processed_seconds >= end || pair[1].processed_seconds <= start {
            continue; // junction does not overlap the word window
        }
        match best {
            Some((_, _, best_span)) if best_span >= original_span => {}
            _ => {
                best = Some((
                    pair[0].processed_seconds,
                    pair[1].processed_seconds,
                    original_span,
                ))
            }
        }
    }
    let (junction_start, junction_end, _) = best?;
    let center = (start + end) / 2.0;
    let trimmed = if center >= (junction_start + junction_end) / 2.0 {
        (junction_end.max(start), end)
    } else {
        (start, junction_start.min(end))
    };
    (trimmed.1 > trimmed.0 + 1e-6).then_some(trimmed)
}

/// Trim the part of a mapped segment that lies in the audio region a prior slice
/// already committed (`[.., boundary)` in original-timeline seconds). Returns
/// `true` when the whole segment falls inside that region and should be dropped.
///
/// A word is assigned to whichever side of `boundary` holds the majority of it
/// (midpoint rule), so a word straddling the cut is kept in exactly one slice.
/// Leading committed words are dropped and the segment text is reconstructed
/// from the surviving word span (exact substring of the original text, so CJK
/// and glued punctuation stay intact); a segment left empty is dropped.
/// Normalized tail units of the committed previous segment that a trimmed
/// head word could echo: words reaching into [`TRIM_TAIL_MATCH_LOOKBACK_SECONDS`]
/// before the trim boundary. See `trim_committed_overlap`.
fn prev_tail_match_units(previous: &Segment, boundary: f32) -> Vec<String> {
    previous
        .words
        .iter()
        .filter(|word| word.end >= boundary - TRIM_TAIL_MATCH_LOOKBACK_SECONDS)
        .flat_map(|word| normalize_words(&word.word))
        .collect()
}

fn trim_committed_overlap(
    segment: &mut Segment,
    boundary: f32,
    prev_tail_units: &[String],
) -> bool {
    // Whole segment already behind the committed frontier: drop it outright.
    // (This is the standalone-orphan shape, e.g. a hallucinated 1-word cue.)
    if segment.end <= boundary {
        return true;
    }
    if segment.words.is_empty() {
        // A wordless slice-spanning segment's midpoint almost never sits inside
        // the 0.5–2s overlap, so a midpoint rule would keep the whole re-read.
        // Leave the text for suffix-prefix stitch instead of dropping or keeping
        // the segment as a unit.
        return false;
    }
    // Leading words whose majority sits behind the boundary are re-reads of
    // committed audio -- but only when they are wholly behind it or their
    // content matches the committed tail. A word reaching past the boundary
    // owns uncommitted audio too, so with no tail match it goes only when
    // weak: a genuinely-new head word collapsed onto the seam by slice-head
    // timestamping can still carry the certainty of the slice that heard it
    // whole (see SEAM_TRIM_HEAD_MIN_CONFIDENCE), while a mistranscribed
    // straddle or hallucinated head is decoded weakly. Punctuation-only and
    // confidence-less heads keep the old behavior. The suffix-prefix stitch,
    // phantom, and re-read rules downstream still handle what these gates
    // let through.
    let first_keep = segment.words.iter().position(|word| {
        if 0.5 * (word.start + word.end) >= boundary {
            return true;
        }
        if word.end <= boundary {
            return false;
        }
        let units = normalize_words(&word.word);
        if units.is_empty()
            || units
                .iter()
                .any(|unit| prev_tail_units.iter().any(|tail| tail == unit))
        {
            return false;
        }
        matches!(
            word.confidence,
            Some(confidence) if confidence >= SEAM_TRIM_HEAD_MIN_CONFIDENCE
        )
    });
    let Some(first_keep) = first_keep else {
        // Every word's majority sits in the committed region.
        return true;
    };
    if first_keep == 0 {
        return false;
    }
    let chars: Vec<char> = segment.text.chars().collect();
    let new_text = match leading_word_char_offset(&chars, &segment.words, first_keep) {
        Some(offset) => chars[offset..]
            .iter()
            .collect::<String>()
            .trim()
            .to_string(),
        // Words did not align to the text (unexpected): rebuild from the kept
        // word tokens rather than mis-slice the string.
        None => crate::transcript_text::join_segment_texts(
            segment.words[first_keep..]
                .iter()
                .map(|word| word.word.as_str()),
        ),
    };
    segment.words.drain(0..first_keep);
    if let Some(first) = segment.words.first() {
        segment.start = first.start;
    }
    segment.text = new_text;
    segment.text.trim().is_empty()
}

/// Char offset at which `words[first_keep]` begins within `chars`, found by the
/// same greedy whitespace-delimited match the cue splitter uses. Returns `None`
/// if a leading word does not align to the text.
fn leading_word_char_offset(
    chars: &[char],
    words: &[WordTimestamp],
    first_keep: usize,
) -> Option<usize> {
    let mut idx = 0usize;
    for word in &words[..first_keep] {
        while idx < chars.len() && chars[idx].is_whitespace() {
            idx += 1;
        }
        let token: Vec<char> = word.word.trim().chars().collect();
        if token.is_empty() {
            continue;
        }
        if idx + token.len() > chars.len() || chars[idx..idx + token.len()] != token[..] {
            return None;
        }
        idx += token.len();
    }
    while idx < chars.len() && chars[idx].is_whitespace() {
        idx += 1;
    }
    Some(idx)
}

/// Split `words` at the first token whose aligned start is `>= char_index`.
/// `None` when the greedy word/text walk does not align (leave words alone).
fn split_words_at_char(
    text: &str,
    words: &[WordTimestamp],
    char_index: usize,
) -> Option<(Vec<WordTimestamp>, Vec<WordTimestamp>)> {
    if words.is_empty() {
        return Some((Vec::new(), Vec::new()));
    }
    let chars: Vec<char> = text.chars().collect();
    let mut split_at = words.len();
    for index in 0..=words.len() {
        let offset = leading_word_char_offset(&chars, words, index)?;
        if offset >= char_index {
            split_at = index;
            break;
        }
    }
    Some((words[..split_at].to_vec(), words[split_at..].to_vec()))
}

/// Word list for [`TranscriptAssembler::try_drop_redundant_segment`].
/// ASCII keeps the historical fold (`don't` → `dont`, `twenty-one` →
/// `twentyone`, `café` → `caf`). CJK has no ASCII letters, so it falls
/// through to one unit per non-punctuation character.
///
/// Shared with the longform driver's collapsed-run head-echo match, which
/// must fold echo text exactly the way the seam stitch does.
pub(crate) fn normalize_words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .flat_map(|word| {
            let ascii: String = word
                .chars()
                .filter(|ch| ch.is_ascii_alphanumeric())
                .collect::<String>()
                .to_ascii_lowercase();
            if !ascii.is_empty() {
                return vec![ascii];
            }
            word.chars()
                .filter(|ch| !is_seam_punctuation(*ch))
                .map(|ch| ch.to_string())
                .collect::<Vec<_>>()
        })
        .filter(|word| !word.is_empty())
        .collect()
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OverlapUnit {
    token: String,
    start: usize,
    end: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SuffixPrefixOverlap {
    prev_start: usize,
    prev_end: usize,
    curr_start: usize,
    curr_end: usize,
    /// Number of matched overlap units. A one-unit seam is textually
    /// unredundant, so its callers require the acoustic vet to have actually
    /// placed both word-instances on the timeline before it may stand.
    units: usize,
    /// Leading `current` units consumed beyond the match. A straddling word
    /// is sometimes fronted in the re-decode by a fragment of the earlier
    /// word(s) ("...blacked out." / "I black out, but..."); the fragments are
    /// re-read audio the previous slice already committed, so the one-word
    /// match sits one or two units in. The vet must prove every fragment word
    /// is committed-region audio before the skip may stand.
    skip_curr_units: usize,
}

fn is_seam_punctuation(ch: char) -> bool {
    matches!(
        ch,
        ',' | '.' | '!' | '?' | ';' | ':' | '，' | '。' | '！' | '？' | '；' | '：' | '、'
    )
}

fn is_ascii_word_char(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '\'' || ch == '-'
}

fn is_cjk_numeral(ch: char) -> bool {
    matches!(
        ch,
        '零' | '一'
            | '二'
            | '三'
            | '四'
            | '五'
            | '六'
            | '七'
            | '八'
            | '九'
            | '十'
            | '百'
            | '千'
            | '万'
    )
}

fn is_numeric_unit(token: &str) -> bool {
    !token.is_empty()
        && token
            .chars()
            .all(|ch| ch.is_ascii_digit() || is_cjk_numeral(ch))
}

fn is_single_cjk_char(token: &str) -> bool {
    let mut chars = token.chars();
    match (chars.next(), chars.next()) {
        (Some(ch), None) => !ch.is_ascii() && !ch.is_ascii_whitespace(),
        _ => false,
    }
}

fn overlap_units(text: &str) -> Vec<OverlapUnit> {
    let chars: Vec<char> = text.chars().collect();
    let mut units = Vec::new();
    let mut index = 0usize;
    while index < chars.len() {
        let ch = chars[index];
        if ch.is_whitespace() || is_seam_punctuation(ch) {
            index += 1;
            continue;
        }
        if is_ascii_word_char(ch) {
            let start = index;
            let mut token = String::new();
            while index < chars.len() && is_ascii_word_char(chars[index]) {
                token.push(chars[index].to_ascii_lowercase());
                index += 1;
            }
            units.push(OverlapUnit {
                token,
                start,
                end: index,
            });
            continue;
        }
        units.push(OverlapUnit {
            token: ch.to_string(),
            start: index,
            end: index + 1,
        });
        index += 1;
    }
    units
}

fn char_prefix(text: &str, char_count: usize) -> String {
    text.chars().take(char_count).collect()
}

fn char_suffix(text: &str, char_skip: usize) -> String {
    text.chars().skip(char_skip).collect()
}

const CJK_CHAR_SECONDS: f32 = 0.18;

/// Longest *suffix* of `previous` that is a prefix of `current`. Interior
/// matches are not considered: a re-read can only replay the previous tail.
/// A single non-CJK unit is only a *candidate* here; on acoustic families
/// the caller must still pass its full acoustic vet, and on interpolated
/// tile times it is refused outright.
///
/// When no head-anchored match stands on acoustic families, one further
/// candidate is admitted: the previous tail word equal to the current's
/// second or third unit, i.e. the match shifted one or two units past
/// leading re-read fragments ("...blacked out." / "I black out, but...").
/// The fragments are partial re-decodes of the last word(s) inside the
/// inter-slice overlap and would otherwise block the one-word seam outright.
/// Like the head-anchored candidate it stays a candidate:
/// `apply_suffix_prefix_stitch` must place the matched word on the timeline,
/// pass the regap / past / seam-clamp vet, AND prove every skipped fragment
/// word is committed-region audio (a word the midpoint trim drops) before the
/// seam may stand.
fn suffix_prefix_overlap(
    previous: &str,
    current: &str,
    min_units: usize,
    time_overlap_seconds: f32,
    acoustic: bool,
) -> Option<SuffixPrefixOverlap> {
    let previous_units = overlap_units(previous);
    let current_units = overlap_units(current);
    if previous_units.is_empty() || current_units.is_empty() {
        return None;
    }
    let max_n = previous_units.len().min(current_units.len());
    if max_n == 0 {
        return None;
    }
    for n in (1..=max_n).rev() {
        let previous_suffix = &previous_units[previous_units.len() - n..];
        let current_prefix = &current_units[..n];
        if !previous_suffix
            .iter()
            .zip(current_prefix)
            .all(|(left, right)| left.token == right.token)
        {
            continue;
        }
        if !accept_overlap_n(
            n,
            min_units,
            previous_suffix,
            &current_units,
            time_overlap_seconds,
            acoustic,
        ) {
            continue;
        }
        return Some(SuffixPrefixOverlap {
            prev_start: previous_suffix[0].start,
            prev_end: previous_suffix[n - 1].end,
            curr_start: current_prefix[0].start,
            curr_end: current_prefix[n - 1].end,
            units: n,
            skip_curr_units: 0,
        });
    }
    if acoustic && current_units.len() >= 2 {
        let previous_tail = &previous_units[previous_units.len() - 1];
        let mut skip = 0usize;
        for (index, shifted) in current_units.iter().take(3).enumerate() {
            if index >= 1 && previous_tail.token == shifted.token {
                skip = index;
                break;
            }
        }
        if skip > 0
            && !is_numeric_unit(&previous_tail.token)
            && !is_single_cjk_char(&previous_tail.token)
        {
            let shifted = &current_units[skip];
            return Some(SuffixPrefixOverlap {
                prev_start: previous_tail.start,
                prev_end: previous_tail.end,
                curr_start: shifted.start,
                curr_end: shifted.end,
                units: 1,
                skip_curr_units: skip,
            });
        }
    }
    None
}

fn accept_overlap_n(
    n: usize,
    min_units: usize,
    overlap: &[OverlapUnit],
    current_units: &[OverlapUnit],
    time_overlap_seconds: f32,
    acoustic: bool,
) -> bool {
    if overlap.iter().all(|unit| is_numeric_unit(&unit.token)) {
        return false;
    }
    if n >= min_units {
        return true;
    }
    // Single-char CJK re-read (「我 我」, 「吃饭」/「饭，」): require the
    // windows to actually overlap by at least that char's spoken duration.
    // A doubled sentence-initial (「谢谢」) is a new phrase, not a re-read.
    if n == 1
        && time_overlap_seconds > 1.0e-3
        && time_overlap_seconds + 1.0e-3 >= CJK_CHAR_SECONDS
        && overlap.len() == 1
        && is_single_cjk_char(&overlap[0].token)
        && !(current_units.len() >= 2 && current_units[0].token == current_units[1].token)
    {
        return true;
    }
    // A single non-CJK word is admitted as a re-read *candidate* only for
    // families whose word timestamps are acoustic: the straddling-word shape
    // (the cut lands mid-word, both slices decode it, the earlier copy is
    // clamped at the boundary and the later copy restarts within onset
    // jitter). One shared word carries no textual redundancy, so on
    // interpolated tile times it stays refused (the historical English
    // head-word false positive); on acoustic families
    // `apply_suffix_prefix_stitch` then requires the full acoustic vet
    // (regap, past-previous-end, and the seam clamp) to pass, or the seam
    // is dropped there. The CJK single-char rule above is untouched.
    acoustic && n == 1 && !is_single_cjk_char(&overlap[0].token)
}

fn extend_consumed_current_end(current: &str, overlap_end: usize) -> usize {
    let chars: Vec<char> = current.chars().collect();
    if overlap_end >= chars.len() {
        return chars.len();
    }
    let mut end = overlap_end;
    while end < chars.len() && chars[end].is_whitespace() {
        end += 1;
    }
    while end < chars.len() && is_seam_punctuation(chars[end]) {
        end += 1;
    }
    end
}

/// Punctuation that already sat on `previous` after the overlap units.
fn previous_trailing_punct(previous: &str, prev_end: usize) -> String {
    let chars: Vec<char> = previous.chars().collect();
    let mut index = prev_end;
    while index < chars.len() && chars[index].is_whitespace() {
        index += 1;
    }
    let mut trailing = String::new();
    while index < chars.len() && is_seam_punctuation(chars[index]) {
        trailing.push(chars[index]);
        index += 1;
    }
    trailing
}

fn mostly_ascii_units(words: &[String]) -> bool {
    if words.is_empty() {
        return false;
    }
    let ascii = words.iter().filter(|word| word.is_ascii()).count();
    ascii * 2 >= words.len()
}

fn contains_window(haystack: &[String], needle: &[String]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return false;
    }
    haystack
        .windows(needle.len())
        .any(|window| window == needle)
}

/// Longest common *contiguous* window. DP is O(n·m) / O(min(n, m)) space.
fn longest_common_window_len(left: &[String], right: &[String]) -> usize {
    if left.is_empty() || right.is_empty() {
        return 0;
    }
    let (short, long) = if left.len() <= right.len() {
        (left, right)
    } else {
        (right, left)
    };
    let mut prev = vec![0usize; short.len() + 1];
    let mut best = 0usize;
    for long_token in long {
        let mut curr = vec![0usize; short.len() + 1];
        for (index, short_token) in short.iter().enumerate() {
            if short_token == long_token {
                curr[index + 1] = prev[index] + 1;
                best = best.max(curr[index + 1]);
            }
        }
        prev = curr;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::longform::{AudioSlice, AudioSliceKind, TimelineAnchor};

    fn slice(start: usize, end: usize) -> AudioSlice {
        AudioSlice {
            index: 0,
            kind: AudioSliceKind::Fixed,
            start_sample: start,
            end_sample: end,
            content_start_sample: start,
            content_end_sample: end,
        }
    }

    #[test]
    fn assembler_disambiguates_turn_labels_across_slices() {
        use crate::api::backend::DiarizationTurn;
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        let turns = || {
            vec![
                DiarizationTurn {
                    speaker: "SPEAKER_00".into(),
                    start: 0.0,
                    end: 1.0,
                    overlap: false,
                },
                DiarizationTurn {
                    speaker: "SPEAKER_01".into(),
                    start: 1.0,
                    end: 2.0,
                    overlap: false,
                },
            ]
        };
        for start in [0usize, 16_000] {
            assembler.push_slice_result(SliceTranscript {
                diarization: turns(),
                slice: slice(start, start + 16_000),
                text: String::new(),
                segments: Vec::new(),
                time_domain: SegmentTimeDomain::RelativeToSliceInput,
            });
        }
        let transcription = assembler.into_transcription();
        let speakers: std::collections::BTreeSet<&str> = transcription
            .diarization
            .iter()
            .map(|turn| turn.speaker.as_str())
            .collect();
        assert_eq!(
            speakers.len(),
            4,
            "two slices numbering from zero must not collapse: {speakers:?}"
        );
    }

    #[test]
    fn assembler_keeps_single_scope_turn_labels() {
        use crate::api::backend::DiarizationTurn;
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: vec![
                DiarizationTurn {
                    speaker: "SPEAKER_01".into(),
                    start: 0.0,
                    end: 1.0,
                    overlap: false,
                },
                DiarizationTurn {
                    speaker: "SPEAKER_03".into(),
                    start: 1.0,
                    end: 2.0,
                    overlap: true,
                },
            ],
            slice: slice(0, 16_000),
            text: String::new(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceInput,
        });
        let transcription = assembler.into_transcription();
        let speakers: Vec<&str> = transcription
            .diarization
            .iter()
            .map(|turn| turn.speaker.as_str())
            .collect();
        assert_eq!(speakers, vec!["SPEAKER_01", "SPEAKER_03"]);
    }

    #[test]
    fn assembler_maps_relative_segment_times() {
        let timeline = TimelineMap::from_anchors(vec![
            TimelineAnchor {
                processed_seconds: 0.0,
                original_seconds: 0.0,
            },
            TimelineAnchor {
                processed_seconds: 10.0,
                original_seconds: 10.0,
            },
        ]);
        let mut assembler = TranscriptAssembler::new(timeline, SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000, 32_000),
            text: "hello".to_string(),
            segments: vec![Segment {
                start: 0.0,
                end: 0.5,
                text: "hello".to_string(),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: vec![WordTimestamp {
                    speaker: None,
                    word: "hello".to_string(),
                    start: 0.1,
                    end: 0.4,
                    confidence: None,
                }],
            }],
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 1);
        assert!(transcription.segments[0].start >= 1.0);
        assert_eq!(transcription.segments[0].words.len(), 1);
        assert_eq!(transcription.segments[0].words[0].word, "hello");
        assert!(transcription.segments[0].words[0].start >= 1.1);
        assert!(transcription.segments[0].words[0].end <= 1.4);
    }

    #[test]
    fn map_word_time_to_original_clamps_width_across_an_elision() {
        // An eliding (packed) timeline: processed 4.9..5.0s covers original
        // 4.9..25.0s, so any processed-time word straddling 5.0s would be
        // stretched by the elided ~20s. Mirrors the lobster-uvr D2 shape.
        let timeline = TimelineMap::from_anchors(vec![
            TimelineAnchor {
                processed_seconds: 0.0,
                original_seconds: 0.0,
            },
            TimelineAnchor {
                processed_seconds: 4.9,
                original_seconds: 4.9,
            },
            TimelineAnchor {
                processed_seconds: 5.0,
                original_seconds: 25.0,
            },
            TimelineAnchor {
                processed_seconds: 10.0,
                original_seconds: 30.0,
            },
        ]);
        let word = WordTimestamp {
            speaker: None,
            word: "stretch".to_string(),
            start: 4.95,
            end: 6.45,
            confidence: None,
        };
        let mapped = map_word_time_to_original(
            &word,
            0.0,
            SegmentTimeDomain::AbsoluteOriginal,
            &timeline,
            0.0,
            30.0,
            Some(1.7),
        )
        .expect("mapped word");
        // The window's center is past the elision slot, so it is cropped to
        // the post-elision retained flank (its true audio lives there).
        assert!(
            (mapped.start - 25.0).abs() < 1e-4,
            "onset snapped to the post-elision flank, got {}",
            mapped.start
        );
        assert!(
            mapped.end - mapped.start <= 1.7 + 1e-6,
            "width within the post-pad limit, got {}",
            mapped.end - mapped.start
        );
    }

    #[test]
    fn map_word_time_to_original_crops_to_the_pre_elision_flank_when_center_precedes() {
        let timeline = TimelineMap::from_anchors(vec![
            TimelineAnchor {
                processed_seconds: 0.0,
                original_seconds: 0.0,
            },
            TimelineAnchor {
                processed_seconds: 4.9,
                original_seconds: 4.9,
            },
            TimelineAnchor {
                processed_seconds: 5.0,
                original_seconds: 25.0,
            },
            TimelineAnchor {
                processed_seconds: 10.0,
                original_seconds: 30.0,
            },
        ]);
        let word = WordTimestamp {
            speaker: None,
            word: "stretch".to_string(),
            start: 4.0,
            end: 5.05,
            confidence: None,
        };
        let mapped = map_word_time_to_original(
            &word,
            0.0,
            SegmentTimeDomain::AbsoluteOriginal,
            &timeline,
            0.0,
            30.0,
            Some(1.7),
        )
        .expect("mapped word");
        assert!(
            (mapped.end - 4.9).abs() < 1e-4,
            "offset snapped to the pre-elision flank, got {}",
            mapped.end
        );
        assert!(mapped.start >= 4.0 - 1e-6);
    }

    #[test]
    fn map_word_time_to_original_leaves_legal_widths_untouched() {
        // Identity timeline: a word at exactly the post-pad width (whisper
        // cap 1.5 + 0.2) must not shrink; a sub-limit word maps through.
        let timeline = TimelineMap::identity();
        let at_limit = WordTimestamp {
            speaker: None,
            word: "wide".to_string(),
            start: 2.0,
            end: 3.7,
            confidence: None,
        };
        let mapped = map_word_time_to_original(
            &at_limit,
            0.0,
            SegmentTimeDomain::AbsoluteOriginal,
            &timeline,
            0.0,
            10.0,
            Some(1.7),
        )
        .expect("mapped word");
        assert_eq!(mapped.start, 2.0);
        assert_eq!(mapped.end, 3.7);

        let narrow = WordTimestamp {
            speaker: None,
            word: "narrow".to_string(),
            start: 4.0,
            end: 4.3,
            confidence: None,
        };
        let mapped = map_word_time_to_original(
            &narrow,
            0.0,
            SegmentTimeDomain::AbsoluteOriginal,
            &timeline,
            0.0,
            10.0,
            Some(1.7),
        )
        .expect("mapped word");
        assert_eq!(mapped.start, 4.0);
        assert_eq!(mapped.end, 4.3);
    }

    #[test]
    fn map_word_time_to_original_end_trims_com_stretched_word_on_identity_timeline() {
        // Identity timeline (a Fixed/Energy plan with no elision junction,
        // so the flank crop cannot fire): an uncapped COM-tier word
        // stretched across the trailing silence of a 20 s decode - the
        // pre-C1 shape, normally kept out by the cap call inside the tier -
        // reaches the post-map clamp at full width. The plain end trim must
        // settle it at exactly start + limit (whisper cap 1.5 + 0.2 pad),
        // touching only the end.
        let timeline = TimelineMap::identity();
        let stretched = WordTimestamp {
            speaker: None,
            word: "tail".to_string(),
            start: 0.0,
            end: 20.0,
            confidence: None,
        };
        let mapped = map_word_time_to_original(
            &stretched,
            0.0,
            SegmentTimeDomain::AbsoluteOriginal,
            &timeline,
            0.0,
            20.0,
            Some(1.7),
        )
        .expect("mapped word");
        assert_eq!(mapped.start, 0.0);
        assert_eq!(mapped.end, 1.7);

        // A wide window away from both clamps keeps its start exactly and
        // trims only its end.
        let mid = WordTimestamp {
            speaker: None,
            word: "mid".to_string(),
            start: 8.0,
            end: 15.0,
            confidence: None,
        };
        let mapped = map_word_time_to_original(
            &mid,
            0.0,
            SegmentTimeDomain::AbsoluteOriginal,
            &timeline,
            0.0,
            20.0,
            Some(1.7),
        )
        .expect("mapped word");
        assert_eq!(mapped.start, 8.0);
        assert!(
            (mapped.end - (8.0 + 1.7)).abs() < 1e-6,
            "end trimmed to the bound, got {}",
            mapped.end
        );
    }

    #[test]
    fn map_word_time_to_original_end_trims_uniform_tiles_on_identity_timeline() {
        // Uniform-tier shape (the no-cross-attention fallback that tiles
        // centers evenly over the segment): a sparse window hands every word
        // ~duration/tokens of width, past the family bound on any identity
        // timeline. Each over-wide tile must end-trim to the bound and keep
        // its own start, so the tiles stay ordered and distinct instead of
        // collapsing onto the band head.
        let timeline = TimelineMap::identity();
        const TILE_SECONDS: f32 = 2.5;
        for index in 0..8 {
            let word = WordTimestamp {
                speaker: None,
                word: format!("word{index}"),
                start: index as f32 * TILE_SECONDS,
                end: (index + 1) as f32 * TILE_SECONDS,
                confidence: None,
            };
            let mapped = map_word_time_to_original(
                &word,
                0.0,
                SegmentTimeDomain::AbsoluteOriginal,
                &timeline,
                0.0,
                20.0,
                Some(1.7),
            )
            .expect("mapped word");
            assert_eq!(mapped.start, index as f32 * TILE_SECONDS);
            assert!(
                (mapped.end - (mapped.start + 1.7)).abs() < 1e-6,
                "tile {} end-trimmed to the bound, got {}",
                index,
                mapped.end
            );
        }
    }

    #[test]
    fn assembler_clamps_assembled_words_via_policy() {
        let timeline = TimelineMap::from_anchors(vec![
            TimelineAnchor {
                processed_seconds: 0.0,
                original_seconds: 0.0,
            },
            TimelineAnchor {
                processed_seconds: 4.9,
                original_seconds: 4.9,
            },
            TimelineAnchor {
                processed_seconds: 5.0,
                original_seconds: 25.0,
            },
            TimelineAnchor {
                processed_seconds: 10.0,
                original_seconds: 30.0,
            },
        ]);
        let mut assembler = TranscriptAssembler::new(timeline, SegmentMergePolicy::default())
            .with_max_word_span_original_seconds(Some(1.7));
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 160_000),
            text: "stretch".to_string(),
            segments: vec![Segment {
                start: 0.0,
                end: 10.0,
                text: "stretch".to_string(),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: vec![WordTimestamp {
                    speaker: None,
                    word: "stretch".to_string(),
                    start: 4.95,
                    end: 6.45,
                    confidence: None,
                }],
            }],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 1);
        let word = &transcription.segments[0].words[0];
        assert!(
            word.end - word.start <= 1.7 + 1e-6,
            "assembled word width {}s must respect the post-map limit",
            word.end - word.start
        );
    }

    #[test]
    fn assembler_keeps_exact_scope_provenance_across_slice_overlap() {
        fn labeled_segment(start: f32, end: f32, text: &str) -> Segment {
            Segment {
                start,
                end,
                text: text.to_string(),
                speaker: Some("SPEAKER_01".to_string()),
                speaker_label: Some("SPEAKER_01".to_string()),
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: Vec::new(),
            }
        }

        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result_with_speaker_scope(
            SliceTranscript {
                diarization: Vec::new(),
                slice: slice(0, 480_000),
                text: "first owner".to_string(),
                segments: vec![labeled_segment(29.6, 29.9, "first owner")],
                time_domain: SegmentTimeDomain::RelativeToSliceContent,
            },
            0,
        );
        assembler.push_slice_result_with_speaker_scope(
            SliceTranscript {
                diarization: Vec::new(),
                slice: slice(472_000, 496_000),
                text: "second owner".to_string(),
                segments: vec![labeled_segment(0.6, 0.9, "second owner")],
                time_domain: SegmentTimeDomain::RelativeToSliceContent,
            },
            1,
        );

        let (transcription, _, scopes) = assembler.into_parts_with_speaker_scopes();
        assert_eq!(transcription.segments.len(), 2);
        assert!((transcription.segments[0].start - 29.6).abs() < 1e-4);
        assert!((transcription.segments[1].start - 30.1).abs() < 1e-4);
        assert_eq!(scopes, vec![Some(0), Some(1)]);
    }

    #[test]
    fn assembler_drops_redundant_overlap() {
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "hello world from openasr".to_string(),
            segments: vec![Segment {
                start: 0.0,
                end: 1.0,
                text: "hello world from openasr".to_string(),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: Vec::new(),
            }],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(15_000, 31_000),
            text: "hello world from openasr".to_string(),
            segments: vec![Segment {
                start: 1.05,
                end: 2.0,
                text: "hello world from openasr".to_string(),
                speaker: None,
                speaker_label: None,
                speaker_person_id: None,
                speaker_snapshot_label: None,
                words: Vec::new(),
            }],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 1);
    }

    #[test]
    fn assembler_keeps_repeated_speech_in_nonoverlapping_slices() {
        let text = "ask not what your country can do for you";
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        for index in 0..3 {
            assembler.push_slice_result(SliceTranscript {
                diarization: Vec::new(),
                slice: slice(index * 16_000, (index + 1) * 16_000),
                text: text.to_string(),
                segments: Vec::new(),
                time_domain: SegmentTimeDomain::RelativeToSliceContent,
            });
        }
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 3);
        assert_eq!(transcription.text.matches(text).count(), 3);
        assert_eq!(stats.duplicate_merge_count, 0);
    }

    #[test]
    fn assembler_keeps_repeated_cues_within_one_slice() {
        let text = "ask not what your country can do for you";
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 48_000),
            text: std::iter::repeat_n(text, 3).collect::<Vec<_>>().join(" "),
            segments: (0..3)
                .map(|index| Segment {
                    start: index as f32,
                    end: (index + 1) as f32,
                    text: text.to_string(),
                    speaker: None,
                    speaker_label: None,
                    speaker_person_id: None,
                    speaker_snapshot_label: None,
                    words: Vec::new(),
                })
                .collect(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 3);
        assert_eq!(transcription.text.matches(text).count(), 3);
        assert_eq!(stats.duplicate_merge_count, 0);
    }

    #[test]
    fn assembler_keeps_adjacent_segments_distinct() {
        // Adjacent, non-overlapping segments are no longer coalesced into a
        // paragraph blob: the post-ASR cue re-segmentation pass owns subtitle
        // granularity. Each segment survives with its own words and timing, and
        // the joined transcript text still reads as one paragraph.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 32_000),
            text: "hello world".to_string(),
            segments: vec![
                Segment {
                    start: 0.0,
                    end: 1.0,
                    text: "hello world".to_string(),
                    speaker: None,
                    speaker_label: None,
                    speaker_person_id: None,
                    speaker_snapshot_label: None,
                    words: vec![
                        WordTimestamp {
                            speaker: None,
                            word: "hello".to_string(),
                            start: 0.1,
                            end: 0.4,
                            confidence: None,
                        },
                        WordTimestamp {
                            speaker: None,
                            word: "world".to_string(),
                            start: 0.5,
                            end: 0.9,
                            confidence: None,
                        },
                    ],
                },
                Segment {
                    start: 1.0,
                    end: 2.0,
                    text: "from openasr".to_string(),
                    speaker: None,
                    speaker_label: None,
                    speaker_person_id: None,
                    speaker_snapshot_label: None,
                    words: vec![
                        WordTimestamp {
                            speaker: None,
                            word: "from".to_string(),
                            start: 1.1,
                            end: 1.4,
                            confidence: None,
                        },
                        WordTimestamp {
                            speaker: None,
                            word: "openasr".to_string(),
                            start: 1.5,
                            end: 1.9,
                            confidence: None,
                        },
                    ],
                },
            ],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(
            transcription.segments.len(),
            2,
            "adjacent segments must stay distinct"
        );
        assert_eq!(transcription.segments[0].text, "hello world");
        assert_eq!(transcription.segments[1].text, "from openasr");
        assert_eq!(transcription.text, "hello world from openasr");
    }

    #[test]
    fn assembler_preserves_slice_boundaries_for_synthesized_slice_segments() {
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "first chunk".to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000, 32_000),
            text: "second chunk".to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[0].start, 0.0);
        assert_eq!(transcription.segments[0].end, 1.0);
        assert_eq!(transcription.segments[1].start, 1.0);
        assert_eq!(transcription.segments[1].end, 2.0);
    }

    fn word(text: &str, start: f32, end: f32) -> WordTimestamp {
        WordTimestamp {
            speaker: None,
            word: text.to_string(),
            start,
            end,
            confidence: None,
        }
    }

    fn word_conf(text: &str, start: f32, end: f32, confidence: f32) -> WordTimestamp {
        WordTimestamp {
            speaker: None,
            word: text.to_string(),
            start,
            end,
            confidence: Some(confidence),
        }
    }

    fn absolute_segment(text: &str, start: f32, end: f32, words: Vec<WordTimestamp>) -> Segment {
        Segment {
            start,
            end,
            text: text.to_string(),
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words,
        }
    }

    /// DecodeInvariant interpolation: Han+trailing punct (「我。」) and ASCII
    /// runs with attached punct, linearly spaced — same grouping as
    /// `seq2seq_word_timestamps_from_generated_tokens`.
    fn interpolated_words(text: &str, start: f32, end: f32) -> Vec<WordTimestamp> {
        let mut tokens = Vec::new();
        let mut current = String::new();
        for ch in text.chars() {
            if ch.is_whitespace() {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
                continue;
            }
            let starts_han = !ch.is_ascii() && !is_seam_punctuation(ch);
            let last_is_han = current
                .chars()
                .next_back()
                .is_some_and(|last| !last.is_ascii() && !is_seam_punctuation(last));
            if (starts_han && !current.is_empty()) || (ch.is_ascii_alphanumeric() && last_is_han) {
                tokens.push(std::mem::take(&mut current));
            }
            current.push(ch);
        }
        if !current.is_empty() {
            tokens.push(current);
        }
        if tokens.is_empty() {
            return Vec::new();
        }
        let step = (end - start).max(1.0e-3) / tokens.len() as f32;
        tokens
            .iter()
            .enumerate()
            .map(|(index, token)| {
                let word_start = start + step * index as f32;
                word(token, word_start, word_start + step)
            })
            .collect()
    }

    #[test]
    fn assembler_time_trims_hallucinated_leading_overlap_word() {
        // Field defect shape: a forced cut at 1.0s widens the overlap so the next
        // slice re-reads the straddling audio. A weak model hallucinates the head
        // of its monolithic segment ("If,") from that already-committed region;
        // its text does not match anything in slice 1, so text-equality dedup is
        // blind to it. The time trim drops it by timestamp and keeps the rest.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "hello world".to_string(),
            segments: vec![absolute_segment(
                "hello world",
                0.1,
                0.9,
                vec![word("hello", 0.1, 0.4), word("world", 0.5, 0.9)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(12_000, 32_000),
            text: "If, mad indeed would".to_string(),
            segments: vec![absolute_segment(
                "If, mad indeed would",
                0.80,
                1.90,
                vec![
                    word("If,", 0.80, 0.95),
                    word("mad", 1.10, 1.30),
                    word("indeed", 1.35, 1.60),
                    word("would", 1.65, 1.90),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "mad indeed would");
        assert_eq!(transcription.segments[1].words.len(), 3);
        assert_eq!(transcription.segments[1].words[0].word, "mad");
        assert!((transcription.segments[1].start - 1.10).abs() < 1e-4);
        assert_eq!(transcription.text, "hello world mad indeed would");
        // The trimmed word is not a dropped segment, so no whole-segment drop.
        assert_eq!(stats.duplicate_merge_count, 0);
    }

    #[test]
    fn assembler_drops_standalone_orphan_inside_committed_span() {
        // The "If," rendered as its own leading cue: the whole segment sits behind
        // the committed frontier and is dropped outright.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "hello world".to_string(),
            segments: vec![absolute_segment(
                "hello world",
                0.1,
                0.9,
                vec![word("hello", 0.1, 0.4), word("world", 0.5, 0.9)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(12_000, 32_000),
            text: "If,".to_string(),
            segments: vec![
                absolute_segment("If,", 0.80, 0.95, vec![word("If,", 0.80, 0.95)]),
                absolute_segment(
                    "mad indeed",
                    1.10,
                    1.60,
                    vec![word("mad", 1.10, 1.30), word("indeed", 1.35, 1.60)],
                ),
            ],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[0].text, "hello world");
        assert_eq!(transcription.segments[1].text, "mad indeed");
        assert_eq!(transcription.text, "hello world mad indeed");
        assert_eq!(stats.duplicate_merge_count, 1);
    }

    /// Constant bed at `bed_db` (16 kHz, alternating +/- amplitude so the
    /// windowed RMS is exact), with voiced `spikes` (start, end, db) carved
    /// into it.
    fn bed_samples_with(
        bed_db: f32,
        spikes: &[(f32, f32, f32)],
        duration_seconds: u32,
    ) -> Vec<f32> {
        let rate = 16_000.0_f32;
        let n = (duration_seconds as usize) * (rate as usize);
        let mut samples = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / rate;
            let level = spikes
                .iter()
                .find(|(start, end, _)| *start <= t && t < *end)
                .map_or(bed_db, |(_, _, level)| *level);
            let amp = 10_f32.powf(level / 20.0);
            samples.push(if i % 2 == 0 { amp } else { -amp });
        }
        samples
    }

    /// Assembler in the seam-hook veto shape: whisper-family 1.5s word-span
    /// cap plus a 26s recording whose voiced content is given by `spikes`.
    fn hook_echo_assembler(spikes: &[(f32, f32, f32)]) -> TranscriptAssembler {
        let samples = bed_samples_with(-57.0, spikes, 26);
        let levels = TimelineAudioLevels::from_samples(&samples, 16_000).unwrap();
        TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
            .with_max_word_span_original_seconds(Some(1.5))
            .with_audio_levels(Some(levels))
    }

    /// Push slice 2 of the seam shape: it opens with a head word (usually a
    /// 'Relax.' echo of the committed tail at 12.70-13.30s, 9.2s behind the
    /// committed tail, so past the re-read rule's gap bound) and continues
    /// with new words.
    fn push_hook_slice2(assembler: &mut TranscriptAssembler, head_word: &str) {
        let text = format!("{head_word} glad you are here");
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(128_000, 400_000),
            text: text.clone(),
            segments: vec![absolute_segment(
                &text,
                13.20,
                20.0,
                vec![
                    word(head_word, 12.70, 13.30),
                    word("glad", 14.5, 14.8),
                    word("you", 14.9, 15.2),
                    word("are", 15.3, 15.5),
                    word("here", 15.7, 16.1),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
    }

    /// Push the seam pair the veto inspects: slice 1 ends on a cap-pinned
    /// 'relax.' (a 1.6s window over a 0.3s real burst at 9.3-9.8s), then
    /// slice 2 in the shape above.
    fn push_hook_seam_pair(assembler: &mut TranscriptAssembler) {
        push_hook_slice1_cap_pinned(assembler);
        push_hook_slice2(assembler, "Relax.");
    }

    /// Slice 1 of the seam shape with a cap-pinned tail 'relax.'.
    fn push_hook_slice1_cap_pinned(assembler: &mut TranscriptAssembler) {
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 160_000),
            text: "please relax.".to_string(),
            segments: vec![absolute_segment(
                "please relax.",
                8.0,
                10.86,
                vec![word("please", 9.0, 9.2), word("relax.", 9.26, 10.86)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
    }

    #[test]
    fn hook_echo_veto_drops_unvoiced_seam_echo() {
        // The echo's window sits at the bed (no spike in 12.7-13.3): the
        // primed decode placed the unit in a gap, so the copy is dropped and
        // the continuation keeps its head.
        let mut assembler = hook_echo_assembler(&[(9.3, 9.8, -30.0)]);
        push_hook_seam_pair(&mut assembler);
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[0].text, "please relax.");
        assert_eq!(transcription.segments[1].text, "glad you are here");
        assert_eq!(transcription.segments[1].words.len(), 4);
        assert_eq!(transcription.segments[1].start, 14.5);
        assert_eq!(stats.duplicate_merge_count, 1);
    }

    #[test]
    fn hook_echo_veto_keeps_voiced_seam_echo() {
        // A sung copy: the echo's window carries an event 27dB above the
        // bed. Whatever the geometric shape, the level call keeps it.
        let mut assembler = hook_echo_assembler(&[(9.3, 9.8, -30.0), (12.7, 13.3, -30.0)]);
        push_hook_seam_pair(&mut assembler);
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "Relax. glad you are here");
        assert_eq!(transcription.segments[1].words.len(), 5);
        assert_eq!(stats.duplicate_merge_count, 0);
    }

    /// Slice 1 of the seam shape with a normally-seated tail 'relax.'
    /// (0.8s window): the cap-pin premise is absent.
    fn push_hook_slice1_plain(assembler: &mut TranscriptAssembler) {
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 160_000),
            text: "please relax.".to_string(),
            segments: vec![absolute_segment(
                "please relax.",
                8.0,
                10.86,
                vec![word("please", 9.0, 9.2), word("relax.", 9.26, 10.06)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
    }

    #[test]
    fn hook_echo_veto_stands_down_without_cap_pinned_tail() {
        // The committed tail is a normally-seated word (0.8s window): the
        // "run still active across the cut" premise is absent, and the echo
        // is a genuine back-to-back copy.
        let mut assembler = hook_echo_assembler(&[(9.3, 9.8, -30.0)]);
        push_hook_slice1_plain(&mut assembler);
        push_hook_slice2(&mut assembler, "Relax.");
        let (transcription, stats) = assembler.into_parts();
        let echo: Vec<_> = transcription
            .segments
            .iter()
            .filter(|segment| segment.text == "Relax. glad you are here")
            .collect();
        assert_eq!(echo.len(), 1);
        assert_eq!(echo[0].words.len(), 5);
        assert_eq!(stats.duplicate_merge_count, 0);
    }

    #[test]
    fn hook_echo_veto_stands_down_on_different_text() {
        // No shared unit between committed tail and head: nothing to echo.
        let mut assembler = hook_echo_assembler(&[(9.3, 9.8, -30.0)]);
        push_hook_slice1_cap_pinned(&mut assembler);
        push_hook_slice2(&mut assembler, "Rock.");
        let (transcription, stats) = assembler.into_parts();
        let echo: Vec<_> = transcription
            .segments
            .iter()
            .filter(|segment| segment.text == "Rock. glad you are here")
            .collect();
        assert_eq!(echo.len(), 1);
        assert_eq!(stats.duplicate_merge_count, 0);
    }

    #[test]
    fn hook_echo_veto_impl_gates_on_enable_flag() {
        // Same seam, driven through the impl directly so the enable gate
        // itself is what flips the behavior, independent of the test
        // environment.
        let mut assembler = hook_echo_assembler(&[(9.3, 9.8, -30.0)]);
        push_hook_slice1_cap_pinned(&mut assembler);
        let words = || {
            vec![
                word("Relax.", 12.70, 13.30),
                word("glad", 14.5, 14.8),
                word("you", 14.9, 15.2),
                word("are", 15.3, 15.5),
                word("here", 15.7, 16.1),
            ]
        };
        let mut current = absolute_segment("Relax. glad you are here", 13.20, 20.0, words());
        let off_dropped = assembler.drop_unverified_hook_echo_impl(&mut current, false);
        assert!(!off_dropped);
        assert_eq!(current.words.len(), 5);
        let mut current = absolute_segment("Relax. glad you are here", 13.20, 20.0, words());
        let on_dropped = assembler.drop_unverified_hook_echo_impl(&mut current, true);
        assert!(on_dropped);
        assert_eq!(current.words.len(), 4);
        assert_eq!(current.text, "glad you are here");
        assert_eq!(current.start, 14.5);
    }

    #[test]
    fn timeline_audio_levels_reports_window_and_bed() {
        let samples = bed_samples_with(-57.0, &[(10.0, 10.3, -30.0)], 26);
        let levels = TimelineAudioLevels::from_samples(&samples, 16_000).unwrap();
        // The strongest window over the spike region lands on the spike.
        let window = levels.max_window_db(9.9, 10.4).unwrap();
        assert!((window - (-30.0)).abs() < 1.0, "window {window}");
        // A region of pure bed reads at the bed.
        let bed_window = levels.max_window_db(3.0, 3.5).unwrap();
        assert!(
            (bed_window - (-57.0)).abs() < 1.0,
            "bed window {bed_window}"
        );
        // The bed percentile sits at the bed even with a spike in the band.
        let bed = levels.bed_db(9.5, 11.0).unwrap();
        assert!((bed - (-57.0)).abs() < 1.0, "bed {bed}");
        // Ranges that mostly miss the recording and bands too small to
        // estimate a bed both answer None.
        assert!(levels.max_window_db(50.0, 51.0).is_none());
        assert!(levels.bed_db(0.0, 0.15).is_none());
        assert!(TimelineAudioLevels::from_samples(&[], 16_000).is_none());
    }

    #[test]
    fn assembler_keeps_straddling_word_with_majority_after_boundary() {
        // A word straddling the 1.0s cut whose midpoint (1.025s) is past the
        // boundary belongs to the new slice and is kept whole.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "hello world".to_string(),
            segments: vec![absolute_segment(
                "hello world",
                0.1,
                0.9,
                vec![word("hello", 0.1, 0.4), word("world", 0.5, 0.9)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(12_000, 32_000),
            text: "straddle tail".to_string(),
            segments: vec![absolute_segment(
                "straddle tail",
                0.85,
                1.60,
                vec![word("straddle", 0.85, 1.20), word("tail", 1.30, 1.60)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "straddle tail");
        assert_eq!(transcription.segments[1].words.len(), 2);
    }

    #[test]
    fn assembler_trims_straddling_word_with_majority_before_boundary() {
        // Same cut, but the leading word's midpoint (0.925s) is before the
        // boundary, so the word belongs to the prior slice and is trimmed.
        // Confidence-less words keep this positional behavior under the
        // content-gated trim (see SEAM_TRIM_HEAD_MIN_CONFIDENCE).
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "hello world".to_string(),
            segments: vec![absolute_segment(
                "hello world",
                0.1,
                0.9,
                vec![word("hello", 0.1, 0.4), word("world", 0.5, 0.9)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(12_000, 32_000),
            text: "straddle tail".to_string(),
            segments: vec![absolute_segment(
                "straddle tail",
                0.75,
                1.60,
                vec![word("straddle", 0.75, 1.10), word("tail", 1.30, 1.60)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "tail");
        assert_eq!(transcription.segments[1].words.len(), 1);
        assert_eq!(transcription.segments[1].words[0].word, "tail");
    }

    #[test]
    fn assembler_keeps_certain_mismatched_straddling_head() {
        // Same geometry, but the straddling head carries certainty: it is a
        // genuine reading that owns audio past the cut, so it survives. The
        // double-claim cost (both slices own [0.75, 0.9] under different
        // tokens) is measured in suite A/Bs via overlaps/MISMATCH, not here.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "hello world".to_string(),
            segments: vec![absolute_segment(
                "hello world",
                0.1,
                0.9,
                vec![word("hello", 0.1, 0.4), word("world", 0.5, 0.9)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(12_000, 32_000),
            text: "straddle tail".to_string(),
            segments: vec![absolute_segment(
                "straddle tail",
                0.75,
                1.60,
                vec![
                    word_conf("straddle", 0.75, 1.10, 0.92),
                    word("tail", 1.30, 1.60),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "straddle tail");
        assert_eq!(transcription.segments[1].words.len(), 2);
        assert_eq!(transcription.segments[1].words[0].word, "straddle");
    }

    #[test]
    fn assembler_drops_weak_mismatched_straddling_head() {
        // Same geometry with a weak head: a mistranscribed straddle or
        // hallucinated head is decoded weakly and goes with the re-reads.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "hello world".to_string(),
            segments: vec![absolute_segment(
                "hello world",
                0.1,
                0.9,
                vec![word("hello", 0.1, 0.4), word("world", 0.5, 0.9)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(12_000, 32_000),
            text: "straddle tail".to_string(),
            segments: vec![absolute_segment(
                "straddle tail",
                0.75,
                1.60,
                vec![
                    word_conf("straddle", 0.75, 1.10, 0.30),
                    word("tail", 1.30, 1.60),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "tail");
        assert_eq!(transcription.segments[1].words.len(), 1);
        assert_eq!(transcription.segments[1].words[0].word, "tail");
    }

    #[test]
    fn units_text_similar_matches_readings_of_same_audio() {
        // True: near-identical mistranscriptions and stem variants.
        for (left, right) in [
            ("hope", "hose"),
            ("miss", "missed"),
            ("relax", "relaxing"),
            ("plane", "crane"),
        ] {
            assert!(
                units_text_similar(left, right),
                "{left:?} vs {right:?} should read as similar"
            );
            assert!(
                units_text_similar(right, left),
                "similarity must be symmetric: {right:?} vs {left:?}"
            );
        }
        // False: identical (same-token rules own it), short function words,
        // numerics, and genuinely different words.
        for (left, right) in [
            ("hose", "hose"),
            ("to", "too"),
            ("a", "i"),
            ("an", "and"),
            ("2012", "2013"),
            ("claire", "yeah"),
            ("my", "again"),
            ("straddle", "world"),
        ] {
            assert!(
                !units_text_similar(left, right),
                "{left:?} vs {right:?} must not read as similar"
            );
            assert!(
                !units_text_similar(right, left),
                "similarity must be symmetric: {right:?} vs {left:?}"
            );
        }
    }

    #[test]
    fn assembler_keeps_genuine_new_head_word_collapsed_onto_seam() {
        // The rye "My" shape at production confidence (0.956): the new
        // slice's first word sits behind the committed boundary only because
        // slice-head timestamping stamped it at window open. Certain, reaching
        // past the boundary, and sharing no content with the committed tail,
        // so the trim must keep it (the old positional rule ate it).
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "green again!".to_string(),
            segments: vec![absolute_segment(
                "green again!",
                0.5,
                0.97,
                vec![word("green", 0.5, 0.8), word("again!", 0.85, 0.97)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(14_000, 30_000),
            text: "My tan".to_string(),
            segments: vec![absolute_segment(
                "My tan",
                0.875,
                1.40,
                vec![word_conf("My", 0.875, 1.10, 0.956), word("tan", 1.15, 1.40)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "My tan");
        assert_eq!(transcription.segments[1].words.len(), 2);
        assert_eq!(transcription.segments[1].words[0].word, "My");
    }

    #[test]
    fn assembler_keeps_similar_pair_on_confidence_tie() {
        // Production `hope?`/`hose` numbers: similar units on seam audio
        // (reach-back, cut-clamped committed copy, restart inside the seam)
        // but a 0.027 confidence gap -- far below the direction margin. The
        // merger declines and both copies survive (status quo ante); this
        // pins the tie behavior the dataset measures.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(1_992_000, 2_010_400),
            text: "Is there a hope?".to_string(),
            segments: vec![absolute_segment(
                "Is there a hope?",
                124.60,
                125.65,
                vec![
                    word_conf("Is", 124.60, 124.90, 0.90),
                    word_conf("there", 124.90, 125.20, 0.90),
                    word_conf("a", 125.17, 125.43, 0.757),
                    word_conf("hope?", 125.33, 125.65, 0.546),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(1_994_400, 2_350_400),
            text: "His air hose broke.".to_string(),
            segments: vec![absolute_segment(
                "His air hose broke.",
                124.65,
                130.00,
                vec![
                    word_conf("His", 124.85, 125.08, 0.90),
                    word_conf("air", 124.98, 125.25, 0.90),
                    word_conf("hose", 125.27, 125.72, 0.519),
                    word_conf("broke.", 125.72, 126.30, 0.923),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        let text: String = transcription
            .segments
            .iter()
            .map(|segment| segment.text.clone())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            text.contains("hope?") && text.contains("hose"),
            "near-tie similar pair must keep both copies, got {text:?}"
        );
    }

    #[test]
    fn assembler_merges_seam_fragment_regardless_of_confidence_tie() {
        // tomoe shape: the cut split "deadline"; A committed "dead-" clamped
        // at the cut (59.0), B re-decoded the whole word starting inside it.
        // The confidences are close (0.62 vs 0.70), so the trust flip would
        // keep both -- but an affix fragment is the same word, not a second
        // reading, so it is dropped.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 59),
            text: "The old dead".to_string(),
            segments: vec![absolute_segment(
                "The old dead",
                57.5,
                59.0,
                vec![
                    word_conf("The", 57.5, 57.8, 0.99),
                    word_conf("old", 57.8, 58.2, 0.95),
                    word_conf("dead-", 58.681, 59.0, 0.62),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 58, 16_000 * 90),
            text: "deadline passed.".to_string(),
            segments: vec![absolute_segment(
                "deadline passed.",
                58.798,
                60.2,
                vec![
                    word_conf("deadline", 58.798, 59.356, 0.70),
                    word_conf("passed.", 59.4, 60.2, 0.97),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        let text: String = transcription
            .segments
            .iter()
            .map(|segment| segment.text.clone())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            text.contains("deadline") && !text.contains("dead-"),
            "affix fragment must be merged into the whole word, got {text:?}"
        );
    }

    #[test]
    fn assembler_merges_same_token_seam_duplicate_toward_head() {
        // thriller-uvr shape: A's "run." is clamped at the cut (39.000) while
        // its segment ends at 39.036; B re-decodes the same word whole at
        // 0.528 vs A's 0.426. The higher-confidence head wins.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 39 + 576),
            text: "Yep left to run.".to_string(),
            segments: vec![absolute_segment(
                "Yep left to run.",
                38.442,
                39.000,
                vec![
                    word_conf("left", 38.442, 38.681, 0.982),
                    word_conf("to", 38.681, 38.841, 0.7),
                    word_conf("run.", 38.841, 39.000, 0.426),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 38, 16_000 * 58),
            text: "run. You".to_string(),
            segments: vec![absolute_segment(
                "run. You",
                39.036,
                42.542,
                vec![
                    word_conf("run.", 39.036, 39.710, 0.528),
                    word_conf("You", 42.240, 42.542, 0.228),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(stats.duplicate_merge_count, 1);
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[0].text, "left to");
        assert_eq!(transcription.segments[0].words.len(), 2);
        assert_eq!(transcription.segments[1].text, "run. You");
        assert_eq!(transcription.segments[1].words[0].confidence, Some(0.528));
    }

    #[test]
    fn assembler_merges_same_token_seam_duplicate_toward_committed() {
        // thriller shape: both copies straddle the 39.000 cut (B starts
        // 38.956), but A is the stronger reading (0.379 vs 0.211), so the B
        // head goes and the surviving text is the A word.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 39),
            text: "Yep left to run.".to_string(),
            segments: vec![absolute_segment(
                "Yep left to run.",
                38.442,
                39.000,
                vec![
                    word_conf("left", 38.442, 38.681, 0.984),
                    word_conf("to", 38.681, 38.761, 0.622),
                    word_conf("run.", 38.761, 39.000, 0.379),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 38, 16_000 * 58),
            text: "run. You".to_string(),
            segments: vec![absolute_segment(
                "run. You",
                39.000,
                42.542,
                vec![
                    word_conf("run.", 38.956, 39.700, 0.211),
                    word_conf("You", 42.240, 42.542, 0.228),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(stats.duplicate_merge_count, 1);
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[0].text, "Yep left to run.");
        assert_eq!(transcription.segments[1].text, "You");
        assert_eq!(transcription.segments[1].words.len(), 1);
        assert_eq!(transcription.segments[1].start, 42.240);
    }

    #[test]
    fn assembler_keeps_same_token_seam_duplicate_on_confidence_tie() {
        // Exact tie has no winner: leave the seam shape alone rather than
        // dropping a copy on an arbitrary ordering.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 39),
            text: "Yep left to run.".to_string(),
            segments: vec![absolute_segment(
                "Yep left to run.",
                38.442,
                39.000,
                vec![
                    word_conf("left", 38.442, 38.681, 0.984),
                    word_conf("to", 38.681, 38.761, 0.622),
                    word_conf("run.", 38.761, 39.000, 0.5),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 38, 16_000 * 58),
            text: "run. You".to_string(),
            segments: vec![absolute_segment(
                "run. You",
                38.956,
                42.542,
                vec![
                    word_conf("run.", 38.956, 39.700, 0.5),
                    word_conf("You", 42.240, 42.542, 0.228),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(stats.duplicate_merge_count, 0);
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "run. You");
    }

    #[test]
    fn assembler_keeps_same_token_seam_duplicate_without_confidence() {
        // Confidence-less families keep the existing positional behavior.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 39),
            text: "Yep left to run.".to_string(),
            segments: vec![absolute_segment(
                "Yep left to run.",
                38.442,
                39.000,
                vec![
                    word("left", 38.442, 38.681),
                    word("to", 38.681, 38.761),
                    word("run.", 38.761, 39.000),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 38, 16_000 * 58),
            text: "run. You".to_string(),
            segments: vec![absolute_segment(
                "run. You",
                38.956,
                42.542,
                vec![word("run.", 38.956, 39.700), word("You", 42.240, 42.542)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(stats.duplicate_merge_count, 0);
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "run. You");
    }

    #[test]
    fn assembler_keeps_genuine_repeat_after_the_seam() {
        // A same-token head that starts well after the cut is new speech, not
        // a re-read: confidence alone must not eat it.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 39),
            text: "Yep left to run.".to_string(),
            segments: vec![absolute_segment(
                "Yep left to run.",
                38.442,
                39.000,
                vec![
                    word_conf("left", 38.442, 38.681, 0.984),
                    word_conf("to", 38.681, 38.761, 0.622),
                    word_conf("run.", 38.761, 39.000, 0.379),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 38, 16_000 * 58),
            text: "run. You".to_string(),
            segments: vec![absolute_segment(
                "run. You",
                39.400,
                42.542,
                vec![
                    word_conf("run.", 39.400, 40.000, 0.9),
                    word_conf("You", 42.240, 42.542, 0.228),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(stats.duplicate_merge_count, 0);
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "run. You");
    }

    #[test]
    fn assembler_merges_similar_pair_toward_certain_head() {
        // Same seam shape with a clear gap: the committed copy is weak, the
        // head certain -- the previous tail word goes, the head stays.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 176_000),
            text: "a red plane".to_string(),
            segments: vec![absolute_segment(
                "a red plane",
                9.00,
                10.90,
                vec![
                    word_conf("a", 9.00, 9.30, 0.95),
                    word_conf("red", 9.40, 9.90, 0.95),
                    word_conf("plane", 10.00, 10.90, 0.30),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(171_200, 200_000),
            text: "crane to fly".to_string(),
            segments: vec![absolute_segment(
                "crane to fly",
                10.70,
                12.50,
                vec![
                    word_conf("crane", 10.70, 11.50, 0.90),
                    word_conf("to", 11.60, 12.00, 0.90),
                    word_conf("fly", 12.10, 12.50, 0.90),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[0].text, "a red");
        assert_eq!(transcription.segments[1].words[0].word, "crane");
    }

    #[test]
    fn assembler_merges_similar_pair_toward_certain_committed() {
        // Mirror image: the committed copy is certain, the head weak -- the
        // head word goes, the committed tail stands.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 176_000),
            text: "a red plane".to_string(),
            segments: vec![absolute_segment(
                "a red plane",
                9.00,
                10.90,
                vec![
                    word_conf("a", 9.00, 9.30, 0.95),
                    word_conf("red", 9.40, 9.90, 0.95),
                    word_conf("plane", 10.00, 10.90, 0.95),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(171_200, 200_000),
            text: "crane to fly".to_string(),
            segments: vec![absolute_segment(
                "crane to fly",
                10.70,
                12.50,
                vec![
                    word_conf("crane", 10.70, 11.50, 0.30),
                    word_conf("to", 11.60, 12.00, 0.90),
                    word_conf("fly", 12.10, 12.50, 0.90),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "to fly");
        assert_eq!(transcription.segments[1].words[0].word, "to");
        assert!(
            transcription.segments[0].text.contains("plane"),
            "certain committed copy must stand, got {:?}",
            transcription.segments[0].text
        );
    }

    #[test]
    fn assembler_drops_weak_new_head_word_collapsed_onto_seam() {
        // Same seam with a weak head: without certainty the collapsed word is
        // indistinguishable from a hallucinated head, so it goes with the
        // re-reads. Recovery through this gate is partial by construction.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "green again!".to_string(),
            segments: vec![absolute_segment(
                "green again!",
                0.5,
                0.97,
                vec![word("green", 0.5, 0.8), word("again!", 0.85, 0.97)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(14_000, 30_000),
            text: "My tan".to_string(),
            segments: vec![absolute_segment(
                "My tan",
                0.875,
                1.40,
                vec![word_conf("My", 0.875, 1.10, 0.30), word("tan", 1.15, 1.40)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "tan");
        assert_eq!(transcription.segments[1].words.len(), 1);
        assert_eq!(transcription.segments[1].words[0].word, "tan");
    }

    #[test]
    fn assembler_still_trims_exact_reread_prefix_on_tail_match() {
        // Same geometry as the "My" test, but the head word re-emits the
        // committed tail verbatim: the tail-content match fires and the
        // re-read prefix is still trimmed.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "green again!".to_string(),
            segments: vec![absolute_segment(
                "green again!",
                0.5,
                0.97,
                vec![word("green", 0.5, 0.8), word("again!", 0.85, 0.97)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(14_000, 30_000),
            text: "again! My tan".to_string(),
            segments: vec![absolute_segment(
                "again! My tan",
                0.875,
                1.40,
                vec![
                    word("again!", 0.875, 1.02),
                    word("My", 1.03, 1.20),
                    word("tan", 1.21, 1.40),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "My tan");
        assert_eq!(transcription.segments[1].words.len(), 2);
        assert_eq!(transcription.segments[1].words[0].word, "My");
    }

    #[test]
    fn assembler_still_trims_punctuation_only_head() {
        // A punctuation-only head carries no content to match: keeps the old
        // drop behavior rather than littering seams with filler.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "green again!".to_string(),
            segments: vec![absolute_segment(
                "green again!",
                0.5,
                0.97,
                vec![word("green", 0.5, 0.8), word("again!", 0.85, 0.97)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(14_000, 30_000),
            text: "... My tan".to_string(),
            segments: vec![absolute_segment(
                "... My tan",
                0.875,
                1.40,
                vec![
                    word("...", 0.875, 0.95),
                    word("My", 1.03, 1.20),
                    word("tan", 1.21, 1.40),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "My tan");
        assert_eq!(transcription.segments[1].words.len(), 2);
    }

    #[test]
    fn assembler_does_not_trim_without_overlap() {
        // Abutting, non-overlapping slices: the second slice's words all sit past
        // the committed frontier, so nothing is trimmed.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "hello world".to_string(),
            segments: vec![absolute_segment(
                "hello world",
                0.1,
                0.9,
                vec![word("hello", 0.1, 0.4), word("world", 0.5, 0.9)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000, 32_000),
            text: "next words here".to_string(),
            segments: vec![absolute_segment(
                "next words here",
                1.20,
                1.90,
                vec![
                    word("next", 1.20, 1.40),
                    word("words", 1.50, 1.70),
                    word("here", 1.75, 1.90),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "next words here");
        assert_eq!(transcription.segments[1].words.len(), 3);
        assert_eq!(stats.duplicate_merge_count, 0);
    }

    #[test]
    fn assembler_refuses_seam_stitch_when_committed_tail_word_is_cap_pinned() {
        // Malfina seam shape: slice 1's band-final word inherits the band
        // tail and is cap-pinned at the family max span, so its stretched
        // window overlaps slice 2's complete re-decode. Treating the pin
        // as a genuine re-read anchor would let the stitch consume slice
        // 2's head and orphan the copy's tail; both copies must survive.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_max_word_span_original_seconds(Some(1.7));
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000),
            text: "hear the dead ne?".to_string(),
            segments: vec![absolute_segment(
                "hear the dead ne?",
                0.1,
                3.4,
                vec![
                    word("hear", 0.1, 0.4),
                    word("the", 0.5, 0.7),
                    word("dead", 0.8, 1.0),
                    word("ne?", 1.7, 3.4),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(48_000, 64_000),
            text: "dead ne? again".to_string(),
            segments: vec![absolute_segment(
                "dead ne? again",
                1.9,
                3.0,
                vec![
                    word("dead", 1.9, 2.1),
                    word("ne?", 2.15, 2.4),
                    word("again", 2.6, 3.0),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[0].text, "hear the dead ne?");
        assert_eq!(transcription.segments[1].text, "dead ne? again");
        assert_eq!(transcription.segments[1].words.len(), 3);
        assert_eq!(transcription.text, "hear the dead ne? dead ne? again");
        assert_eq!(stats.duplicate_merge_count, 0);
    }

    #[test]
    fn assembler_refuses_long_stitch_restarting_past_the_reading() {
        // Warriors 100.90 s seam shape: slice 1 ends "...I need to go. I
        // need to go." (last word ends 2.0 s) but its segment runs to 3.0 s
        // (a dead tail the decode left wordless). Slice 2 opens with two
        // more genuine "I need to go." copies starting at 3.0 s. The texts
        // match over 8 units with a regap (1.0 s) the outer guard allows,
        // but the copy restarts a full second after the previous reading
        // left off -- a later utterance, not a re-read -- so the stitch must
        // refuse and both copies survive.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 48_000),
            text: "But it is actually a war cry. I need to go. I need to go.".to_string(),
            segments: vec![absolute_segment(
                "But it is actually a war cry. I need to go. I need to go.",
                0.5,
                3.0,
                vec![
                    word("But", 0.5, 0.6),
                    word("it", 0.6, 0.7),
                    word("is", 0.7, 0.8),
                    word("actually", 0.8, 0.9),
                    word("a", 0.9, 1.0),
                    word("war", 1.0, 1.1),
                    word("cry.", 1.1, 1.2),
                    word("I", 1.2, 1.3),
                    word("need", 1.3, 1.4),
                    word("to", 1.4, 1.5),
                    word("go.", 1.5, 1.6),
                    word("I", 1.6, 1.7),
                    word("need", 1.7, 1.8),
                    word("to", 1.8, 1.9),
                    word("go.", 1.9, 2.0),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(32_000, 80_000),
            text: "I need to go. I need to go. I am kind of.".to_string(),
            segments: vec![absolute_segment(
                "I need to go. I need to go. I am kind of.",
                3.0,
                5.0,
                vec![
                    word("I", 3.0, 3.2),
                    word("need", 3.25, 3.45),
                    word("to", 3.5, 3.7),
                    word("go.", 3.75, 4.0),
                    word("I", 4.1, 4.3),
                    word("need", 4.35, 4.5),
                    word("to", 4.55, 4.7),
                    word("go.", 4.75, 4.9),
                    word("I", 4.95, 5.0),
                    word("am", 5.0, 5.05),
                    word("kind", 5.05, 5.1),
                    word("of.", 5.1, 5.15),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(
            transcription.segments[0].text,
            "But it is actually a war cry. I need to go. I need to go."
        );
        assert_eq!(
            transcription.segments[1].text,
            "I need to go. I need to go. I am kind of."
        );
        assert_eq!(transcription.segments[1].words.len(), 12);
        assert_eq!(stats.duplicate_merge_count, 0);
    }

    #[test]
    fn assembler_still_stitches_long_reread_restarting_at_the_reading() {
        // Positive control for the restart bound above: the same 8-unit
        // overlap, but the current copy restarts where the previous reading
        // left off (a true slice-boundary re-read inside the inter-slice
        // overlap). The stitch consumes the re-read copy.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 48_000),
            text: "I need to go. I need to go.".to_string(),
            segments: vec![absolute_segment(
                "I need to go. I need to go.",
                0.5,
                3.0,
                vec![
                    word("I", 0.5, 0.7),
                    word("need", 0.75, 0.95),
                    word("to", 1.0, 1.15),
                    word("go.", 1.2, 1.4),
                    word("I", 1.45, 1.6),
                    word("need", 1.65, 1.8),
                    word("to", 1.85, 1.95),
                    word("go.", 2.0, 2.2),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(32_000, 80_000),
            text: "I need to go. I need to go. I am kind of.".to_string(),
            segments: vec![absolute_segment(
                "I need to go. I need to go. I am kind of.",
                2.0,
                5.0,
                vec![
                    word("I", 2.1, 2.3),
                    word("need", 2.35, 2.5),
                    word("to", 2.55, 2.7),
                    word("go.", 2.75, 2.9),
                    word("I", 2.95, 3.1),
                    word("need", 3.15, 3.3),
                    word("to", 3.35, 3.5),
                    word("go.", 3.55, 3.7),
                    word("I", 3.9, 4.0),
                    word("am", 4.0, 4.1),
                    word("kind", 4.1, 4.2),
                    word("of.", 4.2, 4.3),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(
            transcription.segments[1].text, "I am kind of.",
            "the re-read copies are consumed, the continuation survives"
        );
        assert_eq!(stats.duplicate_merge_count, 1);
    }

    #[test]
    fn assembler_does_not_commit_through_a_cap_pinned_tail_word() {
        // The refill shape: slice 1's last placed word is the band-final
        // word, inherited the band tail and got cap-pinned (1.7s). The
        // assembler must not bank that stretched window as committed
        // territory: using it as the trim boundary eats the midpoint of
        // the refill slice's first words, since they genuinely begin
        // inside the stretched window.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_max_word_span_original_seconds(Some(1.7));
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 54_400),
            text: "hear the dead ne?".to_string(),
            segments: vec![absolute_segment(
                "hear the dead ne?",
                0.1,
                3.4,
                vec![
                    word("hear", 0.1, 0.4),
                    word("the", 0.5, 0.7),
                    word("dead", 0.8, 1.0),
                    word("ne?", 1.7, 3.4),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(28_800, 46_400),
            text: "No you dead ne?".to_string(),
            segments: vec![absolute_segment(
                "No you dead ne?",
                1.71,
                2.9,
                vec![
                    word("No", 1.71, 1.95),
                    word("you", 2.0, 2.3),
                    word("dead", 2.35, 2.6),
                    word("ne?", 2.65, 2.9),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[1].text, "No you dead ne?");
        assert_eq!(transcription.segments[1].words.len(), 4);
    }

    #[test]
    fn assembler_maps_packed_slice_segments_back_to_original_timeline() {
        let timeline = TimelineMap::from_anchors(vec![
            TimelineAnchor {
                processed_seconds: 0.0,
                original_seconds: 0.0,
            },
            TimelineAnchor {
                processed_seconds: 1.0,
                original_seconds: 1.0,
            },
            TimelineAnchor {
                processed_seconds: 1.2,
                original_seconds: 12.0,
            },
            TimelineAnchor {
                processed_seconds: 2.2,
                original_seconds: 13.0,
            },
        ]);
        let mut assembler = TranscriptAssembler::new(timeline, SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: AudioSlice {
                index: 0,
                kind: AudioSliceKind::Energy,
                start_sample: 0,
                end_sample: 35_200,
                content_start_sample: 0,
                content_end_sample: 35_200,
            },
            text: "first second".to_string(),
            segments: vec![
                Segment {
                    start: 0.1,
                    end: 0.9,
                    text: "first".to_string(),
                    speaker: None,
                    speaker_label: None,
                    speaker_person_id: None,
                    speaker_snapshot_label: None,
                    words: Vec::new(),
                },
                Segment {
                    start: 1.3,
                    end: 2.0,
                    text: "second".to_string(),
                    speaker: None,
                    speaker_label: None,
                    speaker_person_id: None,
                    speaker_snapshot_label: None,
                    words: Vec::new(),
                },
            ],
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert!(transcription.segments[0].end <= 1.0);
        assert!(transcription.segments[1].start >= 12.0);
        assert!(transcription.segments[1].end <= 13.0);
    }

    fn energy_slice(index: usize, start: usize, end: usize) -> AudioSlice {
        AudioSlice {
            index,
            kind: AudioSliceKind::Energy,
            start_sample: start,
            end_sample: end,
            content_start_sample: start,
            content_end_sample: end,
        }
    }

    fn assemble_three_wordless(slices: [&str; 3]) -> String {
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        let bounds = [
            (0, 16_000 * 25 + 8_000),
            (16_000 * 25, 16_000 * 50 + 8_000),
            (16_000 * 50, 16_000 * 69 + 9_600),
        ];
        for (index, (text, (start, end))) in slices.iter().zip(bounds).enumerate() {
            assembler.push_slice_result(SliceTranscript {
                diarization: Vec::new(),
                slice: energy_slice(index, start, end),
                text: (*text).to_string(),
                segments: Vec::new(),
                time_domain: SegmentTimeDomain::RelativeToSliceContent,
            });
        }
        assembler.into_transcription().text
    }

    fn assemble_wordless_overlap(previous: &str, current: &str) -> Transcription {
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 0, 16_000 * 25 + 8_000),
            text: previous.to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 25, 16_000 * 50 + 8_000),
            text: current.to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        assembler.into_transcription()
    }

    #[test]
    fn assembler_stitches_qwen_e2e_abutting_wordless_slice_segments() {
        let previous = "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country. 今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的川菜馆吃饭。听说那里的麻婆豆腐特别正宗。周末的时候，我。";
        let current = "的时候，我通常会读书或者看一部电影，放松一下。今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的川菜馆吃饭。听说那里的麻婆豆腐特别正宗。吃饭。听说那里的麻婆豆腐特别正宗。周末的时候，我通常会读书或者看一部电影，放松一下。And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";
        let (transcription, stats) = {
            let mut assembler =
                TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
            assembler.push_slice_result(SliceTranscript {
                diarization: Vec::new(),
                slice: energy_slice(0, 0, 16_000 * 25 + 8_000),
                text: previous.to_string(),
                segments: Vec::new(),
                time_domain: SegmentTimeDomain::RelativeToSliceContent,
            });
            assembler.push_slice_result(SliceTranscript {
                diarization: Vec::new(),
                slice: energy_slice(1, 16_000 * 25, 16_000 * 69 + 9_600),
                text: current.to_string(),
                segments: Vec::new(),
                time_domain: SegmentTimeDomain::RelativeToSliceContent,
            });
            assembler.into_parts()
        };
        assert!(
            stats.duplicate_merge_count >= 1,
            "abutting 的时候我 (n=4) must stitch, got {stats:?} text={:?}",
            transcription.text
        );
        assert!(
            transcription.segments[0].text.ends_with("周末的时候，我"),
            "previous must keep its own window text, got {:#?}",
            transcription.segments[0]
        );
        assert!(
            !transcription.segments[0].text.contains("通常会"),
            "current body must not move onto previous, got {:#?}",
            transcription.segments[0]
        );
        assert!(
            transcription.segments[1].text.starts_with("通常会"),
            "remainder must start after the overlap units, got {:#?}",
            transcription.segments[1]
        );
        assert!(
            !transcription.segments[1].text.starts_with("的时候"),
            "re-read prefix must not survive on the later slice, got {:#?}",
            transcription.segments
        );
        assert!(
            (transcription.segments[0].end - 25.5).abs() < 1e-3,
            "previous.end must stay on the first slice window, got {:#?}",
            transcription.segments
        );
        assert!(
            (transcription.segments[1].start - 25.0).abs() < 1e-3,
            "remainder must keep the later slice window, got {:#?}",
            transcription.segments
        );
    }

    #[test]
    fn stitched_estimates_fill_the_original_windows_without_retiming_native_words() {
        let previous = "周末的时候，我。";
        let current = "的时候，我通常会读书。";
        for approximate in [false, true] {
            let mut assembler =
                TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                    .with_approximate_word_timestamps(approximate);
            assembler.push_slice_result(SliceTranscript {
                diarization: Vec::new(),
                slice: energy_slice(0, 0, 16_000 * 25 + 8_000),
                text: previous.into(),
                segments: vec![absolute_segment(
                    previous,
                    0.0,
                    25.5,
                    interpolated_words(previous, 0.0, 25.5),
                )],
                time_domain: SegmentTimeDomain::RelativeToSliceContent,
            });
            let original_words = interpolated_words(current, 0.0, 20.0);
            assembler.push_slice_result(SliceTranscript {
                diarization: Vec::new(),
                slice: energy_slice(1, 16_000 * 25, 16_000 * 45),
                text: current.into(),
                segments: vec![absolute_segment(current, 0.0, 20.0, original_words.clone())],
                time_domain: SegmentTimeDomain::RelativeToSliceContent,
            });
            let out = assembler.into_transcription();
            assert_eq!(out.segments.len(), 2);
            let left = &out.segments[0];
            let right = &out.segments[1];
            assert_eq!(left.end, 25.5);
            assert_eq!(right.start, 25.0);
            assert_eq!(right.end, 45.0);
            assert_eq!(right.text, "通常会读书。");
            if approximate {
                assert_eq!(left.words.last().unwrap().end, left.end);
                assert_eq!(right.words.first().unwrap().start, left.end);
                assert_eq!(right.words.last().unwrap().end, right.end);
                assert_eq!(
                    left.words
                        .iter()
                        .map(|word| word.word.as_str())
                        .collect::<String>(),
                    left.text
                );
                assert!(right.words.iter().all(|word| word.confidence.is_none()));
                // A later stitch must not rewind a start already repaired at
                // the preceding seam, even when the original windows overlap.
                let mut next = absolute_segment("会读书。然后散步。", 44.5, 60.0, Vec::new());
                let mut resumed = TranscriptAssembler::new(
                    TimelineMap::identity(),
                    SegmentMergePolicy::default(),
                )
                .with_approximate_word_timestamps(true);
                resumed.segments = out.segments.clone();
                assert!(resumed.try_stitch_seam_overlap(&mut next, true));
                assert_eq!(resumed.segments[1].words[0].start, 25.5);
            } else {
                let native_first = original_words
                    .iter()
                    .find(|word| word.word == "通")
                    .unwrap();
                assert_eq!(
                    right.words.first().unwrap().start,
                    25.0 + native_first.start
                );
            }
        }
    }

    #[test]
    fn assembler_stitches_decode_invariant_worded_qwen_slice_seam() {
        // Production CLI path: DecodeInvariant words are forced on for cue
        // splitting, so qwen emits one slice-spanning segment with interpolated
        // timestamps. Midpoint trim would eat "的时候" and skip stitch.
        let previous = "And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country. 今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的川菜馆吃饭。听说那里的麻婆豆腐特别正宗。周末的时候，我。";
        let current = "的时候，我通常会读书或者看一部电影，放松一下。今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的川菜馆吃饭。听说那里的麻婆豆腐特别正宗。吃饭。听说那里的麻婆豆腐特别正宗。周末的时候，我通常会读书或者看一部电影，放松一下。And so my fellow Americans, ask not what your country can do for you, ask what you can do for your country.";
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 0, 16_000 * 25 + 8_000),
            text: previous.to_string(),
            segments: vec![absolute_segment(
                previous,
                0.0,
                25.5,
                interpolated_words(previous, 0.0, 25.5),
            )],
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 25, 16_000 * 69 + 9_600),
            text: current.to_string(),
            segments: vec![absolute_segment(
                current,
                0.0,
                44.1,
                interpolated_words(current, 0.0, 44.1),
            )],
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let (transcription, stats) = assembler.into_parts();
        assert!(
            stats.duplicate_merge_count >= 1,
            "worded DecodeInvariant seam must stitch, got {stats:?} text={:?}",
            transcription.text
        );
        assert!(
            transcription.segments[0].text.ends_with("周末的时候，我"),
            "previous must keep its own window text, got {:#?}",
            transcription.segments[0]
        );
        assert!(
            !transcription.segments[0].text.contains("通常会"),
            "current body must not move onto previous, got {:#?}",
            transcription.segments[0]
        );
        assert!(
            transcription.segments.len() >= 2,
            "remainder must stay after the overlap units, got {:#?}",
            transcription.segments
        );
        assert!(
            transcription.segments[1].text.starts_with("通常会"),
            "remainder must start after the overlap units, got {:#?}",
            transcription.segments[1]
        );
        assert!(
            (transcription.segments[0].end - 25.5).abs() < 1e-3,
            "previous.end must stay on the first slice window, got {:#?}",
            transcription.segments
        );
        assert!(
            (transcription.segments[1].start - 25.0).abs() < 1e-3,
            "remainder must keep the later slice window, got {:#?}",
            transcription.segments
        );
    }

    #[test]
    fn assembler_keeps_repeated_phrase_far_from_seam_with_acoustic_words() {
        // Whisper (acoustic word timestamps) on a music clip: the previous slice
        // ends with "She came from Planet Claire" at 233-236s absolute, and the
        // next slice legitimately re-sings the same phrase 9s later at 245-249s
        // absolute. The texts share a suffix/prefix seam, but the matched
        // word-instances sit ~9s apart in the original audio -- far outside the
        // ~0.5s slice overlap. The seam-stitch must NOT consume the phrase
        // out of both segments. This is the false-negative the regap guard
        // exists to prevent; the worded Decode Invariant family
        // (approximate_word_timestamps=true) is exempt because its tile times
        // make the regap meaningless.
        //
        // Whisper word times are slice-relative, so both segments use
        // RelativeToSliceContent; the slice offsets land prev's clause at
        // 212.5-239.0s and curr's at 238.5-265.0s in the original axis (the
        // 0.5s abut matches the default slice overlap).
        let prev_text = "Some say she's from Mars She came from Planet Claire";
        let cur_text = "She came from Planet Claire all the trees are red";
        // slice 1 covers 212..239 original; slice 2 covers 238.5..265 original.
        // Both use content==slice so `RelativeToSliceContent` places them at the
        // right spot on the original timeline via content_offset.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 16_000 * 212, 16_000 * 239),
            text: prev_text.to_string(),
            segments: vec![absolute_segment(
                prev_text,
                0.0,
                27.0,
                vec![
                    word("Some", 0.5, 0.9),
                    word("say", 0.9, 1.2),
                    word("she's", 1.2, 1.7),
                    word("from", 1.7, 2.0),
                    word("Mars", 2.0, 2.8),
                    word("She", 20.5, 20.9),
                    word("came", 20.9, 21.3),
                    word("from", 21.3, 21.7),
                    word("Planet", 21.7, 22.4),
                    word("Claire", 22.4, 24.1),
                ],
            )],
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 238 + 8_000, 16_000 * 265),
            text: cur_text.to_string(),
            segments: vec![absolute_segment(
                cur_text,
                0.0,
                27.0,
                vec![
                    word("She", 2.0, 2.4),
                    word("came", 2.4, 2.8),
                    word("from", 2.8, 3.2),
                    word("Planet", 3.2, 3.9),
                    word("Claire", 3.9, 5.6),
                    word("all", 6.5, 6.8),
                    word("the", 6.8, 7.1),
                    word("trees", 7.1, 7.6),
                    word("are", 7.6, 7.9),
                    word("red", 7.9, 8.5),
                ],
            )],
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(
            transcription
                .text
                .matches("She came from Planet Claire")
                .count(),
            2,
            "a repeated phrase 8s apart must survive both segments, got {:?}",
            transcription.text
        );
        assert_eq!(
            transcription.segments.len(),
            2,
            "the second verse must not be dropped as a seam, got {:#?}",
            transcription.segments
        );
    }

    #[test]
    fn assembler_keeps_overlap_words_when_seam_phrase_is_previous_tail() {
        // Whisper (acoustic) genuine re-read at the 292.0s slice cut: the same
        // "There we go" audio (290.4-292.0) sits in the inter-slice overlap, so
        // BOTH slices read it and each emits it. In the previous slice it is the
        // segment TAIL ("...wee bit. There we go."); in the next it is the
        // segment HEAD ("There we go. All right."). The current slice's copy
        // BEGINS inside the overlap, before previous.end (292.0), so it is a
        // true re-read: the stitch dedupes to one phrase. The deduped phrase's
        // word windows must survive on the earlier (committed) segment, not be
        // orphaned from both sides.
        let prev_text = "wee bit. There we go.";
        let cur_text = "There we go. All right.";
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 16_000 * 265, 16_000 * 292),
            text: prev_text.to_string(),
            segments: vec![absolute_segment(
                prev_text,
                265.0,
                292.0,
                vec![
                    word("wee", 268.0, 269.0),
                    word("bit.", 289.6, 290.2),
                    word("There", 290.40, 291.10),
                    word("we", 291.10, 291.55),
                    word("go.", 291.55, 292.00),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 291, 16_000 * 319),
            text: cur_text.to_string(),
            segments: vec![absolute_segment(
                cur_text,
                291.5,
                318.5,
                vec![
                    word("There", 291.55, 291.65),
                    word("we", 291.65, 291.90),
                    word("go.", 291.90, 292.00),
                    word("All", 294.03, 294.98),
                    word("right.", 294.78, 296.48),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();

        // The seam must have deduped (one "There we go.", remainder after it).
        assert_eq!(
            transcription.text.matches("There we go").count(),
            1,
            "a seam re-read must collapse to one phrase, got {:?}",
            transcription.text
        );

        // The phrase's words must survive in the word timeline exactly once:
        // on the earlier (committed) segment, not orphaned from both.
        let prev_words: Vec<String> = transcription.segments[0]
            .words
            .iter()
            .map(|w| w.word.trim().to_string())
            .collect();
        assert!(
            prev_words.iter().any(|w| w.eq_ignore_ascii_case("There")),
            "previous tail 'There' lost its word window (orphaned phrase), got {prev_words:?}"
        );
        assert!(
            prev_words.iter().any(|w| w.eq_ignore_ascii_case("go.")),
            "previous tail 'go.' lost its word window (orphaned phrase), got {prev_words:?}"
        );
        let cur_words: Vec<String> = transcription.segments[1]
            .words
            .iter()
            .map(|w| w.word.trim().to_string())
            .collect();
        assert!(
            !cur_words.iter().any(|w| w.eq_ignore_ascii_case("There")),
            "current seam copy must not double the phrase, got {cur_words:?}"
        );
        assert!(
            cur_words.iter().any(|w| w.eq_ignore_ascii_case("All")),
            "the post-seam remainder must survive, got {cur_words:?}"
        );
        // The deduped tail ends exactly at the cut and the current side's
        // echo stops with it: a compressed re-read of committed audio. The
        // echo must not re-home the phrase's windows, so the previous
        // segment keeps its own native placement.
        let there = transcription.segments[0]
            .words
            .iter()
            .find(|w| w.word == "There")
            .unwrap();
        assert_eq!((there.start, there.end), (290.40, 291.10));
    }

    #[test]
    fn assembler_rehomes_seam_continuation_onto_the_new_slices_words() {
        // The continuation shape: the previous slice ran out of audio before
        // its text did, so its tail phrase is a text-only continuation
        // clamped at the cut ("mounted." pinned to the slice end over
        // silence). The next slice re-decoded the same phrase with its own
        // audio in view, and EACH copy begins where the previous read left
        // off -- contiguous with it, and never past the word that follows.
        // The stitch must dedupe to the previous segment AND re-home the
        // phrase's word windows onto the new slice's reads: the words, text,
        // and counts stay exactly as stitched; only the timing moves to the
        // reading that heard the speech.
        let prev_text = "And then they mounted.";
        let cur_text = "They mounted on the driveway.";
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 16_000 * 75, 16_000 * 100),
            text: prev_text.to_string(),
            segments: vec![absolute_segment(
                prev_text,
                75.0,
                100.0,
                vec![
                    word("And", 97.6, 98.0),
                    word("then", 97.9, 98.3),
                    word("they", 99.0, 99.4),
                    word("mounted.", 99.5, 100.0),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 99 + 8_000, 16_000 * 126),
            text: cur_text.to_string(),
            segments: vec![absolute_segment(
                cur_text,
                99.5,
                126.0,
                vec![
                    word("They", 99.55, 100.35),
                    word("mounted", 100.1, 100.7),
                    word("on", 100.6, 101.0),
                    word("the", 100.9, 101.3),
                    word("driveway.", 101.2, 101.9),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();

        assert_eq!(transcription.segments.len(), 2);
        let prev = &transcription.segments[0];
        // The deduped phrase must stay whole on the earlier segment, by
        // name, with the new slice's windows in place of the pinned ones.
        assert_eq!(
            prev.words
                .iter()
                .map(|w| w.word.as_str())
                .collect::<Vec<_>>(),
            vec!["And", "then", "they", "mounted."],
            "the deduped phrase must stay whole on the earlier segment, got {prev:?}"
        );
        let by_word = |name: &str| prev.words.iter().find(|w| w.word.as_str() == name).unwrap();
        assert_eq!(
            (by_word("they").start, by_word("they").end),
            (99.55, 100.35)
        );
        assert_eq!(
            (by_word("mounted.").start, by_word("mounted.").end),
            (100.1, 100.7)
        );
        // The remainder must resume after the re-read, its windows untouched.
        let cur = &transcription.segments[1];
        assert_eq!(cur.words[0].word, "on");
        assert_eq!((cur.words[0].start, cur.words[0].end), (100.6, 101.0));
    }

    #[test]
    fn assembler_keeps_native_windows_when_the_seam_phrase_is_repeated_after_the_cut() {
        // The rye shape: the committed phrase FINISHED before the cut
        // ("And then they mounted"), the speaker paused, and the new slice
        // carries the phrase AGAIN ("They mounted on the driveway."). The
        // seam dedupe is textually correct -- one copy of the words -- but
        // the current side's copies sit behind the SECOND utterance: the
        // first one begins 0.5s past the word that follows it in the
        // stream, and the second one restarts 1.2s after the committed
        // reading ended. Neither is a continuation of the committed audio,
        // so both words keep their native windows and the phrase stays
        // anchored to its first occurrence.
        let prev_text = "And then they mounted.";
        let cur_text = "They mounted on the driveway.";
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 16_000 * 75, 16_000 * 100),
            text: prev_text.to_string(),
            segments: vec![absolute_segment(
                prev_text,
                75.0,
                100.0,
                vec![
                    word("And", 97.6, 98.0),
                    word("then", 97.9, 98.3),
                    word("they", 99.23, 99.69),
                    word("mounted.", 99.49, 100.0),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 99 + 8_000, 16_000 * 126),
            text: cur_text.to_string(),
            segments: vec![absolute_segment(
                cur_text,
                99.5,
                126.0,
                vec![
                    word("They", 100.0, 101.39),
                    word("mounted", 101.19, 101.68),
                    word("on", 101.48, 101.88),
                    word("the", 101.7, 102.0),
                    word("driveway.", 102.0, 102.6),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();

        assert_eq!(transcription.segments.len(), 2);
        let prev = &transcription.segments[0];
        assert_eq!(
            prev.words
                .iter()
                .map(|w| w.word.as_str())
                .collect::<Vec<_>>(),
            vec!["And", "then", "they", "mounted."],
            "the deduped phrase must stay whole on the earlier segment, got {prev:?}"
        );
        let by_word = |name: &str| prev.words.iter().find(|w| w.word.as_str() == name).unwrap();
        assert_eq!((by_word("they").start, by_word("they").end), (99.23, 99.69));
        assert_eq!(
            (by_word("mounted.").start, by_word("mounted.").end),
            (99.49, 100.0)
        );
        // The second utterance's words are consumed by the dedupe; the
        // segment resumes at the first word the seam did not match.
        let cur = &transcription.segments[1];
        assert_eq!(cur.words[0].word, "on");
        assert_eq!((cur.words[0].start, cur.words[0].end), (101.48, 101.88));
    }

    #[test]
    fn assembler_keeps_native_windows_when_the_reread_starts_before_the_cut() {
        // The nimi shape: the previous slice's tail completes at the cut
        // ("but." clamped at the segment end, native and tight). The next
        // slice re-reads the committed phrase as its head and its copies
        // start INSIDE the previous side's own windows (where that committed
        // audio does), stretched out over the following gap: only their tails
        // run past the cut. That is an echo of committed speech, not a
        // reading the previous slice lacked, so the dedupe must keep the
        // previous side's native windows.
        let prev_text = "we saw the then but.";
        let cur_text = "Then but sure enough they did.";
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 16_000 * 75, 16_000 * 100),
            text: prev_text.to_string(),
            segments: vec![absolute_segment(
                prev_text,
                75.0,
                100.0,
                vec![
                    word("we", 97.0, 97.3),
                    word("saw", 97.2, 97.5),
                    word("the", 97.6, 97.9),
                    word("then", 98.8, 99.6),
                    word("but.", 99.5, 100.0),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 99 + 8_000, 16_000 * 126),
            text: cur_text.to_string(),
            segments: vec![absolute_segment(
                cur_text,
                99.5,
                126.0,
                vec![
                    word("Then", 99.55, 100.9),
                    word("but", 99.65, 101.5),
                    word("sure", 101.8, 102.1),
                    word("enough", 102.1, 102.6),
                    word("they", 102.6, 103.0),
                    word("did.", 103.0, 103.5),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();

        assert_eq!(transcription.segments.len(), 2);
        let prev = &transcription.segments[0];
        let by_word = |name: &str| prev.words.iter().find(|w| w.word.as_str() == name).unwrap();
        // The stitched phrase must survive on the earlier segment with its
        // NATIVE windows, not the re-read's stretched ones.
        assert_eq!((by_word("then").start, by_word("then").end), (98.8, 99.6));
        assert_eq!((by_word("but.").start, by_word("but.").end), (99.5, 100.0));
        // The remainder must resume after the re-read.
        let cur = &transcription.segments[1];
        assert_eq!(cur.words[0].word, "sure");
    }

    #[test]
    fn assembler_keeps_distinct_repeated_phrase_at_the_cut() {
        // Whisper (acoustic) on bonnie's real 292.0s cut: "there we go" is said
        // TWICE, with a silent gap across the cut -- utterance 1 in the previous
        // slice's tail (ending at 292.0), then silence, then utterance 2 in the
        // next slice's HEAD (292.44-294.23, fully AFTER previous.end). This is a
        // legitimate echo, not a slice-overlap re-read: the current slice's copy
        // is NEW audio the previous slice never transcribed. The regap between
        // the two word-instances is only ~0.5s (inside the 2s regap guard), so
        // the old path stitched it and DROPPED utterance 2. The reread
        // past-previous-end guard must refuse the stitch, so both "There we go"
        // survive, each timed.
        let prev_text = "wee bit. There we go.";
        let cur_text = "There we go. All right.";
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 16_000 * 265, 16_000 * 292),
            text: prev_text.to_string(),
            segments: vec![absolute_segment(
                prev_text,
                265.0,
                292.0,
                vec![
                    word("wee", 268.0, 269.0),
                    word("bit.", 290.0, 290.6),
                    word("There", 290.40, 291.30),
                    word("we", 291.30, 291.70),
                    word("go.", 291.70, 292.00),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 291, 16_000 * 319),
            text: cur_text.to_string(),
            segments: vec![absolute_segment(
                cur_text,
                291.5,
                318.5,
                vec![
                    word("There", 292.44, 292.74),
                    word("we", 292.54, 293.32),
                    word("go.", 293.12, 293.60),
                    word("All", 294.03, 294.98),
                    word("right.", 294.78, 296.48),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();

        // Both utterances must survive (the echo must not be collapsed to one).
        assert_eq!(
            transcription.text.matches("There we go").count(),
            2,
            "a repeated phrase said twice across the cut must not be deduped, got {:?}",
            transcription.text
        );

        // The second utterance's words must survive on the later segment.
        let cur_words: Vec<String> = transcription
            .segments
            .last()
            .map(|segment| {
                segment
                    .words
                    .iter()
                    .map(|w| w.word.trim().to_string())
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        assert!(
            cur_words.iter().any(|w| w.eq_ignore_ascii_case("There")),
            "the SECOND 'there we go' lost its word window, got {cur_words:?}"
        );
        assert!(
            cur_words.iter().any(|w| w.eq_ignore_ascii_case("All")),
            "the post-echo continuation must survive, got {cur_words:?}"
        );
    }

    #[test]
    fn assembler_stitches_single_acoustic_word_straddling_the_cut() {
        // The ducks shape: the cut lands mid-("too") at 72.55s. The earlier
        // copy is clamped at the boundary, the later slice re-decodes the
        // same word 0.08s past it. The transcript must carry exactly one
        // "too", the re-homed text must take the current slice's seam punct
        // (no "too,."), and the later segment must resume at "man."
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 72 + 8_800),
            text: "that's my philosophy too.".to_string(),
            segments: vec![absolute_segment(
                "that's my philosophy too.",
                70.0,
                72.55,
                vec![
                    word("that's", 70.5, 70.9),
                    word("my", 71.0, 71.3),
                    word("philosophy", 71.4, 72.1),
                    word("too.", 72.26, 72.55),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 72 + 8_800, 16_000 * 75),
            text: "too, man. would i like to".to_string(),
            segments: vec![absolute_segment(
                "too, man. would i like to",
                72.55,
                75.0,
                vec![
                    word("too,", 72.63, 73.30),
                    word("man.", 73.30, 73.60),
                    word("would", 73.80, 74.20),
                    word("i", 74.30, 74.50),
                    word("like", 74.55, 74.90),
                    word("to", 74.95, 75.00),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            transcription.text,
            "that's my philosophy too, man. would i like to"
        );
        assert_eq!(transcription.segments.len(), 2);
        let too_words = transcription
            .segments
            .iter()
            .flat_map(|segment| segment.words.iter())
            .filter(|w| w.word.trim_matches(['.', ',']).eq_ignore_ascii_case("too"))
            .count();
        assert_eq!(
            too_words, 1,
            "the straddling word must survive exactly once, got {:#?}",
            transcription
        );
        assert_eq!(transcription.segments[1].words[0].word, "man.");
        assert_eq!(stats.duplicate_merge_count, 1);
        // The straddling word's pre-cut half sat on the pinned previous
        // window; the post-cut reading owns the whole word, so the deduped
        // copy is re-homed onto those windows.
        let too = transcription.segments[0]
            .words
            .iter()
            .find(|w| w.word.trim_matches(['.', ',']) == "too")
            .unwrap();
        assert_eq!((too.start, too.end), (72.63, 73.30));
    }

    #[test]
    fn vy_out_straddle_repro() {
        // Byte-exact vy/whisper-large-v3-turbo segments 6/7 around the
        // 504.0s cut: "out." clamped at the previous end (504.0), "out,"
        // restarting 34ms past it on the next slice.
        let previous_text = "a really tough day today and I want you guys to know that I got a lot of things done. I got so much done today in like the span of like... not even... it wasn't even that busy and then towards the end it got busy and I got so much done and like the feeling of being able to be like, \"Oh, it's almost three o'clock. I can go play video games with the hotties.\" I was so relieved. You guys don't understand. The moment that I hit go live, I blacked out.";
        let current_text = "out, but also my body starts relaxing. So thank you. This is a really special place. I don't know how many times I've said this, but this is a really special place. And I'm really happy to see you guys. Hi. I worked really hard today. I'm sure you did too, hottie. Right? You worked hard today? Good job. Good job. What's up? I'm starting to understand that";
        let previous_words = vec![
            word("a", 477.19, 477.79),
            word("really", 477.59, 478.181),
            word("tough", 477.981, 478.507),
            word("day", 478.307, 478.776),
            word("today", 478.576, 479.2),
            word("and", 479.0, 479.575),
            word("I", 479.375, 479.702),
            word("want", 479.502, 479.862),
            word("you", 479.662, 480.031),
            word("guys", 479.831, 480.184),
            word("to", 479.984, 480.286),
            word("know", 480.086, 480.411),
            word("that", 480.211, 480.546),
            word("I", 480.346, 480.689),
            word("got", 480.489, 481.044),
            word("a", 480.844, 481.456),
            word("lot", 481.256, 481.7),
            word("of", 481.5, 481.918),
            word("things", 481.718, 482.2075),
            word("done.", 482.0075, 482.4495),
            word("I", 482.2495, 482.609),
            word("got", 482.409, 482.928),
            word("so", 482.728, 483.377),
            word("much", 483.177, 483.792),
            word("done", 483.592, 484.179),
            word("today", 483.979, 484.698),
            word("in", 484.498, 485.122),
            word("like", 484.922, 485.282),
            word("the", 485.082, 485.577),
            word("span", 485.377, 485.956),
            word("of", 485.756, 486.461),
            word("like...", 486.261, 487.142),
            word("not", 486.942, 487.585),
            word("even...", 487.385, 487.849),
            word("it", 487.649, 488.1635),
            word("wasn't", 487.9635, 488.4945),
            word("even", 488.2945, 488.682),
            word("that", 488.482, 488.905),
            word("busy", 488.705, 489.187),
            word("and", 488.987, 489.393),
            word("then", 489.193, 489.578),
            word("towards", 489.378, 489.8),
            word("the", 489.6, 489.955),
            word("end", 489.755, 490.073),
            word("it", 489.873, 490.204),
            word("got", 490.004, 490.405),
            word("busy", 490.205, 490.795),
            word("and", 490.595, 491.115),
            word("I", 490.915, 491.242),
            word("got", 491.042, 491.447),
            word("so", 491.247, 491.68),
            word("much", 491.48, 491.925),
            word("done", 491.725, 492.171),
            word("and", 491.971, 492.351),
            word("like", 492.151, 492.513),
            word("the", 492.313, 492.761),
            word("feeling", 492.561, 493.078),
            word("of", 492.878, 493.29102),
            word("being", 493.091, 493.489),
            word("able", 493.289, 493.7),
            word("to", 493.5, 493.873),
            word("be", 493.673, 494.06702),
            word("like,", 493.867, 494.282),
            word("\"Oh,", 494.082, 494.433),
            word("it's", 494.233, 494.636),
            word("almost", 494.436, 494.862),
            word("three", 494.662, 495.07376),
            word("o'clock.", 494.87375, 495.31726),
            word("I", 495.11725, 495.511),
            word("can", 495.311, 495.727),
            word("go", 495.527, 496.122),
            word("play", 495.922, 496.52),
            word("video", 496.32, 496.756),
            word("games", 496.556, 496.964),
            word("with", 496.764, 497.066),
            word("the", 496.866, 497.227),
            word("hotties.\"", 497.027, 497.487),
            word("I", 497.287, 497.738),
            word("was", 497.538, 498.077),
            word("so", 497.877, 498.6675),
            word("relieved.", 498.4675, 499.1475),
            word("You", 498.9475, 499.293),
            word("guys", 499.093, 499.49152),
            word("don't", 499.2915, 500.0945),
            word("understand.", 499.8945, 501.037),
            word("The", 500.837, 501.654),
            word("moment", 501.454, 501.938),
            word("that", 501.738, 502.106),
            word("I", 501.906, 502.249),
            word("hit", 502.049, 502.451),
            word("go", 502.251, 502.937),
            word("live,", 502.737, 503.581),
            word("I", 503.381, 503.898),
            word("blacked", 503.698, 504.0),
            word("out.", 503.83, 504.0),
        ];
        let current_words = vec![
            word("out,", 504.0345, 504.5455),
            word("but", 504.3455, 504.803),
            word("also", 504.603, 505.08),
            word("my", 504.88, 505.361),
            word("body", 505.161, 505.696),
            word("starts", 505.496, 506.453),
            word("relaxing.", 506.253, 507.953),
            word("So", 509.28, 509.648),
        ];
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 504),
            text: previous_text.to_string(),
            segments: vec![absolute_segment(
                previous_text,
                477.5,
                504.0,
                previous_words,
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 504 + 552, 16_000 * 531),
            text: current_text.to_string(),
            segments: vec![absolute_segment(
                current_text,
                504.0345,
                530.5,
                current_words,
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 1,
            "the 34ms-gap straddle must stitch, got {:#?}",
            transcription
        );
        let out_words = transcription
            .segments
            .iter()
            .flat_map(|segment| segment.words.iter())
            .filter(|w| w.word.trim_matches(['.', ',']).eq_ignore_ascii_case("out"))
            .count();
        assert_eq!(
            out_words, 1,
            "the straddling 'out' must survive exactly once, got {:#?}",
            transcription
        );
        assert!(
            transcription.segments[0].text.ends_with("blacked out,"),
            "re-homed seam punct must win over the clamped copy's period, got {:#?}",
            transcription
        );
        assert!(
            transcription.segments[1]
                .text
                .starts_with("but also my body"),
            "the remainder must resume after the re-read, got {:#?}",
            transcription
        );
    }

    #[test]
    fn assembler_stitches_acoustic_seam_fronted_by_committed_fragments() {
        // The real vy shape: the 504.0s cut splits "...I blacked out." The
        // next slice re-decodes the overlap tail as fragments plus the
        // straddling word ("I black out, but also..."). The fragment fronting
        // blocks a head-anchored prefix match, so without the
        // committed-fragment skip the seam would never be seen and both "out"
        // copies survive. Every fragment word sits in the committed region
        // (midpoint before the boundary: a word the midpoint trim drops), so
        // the skip stands: one "out" survives, the re-homed seam punct wins,
        // the remainder resumes at "but".
        let previous_text = "a really rough day today and I want you to know that I got a lot done. The moment that I hit go live, I blacked out.";
        let current_text = "I black out, but also my body starts relaxing. So thank you. This is a really special place.";
        let previous_words = vec![
            word("a", 477.19, 477.79),
            word("really", 477.59, 478.181),
            word("rough", 478.307, 478.776),
            word("day", 478.9, 479.4),
            word("today", 479.5, 480.1),
            word("and", 480.3, 480.8),
            word("I", 481.0, 481.4),
            word("want", 481.6, 482.1),
            word("you", 482.3, 482.8),
            word("to", 483.0, 483.3),
            word("know", 483.4, 483.9),
            word("that", 484.1, 484.6),
            word("I", 484.8, 485.2),
            word("got", 485.4, 485.9),
            word("a", 486.1, 486.4),
            word("lot", 486.5, 486.9),
            word("done.", 487.0, 487.6),
            word("The", 500.837, 501.654),
            word("moment", 501.454, 501.938),
            word("that", 501.738, 502.106),
            word("I", 501.906, 502.249),
            word("hit", 502.049, 502.451),
            word("go", 502.251, 502.937),
            word("live,", 502.737, 503.581),
            word("I", 503.381, 503.898),
            word("blacked", 503.698, 504.0),
            word("out.", 503.83, 504.0),
        ];
        let current_words = vec![
            word("I", 503.5, 503.72),
            word("black", 503.72, 504.0),
            word("out,", 504.0345, 504.5455),
            word("but", 504.3455, 504.803),
            word("also", 504.603, 505.08),
            word("my", 504.88, 505.361),
            word("body", 505.161, 505.696),
            word("starts", 505.496, 506.453),
            word("relaxing.", 506.253, 507.953),
            word("So", 509.28, 509.648),
        ];
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 477, 16_000 * 504),
            text: previous_text.to_string(),
            segments: vec![absolute_segment(
                previous_text,
                477.0,
                504.0,
                previous_words,
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 503 + 8_000, 16_000 * 531),
            text: current_text.to_string(),
            segments: vec![absolute_segment(current_text, 503.5, 530.5, current_words)],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 1,
            "the fragment-fronted straddle must stitch, got {:#?}",
            transcription
        );
        let out_words = transcription
            .segments
            .iter()
            .flat_map(|segment| segment.words.iter())
            .filter(|w| w.word.trim_matches(['.', ',']).eq_ignore_ascii_case("out"))
            .count();
        assert_eq!(
            out_words, 1,
            "the straddling 'out' must survive exactly once, got {:#?}",
            transcription
        );
        assert!(
            transcription.segments[0].text.ends_with("blacked out,"),
            "the previous tail keeps its own words and takes the re-homed seam punct, got {:#?}",
            transcription
        );
        assert!(
            !transcription.segments[0]
                .text
                .ends_with("blacked I black out"),
            "the fragment text must not graft onto the previous tail, got {:#?}",
            transcription
        );
        assert!(
            transcription.segments[1]
                .text
                .starts_with("but also my body"),
            "the fragment and the re-read must both leave the remainder, got {:#?}",
            transcription
        );
        assert_eq!(
            transcription.segments[1]
                .words
                .first()
                .map(|w| w.word.as_str()),
            Some("but"),
            "the fragment's and re-read's word windows must not survive, got {:#?}",
            transcription
        );
    }

    #[test]
    fn assembler_keeps_seam_fronted_by_new_word() {
        // Negative of the fragment skip: same geometry, but the fronting word
        // is NEW audio (its midpoint lies past the previous end), a fresh
        // phrase that merely happens to be lead by the previous tail word.
        // The committed-region gate refuses the skip; both copies survive.
        let previous_text = "we shut it out.";
        let current_text = "well out, but the feed held.";
        let previous_words = vec![
            word("we", 500.1, 500.5),
            word("shut", 500.7, 501.1),
            word("it", 501.2, 501.5),
            word("out.", 503.83, 504.0),
        ];
        let current_words = vec![
            word("well", 504.1, 504.45),
            word("out,", 504.05, 504.4),
            word("but", 504.45, 504.8),
            word("the", 504.9, 505.1),
            word("feed", 505.2, 505.6),
            word("held.", 505.7, 506.1),
        ];
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 477, 16_000 * 504),
            text: previous_text.to_string(),
            segments: vec![absolute_segment(
                previous_text,
                477.0,
                504.0,
                previous_words,
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 503 + 8_000, 16_000 * 531),
            text: current_text.to_string(),
            segments: vec![absolute_segment(current_text, 503.5, 530.5, current_words)],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 0,
            "a new-word-fronted seam must not stitch, got {:#?}",
            transcription
        );
        let out_words = transcription
            .segments
            .iter()
            .flat_map(|segment| segment.words.iter())
            .filter(|w| w.word.trim_matches(['.', ',']).eq_ignore_ascii_case("out"))
            .count();
        assert_eq!(
            out_words, 2,
            "the new phrase must keep its own lead word, got {:#?}",
            transcription
        );
        assert!(
            transcription.segments[1].text.starts_with("well out,"),
            "the fresh phrase must survive whole, got {:#?}",
            transcription
        );
    }

    #[test]
    fn assembler_keeps_single_word_said_naturally_before_the_cut() {
        // The plomet shape: the earlier "yeah." finished 0.4s BEFORE the
        // 451.0s cut (not clipped by it), and the later "yeah." is a genuine
        // back-to-back repeat. The seam-clamp check refuses the stitch; both
        // copies survive with their word windows.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 451),
            text: "mhm. yeah.".to_string(),
            segments: vec![absolute_segment(
                "mhm. yeah.",
                448.0,
                451.0,
                vec![word("mhm.", 448.5, 449.2), word("yeah.", 448.9, 450.6)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 451, 16_000 * 477),
            text: "yeah. i've been there".to_string(),
            segments: vec![absolute_segment(
                "yeah. i've been there",
                450.74,
                455.0,
                vec![
                    word("yeah.", 450.74, 452.38),
                    word("i've", 452.18, 453.88),
                    word("been", 454.05, 454.50),
                    word("there", 454.50, 455.00),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(
            transcription
                .text
                .split_whitespace()
                .filter(|w| w.trim_matches(['.', ',']).eq_ignore_ascii_case("yeah"))
                .count(),
            2,
            "a genuine back-to-back repeat must not be deduped, got {:#?}",
            transcription
        );
        assert_eq!(stats.duplicate_merge_count, 0);
    }

    #[test]
    fn assembler_keeps_single_word_echo_beginning_clear_after_cut() {
        // The bonnie shape: "america!" clamped at the 371.5s cut, a clear
        // pause, then the re-announcement 0.82s past the boundary. New audio,
        // not a re-read: the past-previous-end guard refuses and both copies
        // survive.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 371 + 8_000),
            text: "happy independence day america!".to_string(),
            segments: vec![absolute_segment(
                "happy independence day america!",
                369.0,
                371.5,
                vec![
                    word("happy", 369.2, 369.8),
                    word("day", 369.75, 370.9),
                    word("america!", 370.7, 371.5),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 371 + 8_000, 16_000 * 398),
            text: "america! america! hello!".to_string(),
            segments: vec![absolute_segment(
                "america! america! hello!",
                371.5,
                375.0,
                vec![
                    word("america!", 372.32, 372.68),
                    word("america!", 372.48, 373.76),
                    word("hello!", 373.56, 374.97),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(
            transcription
                .text
                .split_whitespace()
                .filter(|w| w.trim_matches(['!', '.']).eq_ignore_ascii_case("america"))
                .count(),
            3,
            "the echo must survive both segments, got {:#?}",
            transcription
        );
        assert_eq!(stats.duplicate_merge_count, 0);
    }

    #[test]
    fn assembler_keeps_single_word_reread_and_genuine_second_copy() {
        // The ali shape: the speech is "good. good." -- the first "good" sits
        // ON the 159.5s cut (clamped) and the second is a genuine immediate
        // repeat. The later slice re-decoded the straddling first copy too,
        // so the seam carries it twice. The stitch consumes only the
        // re-read instance (the one at the cut), leaving the genuine pair.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 159 + 8_000),
            text: "there we go. good.".to_string(),
            segments: vec![absolute_segment(
                "there we go. good.",
                157.0,
                159.5,
                vec![
                    word("there", 157.5, 157.8),
                    word("we", 157.8, 158.2),
                    word("go.", 157.8, 158.9),
                    word("good.", 159.14, 159.50),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 159 + 8_000, 16_000 * 186),
            text: "good. good. that's it.".to_string(),
            segments: vec![absolute_segment(
                "good. good. that's it.",
                159.44,
                162.0,
                vec![
                    word("good.", 159.44, 160.07),
                    word("good.", 159.87, 160.90),
                    word("that's", 160.70, 161.30),
                    word("it.", 161.50, 162.00),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            transcription
                .text
                .split_whitespace()
                .filter(|w| w.trim_matches(['.', ',']).eq_ignore_ascii_case("good"))
                .count(),
            2,
            "only the re-read copy may be consumed, got {:#?}",
            transcription
        );
        assert_eq!(
            transcription.segments[0].text, "there we go. good.",
            "the earlier copy keeps its clamped window text, got {:#?}",
            transcription.segments[0]
        );
        assert!(
            transcription.segments[1].text.starts_with("good."),
            "the genuine second copy must lead the remainder, got {:#?}",
            transcription.segments[1]
        );
        assert_eq!(stats.duplicate_merge_count, 1);
    }

    #[test]
    fn assembler_keeps_single_word_seam_without_acoustic_vet() {
        // Wordless segments: a one-unit English seam has no word times for
        // the vet to run on, so it is refused (the historical head-word
        // protection) and both copies survive.
        let transcription =
            assemble_wordless_overlap("that's my philosophy too.", "too, man. would i like to");
        assert_eq!(transcription.segments.len(), 2);
        assert!(
            transcription.text.contains("too.") && transcription.text.contains("too,"),
            "both wordless copies must survive, got {:?}",
            transcription.text
        );
    }

    #[test]
    fn assembler_keeps_single_word_seam_for_approximate_families() {
        // Interpolated (DecodeInvariant) families: the acoustic vet cannot
        // run on synthetic tile times, so a one-unit English seam stays
        // refused even when the segments carry words.
        let previous = "that's my philosophy too.";
        let current = "too, man. would i like to";
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_approximate_word_timestamps(true);
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 72 + 8_800),
            text: previous.to_string(),
            segments: vec![absolute_segment(
                previous,
                70.0,
                72.55,
                interpolated_words(previous, 70.0, 72.55),
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 72 + 8_800, 16_000 * 75),
            text: current.to_string(),
            segments: vec![absolute_segment(
                current,
                72.55,
                75.0,
                interpolated_words(current, 72.55, 75.0),
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(stats.duplicate_merge_count, 0);
    }

    #[test]
    fn assembler_drops_b_side_seam_phantom_at_min_width() {
        // B-side seam phantom at the narrowest observed re-read width: the
        // cut lands on the committed "know." (decoded with certainty), and
        // the new slice re-reads its tail as the different token "And" -
        // 34% confident, stretched over the committed tail plus the pause
        // after the cut. The re-read is a decode artifact, not speech, so it
        // must not survive; the committed word is untouched.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 179 + 8_000),
            text: "we know.".to_string(),
            segments: vec![absolute_segment(
                "we know.",
                178.9,
                179.5,
                vec![
                    word_conf("we", 179.0, 179.3, 0.97),
                    word_conf("know.", 179.33, 179.5, 0.982),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 179, 16_000 * 183),
            text: "And I know what you mean.".to_string(),
            segments: vec![absolute_segment(
                "And I know what you mean.",
                179.32,
                182.4,
                vec![
                    word_conf("And", 179.32, 180.28, 0.338),
                    word("I", 180.08, 180.54),
                    word("know", 180.54, 181.0),
                    word("what", 181.0, 181.45),
                    word("you", 181.45, 181.8),
                    word("mean.", 181.8, 182.4),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 1,
            "the phantom head must be dropped, got {:#?}",
            transcription
        );
        assert!(
            !transcription.text.contains("And"),
            "the low-confidence re-read must not survive, got {:?}",
            transcription.text
        );
        assert_eq!(
            transcription.segments[0].text, "we know.",
            "the committed segment must stay untouched, got {:#?}",
            transcription.segments
        );
        assert_eq!(
            transcription.segments[1].text, "I know what you mean.",
            "the remainder must resume after the phantom, got {:?}",
            transcription.segments[1].text
        );
        assert_eq!(
            transcription.segments[1]
                .words
                .first()
                .map(|word| word.word.as_str()),
            Some("I"),
            "the phantom word window must not survive, got {:#?}",
            transcription
        );
    }

    #[test]
    fn assembler_drops_contained_b_side_seam_phantom() {
        // rye's shape: the committed "like," is confident and ends at the cut,
        // and the new slice re-reads its tail as a short, weak "eh." wholly
        // inside the committed window. The stretched-width gate is skipped for
        // the contained shape -- the geometry already says it is the same
        // audio -- so only the confidence ordering keeps the committed copy.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 291),
            text: "she's like,".to_string(),
            segments: vec![absolute_segment(
                "she's like,",
                262.0,
                291.0,
                vec![
                    word_conf("she's", 290.122, 290.362, 0.994),
                    word_conf("like,", 290.362, 291.0, 0.996),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 290 + 8_000, 16_000 * 320),
            text: "eh. Then, mom,".to_string(),
            segments: vec![absolute_segment(
                "eh. Then, mom,",
                290.5,
                320.0,
                vec![
                    word_conf("eh.", 290.798, 291.05, 0.502),
                    word_conf("Then,", 292.234, 292.28, 0.838),
                    word_conf("mom,", 292.28, 293.032, 0.972),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 1,
            "one merge expected, got {:#?}",
            transcription
        );
        assert!(
            !transcription.text.contains("eh."),
            "the contained re-read must not survive, got {:?}",
            transcription.text
        );
        assert_eq!(transcription.segments[0].text, "she's like,");
        assert!(
            transcription.segments[1].text.starts_with("Then, mom,"),
            "the remainder must resume at the first real word, got {:?}",
            transcription.segments[1].text
        );
    }

    #[test]
    fn assembler_drops_contained_phantom_past_a_short_committed_tail() {
        // warriors' shape: the committed "go." ends 0.23 s before its segment
        // end (the cut left room after it), but the new slice's weak "Oh." is
        // wholly inside "go."'s own window -- it overlaps the word, not the
        // room after it -- so the clamp-at-segment-end test is skipped for the
        // contained shape. The slice's committed frontier sits at 145.5, so
        // the midpoint trim keeps the head and the phantom rule owns it.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 145_500 / 1000),
            text: "We gotta go.".to_string(),
            segments: vec![absolute_segment(
                "We gotta go.",
                117.0,
                146.0,
                vec![
                    word_conf("We", 145.122, 145.282, 0.999),
                    word_conf("gotta", 145.282, 145.441, 0.998),
                    word_conf("go.", 145.441, 145.770, 0.999),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 145, 16_000 * 175),
            text: "Oh. He just".to_string(),
            segments: vec![absolute_segment(
                "Oh. He just",
                145.0,
                175.0,
                vec![
                    word_conf("Oh.", 145.638, 145.740, 0.019),
                    word_conf("He", 147.79, 147.872, 0.997),
                    word_conf("just", 147.872, 148.032, 1.0),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(stats.duplicate_merge_count, 1);
        assert!(
            !transcription.text.contains("Oh."),
            "the contained re-read must not survive, got {:?}",
            transcription.text
        );
        assert!(transcription.segments[1].text.starts_with("He just"));
    }

    #[test]
    fn assembler_encloses_words_in_the_segment() {
        // C-ii: a word stitched in just outside its segment window widens the
        // segment to enclose it; word order is untouched, and only jitter-sized
        // crossings are clamped (this 3 s jump is deliberate structure).
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.segments.push(Segment {
            start: 10.0,
            end: 20.0,
            text: "b z a c".to_string(),
            speaker: None,
            speaker_label: None,
            speaker_person_id: None,
            speaker_snapshot_label: None,
            words: vec![
                word("b", 12.0, 13.0),
                word("z", 9.0, 9.5),
                word("a", 11.0, 12.0),
                word("c", 21.0, 22.0),
            ],
        });
        assembler.speaker_scope_by_segment.push(None);
        let transcription = assembler.into_transcription();
        let segment = &transcription.segments[0];
        let texts: Vec<&str> = segment
            .words
            .iter()
            .map(|word| word.word.as_str())
            .collect();
        assert_eq!(texts, ["b", "z", "a", "c"]);
        assert_eq!(segment.words[1].start, 9.0);
        assert_eq!(segment.start, 9.0);
        assert_eq!(segment.end, 22.0);
    }

    #[test]
    fn assembler_drops_stretched_b_side_seam_phantom() {
        // Wide phantom: the cut lands on the committed "tunnel." and the new
        // slice emits one 45%-confident word whose window stretches 6s over
        // the committed tail and the following silence (the decode padded
        // silence with a made-up word). The whole window is artifact.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 182 + 1_760),
            text: "into the tunnel.".to_string(),
            segments: vec![absolute_segment(
                "into the tunnel.",
                180.5,
                182.11,
                vec![
                    word_conf("into", 180.8, 181.1, 0.96),
                    word_conf("the", 181.1, 181.3, 0.95),
                    word_conf("tunnel.", 181.52, 182.11, 0.919),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 181 + 8_000, 16_000 * 190),
            text: "normal. But yeah, it happened.".to_string(),
            segments: vec![absolute_segment(
                "normal. But yeah, it happened.",
                181.77,
                189.95,
                vec![
                    word_conf("normal.", 181.77, 187.92, 0.455),
                    word("But", 188.12, 188.5),
                    word("yeah,", 188.6, 189.0),
                    word("it", 189.0, 189.3),
                    word("happened.", 189.3, 189.95),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 1,
            "the stretched phantom head must be dropped, got {:#?}",
            transcription
        );
        assert!(
            !transcription.text.contains("normal"),
            "the stretched re-read must not survive, got {:?}",
            transcription.text
        );
        assert!(
            transcription.segments[0].text.ends_with("into the tunnel."),
            "the committed tail must keep its own word, got {:?}",
            transcription.segments[0].text
        );
        assert!(
            transcription.segments[1].text.starts_with("But yeah"),
            "the remainder must resume at the first real word, got {:?}",
            transcription.segments[1].text
        );
        assert_eq!(
            transcription.segments[1]
                .words
                .first()
                .map(|word| word.word.as_str()),
            Some("But"),
            "the phantom window must not survive, got {:#?}",
            transcription
        );
    }

    #[test]
    fn assembler_drops_seam_phantom_fronted_by_committed_fragments() {
        // The real decode shape of a stretched phantom: the slice re-read
        // emits a run of low-confidence fragments compressed into the
        // committed region, then one stretched word padded over the
        // following silence. The midpoint trim clears the fragments on its
        // own; the phantom rule must then see the stretched word - now the
        // surviving head - and drop it.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 182 + 1_760),
            text: "into the tunnel.".to_string(),
            segments: vec![absolute_segment(
                "into the tunnel.",
                180.5,
                182.11,
                vec![
                    word_conf("into", 180.8, 181.1, 0.96),
                    word_conf("the", 181.1, 181.3, 0.95),
                    word_conf("tunnel.", 181.52, 182.11, 0.919),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 181 + 8_000, 16_000 * 190),
            text: "So, I'm going back to normal. But yeah.".to_string(),
            segments: vec![absolute_segment(
                "So, I'm going back to normal. But yeah.",
                181.61,
                189.0,
                vec![
                    word_conf("So,", 181.61, 181.82, 0.052),
                    word_conf("I'm", 181.62, 181.88, 0.149),
                    word_conf("going", 181.68, 181.88, 0.088),
                    word_conf("back", 181.68, 181.88, 0.453),
                    word_conf("to", 181.68, 181.97, 0.763),
                    word_conf("normal.", 181.77, 187.92, 0.455),
                    word("But", 188.12, 188.5),
                    word("yeah.", 188.6, 188.95),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 1,
            "the stretched head behind the fragments must be dropped, got {:#?}",
            transcription
        );
        assert!(
            !transcription.text.contains("normal"),
            "the stretched re-read must not survive, got {:?}",
            transcription.text
        );
        assert!(
            !transcription.text.contains("So,"),
            "the committed-region fragments must not survive, got {:?}",
            transcription.text
        );
        assert!(
            transcription.segments[0].text.ends_with("into the tunnel."),
            "the committed tail must keep its own word, got {:?}",
            transcription.segments[0].text
        );
        assert_eq!(
            transcription.segments[1].text, "But yeah.",
            "the remainder must resume at the first new word, got {:?}",
            transcription.segments[1].text
        );
        assert_eq!(
            transcription.segments[1]
                .words
                .first()
                .map(|word| word.word.as_str()),
            Some("But"),
            "only the new words may survive, got {:#?}",
            transcription
        );
    }

    #[test]
    fn assembler_drops_displaced_same_token_seam_reread_head() {
        // The new slice re-emitted the committed tail word "RTC." as its own
        // head, but displaced the echoing copy into its own territory a
        // short seam behind it, compressed to a fifth of the committed
        // width: one shared unit never reaches the stitch's minimum unit
        // count, the echo window never reaches back over the boundary, and
        // the phantom rule targets different-token heads only, so this rule
        // is the one that must drop it. The committed copy at 93.6% is the
        // reading that owns the audio; the isolated echo is the artifact.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 231 + 4_480),
            text: "RTC is that what it's called? RTC.".to_string(),
            segments: vec![absolute_segment(
                "RTC is that what it's called? RTC.",
                226.8,
                231.28,
                vec![
                    word_conf("RTC", 226.809, 228.221, 0.988),
                    word_conf("is", 228.021, 228.621, 0.99),
                    word_conf("that", 228.421, 228.774, 0.99),
                    word_conf("what", 228.574, 228.899, 0.99),
                    word_conf("it's", 228.698, 229.398, 0.99),
                    word_conf("called?", 229.198, 230.364, 0.99),
                    word_conf("RTC.", 230.164, 231.13, 0.936),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 230 + 12_480, 16_000 * 257 + 4_480),
            text: "RTC. Car to trash to feed.".to_string(),
            segments: vec![absolute_segment(
                "RTC. Car to trash to feed.",
                230.78,
                234.79,
                vec![
                    word_conf("RTC.", 232.47, 232.684, 0.756),
                    word_conf("Car", 232.483, 232.79, 0.578),
                    word_conf("to", 232.59, 233.125, 0.9),
                    word_conf("trash", 232.925, 233.499, 0.9),
                    word_conf("to", 233.299, 233.908, 0.9),
                    word_conf("feed.", 233.708, 234.793, 0.9),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 1,
            "the displaced same-token echo must be dropped, got {:#?}",
            transcription
        );
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(
            transcription.segments[0].text,
            "RTC is that what it's called? RTC."
        );
        assert_eq!(
            transcription.segments[1].text, "Car to trash to feed.",
            "the echo head must be gone and the remainder kept, got {:?}",
            transcription.segments[1].text
        );
        assert_eq!(
            transcription.segments[1]
                .words
                .first()
                .map(|word| word.word.as_str()),
            Some("Car"),
            "the segment must resume at the first new word, got {:#?}",
            transcription
        );
    }

    #[test]
    fn assembler_keeps_same_token_head_broader_than_committed_word() {
        // Width gate: the committed word decodes at 100% and the seam copy
        // at 86.1%, but the seam copy is voiced whole, nearly three times
        // the clamped committed width while the echo bound is half of it:
        // a genuine second utterance that the slice that heard it allocated
        // full room for. Both copies survive.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 159 + 8_000),
            text: "I am so good. Good.".to_string(),
            segments: vec![absolute_segment(
                "I am so good. Good.",
                158.0,
                159.5,
                vec![
                    word_conf("I", 158.0, 158.2, 0.9),
                    word_conf("am", 158.2, 158.4, 0.9),
                    word_conf("so", 158.4, 158.6, 0.9),
                    word_conf("good.", 158.6, 158.9, 0.9),
                    word_conf("Good.", 159.14, 159.5, 1.0),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 159 + 3_000, 16_000 * 180),
            text: "Good. That's it.".to_string(),
            segments: vec![absolute_segment(
                "Good. That's it.",
                159.19,
                161.7,
                vec![
                    word_conf("Good.", 159.869, 160.895, 0.861),
                    word_conf("That's", 160.696, 161.3, 0.9),
                    word_conf("it.", 161.35, 161.7, 0.9),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 0,
            "a fully-voiced seam repeat must stay, got {:#?}",
            transcription
        );
        assert_eq!(transcription.segments[1].text, "Good. That's it.");
    }

    #[test]
    fn assembler_keeps_same_token_seam_reread_with_following_run() {
        // Run gate: every seam-side echo signal agrees (certain committed
        // word, narrow seam copy, short seam behind it) except that the seam
        // copy is immediately followed by another same-token word: the
        // "Rock! Rock! Rock!" shape, where the speaker is genuinely
        // repeating through the cut. Both seam copies survive.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 146 + 13_216),
            text: "We Rock!".to_string(),
            segments: vec![absolute_segment(
                "We Rock!",
                144.0,
                146.826,
                vec![
                    word_conf("We", 144.2, 144.6, 0.9),
                    word_conf("Rock!", 145.125, 146.826, 0.917),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 146, 16_000 * 170),
            text: "Rock! Rock! Lobster!".to_string(),
            segments: vec![absolute_segment(
                "Rock! Rock! Lobster!",
                146.0,
                152.0,
                vec![
                    word_conf("Rock!", 148.4, 148.811, 0.837),
                    word_conf("Rock!", 148.611, 149.78, 0.9),
                    word_conf("Lobster!", 149.98, 151.5, 0.9),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 0,
            "a same-token run through the seam is genuine speech, got {:#?}",
            transcription
        );
        assert_eq!(transcription.segments[1].text, "Rock! Rock! Lobster!");
    }

    #[test]
    fn assembler_keeps_same_token_head_when_committed_word_uncertain() {
        // Committed-confidence gate: the seam copy is an isolated narrow
        // repeat a short seam behind the committed tail, but the committed
        // word decodes at 70%, under the 85% floor: both readings are live
        // candidates and neither may be eaten.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 100 + 8_000),
            text: "I Mmh.".to_string(),
            segments: vec![absolute_segment(
                "I Mmh.",
                99.0,
                100.5,
                vec![
                    word_conf("I", 99.2, 99.5, 0.9),
                    word_conf("Mmh.", 100.0, 100.38, 0.7),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 100, 16_000 * 125),
            text: "Mmh. Onward.".to_string(),
            segments: vec![absolute_segment(
                "Mmh. Onward.",
                100.0,
                102.0,
                vec![
                    word_conf("Mmh.", 101.06, 101.19, 0.8),
                    word_conf("Onward.", 101.3, 101.9, 0.9),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 0,
            "an uncertain committed word must not hand its token away, got {:#?}",
            transcription
        );
        assert_eq!(transcription.segments[1].text, "Mmh. Onward.");
    }

    #[test]
    fn assembler_keeps_same_token_head_beyond_seam_regap() {
        // Regap gate: the seam copy is an isolated narrow repeat of a
        // certain committed word, but it sits 2.3s behind it, past the seam
        // regap: new speech that happens to repeat the token, not an echo of
        // the cut word.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 101 + 1_760),
            text: "say RTC.".to_string(),
            segments: vec![absolute_segment(
                "say RTC.",
                99.0,
                101.1,
                vec![
                    word_conf("say", 99.3, 99.6, 0.9),
                    word_conf("RTC.", 100.0, 100.966, 0.936),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 100, 16_000 * 125),
            text: "RTC. Go.".to_string(),
            segments: vec![absolute_segment(
                "RTC. Go.",
                100.0,
                104.2,
                vec![
                    word_conf("RTC.", 103.3, 103.514, 0.75),
                    word_conf("Go.", 103.7, 104.1, 0.9),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 0,
            "a repeat farther past the seam regap is new speech, got {:#?}",
            transcription
        );
        assert_eq!(transcription.segments[1].text, "RTC. Go.");
    }

    #[test]
    fn assembler_keeps_same_token_head_straddling_the_committed_boundary() {
        // Boundary gate: the narrow seam copy starts 0.1s before the
        // committed frontier, so its majority sitting past the cut makes the
        // midpoint trim keep it: a straddling occurrence, never an echo,
        // even though every other echo signal agrees.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 101),
            text: "we Tap.".to_string(),
            segments: vec![absolute_segment(
                "we Tap.",
                99.0,
                101.0,
                vec![
                    word_conf("we", 99.2, 99.5, 0.9),
                    word_conf("Tap.", 100.0, 100.5, 0.936),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 100, 16_000 * 125),
            text: "Tap. Now.".to_string(),
            segments: vec![absolute_segment(
                "Tap. Now.",
                100.0,
                102.0,
                vec![
                    word_conf("Tap.", 100.9, 101.12, 0.8),
                    word_conf("Now.", 101.3, 101.9, 0.9),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 0,
            "a window reaching back over the boundary may never be dropped, got {:#?}",
            transcription
        );
        assert_eq!(transcription.segments[1].text, "Tap. Now.");
    }

    #[test]
    fn assembler_keeps_same_token_head_without_committed_confidence() {
        // Confidence-presence gate: the seam copy is an isolated narrow
        // repeat of the committed tail a short seam behind it, but the
        // committed word carries no confidence at all and the seam copy
        // decodes at 60%, above the weak-echo ceiling: neither echo-side
        // signal is there, so the echo verdict has no basis and the word
        // stays.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 100 + 8_000),
            text: "go and.".to_string(),
            segments: vec![absolute_segment(
                "go and.",
                99.0,
                100.5,
                vec![word("go", 99.2, 99.5), word("and.", 100.0, 100.5)],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 100, 16_000 * 125),
            text: "and. Go.".to_string(),
            segments: vec![absolute_segment(
                "and. Go.",
                100.0,
                102.0,
                vec![
                    word_conf("and.", 100.7, 100.85, 0.6),
                    word_conf("Go.", 101.0, 101.5, 0.9),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 0,
            "a confidence-less committed word must not hand its token away, got {:#?}",
            transcription
        );
        assert_eq!(transcription.segments[1].text, "and. Go.");
    }

    /// Cut-truncated re-read shape: slice 1 ends mid-word on 'Mario.' (its
    /// window runs out to the cut at 56.70s because the slice ended inside
    /// the token), the next slice re-emits the token as its head copy 0.24s
    /// later and continues. Assembler over a bed recording whose voiced
    /// content is given by `spikes`, so the echo window can sit on speech or
    /// on the bed.
    fn cut_word_reread_assembler(spikes: &[(f32, f32, f32)]) -> TranscriptAssembler {
        let samples = bed_samples_with(-45.0, spikes, 70);
        let levels = TimelineAudioLevels::from_samples(&samples, 16_000).unwrap();
        TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
            .with_max_word_span_original_seconds(Some(1.6))
            .with_audio_levels(Some(levels))
    }

    /// Slice 1 of the shape above: the cut lands inside 'Mario.', so its
    /// window is pinned out to the slice end and the token decodes weakly.
    fn push_cut_word_slice1(assembler: &mut TranscriptAssembler) {
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 57 - 4_800),
            text: "Show us this Mario.".to_string(),
            segments: vec![absolute_segment(
                "Show us this Mario.",
                54.5,
                56.7,
                vec![
                    word_conf("Show", 54.544, 55.112, 0.936),
                    word_conf("us", 55.012, 55.317, 0.994),
                    word_conf("this", 55.217, 55.43, 0.967),
                    word_conf("Mario.", 55.666, 56.7, 0.489),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
    }

    /// Slice 2 of the shape above: the head echo of the cut word, then the
    /// continuation.
    fn push_cut_word_slice2(assembler: &mut TranscriptAssembler) {
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 56, 16_000 * 60),
            text: "Mario, show us the light.".to_string(),
            segments: vec![absolute_segment(
                "Mario, show us the light.",
                56.7,
                57.72,
                vec![
                    word_conf("Mario,", 56.94, 57.144, 0.375),
                    word_conf("show", 57.044, 57.315, 0.587),
                    word_conf("us", 57.215, 57.424, 0.959),
                    word_conf("the", 57.324, 57.562, 0.96),
                    word_conf("light.", 57.462, 57.722, 0.766),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
    }

    #[test]
    fn assembler_drops_seam_reread_of_a_word_the_cut_truncated() {
        // The committed 'Mario.' never earned ownership of its audio: the cut
        // landed inside the token, so its window runs out to the slice end and
        // carries the weak score of a truncated decode. The re-read starts
        // 0.24s after the cut (past the stitch's past-previous-end tolerance,
        // so the exact stitch never sees it) and its 0.2s window sits on the
        // bed between the committed word and the continuation, carrying a
        // weak score of its own. Both echo signals agree: drop the echo, keep
        // the committed word.
        let mut assembler =
            cut_word_reread_assembler(&[(55.84, 56.46, -13.0), (57.12, 57.4, -13.0)]);
        push_cut_word_slice1(&mut assembler);
        push_cut_word_slice2(&mut assembler);
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 1,
            "the unvoiced echo of a cut word must be dropped, got {:#?}",
            transcription
        );
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.segments[0].text, "Show us this Mario.");
        assert_eq!(
            transcription.segments[1].text, "show us the light.",
            "the echo head must be gone and the remainder kept, got {:?}",
            transcription.segments[1].text
        );
        assert_eq!(
            transcription.segments[1]
                .words
                .first()
                .map(|word| word.word.as_str()),
            Some("show"),
            "the segment must resume at the first new word, got {:#?}",
            transcription
        );
    }

    #[test]
    fn assembler_keeps_voiced_seam_reread_of_a_word_the_cut_truncated() {
        // Same shape, but the echo window carries a voiced event 32dB above
        // the bed: a second utterance of the token, however weak its score.
        let mut assembler = cut_word_reread_assembler(&[
            (55.84, 56.46, -13.0),
            (56.94, 57.144, -13.0),
            (57.12, 57.4, -13.0),
        ]);
        push_cut_word_slice1(&mut assembler);
        push_cut_word_slice2(&mut assembler);
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 0,
            "a voiced seam repeat must stay, got {:#?}",
            transcription
        );
        assert_eq!(transcription.segments[1].text, "Mario, show us the light.");
    }

    #[test]
    fn assembler_keeps_seam_reread_of_a_word_the_cut_truncated_without_level_probe() {
        // Same shape with no level probe attached: without the acoustic
        // evidence the echo has no basis against a cut word whose own
        // certainty signal is absent, so both copies stand.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_max_word_span_original_seconds(Some(1.6));
        push_cut_word_slice1(&mut assembler);
        push_cut_word_slice2(&mut assembler);
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 0,
            "an unverifiable echo must stay, got {:#?}",
            transcription
        );
        assert_eq!(transcription.segments[1].text, "Mario, show us the light.");
    }

    #[test]
    fn assembler_keeps_b_side_head_when_committed_word_uncertain() {
        // The committed word is decoded at 82% confidence (under the 85%
        // floor) even though the re-read is a different token at 41%
        // confidence stretched a full second wide: both readings are live
        // candidates and neither may be eaten. Both survive.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 451),
            text: "i said it?".to_string(),
            segments: vec![absolute_segment(
                "i said it?",
                450.2,
                451.0,
                vec![
                    word_conf("i", 450.3, 450.5, 0.9),
                    word_conf("said", 450.5, 450.75, 0.94),
                    word_conf("it?", 450.8, 451.0, 0.82),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 450 + 12_000, 16_000 * 454),
            text: "if? then we left.".to_string(),
            segments: vec![absolute_segment(
                "if? then we left.",
                450.91,
                452.95,
                vec![
                    word_conf("if?", 450.91, 451.91, 0.41),
                    word("then", 451.95, 452.3),
                    word("we", 452.3, 452.6),
                    word("left.", 452.6, 452.95),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 0,
            "an uncertain committed word must not hand its audio away, got {:#?}",
            transcription
        );
        assert_eq!(transcription.segments[0].text, "i said it?");
        assert_eq!(
            transcription.segments[1].text, "if? then we left.",
            "the straddling head must lead the remainder, got {:?}",
            transcription.segments[1].text
        );
    }

    #[test]
    fn assembler_keeps_tight_b_side_head_over_confident_committed_word() {
        // Width gate: the committed word decodes at 99.8% and the re-read at
        // 23.5%, but its window is tight (0.37s, close to its spoken
        // duration) - a genuine straddling word, not a stretch over silence.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 64 + 4_800),
            text: "working on your".to_string(),
            segments: vec![absolute_segment(
                "working on your",
                63.3,
                64.3,
                vec![
                    word_conf("working", 63.45, 63.87, 0.99),
                    word_conf("on", 63.67, 64.08, 0.994),
                    word_conf("your", 64.05, 64.3, 0.998),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 64, 16_000 * 67),
            text: "free time is no longer".to_string(),
            segments: vec![absolute_segment(
                "free time is no longer",
                64.05,
                65.7,
                vec![
                    word_conf("free", 64.26, 64.626, 0.235),
                    word("time", 64.43, 64.93),
                    word("is", 64.73, 65.1),
                    word("no", 64.9, 65.31),
                    word("longer", 65.11, 65.7),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 0,
            "a tight window is a word, not a phantom, got {:#?}",
            transcription
        );
        assert_eq!(
            transcription.segments[1].text, "free time is no longer",
            "the genuine straddle must survive whole, got {:?}",
            transcription.segments[1].text
        );
    }

    #[test]
    fn assembler_keeps_b_side_head_without_confidence() {
        // No confidence is no evidence. Some families emit word timestamps
        // without per-word confidences; the rule stays inert rather than
        // guessing.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 318 + 15_040),
            text: "i work.".to_string(),
            segments: vec![absolute_segment(
                "i work.",
                318.0,
                318.94,
                vec![
                    word_conf("i", 318.1, 318.3, 0.96),
                    word_conf("work.", 318.44, 318.94, 0.958),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 318 + 8_000, 16_000 * 321),
            text: "Right again.".to_string(),
            segments: vec![absolute_segment(
                "Right again.",
                318.93,
                319.95,
                vec![
                    word("Right", 318.93, 319.61),
                    word("again.", 319.61, 319.95),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            stats.duplicate_merge_count, 0,
            "the rule must be inert without confidences, got {:#?}",
            transcription
        );
        assert_eq!(
            transcription.segments[1].text, "Right again.",
            "the head word must survive, got {:?}",
            transcription.segments[1].text
        );
    }

    #[test]
    fn assembler_keeps_b_side_phantom_shape_for_approximate_families() {
        // Interpolated (non-acoustic) tile times: width is a function of the
        // tile, not of speech, so the stretch test is meaningless and the
        // rule stays off even for a shape that would be a phantom on an
        // acoustic family.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_approximate_word_timestamps(true);
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 179 + 8_000),
            text: "we know.".to_string(),
            segments: vec![absolute_segment(
                "we know.",
                178.9,
                179.5,
                vec![
                    word_conf("we", 179.0, 179.3, 0.97),
                    word_conf("know.", 179.33, 179.5, 0.982),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 179, 16_000 * 183),
            text: "And I know what you mean.".to_string(),
            segments: vec![absolute_segment(
                "And I know what you mean.",
                179.32,
                182.4,
                vec![
                    word_conf("And", 179.32, 180.28, 0.338),
                    word("I", 180.08, 180.54),
                    word("know", 180.54, 181.0),
                    word("what", 181.0, 181.45),
                    word("you", 181.45, 181.8),
                    word("mean.", 181.8, 182.4),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(stats.duplicate_merge_count, 0);
        assert!(
            transcription.text.contains("And"),
            "the approximate family must keep its head word, got {:?}",
            transcription.text
        );
    }

    #[test]
    fn assembler_stitches_same_token_seam_instead_of_phantom_drop() {
        // Same-token ownership: the committed "out." clamps the cut and the
        // re-read is a low-confidence, stretched "out," - every phantom gate
        // except the token-inequality one would fire. Same-token seams are
        // the suffix-prefix stitch's territory (and the midpoint trim's):
        // the stitch consumes the re-read and the committed word stands.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 504),
            text: "i blacked out.".to_string(),
            segments: vec![absolute_segment(
                "i blacked out.",
                503.2,
                504.0,
                vec![
                    word_conf("i", 503.3, 503.5, 0.95),
                    word_conf("blacked", 503.5, 503.83, 0.93),
                    word_conf("out.", 503.83, 504.0, 0.98),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 503 + 12_000, 16_000 * 508),
            text: "out, rest.".to_string(),
            segments: vec![absolute_segment(
                "out, rest.",
                503.85,
                507.2,
                vec![
                    word_conf("out,", 503.85, 506.85, 0.3),
                    word("rest.", 506.9, 507.2),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(stats.duplicate_merge_count, 1);
        let out_words = transcription
            .segments
            .iter()
            .flat_map(|segment| segment.words.iter())
            .filter(|word| {
                word.word
                    .trim_matches(['.', ','])
                    .eq_ignore_ascii_case("out")
            })
            .count();
        assert_eq!(
            out_words, 1,
            "the straddling 'out' must survive exactly once, got {:#?}",
            transcription
        );
        assert!(
            transcription.segments[0].text.ends_with("blacked out,"),
            "the re-homed seam punct must win, got {:?}",
            transcription.segments[0].text
        );
        assert_eq!(
            transcription.segments[1].text, "rest.",
            "the re-read word must leave the remainder, got {:?}",
            transcription.segments[1].text
        );
    }

    #[test]
    fn assembler_stitches_wordless_cjk_overlap_re_read() {
        // Field defect from qwen3-asr-0.6b on fixtures/longform_en_zh.wav: the
        // energy cut at 25.5s re-reads ~0.5s of audio, the model emits one
        // wordless segment per slice, and the overlap decoded as "的时候，"
        // after a truncated "周末的时候，我。".
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 0, 16_000 * 25 + 8_000),
            text: "周末的时候，我。".to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 25, 16_000 * 50 + 8_000),
            text: "的时候，我通常会读书或者看一部电影，放松一下。".to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(
            transcription.text.replace(' ', ""),
            "周末的时候，我通常会读书或者看一部电影，放松一下。"
        );
        assert_eq!(transcription.segments[0].text, "周末的时候，我");
        assert!(
            transcription.segments[1].text.starts_with("通常会"),
            "remainder must start after the overlap units, got {:#?}",
            transcription.segments
        );
        assert!(
            !transcription
                .segments
                .iter()
                .any(|segment| segment.text.contains("的时候，") && segment.start + 1.0e-3 >= 25.0),
            "re-read prefix must not survive on the later slice, got {:#?}",
            transcription.segments
        );
        assert!(
            (transcription.segments[0].end - 25.5).abs() < 1e-3,
            "stitch must not swallow previous.end, got {:#?}",
            transcription.segments
        );
        assert!(
            stats.duplicate_merge_count >= 1,
            "overlap re-read must count as a seam stitch, got {stats:?}"
        );
    }

    #[test]
    fn assembler_strips_truncated_period_when_remainder_continues() {
        // Qwen seam: the model plants `。` at the slice cut. Current continues
        // with content after the overlap, so that period is not real.
        let previous = "周末的时候，我。";
        let current = "的时候，我通常会读书或者看一部电影，放松一下。";
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 0, 16_000 * 25 + 8_000),
            text: previous.to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 25, 16_000 * 50 + 8_000),
            text: current.to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let transcription = assembler.into_transcription();
        assert!(
            transcription.segments[0].text.ends_with('我'),
            "truncated period must be stripped, got {:#?}",
            transcription.segments[0]
        );
        assert!(
            !transcription.segments[0].text.ends_with('。'),
            "previous must not keep the fake period, got {:#?}",
            transcription.segments[0]
        );
        assert!(
            (transcription.segments[0].end - 25.5).abs() < 1e-3,
            "stripping the period must not move previous.end, got {:#?}",
            transcription.segments
        );
    }

    #[test]
    fn assembler_does_not_move_current_sentence_body_onto_previous() {
        // Text may cross the slice window; timestamps must stay with the
        // audio that produced them. Consumed = overlap units + following
        // punct only.
        let previous = "周末的时候，我。";
        let current = "的时候，我通常会读书或者看一部电影，放松一下。今天天气非常好，";
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 0, 16_000 * 25 + 8_000),
            text: previous.to_string(),
            segments: vec![absolute_segment(previous, 0.0, 25.5, Vec::new())],
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 25, 16_000 * 50 + 8_000),
            text: current.to_string(),
            segments: vec![absolute_segment(current, 0.0, 25.5, Vec::new())],
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments[0].text, "周末的时候，我");
        assert!(
            !transcription.segments[0].text.contains("通常会"),
            "previous must not absorb speech after the slice boundary, got {:#?}",
            transcription.segments[0]
        );
        assert!(
            transcription.segments[1]
                .text
                .contains("通常会读书或者看一部电影，放松一下。"),
            "sentence body must stay on the later slice, got {:#?}",
            transcription.segments[1]
        );
        assert!(
            (transcription.segments[0].end - 25.5).abs() < 1e-3,
            "previous.end must stay 25.5, got {:#?}",
            transcription.segments
        );
        assert!(
            (transcription.segments[1].start - 25.0).abs() < 1e-3,
            "remainder must keep the later slice start, got {:#?}",
            transcription.segments
        );
    }

    #[test]
    fn assembler_joins_origin_longform_golden_slice_texts() {
        let mimo = assemble_three_wordless([
            "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country. 今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的川菜馆吃饭，听说那里的麻婆豆腐特别正宗。周末的时候，我",
            "我通常会读书或者看一部电影放松一下。And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的川菜馆吃饭，听说那里的麻婆豆腐特别正宗。",
            "周末的时候，我通常会读书或者看一部电影放松一下。And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country.",
        ]);
        let firered_aed = assemble_three_wordless([
            "AND SO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU ASK WHAT YOU CAN DO FOR YOUR COUNTRY今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗周末的时候我",
            "我通常会读书或者看一部电影放松一下 AND SO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU ASK WHAT YOU CAN DO FOR YOUR COUNTRY今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗",
            "周末的时候我通常会读书或者看一部电影放松一下 ANDSO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU ASK WHAT YOU CAN DO FOR YOUR COUNTRY",
        ]);
        let firered_llm = assemble_three_wordless([
            "and so my fellow americans ask not what your country can do for you ask what you can do for your country 今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗周末的时候我",
            "我通常会读书或者看一部电影放松一下 and so my fellow americans ask not what your country can do for you ask what you can do for your country 今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗中",
            "周末的时候我通常会读书或者看一部电影放松一下 and so my fellow americans ask not what your country can do for you ask what you can do for your country",
        ]);
        assert_eq!(
            mimo,
            "And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country. 今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的川菜馆吃饭，听说那里的麻婆豆腐特别正宗。周末的时候，我通常会读书或者看一部电影放松一下。And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.今天天气非常好，我打算和朋友们一起去公园散步。晚上我们还计划去一家新开的川菜馆吃饭，听说那里的麻婆豆腐特别正宗。周末的时候，我通常会读书或者看一部电影放松一下。And so, my fellow Americans, ask not what your country can do for you. Ask what you can do for your country."
        );
        assert_eq!(
            firered_aed,
            "AND SO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU ASK WHAT YOU CAN DO FOR YOUR COUNTRY今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗周末的时候我通常会读书或者看一部电影放松一下 AND SO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU ASK WHAT YOU CAN DO FOR YOUR COUNTRY今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗周末的时候我通常会读书或者看一部电影放松一下 ANDSO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU ASK WHAT YOU CAN DO FOR YOUR COUNTRY"
        );
        assert_eq!(
            firered_llm,
            "and so my fellow americans ask not what your country can do for you ask what you can do for your country 今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗周末的时候我通常会读书或者看一部电影放松一下 and so my fellow americans ask not what your country can do for you ask what you can do for your country 今天天气非常好我打算和朋友们一起去公园散步晚上我们还计划去一家新开的川菜馆吃饭听说那里的麻婆豆腐特别正宗中周末的时候我通常会读书或者看一部电影放松一下 and so my fellow americans ask not what your country can do for you ask what you can do for your country"
        );
    }

    #[test]
    fn assembler_stitches_single_cjk_char_when_windows_time_overlap() {
        // firered / mimo goldens on the same fixture: "...我" + "我通常会..."
        let transcription =
            assemble_wordless_overlap("周末的时候，我", "我通常会读书或者看一部电影放松一下。");
        assert_eq!(
            transcription.text,
            "周末的时候，我通常会读书或者看一部电影放松一下。"
        );
    }

    #[test]
    fn assembler_keeps_short_abutting_repetition_without_time_overlap() {
        // Two-unit prefix shared by abutting complete slices must not stitch.
        // Distinct audio must preserve both utterances.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 0, 16_000),
            text: "今天好".to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000, 32_000),
            text: "今天坏".to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.text, "今天好今天坏");
    }

    #[test]
    fn assembler_drops_leading_orphan_contained_in_previous_suffix() {
        // 50.5s qwen shape: next slice re-reads a tail-anchored prefix
        // "吃饭。听说…正宗。" (15 units ≥ 2), then continues.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 0, 16_000 * 50 + 8_000),
            text: "晚上我们还计划去一家新开的川菜馆吃饭。听说那里的麻婆豆腐特别正宗。".to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        assembler.push_slice_result(SliceTranscript { diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 50, 16_000 * 69),
            text: "吃饭。听说那里的麻婆豆腐特别正宗。周末的时候，我通常会读书或者看一部电影，放松一下。".to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let (transcription, stats) = assembler.into_parts();
        assert!(
            !transcription.text.contains("吃饭。吃饭")
                && transcription
                    .text
                    .matches("听说那里的麻婆豆腐特别正宗")
                    .count()
                    == 1,
            "leading 吃饭。 plus the re-read sentence must be dropped, got {:?}",
            transcription.text
        );
        assert!(
            transcription
                .text
                .contains("周末的时候，我通常会读书或者看一部电影，放松一下。"),
            "continuation after the re-read must stay, got {:?}",
            transcription.text
        );
        assert!(
            !transcription
                .segments
                .iter()
                .any(|segment| segment.text.trim() == "吃饭。"),
            "isolated 吃饭。 cue must not survive, got {:#?}",
            transcription.segments
        );
        assert!(
            stats.duplicate_merge_count >= 1,
            "leading re-read trim must count, got {stats:?}"
        );
    }

    #[test]
    fn assembler_stitches_partial_suffix_char_re_read() {
        // moss shape at the same seam: "...吃饭" + "饭，听说..."
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 0, 16_000 * 50 + 8_000),
            text: "晚上我们还计划去一家新开的川菜馆吃饭".to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 50, 16_000 * 69),
            text: "饭，听说那里的麻婆豆腐特别正宗。".to_string(),
            segments: Vec::new(),
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(
            transcription.text.replace(' ', ""),
            "晚上我们还计划去一家新开的川菜馆吃饭，听说那里的麻婆豆腐特别正宗。"
        );
    }

    #[test]
    fn assembler_keeps_wo_when_new_sentence_starts_with_wo() {
        let transcription = assemble_wordless_overlap(
            "今天天气非常好，我打算和朋友们一起去公园散步。",
            "我觉得晚上会下雨。",
        );
        assert!(
            transcription.text.contains("我觉得晚上会下雨"),
            "new-sentence 我 must stay, got {:?}",
            transcription.text
        );
        assert!(!transcription.text.contains("散步。觉得"));
    }

    #[test]
    fn assembler_keeps_jintian_when_it_is_not_the_previous_tail() {
        let transcription = assemble_wordless_overlap("我们今天去公园散步。", "今天晚上吃什么？");
        assert!(
            transcription.text.contains("今天晚上吃什么"),
            "new-sentence 今天 must stay, got {:?}",
            transcription.text
        );
    }

    #[test]
    fn assembler_keeps_english_head_word_that_is_not_the_previous_tail() {
        let transcription = assemble_wordless_overlap(
            "and so my fellow americans ask not what your country can do for you",
            "and then we all went home",
        );
        assert!(
            transcription.text.contains("and then we all went home"),
            "English head-word must stay, got {:?}",
            transcription.text
        );
        assert!(!transcription.text.contains("for you then"));
    }

    #[test]
    fn assembler_does_not_glue_digit_strings_at_a_shared_numeral() {
        let transcription = assemble_wordless_overlap("电话是一三八", "八零零一二三四");
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.text, "电话是一三八八零零一二三四");
    }

    #[test]
    fn assembler_does_not_eat_reduplicated_thanks() {
        let transcription = assemble_wordless_overlap("非常感谢", "谢谢大家");
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(transcription.text, "非常感谢谢谢大家");
    }

    #[test]
    fn assembler_keeps_worded_adjacent_segments_in_the_same_slice() {
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default());
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 0, 16_000 * 6),
            text: "that is how it ended in the end in the end we all agreed".to_string(),
            segments: vec![
                absolute_segment(
                    "that is how it ended in the end",
                    0.0,
                    3.0,
                    vec![
                        word("that", 0.0, 0.3),
                        word("is", 0.3, 0.5),
                        word("how", 0.5, 0.8),
                        word("it", 0.8, 1.0),
                        word("ended", 1.0, 1.5),
                        word("in", 1.6, 1.8),
                        word("the", 1.8, 2.1),
                        word("end", 2.1, 3.0),
                    ],
                ),
                absolute_segment(
                    "in the end we all agreed",
                    3.0,
                    6.0,
                    vec![
                        word("in", 3.0, 3.2),
                        word("the", 3.2, 3.4),
                        word("end", 3.4, 3.8),
                        word("we", 3.8, 4.1),
                        word("all", 4.1, 4.5),
                        word("agreed", 4.5, 6.0),
                    ],
                ),
            ],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let transcription = assembler.into_transcription();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(
            transcription.segments[0].text,
            "that is how it ended in the end"
        );
        assert_eq!(transcription.segments[1].text, "in the end we all agreed");
        assert_eq!(transcription.segments[0].words.len(), 8);
        assert_eq!(transcription.segments[1].words.len(), 6);
    }

    #[test]
    fn normalize_words_keeps_ascii_fold_and_splits_cjk() {
        assert_eq!(normalize_words("don't"), vec!["dont".to_string()]);
        assert_eq!(normalize_words("twenty-one"), vec!["twentyone".to_string()]);
        assert_eq!(normalize_words("café"), vec!["caf".to_string()]);
        assert_eq!(
            normalize_words("今天好"),
            vec!["今".to_string(), "天".to_string(), "好".to_string()]
        );
    }

    fn a_side_terms(
        committed: (&str, f32, f32, f32),
        head: (&str, f32, f32, f32),
        previous_end: f32,
    ) -> bool {
        seam_a_side_trust_flip_should_drop(
            &word_conf(committed.0, committed.1, committed.2, committed.3),
            &word_conf(head.0, head.1, head.2, head.3),
            previous_end,
            Some(1.7),
        )
    }

    #[test]
    fn a_side_terms_drops_lobster_thing_for_stingray() {
        // Recon row #3: thing. [354.0155-354.4] @0.233 vs stingray.
        // [354.209-355.25] @0.924, seam 354.4. Truth stingray [354.00-354.78].
        assert!(a_side_terms(
            ("thing.", 354.0155, 354.4, 0.233),
            ("stingray.", 354.20898, 355.25, 0.924),
            354.4
        ));
    }

    #[test]
    fn a_side_terms_drops_thriller_teeth_for_between() {
        // Recon row #4: teeth. [27.87-28.04] @0.511 vs between [27.918-28.341]
        // @0.96, seam 28.05. Truth between [27.85-28.30].
        assert!(a_side_terms(
            ("teeth.", 27.869999, 28.039999, 0.511),
            ("between", 27.918, 28.341, 0.96),
            28.05
        ));
    }

    #[test]
    fn a_side_terms_drops_bibi_ap_fragment_for_a() {
        // bibi seam 153.0: "ap-" [152.901-152.970] @0.125 is the A-side cut
        // fragment; "a" [152.878-153.038] @0.999 is the B-side whole reading
        // of the same slot (truth "a"). The head reaches only 0.038 s past the
        // cut, so the old fixed past-cut margin rejected it; its window does
        // cover the fragment and overlap it for the fragment's full width.
        assert!(a_side_terms(
            ("ap-", 152.901, 152.970, 0.125),
            ("a", 152.878, 153.038, 0.999),
            153.0
        ));
    }

    #[test]
    fn a_side_terms_drops_rye_does_for_is() {
        // rye seam 229.0: "does" [228.681-229.0] @0.492 vs "is"
        // [228.797-229.036] @0.977; truth is "is". The head's 0.036 s past-cut
        // reach is below the old margin, but it overlaps 0.203 s of the
        // committed window and is the certain reading.
        assert!(a_side_terms(
            ("does", 228.681, 229.0, 0.492),
            ("is", 228.797, 229.036, 0.977),
            229.0
        ));
    }

    #[test]
    fn a_side_terms_keeps_lobster_lippers_near_miss() {
        // Recon row #1: Lippers @0.59 vs flipping. @0.707. The head is not
        // certain, so the one-letter near-miss with its truth counterpart
        // correctly placed must stay.
        assert!(!a_side_terms(
            ("Lippers", 250.26375, 251.2, 0.59),
            ("flipping.", 250.73999, 251.823, 0.707),
            251.2
        ));
    }

    #[test]
    fn a_side_terms_drops_lobster_progen_broken_cap_pinned_head() {
        // Recon row #2: progen. @0.347, cut-clamped and deeply uncertain,
        // vs broken. @0.818 (cap-pinned 1.6s) whose stretched window
        // fully covers the fragment. The deeply uncertain fragment's audio
        // is already claimed by the clearly better head, so the fragment
        // is a duplicate slot decode and must go; keeping both is the
        // overlapping-word seam error.
        assert!(a_side_terms(
            ("progen.", 330.1515, 330.85, 0.347),
            ("broken.", 330.096, 331.696, 0.818),
            330.85
        ));
    }

    #[test]
    fn a_side_terms_keeps_vy_both_correct() {
        // Recon row #5: being @0.991 vs done? @0.732. Both tokens correct;
        // the committed word is certain and owns its audio, the head starts
        // past the cut and the committed word runs past it.
        assert!(!a_side_terms(
            ("being", 376.39, 376.86353, 0.991),
            ("done?", 376.76352, 377.92, 0.732),
            376.45
        ));
    }

    #[test]
    fn assembler_drops_a_side_misdecoded_tail_lobster_shape() {
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_max_word_span_original_seconds(Some(1.7));
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 354 + 6_400),
            text: "Here's my thing.".to_string(),
            segments: vec![absolute_segment(
                "Here's my thing.",
                352.9,
                354.4,
                vec![
                    word_conf("Here's", 352.98, 353.797, 0.477),
                    word_conf("my", 353.69702, 354.1155, 0.448),
                    word_conf("thing.", 354.0155, 354.4, 0.233),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 354 + 6_400, 16_000 * 382 + 4_000),
            text: "stingray. There goes".to_string(),
            segments: vec![absolute_segment(
                "stingray. There goes",
                354.20898,
                356.7,
                vec![
                    word_conf("stingray.", 354.20898, 355.25, 0.924),
                    word_conf("There", 355.57, 356.387, 0.781),
                    word_conf("goes", 356.287, 356.611, 0.841),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert!(
            !transcription.segments[0].text.contains("thing"),
            "the mis-decoded tail must go, got {:?}",
            transcription.segments[0]
        );
        assert_eq!(transcription.segments[0].text, "Here's my");
        assert_eq!(
            transcription.segments[0].words.len(),
            2,
            "only the tail word window goes, got {:#?}",
            transcription.segments[0]
        );
        assert!(
            transcription.segments[1].text.starts_with("stingray."),
            "the whole-word head must survive, got {:?}",
            transcription.segments[1].text
        );
        assert_eq!(stats.duplicate_merge_count, 1);
    }

    #[test]
    fn assembler_drops_a_side_misdecoded_tail_thriller_shape() {
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_max_word_span_original_seconds(Some(1.7));
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 28 + 800),
            text: "wipe your teeth.".to_string(),
            segments: vec![absolute_segment(
                "wipe your teeth.",
                27.5,
                28.05,
                vec![
                    word_conf("wipe", 27.575998, 27.893, 0.918),
                    word_conf("your", 27.793, 27.97, 0.441),
                    word_conf("teeth.", 27.869999, 28.039999, 0.511),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 28 + 800, 16_000 * 54 + 9_600),
            text: "between the eyes.".to_string(),
            segments: vec![absolute_segment(
                "between the eyes.",
                27.918,
                29.6,
                vec![
                    word_conf("between", 27.918, 28.341, 0.96),
                    word_conf("the", 28.241, 28.772999, 0.648),
                    word_conf("eyes.", 28.672998, 29.5355, 0.72),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(
            transcription.segments[0].text, "wipe",
            "the cascade drops teeth. and the exposed your, stopping at certain wipe, got {:?}",
            transcription.segments[0].text
        );
        assert!(
            transcription.segments[1].text.starts_with("between"),
            "the whole-word head must survive, got {:?}",
            transcription.segments[1].text
        );
        assert_eq!(stats.duplicate_merge_count, 1);
    }

    #[test]
    fn assembler_keeps_a_side_tail_when_head_uncertain() {
        // Row #1 end-to-end: the head never reaches the certainty floor, so
        // the near-miss tail stays even though the geometry overlaps.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_max_word_span_original_seconds(Some(1.7));
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 251 + 3_200),
            text: "snapper Lippers".to_string(),
            segments: vec![absolute_segment(
                "snapper Lippers",
                249.4,
                251.2,
                vec![
                    word_conf("snapper", 249.44841, 250.36374, 0.981),
                    word_conf("Lippers", 250.26375, 251.2, 0.59),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 251 + 3_200, 16_000 * 277 + 12_000),
            text: "flipping. Ooh-ah.".to_string(),
            segments: vec![absolute_segment(
                "flipping. Ooh-ah.",
                250.73999,
                253.0,
                vec![
                    word_conf("flipping.", 250.73999, 251.823, 0.707),
                    word_conf("Ooh-ah.", 251.72299, 252.97667, 0.953),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(stats.duplicate_merge_count, 0);
        assert!(
            transcription.segments[0].text.contains("Lippers"),
            "the near-miss tail must stay, got {:?}",
            transcription.segments[0].text
        );
        assert!(
            transcription.segments[1].text.starts_with("flipping."),
            "the head must stay too, got {:?}",
            transcription.segments[1].text
        );
    }

    #[test]
    fn assembler_drops_a_side_tail_when_head_cap_pinned_but_covering() {
        // Row #2 end-to-end: both-out confab whose head is a 1.6s stretched
        // artifact, but whose window fully covers the deeply uncertain cut
        // fragment. The fragment is duplicate coverage of one decoded slot
        // and must be eaten; the cap-pinned head keeps its read.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_max_word_span_original_seconds(Some(1.7));
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 330 + 13_600),
            text: "Everybody's progen.".to_string(),
            segments: vec![absolute_segment(
                "Everybody's progen.",
                329.3,
                330.85,
                vec![
                    word_conf("Everybody's", 329.34, 330.2515, 0.978),
                    word_conf("progen.", 330.1515, 330.85, 0.347),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 330 + 13_600, 16_000 * 354 + 6_400),
            text: "broken. Picking".to_string(),
            segments: vec![absolute_segment(
                "broken. Picking",
                330.096,
                333.0,
                vec![
                    word_conf("broken.", 330.096, 331.696, 0.818),
                    word_conf("Picking", 332.35, 332.5535, 0.451),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(stats.duplicate_merge_count, 1);
        assert!(
            !transcription.segments[0].text.contains("progen"),
            "the duplicate slot fragment must go, got {:?}",
            transcription.segments[0].text
        );
        assert_eq!(transcription.segments[0].text, "Everybody's");
        assert!(
            transcription.segments[1].text.starts_with("broken."),
            "the covering head must stay, got {:?}",
            transcription.segments[1].text
        );
    }

    #[test]
    fn assembler_keeps_a_side_tail_when_committed_certain() {
        // Row #5 end-to-end: both tokens correct, committed certain. The
        // certain reading owns its audio.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_max_word_span_original_seconds(Some(1.7));
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 376 + 7_200),
            text: "to being".to_string(),
            segments: vec![absolute_segment(
                "to being",
                375.5,
                376.45,
                vec![
                    word_conf("to", 375.539, 376.059, 0.995),
                    word_conf("being", 376.39, 376.86353, 0.991),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 376 + 7_200, 16_000 * 390),
            text: "done? I".to_string(),
            segments: vec![absolute_segment(
                "done? I",
                376.76352,
                379.3,
                vec![
                    word_conf("done?", 376.76352, 377.92, 0.732),
                    word_conf("I", 378.30002, 379.252, 0.74),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(stats.duplicate_merge_count, 0);
        assert!(
            transcription.segments[0].text.contains("being"),
            "the certain tail must stay, got {:?}",
            transcription.segments[0].text
        );
    }

    #[test]
    fn assembler_cascades_a_side_drop_through_stacked_fragments() {
        // Thriller end-to-end with the real three-word tail: dropping
        // `teeth.` exposes `your` (also uncertain, inside `between`'s audio),
        // which the same predicate drops; `wipe` (certain, ending clearly
        // before the cut) stops the walk.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_max_word_span_original_seconds(Some(1.7));
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 28 + 800),
            text: "wipe your teeth.".to_string(),
            segments: vec![absolute_segment(
                "wipe your teeth.",
                27.5,
                28.05,
                vec![
                    word_conf("wipe", 27.575998, 27.893, 0.918),
                    word_conf("your", 27.793, 27.97, 0.441),
                    word_conf("teeth.", 27.869999, 28.039999, 0.511),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 28 + 800, 16_000 * 54 + 9_600),
            text: "between the eyes.".to_string(),
            segments: vec![absolute_segment(
                "between the eyes.",
                27.918,
                29.6,
                vec![
                    word_conf("between", 27.918, 28.341, 0.96),
                    word_conf("the", 28.241, 28.772999, 0.648),
                    word_conf("eyes.", 28.672998, 29.5355, 0.72),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, stats) = assembler.into_parts();
        assert_eq!(transcription.segments.len(), 2);
        assert_eq!(
            transcription.segments[0].text, "wipe",
            "both stacked fragments must go, the certain word stays, got {:?}",
            transcription.segments[0].text
        );
        assert_eq!(transcription.segments[0].words.len(), 1);
        assert!(
            transcription.segments[1].text.starts_with("between"),
            "the whole-word head must survive, got {:?}",
            transcription.segments[1].text
        );
        assert_eq!(stats.duplicate_merge_count, 1);
    }

    #[test]
    fn assembler_stops_a_side_cascade_at_non_overlapping_word() {
        // Lobster end-to-end: `thing.` goes, but `my` ends before the head
        // begins, so the walk stops after one word.
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_max_word_span_original_seconds(Some(1.7));
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(0, 16_000 * 354 + 6_400),
            text: "Here's my thing.".to_string(),
            segments: vec![absolute_segment(
                "Here's my thing.",
                352.9,
                354.4,
                vec![
                    word_conf("Here's", 352.98, 353.797, 0.477),
                    word_conf("my", 353.69702, 354.1155, 0.448),
                    word_conf("thing.", 354.0155, 354.4, 0.233),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: slice(16_000 * 354 + 6_400, 16_000 * 382 + 4_000),
            text: "stingray. There goes".to_string(),
            segments: vec![absolute_segment(
                "stingray. There goes",
                354.20898,
                356.7,
                vec![
                    word_conf("stingray.", 354.20898, 355.25, 0.924),
                    word_conf("There", 355.57, 356.387, 0.781),
                    word_conf("goes", 356.287, 356.611, 0.841),
                ],
            )],
            time_domain: SegmentTimeDomain::AbsoluteOriginal,
        });
        let (transcription, _) = assembler.into_parts();
        assert_eq!(
            transcription.segments[0].text, "Here's my",
            "the walk must stop at the non-overlapping word, got {:?}",
            transcription.segments[0].text
        );
    }

    #[test]
    fn longest_common_window_is_quadratic_for_200_units() {
        let left: Vec<String> = (0..200).map(|index| format!("t{index}")).collect();
        let mut right = left.clone();
        right.rotate_left(40);
        let started = std::time::Instant::now();
        let overlap = longest_common_window_len(&left, &right);
        let elapsed = started.elapsed();
        assert_eq!(overlap, 160);
        assert!(
            elapsed.as_millis() < 200,
            "LCW of 200 units must stay well under 200ms, took {elapsed:?}"
        );
    }

    #[test]
    fn clamped_seam_preserves_repetition_numbers_and_speaker_changes() {
        for (last, other, clamped) in [
            ("下", false, false),
            ("é", false, true),
            ("下", true, true),
            ("八", false, true),
        ] {
            let start = if clamped { 1.0 } else { 0.9 };
            let mut previous = absolute_segment(
                &format!("放松{last}"),
                0.0,
                1.0,
                vec![
                    word("放", 0.5, 0.7),
                    word("松", 0.7, 0.8),
                    word(last, start, 1.0),
                ],
            );
            let mut current = absolute_segment(
                &format!("{last}。"),
                1.01,
                2.0,
                vec![word(last, 1.01, 1.05), word("。", 1.06, 1.1)],
            );
            if other {
                previous.speaker = Some("first".into());
                current.speaker = Some("second".into());
            }
            assert!(!discard_clamped_duplicate(&mut previous, &current));
        }
    }

    #[test]
    fn assembler_preserves_native_words_on_stitched_overlap() {
        let previous = "放松一下。 Ask not what your country can do for you.";
        let current = "Ask not what your country can do for you. 今天天气非常好";
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_approximate_word_timestamps(false);
        let prev_words = interpolated_words(previous, 0.0, 20.0);
        let prev_word_count = prev_words.len();
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(0, 0, 16_000 * 20),
            text: previous.into(),
            segments: vec![absolute_segment(previous, 0.0, 20.0, prev_words)],
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let curr_words = interpolated_words(current, 0.0, 20.0);
        assembler.push_slice_result(SliceTranscript {
            diarization: Vec::new(),
            slice: energy_slice(1, 16_000 * 18, 16_000 * 38),
            text: current.into(),
            segments: vec![absolute_segment(current, 0.0, 20.0, curr_words)],
            time_domain: SegmentTimeDomain::RelativeToSliceContent,
        });
        let out = assembler.into_transcription();
        assert_eq!(out.segments.len(), 2);
        assert_eq!(out.segments[0].text, previous);
        assert_eq!(
            out.segments[0].words.len(),
            prev_word_count,
            "native words in previous segment must not be dropped during seam stitch"
        );
        assert_eq!(out.segments[1].text, "今天天气非常好");
    }

    #[test]
    fn repeated_native_sentence_after_input_end_survives_shared_padding() {
        // Fork seam rule (see `apply_suffix_prefix_stitch`'s past-previous-end
        // veto): a phrase that BEGINS after the previous segment's end is new
        // audio the previous slice never transcribed, even when the previous
        // input was padded over it. Both copies therefore survive; upstream's
        // simpler stitch dedupes the padded case by input overlap alone.
        for extra_padding in [0, 16_000] {
            let mut assembler =
                TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                    .with_approximate_word_timestamps(false);
            let text = "Ask not what your country can do for you.";
            for (index, start, onset) in [(0, 0, 1.0), (1, 10, 1.5)] {
                let mut slice = energy_slice(index, start * 16_000, (start + 11) * 16_000);
                slice.content_start_sample += 4_000;
                slice.content_end_sample -= 4_000;
                if index == 0 {
                    slice.end_sample += extra_padding;
                }
                assembler.push_slice_result(SliceTranscript {
                    diarization: Vec::new(),
                    slice,
                    text: text.into(),
                    segments: vec![absolute_segment(
                        text,
                        0.0,
                        11.0,
                        interpolated_words(text, onset, 10.9),
                    )],
                    time_domain: SegmentTimeDomain::RelativeToSliceInput,
                });
            }
            let out = assembler.into_transcription();
            assert_eq!(out.text.matches("Ask not").count(), 2);
            assert!(out.segments[1].words[0].start > out.segments[0].end);
        }
    }

    #[test]
    fn assembler_keeps_timed_character_over_clamped_flush_at_a_native_seam() {
        for (delay, punctuation) in [(0.00264, "，"), (0.0428, "")] {
            let mut assembler =
                TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                    .with_approximate_word_timestamps(false);
            let mut previous = energy_slice(0, 0, 16_000 * 27);
            previous.content_end_sample -= 4000;
            let mut words = vec![
                word("松", 26.63, 26.67),
                word("一", 26.80, 26.84),
                word("下", 27.0, 27.0),
            ];
            if !punctuation.is_empty() {
                words.push(word(punctuation, 27.0, 27.0))
            }
            let text = format!("松一下{punctuation}");
            assembler.push_slice_result(SliceTranscript {
                diarization: Vec::new(),
                slice: previous,
                text: text.clone(),
                segments: vec![absolute_segment(&text, 0.0, 27.0, words)],
                time_domain: SegmentTimeDomain::RelativeToSliceInput,
            });
            let mut current = energy_slice(1, 16_000 * 26, 16_000 * 50);
            current.content_start_sample += 4000;
            let text = "中医下。 And";
            let words = vec![
                word("中", 0.56, 0.6),
                word("医", 0.72, 0.76),
                word("下", 1.0 + delay, 1.04 + delay),
                word("。", 1.48, 1.52),
                word("And", 1.64, 1.68),
            ];
            assembler.push_slice_result(SliceTranscript {
                diarization: Vec::new(),
                slice: current,
                text: text.into(),
                segments: vec![absolute_segment(text, 0.0, 24.0, words)],
                time_domain: SegmentTimeDomain::RelativeToSliceInput,
            });
            let out = assembler.into_transcription();
            assert_eq!(out.segments[0].text, "松一");
            assert_eq!(out.segments[0].words.len(), 2);
            assert_eq!(out.segments[1].text, "下。 And");
            assert!((out.segments[1].words[0].start - 27.0 - delay).abs() < 0.00001);
            assert_eq!(out.text.matches('下').count(), 1);
        }
    }

    #[test]
    fn assembler_non_repeated_script_keeps_monotonic_times_and_no_duplication() {
        let mut assembler =
            TranscriptAssembler::new(TimelineMap::identity(), SegmentMergePolicy::default())
                .with_approximate_word_timestamps(false);
        let slices = [
            (
                0usize,
                0usize,
                16_000 * 20,
                "各位早上好，我们今天先核对发布清单。",
            ),
            (
                1,
                16_000 * 19,
                16_000 * 40,
                "核对发布清单。 Next we verify Windows GPU signing.",
            ),
            (
                2,
                16_000 * 39,
                16_000 * 60,
                "Windows GPU signing. 最后确认官网缓存和回滚方案。",
            ),
        ];
        for (index, start, end, text) in slices {
            let dur = (end - start) as f32 / 16_000.0;
            assembler.push_slice_result(SliceTranscript {
                diarization: Vec::new(),
                slice: energy_slice(index, start, end),
                text: text.into(),
                segments: vec![absolute_segment(
                    text,
                    0.0,
                    dur,
                    interpolated_words(text, 0.0, dur),
                )],
                time_domain: SegmentTimeDomain::RelativeToSliceContent,
            });
        }
        let out = assembler.into_transcription();
        assert_eq!(out.segments.len(), 3);
        assert_eq!(out.text.matches("核对发布清单").count(), 1);
        assert_eq!(out.text.matches("Windows GPU signing").count(), 1);
        assert!(out.text.contains("各位早上好"));
        assert!(out.text.contains("最后确认官网缓存和回滚方案"));
        for pair in out.segments.windows(2) {
            assert!(pair[0].end >= pair[0].start);
            assert!(pair[1].end >= pair[1].start);
            assert!(pair[1].start >= pair[0].start);
        }
    }
}
