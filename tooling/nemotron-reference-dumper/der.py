#!/usr/bin/env python3
"""Diarization error rate (DER) for nemotron-transcribe speaker turns.

Reference: an RTTM file (the AMI-diarization-setup convention the reference's
AMI fixture derives from), or a reference transcript JSON carrying per-word
``speaker`` ids. Hypothesis: an RTTM file or an OpenASR verbose_json
transcript whose ``diarization`` array carries
``{speaker, start, end, overlap}`` turns.

The scoring conventions are fixed here on purpose -- DER numbers are not
comparable across conventions:

- 10 ms frames over the union of both timelines.
- A 0.25 s collar around every reference speaker boundary (onset and offset)
  is excluded from scoring, matching ``md-eval``/``dscore`` defaults.
- Overlap is scored (no ``--ignore-overlap``): frames with several reference
  speakers count several times towards the reference total, and a hypothesis
  that only covers one of them is wrong on the others.
- ``DER = (miss + false alarm + speaker error) / total reference speech``,
  where speaker error is measured after the optimal one-to-one global mapping
  between reference and hypothesis speakers (exact assignment; the model has
  at most 8 channels).

Usage:
    python3 der.py --rttm reference.rttm --turns hypothesis.json
    python3 der.py --rttm reference.rttm --turns hypothesis.rttm --json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys


FRAME_SECONDS = 0.01
COLLAR_SECONDS = 0.25


def read_rttm(path: str) -> list[tuple[float, float, str]]:
    turns = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if not parts or parts[0] != "SPEAKER":
                continue
            start = float(parts[3])
            duration = float(parts[4])
            speaker = parts[7]
            if duration > 0.0:
                turns.append((start, start + duration, speaker))
    return turns


def read_reference(path: str) -> list[tuple[float, float, str]]:
    """RTTM, or a reference transcript JSON with per-word ``speaker`` ids."""
    with open(path, encoding="utf-8") as handle:
        head = handle.read(64)
    if head.lstrip().startswith("SPEAKER"):
        return read_rttm(path)
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    return words_to_turns(path, document)


def words_to_turns(path: str, document: dict) -> list[tuple[float, float, str]]:
    words = document.get("words")
    if words is None:
        raise SystemExit(f"{path}: JSON has neither 'diarization' nor 'words'")
    # A per-word timeline must be coalesced into turns before collaring:
    # a 0.25 s collar around every word edge would exclude most short words.
    turns: list[list] = []
    for word in words:
        if word.get("speaker") is None:
            continue
        start, end = float(word["start"]), float(word["end"])
        if end <= start:
            continue
        speaker = f"spk{word['speaker']}"
        if turns and turns[-1][2] == speaker and start <= turns[-1][1] + 0.3:
            turns[-1][1] = max(turns[-1][1], end)
        else:
            turns.append([start, end, speaker])
    return [(start, end, speaker) for start, end, speaker in turns]


def read_turns(path: str) -> list[tuple[float, float, str]]:
    with open(path, encoding="utf-8") as handle:
        head = handle.read(64)
    if head.lstrip().startswith("SPEAKER"):
        return read_rttm(path)
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    turns = document.get("diarization")
    if turns is None:
        return words_to_turns(path, document)
    out = []
    for turn in turns:
        start = float(turn["start"])
        end = float(turn["end"])
        if end > start:
            out.append((start, end, str(turn["speaker"])))
    return out


def active_masks(
    turns: list[tuple[float, float, str]], frames: int
) -> tuple[dict[str, bytearray], bytearray]:
    masks: dict[str, bytearray] = {}
    any_active = bytearray(frames)
    for start, end, speaker in turns:
        mask = masks.setdefault(speaker, bytearray(frames))
        first = max(0, int(math.floor(start / FRAME_SECONDS)))
        last = min(frames, int(math.ceil(end / FRAME_SECONDS)))
        for frame in range(first, last):
            mask[frame] = 1
            any_active[frame] = 1
    return masks, any_active


def collar_excluded(
    turns: list[tuple[float, float, str]], frames: int
) -> bytearray:
    excluded = bytearray(frames)
    radius = int(round(COLLAR_SECONDS / FRAME_SECONDS))
    for start, end, _ in turns:
        for edge in (start, end):
            center = int(round(edge / FRAME_SECONDS))
            for frame in range(max(0, center - radius), min(frames, center + radius + 1)):
                excluded[frame] = 1
    return excluded


def optimal_mapping(
    ref_labels: list[str], hyp_labels: list[str], pair_counts: dict[tuple[str, str], int]
) -> dict[str, str]:
    """Maximum-overlap one-to-one assignment (Hungarian, O(n^3)).

    Brute force is factorial in the number of predicted labels, which explodes
    on an over-split in-decoder transcript (tens of labels); the reference
    side is at most 8 speakers.
    """
    if not hyp_labels:
        return {}
    n, m = len(ref_labels), len(hyp_labels)
    size = max(n, m)
    cost = [[0.0] * size for _ in range(size)]
    for i in range(n):
        for j in range(m):
            cost[i][j] = -float(pair_counts.get((ref_labels[i], hyp_labels[j]), 0))
    # Hungarian algorithm for the minimum-cost perfect matching on the padded
    # square matrix (cv-style potentials).
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    p = [0] * (size + 1)
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, size + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(size + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    mapping: dict[str, str] = {}
    for j in range(1, size + 1):
        if p[j] and p[j] <= n and j <= m:
            mapping[ref_labels[p[j] - 1]] = hyp_labels[j - 1]
    return mapping


def score(
    reference: list[tuple[float, float, str]],
    hypothesis: list[tuple[float, float, str]],
) -> dict[str, float]:
    if not reference:
        raise SystemExit("reference has no speaker turns")
    duration = max([end for _, end, _ in reference] + [0.0])
    if hypothesis:
        duration = max(duration, max(end for _, end, _ in hypothesis))
    frames = int(math.ceil(duration / FRAME_SECONDS)) + 1
    ref_masks, ref_any = active_masks(reference, frames)
    hyp_masks, hyp_any = active_masks(hypothesis, frames)
    excluded = collar_excluded(reference, frames)

    total_ref = 0
    miss = 0
    false_alarm = 0
    both = 0
    pair_counts: dict[tuple[str, str], int] = {}
    for frame in range(frames):
        if excluded[frame]:
            continue
        ref_speakers = [s for s, mask in ref_masks.items() if mask[frame]]
        hyp_speakers = [s for s, mask in hyp_masks.items() if mask[frame]]
        total_ref += len(ref_speakers)
        if not ref_speakers:
            if hyp_speakers:
                false_alarm += 1
            continue
        if not hyp_speakers:
            miss += len(ref_speakers)
            continue
        both += len(ref_speakers)
        for ref in ref_speakers:
            for hyp in hyp_speakers:
                pair_counts[(ref, hyp)] = pair_counts.get((ref, hyp), 0) + 1

    ref_labels = sorted(ref_masks)
    hyp_labels = sorted(hyp_masks)
    mapping = optimal_mapping(ref_labels, hyp_labels, pair_counts)
    matched = sum(pair_counts.get((ref, hyp), 0) for ref, hyp in mapping.items())
    speaker_error = both - matched
    der = (miss + false_alarm + speaker_error) / total_ref if total_ref else 0.0
    # Section 10.2 of nemotron-diarize.md: DER is computed after the best
    # global mapping, which hides identity fragmentation. Report the
    # splitting evidence next to it.
    purity: list[float] = []
    for mask in hyp_masks.values():
        total = sum(mask)
        if not total:
            continue
        best = max(
            (sum(1 for f in range(frames) if mask[f] and ref[f]) for ref in ref_masks.values()),
            default=0,
        )
        purity.append(best / total)
    labels_per_ref: list[int] = []
    for mask in ref_masks.values():
        total = sum(mask)
        if not total:
            continue
        labels_per_ref.append(
            sum(
                1
                for hyp in hyp_masks.values()
                if sum(1 for f in range(frames) if hyp[f] and mask[f]) >= 0.05 * total
            )
        )
    overlap_seconds = (
        lambda masks: sum(
            1 for f in range(frames) if sum(m[f] for m in masks.values()) > 1
        )
        * FRAME_SECONDS
    )
    return {
        "der": der,
        "miss": miss / total_ref if total_ref else 0.0,
        "false_alarm": false_alarm / total_ref if total_ref else 0.0,
        "speaker_error": speaker_error / total_ref if total_ref else 0.0,
        "total_reference_frames": float(total_ref),
        "reference_speakers": float(len(ref_labels)),
        "hypothesis_speakers": float(len(hyp_labels)),
        "speaker_count_ratio": (
            len(hyp_labels) / len(ref_labels) if ref_labels else 0.0
        ),
        "mean_hypothesis_purity": (sum(purity) / len(purity)) if purity else 0.0,
        "mean_labels_per_reference_speaker": (
            sum(labels_per_ref) / len(labels_per_ref) if labels_per_ref else 0.0
        ),
        "max_labels_per_reference_speaker": float(max(labels_per_ref, default=0)),
        "reference_overlap_seconds": overlap_seconds(ref_masks),
        "hypothesis_overlap_seconds": overlap_seconds(hyp_masks),
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rttm",
        "--reference",
        dest="rttm",
        required=True,
        help="reference RTTM, or a transcript JSON with per-word speaker ids",
    )
    parser.add_argument(
        "--turns",
        required=True,
        help="hypothesis: RTTM or OpenASR verbose_json with 'diarization'",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON")
    args = parser.parse_args(argv)

    reference = read_reference(args.rttm)
    hypothesis = read_turns(args.turns)
    result = score(reference, hypothesis)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            "DER {der:.4}  miss {miss:.4}  false-alarm {false_alarm:.4}  "
            "speaker-error {speaker_error:.4}  "
            "(ref spk {reference_speakers:.0}, hyp spk {hypothesis_speakers:.0}, "
            "ratio {speaker_count_ratio:.2}, purity {mean_hypothesis_purity:.2}, "
            "labels/ref-spk mean {mean_labels_per_reference_speaker:.1} "
            "max {max_labels_per_reference_speaker:.0}, "
            "overlap ref {reference_overlap_seconds:.1f}s hyp "
            "{hypothesis_overlap_seconds:.1f}s, "
            "ref frames {total_reference_frames:.0})".format(**result)
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
