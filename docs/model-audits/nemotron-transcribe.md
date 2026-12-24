# Model staging note: nemotron-transcribe (Phase 2)

> **Status: STAGED, SOURCE-ONLY. Not a release audit.** This family was
> ported from `main` onto the stock core in phases (see `nemotron-port.md`).
> Phase 2 adds the Hybrid host-weight split, scheduler arena and decode-policy
> relaxations to the Phase 1 core offline transcription path. There is **no catalog
> entry** (`release_public` stays unset; nothing is generated into
> `model-registry/`, signed, or published), with only the §3 smoke evidence
> (no qualification bench), and several `main` capabilities are
> deliberately deferred. Do not treat this
> note as qualification: the qualification flow in
> [model qualification](README.md) has not been run for this family on this
> branch.

| Field | Value |
| --- | --- |
| Family (`arch` identity) | nemotron-transcribe (`nemotron-transcribe-hybrid-moe`, adapter `ggml-family-nemotron-transcribe-runtime-v1`) |
| Models covered | nemotron-3.5-transcribe-30b-a4b (quants as built by the staged merge script; pack source not pinned on this branch) |
| Staged | 2026-12-24 (Phase 1), Phase 2 on top (Hybrid + arena + decode-policy relaxations) |
| Core version + commit audited | TBD (uncommitted Phase 2 working tree on `nemotron-stock`; first release shipping this family TBD) |
| Bench hardware | AMD Radeon RX 6800 XT (16 GiB, gfx1030, ROCm/HIP) + 62 GiB host RAM. Hybrid runs measured on this host (see §3); no CUDA/Metal run, RSS or VRAM measurement has been run on this branch. |

## 1. What Phase 1 + Phase 2 implement

- Dedicated `ArchitectureGraph` executor (`models/nemotron_transcribe/`):
  mel frontend -> PE ASR + Sortformer encoder -> 53-block Mamba-2/Transformer/MoE
  trunk -> shared `Seq2SeqGreedyV0` driver -> verbatim transcript.
- CTC timestamp head and word timestamps (`DecodeInvariant`), in-decoder
  speaker attribution through the same alignment pass, and X->English
  translation via the SALM instruction prompt (no CTC alignment or decode
  recovery for translation).
- Pack ingress through `PackEnvelope`/`PackVerifier` and the family runtime
  contract (`runtime_contract::validate_runtime_pack_contract`).
- Dead-weight skip: pack tensors never consumed by a graph
  (`token_embd.weight`, the MTP drafter's expert tensors when disabled, ...)
  are omitted from the loaded ggml weight context via
  `LoadedWeightSkipSpec` on the stock load path, with the skip fingerprint
  part of the owner-cache key.
- Hybrid host-weight split (Phase 2): `HostWeightOffloadSpec` on the stock
  load path binds VRAM-derived expert tensors into a host-resident WEIGHTS
  buffer (mmap-imported when possible, anonymous copy otherwise) while the
  rest device-copies; the split fingerprint is part of the owner-cache key.
  Applied only on scheduler-backed Hybrid lanes; elsewhere the plan is
  dropped and the load fails closed if a split is still requested.
  Capabilities are now Metal `FULL_DEVICE`, Cuda/Hip/Vulkan `HYBRID`.
- Scheduler compute-scratch arena (Phase 2): one admission at the longest
  expected slice, bound into by later shapes that fit, fail-closed
  (`SchedulerArenaExceeded`) with a single release-and-readmit retry.
- Decode-policy relaxations (Phase 2): `EotFirstStepV0` first-step EOT
  suppression and the `Seq2SeqRepeatGuardRelaxation` (24/24/16 cycles,
  256 extra steps, budget-scaled) in the shared greedy driver.
- Pack construction: `tooling/publish-model/scripts/nemotron_transcribe_gguf_to_oasr.py`
  (decoder GGUF + F16 encoder sidecar merge) and the golden reference dumper
  in `tooling/nemotron-reference-dumper/` are staged source-only. No
  `models-publish.toml` entry and no catalog entry were added.

## 2. Phase 1 deviations from `main` (unlock conditions)

| Item | Phase 2 state | Unlock condition |
| --- | --- | --- |
| MTP speculative decoding | Still disabled by default (solver tiers now feed the loader/skip set, but no speculative driver exists on stock). The `decoder_graph` MTP forward is kept dormant. | Shared speculative driver (separate work); only then re-enable `decode_step_speculative`. |
| Longform slicing | Static 30 s `ScopedSlices` (`slice::SLICE_CAP_SECONDS`); the runtime-derived memory policy in `slice.rs` stays dormant. `ScopedSliceRuntimeCap` was evaluated and deferred: restoring it needs a new descriptor field plus threading a pack tensor index into the production longform-policy call, which stock does not pass. | Follow-up: add the descriptor field and a `..._with_pack` resolver variant, then consume `runtime_slice_seconds`. |
| Diarization-only (whole-recording speaker pass) | Ported (Phase 3): `speaker_stream.rs` + `diarization_only` public API, `--diarization-only` CLI flag, `Transcription.diarization` / `WordTimestamp.speaker`; verified on CPU and HIP. | — |
| Qualifications / catalog | None. | Qualification flow per [README.md](README.md) on real packs and hardware, then a reviewed catalog entry under the `OpenASR/` namespace. |

## 3. Verification run (Phase 2, 2026-12-24)

### Phase 3 — diarization-only (2026-12-24)

- `diarization_only_streams_a_long_recording_without_decoding` (95 s looped JFK, three 40 s windows): passed on CPU (9.3 s, no decode).
- Production CLI on HIP: `--diarization-only` on `ad_iq4_nl` returns `SPEAKER_00` turns with empty text on JFK; the mixed fixture yields two speakers (`SPEAKER_00`/`SPEAKER_01`) across the full recording, serialized under `diarization` in `verbose_json`.

Measured on this branch (uncommitted), `cargo nextest run`:

- `cargo nextest run -p openasr-core --lib nemotron_transcribe` — 117 passed.
- `cargo nextest run -p openasr-core --lib skipped_dead_weights` — 1 passed
  (dead tensors absent from the loaded weight context).
- `cargo nextest run -p openasr-core --lib` — see §8 gate results in the
  Phase 2 change record (full suite green, including the new B1/B3/B5 tests:
  `scheduler_arena_*`, `host_offload_*`, `spec_for_blocks`,
  `spec_for_budget_with_mtp`, relaxation + `EotFirstStepV0` config tests).
- CPU golden (Phase 2 gate): `jfk_transcript_matches_the_oracle_golden`
  against the installed `ad_q2_0_m` pack — passed (26.8 s).

### HIP verification (2026-12-24, debug build, `OPENASR_GGML_BACKEND=gpu`)

The production CLI path on an RX 6800 XT (16 GiB) — the bare unit-test
harness cannot exercise Hybrid because it installs no execution lane, so
this check goes through `native_transcribe`:

- `ad_q2_0_m` (15.2 GiB pack): JFK golden verbatim, 6.7 s inference.
- `ad_iq4_nl` (21.3 GiB pack): JFK golden verbatim, 31.5 s — exceeds VRAM,
  so this only passes via the host-weight split.
- `q8_0` (36.7 GiB pack): 61.8 s; one comma differs from the golden, but
  CPU gives the identical output, so it is quant behavior, not Hybrid
  numerics.
- `--task translate` on `ad_iq4_nl` (`en_zh_mixed.wav`): correct English
  translation. Word timestamps (`--word-timestamps=approximate`, JSON) and
  the multi-slice longform fixture also pass on GPU.

HIP verification surfaced two real bugs, both fixed: `pack_verifier`
rejected GGML types 20 (IQ4_NL) and 42 (Q2_0) at ingress, and the forced
segmentation word timestamps broke translate requests (now exempt, as on
`main`). Quality, RTF and peak-memory claims from `main`'s development do
**not** carry over to this branch until re-measured here; no CUDA or Metal
run has been performed.
