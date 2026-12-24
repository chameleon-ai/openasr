# Model staging note: nemotron-transcribe (Phase 1)

> **Status: STAGED, SOURCE-ONLY. Not a release audit.** This family was
> ported from `main` onto the stock core in phases (see `nemotron-port.md`).
> Phase 1 is the core offline transcription path only. There is **no catalog
> entry** (`release_public` stays unset; nothing is generated into
> `model-registry/`, signed, or published), **no bench evidence** yet, and
> several `main` capabilities are deliberately deferred. Do not treat this
> note as qualification: the qualification flow in
> [model qualification](README.md) has not been run for this family on this
> branch.

| Field | Value |
| --- | --- |
| Family (`arch` identity) | nemotron-transcribe (`nemotron-transcribe-hybrid-moe`, adapter `ggml-family-nemotron-transcribe-runtime-v1`) |
| Models covered | nemotron-3.5-transcribe-30b-a4b (quants as built by the staged merge script; pack source not pinned on this branch) |
| Staged | 2026-12-24, Phase 1 (CPU + FullDevice only) |
| Core version + commit audited | TBD (uncommitted Phase 1 working tree on `nemotron-stock`; first release shipping this family TBD) |
| Bench hardware | None. Phase 1 verification is unit tests only; no real-weight transcription, RTF, RSS or VRAM measurement has been run on this branch. |

## 1. What Phase 1 implements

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
- Pack construction: `tooling/publish-model/scripts/nemotron_transcribe_gguf_to_oasr.py`
  (decoder GGUF + F16 encoder sidecar merge) and the golden reference dumper
  in `tooling/nemotron-reference-dumper/` are staged source-only. No
  `models-publish.toml` entry and no catalog entry were added.

## 2. Phase 1 deviations from `main` (unlock conditions)

| Item | Phase 1 state | Unlock condition |
| --- | --- | --- |
| MTP speculative decoding | Disabled (`MtpResidency::Disabled`, forced in `offload::compute_host_residency`). The `decoder_graph` MTP forward is kept dormant. | Phase 2: re-enable through the shared speculative driver; restore the VRAM-tier residency solver call sites. |
| Hybrid host-weight split | Not ported. Every runtime loads the whole pack device-resident (CPU or FullDevice); admission fails closed on cards smaller than the pack. | Phase 2: stock `HostWeightOffloadSpec` on the load path, wired to the dormant solver in `offload.rs`. |
| Longform slicing | Static 30 s `ScopedSlices` (`slice::SLICE_CAP_SECONDS`) for every window; the runtime-derived memory policy in `slice.rs` is dormant and unit-tested only. | Phase 2: consume `runtime_slice_seconds` with the Hybrid residency work. |
| First-step EOT suppression / repeat-guard relaxation | Stock decode-policy descriptor: `suppression: None`, no relaxation field. Sung-hook slices may trip the default guard earlier; step-zero EOT false negatives are possible on silence/low quants. | Phase 2: shared-driver suppression kind + relaxation field, restoring measured values. |
| Scheduler compute-scratch arena | Not ported; per-shape admission always used. | Phase 2: stock scheduler-memory-owner arena probe. |
| Diarization-only (whole-recording speaker pass) | Deferred; `speaker_stream.rs` not ported, no `diarization_only` request flag on stock. | Phase 3: restore with the public API it serves. |
| Qualifications / catalog | None. | Qualification flow per [README.md](README.md) on real packs and hardware, then a reviewed catalog entry under the `OpenASR/` namespace. |

## 3. Verification run (Phase 1, 2026-12-24)

Measured on this branch (uncommitted), `cargo nextest run`:

- `cargo nextest run -p openasr-core --lib nemotron_transcribe` — 117 passed.
- `cargo nextest run -p openasr-core --lib skipped_dead_weights` — 1 passed
  (dead tensors absent from the loaded weight context).
- `cargo nextest run -p openasr-core --lib` — 4684 passed, 216 skipped, 0 failed.
- `cargo fmt --check`, `cargo clippy -p openasr-core --all-targets -- -D warnings`,
  `cargo xtask family export-inventory` (regenerated
  `tooling/model-family-inventory.v1.json`), and
  `cargo xtask family conformance --profile-id nemotron-transcribe` (structural
  gate; it runs the full core lib suite above).

No real-weight run was performed: the pack is built externally and the
golden oracle is not present in this checkout. Quality, RTF and peak-memory
claims from `main`'s development do **not** carry over to this branch until
re-measured here.
