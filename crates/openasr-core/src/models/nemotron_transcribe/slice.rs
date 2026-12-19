//! Longform slice length for nemotron-transcribe: a 30 s quality cap narrowed
//! further by detected device memory where memory is the binding constraint.
//!
//! The PE encoder runs full (bidirectional) flash attention over every mel
//! frame of a slice, so its graph scratch grows ~linearly with slice length:
//! measured on the discrete card at 1.70 GiB for 11 s (`jfk`) and 13.6 GiB for
//! 88 s. The memory-derived bound therefore still matters on 10/12/16 GB cards,
//! where it cuts the slice below 30 s so GPU inference can be admitted.
//!
//! Above that floor, longer is not better for transcript quality. A 2026-11-30
//! sweep of the 33-clip `test/` suite on gfx1151 / 112 GiB GTT found the
//! headroom-derived 192-245 s caps roughly halved suite Recall vs 20-30 s
//! slices (e.g. q2 0.516 at auto 245 s vs 0.776 at 20 s / 0.710 at 30 s), so
//! the runtime cap is now 30 s: `min(30 s, memory-derived bound)`.

use crate::ggml_runtime::GgmlCpuGraphBackend;
use crate::metrics::gtt_memory_bytes;

#[cfg(test)]
use super::offload::binding_ceiling;

/// Encoder graph scratch per second of audio, re-derived after F2 and F4.
///
/// The old 170 MiB/s was calibrated from the pre-F2 *upper-bound* quotes
/// (155 MiB/s measured as a quote, ~10% margin). F2 now quotes the scheduler
/// from its real per-backend gallocr plan, and the measured native high-water
/// on gfx1030 is 6.2 MiB @ 11 s and 11.3 MiB @ 20 s - exactly linear at
/// ~0.56 MiB/s - plus the decoder's fixed ~171 MiB gallocr set. 8 MiB/s
/// budgets 240 MiB at the 30 s quality cap: ~1.3x the measured 188 MiB worst
/// case and ~14x the encoder's own measured rate.
///
/// Note for the 16 GB residency plan: the earlier tuning note (dropping the
/// rate caused frequent `CapacityUnavailable` retries) described a world where
/// the graph quote itself was GiB-sized. With the exact quote the graph is
/// 182 MiB, so retries can now only come from weight residency, which is what
/// this term trades against. The separate 512 MiB admission margin (offload.rs)
/// and 50% post-residency headroom cap remain as the larger safety reserves.
pub(crate) const ENCODER_SCRATCH_BYTES_PER_SECOND: u64 = 8 * 1024 * 1024;

/// Fraction of the post-weight headroom reserved for the encoder graph.
///
/// Bounded (40%) because the broker admits the graph against the *live* free
/// heap, which on a unified-memory APU is well below the policy ceiling:
/// driver workspaces, hipBLAS scratch, and resident KV/SSM arenas are not in
/// the broker ledger. Measured on gfx1151: device heap ~67 GB total; a q8
/// pack commits 36.7 GB, leaving ~30 GB live free. At 50% of headroom the
/// ~236 s slice requested a 36 GB graph and failed admission; at 30% the
/// ~135 s slice left too little KV span and decode overran it. 40% yields a
/// ~180 s q8 slice (~28 GB graph, safe under 30 GB; KV span ~3800, safe
/// beyond the degenerate-guard's extra steps) and longer slices for q2/iq4.
const ENCODER_GRAPH_MEMORY_FRACTION_BASIS_POINTS: u64 = 4_000; // 40%

/// Rate at which the ggml scheduler actually *charges* the encoder graph when
/// admitting it: the measured 155 MiB/s flash-attention graph scratch
/// (`arch/mod.rs`). Kept as its own constant, separate from the higher
/// budgeting rate, because admission is the binding constraint.
const ADMISSION_GRAPH_BYTES_PER_SECOND: u64 = 155 * 1024 * 1024;

/// Memory the broker ledger does not account for on a unified-memory host:
/// driver workspaces, hipBLAS scratch, and the resident KV/SSM arenas. 1 GiB is
/// the value consistent with the known-good gfx1151 q8 setting: heap ~67 GiB,
/// pack 36.7 GiB, ~1 GiB reserve -> (67 - 36.7 - 1) GiB / 155 MiB/s = 189 s.
const NON_LEDGER_RESERVE_BYTES: u64 = 1024 * 1024 * 1024;

/// Env override for the device-heap size on unified-memory hosts (gfx1151).
/// The automatic source is the amdgpu GTT total from sysfs; this knob wins
/// when present and remains useful for profiling or for hosts where the GTT
/// counter is unavailable. Invalid or non-positive values are ignored.
const APU_DEVICE_HEAP_BYTES_ENV: &str = "OPENASR_NEMOTRON_DEVICE_HEAP_BYTES";

/// Env override for the discrete-GPU slice target. The operative slice is
/// always `min(target, memory-derived bound, SLICE_CAP_SECONDS)`; when unset,
/// the target is the 30 s quality cap. The override still lets the same binary
/// profile shorter slices, but cannot raise the 30 s bound.
const DISCRETE_TARGET_SLICE_SECONDS_ENV: &str = "OPENASR_NEMOTRON_TARGET_SLICE_SECONDS";

/// Slice length used to price the provisional offload budget before the
/// memory-derived bound is known. It is the same 30 s default as the operative
/// slice; on cards where memory binds first (10/12/16 GiB) the final slice is
/// re-priced at that smaller bound.
pub(crate) const PROVISIONAL_PRICING_SLICE_SECONDS: u64 = SLICE_CAP_SECONDS;

/// Explicit discrete-GPU slice target, when the env override is set. Clamped
/// to the quality cap so a malformed or oversized override cannot create a
/// window longer than 30 s. `None` means "use the 30 s default, further
/// narrowed by memory where it binds".
pub(crate) fn discrete_target_slice_override() -> Option<u64> {
    let raw = std::env::var(DISCRETE_TARGET_SLICE_SECONDS_ENV).ok()?;
    raw.trim()
        .parse::<u64>()
        .ok()
        .map(|seconds| seconds.clamp(MIN_SLICE_SECONDS, SLICE_CAP_SECONDS))
}

/// Floor so a tiny detected budget still yields a usable slice; the family's
/// 640-position KV span covers it comfortably.
pub(crate) const MIN_SLICE_SECONDS: u64 = 10;

/// Quality cap on the operative slice, independent of device memory. Measured
/// on gfx1151 with the 33-clip suite: the headroom-derived 192-245 s slices
/// lost about half the suite Recall compared with 20-30 s slices (seam shifts
/// change VAD skips, degenerate-repeat guard firings and recovery-ladder
/// behaviour). 30 s is the robust single default; memory may still narrow it.
pub(crate) const SLICE_CAP_SECONDS: u64 = 30;

/// Hard ceiling from the family's advertised invocation span (one hour,
/// `OpenAsrInvocationSpan::Bounded { max_seconds: 3600 }`), independent of any
/// device. This is the descriptor's invocation bound, not the operative slice
/// cap: `SLICE_CAP_SECONDS` bounds the slice far below it.
pub(crate) const MAX_SLICE_SECONDS: u64 = 3600;

/// The model-level hard ceiling a slice may never exceed, regardless of the
/// device. Replaces the old fixed 90 s as the descriptor's semantic bound.
pub(crate) const NEMOTRON_SLICE_HARD_CEILING_SECONDS: u32 = MAX_SLICE_SECONDS as u32;

/// Derive the largest safe longform slice (seconds) from the memory left
/// after resident weights, capped at the 30 s quality bound. Pure over the
/// budget so it is unit-testable.
///
/// The pack weights are already committed when a slice's encoder graph is
/// admitted, so they must be subtracted first: a 36.7 GB q8 pack leaves far
/// less headroom than a 15 GB q2 pack on the same host, and using the raw
/// ceiling for both makes the larger quant fall back to CPU.
pub(crate) fn slice_seconds_from_budget(available_bytes: u64, pack_weight_bytes: u64) -> u64 {
    let headroom = available_bytes.saturating_sub(pack_weight_bytes);
    let encoder_budget = u64::try_from(
        u128::from(headroom) * u128::from(ENCODER_GRAPH_MEMORY_FRACTION_BASIS_POINTS) / 10_000,
    )
    .unwrap_or(u64::MAX);
    (encoder_budget / ENCODER_SCRATCH_BYTES_PER_SECOND).clamp(MIN_SLICE_SECONDS, SLICE_CAP_SECONDS)
}

/// Admission-side bound: the scheduler charges the graph against the live-free
/// device heap at the measured quote rate, after an explicit reserve for memory
/// the broker does not ledger. `admission_ceiling` is that device domain; when
/// it is unknown (APU with no `APU_DEVICE_HEAP_BYTES_ENV` override) this bound
/// is absent and the policy bound alone governs, as before. The quality cap
/// applies here too, so ample memory never produces a slice over 30 s.
fn admission_slice_seconds(resident_bytes: u64, admission_ceiling: Option<u64>) -> Option<u64> {
    let usable = admission_ceiling?
        .saturating_sub(resident_bytes)
        .saturating_sub(NON_LEDGER_RESERVE_BYTES);
    Some((usable / ADMISSION_GRAPH_BYTES_PER_SECOND).clamp(MIN_SLICE_SECONDS, SLICE_CAP_SECONDS))
}

/// Both bounds: the policy share of post-weight headroom, and the admission
/// domain the graph is actually charged against. Taking the minimum makes the
/// calculation pack-aware in the *same* domain admission uses, so all quant
/// tiers are bounded by the same physical heap rather than by a flat fraction
/// of a different (system-memory) domain.
fn slice_seconds_from_budget_with_admission(
    available_bytes: u64,
    resident_bytes: u64,
    admission_ceiling: Option<u64>,
) -> u64 {
    slice_seconds_from_budget(available_bytes, resident_bytes)
        .min(admission_slice_seconds(resident_bytes, admission_ceiling).unwrap_or(u64::MAX))
}

/// GPU wrapper: apply the broker's binding device-memory ceiling to both the
/// policy budget and the admission bound, then take the tighter slice.
#[cfg(test)]
pub(crate) fn slice_seconds_from_device_budget(
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    resident_bytes: u64,
) -> Option<u64> {
    let ceiling = binding_ceiling(total_vram_bytes, free_vram_bytes)?;
    Some(slice_seconds_from_budget_with_admission(
        ceiling,
        resident_bytes,
        Some(ceiling),
    ))
}

/// Optional device-heap override for unified-memory hosts (see
/// `APU_DEVICE_HEAP_BYTES_ENV`). Invalid or non-positive values are ignored so
/// a malformed override cannot produce a pathological slice.
fn apu_device_heap_override_bytes() -> Option<u64> {
    let raw = std::env::var(APU_DEVICE_HEAP_BYTES_ENV).ok()?;
    let bytes = raw.trim().parse::<u64>().ok()?;
    (bytes > 0).then_some(bytes)
}

/// Combine the GTT reading with host availability into the budget the unified
/// slice policy prices against.
///
/// GTT is the GPU's mapping ceiling; host `MemAvailable` is the physical-RAM
/// pressure signal. The tighter live-free figure binds, and the GTT total
/// becomes the admission ceiling (the env override wins when present). This
/// keeps the policy pack-aware in the GPU's real memory domain instead of
/// charging it against total system RAM. With no GTT reading this reproduces
/// the historical host-RAM behavior exactly.
fn unified_memory_budget(
    gtt: Option<(u64, u64)>,
    host_available: Option<u64>,
    heap_override: Option<u64>,
) -> Option<(u64, Option<u64>)> {
    let ceiling = heap_override.or_else(|| gtt.map(|(total, _)| total));
    let available = match (gtt, host_available) {
        (Some((total, used)), Some(available)) => Some((total.saturating_sub(used)).min(available)),
        (Some((total, used)), None) => Some(total.saturating_sub(used)),
        (None, available) => available,
    }?;
    Some((available, ceiling))
}

/// Derive the runtime slice length for the given backend: the 30 s quality
/// cap (`SLICE_CAP_SECONDS`), narrowed further when detected memory cannot
/// fund it.
///
/// - GPU and APU: one shared resolver in `offload.rs`, priced against the
///   device's real memory domain (VRAM on a discrete card, GTT on a unified
///   APU). Residency and slice are solved together; with no explicit
///   `discrete_target_slice_override()` the result is `min(30 s, memory cap)`.
/// - CPU: host RAM with the 40% policy bound, likewise capped at 30 s.
///
/// The host-RAM/GTT budget remains only as a fallback for a GPU backend with
/// no device-memory reading at all; it keeps constrained hosts on GPU instead
/// of requesting a graph that fails admission.
pub(crate) fn runtime_slice_seconds(
    backend: GgmlCpuGraphBackend,
    tensor_index: &crate::ggml_runtime::GgufTensorIndex,
) -> Option<u64> {
    let pack_bytes =
        super::offload::pack_weight_bytes(tensor_index, super::offload::MtpResidency::Disabled);
    match backend {
        GgmlCpuGraphBackend::Cpu => crate::host::host_available_memory_bytes()
            .map(|available| slice_seconds_from_budget(available, pack_bytes)),
        _ => match super::offload::resolve_discrete_residency(backend, tensor_index) {
            Some(plan) => Some(plan.slice_seconds),
            None => {
                let gtt = gtt_memory_bytes();
                let host_available = crate::host::host_available_memory_bytes();
                unified_memory_budget(gtt, host_available, apu_device_heap_override_bytes()).map(
                    |(available, ceiling)| {
                        slice_seconds_from_budget_with_admission(available, pack_bytes, ceiling)
                    },
                )
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A realistic free reading is total minus the ~0.72 GiB desktop baseline.
    fn free_of(total: u64) -> u64 {
        total.saturating_sub(773_000_000)
    }

    // Representative pack sizes (bytes) from the three quants.
    const Q2_PACK: u64 = 15_242_619_392;
    const IQ4_PACK: u64 = 21_349_067_264;
    const Q8_PACK: u64 = 36_675_053_792;

    // gfx1151 measurements from nemotron-offloading.md: ~123 GiB host
    // MemAvailable, ~67 GiB device heap. These reproduce the observed
    // 232/220/189 s slices through the policy bound.
    const APU_MEM_AVAILABLE: u64 = 123 * 1024u64 * 1024 * 1024 + 50 * 1024 * 1024;
    const APU_DEVICE_HEAP: u64 = 67 * 1024u64 * 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn small_card_gets_a_short_slice() {
        // ~10 GB, q2 pack fully offloaded on a discrete card -> ~4 GB resident.
        // Observed ceiling ~9.0 GB minus ~4 GB resident = ~5 GB, half / 170MiB ~= 15 s.
        let total = 10 * 1024 * 1024 * 1024;
        let seconds = slice_seconds_from_budget(
            binding_ceiling(total, free_of(total)).unwrap(),
            4 * 1024 * 1024 * 1024,
        );
        assert!((10..=40).contains(&seconds), "got {seconds}");
    }

    #[test]
    fn sixteen_gb_card_gets_a_medium_slice() {
        // 16 GB, q2 fully offloaded -> ~4 GB resident: ceiling ~16.1 - 4 = ~12.1 GB.
        let total = 17_163_091_968u64;
        let seconds = slice_seconds_from_budget(
            binding_ceiling(total, free_of(total)).unwrap(),
            4 * 1024 * 1024 * 1024,
        );
        assert!((10..=60).contains(&seconds), "got {seconds}");
    }

    #[test]
    fn bigger_pack_gets_a_shorter_slice_under_memory_pressure() {
        // At a 30 GiB budget the memory bound is below the 30 s quality cap,
        // so the larger pack must still get a materially shorter slice.
        let budget = 30 * GIB;
        let q2 = slice_seconds_from_budget(budget, Q2_PACK);
        let q8 = slice_seconds_from_budget(budget, Q8_PACK);
        assert_eq!(q2, SLICE_CAP_SECONDS);
        assert!(q8 < q2, "q8 slice {q8} should be shorter than q2 {q2}");
        assert!((MIN_SLICE_SECONDS..=SLICE_CAP_SECONDS).contains(&q8));
    }

    #[test]
    fn derived_slice_is_always_within_bounds() {
        for gb in [8u64, 10, 12, 16, 24, 48, 112] {
            let total = gb * 1024 * 1024 * 1024;
            let seconds =
                slice_seconds_from_budget(binding_ceiling(total, free_of(total)).unwrap(), Q2_PACK);
            assert!((MIN_SLICE_SECONDS..=SLICE_CAP_SECONDS).contains(&seconds));
        }
    }

    #[test]
    fn quality_cap_caps_an_absurd_budget() {
        // Even unbounded memory cannot exceed the measured 30 s quality cap.
        let seconds = slice_seconds_from_budget(u64::MAX / 2, 0);
        assert_eq!(seconds, SLICE_CAP_SECONDS);
    }

    #[test]
    fn iq4_pack_is_between_q2_and_q8() {
        // Monotone, not strict: since the graph rate was re-derived (8 MiB/s)
        // the 30 s quality cap saturates the q2 and iq4 slices at this budget,
        // while q8 (34 GiB pack) still collapses to the floor. The invariant
        // that matters is that a larger pack never gets a longer slice.
        let budget = 30 * GIB;
        let q2 = slice_seconds_from_budget(budget, Q2_PACK);
        let iq4 = slice_seconds_from_budget(budget, IQ4_PACK);
        let q8 = slice_seconds_from_budget(budget, Q8_PACK);
        assert!(q2 >= iq4 && iq4 >= q8, "q2 {q2} iq4 {iq4} q8 {q8}");
        assert!(q2 > q8, "q2 {q2} q8 {q8}");
    }

    /// On gfx1151 the 112 GiB GTT leaves ample headroom, so the 30 s quality
    /// cap binds for every quant instead of the old 232/220/189 s memory caps.
    #[test]
    fn apu_heap_allows_the_full_quality_cap() {
        for pack in [Q2_PACK, IQ4_PACK, Q8_PACK] {
            let seconds = slice_seconds_from_budget_with_admission(
                APU_MEM_AVAILABLE,
                pack,
                Some(APU_DEVICE_HEAP),
            );
            assert_eq!(seconds, SLICE_CAP_SECONDS, "pack {pack}");
        }
    }

    /// A tighter device heap still makes the admission bound bind below the
    /// quality cap; the largest pack shrinks first, which is the gfx1151/q8 OOM
    /// failure mode the memory reduction exists to prevent.
    #[test]
    fn apu_heap_bound_binds_for_the_largest_pack_first() {
        let tight_heap = 36 * GIB;
        let q2 =
            slice_seconds_from_budget_with_admission(APU_MEM_AVAILABLE, Q2_PACK, Some(tight_heap));
        let q8 =
            slice_seconds_from_budget_with_admission(APU_MEM_AVAILABLE, Q8_PACK, Some(tight_heap));
        assert_eq!(q2, SLICE_CAP_SECONDS);
        assert!(
            q8 < SLICE_CAP_SECONDS,
            "q8 {q8} should shrink under a tight heap"
        );
        assert!(q2 > q8, "q2 {q2} should stay longer than q8 {q8}");
    }

    /// Without a heap override (APU default, CPU) behavior is unchanged.
    #[test]
    fn no_admission_ceiling_preserves_policy_behavior() {
        for pack in [Q2_PACK, IQ4_PACK, Q8_PACK] {
            assert_eq!(
                slice_seconds_from_budget_with_admission(APU_MEM_AVAILABLE, pack, None),
                slice_seconds_from_budget(APU_MEM_AVAILABLE, pack),
            );
        }
    }

    #[test]
    fn unified_budget_prefers_the_tighter_of_gtt_and_host_free() {
        let (available, ceiling) =
            unified_memory_budget(Some((112 * GIB, 4 * GIB)), Some(123 * GIB), None)
                .expect("budget");
        assert_eq!(available, 108 * GIB);
        assert_eq!(ceiling, Some(112 * GIB));
    }

    #[test]
    fn unified_budget_override_wins_for_the_admission_ceiling() {
        let (available, ceiling) =
            unified_memory_budget(Some((112 * GIB, 0)), Some(123 * GIB), Some(67 * GIB))
                .expect("budget");
        assert_eq!(available, 112 * GIB);
        assert_eq!(ceiling, Some(67 * GIB));
    }

    #[test]
    fn unified_budget_without_gtt_preserves_host_only_behavior() {
        let (available, ceiling) = unified_memory_budget(None, Some(123 * GIB), None).unwrap();
        assert_eq!(available, 123 * GIB);
        assert_eq!(ceiling, None);
    }

    /// A tight GTT ceiling is the binding capacity and keeps the slice
    /// pack-aware below the quality cap; with ample host RAM the cap applies.
    #[test]
    fn tight_gtt_budget_is_pack_aware_below_the_quality_cap() {
        let (available, ceiling) =
            unified_memory_budget(Some((30 * GIB, 0)), Some(123 * GIB), None).expect("budget");
        let q2 = slice_seconds_from_budget_with_admission(available, Q2_PACK, ceiling);
        let q8 = slice_seconds_from_budget_with_admission(available, Q8_PACK, ceiling);
        let host_only_q8 = slice_seconds_from_budget(123 * GIB, Q8_PACK);
        assert_eq!(q2, SLICE_CAP_SECONDS);
        assert!(q8 < q2, "q8 {q8} should be shorter than q2 {q2}");
        assert_eq!(host_only_q8, SLICE_CAP_SECONDS);
    }

    /// The extra admission bound must not change the discrete-GPU path: its
    /// binding ceiling is already the admission domain and is much tighter.
    #[test]
    fn discrete_gpu_admission_bound_does_not_change_small_card_slices() {
        let total = 17_163_091_968u64;
        let free = free_of(total);
        let resident = 4 * 1024 * 1024 * 1024;
        let before = slice_seconds_from_budget(binding_ceiling(total, free).unwrap(), resident);
        let after = slice_seconds_from_device_budget(total, free, resident).unwrap();
        assert_eq!(before, after);
    }
}
