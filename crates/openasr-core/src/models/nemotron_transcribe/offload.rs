//! VRAM-derived MoE-to-RAM offload policy for nemotron-transcribe.
//!
//! The 23 trunk MoE blocks plus the MTP drafter (block 52) hold about 73% of
//! the pack's weight bytes. When the detected device memory cannot keep the
//! whole pack and the worst-case context footprint under the 95% admission
//! policy ceiling, this module computes which expert tensors must move to
//! system RAM. The offload count is always a function of the detected device
//! memory and the pack's tensor sizes - never a fixed knob, never an
//! environment variable.
//!
//! The split itself is applied by the stock load path through
//! `HostWeightOffloadSpec`; `executor.rs` only keeps the plan on a
//! scheduler-backed Hybrid lane and drops it (fail closed) elsewhere.
//!
//! Tiering follows the reference implementation's "least important first"
//! ordering:
//! 1. block 52 (MTP drafter) experts are in the pack but greedy decode never
//!    executes them, so offloading them costs nothing at runtime - always
//!    first;
//! 2. the Q2_0-precision trunk MoE layers, earliest first;
//! 3. only if still short, the IQ4_NL-precision trunk MoE layers (kept at
//!    higher precision in the published pack, so most valuable), earliest
//!    first.
//!
//! Sizing constants: `nemotron-offloading.md` sections 2.3 and 3.1, plus the
//! Hybrid lane's per-graph BACKEND_PRIVATE admission measured on the discrete
//! card (the spec's 2 GiB context floor alone is not enough: the decoder graph
//! is quoted at ~7.3 GiB for the full 90 s reserve span).

use crate::device::execution_route::ExecutionProvider;
use crate::ggml_runtime::{
    GgmlBackendKind, GgmlCpuGraphBackend, GgufTensorIndex, HostWeightOffloadSpec,
    ggml_available_devices,
};

/// Fraction of the device's reported total memory the admission policy lets
/// the engine own, in basis points. Mirrors
/// `crate::device::execution_memory::DeviceMemoryPolicy`'s default
/// (`maximum_owned_basis_points = 9_500`): the split must keep weights and
/// context under that same ceiling, not a looser one.
const OWNED_FRACTION_BASIS_POINTS: u64 = 9_500;

/// True system headroom kept beyond the scheduler's own graph plans: driver
/// workspaces, allocation rounding and desktop/app transients that no
/// ledger in this process covers. Coherent per-client attribution showed the
/// desktop itself holds only ~0.1-0.4 GiB and the kernel/driver residual is
/// <= 0.3 GiB, and the earlier 3+ GiB "external client" readings were
/// sub-second transients plus read skew during allocation churn - so this
/// reserve is deliberately small rather than a catch-all.
const SYSTEM_HEADROOM_BYTES: u64 = 128 * 1024 * 1024;

/// Absolute reserve the residency plan holds back from the live free
/// snapshot. The metadata-context step buffer that once justified a 3.03 GiB
/// reserve is gone: scheduler-backed graphs are prepared before their inputs
/// are uploaded, so gallocr owns the graph tensors and the whole 33-clip suite
/// binds no step buffer at all. What remains is true system headroom; the
/// broker's own `DeviceMemoryPolicy::default()` keeps a separate 256 MiB at
/// admission time. Re-measured on gfx1030 with mikan after the step buffer was
/// removed: 128/256/512 MiB all resolve the same plan (only the MTP drafter
/// offloaded, 13.11 GiB resident, 36-39 s) with no `CapacityUnavailable`; 1 GiB
/// is the same plan and 2 GiB offloads three more expert layers for no gain,
/// so the documented 128 MiB floor is kept.
const BROKER_MINIMUM_HEADROOM_BYTES: u64 = SYSTEM_HEADROOM_BYTES;

/// Footprint of the context buffer plus KV/SSM/conv state for the longest
/// slice. The desktop/driver share is small - coherent per-client attribution
/// measured ~0.1-0.4 GiB for desktop clients and <= 0.3 GiB of kernel
/// residual - so this is essentially this process's own non-weight working
/// set, measured at ~1.09 GiB above the inter-slice floor (only 182 MiB of
/// which is the scheduler's gallocr). 1 GiB matches that measurement; the
/// 512 MiB admission margin and the headroom reserve cover the prefill
/// transient above it (+0.81 GiB measured).
const CONTEXT_AND_STATE_FOOTPRINT_BYTES: u64 = 1024 * 1024 * 1024;

/// Extra live-free VRAM kept beyond the estimated graph/state footprint. The
/// scheduler admits the context buffer and graph scratch against the *live*
/// free heap, which also pays driver workspaces and transient allocation
/// spikes. A 1 GiB margin leaves ~1.5 GiB of the 16 GB card's VRAM unused at
/// peak; the 2 GiB margin used during bring-up was unnecessarily large for a
/// discrete card whose VRAM domain is separate from system memory. The APU
/// path never calls this module (`device_vram_bytes` returns `None` there), so
/// the 40% rule calibrated on gfx1151 is untouched.
const ADMISSION_SAFETY_MARGIN_BYTES: u64 = 512 * 1024 * 1024;

/// MoE block indices in offload-priority order when the MTP drafter is not
/// resident: the MTP drafter first, then the Q2_0 trunk layers earliest-first,
/// then the IQ4_NL trunk layers earliest-first. Block 52 is not part of the
/// 52-block trunk (`decoder_graph::BLOCK_TYPES`) but its tensors are in the
/// pack and bound at load time.
const MOE_BLOCK_OFFLOAD_ORDER: [usize; 24] = [
    52, 1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51,
];

/// Same order with the MTP drafter last: once the drafter is resident its
/// expert tensors must be the *last* thing given up, never the first.
const MOE_BLOCK_OFFLOAD_ORDER_MTP_RESIDENT: [usize; 24] = [
    1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51, 52,
];

/// How much of the MTP/NextN drafter (block 52) the residency plan can keep on
/// the device. Ordered by increasing footprint; the solver picks the highest
/// tier that fits without changing the trunk plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub(crate) enum MtpResidency {
    /// Today: dense `blk.52.*` unbound, experts offloaded first, block inert.
    #[default]
    Disabled,
    /// Dense MTP weights + its KV pair + draft graph resident; the two expert
    /// tensors stay host-side (offloaded like today).
    DenseOnly,
    /// Dense MTP weights and both expert tensors resident.
    Resident,
}

impl MtpResidency {
    /// Whether the dense block-52 tensors are bound (the drafter can run even
    /// when its experts are host-offloaded).
    pub(crate) fn loads_dense(self) -> bool {
        !matches!(self, Self::Disabled)
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::DenseOnly => "dense_only",
            Self::Resident => "resident",
        }
    }

    fn offload_order(self) -> &'static [usize] {
        match self {
            Self::Resident => &MOE_BLOCK_OFFLOAD_ORDER_MTP_RESIDENT,
            Self::Disabled | Self::DenseOnly => &MOE_BLOCK_OFFLOAD_ORDER,
        }
    }
}

/// Speculation currently requires the drafter's experts on the device. In
/// `DenseOnly` the MTP MoE reads ~718 MB from host memory per draft pass, far
/// more than the trunk pass a draft can save, so the tier is never selected by
/// the default policy (it stays expressible for graph bring-up and tests).
const MTP_SPECULATION_REQUIRES_RESIDENT_EXPERTS: bool = true;

/// Environment name for an experiment-only MTP tier override. The default is
/// always the budget-derived decision; this exists so an A/B can measure the
/// drafter on a card where the conservative reserve keeps it off. It never
/// changes the trunk offload plan and is logged loudly when set.
const MTP_RESIDENCY_OVERRIDE_ENV: &str = "OPENASR_NEMOTRON_MTP_OVERRIDE";

fn mtp_residency_override() -> Option<MtpResidency> {
    let raw = std::env::var(MTP_RESIDENCY_OVERRIDE_ENV).ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "" => None,
        "disabled" | "off" | "0" => Some(MtpResidency::Disabled),
        "dense_only" | "dense-only" | "dense" => Some(MtpResidency::DenseOnly),
        "resident" | "on" | "1" => Some(MtpResidency::Resident),
        _ => None,
    }
}

/// KV bytes per position for the MTP attention sub-layer: k and v, 2 kv heads
/// x 128 head dim x 4 B each.
const MTP_KV_BYTES_PER_POSITION: u64 =
    2 * 2 * super::capacity::NEMOTRON_TRANSCRIBE_ATTENTION_HEAD_DIM as u64 * 4;

/// Conservative MTP graph activation bound. One attention block plus one MoE
/// block at `t = 1` is far below a trunk step; the admission margin covers
/// the rest.
const MTP_GRAPH_FOOTPRINT_BYTES: u64 = 16 * 1024 * 1024;

/// Live `(total, free)` VRAM from the ggml backend the runner binds, `None`
/// when the class is not a discrete GPU device or the device reports no total.
/// Both come from the same `ggml_backend_dev_memory` snapshot, so they are
/// internally consistent; `free` is what the broker's observed-capacity check
/// samples when it admits the Hybrid lane's scheduler buffers.
fn ggml_device_vram_bytes(backend: GgmlCpuGraphBackend) -> Option<(u64, u64)> {
    let device = ggml_available_devices()
        .into_iter()
        .find(|device| match backend {
            GgmlCpuGraphBackend::Cpu => false,
            GgmlCpuGraphBackend::Metal => {
                ExecutionProvider::from_backend_name(&device.name) == ExecutionProvider::Metal
            }
            GgmlCpuGraphBackend::Gpu => {
                device.kind == GgmlBackendKind::Gpu
                    && !matches!(
                        ExecutionProvider::from_backend_name(&device.name),
                        ExecutionProvider::Metal | ExecutionProvider::Cpu
                    )
            }
        })?;
    let memory = device.memory.filter(|memory| memory.total_bytes > 0)?;
    Some((memory.total_bytes as u64, memory.free_bytes as u64))
}

/// Live `(total, free)` bytes of the memory domain the GPU actually allocates
/// from. On a discrete GPU that is the ggml VRAM snapshot. On a unified-memory
/// APU ggml reports an `IntegratedGpu` with no discrete device, so the GTT sysfs
/// counters are used instead: GTT (not the 512 MiB VRAM carveout, and not total
/// system RAM) is the pool graph buffers are charged against. Feeding both
/// device classes through this one function lets `resolve_discrete_residency`
/// size residency and slice identically on either architecture.
pub(crate) fn device_vram_bytes(backend: GgmlCpuGraphBackend) -> Option<(u64, u64)> {
    ggml_device_vram_bytes(backend).or_else(|| {
        if backend == GgmlCpuGraphBackend::Cpu {
            return None;
        }
        crate::metrics::gtt_memory_bytes().map(|(total, used)| (total, total.saturating_sub(used)))
    })
}

/// The binding device-memory ceiling for offload sizing. The broker enforces
/// two independent checks and admits only when both pass:
///
/// 1. policy: engine-owned bytes <= 95% of total VRAM;
/// 2. observed: newly requested bytes <= live free VRAM - headroom.
///
/// The Hybrid lane's scheduler-private graph buffers make (2) bind first on a
/// discrete card whose desktop/driver baseline is not counted in (1), so the
/// smaller of the two is the ceiling weights + context must fit under.
pub(crate) fn binding_ceiling(total_vram_bytes: u64, free_vram_bytes: u64) -> Option<u64> {
    let policy = u64::try_from(
        u128::from(total_vram_bytes) * u128::from(OWNED_FRACTION_BASIS_POINTS) / 10_000,
    )
    .ok()?;
    // A zero free reading means the backend did not report it; fall back to
    // the policy ceiling instead of offloading the entire pack on that basis.
    let observed = (free_vram_bytes > 0)
        .then(|| free_vram_bytes.saturating_sub(BROKER_MINIMUM_HEADROOM_BYTES));
    Some(observed.map_or(policy, |observed| policy.min(observed)))
}

/// Tensors the family packs but never binds into a ggml weight context.
///
/// `token_embd.weight` is consumed by `MappedTokenEmbeddingTable`, which gathers
/// rows straight from the mapped GGUF and uploads the resulting vectors as a
/// graph input; the graph never looks the weight up. `blk.52.*` is the
/// MTP/NextN speculative drafter, outside the 52-block trunk: its dense tensors
/// are skipped only while the residency plan keeps MTP disabled. Its expert
/// tensors stay in the offload candidate list because offloading them is free,
/// unless the plan made the drafter resident.
pub(crate) fn skipped_weight_names(
    tensor_index: &GgufTensorIndex,
    mtp: MtpResidency,
) -> Vec<String> {
    tensor_index
        .tensors()
        .iter()
        .filter(|tensor| tensor_is_skipped(tensor, mtp))
        .map(|tensor| tensor.name.clone())
        .collect()
}

fn tensor_is_skipped(tensor: &crate::ggml_runtime::GgufTensorMetadata, mtp: MtpResidency) -> bool {
    tensor.name == "token_embd.weight"
        || (!mtp.loads_dense()
            && tensor.name.starts_with("blk.52.")
            && !tensor.name.ends_with("ffn_up_exps.weight")
            && !tensor.name.ends_with("ffn_down_exps.weight"))
}

fn skipped_weight_bytes(tensor_index: &GgufTensorIndex, mtp: MtpResidency) -> u64 {
    tensor_index
        .tensors()
        .iter()
        .filter(|tensor| tensor_is_skipped(tensor, mtp))
        .fold(0u64, |sum, tensor| sum.saturating_add(tensor.size_bytes))
}

/// Payload bytes the runtime actually has to find room for: every pack tensor
/// except the family's dead weights for this MTP tier. Used by the slice policy
/// to reserve device/host memory before deriving the encoder graph budget.
pub(crate) fn pack_weight_bytes(tensor_index: &GgufTensorIndex, mtp: MtpResidency) -> u64 {
    let total = tensor_index
        .tensors()
        .iter()
        .fold(0u64, |sum, tensor| sum.saturating_add(tensor.size_bytes));
    total.saturating_sub(skipped_weight_bytes(tensor_index, mtp))
}

/// Picks whole MoE layers, in the given priority order, until their expert
/// bytes cover `budget_bytes`. Pure over the per-layer byte lookup so the
/// tiering logic is testable without a pack; a layer whose tensors are absent
/// from the pack is skipped, never fatal.
fn plan_offload_layers(
    budget_bytes: u64,
    order: &[usize],
    layer_bytes: &dyn Fn(usize) -> Option<u64>,
) -> Vec<usize> {
    let mut chosen = Vec::new();
    if budget_bytes == 0 {
        return chosen;
    }
    let mut freed = 0u64;
    for &block in order {
        let Some(bytes) = layer_bytes(block) else {
            continue;
        };
        chosen.push(block);
        freed = freed.saturating_add(bytes);
        if freed >= budget_bytes {
            break;
        }
    }
    chosen
}

/// Expert tensors of one MoE block, in bytes, or `None` when the pack does not
/// carry that block.
fn layer_bytes_of(tensor_index: &GgufTensorIndex, block: usize) -> Option<u64> {
    let up = tensor_index.get(&format!("blk.{block}.ffn_up_exps.weight"))?;
    let down = tensor_index.get(&format!("blk.{block}.ffn_down_exps.weight"))?;
    Some(up.size_bytes.saturating_add(down.size_bytes))
}

/// Dense `blk.52.*` bytes (everything except the two expert tensors and the
/// embeddings, which the skip set never touches here).
fn mtp_dense_bytes(tensor_index: &GgufTensorIndex) -> u64 {
    tensor_index
        .tensors()
        .iter()
        .filter(|tensor| {
            tensor.name.starts_with("blk.52.")
                && !tensor.name.ends_with("ffn_up_exps.weight")
                && !tensor.name.ends_with("ffn_down_exps.weight")
        })
        .fold(0u64, |sum, tensor| sum.saturating_add(tensor.size_bytes))
}

/// Build the offload spec for an explicit set of blocks. The loader's in-order
/// walk binds exactly these layers, so a resident MTP drafter can be excluded
/// by construction instead of by budget arithmetic.
fn spec_for_blocks(
    blocks: &[usize],
    tensor_index: &GgufTensorIndex,
) -> Option<HostWeightOffloadSpec> {
    if blocks.is_empty() {
        return None;
    }
    let layer_bytes = |block: usize| layer_bytes_of(tensor_index, block);
    let mut candidates = Vec::with_capacity(blocks.len() * 2);
    let mut budget_bytes = 0u64;
    for block in blocks {
        let Some(bytes) = layer_bytes(*block) else {
            continue;
        };
        budget_bytes = budget_bytes.saturating_add(bytes);
        candidates.push(format!("blk.{block}.ffn_up_exps.weight"));
        candidates.push(format!("blk.{block}.ffn_down_exps.weight"));
    }
    if candidates.is_empty() {
        return None;
    }
    Some(HostWeightOffloadSpec::new(budget_bytes, candidates))
}

/// Device footprint of the encoder graph for a slice of `seconds`, using the
/// same budgeting rate the slice policy uses (170 MiB/s, measured ~155 plus a
/// ~10% margin). The decoder graph is prefix-chunked and the topology spans the
/// derived slice, so the encoder is the component that actually scales with
/// slice length; the context/state arena is accounted separately below.
fn graph_footprint_bytes(seconds: u64) -> u64 {
    super::slice::ENCODER_SCRATCH_BYTES_PER_SECOND.saturating_mul(seconds)
}

/// Resolve the offload byte budget directly from a target slice length. The
/// two decisions are deliberately decoupled: the slice is an input chosen for
/// quality/throughput, not a fraction of whatever headroom the weights happen
/// to leave. Previously the slice was derived from post-weight headroom and
/// then fed back into the graph term of this budget, amplifying any margin
/// change by `1/(1-0.4) = 1.67x` and driving the slice to its floor. Here the
/// graph cost is fixed by the target, so the budget is a single linear solve.
fn resolve_offload_budget(
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    pack_weight_bytes: u64,
    margin_bytes: u64,
    target_slice_seconds: u64,
) -> Option<u64> {
    let ceiling = binding_ceiling(total_vram_bytes, free_vram_bytes)?;
    let required = pack_weight_bytes
        .saturating_add(CONTEXT_AND_STATE_FOOTPRINT_BYTES)
        .saturating_add(graph_footprint_bytes(target_slice_seconds))
        .saturating_add(margin_bytes);
    Some(required.saturating_sub(ceiling))
}

/// Slice length the post-residency headroom can fund: half of it, budgeted at
/// the encoder scratch rate. The other half stays reserved for context/state,
/// the admission margin and driver transients. This memory bound binds below
/// the 30 s quality cap on small cards; where memory is ample the quality cap
/// is the operative slice instead.
fn headroom_slice_cap(ceiling: u64, resident: u64) -> u64 {
    const DISCRETE_CAP_BASIS_POINTS: u128 = 5_000; // 50%
    let headroom = ceiling.saturating_sub(resident);
    u64::try_from(
        u128::from(headroom) * DISCRETE_CAP_BASIS_POINTS
            / 10_000
            / u128::from(super::slice::ENCODER_SCRATCH_BYTES_PER_SECOND),
    )
    .unwrap_or(u64::MAX)
    .clamp(
        super::slice::MIN_SLICE_SECONDS,
        super::slice::SLICE_CAP_SECONDS,
    )
}

/// Pick the final slice from the explicit target and the memory-derived cap,
/// bounded by the 30 s quality cap. With no override the slice is
/// `min(30 s, memory cap)`: on small cards the memory bound still gives the
/// known-good 13/15/14 s, while larger cards and the big APU use the full 30 s
/// instead of growing the slice at the cost of transcript quality. An explicit
/// override can shorten it but can never exceed the quality cap.
fn resolve_slice_seconds(explicit_target: Option<u64>, cap: u64) -> u64 {
    explicit_target
        .unwrap_or(super::slice::SLICE_CAP_SECONDS)
        .min(cap)
        .min(super::slice::SLICE_CAP_SECONDS)
}

/// The resolved discrete plan: offload budget, the slice length that fits
/// alongside it, and the MTP drafter residency tier. Both the longform slice
/// policy and the weight loader call this once so they cannot disagree about
/// residency vs. graph size.
pub(crate) struct DiscreteResidencyPlan {
    pub offload_budget_bytes: u64,
    pub slice_seconds: u64,
    pub mtp: MtpResidency,
    /// Device bytes the MTP tier keeps resident (dense + KV + graph, plus the
    /// expert tensors at `Resident`); zero when disabled.
    pub mtp_bytes: u64,
}

/// Price the MTP tiers against the slack left by the trunk plan. Pure so the
/// 10/12/16/112 GiB table is testable without a device.
///
/// The trunk plan is never changed to fund MTP: a tier is enabled only when
/// its bytes fit under the ceiling *and* the memory-derived slice cap still
/// funds the already-chosen slice. Tiers are tried highest first.
fn resolve_mtp_residency(
    ceiling: u64,
    slice_seconds: u64,
    resident_trunk_bytes: u64,
    dense_mtp_bytes: u64,
    expert_mtp_bytes: u64,
    mtp_kv_bytes: u64,
) -> (MtpResidency, u64) {
    let trunk_overhead = CONTEXT_AND_STATE_FOOTPRINT_BYTES
        .saturating_add(graph_footprint_bytes(slice_seconds))
        .saturating_add(ADMISSION_SAFETY_MARGIN_BYTES);
    let mtp_overhead = mtp_kv_bytes.saturating_add(MTP_GRAPH_FOOTPRINT_BYTES);
    for (tier, weights_extra) in [
        (
            MtpResidency::Resident,
            dense_mtp_bytes.saturating_add(expert_mtp_bytes),
        ),
        (MtpResidency::DenseOnly, dense_mtp_bytes),
    ] {
        if MTP_SPECULATION_REQUIRES_RESIDENT_EXPERTS && tier == MtpResidency::DenseOnly {
            continue;
        }
        let resident_weights = resident_trunk_bytes.saturating_add(weights_extra);
        let required = resident_weights
            .saturating_add(trunk_overhead)
            .saturating_add(mtp_overhead);
        if required <= ceiling && headroom_slice_cap(ceiling, resident_weights) >= slice_seconds {
            return (tier, weights_extra.saturating_add(mtp_overhead));
        }
    }
    (MtpResidency::Disabled, 0)
}

/// Resolve the discrete plan in one pass:
/// 1. price the graph at the explicit target (or the 30 s default when deriving
///    it) and see which layers that would offload (provisional residency);
/// 2. cap the slice to the memory-derived bound (50% of the headroom that
///    residency actually leaves) and to the 30 s quality cap;
/// 3. re-price the graph at the chosen slice for the final budget.
///
/// With no explicit target the slice is `min(30 s, memory cap)`: on 10/12/16 GB
/// cards the memory bound still gives 13/15/14 s, while hosts with ample
/// memory use the full 30 s rather than the old 192-245 s headroom slices that
/// roughly halved suite Recall. The memory bound is a safety ceiling, not a
/// feedback term: the final budget uses the chosen slice, so a smaller card
/// loads more experts instead of requesting an over-sized graph. No fixed-point
/// loop and no 1.67x margin amplification.
pub(crate) fn resolve_discrete_residency(
    backend: GgmlCpuGraphBackend,
    tensor_index: &GgufTensorIndex,
) -> Option<DiscreteResidencyPlan> {
    let (total, free) = device_vram_bytes(backend)?;
    let plan = resolve_discrete_plan(
        total,
        free,
        pack_weight_bytes(tensor_index, MtpResidency::Disabled),
        mtp_dense_bytes(tensor_index),
        layer_bytes_of(tensor_index, 52).unwrap_or(0),
        &|block| layer_bytes_of(tensor_index, block),
        super::slice::discrete_target_slice_override(),
    )?;
    // OPENASR_TIMING=1 attribution: the one residency/slice decision the
    // discrete lane makes, so a run can be checked against its VRAM profile.
    crate::stage_timing::log_detail_event(
        "nemotron_offload",
        format_args!(
            "stage=discrete_residency slice_seconds={} pack_bytes={} ceiling_bytes={} \
             offload_budget_bytes={} mtp_residency={} mtp_bytes={} total_bytes={total} \
             free_bytes={free}",
            plan.slice_seconds,
            pack_weight_bytes(tensor_index, MtpResidency::Disabled),
            binding_ceiling(total, free).unwrap_or(0),
            plan.offload_budget_bytes,
            plan.mtp.as_str(),
            plan.mtp_bytes,
        ),
    );
    Some(plan)
}

/// Pure core of [`resolve_discrete_residency`]: all device inputs are
/// explicit, so the 10/12/16/112 GiB plan table is unit-testable.
fn resolve_discrete_plan(
    total: u64,
    free: u64,
    pack: u64,
    dense_mtp: u64,
    expert_mtp: u64,
    layer_bytes: &dyn Fn(usize) -> Option<u64>,
    explicit_target: Option<u64>,
) -> Option<DiscreteResidencyPlan> {
    let ceiling = binding_ceiling(total, free)?;
    // The provisional budget is priced at the explicit target, or at the 30 s
    // default when deriving the slice. It only decides the starting
    // residency; the final budget is re-priced at the chosen slice below.
    let pricing_slice = explicit_target.unwrap_or(super::slice::PROVISIONAL_PRICING_SLICE_SECONDS);

    let provisional = resolve_offload_budget(
        total,
        free,
        pack,
        ADMISSION_SAFETY_MARGIN_BYTES,
        pricing_slice,
    )?;
    let chosen = plan_offload_layers(provisional, &MOE_BLOCK_OFFLOAD_ORDER, layer_bytes);
    let offloaded: u64 = chosen.iter().filter_map(|block| layer_bytes(*block)).sum();
    let resident = pack.saturating_sub(offloaded);
    let cap = headroom_slice_cap(ceiling, resident);
    let slice_seconds = resolve_slice_seconds(explicit_target, cap);
    let budget = resolve_offload_budget(
        total,
        free,
        pack,
        ADMISSION_SAFETY_MARGIN_BYTES,
        slice_seconds,
    )?;

    // Final trunk layer set at the chosen slice, still with the historical
    // order (block 52 first). The MTP tier is priced against this exact set so
    // enabling it can never change how many trunk layers are offloaded.
    let trunk_chosen = plan_offload_layers(budget, &MOE_BLOCK_OFFLOAD_ORDER, layer_bytes);
    let trunk_only_chosen_bytes: u64 = trunk_chosen
        .iter()
        .filter(|block| **block != 52)
        .filter_map(|block| layer_bytes(*block))
        .sum();
    // Footprint of the trunk plan with block 52's experts treated as
    // non-resident: the baseline every MTP tier prices against. `pack` includes
    // the expert bytes, so subtract the trunk-only offload and then the experts
    // themselves (whether or not the trunk plan already offloaded them).
    let resident_without_mtp_experts = pack
        .saturating_sub(trunk_only_chosen_bytes)
        .saturating_sub(expert_mtp);
    let (mut mtp, mut mtp_bytes) = resolve_mtp_residency(
        ceiling,
        slice_seconds,
        resident_without_mtp_experts,
        dense_mtp,
        expert_mtp,
        // Price the drafter's KV at the engine cap: this resolver also runs
        // during capacity planning, before the request's span exists, and the
        // two call sites must reach the same tier. 144 MiB at the cap is a
        // conservative bound (a normal slice span is a few MiB).
        MTP_KV_BYTES_PER_POSITION
            .saturating_mul(super::capacity::NEMOTRON_TRANSCRIBE_ENGINE_MAX_CONTEXT as u64),
    );
    if let Some(forced) = mtp_residency_override() {
        mtp = forced;
        mtp_bytes =
            match forced {
                MtpResidency::Disabled => 0,
                MtpResidency::DenseOnly => dense_mtp
                    .saturating_add(MTP_KV_BYTES_PER_POSITION.saturating_mul(
                        super::capacity::NEMOTRON_TRANSCRIBE_ENGINE_MAX_CONTEXT as u64,
                    ))
                    .saturating_add(MTP_GRAPH_FOOTPRINT_BYTES),
                MtpResidency::Resident => dense_mtp
                    .saturating_add(expert_mtp)
                    .saturating_add(MTP_KV_BYTES_PER_POSITION.saturating_mul(
                        super::capacity::NEMOTRON_TRANSCRIBE_ENGINE_MAX_CONTEXT as u64,
                    ))
                    .saturating_add(MTP_GRAPH_FOOTPRINT_BYTES),
            };
        crate::stage_timing::log_detail_event(
            "nemotron_offload",
            format_args!(
                "stage=mtp_residency_override tier={} bytes={mtp_bytes}",
                mtp.as_str()
            ),
        );
    }
    let final_blocks: Vec<usize> = match mtp {
        MtpResidency::Disabled => trunk_chosen,
        MtpResidency::DenseOnly => {
            let mut blocks = vec![52];
            blocks.extend(trunk_chosen.into_iter().filter(|block| *block != 52));
            blocks
        }
        MtpResidency::Resident => trunk_chosen
            .into_iter()
            .filter(|block| *block != 52)
            .collect(),
    };
    let offload_budget_bytes: u64 = final_blocks
        .iter()
        .filter_map(|block| layer_bytes(*block))
        .sum();
    Some(DiscreteResidencyPlan {
        offload_budget_bytes,
        slice_seconds,
        mtp,
        mtp_bytes,
    })
}

/// Computes the host residency for one prepared runtime: the offload spec (if
/// any expert tensors must leave the device) and the MTP drafter tier. On a
/// discrete GPU the plan is resolved once and shared with the longform slice
/// policy.
#[derive(Debug, Clone, Default)]
pub(crate) struct HostResidencySpec {
    pub offload: Option<HostWeightOffloadSpec>,
    pub mtp: MtpResidency,
}

pub(crate) fn compute_host_residency(
    backend: GgmlCpuGraphBackend,
    tensor_index: &GgufTensorIndex,
) -> HostResidencySpec {
    match resolve_discrete_residency(backend, tensor_index) {
        Some(plan) => HostResidencySpec {
            offload: spec_for_budget_with_mtp(plan.offload_budget_bytes, tensor_index, plan.mtp),
            mtp: plan.mtp,
        },
        None => HostResidencySpec::default(),
    }
}

/// Build the spec matching a resolved plan. Uses the plan's MTP tier so the
/// loader's in-order walk binds exactly the resident/dense/expert set the
/// planner priced.
fn spec_for_budget_with_mtp(
    budget: u64,
    tensor_index: &GgufTensorIndex,
    mtp: MtpResidency,
) -> Option<HostWeightOffloadSpec> {
    let blocks = plan_offload_layers(budget, mtp.offload_order(), &|block| {
        layer_bytes_of(tensor_index, block)
    });
    spec_for_blocks(&blocks, tensor_index)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pack expert-tensor layout from `nemotron-offloading.md` 3.1: Q2_0
    /// trunk layers 359,202,816 B each, IQ4_NL layers (and the MTP drafter)
    /// 718,405,632 B each.
    const Q2_0_LAYER_BYTES: u64 = 359_202_816;
    const IQ4_NL_LAYER_BYTES: u64 = 718_405_632;
    const GIB: u64 = 1024 * 1024 * 1024;
    const Q2_PACK: u64 = 15_242_619_392;
    const IQ4_PACK: u64 = 21_349_067_264;
    const Q8_PACK: u64 = 36_675_053_792;

    fn recon_layer_bytes(block: usize) -> Option<u64> {
        const Q2_0_BLOCKS: [usize; 17] = [
            1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38,
        ];
        const IQ4_NL_BLOCKS: [usize; 7] = [52, 40, 43, 45, 47, 49, 51];
        if Q2_0_BLOCKS.contains(&block) {
            Some(Q2_0_LAYER_BYTES)
        } else if IQ4_NL_BLOCKS.contains(&block) {
            Some(IQ4_NL_LAYER_BYTES)
        } else {
            None
        }
    }

    #[test]
    fn dead_weights_are_excluded_from_the_planner_footprint() {
        let mut index =
            crate::GgufTensorIndex::empty_for_test(std::path::PathBuf::from("probe.gguf"));
        let tensor = |name: &str, bytes: u64| crate::GgufTensorMetadata {
            name: name.to_owned(),
            dims: vec![bytes, 1],
            ggml_type: 0,
            type_name: "f32".to_owned(),
            size_bytes: bytes,
            offset_bytes: 0,
        };
        index.push_for_test(tensor("loaded.weight", 100));
        index.push_for_test(tensor("token_embd.weight", 374));
        index.push_for_test(tensor("blk.52.attn_q.weight", 52));
        index.push_for_test(tensor("blk.52.ffn_up_exps.weight", 718));
        assert_eq!(
            skipped_weight_names(&index, MtpResidency::Disabled),
            vec![
                "token_embd.weight".to_owned(),
                "blk.52.attn_q.weight".to_owned()
            ]
        );
        // Expert tensors stay in the offload budget; dead weights do not.
        assert_eq!(pack_weight_bytes(&index, MtpResidency::Disabled), 818);
        // With the MTP drafter enabled its dense tensors are loaded too; only
        // the mmap-served embedding table stays skipped.
        assert_eq!(
            skipped_weight_names(&index, MtpResidency::Resident),
            vec!["token_embd.weight".to_owned()]
        );
        assert_eq!(pack_weight_bytes(&index, MtpResidency::Resident), 870);
    }

    #[test]
    fn binding_ceiling_uses_observed_free_when_desktop_holds_vram() {
        // 16 GB card with ~1.65 GiB held by the desktop/driver: the observed
        // ceiling (free - headroom) binds before the 95%-of-total policy one.
        let total = 17_163_091_968u64;
        let free = 15_389_671_424u64; // total - 1,773,420,544 (~1.65 GiB)
        let policy = total * 9_500 / 10_000; // 16,304,937,369
        let observed = free - BROKER_MINIMUM_HEADROOM_BYTES; // 12,274,141,696
        assert_eq!(binding_ceiling(total, free), Some(observed));
        assert!(observed < policy);
    }

    #[test]
    fn binding_ceiling_falls_back_to_policy_when_free_is_unreported() {
        let total = 17_163_091_968u64;
        let policy = total * 9_500 / 10_000;
        assert_eq!(binding_ceiling(total, 0), Some(policy));
    }

    #[test]
    fn binding_ceiling_uses_policy_on_unified_memory() {
        // On a 112 GiB APU nearly all memory reports free, so the policy
        // ceiling binds and no offload is needed (need = 0).
        let total = 112 * 1024u64 * 1024 * 1024;
        assert_eq!(binding_ceiling(total, total), Some(total * 9_500 / 10_000));
    }

    #[test]
    fn zero_budget_offloads_nothing() {
        assert!(plan_offload_layers(0, &MOE_BLOCK_OFFLOAD_ORDER, &recon_layer_bytes).is_empty());
    }

    #[test]
    fn auto_slice_uses_the_memory_cap_or_the_quality_cap() {
        // No override: memory still binds on small cards (14 s), while ample
        // memory stops at the 30 s quality cap instead of growing the slice.
        assert_eq!(resolve_slice_seconds(None, 14), 14);
        assert_eq!(resolve_slice_seconds(None, 43), 30);
        assert_eq!(resolve_slice_seconds(None, 30), 30);
    }

    #[test]
    fn explicit_target_is_still_capped_for_safety() {
        assert_eq!(resolve_slice_seconds(Some(20), 14), 14);
        assert_eq!(resolve_slice_seconds(Some(10), 14), 10);
        assert_eq!(resolve_slice_seconds(Some(60), 43), 30);
        assert_eq!(resolve_slice_seconds(Some(245), 30), 30);
    }

    /// With 112 GiB of GTT the memory bound is above the quality cap, so every
    /// quant resolves to the same 30 s slice. The old 245/230/192 s headroom
    /// slices were tested as transcript quality and lost about half the suite
    /// Recall vs 20-30 s.
    #[test]
    fn unified_apu_cap_is_bounded_by_the_quality_cap() {
        let gtt_total = 112 * GIB;
        let ceiling = binding_ceiling(gtt_total, gtt_total).expect("ceiling");
        for pack in [Q2_PACK, IQ4_PACK, Q8_PACK] {
            assert_eq!(headroom_slice_cap(ceiling, pack), 30, "pack {pack}");
        }
    }

    /// A tighter memory domain still cuts the slice below 30 s, with the
    /// largest pack shrinking first (the gfx1151/q8 OOM failure mode).
    #[test]
    fn headroom_cap_still_binds_under_memory_pressure() {
        // 36 GiB: the q8 pack (34.15 GiB) leaves almost no headroom, while
        // q2 does. At the old 170 MiB/s graph rate 40 GiB was already tight;
        // the re-derived 8 MiB/s rate needs the heap closer to the pack.
        let tight_ceiling = binding_ceiling(36 * GIB, 36 * GIB).expect("ceiling");
        let q2 = headroom_slice_cap(tight_ceiling, Q2_PACK);
        let q8 = headroom_slice_cap(tight_ceiling, Q8_PACK);
        assert_eq!(q2, 30);
        assert!(q8 < 30, "q8 {q8} should shrink under a tight heap");
        assert!(q2 > q8);
    }

    /// At 30 s the whole pack still fits under the 95%-of-GTT ceiling, so the
    /// shared resolver offloads nothing on gfx1151.
    #[test]
    fn unified_apu_keeps_the_whole_pack_resident() {
        let gtt_total = 112 * GIB;
        for pack in [Q2_PACK, IQ4_PACK, Q8_PACK] {
            let budget = resolve_offload_budget(
                gtt_total,
                gtt_total,
                pack,
                ADMISSION_SAFETY_MARGIN_BYTES,
                30,
            )
            .expect("budget");
            assert_eq!(budget, 0, "pack {pack} at 30 s");
        }
    }

    #[test]
    fn recon_deficit_is_covered_by_the_mtp_block_alone() {
        // nemotron-offloading.md 2.3: 715,875,943 B deficit.
        let chosen = plan_offload_layers(715_875_943, &MOE_BLOCK_OFFLOAD_ORDER, &recon_layer_bytes);
        assert_eq!(chosen, vec![52]);
    }

    #[test]
    fn next_tier_is_the_earliest_q2_0_layers() {
        // A ~1 GiB budget covers blk.52 plus the first two Q2_0 trunk layers.
        let chosen =
            plan_offload_layers(1_085_165_671, &MOE_BLOCK_OFFLOAD_ORDER, &recon_layer_bytes);
        assert_eq!(chosen, vec![52, 1, 3]);
    }

    /// Budget is a direct function of the target slice: a longer target leaves
    /// less room for resident experts, with no feedback loop.
    #[test]
    fn decoupled_budget_shrinks_as_target_slice_grows() {
        let total = 17_163_091_968u64;
        let free = total - 773_000_000; // ~0.72 GiB desktop baseline
        let pack = 15_233_819_708u64;
        let short = resolve_offload_budget(total, free, pack, ADMISSION_SAFETY_MARGIN_BYTES, 10)
            .expect("budget");
        let long = resolve_offload_budget(total, free, pack, ADMISSION_SAFETY_MARGIN_BYTES, 20)
            .expect("budget");
        assert!(
            long > short,
            "a 20 s target must offload more than a 10 s target: {long} vs {short}"
        );
        assert_eq!(long - short, graph_footprint_bytes(10));
    }

    /// The decoupled budget must restore some experts on a 16 GB card while
    /// keeping the target slice's graph, the context arena and the admission
    /// margin under the binding ceiling.
    #[test]
    fn decoupled_budget_restores_experts_without_exceeding_the_ceiling() {
        let total = 17_163_091_968u64;
        let free = total - 773_000_000; // ~0.72 GiB desktop baseline
        let pack = 15_233_819_708u64;
        let seconds = 10u64;
        let ceiling = binding_ceiling(total, free).expect("ceiling");
        let budget =
            resolve_offload_budget(total, free, pack, ADMISSION_SAFETY_MARGIN_BYTES, seconds)
                .expect("budget");
        let chosen = plan_offload_layers(budget, &MOE_BLOCK_OFFLOAD_ORDER, &recon_layer_bytes);
        assert!(!chosen.is_empty(), "some experts must remain offloaded");
        assert!(
            chosen.len() < MOE_BLOCK_OFFLOAD_ORDER.len(),
            "the stale fixed footprint must not force all experts off"
        );
        assert_eq!(chosen[0], 52, "MTP block stays first in priority order");

        let offloaded: u64 = chosen.iter().filter_map(|b| recon_layer_bytes(*b)).sum();
        let resident = pack.saturating_sub(offloaded);
        let required = resident
            .saturating_add(CONTEXT_AND_STATE_FOOTPRINT_BYTES)
            .saturating_add(graph_footprint_bytes(seconds))
            .saturating_add(ADMISSION_SAFETY_MARGIN_BYTES);
        assert!(
            required <= ceiling,
            "resident {resident} + graph {} + context + margin must fit under {ceiling}",
            graph_footprint_bytes(seconds)
        );
    }

    /// Helper for the discrete-card sizing cases: after all selected experts
    /// are offloaded, what must still be resident on the device?
    fn post_offload_footprint(
        pack: u64,
        total: u64,
        desktop: u64,
        seconds: u64,
        layer_bytes: &dyn Fn(usize) -> Option<u64>,
    ) -> (u64, u64, usize) {
        let free = total.saturating_sub(desktop);
        let ceiling = binding_ceiling(total, free).expect("ceiling");
        let budget =
            resolve_offload_budget(total, free, pack, ADMISSION_SAFETY_MARGIN_BYTES, seconds)
                .expect("budget");
        let chosen = plan_offload_layers(budget, &MOE_BLOCK_OFFLOAD_ORDER, layer_bytes);
        let offloaded: u64 = chosen.iter().filter_map(|b| layer_bytes(*b)).sum();
        assert!(offloaded > 0);
        let resident = pack.saturating_sub(offloaded);
        let required = resident
            .saturating_add(CONTEXT_AND_STATE_FOOTPRINT_BYTES)
            .saturating_add(graph_footprint_bytes(seconds))
            .saturating_add(ADMISSION_SAFETY_MARGIN_BYTES);
        (required, ceiling, chosen.len())
    }

    /// In the IQ4 tier every expert block uses IQ4-sized tensors.
    /// `recon_layer_bytes` models the Q2 tier (17 Q2 blocks + 7 IQ4 blocks);
    /// using it for IQ4_PACK undercounts offloadable experts by 6.1 GB.
    fn iq4_layer_bytes(block: usize) -> Option<u64> {
        MOE_BLOCK_OFFLOAD_ORDER
            .contains(&block)
            .then_some(IQ4_NL_LAYER_BYTES)
    }

    /// The Windows report's 10 GB card: both published AD tiers fit at a 10 s
    /// slice with 23 of 24 expert blocks offloaded. The rebased 170 MiB/s
    /// budget leaves that 10 GB residency unchanged; the freed block on this
    /// host's 16 GB card comes from the ceiling, not from a smaller 10 GB plan.
    /// Their dense payload is the same 4,107,332,096 B; only the expert tensor
    /// sizes differ.
    #[test]
    fn ten_gib_card_fits_both_ad_quants_after_experts_are_offloaded() {
        let total = 10_239u64 * 1024 * 1024;
        let desktop = 1_476u64 * 1024 * 1024;
        for (name, pack, layers) in [
            (
                "ad_q2_0_m",
                Q2_PACK,
                &recon_layer_bytes as &dyn Fn(usize) -> Option<u64>,
            ),
            (
                "ad_iq4_nl",
                IQ4_PACK,
                &iq4_layer_bytes as &dyn Fn(usize) -> Option<u64>,
            ),
        ] {
            let (required, ceiling, count) =
                post_offload_footprint(pack, total, desktop, 10, layers);
            // The exact number of offloaded blocks is a function of the graph
            // rate; the contract that matters is that the plan fits the card.
            assert!(
                count > 0,
                "{name}: experts must be offloaded on a 10 GiB card"
            );
            assert!(
                required <= ceiling,
                "{name}: resident + graph + context + margin {required} exceeded {ceiling}"
            );
        }
    }

    /// The reduced reserve must keep the plan inside the ceiling on the
    /// mid-size cards too, not just the 10 GiB one.
    #[test]
    fn twelve_and_sixteen_gib_cards_fit_the_residency_plan() {
        let desktop = 1_476u64 * 1024 * 1024;
        for gib in [12u64, 16] {
            let total = gib * GIB;
            let (required, ceiling, count) =
                post_offload_footprint(Q2_PACK, total, desktop, 30, &recon_layer_bytes);
            assert!(count > 0, "{gib} GiB: experts must be offloaded");
            assert!(
                required <= ceiling,
                "{gib} GiB: resident + graph + context + margin {required} exceeded {ceiling}"
            );
        }
    }

    #[test]
    fn iq4_nl_layers_only_after_every_q2_0_layer() {
        // blk.52 + all 17 Q2_0 layers = 6,824,853,504 B; one byte more takes
        // the first IQ4_NL trunk layer (40), not any earlier layer.
        let chosen =
            plan_offload_layers(6_824_853_505, &MOE_BLOCK_OFFLOAD_ORDER, &recon_layer_bytes);
        assert_eq!(
            chosen,
            vec![
                52, 1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40
            ]
        );
    }

    #[test]
    fn impossible_budget_offloads_every_expert_layer() {
        let chosen = plan_offload_layers(u64::MAX, &MOE_BLOCK_OFFLOAD_ORDER, &recon_layer_bytes);
        assert_eq!(chosen.len(), MOE_BLOCK_OFFLOAD_ORDER.len());
        assert_eq!(chosen[0], 52);
        assert_eq!(*chosen.last().expect("non-empty"), 51);
    }

    #[test]
    fn absent_blocks_are_skipped_not_fatal() {
        // Only the MTP drafter present: any positive budget takes it and
        // stops, even if the budget is far larger.
        let chosen = plan_offload_layers(u64::MAX, &MOE_BLOCK_OFFLOAD_ORDER, &|block| {
            (block == 52).then_some(IQ4_NL_LAYER_BYTES)
        });
        assert_eq!(chosen, vec![52]);
    }

    fn spec_index() -> crate::GgufTensorIndex {
        let mut index =
            crate::GgufTensorIndex::empty_for_test(std::path::PathBuf::from("probe.gguf"));
        let tensor = |name: &str, bytes: u64| crate::GgufTensorMetadata {
            name: name.to_owned(),
            dims: vec![bytes, 1],
            ggml_type: 0,
            type_name: "f32".to_owned(),
            size_bytes: bytes,
            offset_bytes: 0,
        };
        // Block 52 (MTP drafter): 100 + 50 B per expert pair; block 1: 200 + 60 B.
        index.push_for_test(tensor("blk.52.ffn_up_exps.weight", 100));
        index.push_for_test(tensor("blk.52.ffn_down_exps.weight", 50));
        index.push_for_test(tensor("blk.1.ffn_up_exps.weight", 200));
        index.push_for_test(tensor("blk.1.ffn_down_exps.weight", 60));
        index
    }

    fn resolve_all(
        spec: &crate::ggml_runtime::HostWeightOffloadSpec,
        index: &crate::GgufTensorIndex,
    ) -> Vec<String> {
        spec.resolve(&|name| index.get(name).map(|metadata| metadata.size_bytes))
    }

    #[test]
    fn spec_for_blocks_names_expert_pairs_in_order() {
        let index = spec_index();
        let spec = spec_for_blocks(&[52, 1], &index).expect("resolvable blocks");
        // The budget is the exact freed sum (410 B), so `resolve` walks the
        // full candidate list and stops once the budget is covered.
        assert_eq!(
            resolve_all(&spec, &index),
            vec![
                "blk.52.ffn_up_exps.weight",
                "blk.52.ffn_down_exps.weight",
                "blk.1.ffn_up_exps.weight",
                "blk.1.ffn_down_exps.weight",
            ]
        );
        assert!(spec_for_blocks(&[], &index).is_none());
        assert!(spec_for_blocks(&[99], &index).is_none());
    }

    #[test]
    fn spec_for_budget_with_mtp_offloads_drafter_first_only_when_disabled() {
        let index = spec_index();
        // A budget covering one layer: Disabled takes the drafter first,
        // Resident takes the first trunk layer instead.
        let disabled =
            spec_for_budget_with_mtp(150, &index, MtpResidency::Disabled).expect("disabled spec");
        assert_eq!(
            resolve_all(&disabled, &index),
            vec!["blk.52.ffn_up_exps.weight", "blk.52.ffn_down_exps.weight",]
        );
        let resident =
            spec_for_budget_with_mtp(260, &index, MtpResidency::Resident).expect("resident spec");
        assert_eq!(
            resolve_all(&resident, &index),
            vec!["blk.1.ffn_up_exps.weight", "blk.1.ffn_down_exps.weight",]
        );
    }

    /// Phase-1 plan table: the MTP tier at 10/12/16/112 GiB. The strict
    /// trunk-first rule must keep MTP off on the 16 GiB card (its reported
    /// deficit is larger than the drafter's dense + KV + graph bytes) and on
    /// the 10 GiB card, while the 112 GiB APU keeps everything resident.
    #[test]
    fn mtp_residency_plan_table() {
        // A realistic free reading is total minus the ~0.72 GiB desktop baseline.
        let free_of = |total: u64| total.saturating_sub(773_000_000);
        // Pack payload the runtime must place: full Q2 pack minus the
        // embedding table and the dense block-52 tensors.
        const DENSE_MTP: u64 = 62_157_824;
        const EXPERT_MTP: u64 = 718_405_632;
        let pack = Q2_PACK - 374_341_632 - DENSE_MTP;
        let plan = |gib: u64| {
            let total = gib * GIB;
            resolve_discrete_plan(
                total,
                free_of(total),
                pack,
                DENSE_MTP,
                EXPERT_MTP,
                &recon_layer_bytes,
                None,
            )
            .expect("plan")
        };
        assert_eq!(plan(10).mtp, MtpResidency::Disabled, "10 GiB card");
        assert_eq!(plan(16).mtp, MtpResidency::Disabled, "16 GiB card");
        let apu = plan(112);
        assert_eq!(apu.mtp, MtpResidency::Resident, "112 GiB APU");
        assert_eq!(apu.offload_budget_bytes, 0, "APU keeps every expert");
        // Whatever the 12 GiB card decides, enabling MTP may never shorten
        // the slice or push a further trunk layer off.
        let twelve = plan(12);
        let twelve_without_mtp = resolve_discrete_plan(
            12 * GIB,
            free_of(12 * GIB),
            pack,
            0,
            0,
            &recon_layer_bytes,
            None,
        )
        .expect("plan");
        assert_eq!(twelve.slice_seconds, twelve_without_mtp.slice_seconds);
        assert!(twelve.offload_budget_bytes >= twelve_without_mtp.offload_budget_bytes);
    }

    /// Enabling MTP must move block 52 to the end of the offload order and
    /// leave the trunk layers alone.
    #[test]
    fn resident_mtp_is_offloaded_last() {
        let chosen = plan_offload_layers(
            Q2_0_LAYER_BYTES + 1,
            MtpResidency::Resident.offload_order(),
            &recon_layer_bytes,
        );
        assert_eq!(chosen, vec![1, 3]);
        let chosen = plan_offload_layers(
            u64::MAX,
            MtpResidency::Resident.offload_order(),
            &recon_layer_bytes,
        );
        assert_eq!(*chosen.last().expect("non-empty"), 52);
    }

    /// Tier pricing: the highest tier that fits wins, and a tier is never
    /// chosen when its bytes push the footprint over the ceiling.
    #[test]
    fn mtp_tier_pricing_prefers_resident_then_dense_then_disabled() {
        const MIB: u64 = 1024 * 1024;
        let slice = 1u64;
        let trunk_overhead = CONTEXT_AND_STATE_FOOTPRINT_BYTES
            + graph_footprint_bytes(slice)
            + ADMISSION_SAFETY_MARGIN_BYTES;
        let resident_trunk = 100 * MIB;
        let dense = 5 * MIB;
        let expert = 30 * MIB;
        let kv = 2 * MIB;
        let mtp_overhead = kv + MTP_GRAPH_FOOTPRINT_BYTES;
        let dense_cost = dense + mtp_overhead;
        let resident_cost = dense_cost + expert;
        let base = resident_trunk + trunk_overhead;

        let price =
            |ceiling: u64| resolve_mtp_residency(ceiling, slice, resident_trunk, dense, expert, kv);
        // Nothing fits.
        assert_eq!(price(base + resident_cost - 1), (MtpResidency::Disabled, 0));
        // The dense-only footprint alone would fit, but speculation needs the
        // experts resident (MTP_SPECULATION_REQUIRES_RESIDENT_EXPERTS).
        assert!(dense_cost < resident_cost);
        assert_eq!(price(base + dense_cost), (MtpResidency::Disabled, 0));
        // Resident fits and is preferred.
        assert_eq!(
            price(base + resident_cost),
            (MtpResidency::Resident, resident_cost)
        );
    }
}
