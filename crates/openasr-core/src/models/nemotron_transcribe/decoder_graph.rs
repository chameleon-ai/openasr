//! Nemotron-transcribe `nemotron_h_moe` decoder.
//!
//! 52-block trunk (23 Mamba-2 blocks interleaved with 24 MoE blocks and 6
//! attention blocks; the blk.52 MTP/NextN drafter is excluded - it is a
//! speculative-decoding drafter, not a trunk component). Every block is
//! preceded by one shared RMS norm (`attn_norm`); the attention blocks are
//! causal NoPE with a 32:2 GQA layout; the MoE blocks are sigmoid top-6
//! routing with relu-squared experts plus a relu-squared shared expert; the
//! Mamba blocks are the standard Mamba-2 mixer with a causal conv1d and a
//! grouped RMS norm before `ssm_out`. The trunk ends with an RMS norm
//! (`output_norm`) and the (untied) `output` linear head.
//!
//! State is split between a caller-owned resident arena (per-attention-block
//! K/V cache, per-mamba-block SSM state and conv state) and host-side
//! book-keeping (`NemotronTranscribeDecoderRuntime::reset` zeroes the mamba
//! state between utterances). The graph is rebuilt per call; weights stay
//! bound from the load context, only activations allocate.

use thiserror::Error;

use crate::ggml_runtime::{
    GgmlCpuGraphBackend, GgmlCpuGraphBuilder, GgmlCpuGraphConfig, GgmlCpuGraphError,
    GgmlCpuGraphRunner, GgmlCpuTensor, GgmlLoadedTensor, GgmlLoadedWeightContext, GgmlStaticTensor,
    GgmlStaticTensorArena,
};
use crate::nn::half::f32_to_f16_bits;
use crate::nn::norm::{RmsNormSteps, apply_rms_norm};

#[derive(Debug, Error)]
pub(crate) enum NemotronTranscribeDecoderError {
    #[error("nemotron-transcribe decoder shape error: {reason}")]
    Shape { reason: String },
    #[error("nemotron-transcribe decoder missing weight tensor '{name}'")]
    MissingWeight { name: String },
    #[error("nemotron-transcribe decoder GGML backend failed at {stage}: {source}")]
    Ggml {
        stage: &'static str,
        source: GgmlCpuGraphError,
    },
}

fn ggml_err(
    stage: &'static str,
) -> impl Fn(GgmlCpuGraphError) -> NemotronTranscribeDecoderError + Copy {
    move |source| NemotronTranscribeDecoderError::Ggml { stage, source }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlockType {
    Mamba,
    Attention,
    Moe,
}

/// Trunk block classification from the pack's per-block hparam arrays
/// (`attention.head_count_kv` and `feed_forward_length`): attention iff kv
/// heads are declared and `n_ff == 0`, MoE iff `n_ff != 0`, mamba otherwise.
/// Const so the inventory stays exactly the published generation.
pub(crate) const BLOCK_TYPES: [BlockType; 52] = [
    // 0 mamba, 1 moe, 2 mamba, 3 moe, 4 mamba, 5 attn,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Attention,
    // 6 moe, 7 mamba, 8 moe, 9 mamba, 10 moe, 11 mamba, 12 attn
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Attention,
    // 13 moe, 14 mamba, 15 moe, 16 mamba, 17 moe, 18 mamba, 19 attn
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Attention,
    // 20 moe, 21 mamba, 22 moe, 23 mamba, 24 moe, 25 mamba, 26 attn
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Attention,
    // 27 moe, 28 mamba, 29 moe, 30 mamba, 31 moe, 32 mamba, 33 attn
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Attention,
    // 34 moe, 35 mamba, 36 moe, 37 mamba, 38 moe, 39 mamba, 40 moe
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    // 41 mamba, 42 attn, 43 moe, 44 mamba, 45 moe, 46 mamba, 47 moe
    BlockType::Mamba,
    BlockType::Attention,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
    // 48 mamba, 49 moe, 50 mamba, 51 moe
    BlockType::Mamba,
    BlockType::Moe,
    BlockType::Mamba,
    BlockType::Moe,
];

const SSM_IN_ROW: usize = 2 * NEMOTRON_TRANSCRIBE_SSM_D_INNER
    + 2 * NEMOTRON_TRANSCRIBE_SSM_GROUP * NEMOTRON_TRANSCRIBE_SSM_D_STATE
    + NEMOTRON_TRANSCRIBE_SSM_DT_RANK;
const NEMOTRON_TRANSCRIBE_HIDDEN: usize = 2688;
const NEMOTRON_TRANSCRIBE_VOCAB: usize = 131072;
const NEMOTRON_TRANSCRIBE_SSM_D_CONV: usize = 4;
const NEMOTRON_TRANSCRIBE_SSM_D_STATE: usize = 128;
const NEMOTRON_TRANSCRIBE_SSM_GROUP: usize = 8;
const NEMOTRON_TRANSCRIBE_SSM_D_INNER: usize = 4096;
const NEMOTRON_TRANSCRIBE_SSM_DT_RANK: usize = 64;
const NEMOTRON_TRANSCRIBE_SSM_HEAD_DIM: usize =
    NEMOTRON_TRANSCRIBE_SSM_D_INNER / NEMOTRON_TRANSCRIBE_SSM_DT_RANK;
const NEMOTRON_TRANSCRIBE_CONV_CHANNELS: usize = NEMOTRON_TRANSCRIBE_SSM_D_INNER
    + 2 * NEMOTRON_TRANSCRIBE_SSM_GROUP * NEMOTRON_TRANSCRIBE_SSM_D_STATE;
const NEMOTRON_TRANSCRIBE_ATTN_HEADS: usize = 32;
const NEMOTRON_TRANSCRIBE_ATTN_KV_HEADS: usize = 2;
const NEMOTRON_TRANSCRIBE_ATTN_HEAD_DIM: usize = 128;
const NEMOTRON_TRANSCRIBE_ATTN_SCALE: f32 = 0.088_388_346; // 1 / sqrt(128)
const NEMOTRON_TRANSCRIBE_EXPERT_COUNT: usize = 128;
const NEMOTRON_TRANSCRIBE_EXPERT_USED: usize = 6;
const NEMOTRON_TRANSCRIBE_EXPERT_WEIGHTS_SCALE: f32 = 2.5;
const NEMOTRON_TRANSCRIBE_NORM_EPS: f32 = 1e-5;
const SSM_STATE_FLOATS: usize = NEMOTRON_TRANSCRIBE_SSM_D_STATE
    * NEMOTRON_TRANSCRIBE_SSM_HEAD_DIM
    * NEMOTRON_TRANSCRIBE_SSM_DT_RANK;
const CONV_STATE_FLOATS: usize =
    (NEMOTRON_TRANSCRIBE_SSM_D_CONV - 1) * NEMOTRON_TRANSCRIBE_CONV_CHANNELS;

/// Maximum prompt rows fed to one decoder graph computation during prefill.
///
/// The decoder's per-graph activation scratch scales with the number of rows
/// in a single forward pass (attention scores are `(span, t, heads)`, and the
/// 52-block MoE trunk allocates intermediates per row). With one-shot prefill
/// `t == span == the whole segment`, so graph memory grows with segment length
/// and a long segment cannot be admitted on a discrete GPU. Chunking keeps
/// `t` bounded by this constant while `span` still covers the whole written
/// prefix (the incremental KV writes and the `write_start`-aware causal mask
/// already support that). The recurrent Mamba/conv state and KV rows persist
/// in the arenas across chunks, so the result is equivalent to one-shot
/// prefill, with graph memory independent of segment length.
const PREFILL_CHUNK_ROWS: usize = 64;

/// Yields `(write_start, rows)` for each chunk of a `total`-row prefill.
/// Pure so the chunking math is unit-testable without a pack.
fn prefill_chunk_spans(total: usize, chunk_rows: usize) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut write_start = 0usize;
    while write_start < total {
        let rows = (total - write_start).min(chunk_rows);
        spans.push((write_start, rows));
        write_start += rows;
    }
    spans
}

fn rms_weight<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    input: GgmlCpuTensor<'a>,
    weight: GgmlCpuTensor<'a>,
    name: &'static str,
) -> Result<GgmlCpuTensor<'a>, NemotronTranscribeDecoderError> {
    apply_rms_norm(
        graph,
        input,
        NEMOTRON_TRANSCRIBE_NORM_EPS,
        weight,
        RmsNormSteps {
            norm: name,
            scale: name,
        },
        |stage, source| NemotronTranscribeDecoderError::Ggml { stage, source },
    )
}

fn linear<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    weight: GgmlCpuTensor<'a>,
    input: GgmlCpuTensor<'a>,
    stage: &'static str,
) -> Result<GgmlCpuTensor<'a>, NemotronTranscribeDecoderError> {
    graph.mul_mat(weight, input).map_err(ggml_err(stage))
}

fn relu_sqr<'a>(
    graph: &GgmlCpuGraphBuilder<'a>,
    input: GgmlCpuTensor<'a>,
    stage: &'static str,
) -> Result<GgmlCpuTensor<'a>, NemotronTranscribeDecoderError> {
    let relu = graph.relu(input).map_err(ggml_err(stage))?;
    graph.sqr(relu).map_err(ggml_err(stage))
}

struct MambaBlockWeights<'a> {
    attn_norm: GgmlCpuTensor<'a>,
    ssm_in: GgmlCpuTensor<'a>,
    ssm_conv1d: GgmlCpuTensor<'a>,
    ssm_conv1d_b: GgmlCpuTensor<'a>,
    ssm_dt_b: GgmlCpuTensor<'a>,
    ssm_a: GgmlCpuTensor<'a>,
    ssm_d: GgmlCpuTensor<'a>,
    ssm_norm: GgmlCpuTensor<'a>,
    ssm_out: GgmlCpuTensor<'a>,
}

struct AttentionBlockWeights<'a> {
    attn_norm: GgmlCpuTensor<'a>,
    attn_q: GgmlCpuTensor<'a>,
    attn_k: GgmlCpuTensor<'a>,
    attn_v: GgmlCpuTensor<'a>,
    attn_output: GgmlCpuTensor<'a>,
}

struct MoeBlockWeights<'a> {
    attn_norm: GgmlCpuTensor<'a>,
    ffn_gate_inp: GgmlCpuTensor<'a>,
    exp_probs_b: GgmlCpuTensor<'a>,
    ffn_up_exps: GgmlCpuTensor<'a>,
    ffn_down_exps: GgmlCpuTensor<'a>,
    ffn_up_shexp: GgmlCpuTensor<'a>,
    ffn_down_shexp: GgmlCpuTensor<'a>,
}

enum BlockWeights<'a> {
    Mamba(MambaBlockWeights<'a>),
    Attention(AttentionBlockWeights<'a>),
    Moe(MoeBlockWeights<'a>),
}

fn loaded_tensor<'a>(
    loaded: &GgmlLoadedWeightContext,
    name: &str,
) -> Result<GgmlCpuTensor<'a>, NemotronTranscribeDecoderError> {
    loaded
        .tensor(name)
        .map(GgmlLoadedTensor::as_graph_tensor)
        .ok_or_else(|| NemotronTranscribeDecoderError::MissingWeight {
            name: name.to_string(),
        })
}

pub(crate) struct DecoderWeights<'a> {
    output_norm: GgmlCpuTensor<'a>,
    output: GgmlCpuTensor<'a>,
    blocks: Vec<BlockWeights<'a>>,
    /// The block-52 MTP/NextN drafter, bound only when the residency plan
    /// enabled it. `None` keeps the historical loaded set exactly.
    mtp: Option<MtpWeights<'a>>,
}

/// Dense + router weights of the block-52 MTP/NextN drafter. The expert and
/// shared-expert tensors live here too; when only `DenseOnly` residency is
/// affordable those two expert tensors are offloaded to host memory by the
/// same spec the trunk uses, and the MTP graph is never built.
struct MtpWeights<'a> {
    attn_norm: GgmlCpuTensor<'a>,
    attn_q: GgmlCpuTensor<'a>,
    attn_k: GgmlCpuTensor<'a>,
    attn_v: GgmlCpuTensor<'a>,
    attn_output: GgmlCpuTensor<'a>,
    post_attention_norm: GgmlCpuTensor<'a>,
    ffn_gate_inp: GgmlCpuTensor<'a>,
    exp_probs_b: GgmlCpuTensor<'a>,
    ffn_up_exps: GgmlCpuTensor<'a>,
    ffn_down_exps: GgmlCpuTensor<'a>,
    ffn_up_shexp: GgmlCpuTensor<'a>,
    ffn_down_shexp: GgmlCpuTensor<'a>,
    nextn_eh_proj: GgmlCpuTensor<'a>,
    nextn_enorm: GgmlCpuTensor<'a>,
    nextn_hnorm: GgmlCpuTensor<'a>,
    nextn_shared_head_norm: GgmlCpuTensor<'a>,
}

fn build_mtp_weights<'a>(
    loaded: &GgmlLoadedWeightContext,
) -> Result<MtpWeights<'a>, NemotronTranscribeDecoderError> {
    let p = "blk.52";
    Ok(MtpWeights {
        attn_norm: loaded_tensor(loaded, &format!("{p}.attn_norm.weight"))?,
        attn_q: loaded_tensor(loaded, &format!("{p}.attn_q.weight"))?,
        attn_k: loaded_tensor(loaded, &format!("{p}.attn_k.weight"))?,
        attn_v: loaded_tensor(loaded, &format!("{p}.attn_v.weight"))?,
        attn_output: loaded_tensor(loaded, &format!("{p}.attn_output.weight"))?,
        post_attention_norm: loaded_tensor(loaded, &format!("{p}.post_attention_norm.weight"))?,
        ffn_gate_inp: loaded_tensor(loaded, &format!("{p}.ffn_gate_inp.weight"))?,
        exp_probs_b: loaded_tensor(loaded, &format!("{p}.exp_probs_b.bias"))?,
        ffn_up_exps: loaded_tensor(loaded, &format!("{p}.ffn_up_exps.weight"))?,
        ffn_down_exps: loaded_tensor(loaded, &format!("{p}.ffn_down_exps.weight"))?,
        ffn_up_shexp: loaded_tensor(loaded, &format!("{p}.ffn_up_shexp.weight"))?,
        ffn_down_shexp: loaded_tensor(loaded, &format!("{p}.ffn_down_shexp.weight"))?,
        nextn_eh_proj: loaded_tensor(loaded, &format!("{p}.nextn.eh_proj.weight"))?,
        nextn_enorm: loaded_tensor(loaded, &format!("{p}.nextn.enorm.weight"))?,
        nextn_hnorm: loaded_tensor(loaded, &format!("{p}.nextn.hnorm.weight"))?,
        nextn_shared_head_norm: loaded_tensor(
            loaded,
            &format!("{p}.nextn.shared_head_norm.weight"),
        )?,
    })
}

pub(crate) fn build_decoder_weights<'a>(
    loaded: &GgmlLoadedWeightContext,
    load_mtp: bool,
) -> Result<DecoderWeights<'a>, NemotronTranscribeDecoderError> {
    let mut blocks = Vec::with_capacity(BLOCK_TYPES.len());
    for (index, &kind) in BLOCK_TYPES.iter().enumerate() {
        let p = format!("blk.{index}");
        match kind {
            BlockType::Mamba => blocks.push(BlockWeights::Mamba(MambaBlockWeights {
                attn_norm: loaded_tensor(loaded, &format!("{p}.attn_norm.weight"))?,
                ssm_in: loaded_tensor(loaded, &format!("{p}.ssm_in.weight"))?,
                ssm_conv1d: loaded_tensor(loaded, &format!("{p}.ssm_conv1d.weight"))?,
                ssm_conv1d_b: loaded_tensor(loaded, &format!("{p}.ssm_conv1d.bias"))?,
                ssm_dt_b: loaded_tensor(loaded, &format!("{p}.ssm_dt.bias"))?,
                ssm_a: loaded_tensor(loaded, &format!("{p}.ssm_a"))?,
                ssm_d: loaded_tensor(loaded, &format!("{p}.ssm_d"))?,
                ssm_norm: loaded_tensor(loaded, &format!("{p}.ssm_norm.weight"))?,
                ssm_out: loaded_tensor(loaded, &format!("{p}.ssm_out.weight"))?,
            })),
            BlockType::Attention => blocks.push(BlockWeights::Attention(AttentionBlockWeights {
                attn_norm: loaded_tensor(loaded, &format!("{p}.attn_norm.weight"))?,
                attn_q: loaded_tensor(loaded, &format!("{p}.attn_q.weight"))?,
                attn_k: loaded_tensor(loaded, &format!("{p}.attn_k.weight"))?,
                attn_v: loaded_tensor(loaded, &format!("{p}.attn_v.weight"))?,
                attn_output: loaded_tensor(loaded, &format!("{p}.attn_output.weight"))?,
            })),
            BlockType::Moe => blocks.push(BlockWeights::Moe(MoeBlockWeights {
                attn_norm: loaded_tensor(loaded, &format!("{p}.attn_norm.weight"))?,
                ffn_gate_inp: loaded_tensor(loaded, &format!("{p}.ffn_gate_inp.weight"))?,
                exp_probs_b: loaded_tensor(loaded, &format!("{p}.exp_probs_b.bias"))?,
                ffn_up_exps: loaded_tensor(loaded, &format!("{p}.ffn_up_exps.weight"))?,
                ffn_down_exps: loaded_tensor(loaded, &format!("{p}.ffn_down_exps.weight"))?,
                ffn_up_shexp: loaded_tensor(loaded, &format!("{p}.ffn_up_shexp.weight"))?,
                ffn_down_shexp: loaded_tensor(loaded, &format!("{p}.ffn_down_shexp.weight"))?,
            })),
        }
    }
    Ok(DecoderWeights {
        output_norm: loaded_tensor(loaded, "output_norm.weight")?,
        output: loaded_tensor(loaded, "output.weight")?,
        blocks,
        mtp: if load_mtp {
            Some(build_mtp_weights(loaded)?)
        } else {
            None
        },
    })
}

struct MambaCache<'a> {
    ssm_state: GgmlCpuTensor<'a>,
    conv_state: GgmlCpuTensor<'a>,
    ids: GgmlCpuTensor<'a>,
}

#[allow(clippy::too_many_arguments)]
fn mamba_block<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    weights: &MambaBlockWeights<'a>,
    normed: GgmlCpuTensor<'a>,
    cache: &MambaCache<'a>,
    t: usize,
) -> Result<GgmlCpuTensor<'a>, NemotronTranscribeDecoderError> {
    let map = ggml_err("mamba");
    let esz = std::mem::size_of::<f32>();
    let zx_bcdt = linear(graph, weights.ssm_in, normed, "mamba_ssm_in")?; // (10304, T)
    // z: rows [0, 4096)
    let z = graph
        .view_3d(
            zx_bcdt,
            NEMOTRON_TRANSCRIBE_SSM_D_INNER,
            t,
            1,
            SSM_IN_ROW * esz,
            SSM_IN_ROW * esz * t,
            0,
        )
        .map_err(map)?;
    let z = graph
        .reshape_4d(
            graph.cont(z).map_err(map)?,
            NEMOTRON_TRANSCRIBE_SSM_HEAD_DIM,
            NEMOTRON_TRANSCRIBE_SSM_DT_RANK,
            t,
            1,
        )
        .map_err(map)?;
    // xBC: rows [4096, 10240)
    let x_bc = graph
        .view_3d(
            zx_bcdt,
            NEMOTRON_TRANSCRIBE_CONV_CHANNELS,
            t,
            1,
            SSM_IN_ROW * esz,
            SSM_IN_ROW * esz * t,
            NEMOTRON_TRANSCRIBE_SSM_D_INNER * esz,
        )
        .map_err(map)?;
    // dt: rows [10240, 10304)
    let dt = graph
        .view_3d(
            zx_bcdt,
            NEMOTRON_TRANSCRIBE_SSM_DT_RANK,
            t,
            1,
            SSM_IN_ROW * esz,
            SSM_IN_ROW * esz * t,
            (2 * NEMOTRON_TRANSCRIBE_SSM_D_INNER
                + 2 * NEMOTRON_TRANSCRIBE_SSM_GROUP * NEMOTRON_TRANSCRIBE_SSM_D_STATE)
                * esz,
        )
        .map_err(map)?;
    let dt = graph.cont(dt).map_err(map)?;
    let dt = graph.add(dt, weights.ssm_dt_b).map_err(map)?;

    // Causal conv1d: [conv_state | xBC] -> ssm_conv -> bias -> silu.
    let x_bc_t = graph
        .cont(graph.transpose(x_bc).map_err(map)?)
        .map_err(map)?;
    let conv_x = graph.concat(cache.conv_state, x_bc_t, 0).map_err(map)?;
    let x_bc_c = graph.ssm_conv(conv_x, weights.ssm_conv1d).map_err(map)?;
    let x_bc_c = graph.add(x_bc_c, weights.ssm_conv1d_b).map_err(map)?;
    let x_bc_c = graph.silu(x_bc_c).map_err(map)?;

    // Persist the trailing d_conv-1 rows as the next conv state.
    let conv_row = (t + NEMOTRON_TRANSCRIBE_SSM_D_CONV - 1) * esz;
    let last = graph
        .view_3d(
            conv_x,
            NEMOTRON_TRANSCRIBE_SSM_D_CONV - 1,
            NEMOTRON_TRANSCRIBE_CONV_CHANNELS,
            1,
            conv_row,
            conv_row,
            t * esz,
        )
        .map_err(map)?;
    let last = graph.cont(last).map_err(map)?;
    let conv_write = graph.cpy_into_view(last, cache.conv_state).map_err(map)?;
    graph.add_side_effect_root(conv_write).map_err(map)?;

    // SSM scan over the whole sequence at once (K = 1).
    let x_scan = graph
        .view_4d(
            x_bc_c,
            NEMOTRON_TRANSCRIBE_SSM_HEAD_DIM,
            NEMOTRON_TRANSCRIBE_SSM_DT_RANK,
            t,
            1,
            NEMOTRON_TRANSCRIBE_SSM_HEAD_DIM * esz,
            NEMOTRON_TRANSCRIBE_CONV_CHANNELS * esz,
            NEMOTRON_TRANSCRIBE_CONV_CHANNELS * esz * t,
            0,
        )
        .map_err(map)?;
    let b = graph
        .view_4d(
            x_bc_c,
            NEMOTRON_TRANSCRIBE_SSM_D_STATE,
            NEMOTRON_TRANSCRIBE_SSM_GROUP,
            t,
            1,
            NEMOTRON_TRANSCRIBE_SSM_D_STATE * esz,
            NEMOTRON_TRANSCRIBE_CONV_CHANNELS * esz,
            NEMOTRON_TRANSCRIBE_CONV_CHANNELS * esz * t,
            NEMOTRON_TRANSCRIBE_SSM_D_INNER * esz,
        )
        .map_err(map)?;
    let c = graph
        .view_4d(
            x_bc_c,
            NEMOTRON_TRANSCRIBE_SSM_D_STATE,
            NEMOTRON_TRANSCRIBE_SSM_GROUP,
            t,
            1,
            NEMOTRON_TRANSCRIBE_SSM_D_STATE * esz,
            NEMOTRON_TRANSCRIBE_CONV_CHANNELS * esz,
            NEMOTRON_TRANSCRIBE_CONV_CHANNELS * esz * t,
            (NEMOTRON_TRANSCRIBE_SSM_D_INNER
                + NEMOTRON_TRANSCRIBE_SSM_GROUP * NEMOTRON_TRANSCRIBE_SSM_D_STATE)
                * esz,
        )
        .map_err(map)?;
    let scan = graph
        .ssm_scan(
            cache.ssm_state,
            x_scan,
            dt,
            weights.ssm_a,
            b,
            c,
            cache.ids,
            1,
        )
        .map_err(map)?;
    // Scan output: [y (nelements(x)) | final state (d_state*d_inner)] 1D.
    let y_elems = NEMOTRON_TRANSCRIBE_SSM_D_INNER * t;
    let y = graph
        .view_4d(
            scan,
            NEMOTRON_TRANSCRIBE_SSM_HEAD_DIM,
            NEMOTRON_TRANSCRIBE_SSM_DT_RANK,
            t,
            1,
            NEMOTRON_TRANSCRIBE_SSM_HEAD_DIM * esz,
            NEMOTRON_TRANSCRIBE_SSM_D_INNER * esz,
            NEMOTRON_TRANSCRIBE_SSM_D_INNER * esz * t,
            0,
        )
        .map_err(map)?;
    let state_new = graph
        .view_1d(
            scan,
            NEMOTRON_TRANSCRIBE_SSM_D_STATE * NEMOTRON_TRANSCRIBE_SSM_D_INNER,
            y_elems * esz,
        )
        .map_err(map)?;
    let state_new = graph.cont(state_new).map_err(map)?;
    let state_new = graph
        .reshape_4d(
            state_new,
            NEMOTRON_TRANSCRIBE_SSM_D_STATE,
            NEMOTRON_TRANSCRIBE_SSM_HEAD_DIM,
            NEMOTRON_TRANSCRIBE_SSM_DT_RANK,
            1,
        )
        .map_err(map)?;
    let ssm_write = graph
        .cpy_into_view(state_new, cache.ssm_state)
        .map_err(map)?;
    graph.add_side_effect_root(ssm_write).map_err(map)?;

    // Skip connection (per SSM head) and z-gating.
    let y = graph
        .add(y, graph.mul(x_scan, weights.ssm_d).map_err(map)?)
        .map_err(map)?;
    let y = graph
        .swiglu_split(graph.cont(z).map_err(map)?, y)
        .map_err(map)?;

    // Grouped RMS norm over (d_inner/n_group, n_group), then ssm_out.
    let y = graph
        .reshape_4d(
            y,
            NEMOTRON_TRANSCRIBE_SSM_D_INNER / NEMOTRON_TRANSCRIBE_SSM_GROUP,
            NEMOTRON_TRANSCRIBE_SSM_GROUP,
            t,
            1,
        )
        .map_err(map)?;
    let y = rms_weight(graph, y, weights.ssm_norm, "mamba_ssm_norm")?;
    let y = graph
        .reshape_2d(y, NEMOTRON_TRANSCRIBE_SSM_D_INNER, t)
        .map_err(map)?;
    linear(graph, weights.ssm_out, y, "mamba_ssm_out")
}

/// Head layout of one attention sub-layer. The trunk and the MTP drafter share
/// the 32:2 GQA shape today, but keeping it explicit lets the MTP graph be
/// exercised at small dimensions in tests instead of needing a full-size pack.
#[derive(Debug, Clone, Copy)]
struct AttentionGeometry {
    head_dim: usize,
    q_heads: usize,
    kv_heads: usize,
    scale: f32,
}

const TRUNK_ATTENTION_GEOMETRY: AttentionGeometry = AttentionGeometry {
    head_dim: NEMOTRON_TRANSCRIBE_ATTN_HEAD_DIM,
    q_heads: NEMOTRON_TRANSCRIBE_ATTN_HEADS,
    kv_heads: NEMOTRON_TRANSCRIBE_ATTN_KV_HEADS,
    scale: NEMOTRON_TRANSCRIBE_ATTN_SCALE,
};

/// Expert-MoE layout of one MoE sub-layer, same role as
/// [`AttentionGeometry`]: production passes the pinned constants, tests pass
/// small ones.
#[derive(Debug, Clone, Copy)]
struct MoeGeometry {
    hidden: usize,
    expert_count: usize,
    expert_used: usize,
    weights_scale: f32,
}

const TRUNK_MOE_GEOMETRY: MoeGeometry = MoeGeometry {
    hidden: NEMOTRON_TRANSCRIBE_HIDDEN,
    expert_count: NEMOTRON_TRANSCRIBE_EXPERT_COUNT,
    expert_used: NEMOTRON_TRANSCRIBE_EXPERT_USED,
    weights_scale: NEMOTRON_TRANSCRIBE_EXPERT_WEIGHTS_SCALE,
};

struct AttentionCache<'a> {
    arena_k: GgmlCpuTensor<'a>,
    arena_v: GgmlCpuTensor<'a>,
    write_rows: GgmlCpuTensor<'a>,
    span: usize,
    max_positions: usize,
}

#[allow(clippy::too_many_arguments)]
fn attention_block<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    weights: &AttentionBlockWeights<'a>,
    normed: GgmlCpuTensor<'a>,
    cache: &AttentionCache<'a>,
    t: usize,
    prefill_mask: Option<GgmlCpuTensor<'a>>,
    geometry: AttentionGeometry,
) -> Result<GgmlCpuTensor<'a>, NemotronTranscribeDecoderError> {
    let map = ggml_err("attn");
    let esz = std::mem::size_of::<f32>();
    let q = linear(graph, weights.attn_q, normed, "attn_q")?;
    let k = linear(graph, weights.attn_k, normed, "attn_k")?;
    let v = linear(graph, weights.attn_v, normed, "attn_v")?;
    let q4 = graph
        .reshape_4d(q, geometry.head_dim, geometry.q_heads, t, 1)
        .map_err(map)?;
    let k4 = graph
        .reshape_4d(k, geometry.head_dim, geometry.kv_heads, t, 1)
        .map_err(map)?;
    let v4 = graph
        .reshape_4d(v, geometry.head_dim, geometry.kv_heads, t, 1)
        .map_err(map)?;
    // Write K/V at rows [p0, p0+t) of the resident span.
    let k_rows = graph
        .cont(graph.permute(k4, 0, 2, 1, 3).map_err(map)?)
        .map_err(map)?;
    let v_rows = graph
        .cont(graph.permute(v4, 0, 2, 1, 3).map_err(map)?)
        .map_err(map)?;
    let k_write = graph
        .set_kv_rows(cache.arena_k, k_rows, cache.write_rows)
        .map_err(map)?;
    graph.add_kv_write_root(k_write).map_err(map)?;
    let v_write = graph
        .set_kv_rows(cache.arena_v, v_rows, cache.write_rows)
        .map_err(map)?;
    graph.add_kv_write_root(v_write).map_err(map)?;
    // NoPE attention over the resident span. Flash attention is avoided on
    // this backend (it silently yields all-zero outputs for this shape);
    // the naive path (mul_mat + soft_max_ext) is what the rest of the
    // hybrid families use. GQA broadcasts natively in mul_mat.
    let span = cache.span;
    let k_span = graph
        .view_3d(
            cache.arena_k,
            geometry.head_dim,
            span,
            geometry.kv_heads,
            geometry.head_dim * esz,
            geometry.head_dim * cache.max_positions * esz,
            0,
        )
        .map_err(map)?;
    let v_span = graph
        .view_3d(
            cache.arena_v,
            geometry.head_dim,
            span,
            geometry.kv_heads,
            geometry.head_dim * esz,
            geometry.head_dim * cache.max_positions * esz,
            0,
        )
        .map_err(map)?;
    // Keep (head_dim, span, kv_heads) layout; q permuted to (head_dim, t, heads).
    // The span views are row-contiguous slices of the resident arenas: dim 0 is
    // head_dim with the element-size stride, which is all `mul_mat` requires of
    // its LHS (the CPU kernel indexes rows via nb01/nb02, and the HIP backend's
    // supports_op checks only nb0). Passing the strided view straight in avoids
    // a full-span contiguous copy of K per layer per step.
    let q3 = graph
        .cont(graph.permute(q4, 0, 2, 1, 3).map_err(map)?)
        .map_err(map)?;
    let scores = graph.mul_mat(k_span, q3).map_err(map)?; // (span, t, heads)
    let probs = graph
        .soft_max_ext(scores, prefill_mask, geometry.scale, 0.0)
        .map_err(map)?;
    // The context matmul contracts over the span, so its LHS needs the span as
    // dim 0 with the element-size stride -- a layout the head_dim-innermost
    // arena cannot expose as a view. Permute the strided span view and make it
    // contiguous in one pass; the old code made two full-span copies here (a
    // contiguous (head_dim, span, kv_heads) intermediate, then its transpose).
    let v_t = graph
        .cont(graph.permute(v_span, 1, 0, 2, 3).map_err(map)?)
        .map_err(map)?; // (span, head_dim, kv_heads)
    let context = graph.mul_mat(v_t, probs).map_err(map)?; // (head_dim, t, heads)
    let merged = graph
        .cont(graph.permute(context, 0, 2, 1, 3).map_err(map)?)
        .map_err(map)?;
    let merged = graph
        .reshape_2d(merged, geometry.head_dim * geometry.q_heads, t)
        .map_err(map)?;
    linear(graph, weights.attn_output, merged, "attn_output")
}

fn moe_block<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    weights: &MoeBlockWeights<'a>,
    normed: GgmlCpuTensor<'a>,
    t: usize,
    geometry: MoeGeometry,
) -> Result<GgmlCpuTensor<'a>, NemotronTranscribeDecoderError> {
    let map = ggml_err("moe");
    let esz = std::mem::size_of::<f32>();
    // Router (F32 in trunk, BF16 at blk.52). `mul_mat` has no BF16 kernel, so a
    // BF16 router is converted to F32 in-graph; the trunk's F32 router is
    // returned untouched.
    let router_weight = graph.cast_to_f32(weights.ffn_gate_inp).map_err(map)?;
    let router = linear(graph, router_weight, normed, "moe_router")?; // (128, T)
    let probs = graph.sigmoid(router).map_err(map)?;
    // Top-6 by biased sigmoid score (DeepSeek-style selection bias; the raw
    // sigmoid probabilities stay unbiased and are used for the weights).
    let selection_probs = graph.add(probs, weights.exp_probs_b).map_err(map)?;
    let selected = graph
        .argsort_top_k(selection_probs, geometry.expert_used)
        .map_err(map)?; // (6, T)
    let selected = graph.cont(selected).map_err(map)?;
    // Gather the sigmoid weights, normalize, scale, apply.
    let probs_3d = graph
        .reshape_3d(probs, 1, geometry.expert_count, t)
        .map_err(map)?;
    let weights_3d = graph.get_rows(probs_3d, selected).map_err(map)?; // (1, 6, T)
    let weights_2d = graph
        .reshape_2d(weights_3d, geometry.expert_used, t)
        .map_err(map)?;
    let sum = graph.sum_rows(weights_2d).map_err(map)?; // (1, T)
    let sum = graph.clamp(sum, 6.103_515_6e-5, f32::MAX).map_err(map)?;
    let weights_2d = graph.div(weights_2d, sum).map_err(map)?;
    let weights_2d = graph
        .scale(weights_2d, geometry.weights_scale)
        .map_err(map)?;
    let expert_weights = graph
        .reshape_3d(weights_2d, 1, geometry.expert_used, t)
        .map_err(map)?;

    // Expert FFN: relu-squared, no gate. mul_mat_id over [in, out, expert].
    let tokens = graph
        .reshape_3d(normed, geometry.hidden, 1, t)
        .map_err(map)?;
    let up = graph
        .mul_mat_id(weights.ffn_up_exps, tokens, selected)
        .map_err(map)?; // (1856, 6, T)
    let act = relu_sqr(graph, up, "moe_relu_sqr")?;
    let experts = graph
        .mul_mat_id(weights.ffn_down_exps, act, selected)
        .map_err(map)?; // (2688, 6, T)
    let experts = graph.mul(experts, expert_weights).map_err(map)?;
    // Sum the selected experts (experts: (2688, 6, T), contiguous).
    let expert_stride = geometry.hidden * esz;
    let t_stride = geometry.hidden * geometry.expert_used * esz;
    let mut moe_out = graph
        .view_2d(experts, geometry.hidden, t, t_stride, 0)
        .map_err(map)?;
    for expert_index in 1..geometry.expert_used {
        let part = graph
            .view_2d(
                experts,
                geometry.hidden,
                t,
                t_stride,
                expert_index * expert_stride,
            )
            .map_err(map)?;
        moe_out = graph.add(moe_out, part).map_err(map)?;
    }

    // Shared expert (relu-squared, no router weights).
    let shexp = linear(graph, weights.ffn_up_shexp, normed, "moe_shexp_up")?;
    let shexp = relu_sqr(graph, shexp, "moe_shexp_relu_sqr")?;
    let shexp = linear(graph, weights.ffn_down_shexp, shexp, "moe_shexp_down")?;
    graph.add(moe_out, shexp).map_err(map)
}

/// Dimensions of the MTP/NextN drafter, explicit for the same reason as the
/// trunk geometries above.
#[derive(Debug, Clone, Copy)]
struct MtpGeometry {
    attention: AttentionGeometry,
    moe: MoeGeometry,
}

const MTP_GEOMETRY: MtpGeometry = MtpGeometry {
    attention: TRUNK_ATTENTION_GEOMETRY,
    moe: TRUNK_MOE_GEOMETRY,
};

/// Block-52 MTP/NextN drafter forward (reference `graph_mtp`).
///
/// `hidden` rows are the trunk hidden after `output_norm` (the trunk's
/// `h_nextn` seed) and `token_embedding` rows are the embedding of the token
/// at the same position. Returns `(logits, next_hidden)` where `next_hidden`
/// is the post-MoE residual row the next draft step reuses as its `h`.
fn mtp_forward<'a>(
    graph: &mut GgmlCpuGraphBuilder<'a>,
    weights: &MtpWeights<'a>,
    output_head: GgmlCpuTensor<'a>,
    hidden: GgmlCpuTensor<'a>,
    token_embedding: GgmlCpuTensor<'a>,
    cache: &AttentionCache<'a>,
    t: usize,
    geometry: MtpGeometry,
) -> Result<(GgmlCpuTensor<'a>, GgmlCpuTensor<'a>), NemotronTranscribeDecoderError> {
    let map = ggml_err("mtp");
    // h and e are RMS-normalized separately, then concatenated e-first: the
    // reference graph_mtp calls ggml_concat(e_norm, h_norm, dim=0).
    let h_norm = rms_weight(graph, hidden, weights.nextn_hnorm, "mtp_hnorm")?;
    let e_norm = rms_weight(graph, token_embedding, weights.nextn_enorm, "mtp_enorm")?;
    let concat = graph.concat(e_norm, h_norm, 0).map_err(map)?;
    let projected = linear(graph, weights.nextn_eh_proj, concat, "mtp_eh_proj")?;

    let residual = projected;
    let normed = rms_weight(graph, projected, weights.attn_norm, "mtp_attn_norm")?;
    let attn = attention_block(
        graph,
        &AttentionBlockWeights {
            // attention_block reads only the projections; the norm is applied above.
            attn_norm: weights.attn_norm,
            attn_q: weights.attn_q,
            attn_k: weights.attn_k,
            attn_v: weights.attn_v,
            attn_output: weights.attn_output,
        },
        normed,
        cache,
        t,
        None,
        geometry.attention,
    )?;
    let hidden_after_attn = graph.add(attn, residual).map_err(map)?;

    let residual = hidden_after_attn;
    let normed = rms_weight(
        graph,
        hidden_after_attn,
        weights.post_attention_norm,
        "mtp_post_attention_norm",
    )?;
    let moe = moe_block(
        graph,
        &MoeBlockWeights {
            // moe_block reads only the expert/router tensors.
            attn_norm: weights.post_attention_norm,
            ffn_gate_inp: weights.ffn_gate_inp,
            exp_probs_b: weights.exp_probs_b,
            ffn_up_exps: weights.ffn_up_exps,
            ffn_down_exps: weights.ffn_down_exps,
            ffn_up_shexp: weights.ffn_up_shexp,
            ffn_down_shexp: weights.ffn_down_shexp,
        },
        normed,
        t,
        geometry.moe,
    )?;
    let next_hidden = graph.add(moe, residual).map_err(map)?;

    // The MTP head norm is LLM_NORM (plain LayerNorm affine), NOT RMS - an
    // easy silent bug because every trunk norm is RMS.
    let normalized = graph
        .norm(next_hidden, NEMOTRON_TRANSCRIBE_NORM_EPS)
        .map_err(map)?;
    let normalized = graph
        .mul(normalized, weights.nextn_shared_head_norm)
        .map_err(map)?;
    let logits = linear(graph, output_head, normalized, "mtp_output")?;
    Ok((logits, next_hidden))
}

/// Host copy of the Mamba recurrent state for every Mamba block (SSM + conv).
/// The KV span needs no copy: shrinking `cached_positions` is a complete
/// rollback because stale rows are never read.
pub(crate) struct MambaStateSnapshot {
    ssm: Vec<Vec<f32>>,
    conv: Vec<Vec<f32>>,
}

pub(crate) struct NemotronTranscribeDecoderRuntime {
    runner: GgmlCpuGraphRunner,
    loaded: GgmlLoadedWeightContext,
    state_arena: GgmlStaticTensorArena,
    kv_arena: GgmlStaticTensorArena,
    ssm_tensors: Vec<(usize, GgmlStaticTensor)>,
    conv_tensors: Vec<(usize, GgmlStaticTensor)>,
    kv_tensors: Vec<(usize, GgmlStaticTensor, GgmlStaticTensor)>,
    /// Block-52 KV pair, present only when the MTP drafter is loaded.
    mtp_kv: Option<(GgmlStaticTensor, GgmlStaticTensor)>,
    /// Resolved MTP residency tier; drives both the loaded weight set and
    /// whether speculation may run.
    mtp: super::offload::MtpResidency,
    kv_max_positions: usize,
    cached_positions: usize,
    /// Positions written to the MTP KV span. Kept separately because the MTP
    /// drafter runs ahead of the driver's committed prefix during a
    /// speculative round and is truncated back on a rejected draft.
    mtp_cached_positions: usize,
    /// Post-`output_norm` hidden row of the last trunk forward, the `h` seed
    /// for the next MTP draft pass.
    last_hidden: Vec<f32>,
    /// Zero rows and mask bits are allocated once per resident runtime and
    /// rewritten in place on every prefill. The ladder re-prefills the same
    /// session many times, so rebuilding these per call was pure churn.
    ssm_zero: Vec<f32>,
    conv_zero: Vec<f32>,
    kv_zero: Vec<f32>,
    mask_bits: Vec<u16>,
}

impl NemotronTranscribeDecoderRuntime {
    const STATE_ARENA_TENSORS: usize = 64;
    const KV_ARENA_TENSORS: usize = 16;

    pub(crate) fn new_from_preflight(
        preflight: &crate::ggml_runtime::GgufRuntimeSourcePreflight,
        max_positions: usize,
        backend: GgmlCpuGraphBackend,
        host_offload: Option<crate::ggml_runtime::HostWeightOffloadSpec>,
        mtp: super::offload::MtpResidency,
    ) -> Result<Self, NemotronTranscribeDecoderError> {
        let graph_config = decoder_graph_config(backend);
        let mut runner = GgmlCpuGraphRunner::new(graph_config).map_err(ggml_err("runner_init"))?;
        if let Some(spec) = host_offload {
            runner.set_host_weight_offload(spec);
        }
        let load_mtp = mtp.loads_dense();
        let skipped = super::offload::skipped_weight_names(&preflight.tensor_index, mtp);
        if !skipped.is_empty() {
            runner.set_loaded_weight_skip(crate::ggml_runtime::LoadedWeightSkipSpec::new(skipped));
        }
        let loaded = runner
            .load_gguf_weight_context_from_preflight(preflight)
            .map_err(ggml_err("load_gguf_weight_context"))?;

        let mamba_blocks: Vec<usize> = BLOCK_TYPES
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == BlockType::Mamba)
            .map(|(index, _)| index)
            .collect();
        let attention_blocks: Vec<usize> = BLOCK_TYPES
            .iter()
            .enumerate()
            .filter(|(_, kind)| **kind == BlockType::Attention)
            .map(|(index, _)| index)
            .collect();

        let state_context = GgmlCpuGraphConfig::metadata_context_bytes(Self::STATE_ARENA_TENSORS);
        let state_arena = runner
            .start_state_tensor_arena(state_context)
            .map_err(ggml_err("state_arena"))?;
        let mut ssm_tensors = Vec::with_capacity(mamba_blocks.len());
        let mut conv_tensors = Vec::with_capacity(mamba_blocks.len());
        for &block in &mamba_blocks {
            let ssm = state_arena
                .new_tensor_4d_f32(
                    NEMOTRON_TRANSCRIBE_SSM_D_STATE,
                    NEMOTRON_TRANSCRIBE_SSM_HEAD_DIM,
                    NEMOTRON_TRANSCRIBE_SSM_DT_RANK,
                    1,
                    "nemotron_ssm_state",
                )
                .map_err(ggml_err("ssm_state_alloc"))?;
            let conv = state_arena
                .new_tensor_3d_f32(
                    NEMOTRON_TRANSCRIBE_SSM_D_CONV - 1,
                    NEMOTRON_TRANSCRIBE_CONV_CHANNELS,
                    1,
                    "nemotron_conv_state",
                )
                .map_err(ggml_err("conv_state_alloc"))?;
            ssm_tensors.push((block, ssm));
            conv_tensors.push((block, conv));
        }

        let kv_context = GgmlCpuGraphConfig::metadata_context_bytes(Self::KV_ARENA_TENSORS);
        let kv_arena = runner
            .start_state_tensor_arena(kv_context)
            .map_err(ggml_err("kv_arena"))?;
        let mut kv_tensors = Vec::with_capacity(attention_blocks.len());
        for &block in &attention_blocks {
            let k = kv_arena
                .new_tensor_3d_f32(
                    NEMOTRON_TRANSCRIBE_ATTN_HEAD_DIM,
                    max_positions,
                    NEMOTRON_TRANSCRIBE_ATTN_KV_HEADS,
                    "nemotron_kv_k",
                )
                .map_err(ggml_err("kv_k_alloc"))?;
            let v = kv_arena
                .new_tensor_3d_f32(
                    NEMOTRON_TRANSCRIBE_ATTN_HEAD_DIM,
                    max_positions,
                    NEMOTRON_TRANSCRIBE_ATTN_KV_HEADS,
                    "nemotron_kv_v",
                )
                .map_err(ggml_err("kv_v_alloc"))?;
            kv_tensors.push((block, k, v));
        }
        // The MTP drafter has its own attention sub-layer and therefore its
        // own KV pair. Two more tensors fit the arena's 16-tensor metadata
        // budget (12 trunk + 2 MTP used today).
        let mtp_kv = if load_mtp {
            let k = kv_arena
                .new_tensor_3d_f32(
                    NEMOTRON_TRANSCRIBE_ATTN_HEAD_DIM,
                    max_positions,
                    NEMOTRON_TRANSCRIBE_ATTN_KV_HEADS,
                    "nemotron_mtp_kv_k",
                )
                .map_err(ggml_err("mtp_kv_k_alloc"))?;
            let v = kv_arena
                .new_tensor_3d_f32(
                    NEMOTRON_TRANSCRIBE_ATTN_HEAD_DIM,
                    max_positions,
                    NEMOTRON_TRANSCRIBE_ATTN_KV_HEADS,
                    "nemotron_mtp_kv_v",
                )
                .map_err(ggml_err("mtp_kv_v_alloc"))?;
            Some((k, v))
        } else {
            None
        };

        let mut runtime = Self {
            runner,
            loaded,
            state_arena,
            kv_arena,
            ssm_tensors,
            conv_tensors,
            kv_tensors,
            mtp_kv,
            mtp,
            kv_max_positions: max_positions,
            cached_positions: 0,
            mtp_cached_positions: 0,
            last_hidden: vec![0.0f32; NEMOTRON_TRANSCRIBE_HIDDEN],
            ssm_zero: vec![0.0f32; SSM_STATE_FLOATS],
            conv_zero: vec![0.0f32; CONV_STATE_FLOATS],
            kv_zero: vec![
                0.0f32;
                max_positions
                    * NEMOTRON_TRANSCRIBE_ATTN_HEAD_DIM
                    * NEMOTRON_TRANSCRIBE_ATTN_KV_HEADS
            ],
            mask_bits: vec![0u16; max_positions * PREFILL_CHUNK_ROWS],
        };
        runtime.reset_state_arenas()?;
        Ok(runtime)
    }

    /// Zero the mamba state between utterances; the KV span is tracked by
    /// `cached_positions` and its stale rows are never read (the span view
    /// shrinks to the written prefix).
    pub(crate) fn reset_state_arenas(&mut self) -> Result<(), NemotronTranscribeDecoderError> {
        for &(_, tensor) in &self.ssm_tensors {
            self.state_arena
                .set_f32_slice(tensor, &self.ssm_zero, "nemotron_ssm_state_reset")
                .map_err(ggml_err("ssm_state_reset"))?;
        }
        for &(_, tensor) in &self.conv_tensors {
            self.state_arena
                .set_f32_slice(tensor, &self.conv_zero, "nemotron_conv_state_reset")
                .map_err(ggml_err("conv_state_reset"))?;
        }
        for &(_, k, v) in &self.kv_tensors {
            self.kv_arena
                .set_f32_slice(k, &self.kv_zero, "nemotron_kv_k_reset")
                .map_err(ggml_err("kv_k_reset"))?;
            self.kv_arena
                .set_f32_slice(v, &self.kv_zero, "nemotron_kv_v_reset")
                .map_err(ggml_err("kv_v_reset"))?;
        }
        if let Some((k, v)) = self.mtp_kv {
            self.kv_arena
                .set_f32_slice(k, &self.kv_zero, "nemotron_mtp_kv_k_reset")
                .map_err(ggml_err("mtp_kv_k_reset"))?;
            self.kv_arena
                .set_f32_slice(v, &self.kv_zero, "nemotron_mtp_kv_v_reset")
                .map_err(ggml_err("mtp_kv_v_reset"))?;
        }
        self.cached_positions = 0;
        self.mtp_cached_positions = 0;
        Ok(())
    }

    /// Drop positions written past `positions`. Stale KV rows are never read
    /// again (the span view shrinks to the written prefix), so this is the
    /// whole rollback for KV state; the Mamba recurrent state is not
    /// reversible and is snapshotted separately. The MTP chain is round-local
    /// and is reset by its own owner, not by this.
    // Phase 1: speculative decoding is disabled; the MTP path is
    // dormant until Phase 2 re-enables it.
    #[allow(dead_code)]
    pub(crate) fn truncate_positions(&mut self, positions: usize) {
        self.cached_positions = positions.min(self.cached_positions);
    }

    /// Host copy of the per-Mamba-block SSM and conv state. One snapshot is
    /// ~47.6 MiB for the 23 blocks; it is taken before a speculative verify
    /// batch and restored only when a draft is rejected.
    // Phase 1: speculative decoding is disabled; the MTP path is
    // dormant until Phase 2 re-enables it.
    #[allow(dead_code)]
    pub(crate) fn snapshot_mamba_state(
        &self,
    ) -> Result<MambaStateSnapshot, NemotronTranscribeDecoderError> {
        let mut ssm = Vec::with_capacity(self.ssm_tensors.len());
        for &(_, tensor) in &self.ssm_tensors {
            let mut values = vec![0.0f32; SSM_STATE_FLOATS];
            self.state_arena
                .get_f32_slice(tensor, &mut values, "snapshot_ssm_state")
                .map_err(ggml_err("snapshot_ssm_state"))?;
            ssm.push(values);
        }
        let mut conv = Vec::with_capacity(self.conv_tensors.len());
        for &(_, tensor) in &self.conv_tensors {
            let mut values = vec![0.0f32; CONV_STATE_FLOATS];
            self.state_arena
                .get_f32_slice(tensor, &mut values, "snapshot_conv_state")
                .map_err(ggml_err("snapshot_conv_state"))?;
            conv.push(values);
        }
        Ok(MambaStateSnapshot { ssm, conv })
    }

    /// Put the Mamba recurrent state back exactly as snapshotted.
    // Phase 1: speculative decoding is disabled; the MTP path is
    // dormant until Phase 2 re-enables it.
    #[allow(dead_code)]
    pub(crate) fn restore_mamba_state(
        &mut self,
        snapshot: &MambaStateSnapshot,
    ) -> Result<(), NemotronTranscribeDecoderError> {
        for (&(_, tensor), values) in self.ssm_tensors.iter().zip(&snapshot.ssm) {
            self.state_arena
                .set_f32_slice(tensor, values, "restore_ssm_state")
                .map_err(ggml_err("restore_ssm_state"))?;
        }
        for (&(_, tensor), values) in self.conv_tensors.iter().zip(&snapshot.conv) {
            self.state_arena
                .set_f32_slice(tensor, values, "restore_conv_state")
                .map_err(ggml_err("restore_conv_state"))?;
        }
        Ok(())
    }

    fn positions_filled(&self) -> usize {
        self.cached_positions
    }
}

const DECODER_GRAPH_NODES: usize = 4096;

fn decoder_graph_config(backend: GgmlCpuGraphBackend) -> GgmlCpuGraphConfig {
    crate::models::graph_runtime_config::apply_request_execution_placement(GgmlCpuGraphConfig {
        context_bytes: GgmlCpuGraphConfig::metadata_context_bytes(DECODER_GRAPH_NODES),
        graph_size: DECODER_GRAPH_NODES,
        n_threads: GgmlCpuGraphConfig::resolve_runtime_thread_count_for(
            backend,
            crate::ggml_runtime::GgmlCpuGraphThreadingWorkload::Decoder,
        ),
        backend,
        use_scheduler: true,
    })
}

struct ForwardInputs<'a> {
    embeddings: GgmlCpuTensor<'a>,
    write_rows: GgmlCpuTensor<'a>,
    ids: GgmlCpuTensor<'a>,
    mamba_states: Vec<(usize, GgmlCpuTensor<'a>, GgmlCpuTensor<'a>)>,
    kv_tensors: Vec<(usize, GgmlCpuTensor<'a>, GgmlCpuTensor<'a>)>,
    span: usize,
    kv_max_positions: usize,
    prefill_mask: Option<GgmlCpuTensor<'a>>,
}

impl NemotronTranscribeDecoderRuntime {
    fn forward<'a>(
        weights: &DecoderWeights<'a>,
        graph: &mut GgmlCpuGraphBuilder<'a>,
        inputs: ForwardInputs<'a>,
        t: usize,
    ) -> Result<(GgmlCpuTensor<'a>, GgmlCpuTensor<'a>), NemotronTranscribeDecoderError> {
        let map = ggml_err("forward");
        let mut hidden = inputs.embeddings;
        for (block_index, block) in weights.blocks.iter().enumerate() {
            match block {
                BlockWeights::Mamba(mamba) => {
                    let normed = rms_weight(graph, hidden, mamba.attn_norm, "decoder_norm")?;
                    let (_, ssm_state, conv_state) = inputs
                        .mamba_states
                        .iter()
                        .find(|(index, _, _)| *index == block_index)
                        .ok_or_else(|| NemotronTranscribeDecoderError::Shape {
                            reason: format!("missing mamba state for block {block_index}"),
                        })?;
                    let mamba_out = mamba_block(
                        graph,
                        mamba,
                        normed,
                        &MambaCache {
                            ssm_state: *ssm_state,
                            conv_state: *conv_state,
                            ids: inputs.ids,
                        },
                        t,
                    )?;
                    hidden = graph.add(hidden, mamba_out).map_err(map)?;
                }
                BlockWeights::Attention(attention) => {
                    let normed = rms_weight(graph, hidden, attention.attn_norm, "decoder_norm")?;
                    let (_, arena_k, arena_v) = inputs
                        .kv_tensors
                        .iter()
                        .find(|(index, _, _)| *index == block_index)
                        .ok_or_else(|| NemotronTranscribeDecoderError::Shape {
                            reason: format!("missing kv arena for attention block {block_index}"),
                        })?;
                    let attn_out = attention_block(
                        graph,
                        attention,
                        normed,
                        &AttentionCache {
                            arena_k: *arena_k,
                            arena_v: *arena_v,
                            write_rows: inputs.write_rows,
                            span: inputs.span,
                            max_positions: inputs.kv_max_positions,
                        },
                        t,
                        inputs.prefill_mask,
                        TRUNK_ATTENTION_GEOMETRY,
                    )?;
                    hidden = graph.add(hidden, attn_out).map_err(map)?;
                }
                BlockWeights::Moe(moe) => {
                    let normed = rms_weight(graph, hidden, moe.attn_norm, "decoder_norm")?;
                    let moe_out = moe_block(graph, moe, normed, t, TRUNK_MOE_GEOMETRY)?;
                    hidden = graph.add(hidden, moe_out).map_err(map)?;
                }
            }
        }
        let normed = rms_weight(graph, hidden, weights.output_norm, "decoder_output_norm")?;
        let logits = linear(graph, weights.output, normed, "decoder_output")?;
        Ok((normed, logits))
    }
}

/// Fill a caller-owned buffer with the causal prefill mask. The runtime keeps
/// one scratch of this shape and reuses it for every chunk of every prefill.
fn fill_prefill_mask_f16_bits(span: usize, t: usize, write_start: usize, bits: &mut [u16]) {
    debug_assert_eq!(span, t + write_start);
    debug_assert!(bits.len() >= span * t);
    let zero = f32_to_f16_bits(0.0);
    let neg_inf = f32_to_f16_bits(f32::NEG_INFINITY);
    for query in 0..t {
        let kv_limit = write_start + query + 1;
        let start = query * span;
        for (kv, slot) in bits[start..start + span].iter_mut().enumerate() {
            *slot = if kv < kv_limit { zero } else { neg_inf };
        }
    }
}

impl NemotronTranscribeDecoderRuntime {
    /// Prefill `t` embedding rows (t x hidden) through the trunk; resets the
    /// mamba recurrent state first. Returns the logits for the final position
    /// and the minted compute witness (when a collector is installed).
    pub(crate) fn prefill(
        &mut self,
        embeddings: &[f32],
        t: usize,
    ) -> Result<
        (
            Vec<f32>,
            Option<crate::ggml_runtime::GgmlSelectionEvidenceRef>,
        ),
        NemotronTranscribeDecoderError,
    > {
        if t == 0 || embeddings.len() != t * NEMOTRON_TRANSCRIBE_HIDDEN {
            return Err(NemotronTranscribeDecoderError::Shape {
                reason: format!(
                    "prefill expects t>0 embedding rows of width {NEMOTRON_TRANSCRIBE_HIDDEN}, got {} values for {t} rows",
                    embeddings.len()
                ),
            });
        }
        if t > self.kv_max_positions {
            return Err(NemotronTranscribeDecoderError::Shape {
                reason: format!(
                    "prefill of {t} frames exceeds the resident KV span {}",
                    self.kv_max_positions
                ),
            });
        }
        self.reset_state_arenas()?;
        // Feed the prompt in bounded chunks so per-graph activation memory is
        // a function of PREFILL_CHUNK_ROWS, not of the segment length. The
        // arenas are zeroed once above and persist across chunks; run_forward
        // writes K/V at absolute rows and the mask builder handles a non-zero
        // write_start, so each chunk attends to the full written prefix.
        let mut last = None;
        for (write_start, rows) in prefill_chunk_spans(t, PREFILL_CHUNK_ROWS) {
            let chunk = &embeddings[write_start * NEMOTRON_TRANSCRIBE_HIDDEN
                ..(write_start + rows) * NEMOTRON_TRANSCRIBE_HIDDEN];
            let span = write_start + rows;
            let (logits, _hidden, evidence) = self.run_forward(
                chunk,
                rows,
                write_start,
                span,
                /* causal_mask */ true,
                /* all_rows */ false,
            )?;
            last = Some((logits, evidence));
        }
        last.ok_or_else(|| NemotronTranscribeDecoderError::Shape {
            reason: "prefill produced no chunks for a non-empty prompt".to_owned(),
        })
    }

    /// Advance one token; `cached_positions` positions must already be written.
    pub(crate) fn decode_step(
        &mut self,
        embedding: &[f32],
    ) -> Result<
        (
            Vec<f32>,
            Option<crate::ggml_runtime::GgmlSelectionEvidenceRef>,
        ),
        NemotronTranscribeDecoderError,
    > {
        if embedding.len() != NEMOTRON_TRANSCRIBE_HIDDEN {
            return Err(NemotronTranscribeDecoderError::Shape {
                reason: format!(
                    "decode step expects one {NEMOTRON_TRANSCRIBE_HIDDEN}-wide embedding row, got {} values",
                    embedding.len()
                ),
            });
        }
        if self.cached_positions >= self.kv_max_positions {
            return Err(NemotronTranscribeDecoderError::Shape {
                reason: format!(
                    "decode position {} exhausts the resident KV span {}",
                    self.cached_positions, self.kv_max_positions
                ),
            });
        }
        let write_start = self.cached_positions;
        let (logits, _hidden, evidence) = self.run_forward(
            embedding,
            1,
            write_start,
            write_start + 1,
            /* causal_mask */ false,
            /* all_rows */ false,
        )?;
        Ok((logits, evidence))
    }

    /// Feed `t` embedding rows in one graph and return every row's logits and
    /// post-`output_norm` hidden state (row-major, `vocab * t` and
    /// `hidden * t`). This is the verify forward of a speculative round: one
    /// batched trunk pass over the drafted tokens.
    // Phase 1: speculative decoding is disabled; the MTP path is
    // dormant until Phase 2 re-enables it.
    #[allow(dead_code)]
    pub(crate) fn decode_rows(
        &mut self,
        embeddings: &[f32],
        t: usize,
    ) -> Result<
        (
            Vec<f32>,
            Vec<f32>,
            Option<crate::ggml_runtime::GgmlSelectionEvidenceRef>,
        ),
        NemotronTranscribeDecoderError,
    > {
        if t == 0 || embeddings.len() != t * NEMOTRON_TRANSCRIBE_HIDDEN {
            return Err(NemotronTranscribeDecoderError::Shape {
                reason: format!(
                    "decode rows expects t>0 embedding rows of width {NEMOTRON_TRANSCRIBE_HIDDEN}, got {} values for {t} rows",
                    embeddings.len()
                ),
            });
        }
        if self.cached_positions + t > self.kv_max_positions {
            return Err(NemotronTranscribeDecoderError::Shape {
                reason: format!(
                    "decode rows at {} span {t} exhaust the resident KV span {}",
                    self.cached_positions, self.kv_max_positions
                ),
            });
        }
        let write_start = self.cached_positions;
        self.run_forward(
            embeddings,
            t,
            write_start,
            write_start + t,
            /* causal_mask */ t > 1,
            /* all_rows */ true,
        )
    }

    fn run_forward(
        &mut self,
        embeddings: &[f32],
        t: usize,
        write_start: usize,
        span: usize,
        causal_mask: bool,
        all_rows: bool,
    ) -> Result<
        (
            Vec<f32>,
            Vec<f32>,
            Option<crate::ggml_runtime::GgmlSelectionEvidenceRef>,
        ),
        NemotronTranscribeDecoderError,
    > {
        let weights = build_decoder_weights(&self.loaded, self.mtp.loads_dense())?;
        let write_rows: Vec<i32> = (write_start..write_start + t)
            .map(|position| i32::try_from(position).expect("span fits i32"))
            .collect();
        let ids = [0i32];
        let mamba_states: Vec<(usize, GgmlCpuTensor<'_>, GgmlCpuTensor<'_>)> = self
            .ssm_tensors
            .iter()
            .zip(self.conv_tensors.iter())
            .map(|((block, ssm), (_, conv))| {
                (
                    *block,
                    self.state_arena.graph_tensor(*ssm),
                    self.state_arena.graph_tensor(*conv),
                )
            })
            .collect();
        let kv_tensors: Vec<(usize, GgmlCpuTensor<'_>, GgmlCpuTensor<'_>)> = self
            .kv_tensors
            .iter()
            .map(|&(block, k, v)| {
                (
                    block,
                    self.kv_arena.graph_tensor(k),
                    self.kv_arena.graph_tensor(v),
                )
            })
            .collect();

        // Reuse the mask scratch: rewrite the masked rows in place instead of
        // allocating a span*t buffer for each prefill chunk.
        let mask_bits = if causal_mask && t > 1 {
            let needed = span * t;
            if self.mask_bits.len() < needed {
                self.mask_bits.resize(needed, 0);
            }
            fill_prefill_mask_f16_bits(span, t, write_start, &mut self.mask_bits);
            Some(&self.mask_bits[..needed])
        } else {
            None
        };

        let mut graph = self.runner.start_graph();
        let embeddings_t = graph
            .new_tensor_2d_f32(NEMOTRON_TRANSCRIBE_HIDDEN, t, "decoder_embeddings")
            .map_err(ggml_err("embeddings_alloc"))?;
        let rows_t = graph
            .new_tensor_1d_i32(t, "decoder_write_rows")
            .map_err(ggml_err("write_rows_alloc"))?;
        let ids_t = graph
            .new_tensor_1d_i32(1, "decoder_ids")
            .map_err(ggml_err("ids_alloc"))?;
        let mask_t = if causal_mask && t > 1 {
            Some(
                graph
                    .new_tensor_3d_f16(span, t, 1, "decoder_mask")
                    .map_err(ggml_err("mask_alloc"))?,
            )
        } else {
            None
        };
        graph
            .set_input(embeddings_t)
            .map_err(ggml_err("set_input(embeddings)"))?;
        graph
            .set_input(rows_t)
            .map_err(ggml_err("set_input(write_rows)"))?;
        graph.set_input(ids_t).map_err(ggml_err("set_input(ids)"))?;
        if let Some(mask) = mask_t {
            graph.set_input(mask).map_err(ggml_err("set_input(mask)"))?;
        }

        let (normed, logits) = Self::forward(
            &weights,
            &mut graph,
            ForwardInputs {
                embeddings: embeddings_t,
                write_rows: rows_t,
                ids: ids_t,
                mamba_states,
                kv_tensors,
                span,
                kv_max_positions: self.kv_max_positions,
                prefill_mask: mask_t,
            },
            t,
        )?;
        let esz = std::mem::size_of::<f32>();
        let (logits_tap, logits_elems) = if all_rows {
            (logits, NEMOTRON_TRANSCRIBE_VOCAB * t)
        } else {
            (
                graph
                    .view_2d(
                        logits,
                        NEMOTRON_TRANSCRIBE_VOCAB,
                        1,
                        NEMOTRON_TRANSCRIBE_VOCAB * esz,
                        (t - 1) * NEMOTRON_TRANSCRIBE_VOCAB * esz,
                    )
                    .map_err(ggml_err("view_last_logits"))?,
                NEMOTRON_TRANSCRIBE_VOCAB,
            )
        };
        let (hidden_tap, hidden_elems) = if all_rows {
            (normed, NEMOTRON_TRANSCRIBE_HIDDEN * t)
        } else {
            (
                graph
                    .view_2d(
                        normed,
                        NEMOTRON_TRANSCRIBE_HIDDEN,
                        1,
                        NEMOTRON_TRANSCRIBE_HIDDEN * esz,
                        (t - 1) * NEMOTRON_TRANSCRIBE_HIDDEN * esz,
                    )
                    .map_err(ggml_err("view_last_hidden"))?,
                NEMOTRON_TRANSCRIBE_HIDDEN,
            )
        };
        graph
            .set_output(logits_tap)
            .map_err(ggml_err("set_output(logits)"))?;
        // Prepare before uploading: gallocr is this graph's allocator and its
        // liveness plan reuses storage across tensors. An upload first would
        // bind the whole metadata context into the step buffer and leave
        // gallocr nothing to reuse.
        graph
            .prepare_outputs_for_upload(&[logits_tap, hidden_tap])
            .map_err(ggml_err("prepare_decoder"))?;
        graph
            .set_f32_slice(embeddings_t, embeddings, "decoder_embeddings")
            .map_err(ggml_err("upload_embeddings"))?;
        graph
            .set_i32_slice(rows_t, &write_rows, "decoder_write_rows")
            .map_err(ggml_err("upload_write_rows"))?;
        graph
            .set_i32_slice(ids_t, &ids, "decoder_ids")
            .map_err(ggml_err("upload_ids"))?;
        if let (Some(mask), Some(bits)) = (mask_t, mask_bits) {
            graph
                .set_f16_bits_slice(mask, bits, "decoder_mask")
                .map_err(ggml_err("upload_mask"))?;
        }

        let taps: Vec<(GgmlCpuTensor<'_>, usize)> =
            vec![(logits_tap, logits_elems), (hidden_tap, hidden_elems)];
        let output = graph
            .compute_outputs_f32_with_evidence(&taps)
            .map_err(ggml_err("compute"))?;
        self.cached_positions += t;
        let (mut values, evidence) = output.into_parts();
        let hidden = values.remove(1);
        let logits = values.remove(0);
        let last_row = &hidden[hidden.len() - NEMOTRON_TRANSCRIBE_HIDDEN..];
        self.last_hidden.copy_from_slice(last_row);
        Ok((logits, hidden, evidence))
    }

    /// Whether the MTP drafter can be used for speculation: dense weights
    /// loaded and its experts resident (a host-offloaded MTP MoE would read
    /// hundreds of MB over the bus per draft pass).
    // Phase 1: speculative decoding is disabled; the MTP path is
    // dormant until Phase 2 re-enables it.
    #[allow(dead_code)]
    pub(crate) fn mtp_enabled(&self) -> bool {
        self.mtp == super::offload::MtpResidency::Resident && self.mtp_kv.is_some()
    }

    /// Restart the MTP KV span for a new speculative round. The drafter's
    /// attention context is round-local: rows written by an earlier round are
    /// never read again once the span restarts at zero.
    // Phase 1: speculative decoding is disabled; the MTP path is
    // dormant until Phase 2 re-enables it.
    #[allow(dead_code)]
    pub(crate) fn mtp_reset_round(&mut self) {
        self.mtp_cached_positions = 0;
    }

    /// One MTP/NextN draft pass. `hidden` is the trunk (or previous MTP) row
    /// `h`, `embedding` the embedding of the token at the current position.
    /// Returns `(logits, next_hidden)`; `next_hidden` seeds the next pass.
    // Phase 1: speculative decoding is disabled; the MTP path is
    // dormant until Phase 2 re-enables it.
    #[allow(dead_code)]
    pub(crate) fn mtp_draft_step(
        &mut self,
        hidden: &[f32],
        embedding: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), NemotronTranscribeDecoderError> {
        if hidden.len() != NEMOTRON_TRANSCRIBE_HIDDEN
            || embedding.len() != NEMOTRON_TRANSCRIBE_HIDDEN
        {
            return Err(NemotronTranscribeDecoderError::Shape {
                reason: format!(
                    "MTP draft expects {NEMOTRON_TRANSCRIBE_HIDDEN}-wide hidden and embedding rows, got {} and {}",
                    hidden.len(),
                    embedding.len()
                ),
            });
        }
        let Some((mtp_k, mtp_v)) = self.mtp_kv else {
            return Err(NemotronTranscribeDecoderError::Shape {
                reason: "MTP draft requested without the block-52 drafter loaded".to_owned(),
            });
        };
        if self.mtp_cached_positions >= self.kv_max_positions {
            return Err(NemotronTranscribeDecoderError::Shape {
                reason: format!(
                    "MTP draft position {} exhausts the resident KV span {}",
                    self.mtp_cached_positions, self.kv_max_positions
                ),
            });
        }
        let weights = build_decoder_weights(&self.loaded, true)?;
        let Some(mtp) = weights.mtp.as_ref() else {
            return Err(NemotronTranscribeDecoderError::MissingWeight {
                name: "blk.52 (MTP drafter)".to_owned(),
            });
        };
        let position = self.mtp_cached_positions;
        let span = position + 1;
        let write_rows: Vec<i32> = vec![i32::try_from(position).expect("span fits i32")];

        let mut graph = self.runner.start_graph();
        let hidden_t = graph
            .new_tensor_2d_f32(NEMOTRON_TRANSCRIBE_HIDDEN, 1, "mtp_hidden")
            .map_err(ggml_err("mtp_hidden_alloc"))?;
        let embedding_t = graph
            .new_tensor_2d_f32(NEMOTRON_TRANSCRIBE_HIDDEN, 1, "mtp_embedding")
            .map_err(ggml_err("mtp_embedding_alloc"))?;
        let rows_t = graph
            .new_tensor_1d_i32(1, "mtp_write_rows")
            .map_err(ggml_err("mtp_write_rows_alloc"))?;
        graph
            .set_input(hidden_t)
            .map_err(ggml_err("set_input(mtp_hidden)"))?;
        graph
            .set_input(embedding_t)
            .map_err(ggml_err("set_input(mtp_embedding)"))?;
        graph
            .set_input(rows_t)
            .map_err(ggml_err("set_input(mtp_write_rows)"))?;

        let (logits, next_hidden) = mtp_forward(
            &mut graph,
            mtp,
            weights.output,
            hidden_t,
            embedding_t,
            &AttentionCache {
                arena_k: self.kv_arena.graph_tensor(mtp_k),
                arena_v: self.kv_arena.graph_tensor(mtp_v),
                write_rows: rows_t,
                span,
                max_positions: self.kv_max_positions,
            },
            1,
            MTP_GEOMETRY,
        )?;
        graph
            .set_output(logits)
            .map_err(ggml_err("set_output(mtp_logits)"))?;
        graph
            .prepare_outputs_for_upload(&[logits, next_hidden])
            .map_err(ggml_err("prepare_mtp"))?;
        graph
            .set_f32_slice(hidden_t, hidden, "mtp_hidden")
            .map_err(ggml_err("upload_mtp_hidden"))?;
        graph
            .set_f32_slice(embedding_t, embedding, "mtp_embedding")
            .map_err(ggml_err("upload_mtp_embedding"))?;
        graph
            .set_i32_slice(rows_t, &write_rows, "mtp_write_rows")
            .map_err(ggml_err("upload_mtp_write_rows"))?;
        let taps: Vec<(GgmlCpuTensor<'_>, usize)> = vec![
            (logits, NEMOTRON_TRANSCRIBE_VOCAB),
            (next_hidden, NEMOTRON_TRANSCRIBE_HIDDEN),
        ];
        let output = graph
            .compute_outputs_f32(&taps)
            .map_err(ggml_err("mtp_compute"))?;
        self.mtp_cached_positions += 1;
        let mut values = output;
        let next_hidden = values.remove(1);
        let logits = values.remove(0);
        Ok((logits, next_hidden))
    }

    /// The post-`output_norm` hidden row of the last trunk forward.
    // Phase 1: speculative decoding is disabled; the MTP path is
    // dormant until Phase 2 re-enables it.
    #[allow(dead_code)]
    pub(crate) fn last_hidden(&self) -> &[f32] {
        &self.last_hidden
    }

    /// Overwrite the stored last hidden row (used after a speculative batch is
    /// reconciled to the position the driver actually kept).
    // Phase 1: speculative decoding is disabled; the MTP path is
    // dormant until Phase 2 re-enables it.
    #[allow(dead_code)]
    pub(crate) fn set_last_hidden(&mut self, row: &[f32]) {
        debug_assert_eq!(row.len(), NEMOTRON_TRANSCRIBE_HIDDEN);
        self.last_hidden.copy_from_slice(row);
    }

    /// KV positions still unwritten. Phase 1: only the deferred speculative
    /// decode path reads it.
    #[allow(dead_code)]
    pub(crate) fn remaining_kv_positions(&self) -> usize {
        self.kv_max_positions.saturating_sub(self.cached_positions)
    }

    pub(crate) fn cached_positions(&self) -> usize {
        self.positions_filled()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_chunks_cover_the_prompt_exactly_once() {
        // One chunk, exact multiple, and a trailing partial chunk.
        assert_eq!(prefill_chunk_spans(0, 64), Vec::<(usize, usize)>::new());
        assert_eq!(prefill_chunk_spans(1, 64), vec![(0, 1)]);
        assert_eq!(prefill_chunk_spans(64, 64), vec![(0, 64)]);
        assert_eq!(prefill_chunk_spans(65, 64), vec![(0, 64), (64, 1)]);
        assert_eq!(
            prefill_chunk_spans(150, 64),
            vec![(0, 64), (64, 64), (128, 22)]
        );
    }

    #[test]
    fn prefill_chunks_cumulative_span_equals_write_start_plus_rows() {
        // The mask builder and KV span view both require span = write_start + t.
        for total in [1usize, 7, 64, 65, 640, 5000] {
            let mut cursor = 0usize;
            for (write_start, rows) in prefill_chunk_spans(total, PREFILL_CHUNK_ROWS) {
                assert_eq!(write_start, cursor, "chunks must be contiguous");
                assert!(rows > 0 && rows <= PREFILL_CHUNK_ROWS);
                cursor += rows;
            }
            assert_eq!(cursor, total);
            let covered: usize = prefill_chunk_spans(total, PREFILL_CHUNK_ROWS)
                .into_iter()
                .map(|(_, rows)| rows)
                .sum();
            assert_eq!(covered, total);
        }
    }

    #[test]
    fn prefill_mask_is_causal_across_a_chunk_boundary() {
        // A query in the second chunk (write_start=64) must attend to all 64
        // prior rows plus earlier queries in the current chunk, and to no
        // future rows. Verify the mask the graph actually uploads.
        let write_start = 64usize;
        let t = 4usize;
        let span = write_start + t; // 68
        let mut bits = vec![0u16; span * t];
        fill_prefill_mask_f16_bits(span, t, write_start, &mut bits);
        assert_eq!(bits.len(), span * t);
        let zero = f32_to_f16_bits(0.0);
        let neg_inf = f32_to_f16_bits(f32::NEG_INFINITY);
        for query in 0..t {
            let kv_limit = write_start + query + 1;
            for kv in 0..span {
                let expected = if kv < kv_limit { zero } else { neg_inf };
                assert_eq!(bits[query * span + kv], expected, "q={query} kv={kv}");
            }
        }
    }

    // ---- MTP graph reference test -----------------------------------------
    //
    // Runs the real `mtp_forward` graph at tiny dimensions and compares it
    // against a hand-rolled host implementation of the reference graph_mtp
    // math (RMS h/e norms, e-first concat, eh_proj, NoPE GQA attention, MoE
    // top-k + shared expert, LayerNorm head norm, shared output head).

    const MTP_TEST_HIDDEN: usize = 4;
    const MTP_TEST_HEAD_DIM: usize = 2;
    const MTP_TEST_Q_HEADS: usize = 2;
    const MTP_TEST_KV_HEADS: usize = 1;
    const MTP_TEST_EXPERTS: usize = 3;
    const MTP_TEST_EXPERTS_USED: usize = 2;
    const MTP_TEST_EXPERT_FF: usize = 3;
    const MTP_TEST_SHEXP_FF: usize = 2;
    const MTP_TEST_VOCAB: usize = 5;
    const MTP_TEST_ROWS: usize = 2;
    const MTP_TEST_MAX_POSITIONS: usize = 2;
    const MTP_TEST_NORM_EPS: f32 = 1e-5;
    const MTP_TEST_WEIGHTS_SCALE: f32 = 2.5;

    fn mtp_test_geometry() -> MtpGeometry {
        MtpGeometry {
            attention: AttentionGeometry {
                head_dim: MTP_TEST_HEAD_DIM,
                q_heads: MTP_TEST_Q_HEADS,
                kv_heads: MTP_TEST_KV_HEADS,
                scale: 1.0 / 2.0f32.sqrt(),
            },
            moe: MoeGeometry {
                hidden: MTP_TEST_HIDDEN,
                expert_count: MTP_TEST_EXPERTS,
                expert_used: MTP_TEST_EXPERTS_USED,
                weights_scale: MTP_TEST_WEIGHTS_SCALE,
            },
        }
    }

    fn mtp_test_value(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_add(1);
        let v = (seed.wrapping_mul(37) % 23) as f32;
        (v - 11.0) / 11.0
    }

    fn mtp_test_values(seed: &mut u32, len: usize) -> Vec<f32> {
        (0..len).map(|_| mtp_test_value(seed)).collect()
    }

    fn mtp_ref_rms(x: &[f32], weight: &[f32]) -> Vec<f32> {
        let mean_square = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (mean_square + MTP_TEST_NORM_EPS).sqrt();
        x.iter().zip(weight).map(|(v, w)| v * inv * w).collect()
    }

    fn mtp_ref_layer_norm(x: &[f32], weight: &[f32]) -> Vec<f32> {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let variance = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (variance + MTP_TEST_NORM_EPS).sqrt();
        x.iter()
            .zip(weight)
            .map(|(v, w)| (v - mean) * inv * w)
            .collect()
    }

    /// `weight` is `[out, in]` row-major, `x` is one `in`-wide row.
    fn mtp_ref_linear(weight: &[f32], x: &[f32], out: usize, input: usize) -> Vec<f32> {
        (0..out)
            .map(|o| {
                (0..input)
                    .map(|i| weight[o * input + i] * x[i])
                    .sum::<f32>()
            })
            .collect()
    }

    fn mtp_ref_relu_square(x: &[f32]) -> Vec<f32> {
        x.iter().map(|v| v.max(0.0).powi(2)).collect()
    }

    fn mtp_ref_sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    struct MtpTestWeights {
        attn_norm: Vec<f32>,
        attn_q: Vec<f32>,
        attn_k: Vec<f32>,
        attn_v: Vec<f32>,
        attn_output: Vec<f32>,
        post_attention_norm: Vec<f32>,
        ffn_gate_inp: Vec<f32>,
        exp_probs_b: Vec<f32>,
        ffn_up_exps: Vec<f32>,
        ffn_down_exps: Vec<f32>,
        ffn_up_shexp: Vec<f32>,
        ffn_down_shexp: Vec<f32>,
        nextn_eh_proj: Vec<f32>,
        nextn_enorm: Vec<f32>,
        nextn_hnorm: Vec<f32>,
        nextn_shared_head_norm: Vec<f32>,
        output: Vec<f32>,
        hidden_rows: Vec<f32>,
        embedding_rows: Vec<f32>,
    }

    fn mtp_test_weights() -> MtpTestWeights {
        let mut seed = 0u32;
        MtpTestWeights {
            attn_norm: mtp_test_values(&mut seed, MTP_TEST_HIDDEN),
            attn_q: mtp_test_values(
                &mut seed,
                MTP_TEST_HIDDEN * MTP_TEST_HEAD_DIM * MTP_TEST_Q_HEADS,
            ),
            attn_k: mtp_test_values(
                &mut seed,
                MTP_TEST_HIDDEN * MTP_TEST_HEAD_DIM * MTP_TEST_KV_HEADS,
            ),
            attn_v: mtp_test_values(
                &mut seed,
                MTP_TEST_HIDDEN * MTP_TEST_HEAD_DIM * MTP_TEST_KV_HEADS,
            ),
            attn_output: mtp_test_values(
                &mut seed,
                MTP_TEST_HEAD_DIM * MTP_TEST_Q_HEADS * MTP_TEST_HIDDEN,
            ),
            post_attention_norm: mtp_test_values(&mut seed, MTP_TEST_HIDDEN),
            ffn_gate_inp: mtp_test_values(&mut seed, MTP_TEST_HIDDEN * MTP_TEST_EXPERTS),
            exp_probs_b: mtp_test_values(&mut seed, MTP_TEST_EXPERTS),
            ffn_up_exps: mtp_test_values(
                &mut seed,
                MTP_TEST_HIDDEN * MTP_TEST_EXPERT_FF * MTP_TEST_EXPERTS,
            ),
            ffn_down_exps: mtp_test_values(
                &mut seed,
                MTP_TEST_EXPERT_FF * MTP_TEST_HIDDEN * MTP_TEST_EXPERTS,
            ),
            ffn_up_shexp: mtp_test_values(&mut seed, MTP_TEST_HIDDEN * MTP_TEST_SHEXP_FF),
            ffn_down_shexp: mtp_test_values(&mut seed, MTP_TEST_SHEXP_FF * MTP_TEST_HIDDEN),
            nextn_eh_proj: mtp_test_values(&mut seed, 2 * MTP_TEST_HIDDEN * MTP_TEST_HIDDEN),
            nextn_enorm: mtp_test_values(&mut seed, MTP_TEST_HIDDEN),
            nextn_hnorm: mtp_test_values(&mut seed, MTP_TEST_HIDDEN),
            nextn_shared_head_norm: mtp_test_values(&mut seed, MTP_TEST_HIDDEN),
            output: mtp_test_values(&mut seed, MTP_TEST_HIDDEN * MTP_TEST_VOCAB),
            hidden_rows: mtp_test_values(&mut seed, MTP_TEST_HIDDEN * MTP_TEST_ROWS),
            embedding_rows: mtp_test_values(&mut seed, MTP_TEST_HIDDEN * MTP_TEST_ROWS),
        }
    }

    /// Host reference for one MTP forward over `rows` rows.
    fn mtp_reference(weights: &MtpTestWeights, rows: usize) -> (Vec<f32>, Vec<f32>) {
        let hidden = MTP_TEST_HIDDEN;
        let head_dim = MTP_TEST_HEAD_DIM;
        let q_heads = MTP_TEST_Q_HEADS;
        let kv_heads = MTP_TEST_KV_HEADS;
        let q_width = head_dim * q_heads;
        let kv_width = head_dim * kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut logits = vec![0.0f32; MTP_TEST_VOCAB * rows];
        let mut next_hidden = vec![0.0f32; hidden * rows];
        // Attention KV rows written by this graph, one per input row. The
        // graph writes every row before the span reads, so compute them all
        // first.
        let mut keys = vec![0.0f32; kv_width * rows];
        let mut values = vec![0.0f32; kv_width * rows];
        for row in 0..rows {
            let h = &weights.hidden_rows[row * hidden..(row + 1) * hidden];
            let e = &weights.embedding_rows[row * hidden..(row + 1) * hidden];
            let h_norm = mtp_ref_rms(h, &weights.nextn_hnorm);
            let e_norm = mtp_ref_rms(e, &weights.nextn_enorm);
            // e-first concat, matching ggml_concat(e_norm, h_norm, 0).
            let mut concat = e_norm;
            concat.extend_from_slice(&h_norm);
            let projected = mtp_ref_linear(&weights.nextn_eh_proj, &concat, hidden, 2 * hidden);
            let normed = mtp_ref_rms(&projected, &weights.attn_norm);
            let k = mtp_ref_linear(&weights.attn_k, &normed, kv_width, hidden);
            let v = mtp_ref_linear(&weights.attn_v, &normed, kv_width, hidden);
            keys[row * kv_width..(row + 1) * kv_width].copy_from_slice(&k);
            values[row * kv_width..(row + 1) * kv_width].copy_from_slice(&v);
        }

        for row in 0..rows {
            let h = &weights.hidden_rows[row * hidden..(row + 1) * hidden];
            let e = &weights.embedding_rows[row * hidden..(row + 1) * hidden];
            let h_norm = mtp_ref_rms(h, &weights.nextn_hnorm);
            let e_norm = mtp_ref_rms(e, &weights.nextn_enorm);
            let mut concat = e_norm;
            concat.extend_from_slice(&h_norm);
            let projected = mtp_ref_linear(&weights.nextn_eh_proj, &concat, hidden, 2 * hidden);

            let normed = mtp_ref_rms(&projected, &weights.attn_norm);
            let q = mtp_ref_linear(&weights.attn_q, &normed, q_width, hidden);
            // No mask is passed at t > 1 here, so every query row attends to
            // the whole written span (matching `attention_block`).
            let span = rows;
            let mut context = vec![0.0f32; q_width];
            for head in 0..q_heads {
                let kv_head = head * kv_heads / q_heads;
                let q_head = &q[head * head_dim..(head + 1) * head_dim];
                let mut scores = Vec::with_capacity(span);
                for s in 0..span {
                    let k_row = &keys[s * kv_width + kv_head * head_dim
                        ..s * kv_width + (kv_head + 1) * head_dim];
                    let dot: f32 = q_head.iter().zip(k_row).map(|(a, b)| a * b).sum();
                    scores.push(dot * scale);
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let denom: f32 = scores.iter().map(|s| (s - max).exp()).sum();
                let probs: Vec<f32> = scores.iter().map(|s| (s - max).exp() / denom).collect();
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for s in 0..span {
                        acc += probs[s] * values[s * kv_width + kv_head * head_dim + d];
                    }
                    context[head * head_dim + d] = acc;
                }
            }
            let attn = mtp_ref_linear(&weights.attn_output, &context, hidden, q_width);
            let mut cur: Vec<f32> = attn.iter().zip(&projected).map(|(a, b)| a + b).collect();

            let normed = mtp_ref_rms(&cur, &weights.post_attention_norm);
            // Router and expert selection.
            let router = mtp_ref_linear(&weights.ffn_gate_inp, &normed, MTP_TEST_EXPERTS, hidden);
            let probs: Vec<f32> = router.iter().map(|v| mtp_ref_sigmoid(*v)).collect();
            let selection: Vec<f32> = probs
                .iter()
                .zip(&weights.exp_probs_b)
                .map(|(p, b)| p + b)
                .collect();
            let mut order: Vec<usize> = (0..MTP_TEST_EXPERTS).collect();
            order.sort_by(|&a, &b| selection[b].total_cmp(&selection[a]));
            let selected = &order[..MTP_TEST_EXPERTS_USED];
            let mut selected_weights: Vec<f32> = selected.iter().map(|&e| probs[e]).collect();
            let sum: f32 = selected_weights.iter().sum();
            for w in &mut selected_weights {
                *w = *w / sum.max(6.103_515_6e-5) * MTP_TEST_WEIGHTS_SCALE;
            }
            let mut moe = vec![0.0f32; hidden];
            for (slot, &expert) in selected.iter().enumerate() {
                let up = mtp_ref_linear(
                    &weights.ffn_up_exps[expert * hidden * MTP_TEST_EXPERT_FF
                        ..(expert + 1) * hidden * MTP_TEST_EXPERT_FF],
                    &normed,
                    MTP_TEST_EXPERT_FF,
                    hidden,
                );
                let act = mtp_ref_relu_square(&up);
                let down = mtp_ref_linear(
                    &weights.ffn_down_exps[expert * MTP_TEST_EXPERT_FF * hidden
                        ..(expert + 1) * MTP_TEST_EXPERT_FF * hidden],
                    &act,
                    hidden,
                    MTP_TEST_EXPERT_FF,
                );
                for (acc, d) in moe.iter_mut().zip(down) {
                    *acc += selected_weights[slot] * d;
                }
            }
            let shexp_up =
                mtp_ref_linear(&weights.ffn_up_shexp, &normed, MTP_TEST_SHEXP_FF, hidden);
            let shexp_act = mtp_ref_relu_square(&shexp_up);
            let shexp = mtp_ref_linear(
                &weights.ffn_down_shexp,
                &shexp_act,
                hidden,
                MTP_TEST_SHEXP_FF,
            );
            for (i, d) in cur.iter_mut().enumerate() {
                *d += moe[i] + shexp[i];
            }

            next_hidden[row * hidden..(row + 1) * hidden].copy_from_slice(&cur);
            let normed = mtp_ref_layer_norm(&cur, &weights.nextn_shared_head_norm);
            let row_logits = mtp_ref_linear(&weights.output, &normed, MTP_TEST_VOCAB, hidden);
            logits[row * MTP_TEST_VOCAB..(row + 1) * MTP_TEST_VOCAB].copy_from_slice(&row_logits);
        }
        (logits, next_hidden)
    }

    #[test]
    fn mtp_graph_matches_a_hand_rolled_reference() {
        let weights = mtp_test_weights();
        let geometry = mtp_test_geometry();
        let hidden = MTP_TEST_HIDDEN;
        let rows = MTP_TEST_ROWS;

        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu graph runner should initialize");
        let mut graph = runner.start_graph();

        let hidden_t = graph
            .new_tensor_2d_f32(hidden, rows, "mtp_hidden")
            .expect("hidden");
        let embedding_t = graph
            .new_tensor_2d_f32(hidden, rows, "mtp_embedding")
            .expect("embedding");
        let write_rows_t = graph
            .new_tensor_1d_i32(rows, "mtp_write_rows")
            .expect("write rows");
        let kv_k = graph
            .new_tensor_3d_f32(
                MTP_TEST_HEAD_DIM,
                MTP_TEST_MAX_POSITIONS,
                MTP_TEST_KV_HEADS,
                "mtp_kv_k",
            )
            .expect("kv k");
        let kv_v = graph
            .new_tensor_3d_f32(
                MTP_TEST_HEAD_DIM,
                MTP_TEST_MAX_POSITIONS,
                MTP_TEST_KV_HEADS,
                "mtp_kv_v",
            )
            .expect("kv v");

        let attn_norm = graph.new_tensor_1d_f32(hidden, "attn_norm").expect("norm");
        let attn_q = graph
            .new_tensor_2d_f32(hidden, MTP_TEST_HEAD_DIM * MTP_TEST_Q_HEADS, "attn_q")
            .expect("q");
        let attn_k = graph
            .new_tensor_2d_f32(hidden, MTP_TEST_HEAD_DIM * MTP_TEST_KV_HEADS, "attn_k")
            .expect("k");
        let attn_v = graph
            .new_tensor_2d_f32(hidden, MTP_TEST_HEAD_DIM * MTP_TEST_KV_HEADS, "attn_v")
            .expect("v");
        let attn_output = graph
            .new_tensor_2d_f32(MTP_TEST_HEAD_DIM * MTP_TEST_Q_HEADS, hidden, "attn_output")
            .expect("output");
        let post_attention_norm = graph
            .new_tensor_1d_f32(hidden, "post_attention_norm")
            .expect("post norm");
        let ffn_gate_inp = graph
            .new_tensor_2d_f32(hidden, MTP_TEST_EXPERTS, "ffn_gate_inp")
            .expect("router");
        let exp_probs_b = graph
            .new_tensor_1d_f32(MTP_TEST_EXPERTS, "exp_probs_b")
            .expect("router bias");
        let ffn_up_exps = graph
            .new_tensor_3d_f32(hidden, MTP_TEST_EXPERT_FF, MTP_TEST_EXPERTS, "ffn_up_exps")
            .expect("up experts");
        let ffn_down_exps = graph
            .new_tensor_3d_f32(
                MTP_TEST_EXPERT_FF,
                hidden,
                MTP_TEST_EXPERTS,
                "ffn_down_exps",
            )
            .expect("down experts");
        let ffn_up_shexp = graph
            .new_tensor_2d_f32(hidden, MTP_TEST_SHEXP_FF, "ffn_up_shexp")
            .expect("up shexp");
        let ffn_down_shexp = graph
            .new_tensor_2d_f32(MTP_TEST_SHEXP_FF, hidden, "ffn_down_shexp")
            .expect("down shexp");
        let nextn_eh_proj = graph
            .new_tensor_2d_f32(2 * hidden, hidden, "nextn_eh_proj")
            .expect("eh proj");
        let nextn_enorm = graph
            .new_tensor_1d_f32(hidden, "nextn_enorm")
            .expect("enorm");
        let nextn_hnorm = graph
            .new_tensor_1d_f32(hidden, "nextn_hnorm")
            .expect("hnorm");
        let shared_head_norm = graph
            .new_tensor_1d_f32(hidden, "shared_head_norm")
            .expect("head norm");
        let output_head = graph
            .new_tensor_2d_f32(hidden, MTP_TEST_VOCAB, "output")
            .expect("output head");

        let all_inputs = [
            hidden_t,
            embedding_t,
            write_rows_t,
            kv_k,
            kv_v,
            attn_norm,
            attn_q,
            attn_k,
            attn_v,
            attn_output,
            post_attention_norm,
            ffn_gate_inp,
            exp_probs_b,
            ffn_up_exps,
            ffn_down_exps,
            ffn_up_shexp,
            ffn_down_shexp,
            nextn_eh_proj,
            nextn_enorm,
            nextn_hnorm,
            shared_head_norm,
            output_head,
        ];
        for input in all_inputs {
            graph
                .set_input(input)
                .expect("test input should be settable");
        }

        let (logits, next_hidden) = mtp_forward(
            &mut graph,
            &MtpWeights {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                post_attention_norm,
                ffn_gate_inp,
                exp_probs_b,
                ffn_up_exps,
                ffn_down_exps,
                ffn_up_shexp,
                ffn_down_shexp,
                nextn_eh_proj,
                nextn_enorm,
                nextn_hnorm,
                nextn_shared_head_norm: shared_head_norm,
            },
            output_head,
            hidden_t,
            embedding_t,
            &AttentionCache {
                arena_k: kv_k,
                arena_v: kv_v,
                write_rows: write_rows_t,
                span: rows,
                max_positions: MTP_TEST_MAX_POSITIONS,
            },
            rows,
            geometry,
        )
        .expect("MTP graph should build");
        graph.set_output(logits).expect("logits output");
        graph
            .prepare_outputs_for_upload(&[logits, next_hidden])
            .expect("prepare MTP outputs");

        let write_rows: Vec<i32> = (0..rows as i32).collect();
        graph
            .set_i32_slice(write_rows_t, &write_rows, "write_rows")
            .expect("write rows upload");
        graph
            .set_f32_slice(hidden_t, &weights.hidden_rows, "hidden")
            .expect("hidden upload");
        graph
            .set_f32_slice(embedding_t, &weights.embedding_rows, "embedding")
            .expect("embedding upload");
        let kv_zero = vec![0.0f32; MTP_TEST_HEAD_DIM * MTP_TEST_MAX_POSITIONS * MTP_TEST_KV_HEADS];
        graph
            .set_f32_slice(kv_k, &kv_zero, "kv_k")
            .expect("kv k upload");
        graph
            .set_f32_slice(kv_v, &kv_zero, "kv_v")
            .expect("kv v upload");
        for (tensor, values, name) in [
            (attn_norm, &weights.attn_norm, "attn_norm"),
            (attn_q, &weights.attn_q, "attn_q"),
            (attn_k, &weights.attn_k, "attn_k"),
            (attn_v, &weights.attn_v, "attn_v"),
            (attn_output, &weights.attn_output, "attn_output"),
            (
                post_attention_norm,
                &weights.post_attention_norm,
                "post_attention_norm",
            ),
            (ffn_gate_inp, &weights.ffn_gate_inp, "ffn_gate_inp"),
            (exp_probs_b, &weights.exp_probs_b, "exp_probs_b"),
            (ffn_up_exps, &weights.ffn_up_exps, "ffn_up_exps"),
            (ffn_down_exps, &weights.ffn_down_exps, "ffn_down_exps"),
            (ffn_up_shexp, &weights.ffn_up_shexp, "ffn_up_shexp"),
            (ffn_down_shexp, &weights.ffn_down_shexp, "ffn_down_shexp"),
            (nextn_eh_proj, &weights.nextn_eh_proj, "nextn_eh_proj"),
            (nextn_enorm, &weights.nextn_enorm, "nextn_enorm"),
            (nextn_hnorm, &weights.nextn_hnorm, "nextn_hnorm"),
            (
                shared_head_norm,
                &weights.nextn_shared_head_norm,
                "shared_head_norm",
            ),
            (output_head, &weights.output, "output_head"),
        ] {
            graph
                .set_f32_slice(tensor, values, name)
                .expect("weight upload");
        }

        let mut outputs = graph
            .compute_outputs_f32(&[
                (logits, MTP_TEST_VOCAB * rows),
                (next_hidden, hidden * rows),
            ])
            .expect("MTP graph should compute");
        let graph_next_hidden = outputs.pop().expect("next hidden");
        let graph_logits = outputs.pop().expect("logits");
        let (ref_logits, ref_next_hidden) = mtp_reference(&weights, rows);
        for (index, (actual, expected)) in graph_logits
            .iter()
            .zip(&ref_logits)
            .chain(graph_next_hidden.iter().zip(&ref_next_hidden))
            .enumerate()
        {
            let delta = (actual - expected).abs();
            assert!(
                delta <= 1e-4,
                "index {index}: actual={actual}, expected={expected}, delta={delta}"
            );
        }
    }
}
