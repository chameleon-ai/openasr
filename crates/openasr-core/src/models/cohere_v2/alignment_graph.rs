//! Cohere Transcribe 2 auxiliary alignment heads (f32-strict).
//!
//! Two small heads read pre-final-norm encoder block states captured by the
//! shared encoder graph:
//! * word-timestamp CTC head (`aux_ctc.heads.<layer>.net.1`): 1x1 conv on
//!   block 8, giving one `[vocab]` row per 80 ms encoder frame;
//! * word-boundary head (`aux_ctc.boundary_head`): expands the block 24 (2B)
//!   or 18 (Nano) states to 10 ms mel frames with learned subframe embeddings,
//!   adds a log-mel convolution, then four dialated residual blocks and a
//!   2-class start/end classifier.
//!
//! All tensors are held in f32, matching the reference's fp32-strict
//! `alignment_head`. OpenASR's mel frontend produces unpadded frames, so the
//! boundary head's masked GroupNorm degenerates to ordinary full-frame
//! GroupNorm; that invariant is checked by the caller's frame count.

use crate::ggml_runtime::{
    GgmlCpuGraphBuilder as Graph, GgmlCpuGraphError as Error, GgmlCpuGraphRunner, GgmlCpuTensor,
    GgmlLoadedWeightContext,
};

use super::runtime_contract::CohereV2AlignmentMetadata;

const GROUP_NORM_EPS: f32 = 1e-5;

type Result<T> = std::result::Result<T, Error>;

pub(super) struct EncodedAudio {
    pub bridge: Vec<f32>,
    pub word_timestamp_states: Option<Vec<f32>>,
    pub word_boundary_states: Option<Vec<f32>>,
}

pub(super) struct AlignmentHeadLogits {
    /// `[encoder_frames, alignment_vocab]` with each frame's classes
    /// contiguous (ggml `[vocab, frames]`, ne0 = class).
    pub ctc_logits: Vec<f32>,
    /// `[2, mel_frames]` channel-major start/end logits (ne0 = channel).
    pub boundary_logits: Option<Vec<f32>>,
}

struct Ops<'g, 'a> {
    g: &'g Graph<'a>,
    weights: &'g GgmlLoadedWeightContext,
}

impl<'a> Ops<'_, 'a> {
    fn w(&self, name: &str) -> Result<GgmlCpuTensor<'a>> {
        self.weights
            .tensor(name)
            .map(|t| t.as_graph_tensor())
            .ok_or_else(|| Error::LoadedWeightContextFailed {
                reason: format!("missing validated Cohere v2 alignment tensor '{name}'"),
            })
    }

    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<GgmlCpuTensor<'a>> {
        self.g.reshape_2d(self.w(name)?, rows, cols)
    }

    fn bias_1x(&self, name: &str, len: usize) -> Result<GgmlCpuTensor<'a>> {
        self.g.reshape_2d(self.w(name)?, 1, len)
    }

    /// Channel-major `[channels, frames]` times `[in, out]` weight with a
    /// channel bias, returning channel-major `[out, frames]`.
    fn linear(
        &self,
        x: GgmlCpuTensor<'a>,
        weight: &str,
        bias: &str,
        input: usize,
        output: usize,
        _frames: usize,
    ) -> Result<GgmlCpuTensor<'a>> {
        let w = self.matrix(weight, input, output)?;
        let y = self.g.mul_mat_f32(w, x)?;
        self.g.add(y, self.w(bias)?)
    }

    /// GGML `conv_1d` on time-major `[frames, in]` with a `[kernel, in, out]`
    /// kernel. The pack stores reversed PyTorch `[out, in, kernel]` dims.
    fn conv(
        &self,
        data: GgmlCpuTensor<'a>,
        weight: &str,
        padding: usize,
        dilation: usize,
    ) -> Result<GgmlCpuTensor<'a>> {
        self.g.conv_1d(self.w(weight)?, data, 1, padding, dilation)
    }
}

/// Compute the CTC and word-boundary head logits from captured encoder taps.
/// `mel` is channel-major `[128, mel_frames]`; the encoder taps are
/// frame-major `[encoder_frames, encoder_d_model]`, from block 8 (CTC) and
/// block 24 (2B) or 18 (Nano) for the boundary head.
pub(super) fn alignment_logits(
    runner: &mut GgmlCpuGraphRunner,
    weights: &GgmlLoadedWeightContext,
    metadata: CohereV2AlignmentMetadata,
    encoder_d_model: usize,
    hop_length: usize,
    mel_frames: usize,
    mel: &[f32],
    word_timestamp_states: &[f32],
    word_boundary_states: Option<&[f32]>,
) -> Result<AlignmentHeadLogits> {
    let encoder_frames = word_timestamp_states.len() / encoder_d_model;
    if mel.len() != 128 * mel_frames
        || word_timestamp_states.len() != encoder_d_model * encoder_frames
        || encoder_frames == 0
        || mel_frames == 0
    {
        return Err(Error::UnsupportedInputs {
            reason: "invalid Cohere v2 alignment inputs",
        });
    }
    if let Some(states) = word_boundary_states
        && states.len() != encoder_d_model * encoder_frames
    {
        return Err(Error::UnsupportedInputs {
            reason: "invalid Cohere v2 boundary tap shape",
        });
    }
    let mut g = runner.start_graph();

    // Tap data is channel-major in memory (`channel + d_model * frame`),
    // matching this tensor's layout.
    let ctc_states =
        g.new_tensor_2d_f32(encoder_d_model, encoder_frames, "cohere_v2_ctc_states")?;
    g.set_input(ctc_states)?;
    let prefix = format!("aux_ctc.heads.{}", metadata.word_timestamp_layer);
    let ctc_weight = Ops { g: &g, weights }.matrix(
        &format!("{prefix}.net.1.weight"),
        encoder_d_model,
        metadata.vocab_size,
    )?;
    let ctc_bias = Ops { g: &g, weights }.w(&format!("{prefix}.net.1.bias"))?;
    // Keep the `mul_mat` layout `[vocab, frames]` (ne0 = class): the
    // readback is then class-fastest per frame, i.e. `ctc_logits[frame]`
    // is the contiguous `classes` slice `alignment::log_softmax_frames`
    // chunks on. Transposing here would make frames the fastest axis
    // instead and silently scramble every frame's row.
    let ctc = g.add(g.mul_mat_f32(ctc_weight, ctc_states)?, ctc_bias)?;
    g.set_output(ctc)?;

    let mut outputs = vec![(ctc, encoder_frames * metadata.vocab_size)];
    let mut boundary = None;
    let mut boundary_inputs = None;
    if word_boundary_states.is_some() {
        let hidden = metadata.hidden_size;
        let k = metadata.kernel_size;
        let subframes = hop_length / 20; // 160 samples / (16 kHz * 10 ms) = 8
        let state_in =
            g.new_tensor_2d_f32(encoder_d_model, encoder_frames, "cohere_v2_boundary_states")?;
        let mel_in = g.new_tensor_2d_f32(128, mel_frames, "cohere_v2_boundary_mel")?;
        boundary_inputs = Some((state_in, mel_in));
        for input in [state_in, mel_in] {
            g.set_input(input)?;
        }
        let boundary_prefix = "aux_ctc.boundary_head";
        // enc_proj [d, hidden] -> [hidden, encoder_frames], plus subframe
        // embeddings [hidden, 8] broadcast into [hidden, 8, encoder_frames],
        // flattened as [hidden, 8 * encoder_frames] in subframe-major order.
        let projected = Ops { g: &g, weights }.linear(
            state_in,
            &format!("{boundary_prefix}.enc_proj.weight"),
            &format!("{boundary_prefix}.enc_proj.bias"),
            encoder_d_model,
            hidden,
            encoder_frames,
        )?;
        // ggml `add` only broadcasts rhs dims that divide the lhs dims, so
        // repeat the single projected row along the subframe axis first;
        // then `sub` ([hidden, subframes, 1, 1]) broadcasts over frames.
        let expanded = g.reshape_4d(projected, hidden, 1, encoder_frames, 1)?;
        let expanded = g.repeat_4d(expanded, hidden, subframes, encoder_frames, 1)?;
        let sub = g.reshape_4d(
            Ops { g: &g, weights }.w(&format!("{boundary_prefix}.sub"))?,
            hidden,
            subframes,
            1,
            1,
        )?;
        let expanded = g.add(expanded, sub)?;
        let expanded = g.reshape_2d(expanded, hidden, encoder_frames * subframes)?;
        let mut encoded = if encoder_frames * subframes >= mel_frames {
            g.cont(g.view_2d(expanded, hidden, mel_frames, hidden * 4, 0)?)?
        } else {
            let pad_frames = mel_frames - encoder_frames * subframes;
            let zeros = g.new_tensor_2d_f32(hidden, pad_frames, "cohere_v2_boundary_pad")?;
            g.set_input(zeros)?;
            g.set_f32_slice(
                zeros,
                &vec![0.0; hidden * pad_frames],
                "cohere_v2_boundary_pad",
            )?;
            g.concat(expanded, zeros, 1)?
        };
        // mel_proj: Conv1d(128 -> hidden, kernel=5, padding=2) on `[mel_frames, 128]`.
        let mel_t = g.cont(g.transpose(mel_in)?)?;
        let mel_conv = Ops { g: &g, weights }.conv(
            mel_t,
            &format!("{boundary_prefix}.mel_proj.weight"),
            k / 2,
            1,
        )?;
        let mel_conv = g.cont(g.transpose(mel_conv)?)?;
        let mel_bias = Ops { g: &g, weights }.w(&format!("{boundary_prefix}.mel_proj.bias"))?;
        encoded = g.add(g.add(encoded, mel_bias)?, mel_conv)?;

        for block in 0..metadata.boundary_dilations.len() {
            let prefix = format!("{boundary_prefix}.blocks.{block}");
            let dilation = metadata.boundary_dilations[block];
            let residual = encoded;
            // Channel-major [hidden, frames] -> time-major [frames, hidden] so
            // ggml_group_norm's channel axis (ne2) spans all hidden channels;
            // n_groups=1 normalizes over all channels and frames.
            let time_major = g.cont(g.transpose(residual)?)?;
            let grouped = g.reshape_4d(time_major, mel_frames, 1, hidden, 1)?;
            let normed = g.group_norm(grouped, 1, GROUP_NORM_EPS)?;
            let normed = g.reshape_2d(normed, mel_frames, hidden)?;
            // GroupNorm affine is scale-then-shift: `x * weight + bias`
            // per channel, not two adds.
            let normed = g.mul(
                normed,
                Ops { g: &g, weights }.bias_1x(&format!("{prefix}.norm.weight"), hidden)?,
            )?;
            let normed = g.add(
                normed,
                Ops { g: &g, weights }.bias_1x(&format!("{prefix}.norm.bias"), hidden)?,
            )?;
            let conv = Ops { g: &g, weights }.conv(
                normed,
                &format!("{prefix}.conv.weight"),
                (k / 2) * dilation,
                dilation,
            )?;
            let conv = g.add(
                conv,
                Ops { g: &g, weights }.bias_1x(&format!("{prefix}.conv.bias"), hidden)?,
            )?;
            let conv = g.gelu_erf(conv)?;
            let pointwise =
                Ops { g: &g, weights }.conv(conv, &format!("{prefix}.pw.weight"), 0, 1)?;
            let pointwise = g.add(
                pointwise,
                Ops { g: &g, weights }.bias_1x(&format!("{prefix}.pw.bias"), hidden)?,
            )?;
            let residual_update = g.cont(g.transpose(pointwise)?)?;
            encoded = g.add(residual, residual_update)?;
        }
        // Classifier: Conv1d(hidden -> 2, kernel=1) on `[mel_frames, hidden]`.
        let time_major = g.cont(g.transpose(encoded)?)?;
        let logits = Ops { g: &g, weights }.conv(
            time_major,
            &format!("{boundary_prefix}.out.weight"),
            0,
            1,
        )?;
        // Keep the transposed `[2, mel_frames]` layout (ne0 = channel):
        // the `cont` materializes it so each frame's start/end pair is
        // contiguous, the indexing `alignment::word_timestamps` uses.
        let logits = g.cont(g.transpose(logits)?)?;
        let bias = Ops { g: &g, weights }.w(&format!("{boundary_prefix}.out.bias"))?;
        let logits = g.add(logits, bias)?;
        g.set_output(logits)?;
        outputs.push((logits, mel_frames * 2));
        boundary = Some(logits);
    }
    let tensors = outputs
        .iter()
        .map(|(tensor, _)| *tensor)
        .collect::<Vec<_>>();
    g.prepare_one_shot_outputs_for_upload(&tensors)?;
    g.set_f32_slice(ctc_states, word_timestamp_states, "cohere_v2_ctc_states")?;
    if let (Some(boundary_states), Some((state_in, mel_in))) =
        (word_boundary_states, boundary_inputs)
    {
        g.set_f32_slice(state_in, boundary_states, "cohere_v2_boundary_states")?;
        g.set_f32_slice(mel_in, mel, "cohere_v2_boundary_mel")?;
    }
    let mut values = g.compute_outputs_f32(&outputs)?;
    let boundary_logits = boundary.map(|_| values.pop().expect("boundary output"));
    let ctc_logits = values.pop().expect("ctc output");
    Ok(AlignmentHeadLogits {
        ctc_logits,
        boundary_logits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ggml_runtime::GgmlCpuGraphConfig;

    fn run_mul_mat_variant(mode: u8) -> Vec<f32> {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu runner");
        let mut g = runner.start_graph();
        // Weight as stored in the pack: ggml [kernel=1, in=4, out=3],
        // flat index = in + 4 * out.
        let w = g.new_tensor_3d_f32(1, 4, 3, "w3d").expect("weight tensor");
        g.set_input(w).expect("weight input");
        let w_vals: Vec<f32> = (0..12).map(|i| i as f32).collect();
        // State [in=4, frames=2], flat index = in + 4 * frame.
        let x = g.new_tensor_2d_f32(4, 2, "x").expect("state tensor");
        g.set_input(x).expect("state input");
        let x_vals = vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let w2 = g.reshape_2d(w, 4, 3).expect("reshape weight");
        let y = g.mul_mat_f32(w2, x).expect("mul_mat");
        let y = match mode {
            0 => y,
            1 => g.transpose(y).expect("transpose"),
            _ => g.cont(g.transpose(y).expect("transpose")).expect("cont"),
        };
        g.set_output(y).expect("output");
        g.prepare_one_shot_outputs_for_upload(&[y])
            .expect("prepare");
        g.set_f32_slice(w, &w_vals, "w3d").expect("fill weight");
        g.set_f32_slice(x, &x_vals, "x").expect("fill state");
        g.compute_outputs_f32(&[(y, 6)])
            .expect("compute")
            .pop()
            .unwrap()
    }

    #[test]
    fn reshaped_3d_weight_mul_mat_matches_hand_computed() {
        let w_vals: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let x_vals = vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let mut frame_major = vec![0.0f32; 6];
        for frame in 0..2 {
            for out in 0..3 {
                frame_major[frame * 3 + out] = (0..4)
                    .map(|i| w_vals[i + 4 * out] * x_vals[i + 4 * frame])
                    .sum();
            }
        }
        // Transposed readback is frame-fastest: flat = frame + 2 * out.
        let mut frame_fastest = vec![0.0f32; 6];
        for out in 0..3 {
            for frame in 0..2 {
                frame_fastest[out * 2 + frame] = (0..4)
                    .map(|i| w_vals[i + 4 * out] * x_vals[i + 4 * frame])
                    .sum();
            }
        }
        // Raw mul_mat readback is ne0-fastest (class within each frame),
        // the layout `alignment::log_softmax_frames` chunks on.
        assert_eq!(run_mul_mat_variant(0), frame_major);
        // A bare transpose is a view: readback copies the underlying buffer,
        // so it still yields the raw order. Only `cont` materializes the
        // swapped logical layout.
        assert_eq!(run_mul_mat_variant(1), frame_major);
        assert_eq!(run_mul_mat_variant(2), frame_fastest);
    }

    #[test]
    fn conv_1d_kernel_layout_matches_hand_computed() {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu runner");
        let mut g = runner.start_graph();
        // Kernel ggml [k=2, in=2, out=2], flat = k + 2*in + 4*out.
        let kernel = g
            .new_tensor_3d_f32(2, 2, 2, "kernel")
            .expect("kernel tensor");
        g.set_input(kernel).expect("kernel input");
        let kernel_vals: Vec<f32> = (0..8).map(|i| i as f32).collect();
        // Data [frames=3, in=2], flat = frame + 3*in, no padding, stride 1.
        let data = g.new_tensor_2d_f32(3, 2, "data").expect("data tensor");
        g.set_input(data).expect("data input");
        let data_vals = vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
        let y = g.conv_1d(kernel, data, 1, 0, 1).expect("conv_1d");
        g.set_output(y).expect("output");
        g.prepare_one_shot_outputs_for_upload(&[y])
            .expect("prepare");
        g.set_f32_slice(kernel, &kernel_vals, "kernel")
            .expect("fill kernel");
        g.set_f32_slice(data, &data_vals, "data")
            .expect("fill data");
        let values = g.compute_outputs_f32(&[(y, 4)]).expect("compute");
        // `ggml_conv_1d` returns [frames, out] ne0-fastest: frame + 2*out.
        // out(f) = sum_{in,k} kernel[k + 2*in + 4*out] * data[(f+k) + 3*in]
        let mut expected = vec![0.0f32; 4];
        for frame in 0..2 {
            for out in 0..2 {
                let mut sum = 0.0f32;
                for k in 0..2 {
                    for i in 0..2 {
                        sum += kernel_vals[k + 2 * i + 4 * out] * data_vals[(frame + k) + 3 * i];
                    }
                }
                expected[frame + 2 * out] = sum;
            }
        }
        assert_eq!(values[0], expected);
    }

    #[test]
    fn group_norm_single_group_normalizes_over_all_frames_and_channels() {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu runner");
        let mut g = runner.start_graph();
        // [frames=4, 1, channels=3, 1], flat = frame + 4*channel.
        let x = g.new_tensor_4d_f32(4, 1, 3, 1, "x").expect("tensor");
        g.set_input(x).expect("input");
        let vals: Vec<f32> = (0..12).map(|i| (i * 3 - 10) as f32).collect();
        let y = g.group_norm(x, 1, 1e-5).expect("group_norm");
        g.set_output(y).expect("output");
        g.prepare_one_shot_outputs_for_upload(&[y])
            .expect("prepare");
        g.set_f32_slice(x, &vals, "x").expect("fill");
        let values = g.compute_outputs_f32(&[(y, 12)]).expect("compute");
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32;
        let expected: Vec<f32> = vals
            .iter()
            .map(|v| (v - mean) / (var + 1e-5).sqrt())
            .collect();
        assert!((values[0][0] - expected[0]).abs() < 1e-5);
    }

    #[test]
    fn bias_1x_add_broadcasts_per_channel() {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu runner");
        let mut g = runner.start_graph();
        // Input [frames=4, channels=3] frame-fastest, flat = frame + 4*channel.
        let x = g.new_tensor_2d_f32(4, 3, "x").expect("tensor");
        g.set_input(x).expect("input");
        let x_vals: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let weight = g.new_tensor_1d_f32(3, "weight").expect("weight tensor");
        g.set_input(weight).expect("weight input");
        let weight_vals = vec![2.0f32, 3.0, 4.0];
        let y = g
            .add(x, g.reshape_2d(weight, 1, 3).expect("reshape"))
            .expect("add");
        g.set_output(y).expect("output");
        g.prepare_one_shot_outputs_for_upload(&[y])
            .expect("prepare");
        g.set_f32_slice(x, &x_vals, "x").expect("fill");
        g.set_f32_slice(weight, &weight_vals, "weight")
            .expect("fill weight");
        let values = g.compute_outputs_f32(&[(y, 12)]).expect("compute");
        let mut expected = vec![0.0f32; 12];
        for frame in 0..4 {
            for channel in 0..3 {
                expected[frame + 4 * channel] = x_vals[frame + 4 * channel] + weight_vals[channel];
            }
        }
        assert_eq!(values[0], expected);
    }

    #[test]
    fn group_norm_through_transpose_reshape_chain() {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu runner");
        let mut g = runner.start_graph();
        // Residual [channels=3, frames=4] channel-major, flat = channel + 3*frame.
        let residual = g.new_tensor_2d_f32(3, 4, "residual").expect("tensor");
        g.set_input(residual).expect("input");
        let vals: Vec<f32> = (0..12).map(|i| (i * 3 - 10) as f32).collect();
        let time_major = g
            .cont(g.transpose(residual).expect("transpose"))
            .expect("cont");
        let grouped = g.reshape_4d(time_major, 4, 1, 3, 1).expect("reshape_4d");
        let normed = g.group_norm(grouped, 1, 1e-5).expect("group_norm");
        let normed = g.reshape_2d(normed, 4, 3).expect("reshape_2d");
        g.set_output(normed).expect("output");
        g.prepare_one_shot_outputs_for_upload(&[normed])
            .expect("prepare");
        g.set_f32_slice(residual, &vals, "residual").expect("fill");
        let values = g.compute_outputs_f32(&[(normed, 12)]).expect("compute");
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32;
        let mut expected = vec![0.0f32; 12];
        for frame in 0..4 {
            for channel in 0..3 {
                expected[frame + 4 * channel] =
                    (vals[channel + 3 * frame] - mean) / (var + 1e-5).sqrt();
            }
        }
        for (got, want) in values[0].iter().zip(&expected) {
            assert!((got - want).abs() < 1e-4, "got {got} want {want}");
        }
    }

    fn norm_affine_stage(mode: u8) -> Vec<f32> {
        let mut runner = GgmlCpuGraphRunner::new(GgmlCpuGraphConfig::conservative_default())
            .expect("cpu runner");
        let mut g = runner.start_graph();
        // Residual [channels=3, frames=4] channel-major, flat = channel + 3*frame.
        let residual = g.new_tensor_2d_f32(3, 4, "residual").expect("tensor");
        g.set_input(residual).expect("input");
        let vals: Vec<f32> = (0..12).map(|i| (i * 3 - 10) as f32).collect();
        let weight = g.new_tensor_1d_f32(3, "weight").expect("weight tensor");
        let weight_vals = vec![2.0f32, 3.0, 4.0];
        let bias = g.new_tensor_1d_f32(3, "bias").expect("bias tensor");
        let bias_vals = vec![0.5f32, -0.5, 1.0];
        if mode >= 1 {
            g.set_input(weight).expect("weight input");
        }
        if mode >= 2 {
            g.set_input(bias).expect("bias input");
        }
        let time_major = g
            .cont(g.transpose(residual).expect("transpose"))
            .expect("cont");
        let grouped = g.reshape_4d(time_major, 4, 1, 3, 1).expect("reshape_4d");
        let normed = g.group_norm(grouped, 1, 1e-5).expect("group_norm");
        let normed = g.reshape_2d(normed, 4, 3).expect("reshape_2d");
        let normed = match mode {
            0 => normed,
            1 => g
                .mul(normed, g.reshape_2d(weight, 1, 3).expect("weight reshape"))
                .expect("mul weight"),
            _ => {
                let normed = g
                    .mul(normed, g.reshape_2d(weight, 1, 3).expect("weight reshape"))
                    .expect("mul weight");
                g.add(normed, g.reshape_2d(bias, 1, 3).expect("bias reshape"))
                    .expect("add bias")
            }
        };
        g.set_output(normed).expect("output");
        g.prepare_one_shot_outputs_for_upload(&[normed])
            .expect("prepare");
        g.set_f32_slice(residual, &vals, "residual").expect("fill");
        if mode >= 1 {
            g.set_f32_slice(weight, &weight_vals, "weight")
                .expect("fill weight");
        }
        if mode >= 2 {
            g.set_f32_slice(bias, &bias_vals, "bias")
                .expect("fill bias");
        }
        g.compute_outputs_f32(&[(normed, 12)])
            .expect("compute")
            .pop()
            .unwrap()
    }

    #[test]
    fn norm_affine_chain_matches_hand_computed() {
        let vals: Vec<f32> = (0..12).map(|i| (i * 3 - 10) as f32).collect();
        let weight_vals = vec![2.0f32, 3.0, 4.0];
        let bias_vals = vec![0.5f32, -0.5, 1.0];
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / vals.len() as f32;
        let std = (var + 1e-5).sqrt();
        let mut base = vec![0.0f32; 12];
        for frame in 0..4 {
            for channel in 0..3 {
                base[frame + 4 * channel] = (vals[channel + 3 * frame] - mean) / std;
            }
        }
        let stage0 = norm_affine_stage(0);
        for (got, want) in stage0.iter().zip(&base) {
            assert!((got - want).abs() < 1e-4, "stage0 got {got} want {want}");
        }
        let mut want1 = base.clone();
        for frame in 0..4 {
            for channel in 0..3 {
                want1[frame + 4 * channel] *= weight_vals[channel];
            }
        }
        let stage1 = norm_affine_stage(1);
        for (got, want) in stage1.iter().zip(&want1) {
            assert!((got - want).abs() < 1e-4, "stage1 got {got} want {want}");
        }
        let mut want2 = want1.clone();
        for frame in 0..4 {
            for channel in 0..3 {
                want2[frame + 4 * channel] += bias_vals[channel];
            }
        }
        let stage2 = norm_affine_stage(2);
        for (got, want) in stage2.iter().zip(&want2) {
            assert!((got - want).abs() < 1e-4, "stage2 got {got} want {want}");
        }
    }
}
