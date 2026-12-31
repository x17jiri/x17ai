//------------------------------------------------------------------------------
//
// Copyright 2025 Jiri Bobek. All rights reserved.
// License: GPL 3.0 or later. See LICENSE.txt for details.
//
//------------------------------------------------------------------------------

#![allow(warnings)] // TODO - disabling warnings for main.rs. Remove this later.
#![allow(non_snake_case)]
#![allow(clippy::manual_is_multiple_of)]
#![feature(generic_const_exprs)]
#![feature(macro_metavar_expr)]
#![feature(string_from_utf8_lossy_owned)]
#![feature(f16)]
#![feature(thin_box)]
#![feature(box_into_inner)]

use std::io::{Error, ErrorKind};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use x17ai::device::cuda::{CudaDevice, CudaTimer, attn, gemm, lion::Lion};
use x17ai::dtype::DType;
use x17ai::tensor::Tensor;
use x17ai::Diagnostics;
use x17ai::util::InvSqrt;

mod layers;
mod stack;
mod vocab;

const LION: Lion = Lion {
	lr: 1e-4, beta1: 0.9, beta2: 0.99, decay: 0.1,
};
// Scale the step itself because Lion takes the sign of the momentum blend.
const TEMPERATURE_LION: Lion = Lion { lr: LION.lr * 0.1, ..LION };

const HEAD_DIM: usize = 32;
const N_HEADS: usize = 64;
const ATTN_WIDTH: usize = N_HEADS * HEAD_DIM;
const F_WIDTH: usize = 2048;
const FIXED_I8_SCALE: f64 = 8.0;
const K_I8_SCALE: f64 = 16.0;
const ATTN_OUT_I8_SCALE: f64 = 16.0;
// Single-pair benchmark only. The model stack uses Config::attention_window.
const WINDOW_SIZE: usize = 0;
const L2_NORM_EPS: f64 = 1.0 / (1024.0 * 1024.0 * 1024.0 * 1024.0 * 1024.0 * 1024.0 * 1024.0);

fn time_gemm<'d, 'a, E: gemm::GemmEpilogue>(
	device: &'d CudaDevice, kernel: &'a gemm::GemmKernel<E>, args: gemm::GemmArgs<'a, E>,
) -> Result<(CudaTimer<'d>, f64), Box<dyn std::error::Error>> {
	let ops = kernel.n_ops(args.a, args.b);
	let timer = CudaTimer::new(device)?;
	timer.start()?;
	kernel.launch(args)?;
	timer.stop()?;
	Ok((timer, ops))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
	let mut args = std::env::args_os().skip(1);
	if let Some(mode) = args.next() {
		let usage = "usage: x17ai [--model DIR [INPUT.safetensors|TOKENS.bin [--lion | --overfit STEPS VALIDATION.bin [TOKENS]]]]";
		let dir = args.next().ok_or(usage)?;
		let input = args.next().map(PathBuf::from).unwrap_or_else(|| tensor_path("x_f8.safetensors"));
		let lion = match args.next() {
			None => false,
			Some(flag) if flag == "--lion" => true,
			Some(flag) if mode == "--model" && flag == "--overfit" => {
				let steps = args.next().ok_or(usage)?.to_string_lossy().parse()?;
				let validation = args.next().ok_or(usage)?;
				let tokens = args.next().map(|n| n.to_string_lossy().parse()).transpose()?.unwrap_or(16384);
				if args.next().is_some() { return Err(usage.into()); }
				return stack::overfit::run(Path::new(&dir), &input, Path::new(&validation), steps, tokens);
			},
			_ => return Err(usage.into()),
		};
		if mode != "--model" || args.next().is_some() {
			return Err(usage.into());
		}
		return stack::run(Path::new(&dir), &input, lion);
	}
	let device = CudaDevice::new(0)?;

	let x = Tensor::from_safetensors_file(tensor_path("x_i8.safetensors"), device.clone())?;
	let (qg_weights, q_weights, gate_weights) = layers::load_qg(
		&device, &tensor_path("attn_q_weights_i8.safetensors"), &tensor_path("attn_gate_weights_i8.safetensors"),
	)?;
	let kv_weights = Tensor::from_safetensors_file(
		tensor_path("attn_kv_weights_i8.safetensors"),
		device.clone(),
	)?;
	let ffn_f_weights = Tensor::from_safetensors_file(
		tensor_path("ffn_f_weights_i8.safetensors"),
		device.clone(),
	)?;
	let ffn_y_weights = Tensor::from_safetensors_file(
		tensor_path("ffn_y_weights_i8.safetensors"),
		device.clone(),
	)?;
	let attn_y_weights = Tensor::from_safetensors_file(
		tensor_path("attn_y_weights_i8.safetensors"),
		device.clone(),
	)?;
	let sinks_k = Tensor::from_safetensors_file(
		tensor_path("sinks_k_i8.safetensors"),
		device.clone(),
	)?;
	let sinks_v = Tensor::from_safetensors_file(
		tensor_path("sinks_v_i8.safetensors"),
		device.clone(),
	)?;
	let attn_temperature = Tensor::from_safetensors_file(
		tensor_path("attn_temperature_f32.safetensors"),
		device.clone(),
	)?;
	let (n_inputs, model_dim, q_proj_outputs) = validate_attn_q_inputs(&x, &q_weights)?;
	// Only learned heads have Q rows. The KV suffix contains the remaining V rows.
	let learned_heads = q_proj_outputs / HEAD_DIM;
	let positional_heads = N_HEADS - learned_heads;
	let kv_proj_outputs = validate_attn_kv_inputs(&x, &kv_weights, model_dim, q_proj_outputs)?;
	let ffn_f_proj_outputs = validate_ffn_f_inputs(&x, &ffn_f_weights, model_dim)?;
	validate_y_weights("ffn", &ffn_y_weights, model_dim, F_WIDTH)?;
	validate_y_weights("attn", &attn_y_weights, model_dim, ATTN_WIDTH)?;
	// Both standalone branches receive full-magnitude BF16 gradients.
	let dy = Tensor::from_safetensors_file(tensor_path("d_y_bf16.safetensors"), device.clone())?;
	let kv_weights = kv_weights.reshape(&[kv_proj_outputs, model_dim])?;

	let q = Tensor::new_empty(&[n_inputs, q_proj_outputs], DType::Int8, device.clone())?;
	let gate_logits = Tensor::new_empty(&[n_inputs, N_HEADS], DType::Bf16, device.clone())?;
	let kv = Tensor::new_empty(&[n_inputs, kv_proj_outputs], DType::Int8, device.clone())?;
	let kv_rrms = Tensor::new_empty(&[n_inputs, N_HEADS], DType::F32, device.clone())?;
	let attn_out = Tensor::new_empty(&[n_inputs, ATTN_WIDTH], DType::Int8, device.clone())?;
	let attn_m = Tensor::new_empty(&[learned_heads, n_inputs], DType::F32, device.clone())?;
	let attn_y = Tensor::new_empty(&[n_inputs, model_dim], DType::E4m3, device.clone())?;
	let ffn_f = Tensor::new_empty(&[n_inputs, F_WIDTH], DType::E4m3, device.clone())?;
	let ffn_f_backvec = Tensor::new_empty(&[n_inputs, ffn_f_proj_outputs], DType::Bf16, device.clone())?;
	let ffn_d_f_pregate = Tensor::new_empty(ffn_f_backvec.shape(), DType::Bf16, device.clone())?;
	let ffn_y = Tensor::new_empty(&[n_inputs, model_dim], DType::E4m3, device.clone())?;

	let mut diagnostics = Diagnostics::new();
	let attn_kernels = layers::AttnKernels::new(&device, model_dim, learned_heads, &mut diagnostics);
	print_diagnostics(&diagnostics);
	let layers::AttnKernels {
		q: attn_q_kernel, gate: attn_gate_kernel, kv: attn_kv_kernel,
		attention: attn_kernel, y: attn_y_kernel,
	} = attn_kernels?;

	let mut diagnostics = Diagnostics::new();
	let ffn_kernels = layers::FfnKernels::new(&device, model_dim, &mut diagnostics);
	print_diagnostics(&diagnostics);
	let layers::FfnKernels { f: ffn_f_kernel, y: ffn_y_kernel } = ffn_kernels?;

	let attn_da_kernel = create_attn_da_kernel(device.clone(), model_dim, &mut diagnostics);
	let attn_dw_y_kernel = create_attn_dw_y_kernel::<gemm::WeightGradEpilogue>(
		device.clone(), model_dim, &mut diagnostics,
	);
	print_diagnostics(&diagnostics);
	let (attn_da_kernel, attn_dw_y_kernel) = (attn_da_kernel?, attn_dw_y_kernel?);
	let attn_da = Tensor::new_empty(attn_out.shape(), DType::Bf16, device.clone())?;
	let attn_dw_y = Tensor::new_empty(attn_y_weights.shape(), DType::F32, device.clone())?;
	let projections = layers::AttnInputBackward::<gemm::WeightGradEpilogue>::new(
		&device, model_dim, learned_heads, &mut diagnostics,
	);
	print_diagnostics(&diagnostics);
	let projections = projections?;
	let attn_dx = Tensor::new_empty(x.shape(), DType::Bf16, device.clone())?;
	let attn_dw_qg = Tensor::new_empty(qg_weights.shape(), DType::F32, device.clone())?;
	let attn_dw_kv = Tensor::new_empty(kv_weights.shape(), DType::F32, device.clone())?;

	let mut diagnostics = Diagnostics::new();
	let ffn_dw_y_kernel = create_ffn_dw_y_kernel::<gemm::WeightGradEpilogue>(device.clone(), model_dim, F_WIDTH, &mut diagnostics);
	print_diagnostics(&diagnostics);
	let ffn_dw_y_kernel = ffn_dw_y_kernel?;
	let ffn_dw_y = Tensor::new_empty(ffn_y_weights.shape(), DType::F32, device.clone())?;

	let mut diagnostics = Diagnostics::new();
	let ffn_df_kernel = create_ffn_df_kernel(device.clone(), model_dim, F_WIDTH, &mut diagnostics);
	print_diagnostics(&diagnostics);
	let ffn_df_kernel = ffn_df_kernel?;

	let mut diagnostics = Diagnostics::new();
	let ffn_dw_f_kernel = create_input_dw_kernel::<gemm::WeightGradEpilogue>(device.clone(), "ffn_d_f_weights", ffn_f_proj_outputs, model_dim, &mut diagnostics);
	print_diagnostics(&diagnostics);
	let ffn_dw_f_kernel = ffn_dw_f_kernel?;
	let ffn_dw_f = Tensor::new_empty(ffn_f_weights.shape(), DType::F32, device.clone())?;

	let mut diagnostics = Diagnostics::new();
	let ffn_dx_kernel = create_input_dx_kernel::<false>(device.clone(), "ffn_d_x", ffn_f_proj_outputs, model_dim, &mut diagnostics);
	print_diagnostics(&diagnostics);
	let ffn_dx_kernel = ffn_dx_kernel?;

	let q_timer = CudaTimer::new(device.as_ref())?;
	q_timer.start()?;
	attn_q_kernel.launch(gemm::GemmArgs {
		a: &x,
		b: &q_weights,
		c: &q,
		extra: gemm::NoExtraArgs::new(),
	})?;
	q_timer.stop()?;

	let gate_timer = CudaTimer::new(device.as_ref())?;
	gate_timer.start()?;
	attn_gate_kernel.launch(gemm::GemmArgs {
		a: &x,
		b: &gate_weights,
		c: &gate_logits,
		extra: gemm::NoExtraArgs::new(),
	})?;
	gate_timer.stop()?;

	let kv_timer = CudaTimer::new(device.as_ref())?;
	kv_timer.start()?;
	attn_kv_kernel.launch(gemm::GemmArgs {
		a: &x,
		b: &kv_weights,
		c: &kv,
		extra: gemm::RMSNormExtraArgs::new(&kv_rrms),
	})?;
	kv_timer.stop()?;

	let attn_args = attn::AttnKernelArgs {
		q: &q,
		gate_logits: &gate_logits,
		kv: &kv,
		sink_k: &sinks_k,
		sink_v: &sinks_v,
		attn_temperature: &attn_temperature,
		out: &attn_out,
		saved_m: Some(&attn_m),
		window_size: WINDOW_SIZE,
	};
	let attn_timer = CudaTimer::new(device.as_ref())?;
	attn_timer.start()?;
	attn_kernel.launch(attn_args)?;
	attn_timer.stop()?;

	let attn_y_timer = CudaTimer::new(device.as_ref())?;
	attn_y_timer.start()?;
	attn_y_kernel.launch(gemm::GemmArgs {
		a: &attn_out,
		b: &attn_y_weights,
		c: &attn_y,
		extra: gemm::NoExtraArgs::new(),
	})?;
	attn_y_timer.stop()?;

	let ffn_f_timer = CudaTimer::new(device.as_ref())?;
	ffn_f_timer.start()?;
	ffn_f_kernel.launch(gemm::GemmArgs {
		a: &x,
		b: &ffn_f_weights,
		c: &ffn_f,
		extra: gemm::GeGluExtraArgs { backvec: Some(&ffn_f_backvec) },
	})?;
	ffn_f_timer.stop()?;

	let ffn_y_timer = CudaTimer::new(device.as_ref())?;
	ffn_y_timer.start()?;
	ffn_y_kernel.launch(gemm::GemmArgs {
		a: &ffn_f,
		b: &ffn_y_weights,
		c: &ffn_y,
		extra: gemm::NoExtraArgs::new(),
	})?;
	ffn_y_timer.stop()?;

	let attn_da_timer = CudaTimer::new(&device)?;
	attn_da_timer.start()?;
	attn_da_kernel.launch(gemm::GemmArgs {
		a: &dy, b: &attn_y_weights, c: &attn_da, extra: gemm::NoExtraArgs::new(),
	})?;
	attn_da_timer.stop()?;
	let attn_da_ops = attn_da_kernel.n_ops(&dy, &attn_y_weights);

	// Keep the initial A for the byte-for-byte replay check.
	let replay_a = Tensor::new_empty(attn_out.shape(), DType::Int8, device.clone())?;
	let attn_g = Tensor::new_empty(attn_out.shape(), DType::Bf16, device.clone())?;
	let attn_dqg = Tensor::new_empty(&[n_inputs, q_proj_outputs + N_HEADS], DType::Bf16, device.clone())?;
	let replay_timer = CudaTimer::new(&device)?;
	replay_timer.start()?;
	attn_kernel.replay(
		attn::AttnKernelArgs { out: &replay_a, saved_m: None, ..attn_args },
		attn::AttnReplayArgs { da: &attn_da, g: &attn_g, dqg: &attn_dqg },
	)?;
	replay_timer.stop()?;

	let sink_partials = Tensor::new_empty(&[2 * learned_heads * (n_inputs / 64), HEAD_DIM], DType::F32, device.clone())?;
	let d_sinks = Tensor::new_empty(&[learned_heads + N_HEADS, HEAD_DIM], DType::F32, device.clone())?;
	let dt_partials = Tensor::new_empty(&[learned_heads, n_inputs / 16], DType::F32, device.clone())?;
	let attn_dt = Tensor::new_empty(attn_temperature.shape(), DType::F32, device.clone())?;
	let dq_timer = CudaTimer::new(&device)?;
	dq_timer.start()?;
	attn_kernel.dq(attn_args, attn::AttnDQArgs {
		g: &attn_g, dqg: &attn_dqg, sink_partials: &sink_partials, d_sinks: &d_sinks, update_sinks: None,
		partials: &dt_partials, d_temperature: &attn_dt,
	})?;
	dq_timer.stop()?;

	let attn_dkv = Tensor::new_empty(kv.shape(), DType::Bf16, device.clone())?;
	let dkv_timer = CudaTimer::new(&device)?;
	dkv_timer.start()?;
	attn_kernel.dkv(attn_args, attn::AttnDKVArgs {
		g: &attn_g, kv_rrms: &kv_rrms, dkv: &attn_dkv, model_dim,
	})?;
	dkv_timer.stop()?;

	let attn_dw_y_timer = CudaTimer::new(&device)?;
	attn_dw_y_timer.start()?;
	attn_dw_y_kernel.launch(gemm::GemmArgs {
		a: &dy, b: &replay_a, c: &attn_dw_y,
		extra: gemm::WeightGradExtraArgs { grad_scale: None },
	})?;
	attn_dw_y_timer.stop()?;
	let attn_dw_y_ops = attn_dw_y_kernel.n_ops(&dy, &attn_out);

	// Snapshot the combined Q and gate contribution for the standalone check. KV adds to dX in place.
	let dx_qg_time = time_gemm(&device, &projections.dx_qg, gemm::GemmArgs {
		a: &attn_dqg, b: &qg_weights, c: &attn_dx, extra: gemm::NoExtraArgs::new(),
	})?;
	let attn_dx_qg = attn_dx.copy_to_cpu()?;
	let dx_kv_time = time_gemm(&device, &projections.dx_kv, gemm::GemmArgs {
		a: &attn_dkv, b: &kv_weights, c: &attn_dx, extra: gemm::NoExtraArgs::new(),
	})?;
	let dw_qg_time = time_gemm(&device, &projections.dw_qg, gemm::GemmArgs {
		a: &attn_dqg, b: &x, c: &attn_dw_qg, extra: gemm::WeightGradExtraArgs { grad_scale: None },
	})?;
	let dw_kv_time = time_gemm(&device, &projections.dw_kv, gemm::GemmArgs {
		a: &attn_dkv, b: &x, c: &attn_dw_kv, extra: gemm::WeightGradExtraArgs { grad_scale: None },
	})?;

	let ffn_dw_y_timer = CudaTimer::new(&device)?;
	ffn_dw_y_timer.start()?;
	ffn_dw_y_kernel.launch(gemm::GemmArgs {
		a: &dy,
		b: &ffn_f,
		c: &ffn_dw_y,
		extra: gemm::WeightGradExtraArgs { grad_scale: None },
	})?;
	ffn_dw_y_timer.stop()?;
	let ffn_dw_y_ops = ffn_dw_y_kernel.n_ops(&dy, &ffn_f);
	// Fuse the GeGLU derivatives and store interleaved BF16 dZ pairs.
	let ffn_df_timer = CudaTimer::new(&device)?;
	ffn_df_timer.start()?;
	ffn_df_kernel.launch(gemm::GemmArgs {
		a: &dy,
		b: &ffn_y_weights,
		c: &ffn_d_f_pregate,
		extra: gemm::GeGluExtraArgs { backvec: Some(&ffn_f_backvec) },
	})?;
	ffn_df_timer.stop()?;
	let ffn_df_ops = ffn_df_kernel.n_ops(&dy, &ffn_y_weights);

	let ffn_dw_f_timer = CudaTimer::new(&device)?;
	ffn_dw_f_timer.start()?;
	ffn_dw_f_kernel.launch(gemm::GemmArgs {
		a: &ffn_d_f_pregate,
		b: &x,
		c: &ffn_dw_f,
		extra: gemm::WeightGradExtraArgs { grad_scale: None },
	})?;
	ffn_dw_f_timer.stop()?;
	let ffn_dw_f_ops = ffn_dw_f_kernel.n_ops(&ffn_d_f_pregate, &x);

	// All dY consumers are done. Reuse its BF16 buffer.
	let ffn_dx = dy;
	let ffn_dx_timer = CudaTimer::new(&device)?;
	ffn_dx_timer.start()?;
	ffn_dx_kernel.launch(gemm::GemmArgs {
		a: &ffn_d_f_pregate,
		b: &ffn_f_weights,
		c: &ffn_dx,
		extra: gemm::NoExtraArgs::new(),
	})?;
	ffn_dx_timer.stop()?;
	let ffn_dx_ops = ffn_dx_kernel.n_ops(&ffn_d_f_pregate, &ffn_f_weights);

	let ffn_dx = ffn_dx.to_cpu()?;
	let ffn_dw_y = ffn_dw_y.to_cpu()?;
	let ffn_dw_f = ffn_dw_f.to_cpu()?;
	let ffn_f_backvec = ffn_f_backvec.to_cpu()?;
	let ffn_d_f_pregate = ffn_d_f_pregate.to_cpu()?;
	let q = q.to_cpu()?;
	let gate_logits = gate_logits.to_cpu()?;
	let kv = kv.to_cpu()?;
	let kv_rrms = kv_rrms.to_cpu()?;
	let attn_out = attn_out.to_cpu()?;
	let replay_a = replay_a.to_cpu()?;
	let attn_g = attn_g.to_cpu()?;
	let attn_dqg = attn_dqg.to_cpu()?;
	let attn_dkv = attn_dkv.to_cpu()?;
	let attn_dt = attn_dt.to_cpu()?;
	let d_sinks = d_sinks.to_cpu()?;
	let attn_m = attn_m.to_cpu()?;
	let attn_y = attn_y.to_cpu()?;
	let attn_da = attn_da.to_cpu()?;
	let attn_dw_y = attn_dw_y.to_cpu()?;
	let input_grads = [
		("attn_d_x_qg_bf16.safetensors", attn_dx_qg),
		("attn_d_x_bf16.safetensors", attn_dx.to_cpu()?),
		("attn_d_qg_weights_f32.safetensors", attn_dw_qg.to_cpu()?),
		("attn_d_kv_weights_f32.safetensors", attn_dw_kv.to_cpu()?),
	];
	let ffn_f = ffn_f.to_cpu()?;
	let ffn_y = ffn_y.to_cpu()?;
	device.synchronize()?;
	let q_kernel_seconds = q_timer.elapsed_seconds()?;
	let gate_kernel_seconds = gate_timer.elapsed_seconds()?;
	let kv_kernel_seconds = kv_timer.elapsed_seconds()?;
	let attn_kernel_seconds = attn_timer.elapsed_seconds()?;
	let attn_y_kernel_seconds = attn_y_timer.elapsed_seconds()?;
	let ffn_f_kernel_seconds = ffn_f_timer.elapsed_seconds()?;
	let ffn_y_kernel_seconds = ffn_y_timer.elapsed_seconds()?;

	q.save_safetensors_file(output_path("q_i8.safetensors"))?;
	gate_logits.save_safetensors_file(output_path("attn_gate_bf16.safetensors"))?;
	kv.save_safetensors_file(output_path("kv_i8.safetensors"))?;
	kv_rrms.save_safetensors_file(output_path("kv_rrms_f32.safetensors"))?;
	attn_out.save_safetensors_file(output_path("attn_out_i8.safetensors"))?;
	replay_a.save_safetensors_file(output_path("attn_replay_i8.safetensors"))?;
	attn_g.save_safetensors_file(output_path("attn_g_bf16.safetensors"))?;
	attn_dqg.save_safetensors_file(output_path("attn_d_qg_bf16.safetensors"))?;
	attn_dkv.save_safetensors_file(output_path("attn_d_kv_bf16.safetensors"))?;
	attn_dt.save_safetensors_file(output_path("attn_d_temperature_f32.safetensors"))?;
	d_sinks.save_safetensors_file(output_path("attn_d_sinks_f32.safetensors"))?;
	attn_m.save_safetensors_file(output_path("attn_m_f32.safetensors"))?;
	attn_y.save_safetensors_file(output_path("attn_y_f8.safetensors"))?;
	attn_da.save_safetensors_file(output_path("attn_d_a_bf16.safetensors"))?;
	attn_dw_y.save_safetensors_file(output_path("attn_d_y_weights_f32.safetensors"))?;
	for (name, tensor) in &input_grads {
		tensor.save_safetensors_file(output_path(name))?;
	}
	ffn_f.save_safetensors_file(output_path("ffn_f_f8.safetensors"))?;
	ffn_y.save_safetensors_file(output_path("ffn_y_f8.safetensors"))?;
	ffn_f_backvec.save_safetensors_file(output_path("ffn_f_backvec_bf16.safetensors"))?;
	ffn_d_f_pregate.save_safetensors_file(output_path("ffn_d_f_pregate_bf16.safetensors"))?;
	ffn_dw_y.save_safetensors_file(output_path("ffn_d_y_weights_f32.safetensors"))?;
	ffn_dw_f.save_safetensors_file(output_path("ffn_d_f_weights_f32.safetensors"))?;
	ffn_dx.save_safetensors_file(output_path("ffn_d_x_bf16.safetensors"))?;

	println!("loaded:");
	println!("\tx: {:?} {:?}, {} bytes", x.shape(), x.dtype(), x.bytes());
	println!(
		"\tattn_q_weights: {:?} {:?}, {} bytes",
		q_weights.shape(),
		q_weights.dtype(),
		q_weights.bytes()
	);
	println!(
		"\tattn_gate_weights: {:?} {:?}, {} bytes",
		gate_weights.shape(),
		gate_weights.dtype(),
		gate_weights.bytes()
	);
	println!(
		"\tattn_kv_weights: {:?} {:?}, {} bytes",
		kv_weights.shape(),
		kv_weights.dtype(),
		kv_weights.bytes()
	);
	println!(
		"\tffn_f_weights: {:?} {:?}, {} bytes",
		ffn_f_weights.shape(),
		ffn_f_weights.dtype(),
		ffn_f_weights.bytes()
	);
	println!(
		"\tffn_y_weights: {:?} {:?}, {} bytes",
		ffn_y_weights.shape(),
		ffn_y_weights.dtype(),
		ffn_y_weights.bytes()
	);
	println!(
		"\tattn_y_weights: {:?} {:?}, {} bytes",
		attn_y_weights.shape(),
		attn_y_weights.dtype(),
		attn_y_weights.bytes()
	);
	println!(
		"\tsinks_k: {:?} {:?}, {} bytes",
		sinks_k.shape(),
		sinks_k.dtype(),
		sinks_k.bytes()
	);
	println!(
		"\tsinks_v: {:?} {:?}, {} bytes",
		sinks_v.shape(),
		sinks_v.dtype(),
		sinks_v.bytes()
	);
	println!(
		"\tattn_temperature: {:?} {:?}, {} bytes",
		attn_temperature.shape(),
		attn_temperature.dtype(),
		attn_temperature.bytes()
	);
	println!("dimensions:");
	println!("\tattention heads: {learned_heads} learned, {positional_heads} positional");
	println!(
		"\tattn_q: n_inputs={n_inputs}, model_dim={model_dim}, q_proj_outputs={q_proj_outputs}"
	);
	println!("\tattn_gate: n_inputs={n_inputs}, model_dim={model_dim}, heads={N_HEADS}");
	println!(
		"\tattn_kv: n_inputs={n_inputs}, model_dim={model_dim}, kv_proj_outputs={kv_proj_outputs}"
	);
	println!(
		"\tffn_f: n_inputs={n_inputs}, model_dim={model_dim}, ffn_f_proj_outputs={ffn_f_proj_outputs}"
	);
	println!(
		"\tffn_y: n_inputs={n_inputs}, f_width={F_WIDTH}, model_dim={model_dim}"
	);
	println!(
		"\tattn_y: n_inputs={n_inputs}, attn_width={ATTN_WIDTH}, model_dim={model_dim}"
	);
	println!("generated:");
	println!("\tQ GEMM kernel files in {}", attn_q_kernel.dir_path.display());
	println!("\tGate GEMM kernel files in {}", attn_gate_kernel.dir_path.display());
	println!("\tKV GEMM kernel files in {}", attn_kv_kernel.dir_path.display());
	println!("\tFFN F GEMM kernel files in {}", ffn_f_kernel.dir_path.display());
	println!("\tFFN Y GEMM kernel files in {}", ffn_y_kernel.dir_path.display());
	println!("\tATTN Y GEMM kernel files in {}", attn_y_kernel.dir_path.display());
	println!("\tattention kernel files in {}", attn_kernel.dir_path.display());
	println!("\tAttention dA kernel files in {}", attn_da_kernel.dir_path.display());
	println!("\tAttention dW_y kernel files in {}", attn_dw_y_kernel.dir_path.display());
	println!("\tFFN dW_y kernel files in {}", ffn_dw_y_kernel.dir_path.display());
	println!("\tFFN dF kernel files in {}", ffn_df_kernel.dir_path.display());
	println!("\tFFN dW_f kernel files in {}", ffn_dw_f_kernel.dir_path.display());
	println!("\tFFN dX kernel files in {}", ffn_dx_kernel.dir_path.display());
	println!("launched:");
	let q_kernel_ms = q_kernel_seconds * 1000.0;
	let q_kernel_tflops = attn_q_kernel.n_ops(&x, &q_weights) / q_kernel_seconds / 1.0e12;
	println!("\tattn_q_fwd in {q_kernel_ms:.4} ms, {q_kernel_tflops:.3} TFLOPS");
	let gate_kernel_ms = gate_kernel_seconds * 1000.0;
	let gate_kernel_tflops = attn_gate_kernel.n_ops(&x, &gate_weights) / gate_kernel_seconds / 1.0e12;
	println!("\tattn_gate_fwd in {gate_kernel_ms:.4} ms, {gate_kernel_tflops:.3} TFLOPS");
	let kv_kernel_ms = kv_kernel_seconds * 1000.0;
	let kv_kernel_tflops = attn_kv_kernel.n_ops(&x, &kv_weights) / kv_kernel_seconds / 1.0e12;
	println!("\tattn_kv_fwd in {kv_kernel_ms:.4} ms, {kv_kernel_tflops:.3} TFLOPS");
	let attn_kernel_ms = attn_kernel_seconds * 1000.0;
	let attn_kernel_tflops = attn_kernel.n_ops(n_inputs, WINDOW_SIZE) / attn_kernel_seconds / 1.0e12;
	println!("\tattn_fwd_i8 in {attn_kernel_ms:.4} ms, {attn_kernel_tflops:.3} TFLOPS");
	let attn_y_kernel_ms = attn_y_kernel_seconds * 1000.0;
	let attn_y_kernel_tflops = attn_y_kernel.n_ops(&attn_out, &attn_y_weights) / attn_y_kernel_seconds / 1.0e12;
	println!("\tattn_y_fwd in {attn_y_kernel_ms:.4} ms, {attn_y_kernel_tflops:.3} TFLOPS");
	let ffn_f_kernel_ms = ffn_f_kernel_seconds * 1000.0;
	let ffn_f_kernel_tflops = ffn_f_kernel.n_ops(&x, &ffn_f_weights) / ffn_f_kernel_seconds / 1.0e12;
	println!("\tffn_f_fwd in {ffn_f_kernel_ms:.4} ms, {ffn_f_kernel_tflops:.3} TFLOPS");
	let ffn_y_kernel_ms = ffn_y_kernel_seconds * 1000.0;
	let ffn_y_kernel_tflops = ffn_y_kernel.n_ops(&ffn_f, &ffn_y_weights) / ffn_y_kernel_seconds / 1.0e12;
	println!("\tffn_y_fwd_f8 in {ffn_y_kernel_ms:.4} ms, {ffn_y_kernel_tflops:.3} TFLOPS");
	let seconds = attn_da_timer.elapsed_seconds()?;
	println!("\tattn_d_a in {:.4} ms, {:.3} TFLOPS", seconds * 1000.0, attn_da_ops / seconds / 1e12);
	let seconds = replay_timer.elapsed_seconds()?;
	println!("\tattn_replay in {:.4} ms, {:.3} TFLOPS", seconds * 1000.0,
		attn_kernel.n_ops(n_inputs, WINDOW_SIZE) / seconds / 1e12);
	let seconds = dq_timer.elapsed_seconds()?;
	println!("\tattn_d_q + d_temperature + d_sinks in {:.4} ms, {:.3} TOP/s", seconds * 1000.0,
		1.5 * attn_kernel.n_ops(n_inputs, WINDOW_SIZE) / seconds / 1e12);
	let seconds = dkv_timer.elapsed_seconds()?;
	// Four matrix products for each visible real-token pair. Sinks have separate parameters.
	let span = if WINDOW_SIZE == 0 { n_inputs - 1 } else { WINDOW_SIZE.min(n_inputs - 1) };
	let pairs = span * (2*n_inputs - span - 1) / 2;
	let ops = 8.0 * pairs as f64 * q_proj_outputs as f64;
	println!("\tattn_d_kv in {:.4} ms, {:.3} TOP/s", seconds * 1000.0, ops / seconds / 1e12);
	let seconds = attn_dw_y_timer.elapsed_seconds()?;
	println!("\tattn_d_y_weights in {:.4} ms, {:.3} TFLOPS", seconds * 1000.0, attn_dw_y_ops / seconds / 1e12);
	for (name, (timer, ops)) in [
		(&projections.dx_qg.name, dx_qg_time), (&projections.dx_kv.name, dx_kv_time),
		(&projections.dw_qg.name, dw_qg_time), (&projections.dw_kv.name, dw_kv_time),
	] {
		let seconds = timer.elapsed_seconds()?;
		println!("\t{name} in {:.4} ms, {:.3} TFLOPS", seconds * 1000.0, ops / seconds / 1e12);
	}
	let seconds = ffn_dw_y_timer.elapsed_seconds()?;
	println!("\tffn_d_y_weights in {:.4} ms, {:.3} TFLOPS", seconds * 1000.0, ffn_dw_y_ops / seconds / 1e12);
	let seconds = ffn_df_timer.elapsed_seconds()?;
	println!("\tffn_d_f in {:.4} ms, {:.3} TFLOPS", seconds * 1000.0, ffn_df_ops / seconds / 1e12);
	let seconds = ffn_dw_f_timer.elapsed_seconds()?;
	println!("\tffn_d_f_weights in {:.4} ms, {:.3} TFLOPS", seconds * 1000.0, ffn_dw_f_ops / seconds / 1e12);
	let seconds = ffn_dx_timer.elapsed_seconds()?;
	println!("\tffn_d_x in {:.4} ms, {:.3} TFLOPS", seconds * 1000.0, ffn_dx_ops / seconds / 1e12);
	println!("stored:");
	println!("\t{}", output_path("attn_d_a_bf16.safetensors").display());
	println!("\t{}", output_path("attn_replay_i8.safetensors").display());
	println!("\t{}", output_path("attn_g_bf16.safetensors").display());
	println!("\t{}", output_path("attn_d_qg_bf16.safetensors").display());
	println!("\t{}", output_path("attn_d_kv_bf16.safetensors").display());
	println!("\t{}", output_path("attn_d_temperature_f32.safetensors").display());
	println!("\t{}", output_path("attn_d_sinks_f32.safetensors").display());
	println!("\t{}", output_path("attn_d_y_weights_f32.safetensors").display());
	for (name, _) in &input_grads {
		println!("\t{}", output_path(name).display());
	}
	println!("\t{}", output_path("ffn_d_f_weights_f32.safetensors").display());
	println!("\t{}", output_path("ffn_d_x_bf16.safetensors").display());
	println!("\t{}", output_path("ffn_f_backvec_bf16.safetensors").display());
	println!("\t{}", output_path("ffn_d_f_pregate_bf16.safetensors").display());
	println!("\t{}", output_path("ffn_d_y_weights_f32.safetensors").display());
	println!("\t{}", output_path("q_i8.safetensors").display());
	println!("\t{}", output_path("attn_gate_bf16.safetensors").display());
	println!("\t{}", output_path("kv_i8.safetensors").display());
	println!("\t{}", output_path("kv_rrms_f32.safetensors").display());
	println!("\t{}", output_path("attn_out_i8.safetensors").display());
	println!("\t{}", output_path("attn_m_f32.safetensors").display());
	println!("\t{}", output_path("attn_y_f8.safetensors").display());
	println!("\t{}", output_path("ffn_f_f8.safetensors").display());
	println!("\t{}", output_path("ffn_y_f8.safetensors").display());

	Ok(())
}

fn create_i8_projection_kernel(
	device: Rc<CudaDevice>,
	name: &str,
	input_width: usize,
	output_width: usize,
	input_scale: f64,
	output_dtype: DType,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<gemm::ScaleEpilogue>, Box<dyn std::error::Error>> {
	let Some(output_width) = NonZeroUsize::new(output_width) else {
		return Err(invalid_data("expected non-zero projection output count".to_owned()).into());
	};

	let gemm_config = gemm::GemmConfig {
		a: gemm::GemmInputConfig {
			dtype: DType::Int8,
			cols: input_width,
			rows: None,
			trans: false,
		},
		b: gemm::GemmInputConfig {
			dtype: DType::Int8,
			cols: input_width,
			rows: Some(output_width),
			trans: true,
		},
		c_dtype: output_dtype,
	};
	let scale_config = gemm::ScaleConfig {
		inp_scale: gemm::Scale {
			value: f64::inv_sqrt(input_width as f64) / (input_scale * FIXED_I8_SCALE),
			description: format!("inv_sqrt({input_width}) / ({input_scale} * FIXED_I8_SCALE)").into(),
		},
		out_scale: if output_dtype == DType::Int8 {
			gemm::Scale { value: FIXED_I8_SCALE, description: "FIXED_I8_SCALE".into() }
		} else {
			gemm::Scale { value: 1.0, description: output_dtype.to_string().into() }
		},
	};

	match gemm::GemmKernel::<gemm::ScaleEpilogue>::new(
		device,
		name,
		&gemm_config,
		&scale_config,
		diagnostics,
	) {
		Ok(kernel) => Ok(kernel),
		Err(_) => Err(other_error(format!(
			"failed to generate {name} kernel; {} error(s)",
			diagnostics.err_count
		)).into()),
	}
}

fn create_attn_kv_kernel(
	device: Rc<CudaDevice>,
	model_dim: usize,
	kv_proj_outputs: usize,
	learned_heads: usize,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<gemm::RMSNormEpilogue>, Box<dyn std::error::Error>> {
	let Some(kv_proj_outputs) = NonZeroUsize::new(kv_proj_outputs) else {
		return Err(invalid_data("expected non-zero kv projection output count".to_owned()).into());
	};

	let gemm_config = gemm::GemmConfig {
		a: gemm::GemmInputConfig {
			dtype: DType::Int8,
			cols: model_dim,
			rows: None,
			trans: false,
		},
		b: gemm::GemmInputConfig {
			dtype: DType::Int8,
			cols: model_dim,
			rows: Some(kv_proj_outputs),
			trans: true,
		},
		c_dtype: DType::Int8,
	};
	let rms_norm_config = gemm::RMSNormConfig {
		eps: L2_NORM_EPS,
		head_dim: HEAD_DIM,
		sep_dim: HEAD_DIM,
		n_heads: learned_heads,
		inp_scale: gemm::Scale {
			value: f64::inv_sqrt(model_dim as f64) / (FIXED_I8_SCALE * FIXED_I8_SCALE),
			description: format!("inv_sqrt({model_dim}) / FIXED_I8_SCALE**2").into(),
		},
		head_out_scale: gemm::Scale {
			value: K_I8_SCALE,
			description: "K_I8_SCALE".into(),
		},
		suffix_out_scale: gemm::Scale {
			value: ATTN_OUT_I8_SCALE,
			description: "ATTN_OUT_I8_SCALE".into(),
		},
		sep_out_scale: gemm::Scale {
			value: FIXED_I8_SCALE,
			description: "FIXED_I8_SCALE".into(),
		},
	};

	match gemm::GemmKernel::<gemm::RMSNormEpilogue>::new(
		device,
		"attn_kv_fwd",
		&gemm_config,
		&rms_norm_config,
		diagnostics,
	) {
		Ok(kernel) => Ok(kernel),
		Err(_) => Err(other_error(format!(
			"failed to generate attn_kv_fwd kernel; {} error(s)",
			diagnostics.err_count
		)).into()),
	}
}

fn create_attn_kernel(
	device: Rc<CudaDevice>,
	q_stride: usize,
	kv_stride: usize,
	learned_heads: usize,
	diagnostics: &mut Diagnostics,
) -> Result<attn::AttnKernel, Box<dyn std::error::Error>> {
	let config = attn::AttnKernelConfig {
		dtype: DType::Int8,
		n_heads: N_HEADS,
		learned_heads,
		head_dim: HEAD_DIM,
		q_stride,
		kv_stride,
		o_stride: ATTN_WIDTH,
		qk_scale: FIXED_I8_SCALE * K_I8_SCALE,
		out_scale: ATTN_OUT_I8_SCALE,
		rms_eps: L2_NORM_EPS,
	};

	match attn::AttnKernel::new(
		device,
		"attn_fwd_i8",
		config,
		diagnostics,
	) {
		Ok(kernel) => Ok(kernel),
		Err(_) => Err(other_error(format!(
			"failed to generate attn_fwd_i8 kernel; {} error(s)",
			diagnostics.err_count
		)).into()),
	}
}

fn create_ffn_f_kernel(
	device: Rc<CudaDevice>,
	model_dim: usize,
	ffn_f_proj_outputs: usize,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<gemm::GeGluEpilogue>, Box<dyn std::error::Error>> {
	let Some(ffn_f_proj_outputs) = NonZeroUsize::new(ffn_f_proj_outputs) else {
		return Err(invalid_data("expected non-zero FFN F projection output count".to_owned()).into());
	};

	let gemm_config = gemm::GemmConfig {
		a: gemm::GemmInputConfig {
			dtype: DType::Int8,
			cols: model_dim,
			rows: None,
			trans: false,
		},
		b: gemm::GemmInputConfig {
			dtype: DType::Int8,
			cols: model_dim,
			rows: Some(ffn_f_proj_outputs),
			trans: true,
		},
		c_dtype: DType::E4m3,
	};
	let geglu_config = gemm::GeGluConfig {
		inp_scale: gemm::Scale {
			value: f64::inv_sqrt(model_dim as f64) / (FIXED_I8_SCALE * FIXED_I8_SCALE),
			description: format!("inv_sqrt({model_dim}) / FIXED_I8_SCALE**2").into(),
		},
		out_scale: gemm::Scale {
			value: 1.0,
			description: "1.0".into(),
		},
	};

	match gemm::GemmKernel::<gemm::GeGluEpilogue>::new(
		device,
		"ffn_f_fwd",
		&gemm_config,
		&geglu_config,
		diagnostics,
	) {
		Ok(kernel) => Ok(kernel),
		Err(_) => Err(other_error(format!(
			"failed to generate ffn_f_fwd kernel; {} error(s)",
			diagnostics.err_count
		)).into()),
	}
}

fn ffn_y_scale(f_width: usize) -> f64 {
	let gelu_var_fix_2 = 1.0 / ((1.0 / 3.0) + (0.5 / std::f64::consts::PI) * (1.0 / f64::sqrt(3.0)));
	f64::sqrt(gelu_var_fix_2 / f_width as f64)
}

// dW = dY^T @ activation. Both writers consume the same scaled FP32 accumulator.
fn create_weight_grad_kernel<E: gemm::GemmEpilogue<Config = gemm::ScaleConfig>>(
	device: Rc<CudaDevice>,
	name: &str,
	proj_outputs: usize,
	proj_inputs: usize,
	(gradient, activation): (DType, DType),
	scale: gemm::ScaleConfig,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<E>, Box<dyn std::error::Error>> {
	let config = gemm::GemmConfig {
		a: gemm::GemmInputConfig { dtype: gradient, cols: proj_outputs, rows: None, trans: true },
		b: gemm::GemmInputConfig { dtype: activation, cols: proj_inputs, rows: None, trans: false },
		c_dtype: if E::LION { DType::Int8 } else { DType::F32 },
	};
	let name = if E::LION { format!("{name}_lion") } else { name.to_owned() };
	gemm::GemmKernel::new(device, &name, &config, &scale, diagnostics)
		.map_err(|_| other_error(format!("failed to generate {name}")).into())
}

fn create_ffn_dw_y_kernel<E: gemm::GemmEpilogue<Config = gemm::ScaleConfig>>(
	device: Rc<CudaDevice>,
	proj_outputs: usize,
	f_width: usize,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<E>, Box<dyn std::error::Error>> {
	// Differentiate with respect to the decoded weights. dY is BF16 and F is E4M3.
	let scale = gemm::ScaleConfig {
		inp_scale: gemm::Scale {
			value: ffn_y_scale(f_width),
			description: format!("sqrt(GELU_VAR_FIX_2 / {f_width})").into(),
		},
		out_scale: gemm::Scale { value: 1.0, description: "1.0".into() },
	};
	create_weight_grad_kernel(device, "ffn_d_y_weights", proj_outputs, f_width, (DType::Bf16, DType::E4m3), scale, diagnostics)
}

// The input gradient is dOutput @ W.
fn input_grad_config(proj_outputs: usize, proj_inputs: usize, gradient: DType) -> gemm::GemmConfig {
	gemm::GemmConfig {
		a: gemm::GemmInputConfig { dtype: gradient, cols: proj_outputs, rows: None, trans: false },
		b: gemm::GemmInputConfig {
			dtype: DType::Int8, cols: proj_inputs, rows: NonZeroUsize::new(proj_outputs), trans: false,
		},
		c_dtype: gradient,
	}
}

// Attention backward decodes one INT8 operand, A (×16) for dW or W_y (×8) for dA.
fn attn_y_grad_scale(code_scale: f64) -> gemm::ScaleConfig {
	gemm::ScaleConfig {
		inp_scale: gemm::Scale {
			value: f64::inv_sqrt(ATTN_WIDTH as f64) / code_scale,
			description: format!("inv_sqrt({ATTN_WIDTH}) / {code_scale}").into(),
		},
		out_scale: gemm::Scale { value: 1.0, description: "1.0".into() },
	}
}

fn create_attn_dw_y_kernel<E: gemm::GemmEpilogue<Config = gemm::ScaleConfig>>(
	device: Rc<CudaDevice>, model_dim: usize, diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<E>, Box<dyn std::error::Error>> {
	create_weight_grad_kernel(
		device, "attn_d_y_weights", model_dim, ATTN_WIDTH, (DType::Bf16, DType::Int8),
		attn_y_grad_scale(ATTN_OUT_I8_SCALE), diagnostics,
	)
}

fn create_attn_da_kernel(
	device: Rc<CudaDevice>, model_dim: usize, diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<gemm::ScaleEpilogue>, Box<dyn std::error::Error>> {
	let config = input_grad_config(model_dim, ATTN_WIDTH, DType::Bf16);
	let scale = attn_y_grad_scale(FIXED_I8_SCALE);
	gemm::GemmKernel::new(device, "attn_d_a", &config, &scale, diagnostics)
		.map_err(|_| other_error("failed to generate attn_d_a".to_owned()).into())
}

fn create_ffn_df_kernel(
	device: Rc<CudaDevice>,
	proj_outputs: usize,
	f_width: usize,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<gemm::GeGluEpilogue>, Box<dyn std::error::Error>> {
	let config = input_grad_config(proj_outputs, f_width, DType::Bf16);
	let scale = gemm::GeGluConfig {
		inp_scale: gemm::Scale {
			value: ffn_y_scale(f_width) / FIXED_I8_SCALE,
			description: format!("sqrt(GELU_VAR_FIX_2 / {f_width}) / FIXED_I8_SCALE").into(),
		},
		out_scale: gemm::Scale { value: 1.0, description: "1.0".into() },
	};
	gemm::GemmKernel::new(device, "ffn_d_f", &config, &scale, diagnostics)
		.map_err(|_| other_error("failed to generate ffn_d_f".to_owned()).into())
}

fn create_input_dw_kernel<E: gemm::GemmEpilogue<Config = gemm::ScaleConfig>>(
	device: Rc<CudaDevice>,
	name: &str,
	proj_outputs: usize,
	model_dim: usize,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<E>, Box<dyn std::error::Error>> {
	create_weight_grad_kernel(
		device, name, proj_outputs, model_dim, (DType::Bf16, DType::Int8),
		input_projection_grad_scale(model_dim), diagnostics,
	)
}

fn create_input_dx_kernel<const ADD: bool>(
	device: Rc<CudaDevice>,
	name: &str,
	proj_outputs: usize,
	model_dim: usize,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<gemm::ScaleEpilogue<ADD>>, Box<dyn std::error::Error>> {
	let config = input_grad_config(proj_outputs, model_dim, DType::Bf16);
	let scale = input_projection_grad_scale(model_dim);
	gemm::GemmKernel::new(device, name, &config, &scale, diagnostics)
		.map_err(|_| other_error(format!("failed to generate {name}")).into())
}

// Q, gate, KV and FFN input projections decode one INT8 operand (X or W).
fn input_projection_grad_scale(model_dim: usize) -> gemm::ScaleConfig {
	gemm::ScaleConfig {
		inp_scale: gemm::Scale {
			value: f64::inv_sqrt(model_dim as f64) / FIXED_I8_SCALE,
			description: format!("inv_sqrt({model_dim}) / FIXED_I8_SCALE").into(),
		},
		out_scale: gemm::Scale { value: 1.0, description: "1.0".into() },
	}
}

fn create_ffn_y_kernel(
	device: Rc<CudaDevice>,
	model_dim: usize,
	f_width: usize,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<gemm::ScaleEpilogue>, Box<dyn std::error::Error>> {
	let Some(y_proj_outputs) = NonZeroUsize::new(model_dim) else {
		return Err(invalid_data("expected non-zero FFN Y projection output count".to_owned()).into());
	};

	let gemm_config = gemm::GemmConfig {
		a: gemm::GemmInputConfig {
			dtype: DType::E4m3,
			cols: f_width,
			rows: None,
			trans: false,
		},
		b: gemm::GemmInputConfig {
			dtype: DType::Int8,
			cols: f_width,
			rows: Some(y_proj_outputs),
			trans: true,
		},
		c_dtype: DType::E4m3,
	};
	let scale_config = gemm::ScaleConfig {
		inp_scale: gemm::Scale {
			value: ffn_y_scale(f_width) / FIXED_I8_SCALE,
			description: format!("sqrt(GELU_VAR_FIX_2 / {f_width}) / {FIXED_I8_SCALE}").into(),
		},
		out_scale: gemm::Scale {
			value: 1.0,
			description: "E4M3".into(),
		},
	};

	match gemm::GemmKernel::<gemm::ScaleEpilogue>::new(
		device,
		"ffn_y_fwd_f8",
		&gemm_config,
		&scale_config,
		diagnostics,
	) {
		Ok(kernel) => Ok(kernel),
		Err(_) => Err(other_error(format!(
			"failed to generate ffn_y_fwd_f8 kernel; {} error(s)",
			diagnostics.err_count
		)).into()),
	}
}

fn tensor_path(file_name: &str) -> PathBuf {
	Path::new("tmp").join("block_torch").join(file_name)
}

fn output_path(file_name: &str) -> PathBuf {
	Path::new("tmp").join("block_rust").join(file_name)
}

fn print_diagnostics(diagnostics: &Diagnostics) {
	for diagnostic in &diagnostics.list {
		if diagnostic.is_error {
			eprintln!("kernel error: {}", diagnostic.message);
		} else {
			println!("kernel warning: {}", diagnostic.message);
		}
	}
}

fn validate_attn_q_inputs(
	x: &Tensor,
	q_weights: &Tensor,
) -> Result<(usize, usize, usize), Box<dyn std::error::Error>> {
	if x.dtype() != DType::Int8 {
		return Err(invalid_data(format!("expected x dtype i8, got {}", x.dtype())).into());
	}
	if q_weights.dtype() != DType::Int8 {
		return Err(invalid_data(format!(
			"expected attn_q_weights dtype i8, got {}",
			q_weights.dtype()
		))
		.into());
	}
	if x.shape().len() != 2 {
		return Err(
			invalid_data(format!("expected x to be rank 2, got shape {:?}", x.shape())).into()
		);
	}
	if q_weights.shape().len() != 2 {
		return Err(invalid_data(format!(
			"expected attn_q_weights to be rank 2, got shape {:?}",
			q_weights.shape()
		))
		.into());
	}

	let n_inputs = x.shape()[0];
	let model_dim = x.shape()[1];
	let q_proj_outputs = q_weights.shape()[0];
	let weights_cols = q_weights.shape()[1];
	if n_inputs == 0 || model_dim == 0 || q_proj_outputs == 0 {
		return Err(invalid_data(format!(
			"expected non-empty attn_q tensors, got x={:?}, attn_q_weights={:?}",
			x.shape(),
			q_weights.shape()
		)).into());
	}
	if weights_cols != model_dim {
		return Err(invalid_data(format!(
			"expected attn_q_weights second dimension to match x model dim; got {weights_cols} vs {model_dim}"
		)).into());
	}
	if n_inputs % 64 != 0 {
		return Err(invalid_data(format!(
			"expected x rows to be a multiple of 64 for this kernel, got {n_inputs}"
		)).into());
	}
	if q_proj_outputs > ATTN_WIDTH || q_proj_outputs % 128 != 0 {
		return Err(invalid_data(format!(
			"expected attn_q output columns to be a multiple of 128 up to {ATTN_WIDTH}, got {q_proj_outputs}"
		)).into());
	}

	Ok((n_inputs, model_dim, q_proj_outputs))
}

fn validate_attn_kv_inputs(
	x: &Tensor,
	kv_weights: &Tensor,
	model_dim: usize,
	q_width: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
	if kv_weights.dtype() != DType::Int8 {
		return Err(invalid_data(format!(
			"expected attn_kv_weights dtype i8, got {}",
			kv_weights.dtype()
		)).into());
	}
	if x.shape().len() != 2 {
		return Err(
			invalid_data(format!("expected x to be rank 2, got shape {:?}", x.shape())).into()
		);
	}

	let shape = kv_weights.shape();
	let (kv_proj_outputs, weights_cols) = match shape {
		&[rows, cols] => (rows, cols),
		&[heads, parts, head_dim, cols] => {
			if heads != N_HEADS || parts != 2 || head_dim != HEAD_DIM {
				return Err(invalid_data(format!(
					"expected attn_kv_weights shape [{N_HEADS}, 2, {HEAD_DIM}, {model_dim}], got {shape:?}"
				)).into());
			}
			(heads * parts * head_dim, cols)
		},
		_ => {
			return Err(invalid_data(format!(
				"expected attn_kv_weights to be rank 2 or 4, got shape {shape:?}"
			)).into());
		},
	};
	if weights_cols != model_dim {
		return Err(invalid_data(format!(
			"expected attn_kv_weights final dimension to match x model dim; got {weights_cols} vs {model_dim}"
		)).into());
	}

	let expected_outputs = ATTN_WIDTH + q_width;
	if kv_proj_outputs != expected_outputs {
		return Err(invalid_data(format!(
			"expected attn_kv_weights to contain {expected_outputs} output rows, got {kv_proj_outputs}"
		)).into());
	}
	if kv_proj_outputs % 128 != 0 {
		return Err(invalid_data(format!(
			"expected attn_kv output columns to be a multiple of 128 for this kernel, got {kv_proj_outputs}"
		)).into());
	}
	Ok(kv_proj_outputs)
}

fn validate_y_weights(
	branch: &str,
	weights: &Tensor,
	model_dim: usize,
	width: usize,
) -> Result<(), Box<dyn std::error::Error>> {
	if weights.dtype() != DType::Int8 || weights.shape() != [model_dim, width] {
		return Err(invalid_data(format!(
			"expected {branch}_y_weights INT8 [{model_dim}, {width}], got {} {:?}. Regenerate with python new_block.py --create-inputs",
			weights.dtype(), weights.shape()
		)).into());
	}
	if model_dim % 128 != 0 {
		return Err(invalid_data(format!("expected {branch}_y output width divisible by 128, got {model_dim}")).into());
	}
	Ok(())
}

fn validate_ffn_f_inputs(
	x: &Tensor,
	ffn_f_weights: &Tensor,
	model_dim: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
	if ffn_f_weights.dtype() != DType::Int8 {
		return Err(invalid_data(format!(
			"expected ffn_f_weights dtype i8, got {}",
			ffn_f_weights.dtype()
		)).into());
	}
	if x.shape().len() != 2 {
		return Err(
			invalid_data(format!("expected x to be rank 2, got shape {:?}", x.shape())).into()
		);
	}
	if ffn_f_weights.shape().len() != 2 {
		return Err(invalid_data(format!(
			"expected ffn_f_weights to be rank 2, got shape {:?}",
			ffn_f_weights.shape()
		)).into());
	}

	let ffn_f_proj_outputs = ffn_f_weights.shape()[0];
	let weights_cols = ffn_f_weights.shape()[1];
	if weights_cols != model_dim {
		return Err(invalid_data(format!(
			"expected ffn_f_weights second dimension to match x model dim; got {weights_cols} vs {model_dim}"
		)).into());
	}

	let expected_outputs = 2 * F_WIDTH;
	if ffn_f_proj_outputs != expected_outputs {
		return Err(invalid_data(format!(
			"expected ffn_f_weights first dimension to be {expected_outputs}, got {ffn_f_proj_outputs}"
		)).into());
	}
	if ffn_f_proj_outputs % 128 != 0 {
		return Err(invalid_data(format!(
			"expected ffn_f raw output columns to be a multiple of 128 for this kernel, got {ffn_f_proj_outputs}"
		)).into());
	}
	Ok(ffn_f_proj_outputs)
}

fn invalid_data(message: String) -> Error {
	Error::new(ErrorKind::InvalidData, message)
}

fn other_error(message: String) -> Error {
	Error::new(ErrorKind::Other, message)
}

#[test]
#[ignore = "requires CUDA, nvcc and new_block.py --create-inputs"]
fn history_only_forward() -> Result<(), Box<dyn std::error::Error>> {
	let device = CudaDevice::new(0)?;
	let load = |name| Tensor::from_safetensors_file(tensor_path(name), device.clone());
	let x = load("x_i8.safetensors")?;
	let q = load("q_i8.safetensors")?;
	let gate_logits = load("attn_gate_bf16.safetensors")?;
	let sk = load("sinks_k_i8.safetensors")?;
	let sv = load("sinks_v_i8.safetensors")?;
	let temp = load("attn_temperature_f32.safetensors")?;
	let wk = load("attn_kv_weights_i8.safetensors")?;
	let wf = load("ffn_f_weights_i8.safetensors")?;
	let (n, d) = (x.shape()[0], x.shape()[1]);
	let heads = sk.elems() / HEAD_DIM;
	let width = heads * HEAD_DIM;
	let q = q.reshape(&[n, width])?;
	let kv_width = width + ATTN_WIDTH;
	let wk = wk.reshape(&[kv_width, d])?;
	let mut diag = Diagnostics::new();
	let kv_kernel = create_attn_kv_kernel(device.clone(), d, kv_width, heads, &mut diag)?;
	let attn = create_attn_kernel(device.clone(), width, kv_width, heads, &mut diag)?;
	let ffn = create_ffn_f_kernel(device.clone(), d, 2 * F_WIDTH, &mut diag)?;
	let df = create_ffn_df_kernel(device.clone(), d, F_WIDTH, &mut diag)?;

	let run = |save: bool, use_graph: bool| -> Result<_, Box<dyn std::error::Error>> {
		let alloc = |shape: [usize; 2], dtype| Tensor::new_empty(&shape, dtype, device.clone());
		let kv = alloc([n, kv_width], DType::Int8)?;
		let a = alloc([n, ATTN_WIDTH], DType::Int8)?;
		let f = alloc([n, F_WIDTH], DType::E4m3)?;
		let rrms = save.then(|| alloc([n, N_HEADS], DType::F32)).transpose()?;
		let saved_m = save.then(|| alloc([heads, n], DType::F32)).transpose()?;
		let factors = save.then(|| alloc([n, 2 * F_WIDTH], DType::Bf16)).transpose()?;
		let kv_args = gemm::GemmArgs {
			a: &x, b: &wk, c: &kv, extra: gemm::RMSNormExtraArgs { rrms: rrms.as_ref() },
		};
		let attn_args = attn::AttnKernelArgs {
			q: &q, gate_logits: &gate_logits, kv: &kv, sink_k: &sk, sink_v: &sv, attn_temperature: &temp,
			out: &a, saved_m: saved_m.as_ref(), window_size: WINDOW_SIZE,
		};
		let ffn_args = gemm::GemmArgs {
			a: &x, b: &wf, c: &f, extra: gemm::GeGluExtraArgs { backvec: factors.as_ref() },
		};
		if use_graph {
			let mut graph = x17ai::device::cuda::graph::CudaGraph::new(&device)?;
			let kv_done = graph.add_kernel(&kv_kernel, kv_args, &[])?;
			graph.add_kernel(&attn, attn_args, &[kv_done])?;
			graph.add_kernel(&ffn, ffn_args, &[])?;
			graph.instantiate()?.launch()?;
		} else {
			kv_kernel.launch(kv_args)?;
			attn.launch(attn_args)?;
			ffn.launch(ffn_args)?;
		}
		if let Some(cache) = factors {
			let dy = load("d_y_bf16.safetensors")?;
			let wy = load("ffn_y_weights_i8.safetensors")?;
			let dz = alloc([n, 2 * F_WIDTH], DType::Bf16)?;
			for out in [&dz, &cache] {
				df.launch(gemm::GemmArgs {
					a: &dy, b: &wy, c: out,
					extra: gemm::GeGluExtraArgs { backvec: Some(&cache) },
				})?;
			}
			let separate = dz.to_cpu()?;
			let in_place = cache.to_cpu()?;
			device.synchronize()?;
			assert!(bytes(&separate) == bytes(&in_place), "in-place GeGLU dZ differs from separate output");
		}
		let outputs = [kv.to_cpu()?, a.to_cpu()?, f.to_cpu()?];
		device.synchronize()?;
		Ok(outputs)
	};

	fn bytes(cpu: &Tensor) -> &[u8] {
		assert!(cpu.is_on_cpu());
		// SAFETY: The CPU copy owns the contiguous bytes for the lifetime of the borrow.
		unsafe { std::slice::from_raw_parts(cpu.device_ptr().as_ptr::<u8>(), cpu.bytes()) }
	}
	let initial = run(false, false)?;
	let replay = run(true, false)?;
	let graph = run(false, true)?;
	for (i, name) in ["KV", "attention", "GeGLU"].iter().enumerate() {
		assert!(bytes(&initial[i]) == bytes(&replay[i]), "{name} changed during replay");
		assert!(bytes(&initial[i]) == bytes(&graph[i]), "{name} changed in the graph");
	}
	Ok(())
}
