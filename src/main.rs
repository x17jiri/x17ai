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

use x17ai::device::cuda::{CudaDevice, CudaTimer, attn, gemm};
use x17ai::device::cuda::residual::ResidualBackwardKernel;
use x17ai::dtype::DType;
use x17ai::tensor::Tensor;
use x17ai::Diagnostics;
use x17ai::util::InvSqrt;

const HEAD_DIM: usize = 32;
const N_HEADS: usize = 64;
const ATTN_WIDTH: usize = N_HEADS * HEAD_DIM;
const F_WIDTH: usize = 2048;
const FIXED_I8_SCALE: f64 = 8.0;
const K_I8_SCALE: f64 = 16.0;
const V_SCALE_FIX: f64 = 1.5;
const WINDOW_SIZE: usize = 0;
const L2_NORM_EPS: f64 = 1.0 / (1024.0 * 1024.0 * 1024.0 * 1024.0 * 1024.0 * 1024.0 * 1024.0);

fn main() -> Result<(), Box<dyn std::error::Error>> {
	let device = CudaDevice::new(0)?;

	let x = Tensor::from_safetensors_file(tensor_path("x_i8.safetensors"), device.clone())?;
	let q_weights = Tensor::from_safetensors_file(
		tensor_path("attn_q_weights_i8.safetensors"),
		device.clone(),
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
	let ffn_y_proj_outputs = validate_ffn_y_inputs(&ffn_y_weights, model_dim, F_WIDTH)?;
	let attn_y_proj_outputs = validate_attn_y_inputs(&attn_y_weights, model_dim, ATTN_WIDTH)?;
	let kv_weights = kv_weights.reshape(&[kv_proj_outputs, model_dim])?;

	let q = Tensor::new_empty(&[n_inputs, q_proj_outputs], DType::Int8, device.clone())?;
	let kv = Tensor::new_empty(&[n_inputs, kv_proj_outputs], DType::Int8, device.clone())?;
	let k_rrms = Tensor::new_empty(&[n_inputs, learned_heads], DType::F32, device.clone())?;
	let attn_out = Tensor::new_empty(&[n_inputs, ATTN_WIDTH], DType::Int8, device.clone())?;
	let attn_l = Tensor::new_empty(&[learned_heads, n_inputs], DType::F32, device.clone())?;
	let attn_y = Tensor::new_empty(&[n_inputs, model_dim], DType::E4m3, device.clone())?;
	let attn_y_backvec = Tensor::new_empty(&[n_inputs, attn_y_proj_outputs], DType::E4m3, device.clone())?;
	let ffn_f = Tensor::new_empty(&[n_inputs, F_WIDTH], DType::E4m3, device.clone())?;
	let ffn_f_backvec = Tensor::new_empty(&[n_inputs, ffn_f_proj_outputs], DType::E4m3, device.clone())?;
	let ffn_d_f_pregate = Tensor::new_empty(ffn_f_backvec.shape(), DType::E4m3, device.clone())?;
	let ffn_y = Tensor::new_empty(&[n_inputs, model_dim], DType::E4m3, device.clone())?;
	let ffn_y_backvec = Tensor::new_empty(&[n_inputs, ffn_y_proj_outputs], DType::E4m3, device.clone())?;

	let mut q_diagnostics = Diagnostics::new();
	let attn_q_kernel = match create_attn_q_kernel(
		device.clone(),
		model_dim,
		q_proj_outputs,
		&mut q_diagnostics,
	) {
		Ok(kernel) => {
			print_diagnostics(&q_diagnostics);
			kernel
		},
		Err(err) => {
			print_diagnostics(&q_diagnostics);
			return Err(err);
		},
	};

	let mut kv_diagnostics = Diagnostics::new();
	let attn_kv_kernel = match create_attn_kv_kernel(
		device.clone(),
		model_dim,
		kv_proj_outputs,
		learned_heads,
		&mut kv_diagnostics,
	) {
		Ok(kernel) => {
			print_diagnostics(&kv_diagnostics);
			kernel
		},
		Err(err) => {
			print_diagnostics(&kv_diagnostics);
			return Err(err);
		},
	};

	let mut ffn_f_diagnostics = Diagnostics::new();
	let mut attn_diagnostics = Diagnostics::new();
	let attn_kernel = match create_attn_kernel(
		device.clone(),
		q_proj_outputs,
		kv_proj_outputs,
		learned_heads,
		&mut attn_diagnostics,
	) {
		Ok(kernel) => {
			print_diagnostics(&attn_diagnostics);
			kernel
		},
		Err(err) => {
			print_diagnostics(&attn_diagnostics);
			return Err(err);
		},
	};

	let ffn_f_kernel = match create_ffn_f_kernel(
		device.clone(),
		model_dim,
		ffn_f_proj_outputs,
		&mut ffn_f_diagnostics,
	) {
		Ok(kernel) => {
			print_diagnostics(&ffn_f_diagnostics);
			kernel
		},
		Err(err) => {
			print_diagnostics(&ffn_f_diagnostics);
			return Err(err);
		},
	};

	let mut ffn_y_diagnostics = Diagnostics::new();
	let ffn_y_kernel = match create_ffn_y_kernel(
		device.clone(),
		model_dim,
		F_WIDTH,
		&mut ffn_y_diagnostics,
	) {
		Ok(kernel) => {
			print_diagnostics(&ffn_y_diagnostics);
			kernel
		},
		Err(err) => {
			print_diagnostics(&ffn_y_diagnostics);
			return Err(err);
		},
	};

	let mut attn_y_diagnostics = Diagnostics::new();
	let attn_y_kernel = match create_attn_y_kernel(
		device.clone(),
		model_dim,
		ATTN_WIDTH,
		&mut attn_y_diagnostics,
	) {
		Ok(kernel) => {
			print_diagnostics(&attn_y_diagnostics);
			kernel
		},
		Err(err) => {
			print_diagnostics(&attn_y_diagnostics);
			return Err(err);
		},
	};

	let mut diagnostics = Diagnostics::new();
	let residual_bwd = ResidualBackwardKernel::new(device.clone(), &mut diagnostics);
	print_diagnostics(&diagnostics);
	let residual_bwd = residual_bwd.map_err(|_| other_error("failed to build residual_bwd_f8".to_owned()))?;

	let mut diagnostics = Diagnostics::new();
	let ffn_dw_y_kernel = create_ffn_dw_y_kernel(device.clone(), ffn_y_proj_outputs, F_WIDTH, &mut diagnostics);
	print_diagnostics(&diagnostics);
	let ffn_dw_y_kernel = ffn_dw_y_kernel?;
	let ffn_dw_y = Tensor::new_empty(ffn_y_weights.shape(), DType::F32, device.clone())?;

	let mut diagnostics = Diagnostics::new();
	let ffn_df_kernel = create_ffn_df_kernel(device.clone(), ffn_y_proj_outputs, F_WIDTH, &mut diagnostics);
	print_diagnostics(&diagnostics);
	let ffn_df_kernel = ffn_df_kernel?;

	let q_timer = CudaTimer::new(device.as_ref())?;
	q_timer.start()?;
	attn_q_kernel.launch(gemm::GemmArgs {
		a: &x,
		b: &q_weights,
		c: &q,
		extra: gemm::NoExtraArgs::new(),
	})?;
	q_timer.stop()?;

	let kv_timer = CudaTimer::new(device.as_ref())?;
	kv_timer.start()?;
	attn_kv_kernel.launch(gemm::GemmArgs {
		a: &x,
		b: &kv_weights,
		c: &kv,
		extra: gemm::RMSNormExtraArgs::new(&k_rrms),
	})?;
	kv_timer.stop()?;

	let attn_timer = CudaTimer::new(device.as_ref())?;
	attn_timer.start()?;
	attn_kernel.launch(attn::AttnKernelArgs {
		q: &q,
		kv: &kv,
		sink_k: &sinks_k,
		sink_v: &sinks_v,
		attn_temperature: &attn_temperature,
		out: &attn_out,
		l: Some(&attn_l),
		window_size: WINDOW_SIZE,
	})?;
	attn_timer.stop()?;

	let attn_y_timer = CudaTimer::new(device.as_ref())?;
	attn_y_timer.start()?;
	attn_y_kernel.launch(gemm::GemmArgs {
		a: &attn_out,
		b: &attn_y_weights,
		c: &attn_y,
		extra: gemm::ResidualExtraArgs::new(&x, &attn_y_backvec),
	})?;
	attn_y_timer.stop()?;

	let ffn_f_timer = CudaTimer::new(device.as_ref())?;
	ffn_f_timer.start()?;
	ffn_f_kernel.launch(gemm::GemmArgs {
		a: &x,
		b: &ffn_f_weights,
		c: &ffn_f,
		extra: gemm::GeGluExtraArgs { backvec: &ffn_f_backvec },
	})?;
	ffn_f_timer.stop()?;

	let ffn_y_timer = CudaTimer::new(device.as_ref())?;
	ffn_y_timer.start()?;
	ffn_y_kernel.launch(gemm::GemmArgs {
		a: &ffn_f,
		b: &ffn_y_weights,
		c: &ffn_y,
		extra: gemm::ResidualExtraArgs::new(&x, &ffn_y_backvec),
	})?;
	ffn_y_timer.stop()?;

	// Exercise each residual independently with the test loss sum(Y²)/2, so dY = Y.
	let run_residual = |dy: &Tensor, backvec: &Tensor| -> Result<_, Box<dyn std::error::Error>> {
		let dx_skip = Tensor::new_empty(dy.shape(), DType::E4m3, device.clone())?;
		let dp = Tensor::new_empty(backvec.shape(), DType::E4m3, device.clone())?;
		let timer = CudaTimer::new(&device)?;
		timer.start()?;
		residual_bwd.launch(dy, backvec, &dx_skip, &dp)?;
		timer.stop()?;
		Ok((dx_skip, dp, timer))
	};
	let (ffn_dx_skip, ffn_dp, ffn_timer) = run_residual(&ffn_y, &ffn_y_backvec)?;
	let ffn_dw_y_timer = CudaTimer::new(&device)?;
	ffn_dw_y_timer.start()?;
	ffn_dw_y_kernel.launch(gemm::GemmArgs {
		a: &ffn_dp,
		b: &ffn_f,
		c: &ffn_dw_y,
		extra: gemm::NoExtraArgs::new(),
	})?;
	ffn_dw_y_timer.stop()?;
	let ffn_dw_y_ops = ffn_dw_y_kernel.n_ops(&ffn_dp, &ffn_f);
	let ffn_df_timer = CudaTimer::new(&device)?;
	ffn_df_timer.start()?;
	ffn_df_kernel.launch(gemm::GemmArgs {
		a: &ffn_dp,
		b: &ffn_y_weights,
		c: &ffn_d_f_pregate,
		extra: gemm::GeGluExtraArgs { backvec: &ffn_f_backvec },
	})?;
	ffn_df_timer.stop()?;
	let ffn_df_ops = ffn_df_kernel.n_ops(&ffn_dp, &ffn_y_weights);
	let (attn_dx_skip, attn_dp, attn_timer_bwd) = run_residual(&attn_y, &attn_y_backvec)?;

	let residual_grads = [
		("ffn", ffn_dx_skip.to_cpu()?, ffn_dp.to_cpu()?, ffn_timer),
		("attn", attn_dx_skip.to_cpu()?, attn_dp.to_cpu()?, attn_timer_bwd),
	];
	let ffn_dw_y = ffn_dw_y.to_cpu()?;
	let ffn_f_backvec = ffn_f_backvec.to_cpu()?;
	let ffn_d_f_pregate = ffn_d_f_pregate.to_cpu()?;
	let q = q.to_cpu()?;
	let kv = kv.to_cpu()?;
	let k_rrms = k_rrms.to_cpu()?;
	let attn_out = attn_out.to_cpu()?;
	let attn_l = attn_l.to_cpu()?;
	let attn_y = attn_y.to_cpu()?;
	let attn_y_backvec = attn_y_backvec.to_cpu()?;
	let ffn_f = ffn_f.to_cpu()?;
	let ffn_y = ffn_y.to_cpu()?;
	let ffn_y_backvec = ffn_y_backvec.to_cpu()?;
	device.synchronize()?;
	let q_kernel_seconds = q_timer.elapsed_seconds()?;
	let kv_kernel_seconds = kv_timer.elapsed_seconds()?;
	let attn_kernel_seconds = attn_timer.elapsed_seconds()?;
	let attn_y_kernel_seconds = attn_y_timer.elapsed_seconds()?;
	let ffn_f_kernel_seconds = ffn_f_timer.elapsed_seconds()?;
	let ffn_y_kernel_seconds = ffn_y_timer.elapsed_seconds()?;

	q.save_safetensors_file(output_path("q_i8.safetensors"))?;
	kv.save_safetensors_file(output_path("kv_i8.safetensors"))?;
	k_rrms.save_safetensors_file(output_path("k_rrms_f32.safetensors"))?;
	attn_out.save_safetensors_file(output_path("attn_out_i8.safetensors"))?;
	attn_l.save_safetensors_file(output_path("attn_l_f32.safetensors"))?;
	attn_y.save_safetensors_file(output_path("attn_y_f8.safetensors"))?;
	attn_y_backvec.save_safetensors_file(output_path("attn_y_backvec_f8.safetensors"))?;
	ffn_f.save_safetensors_file(output_path("ffn_f_f8.safetensors"))?;
	ffn_y.save_safetensors_file(output_path("ffn_y_f8.safetensors"))?;
	ffn_y_backvec.save_safetensors_file(output_path("ffn_y_backvec_f8.safetensors"))?;
	ffn_f_backvec.save_safetensors_file(output_path("ffn_f_backvec_f8.safetensors"))?;
	ffn_d_f_pregate.save_safetensors_file(output_path("ffn_d_f_pregate_f8.safetensors"))?;
	ffn_dw_y.save_safetensors_file(output_path("ffn_d_y_weights_f32.safetensors"))?;
	for (branch, dx_skip, dp, _) in &residual_grads {
		dx_skip.save_safetensors_file(output_path(&format!("{branch}_d_x_skip_f8.safetensors")))?;
		dp.save_safetensors_file(output_path(&format!("{branch}_d_p_f8.safetensors")))?;
	}

	println!("loaded:");
	println!("\tx: {:?} {:?}, {} bytes", x.shape(), x.dtype(), x.bytes());
	println!(
		"\tattn_q_weights: {:?} {:?}, {} bytes",
		q_weights.shape(),
		q_weights.dtype(),
		q_weights.bytes()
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
	println!(
		"\tattn_kv: n_inputs={n_inputs}, model_dim={model_dim}, kv_proj_outputs={kv_proj_outputs}"
	);
	println!(
		"\tffn_f: n_inputs={n_inputs}, model_dim={model_dim}, ffn_f_proj_outputs={ffn_f_proj_outputs}"
	);
	println!(
		"\tffn_y: n_inputs={n_inputs}, f_width={F_WIDTH}, model_dim={model_dim}, ffn_y_proj_outputs={ffn_y_proj_outputs}"
	);
	println!(
		"\tattn_y: n_inputs={n_inputs}, attn_width={ATTN_WIDTH}, model_dim={model_dim}, attn_y_proj_outputs={attn_y_proj_outputs}"
	);
	println!("generated:");
	println!("\tGEMM kernel files in {}", attn_q_kernel.dir_path.display());
	println!("\tKV GEMM kernel files in {}", attn_kv_kernel.dir_path.display());
	println!("\tFFN F GEMM kernel files in {}", ffn_f_kernel.dir_path.display());
	println!("\tFFN Y GEMM kernel files in {}", ffn_y_kernel.dir_path.display());
	println!("\tATTN Y GEMM kernel files in {}", attn_y_kernel.dir_path.display());
	println!("\tattention kernel files in {}", attn_kernel.dir_path.display());
	println!("\tFFN dW_y kernel files in {}", ffn_dw_y_kernel.dir_path.display());
	println!("\tFFN dF kernel files in {}", ffn_df_kernel.dir_path.display());
	println!("launched:");
	let q_kernel_ms = q_kernel_seconds * 1000.0;
	let q_kernel_tflops = attn_q_kernel.n_ops(&x, &q_weights) / q_kernel_seconds / 1.0e12;
	println!("\tattn_q_fwd in {q_kernel_ms:.4} ms, {q_kernel_tflops:.3} TFLOPS");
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
	for (branch, _, _, timer) in &residual_grads {
		println!("\t{branch} residual_bwd_f8 in {:.4} ms", timer.elapsed_seconds()? * 1000.0);
	}
	let seconds = ffn_dw_y_timer.elapsed_seconds()?;
	println!("\tffn_d_y_weights in {:.4} ms, {:.3} TFLOPS", seconds * 1000.0, ffn_dw_y_ops / seconds / 1e12);
	let seconds = ffn_df_timer.elapsed_seconds()?;
	println!("\tffn_d_f in {:.4} ms, {:.3} TFLOPS", seconds * 1000.0, ffn_df_ops / seconds / 1e12);
	println!("stored:");
	println!("\t{}", output_path("ffn_f_backvec_f8.safetensors").display());
	println!("\t{}", output_path("ffn_d_f_pregate_f8.safetensors").display());
	println!("\t{}", output_path("ffn_d_y_weights_f32.safetensors").display());
	println!("\t{}", output_path("q_i8.safetensors").display());
	println!("\t{}", output_path("kv_i8.safetensors").display());
	println!("\t{}", output_path("k_rrms_f32.safetensors").display());
	println!("\t{}", output_path("attn_out_i8.safetensors").display());
	println!("\t{}", output_path("attn_l_f32.safetensors").display());
	println!("\t{}", output_path("attn_y_f8.safetensors").display());
	println!("\t{}", output_path("attn_y_backvec_f8.safetensors").display());
	println!("\t{}", output_path("ffn_f_f8.safetensors").display());
	println!("\t{}", output_path("ffn_y_f8.safetensors").display());
	println!("\t{}", output_path("ffn_y_backvec_f8.safetensors").display());
	for (branch, _, _, _) in &residual_grads {
		println!("\t{}", output_path(&format!("{branch}_d_x_skip_f8.safetensors")).display());
		println!("\t{}", output_path(&format!("{branch}_d_p_f8.safetensors")).display());
	}

	Ok(())
}

fn create_attn_q_kernel(
	device: Rc<CudaDevice>,
	model_dim: usize,
	q_proj_outputs: usize,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<gemm::ScaleEpilogue>, Box<dyn std::error::Error>> {
	let Some(q_proj_outputs) = NonZeroUsize::new(q_proj_outputs) else {
		return Err(invalid_data("expected non-zero q projection output count".to_owned()).into());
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
			rows: Some(q_proj_outputs),
			trans: true,
		},
		c_dtype: DType::Int8,
	};
	let scale_config = gemm::ScaleConfig {
		inp_scale: gemm::Scale {
			value: f64::inv_sqrt(model_dim as f64) / (FIXED_I8_SCALE * FIXED_I8_SCALE),
			description: format!("inv_sqrt({model_dim}) / FIXED_I8_SCALE**2").into(),
		},
		out_scale: gemm::Scale {
			value: FIXED_I8_SCALE,
			description: "FIXED_I8_SCALE".into(),
		},
	};

	match gemm::GemmKernel::<gemm::ScaleEpilogue>::new(
		device,
		"attn_q_fwd",
		&gemm_config,
		&scale_config,
		diagnostics,
	) {
		Ok(kernel) => Ok(kernel),
		Err(_) => Err(other_error(format!(
			"failed to generate attn_q_fwd kernel; {} error(s)",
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
		out_scale: V_SCALE_FIX,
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

fn create_attn_y_kernel(
	device: Rc<CudaDevice>,
	model_dim: usize,
	attn_width: usize,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<gemm::ResidualEpilogue>, Box<dyn std::error::Error>> {
	let Some(y_proj_outputs) = NonZeroUsize::new(2 * model_dim) else {
		return Err(invalid_data("expected non-zero attention Y raw projection output count".to_owned()).into());
	};

	let gemm_config = gemm::GemmConfig {
		a: gemm::GemmInputConfig {
			dtype: DType::Int8,
			cols: attn_width,
			rows: None,
			trans: false,
		},
		b: gemm::GemmInputConfig {
			dtype: DType::Int8,
			cols: attn_width,
			rows: Some(y_proj_outputs),
			trans: true,
		},
		c_dtype: DType::E4m3,
	};
	let residual_config = gemm::ResidualConfig {
		inp_scale: gemm::Scale {
			value: f64::inv_sqrt(attn_width as f64) / (FIXED_I8_SCALE * FIXED_I8_SCALE),
			description: format!("inv_sqrt({attn_width}) / {FIXED_I8_SCALE}**2").into(),
		},
		out_scale: gemm::Scale {
			value: 1.0,
			description: "1.0".into(),
		},
	};

	match gemm::GemmKernel::<gemm::ResidualEpilogue>::new(
		device,
		"attn_y_fwd",
		&gemm_config,
		&residual_config,
		diagnostics,
	) {
		Ok(kernel) => Ok(kernel),
		Err(_) => Err(other_error(format!(
			"failed to generate attn_y_fwd kernel; {} error(s)",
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

fn create_ffn_dw_y_kernel(
	device: Rc<CudaDevice>,
	proj_outputs: usize,
	f_width: usize,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<gemm::ScaleEpilogue>, Box<dyn std::error::Error>> {
	let config = gemm::GemmConfig {
		a: gemm::GemmInputConfig { dtype: DType::E4m3, cols: proj_outputs, rows: None, trans: true },
		b: gemm::GemmInputConfig { dtype: DType::E4m3, cols: f_width, rows: None, trans: false },
		c_dtype: DType::F32,
	};
	// Differentiate with respect to the decoded weights. Both dP and F are E4M3.
	let scale = gemm::ScaleConfig {
		inp_scale: gemm::Scale {
			value: ffn_y_scale(f_width),
			description: format!("sqrt(GELU_VAR_FIX_2 / {f_width})").into(),
		},
		out_scale: gemm::Scale { value: 1.0, description: "1.0".into() },
	};
	gemm::GemmKernel::new(device, "ffn_d_y_weights", &config, &scale, diagnostics)
		.map_err(|_| other_error("failed to generate ffn_d_y_weights".to_owned()).into())
}

fn create_ffn_df_kernel(
	device: Rc<CudaDevice>,
	proj_outputs: usize,
	f_width: usize,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<gemm::GeGluEpilogue>, Box<dyn std::error::Error>> {
	let config = gemm::GemmConfig {
		a: gemm::GemmInputConfig { dtype: DType::E4m3, cols: proj_outputs, rows: None, trans: false },
		b: gemm::GemmInputConfig {
			dtype: DType::Int8, cols: f_width, rows: NonZeroUsize::new(proj_outputs), trans: false,
		},
		c_dtype: DType::E4m3,
	};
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

fn create_ffn_y_kernel(
	device: Rc<CudaDevice>,
	model_dim: usize,
	f_width: usize,
	diagnostics: &mut Diagnostics,
) -> Result<gemm::GemmKernel<gemm::ResidualEpilogue>, Box<dyn std::error::Error>> {
	let Some(y_proj_outputs) = NonZeroUsize::new(2 * model_dim) else {
		return Err(invalid_data("expected non-zero FFN Y raw projection output count".to_owned()).into());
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
	let residual_config = gemm::ResidualConfig {
		inp_scale: gemm::Scale {
			value: ffn_y_scale(f_width) / FIXED_I8_SCALE,
			description: format!("sqrt(GELU_VAR_FIX_2 / {f_width}) / {FIXED_I8_SCALE}").into(),
		},
		out_scale: gemm::Scale {
			value: 1.0,
			description: "1.0".into(),
		},
	};

	match gemm::GemmKernel::<gemm::ResidualEpilogue>::new(
		device,
		"ffn_y_fwd_f8",
		&gemm_config,
		&residual_config,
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

fn validate_attn_y_inputs(
	attn_y_weights: &Tensor,
	model_dim: usize,
	attn_width: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
	if attn_y_weights.dtype() != DType::Int8 {
		return Err(invalid_data(format!(
			"expected attn_y_weights dtype i8, got {}",
			attn_y_weights.dtype()
		)).into());
	}
	if attn_y_weights.shape().len() != 2 {
		return Err(invalid_data(format!(
			"expected attn_y_weights to be rank 2, got shape {:?}",
			attn_y_weights.shape()
		)).into());
	}

	let attn_y_proj_outputs = attn_y_weights.shape()[0];
	let weights_cols = attn_y_weights.shape()[1];
	if weights_cols != attn_width {
		return Err(invalid_data(format!(
			"expected attn_y_weights second dimension to match attention width; got {weights_cols} vs {attn_width}"
		)).into());
	}

	let expected_outputs = 2 * model_dim;
	if attn_y_proj_outputs != expected_outputs {
		return Err(invalid_data(format!(
			"expected attn_y_weights first dimension to be {expected_outputs}, got {attn_y_proj_outputs}"
		)).into());
	}
	if attn_y_proj_outputs % 128 != 0 {
		return Err(invalid_data(format!(
			"expected attn_y raw output columns to be a multiple of 128 for this kernel, got {attn_y_proj_outputs}"
		)).into());
	}
	Ok(attn_y_proj_outputs)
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

fn validate_ffn_y_inputs(
	ffn_y_weights: &Tensor,
	model_dim: usize,
	f_width: usize,
) -> Result<usize, Box<dyn std::error::Error>> {
	if ffn_y_weights.dtype() != DType::Int8 {
		return Err(invalid_data(format!(
			"expected ffn_y_weights dtype i8, got {}",
			ffn_y_weights.dtype()
		)).into());
	}
	if ffn_y_weights.shape().len() != 2 {
		return Err(invalid_data(format!(
			"expected ffn_y_weights to be rank 2, got shape {:?}",
			ffn_y_weights.shape()
		)).into());
	}

	let ffn_y_proj_outputs = ffn_y_weights.shape()[0];
	let weights_cols = ffn_y_weights.shape()[1];
	if weights_cols != f_width {
		return Err(invalid_data(format!(
			"expected ffn_y_weights second dimension to match FFN width; got {weights_cols} vs {f_width}"
		)).into());
	}

	let expected_outputs = 2 * model_dim;
	if ffn_y_proj_outputs != expected_outputs {
		return Err(invalid_data(format!(
			"expected ffn_y_weights first dimension to be {expected_outputs}, got {ffn_y_proj_outputs}"
		)).into());
	}
	if ffn_y_proj_outputs % 128 != 0 {
		return Err(invalid_data(format!(
			"expected ffn_y raw output columns to be a multiple of 128 for this kernel, got {ffn_y_proj_outputs}"
		)).into());
	}
	Ok(ffn_y_proj_outputs)
}

fn invalid_data(message: String) -> Error {
	Error::new(ErrorKind::InvalidData, message)
}

fn other_error(message: String) -> Error {
	Error::new(ErrorKind::Other, message)
}
