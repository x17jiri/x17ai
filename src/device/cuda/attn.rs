//------------------------------------------------------------------------------
//
// Copyright 2025 Jiri Bobek. All rights reserved.
// License: GPL 3.0 or later. See LICENSE.txt for details.
//
//------------------------------------------------------------------------------

use std::ffi::c_void;
use std::hint::cold_path;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use askama::Template;
use serde::Deserialize;

use crate::dtype::DType;
use crate::tensor::Tensor;
use crate::{Diagnostics, ErrPack, KernelGeneratorError, TensorOpError};

use super::graph::{CudaGraph, Direct, GraphKernel, LaunchTarget, Node};
use super::{CudaDevice, cuda_shim::CudaKernel, kernel_build, lion::Lion, tensor_check};

//--------------------------------------------------------------------------------------------------

#[derive(Template)]
#[template(escape = "none", path = "attn/common.cuh")]
struct AttnCommonTemplate {
	n_heads: usize,
	learned_heads: usize,
	heads_per_kernel: usize,
	head_dim: usize,
	q_stride: usize,
	kv_stride: usize,
	o_stride: usize,
	qk_scale: f64,
	out_scale: f64,
	rms_eps: f64,
}

#[derive(Template)]
#[template(escape = "none", path = "attn/kernel.cu")]
struct AttnKernelTemplate {}

#[derive(Template)]
#[template(escape = "none", path = "attn/meta.cu")]
struct AttnMetaTemplate {}

//--------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct AttnKernelConfig {
	pub dtype: DType,
	pub n_heads: usize,
	pub learned_heads: usize,
	pub head_dim: usize,
	pub q_stride: usize,
	pub kv_stride: usize,
	pub o_stride: usize,
	/// Product of the Q and K fixed-point scales, including sink keys.
	pub qk_scale: f64,
	/// INT8 scale shared by learned outputs and positional V codes.
	pub out_scale: f64,
	/// Epsilon for per-head output RMSNorm.
	pub rms_eps: f64,
}

impl AttnKernelConfig {
	pub fn heads_per_kernel(self) -> usize {
		// Two 32-channel heads fill a 128-byte KV row. CUDA pads Q in shared memory.
		match self.head_dim {
			32 | 64 => 2,
			_ => 1,
		}
	}

	pub fn head_group_cnt(self) -> usize {
		self.n_heads / self.heads_per_kernel()
	}

	pub fn head_group_dim(self) -> usize {
		self.heads_per_kernel() * self.head_dim
	}

	#[allow(clippy::cast_precision_loss)]
	pub fn n_ops(self, seq_len: usize, window_size: usize) -> f64 {
		// Each query sees one sink plus min(t, window) previous tokens.
		let window = if window_size == 0 { seq_len } else { window_size.min(seq_len) };
		let scores = (window as f64 + 1.0) * (seq_len as f64 - window as f64 / 2.0);
		4.0 * (self.learned_heads * self.head_dim) as f64 * scores
	}

	fn validate(self, diag: &mut Diagnostics) -> Result<(), KernelGeneratorError> {
		if !self.qk_scale.is_finite() || self.qk_scale <= 0.0 {
			cold_path();
			diag.add_error("attention kernel config requires a finite positive qk_scale".to_owned());
			return Err(KernelGeneratorError);
		}
		if !self.out_scale.is_finite() || self.out_scale <= 0.0 {
			cold_path();
			diag.add_error("attention kernel config requires a finite positive out_scale".to_owned());
			return Err(KernelGeneratorError);
		}
		if !self.rms_eps.is_finite() || self.rms_eps <= 0.0 {
			cold_path();
			diag.add_error("attention kernel config requires a finite positive rms_eps".to_owned());
			return Err(KernelGeneratorError);
		}
		if self.dtype != DType::Int8 {
			cold_path();
			diag.add_error(format!(
				"attention kernel config currently requires dtype i8, got {}",
				self.dtype,
			));
			return Err(KernelGeneratorError);
		}
		if self.n_heads == 0 {
			cold_path();
			diag.add_error("attention kernel config requires n_heads > 0".to_owned());
			return Err(KernelGeneratorError);
		}
		if self.head_dim == 0 || self.head_dim % 32 != 0 {
			cold_path();
			diag.add_error(format!(
				"attention kernel config requires head_dim to be a non-zero multiple of 32, got {}",
				self.head_dim,
			));
			return Err(KernelGeneratorError);
		}
		let heads_per_kernel = self.heads_per_kernel();
		if self.n_heads % heads_per_kernel != 0 {
			cold_path();
			diag.add_error(format!(
				"attention kernel config requires n_heads ({}) to be divisible by heads_per_kernel ({})",
				self.n_heads, heads_per_kernel,
			));
			return Err(KernelGeneratorError);
		}
		if self.learned_heads == 0 || self.learned_heads > self.n_heads
			|| self.learned_heads % heads_per_kernel != 0 {
			diag.add_error(format!(
				"learned heads ({}) must be in 1..={} and fill groups of {}",
				self.learned_heads, self.n_heads, heads_per_kernel,
			));
			return Err(KernelGeneratorError);
		}
		if self.kv_stride % 16 != 0 || self.o_stride % 16 != 0 {
			diag.add_error("attention requires 16-byte aligned KV and output rows".to_owned());
			return Err(KernelGeneratorError);
		}
		let q_cols = self.learned_heads * self.head_dim;
		let o_cols = self.n_heads * self.head_dim;
		let kv_cols = q_cols + o_cols;
		if self.q_stride < q_cols {
			cold_path();
			diag.add_error(format!(
				"attention kernel config requires q_stride >= learned_heads * head_dim, got {} vs {}",
				self.q_stride, q_cols,
			));
			return Err(KernelGeneratorError);
		}
		if self.kv_stride < kv_cols {
			cold_path();
			diag.add_error(format!(
				"attention kernel config requires kv_stride >= (learned_heads + n_heads) * head_dim, got {} vs {}",
				self.kv_stride, kv_cols,
			));
			return Err(KernelGeneratorError);
		}
		if self.o_stride < o_cols {
			cold_path();
			diag.add_error(format!(
				"attention kernel config requires o_stride >= n_heads * head_dim, got {} vs {}",
				self.o_stride, o_cols,
			));
			return Err(KernelGeneratorError);
		}
		let kv_group_bytes = 2 * self.head_group_dim() * std::mem::size_of::<i8>();
		if kv_group_bytes % 128 != 0 {
			cold_path();
			diag.add_error(format!(
				"attention kernel config requires grouped KV rows to be a multiple of 128 bytes, got {kv_group_bytes}",
			));
			return Err(KernelGeneratorError);
		}
		Ok(())
	}
}

//--------------------------------------------------------------------------------------------------

pub struct AttnKernel {
	pub name: String,
	pub dir_path: PathBuf,
	pub common_path: PathBuf,
	pub kernel_path: PathBuf,
	pub ptx_path: PathBuf,
	pub cubin_path: PathBuf,
	pub meta_path: PathBuf,
	pub meta_exe_path: PathBuf,
	pub meta_json_path: PathBuf,
	launcher: AttnKernelLauncher,
}

impl<'a> GraphKernel<'a> for AttnKernel {
	type Args = AttnKernelArgs<'a>;

	fn submit<T: LaunchTarget<'a>>(
		&'a self, args: Self::Args, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		self.launcher.submit(args, None, target)
	}
}

impl AttnKernel {
	pub fn new(
		device: Rc<CudaDevice>,
		kernel_name: impl AsRef<str>,
		config: AttnKernelConfig,
		diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		let kernel_name = kernel_name.as_ref();
		if kernel_name.is_empty()
			|| kernel_name == "."
			|| kernel_name == ".."
			|| kernel_name.contains('/')
			|| kernel_name.contains('\\')
		{
			cold_path();
			diag.add_error(format!("invalid attention kernel name {kernel_name:?}"));
			return Err(KernelGeneratorError);
		}

		config.validate(diag)?;

		let dir_path = Path::new("cache").join("kernels").join(kernel_name);
		match std::fs::create_dir_all(&dir_path) {
			Ok(()) => {},
			Err(err) => {
				cold_path();
				diag.add_error(format!(
					"failed to create kernel cache directory {}: {err}",
					dir_path.display(),
				));
				return Err(KernelGeneratorError);
			},
		}

		let common_path = dir_path.join("common.cuh");
		let kernel_path = dir_path.join("kernel.cu");
		let ptx_path = dir_path.join("kernel.ptx");
		let cubin_path = dir_path.join("kernel.cubin");
		let meta_path = dir_path.join("meta.cu");
		let meta_exe_path = dir_path.join("meta");
		let meta_json_path = dir_path.join("meta.json");

		Self::generate_sources(config, &common_path, &kernel_path, &meta_path, diag)?;
		kernel_build::compile_kernel_ptx(&kernel_path, &ptx_path, diag)?;
		kernel_build::compile_kernel_cubin(&ptx_path, &cubin_path, diag)?;
		kernel_build::compile_meta_exe(&meta_path, &meta_exe_path, diag)?;
		kernel_build::run_meta_exe(&meta_exe_path, &meta_json_path, diag)?;

		let launcher = AttnKernelLauncher::new(device, config, &cubin_path, &meta_json_path, diag)?;

		Ok(Self {
			name: kernel_name.to_owned(),
			dir_path,
			common_path,
			kernel_path,
			ptx_path,
			cubin_path,
			meta_path,
			meta_exe_path,
			meta_json_path,
			launcher,
		})
	}

	pub fn launch(&self, args: AttnKernelArgs) -> Result<(), ErrPack<TensorOpError>> {
		self.submit(args, Direct)
	}

	pub fn replay(&self, args: AttnKernelArgs, gradients: AttnReplayArgs) -> Result<(), ErrPack<TensorOpError>> {
		self.launcher.submit(args, Some(gradients), Direct)
	}

	pub fn add_replay<'a>(
		&'a self, graph: &mut CudaGraph<'a>, args: AttnKernelArgs<'a>,
		gradients: AttnReplayArgs<'a>, deps: &[Node],
	) -> Result<Node, ErrPack<TensorOpError>> {
		self.launcher.submit(args, Some(gradients), (graph, deps))
	}

	pub fn dq(
		&self, args: AttnKernelArgs, gradients: AttnDQArgs,
	) -> Result<(), ErrPack<TensorOpError>> {
		self.launcher.submit_dq(args, gradients, Direct)?;
		self.launcher.reduce_temperature(args, gradients, None, Direct)?;
		self.launcher.reduce_sinks(args, gradients, Direct)
	}

	pub fn add_dq<'a>(
		&'a self, graph: &mut CudaGraph<'a>, args: AttnKernelArgs<'a>,
		gradients: AttnDQArgs<'a>, deps: &[Node],
	) -> Result<Node, ErrPack<TensorOpError>> {
		let ready = self.launcher.submit_dq(args, gradients, (&mut *graph, deps))?;
		let temp = self.launcher.reduce_temperature(args, gradients, None, (&mut *graph, &[ready][..]))?;
		self.launcher.reduce_sinks(args, gradients, (graph, &[temp][..]))
	}

	/// Return the prerequisites for the Q/gate and KV input GEMMs. Sinks only
	/// need dQ. The temperature update must wait for both readers of the old
	/// weights and finish before the next pair reuses the temperature partials.
	pub fn add_backward_lion<'a>(
		&'a self, graph: &mut CudaGraph<'a>, args: AttnKernelArgs<'a>,
		dq: AttnDQArgs<'a>, dkv: AttnDKVArgs<'a>, temperature: TemperatureLionArgs<'a>,
		deps: &[Node],
	) -> Result<(Node, Node), ErrPack<TensorOpError>> {
		const OP: &str = "attention temperature update";
		let m = temperature.momentum;
		tensor_check::vector_shape(OP, "momentum", m, self.launcher.config.n_heads, &self.launcher.device, DType::Bf16)?;
		if !temperature.params.valid() {
			return Err(ErrPack::new(TensorOpError::Other, "invalid temperature Lion parameters"));
		}
		let buffers = [
			args.q, args.kv, args.gate_logits, args.out, args.sink_k, args.sink_v,
			dq.g, dq.dqg, dq.partials, dq.d_temperature, dq.sink_partials, dq.d_sinks,
			dkv.g, dkv.kv_rrms, dkv.dkv,
		];
		let other = buffers.into_iter().chain(args.saved_m)
			.chain(dq.update_sinks.into_iter().flat_map(|opt| [opt.master, opt.momentum]));
		let t = args.attn_temperature;
		if tensor_check::overlaps(t, m)
			|| other.into_iter().any(|b| tensor_check::overlaps(b, t) || tensor_check::overlaps(b, m))
		{
			return Err(ErrPack::new(TensorOpError::Other, "temperature updates require disjoint buffers"));
		}
		let q = self.launcher.submit_dq(args, dq, (&mut *graph, deps))?;
		let kv = self.add_dkv(graph, args, dkv, deps)?;
		let sinks = self.launcher.reduce_sinks(args, dq, (&mut *graph, &[q][..]))?;
		let temp = self.launcher.reduce_temperature(args, dq, Some(temperature), (graph, &[q, kv][..]))?;
		Ok((sinks, temp))
	}

	pub fn dkv(
		&self, args: AttnKernelArgs, gradients: AttnDKVArgs,
	) -> Result<(), ErrPack<TensorOpError>> {
		self.launcher.submit_dkv(args, gradients, Direct)
	}

	pub fn add_dkv<'a>(
		&'a self, graph: &mut CudaGraph<'a>, args: AttnKernelArgs<'a>,
		gradients: AttnDKVArgs<'a>, deps: &[Node],
	) -> Result<Node, ErrPack<TensorOpError>> {
		self.launcher.submit_dkv(args, gradients, (graph, deps))
	}

	pub fn n_ops(&self, seq_len: usize, window_size: usize) -> f64 {
		self.launcher.config.n_ops(seq_len, window_size)
	}

	fn generate_sources(
		config: AttnKernelConfig,
		common_path: &Path,
		kernel_path: &Path,
		meta_path: &Path,
		diag: &mut Diagnostics,
	) -> Result<(), KernelGeneratorError> {
		let common = AttnCommonTemplate {
			n_heads: config.n_heads,
			learned_heads: config.learned_heads,
			heads_per_kernel: config.heads_per_kernel(),
			head_dim: config.head_dim,
			q_stride: config.q_stride,
			kv_stride: config.kv_stride,
			o_stride: config.o_stride,
			qk_scale: config.qk_scale,
			out_scale: config.out_scale,
			rms_eps: config.rms_eps,
		};
		kernel_build::write_generated_file(
			common_path,
			common.render().unwrap_or_else(|_| todo!("render attention common template")),
			diag,
		)?;

		let kernel = AttnKernelTemplate {};
		kernel_build::write_generated_file(
			kernel_path,
			kernel.render().unwrap_or_else(|_| todo!("render attention kernel template")),
			diag,
		)?;

		let meta = AttnMetaTemplate {};
		kernel_build::write_generated_file(
			meta_path,
			meta.render().unwrap_or_else(|_| todo!("render attention metadata template")),
			diag,
		)?;

		Ok(())
	}
}

//--------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub struct AttnKernelArgs<'a> {
	/// Shape: `[seq_len, HEAD_DIM * learned_heads]`.
	pub q: &'a Tensor,
	/// BF16 logits [seq_len, n_heads] from the current input.
	pub gate_logits: &'a Tensor,

	/// Shape: `[seq_len, HEAD_DIM * (learned_heads + N_HEADS)]`.
	pub kv: &'a Tensor,

	/// Per-head RMS-normalized keys, quantized at ×16. Shape: `[learned_heads, HEAD_DIM]`.
	pub sink_k: &'a Tensor,

	/// Per-head RMS-normalized values, ×8 for learned heads and ×16 for positional heads.
	pub sink_v: &'a Tensor,

	/// Shape: `[N_HEADS, 1]`.
	pub attn_temperature: &'a Tensor,

	/// Shape: `[seq_len, HEAD_DIM * N_HEADS]`.
	pub out: &'a Tensor,

	/// Base-2 maximum minus log2(output RRMS) for backward.
	/// Shape: `[learned_heads, seq_len]`.
	pub saved_m: Option<&'a Tensor>,

	pub window_size: usize,
}

pub struct AttnReplayArgs<'a> {
	/// Full-magnitude BF16 gradient from the output projection.
	pub da: &'a Tensor,
	/// BF16 projected gradient in receiver order. May overwrite da in place.
	pub g: &'a Tensor,
	/// Only the last n_heads columns of the shared BF16 [dQ | dz] are written here.
	pub dqg: &'a Tensor,
}

#[derive(Clone, Copy)]
pub struct SinkLionArgs<'a> {
	pub master: &'a Tensor,
	pub momentum: &'a Tensor,
	pub params: Lion,
}

pub struct TemperatureLionArgs<'a> {
	/// BF16 [n_heads, 1]. Only the learned prefix is updated.
	pub momentum: &'a Tensor,
	pub params: Lion,
}

#[derive(Clone, Copy)]
pub struct AttnDQArgs<'a> {
	/// Decoded BF16 projected gradient from replay.
	pub g: &'a Tensor,
	/// Write dQ into the prefix and preserve the BF16 gate derivatives from replay.
	pub dqg: &'a Tensor,
	/// Interleaved K and V partials, one pair per learned head and receiver block.
	pub sink_partials: &'a Tensor,
	/// FP32 decoded sink gradients, all K rows then all V rows.
	pub d_sinks: &'a Tensor,
	pub update_sinks: Option<SinkLionArgs<'a>>,
	/// One FP32 temperature partial per learned head and 16 receivers.
	pub partials: &'a Tensor,
	/// Reduced FP32 gradient, including zeros for positional heads.
	pub d_temperature: &'a Tensor,
}

pub struct AttnDKVArgs<'a> {
	/// BF16 replay gradient, including the receiver scale and gate.
	pub g: &'a Tensor,
	/// FP32 KV projection multipliers in source order [tokens, n_heads].
	pub kv_rrms: &'a Tensor,
	/// BF16 gradient before projection RMSNorm, packed like KV.
	pub dkv: &'a Tensor,
	/// Input width of the KV projection, used to decode kv_rrms.
	pub model_dim: usize,
}

// This struct should only contain items where the source of truth naturally is the C++ CUDA code.
// We don't want to mirror these values in Rust and so will transfer them via the meta.json file.
#[derive(Deserialize)]
pub struct AttnLauncherMetadata {
	pub THREADS_PER_BLOCK: usize,
	pub SMEM_BYTES: usize,
	pub Q_PER_BLOCK: usize,
	pub DQ_HEADS: usize,
	pub DQ_SMEM_BYTES: usize,
	pub DKV_SMEM_BYTES: usize,
	pub DKV_ROWS: usize,
}

struct AttnKernelLauncher {
	device: Rc<CudaDevice>,
	config: AttnKernelConfig,
	metadata: AttnLauncherMetadata,
	kernel: CudaKernel,
	replay: CudaKernel,
	dq: CudaKernel,
	dkv: CudaKernel,
	reduce_temperature: CudaKernel,
	reduce_sinks: CudaKernel,
}

impl AttnKernelLauncher {
	fn new(
		device: Rc<CudaDevice>,
		config: AttnKernelConfig,
		cubin_path: &Path,
		metadata_path: &Path,
		diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		let metadata = kernel_build::read_metadata_json::<AttnLauncherMetadata>(
			metadata_path, diag
		)?;
		if metadata.THREADS_PER_BLOCK == 0
			|| metadata.SMEM_BYTES == 0
			|| metadata.DQ_SMEM_BYTES == 0
			|| metadata.DKV_SMEM_BYTES == 0 || metadata.DKV_ROWS == 0
			|| metadata.DQ_HEADS == 0 || config.learned_heads % metadata.DQ_HEADS != 0
			|| !metadata.Q_PER_BLOCK.is_power_of_two() // Note: this also ensures != 0
		{
			cold_path();
			let file = metadata_path.to_string_lossy();
			diag.add_error(format!("Invalid JSON metadata in {file}"));
			return Err(KernelGeneratorError);
		}

		let kernel = kernel_build::load_cubin_kernel(
			&device.stream, cubin_path, "kernel", metadata.SMEM_BYTES, diag,
		)?;

		let replay = kernel_build::load_cubin_kernel(
			&device.stream, cubin_path, "replay", metadata.SMEM_BYTES, diag,
		)?;
		let dq = kernel_build::load_cubin_kernel(
			&device.stream, cubin_path, "attn_dq", metadata.DQ_SMEM_BYTES, diag,
		)?;
		let dkv = kernel_build::load_cubin_kernel(
			&device.stream, cubin_path, "attn_dkv", metadata.DKV_SMEM_BYTES, diag,
		)?;
		let reduce_temperature = kernel_build::load_cubin_kernel(
			&device.stream, cubin_path, "reduce_temperature", 0, diag,
		)?;
		let reduce_sinks = kernel_build::load_cubin_kernel(
			&device.stream, cubin_path, "reduce_sinks", 0, diag,
		)?;
		Ok(Self { device, config, metadata, kernel, replay, dq, dkv, reduce_temperature, reduce_sinks })
	}

	fn validate_args(&self, args: AttnKernelArgs) -> Result<usize, ErrPack<TensorOpError>> {
		let AttnKernelArgs {
			q,
			gate_logits,
			kv,
			sink_k,
			sink_v,
			attn_temperature,
			out,
			saved_m,
			window_size,
		} = args;

		let config = self.config;
		let [seq_len, _q_cols] = tensor_check::matrix_shape(
			"attention", "q", q, [None, Some(config.q_stride)],
			&self.device, config.dtype
		)?;
		tensor_check::matrix_shape(
			"attention", "gate_logits", gate_logits, [Some(seq_len), Some(config.n_heads)],
			&self.device, DType::Bf16,
		)?;
		tensor_check::matrix_shape(
			"attention", "kv", kv, [Some(seq_len), Some(config.kv_stride)],
			&self.device, config.dtype
		)?;
		tensor_check::matrix_shape(
			"attention", "sink_k", sink_k, [Some(config.learned_heads), Some(config.head_dim)],
			&self.device, config.dtype
		)?;
		tensor_check::matrix_shape(
			"attention", "sink_v", sink_v, [Some(config.n_heads), Some(config.head_dim)],
			&self.device, config.dtype
		)?;
		tensor_check::vector_shape(
			"attention", "attn_temperature", attn_temperature, config.n_heads,
			&self.device, DType::F32
		)?;
		tensor_check::matrix_shape(
			"attention", "out", out, [Some(seq_len), Some(config.o_stride)],
			&self.device, config.dtype
		)?;
		if let Some(saved_m) = saved_m {
			tensor_check::matrix_shape(
				"attention", "saved_m", saved_m, [Some(config.learned_heads), Some(seq_len)],
				&self.device, DType::F32
			)?;
		}

		debug_assert!(self.metadata.Q_PER_BLOCK.is_power_of_two());
		if seq_len & (self.metadata.Q_PER_BLOCK - 1) != 0 {
			cold_path();
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"attention seq_len must be divisible by {}, got {seq_len}",
				self.metadata.Q_PER_BLOCK,
			)));
		}
		if window_size > 0 && window_size % 16 != 0 {
			cold_path();
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"attention window_size must be zero or divisible by 16, got {window_size}"
			)));
		}

		Ok(seq_len)
	}

	fn submit_dq<'a, T: LaunchTarget<'a>>(
		&'a self, args: AttnKernelArgs<'a>, gradients: AttnDQArgs<'a>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		const OP: &str = "attention dQ";
		let mut tokens = self.validate_args(args)?;
		let saved_m = args.saved_m.ok_or_else(|| {
			ErrPack::new(TensorOpError::Other, "attention dQ requires the forward saved_m")
		})?;
		let AttnDQArgs { g, dqg, partials, d_temperature, sink_partials, d_sinks, update_sinks } = gradients;
		let config = self.config;
		for (name, tensor, rows, cols, dtype) in [
			("g", g, tokens, config.o_stride, DType::Bf16),
			("dqg", dqg, tokens, config.q_stride + config.n_heads, DType::Bf16),
			("sink_partials", sink_partials, 2 * config.learned_heads * (tokens / self.metadata.Q_PER_BLOCK), config.head_dim, DType::F32),
			("d_sinks", d_sinks, config.learned_heads + config.n_heads, config.head_dim, DType::F32),
			("partials", partials, config.learned_heads, tokens / 16, DType::F32),
		] {
			tensor_check::matrix_shape(OP, name, tensor, [Some(rows), Some(cols)], &self.device, dtype)?;
		}
		tensor_check::vector_shape(OP, "d_temperature", d_temperature, config.n_heads, &self.device, DType::F32)?;
		let inputs = [args.q, args.kv, args.sink_k, args.sink_v, args.attn_temperature, saved_m, g];
		let outputs = [dqg, partials, d_temperature, sink_partials, d_sinks];
		if let Some(opt) = update_sinks {
			if !opt.params.valid() {
				return Err(ErrPack::new(TensorOpError::Other, "invalid sink Lion parameters"));
			}
			let shape = [Some(config.learned_heads + config.n_heads), Some(config.head_dim)];
			tensor_check::matrix_shape(OP, "master", opt.master, shape, &self.device, DType::F32)?;
			tensor_check::matrix_shape(OP, "momentum", opt.momentum, shape, &self.device, DType::Bf16)?;
			let writable = [args.sink_k, args.sink_v, opt.master, opt.momentum];
			let readonly = [args.q, args.kv, args.gate_logits, args.out, args.attn_temperature, saved_m, g];
			for (i, dst) in writable.iter().enumerate() {
				if readonly.iter().chain(&outputs).chain(&writable[..i]).any(|t| tensor_check::overlaps(dst, t)) {
					return Err(ErrPack::new(TensorOpError::Other, "sink updates require disjoint buffers"));
				}
			}
		}
		for (i, dst) in outputs.iter().enumerate() {
			if inputs.iter().chain(&outputs[..i]).any(|t| tensor_check::overlaps(dst, t)) {
				return Err(ErrPack::new(TensorOpError::Other, "attention dQ requires disjoint outputs"));
			}
		}

		let mut window = args.window_size;
		let [mut q, mut kv, mut sk, mut sv, mut temp, mut m, mut g] = inputs.map(Tensor::device_ptr);
		let [mut dqg, mut partials, mut sinks] = [dqg, partials, sink_partials].map(Tensor::device_ptr);
		let mut params = [
			(&raw mut tokens).cast(), (&raw mut q).cast(), (&raw mut kv).cast(),
			(&raw mut sk).cast(), (&raw mut sv).cast(), (&raw mut temp).cast(),
			(&raw mut m).cast(), (&raw mut g).cast(), (&raw mut dqg).cast(),
			(&raw mut partials).cast(), (&raw mut sinks).cast(), (&raw mut window).cast(),
		];
		// SAFETY: The pointers and sizes match attn_dq in templates/attn/kernel.cu.
		unsafe {
			target.launch(
				&self.device, &self.dq,
				[tokens / self.metadata.Q_PER_BLOCK, config.learned_heads / self.metadata.DQ_HEADS, 1],
				[self.metadata.THREADS_PER_BLOCK, 1, 1], self.metadata.DQ_SMEM_BYTES, &mut params,
			)
		}
	}

	fn submit_dkv<'a, T: LaunchTarget<'a>>(
		&'a self, args: AttnKernelArgs<'a>, gradients: AttnDKVArgs<'a>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		const OP: &str = "attention dKV";
		let mut tokens = self.validate_args(args)?;
		let saved_m = args.saved_m.ok_or_else(|| {
			ErrPack::new(TensorOpError::Other, "attention dKV requires the forward saved_m")
		})?;
		let AttnDKVArgs { g, kv_rrms, dkv, model_dim } = gradients;
		let config = self.config;
		if model_dim == 0 || tokens % self.metadata.DKV_ROWS != 0 || config.q_stride % 16 != 0 {
			return Err(ErrPack::new(TensorOpError::Other,
				"attention dKV requires a positive model width, full source tiles and 16-byte aligned Q rows"));
		}
		for (name, tensor, cols, dtype) in [
			("g", g, config.o_stride, DType::Bf16),
			("kv_rrms", kv_rrms, config.n_heads, DType::F32),
			("dkv", dkv, config.kv_stride, DType::Bf16),
		] {
			tensor_check::matrix_shape(OP, name, tensor, [Some(tokens), Some(cols)], &self.device, dtype)?;
		}
		let inputs = [args.q, args.kv, args.attn_temperature, saved_m, g, kv_rrms];
		if inputs.iter().any(|t| tensor_check::overlaps(dkv, t)) {
			return Err(ErrPack::new(TensorOpError::Other, "attention dKV requires a separate output"));
		}
		let [mut q, mut kv, mut temp, mut m, mut g, mut rrms] = inputs.map(Tensor::device_ptr);
		let mut out = dkv.device_ptr();
		let mut sqrt_model_dim = (model_dim as f64).sqrt() as f32;
		let mut window = args.window_size;
		let mut params = [
			(&raw mut tokens).cast(), (&raw mut q).cast(), (&raw mut kv).cast(),
			(&raw mut temp).cast(), (&raw mut m).cast(), (&raw mut g).cast(),
			(&raw mut rrms).cast(), (&raw mut out).cast(), (&raw mut sqrt_model_dim).cast(),
			(&raw mut window).cast(),
		];
		// SAFETY: The pointers and sizes match attn_dkv in templates/attn/kernel.cu.
		unsafe {
			target.launch(
				&self.device, &self.dkv, [tokens / self.metadata.DKV_ROWS, config.n_heads, 1],
				[self.metadata.THREADS_PER_BLOCK, 1, 1], self.metadata.DKV_SMEM_BYTES, &mut params,
			)
		}
	}

	fn reduce_sinks<'a, T: LaunchTarget<'a>>(
		&'a self, args: AttnKernelArgs<'a>, gradients: AttnDQArgs<'a>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		let mut tokens = args.q.size(0);
		let mut blocks = tokens / self.metadata.Q_PER_BLOCK;
		let [mut partials, mut g, mut grad, mut k, mut v] =
			[gradients.sink_partials, gradients.g, gradients.d_sinks, args.sink_k, args.sink_v].map(Tensor::device_ptr);
		let (mut master, mut momentum, mut lion) = match gradients.update_sinks {
			Some(opt) => (opt.master.device_ptr().ptr, opt.momentum.device_ptr().ptr, opt.params),
			None => (std::ptr::null_mut(), std::ptr::null_mut(), Lion { lr: 0., beta1: 0., beta2: 0., decay: 0. }),
		};
		let mut params = [
			(&raw mut blocks).cast(), (&raw mut tokens).cast(), (&raw mut partials).cast(), (&raw mut g).cast(),
			(&raw mut grad).cast(), (&raw mut k).cast(), (&raw mut v).cast(), (&raw mut master).cast(),
			(&raw mut momentum).cast(), (&raw mut lion).cast(),
		];
		// SAFETY: submit_dq validated all buffers. A null master disables updates.
		unsafe {
			target.launch(&self.device, &self.reduce_sinks,
				[self.config.learned_heads + self.config.n_heads, 1, 1], [32, 1, 1], 0, &mut params)
		}
	}

	fn reduce_temperature<'a, T: LaunchTarget<'a>>(
		&'a self, args: AttnKernelArgs<'a>, gradients: AttnDQArgs<'a>,
		update: Option<TemperatureLionArgs<'a>>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		let mut count = gradients.partials.shape()[1];
		let mut partials = gradients.partials.device_ptr().ptr;
		let mut dt = gradients.d_temperature.device_ptr().ptr;
		let mut temperature = args.attn_temperature.device_ptr().ptr;
		let (mut momentum, mut lion) = match update {
			Some(opt) => (opt.momentum.device_ptr().ptr, opt.params),
			None => (std::ptr::null_mut(), Lion { lr: 0., beta1: 0., beta2: 0., decay: 0. }),
		};
		// SAFETY: submit_dq validates the gradient buffers. add_backward_lion
		// validates momentum. A null momentum leaves temperatures unchanged.
		unsafe {
			target.launch(
				&self.device, &self.reduce_temperature, [self.config.n_heads, 1, 1], [32, 1, 1], 0,
				&mut [
					(&raw mut count).cast(), (&raw mut partials).cast(), (&raw mut dt).cast(),
					(&raw mut temperature).cast(), (&raw mut momentum).cast(), (&raw mut lion).cast(),
				],
			)
		}
	}

	fn submit<'a, T: LaunchTarget<'a>>(
		&'a self, args: AttnKernelArgs<'a>, gradients: Option<AttnReplayArgs<'a>>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		let seq_len = self.validate_args(args)?;
		let config = self.config;
		let AttnKernelArgs {
			q,
			gate_logits,
			kv,
			sink_k,
			sink_v,
			attn_temperature,
			out,
			saved_m,
			window_size,
		} = args;

		let mut seq_len_arg = seq_len;
		let mut q_ptr = unsafe { q.device_ptr().as_ptr::<c_void>() };
		let mut kv_ptr = unsafe { kv.device_ptr().as_ptr::<c_void>() };
		let mut sink_k_ptr = unsafe { sink_k.device_ptr().as_ptr::<c_void>() };
		let mut sink_v_ptr = unsafe { sink_v.device_ptr().as_ptr::<c_void>() };
		let mut attn_temperature_ptr = unsafe {
			attn_temperature.device_ptr().as_ptr::<c_void>()
		};
		let mut gate_ptr = unsafe { gate_logits.device_ptr().as_ptr::<c_void>() };
		let mut out_ptr = unsafe { out.device_ptr().as_ptr::<c_void>() };
		let mut m_ptr = match saved_m {
			Some(saved_m) => unsafe { saved_m.device_ptr().as_ptr::<c_void>() },
			None => std::ptr::null_mut::<c_void>(),
		};
		let mut window_size_arg = window_size;

		let mut raw_args = [
			(&raw mut seq_len_arg).cast::<c_void>(),
			(&raw mut q_ptr).cast::<c_void>(),
			(&raw mut kv_ptr).cast::<c_void>(),
			(&raw mut sink_k_ptr).cast::<c_void>(),
			(&raw mut sink_v_ptr).cast::<c_void>(),
			(&raw mut attn_temperature_ptr).cast::<c_void>(),
			(&raw mut gate_ptr).cast::<c_void>(),
			(&raw mut out_ptr).cast::<c_void>(),
			(&raw mut m_ptr).cast::<c_void>(),
			(&raw mut window_size_arg).cast::<c_void>(),
		];
		// Replay takes Kernel::Replay by value in place of the saved_m output.
		let mut replay_ptrs;
		let kernel = if let Some(AttnReplayArgs { da, g, dqg }) = gradients {
			const OP: &str = "attention replay";
			let shape = [Some(seq_len), Some(config.o_stride)];
			tensor_check::matrix_shape(OP, "da", da, shape, &self.device, DType::Bf16)?;
			tensor_check::matrix_shape(OP, "g", g, shape, &self.device, DType::Bf16)?;
			tensor_check::matrix_shape(OP, "dqg", dqg, [Some(seq_len), Some(config.q_stride + config.n_heads)], &self.device, DType::Bf16)?;
			if saved_m.is_some() {
				return Err(ErrPack::new(TensorOpError::Other, "attention replay does not write saved_m"));
			}
			let outputs = [out, g, dqg];
			let inputs = [q, gate_logits, kv, sink_k, sink_v, attn_temperature];
			for (i, &dst) in outputs.iter().enumerate() {
				let in_place = std::ptr::eq(dst, g) && dst.device_ptr() == da.device_ptr();
				if (!in_place && tensor_check::overlaps(dst, da))
					|| inputs.iter().chain(&outputs[..i]).any(|t| tensor_check::overlaps(dst, t)) {
					return Err(ErrPack::new(TensorOpError::Other, "attention replay requires disjoint outputs"));
				}
			}
			replay_ptrs = [da, g, dqg].map(|t| t.device_ptr().ptr);
			raw_args[8] = (&raw mut replay_ptrs).cast();
			&self.replay
		} else {
			&self.kernel
		};
		unsafe {
			target.launch(
				&self.device, kernel,
				[seq_len / self.metadata.Q_PER_BLOCK, config.head_group_cnt(), 1],
				[self.metadata.THREADS_PER_BLOCK, 1, 1],
				self.metadata.SMEM_BYTES,
				&mut raw_args,
			)
		}
	}
}

//--------------------------------------------------------------------------------------------------
