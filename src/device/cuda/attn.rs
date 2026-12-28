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

use super::graph::{Direct, GraphKernel, LaunchTarget};
use super::{CudaDevice, cuda_shim::CudaKernel, kernel_build, tensor_check};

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
		if self.head_dim == 0 {
			1
		} else {
			(128 / self.head_dim).max(1)
		}
	}

	pub fn head_group_cnt(self) -> usize {
		self.n_heads / self.heads_per_kernel()
	}

	pub fn head_group_dim(self) -> usize {
		self.heads_per_kernel() * self.head_dim
	}

	pub fn n_ops(self, seq_len: usize, window_size: usize) -> f64 {
		#[allow(clippy::cast_precision_loss)]
		let attended_tokens_per_query = if window_size > 0 {
			(window_size as f64) + 1.0
		} else {
			(seq_len as f64) / 2.0 + 0.5
		};

		#[allow(clippy::cast_precision_loss)]
		{
			4.0 * ((self.learned_heads * self.head_dim) as f64) * (seq_len as f64) * attended_tokens_per_query
		}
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
		if (self.head_group_dim() * std::mem::size_of::<i8>()) % 128 != 0 {
			cold_path();
			diag.add_error(format!(
				"attention kernel config requires heads_per_kernel * head_dim to be 128B aligned, got {}",
				self.head_group_dim(),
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
		self.launcher.submit(args, target)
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

pub struct AttnKernelArgs<'a> {
	/// Shape: `[seq_len, HEAD_DIM * learned_heads]`.
	pub q: &'a Tensor,
	/// BF16 logits [seq_len, n_heads] from the current input.
	pub gate_logits: &'a Tensor,

	/// Shape: `[seq_len, HEAD_DIM * (learned_heads + N_HEADS)]`.
	pub kv: &'a Tensor,

	/// Per-head RMS-normalized keys, quantized at ×16. Shape: `[learned_heads, HEAD_DIM]`.
	pub sink_k: &'a Tensor,

	/// Per-head RMS-normalized values, quantized at ×8. Shape: `[N_HEADS, HEAD_DIM]`.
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

// This struct should only contain items where the source of truth naturally is the C++ CUDA code.
// We don't want to mirror these values in Rust and so will transfer them via the meta.json file.
#[derive(Deserialize)]
pub struct AttnLauncherMetadata {
	pub THREADS_PER_BLOCK: usize,
	pub SMEM_BYTES: usize,
	pub Q_PER_BLOCK: usize,
}

struct AttnKernelLauncher {
	device: Rc<CudaDevice>,
	config: AttnKernelConfig,
	metadata: AttnLauncherMetadata,
	kernel: CudaKernel,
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

		Ok(Self { device, config, metadata, kernel })
	}

	fn submit<'a, T: LaunchTarget<'a>>(
		&'a self, args: AttnKernelArgs<'a>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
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
		unsafe {
			target.launch(
				&self.device, &self.kernel,
				[seq_len / self.metadata.Q_PER_BLOCK, config.head_group_cnt(), 1],
				[self.metadata.THREADS_PER_BLOCK, 1, 1],
				self.metadata.SMEM_BYTES,
				&mut raw_args,
			)
		}
	}
}

//--------------------------------------------------------------------------------------------------
