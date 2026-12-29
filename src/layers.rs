//! Per-layer parameters and launches. Kernels and workspace are shared across depth.

use std::path::Path;
use std::rc::Rc;

use x17ai::Diagnostics;
use x17ai::device::cuda::graph::{CudaGraph, Node};
use x17ai::device::cuda::{CudaDevice, attn, gemm};
use x17ai::dtype::DType;
use x17ai::tensor::Tensor;

use super::{
	ATTN_OUT_I8_SCALE, ATTN_WIDTH, FIXED_I8_SCALE, F_WIDTH, HEAD_DIM, N_HEADS, WINDOW_SIZE,
	create_attn_kernel, create_attn_kv_kernel,
	create_ffn_df_kernel, create_ffn_dw_f_kernel, create_ffn_dw_y_kernel, create_ffn_dx_kernel,
	create_ffn_f_kernel, create_ffn_y_kernel, create_i8_projection_kernel, invalid_data,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct AttnLayer {
	q: Tensor,
	gate: Tensor,
	kv: Tensor,
	y: Tensor,
	sinks_k: Tensor,
	sinks_v: Tensor,
	temperature: Tensor,
}

pub struct FfnLayer {
	f: Tensor,
	y: Tensor,
}

pub struct AttnKernels {
	pub q: gemm::GemmKernel<gemm::ScaleEpilogue>,
	pub gate: gemm::GemmKernel<gemm::ScaleEpilogue>,
	pub kv: gemm::GemmKernel<gemm::RMSNormEpilogue>,
	pub attention: attn::AttnKernel,
	pub y: gemm::GemmKernel<gemm::ScaleEpilogue>,
}

pub struct FfnKernels {
	pub f: gemm::GemmKernel<gemm::GeGluEpilogue>,
	pub y: gemm::GemmKernel<gemm::ScaleEpilogue>,
}

pub struct AttnScratch {
	pub q: Tensor,
	pub gate_logits: Tensor,
	pub kv: Tensor,
	pub out: Tensor, // attn output before final projection
}

pub struct FfnScratch {
	pub f: Tensor,
}

/// One workspace for replay and both weight gradients. No FFN optimizer yet.
pub struct FfnBackward {
	dw_y_kernel: gemm::GemmKernel<gemm::WeightGradEpilogue>,
	df_kernel: gemm::GemmKernel<gemm::GeGluEpilogue>,
	dw_f_kernel: gemm::GemmKernel<gemm::WeightGradEpilogue>,
	dx_kernel: gemm::GemmKernel<gemm::ScaleEpilogue>,
	pub dw_y: Tensor,
	pub dw_f: Tensor,
	pub factors_or_dz: Tensor,
}

impl FfnBackward {
	pub fn new(device: &Rc<CudaDevice>, dim: usize, tokens: usize, diag: &mut Diagnostics) -> Result<Self> {
		Ok(Self {
			dw_y_kernel: create_ffn_dw_y_kernel(device.clone(), dim, F_WIDTH, diag)?,
			df_kernel: create_ffn_df_kernel(device.clone(), dim, F_WIDTH, diag)?,
			dw_f_kernel: create_ffn_dw_f_kernel(device.clone(), 2 * F_WIDTH, dim, diag)?,
			dx_kernel: create_ffn_dx_kernel(device.clone(), 2 * F_WIDTH, dim, diag)?,
			dw_y: Tensor::new_empty(&[dim, F_WIDTH], DType::F32, device.clone())?,
			dw_f: Tensor::new_empty(&[2 * F_WIDTH, dim], DType::F32, device.clone())?,
			factors_or_dz: Tensor::new_empty(&[tokens, 2 * F_WIDTH], DType::E4m3, device.clone())?,
		})
	}
}

/// Retained per attention layer for the backward pass.
pub struct AttnCache {
	/// Pinned host copy of the INT8 attention result before projection.
	pub host_out: Tensor,
	pub kv_rrms: Tensor,
	pub saved_m: Tensor,
}

pub fn load_tensor(
	dir: &Path,
	name: &str,
	device: &Rc<CudaDevice>,
	shape: [usize; 2],
	dtype: DType,
) -> Result<Tensor> {
	let path = dir.join(format!("{name}.safetensors"));
	let tensor = Tensor::from_safetensors_file(&path, device.clone())
		.map_err(|e| invalid_data(format!("{}: {e}", path.display())))?;
	if tensor.shape() != shape || tensor.dtype() != dtype {
		return Err(invalid_data(format!(
			"{}: expected {shape:?} {dtype}, got {:?} {}",
			path.display(),
			tensor.shape(),
			tensor.dtype(),
		))
		.into());
	}
	Ok(tensor)
}

impl AttnKernels {
	pub fn new(
		device: &Rc<CudaDevice>,
		dim: usize,
		heads: usize,
		diag: &mut Diagnostics,
	) -> Result<Self> {
		let q = heads * HEAD_DIM;
		let kv = q + ATTN_WIDTH;
		Ok(Self {
			q: create_i8_projection_kernel(
				device.clone(), "attn_q_fwd", dim, q, FIXED_I8_SCALE, DType::Int8, diag,
			)?,
			gate: create_i8_projection_kernel(
				device.clone(), "attn_gate_fwd", dim, N_HEADS, FIXED_I8_SCALE, DType::Bf16, diag,
			)?,
			kv: create_attn_kv_kernel(device.clone(), dim, kv, heads, diag)?,
			attention: create_attn_kernel(device.clone(), q, kv, heads, diag)?,
			y: create_i8_projection_kernel(
				device.clone(), "attn_y_fwd", ATTN_WIDTH, dim, ATTN_OUT_I8_SCALE, DType::E4m3, diag,
			)?,
		})
	}
}

impl FfnKernels {
	pub fn new(device: &Rc<CudaDevice>, dim: usize, diag: &mut Diagnostics) -> Result<Self> {
		Ok(Self {
			f: create_ffn_f_kernel(device.clone(), dim, 2 * F_WIDTH, diag)?,
			y: create_ffn_y_kernel(device.clone(), dim, F_WIDTH, diag)?,
		})
	}
}

impl AttnLayer {
	/// Load the seven files in layer_N/attn. Only learned heads have Q and K.
	pub fn load(dir: &Path, device: &Rc<CudaDevice>, dim: usize, heads: usize) -> Result<Self> {
		let i8 = |name, shape| load_tensor(dir, name, device, shape, DType::Int8);
		let q_width = heads * HEAD_DIM;
		Ok(Self {
			q: i8("q", [q_width, dim])?,
			gate: i8("gate", [N_HEADS, dim])?,
			kv: i8("kv", [q_width + ATTN_WIDTH, dim])?,
			y: i8("y", [dim, ATTN_WIDTH])?,
			sinks_k: i8("sinks_k", [heads, HEAD_DIM])?,
			sinks_v: i8("sinks_v", [N_HEADS, HEAD_DIM])?,
			temperature: load_tensor(dir, "temperature", device, [N_HEADS, 1], DType::F32)?,
		})
	}

	/// Q, gate and KV read the same input and write disjoint buffers.
	pub fn add_forward<'a>(
		&'a self,
		graph: &mut CudaGraph<'a>,
		kernels: &'a AttnKernels,
		x: &'a Tensor,
		scratch: &'a AttnScratch,
		cache: &'a AttnCache,
		y: &'a Tensor,
		deps: &[Node],
		previous_download: Option<Node>,
	) -> Result<(Node, Node)> {
		let q = graph.add_kernel(
			&kernels.q,
			gemm::GemmArgs {
				a: x,
				b: &self.q,
				c: &scratch.q,
				extra: gemm::NoExtraArgs::new(),
			},
			deps,
		)?;
		let gate = graph.add_kernel(
			&kernels.gate,
			gemm::GemmArgs {
				a: x,
				b: &self.gate,
				c: &scratch.gate_logits,
				extra: gemm::NoExtraArgs::new(),
			},
			deps,
		)?;
		let kv = graph.add_kernel(
			&kernels.kv,
			gemm::GemmArgs {
				a: x,
				b: &self.kv,
				c: &scratch.kv,
				extra: gemm::RMSNormExtraArgs::new(&cache.kv_rrms),
			},
			deps,
		)?;
		let mut wait_for = vec![q, gate, kv];
		wait_for.extend(previous_download);
		let attention = graph.add_kernel(
			&kernels.attention,
			attn::AttnKernelArgs {
				q: &scratch.q,
				gate_logits: &scratch.gate_logits,
				kv: &scratch.kv,
				sink_k: &self.sinks_k,
				sink_v: &self.sinks_v,
				attn_temperature: &self.temperature,
				out: &scratch.out,
				saved_m: Some(&cache.saved_m),
				window_size: WINDOW_SIZE,
			},
			// Only attention overwrites scratch.out. All three projections can start earlier.
			&wait_for,
		)?;
		let projected = self.add_output_projection(graph, kernels, &scratch.out, y, attention)?;
		Ok((attention, projected))
	}

	pub fn add_output_projection<'a>(
		&'a self,
		graph: &mut CudaGraph<'a>,
		kernels: &'a AttnKernels,
		out: &'a Tensor,
		y: &'a Tensor,
		attention: Node,
	) -> Result<Node> {
		let y_args = gemm::GemmArgs {
			a: out,
			b: &self.y,
			c: y,
			extra: gemm::NoExtraArgs::new(),
		};
		Ok(graph.add_kernel(&kernels.y, y_args, &[attention])?)
	}
}

impl FfnLayer {
	/// Load the two files in layer_N/ffn.
	pub fn load(dir: &Path, device: &Rc<CudaDevice>, dim: usize) -> Result<Self> {
		Ok(Self {
			f: load_tensor(dir, "f", device, [2 * F_WIDTH, dim], DType::Int8)?,
			y: load_tensor(dir, "y", device, [dim, F_WIDTH], DType::Int8)?,
		})
	}

	/// Pass a backvec only when recomputing GeGLU for backward.
	fn add_geglu<'a>(
		&'a self,
		graph: &mut CudaGraph<'a>,
		kernels: &'a FfnKernels,
		x: &'a Tensor,
		scratch: &'a FfnScratch,
		backvec: Option<&'a Tensor>,
		deps: &[Node],
	) -> Result<Node> {
		Ok(graph.add_kernel(
			&kernels.f,
			gemm::GemmArgs {
				a: x,
				b: &self.f,
				c: &scratch.f,
				extra: gemm::GeGluExtraArgs { backvec },
			},
			deps,
		)?)
	}

	pub fn add_forward<'a>(
		&'a self,
		graph: &mut CudaGraph<'a>,
		kernels: &'a FfnKernels,
		x: &'a Tensor,
		scratch: &'a FfnScratch,
		y: &'a Tensor,
		backvec: Option<&'a Tensor>,
		deps: &[Node],
	) -> Result<Node> {
		let f = self.add_geglu(graph, kernels, x, scratch, backvec, deps)?;
		let y_args = gemm::GemmArgs {
			a: &scratch.f,
			b: &self.y,
			c: y,
			extra: gemm::NoExtraArgs::new(),
		};
		Ok(graph.add_kernel(&kernels.y, y_args, &[f])?)
	}

	/// Replace dY with dX at its existing per-token scale. Wait for both
	/// returned nodes before reusing the gradient scale or replay workspace.
	pub fn add_backward<'a>(
		&'a self,
		graph: &mut CudaGraph<'a>,
		kernels: &'a FfnKernels,
		scratch: &'a FfnScratch,
		bwd: &'a FfnBackward,
		x: &'a Tensor,
		dy: &'a Tensor,
		grad_scale: &'a Tensor,
		deps: &[Node],
	) -> Result<[Node; 2]> {
		let dz = &bwd.factors_or_dz;
		let replay = self.add_geglu(graph, kernels, x, scratch, Some(dz), deps)?;
		let dw_y = graph.add_kernel(&bwd.dw_y_kernel, gemm::GemmArgs {
			a: dy, b: &scratch.f, c: &bwd.dw_y,
			extra: gemm::WeightGradExtraArgs { grad_scale },
		}, &[replay])?;
		// Each dF tile preloads its own factors before overwriting them.
		// Both dZ consumers undo its fixed storage scale in their epilogues.
		let df = graph.add_kernel(&bwd.df_kernel, gemm::GemmArgs {
			a: dy, b: &self.y, c: dz,
			extra: gemm::GeGluExtraArgs { backvec: Some(dz) },
		}, &[replay])?;
		let dw_f = graph.add_kernel(&bwd.dw_f_kernel, gemm::GemmArgs {
			a: dz, b: x, c: &bwd.dw_f,
			extra: gemm::WeightGradExtraArgs { grad_scale },
		}, &[df])?;
		// dX may run alongside dW_f once both readers of dY have finished.
		let dx = graph.add_kernel(&bwd.dx_kernel, gemm::GemmArgs {
			a: dz, b: &self.f, c: dy,
			extra: gemm::NoExtraArgs::new(),
		}, &[df, dw_y])?;
		Ok([dx, dw_f])
	}
}
