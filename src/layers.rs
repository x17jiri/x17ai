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
	create_attn_da_kernel, create_attn_dw_y_kernel, create_attn_kernel, create_attn_kv_kernel,
	create_ffn_df_kernel, create_ffn_dw_f_kernel, create_ffn_dw_y_kernel, create_ffn_dx_kernel,
	create_ffn_f_kernel, create_ffn_y_kernel, create_i8_projection_kernel, invalid_data,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct AttnLayer {
	q: Tensor,
	gate: Tensor,
	kv: Tensor,
	pub y: Tensor,
	pub y_optimizer: Option<LionState>,
	sinks_k: Tensor,
	sinks_v: Tensor,
	pub temperature: Tensor,
}

pub struct LionState {
	pub remainder: Tensor,
	pub momentum: Tensor,
}

impl LionState {
	pub fn load(dir: &Path, prefix: &str, device: &Rc<CudaDevice>, shape: [usize; 2]) -> Result<Self> {
		let load = |name, dtype| load_tensor(dir, &format!("{prefix}{name}"), device, shape, dtype);
		Ok(Self {
			remainder: load("remainder", DType::Int16)?,
			momentum: load("momentum", DType::Bf16)?,
		})
	}

	pub fn args<'a>(&'a self, grad_scale: &'a Tensor) -> gemm::LionExtraArgs<'a> {
		gemm::LionExtraArgs {
			grad_scale, remainder: &self.remainder, momentum: &self.momentum, params: super::LION,
		}
	}
}

pub struct FfnOptimizer {
	pub f: LionState,
	pub y: LionState,
}

pub struct FfnLayer {
	pub f: Tensor,
	pub y: Tensor,
	pub optimizer: Option<FfnOptimizer>,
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

pub struct AttnProjectionBackward {
	da_kernel: gemm::GemmKernel<gemm::ScaleEpilogue>,
	dw_y_kernel: gemm::GemmKernel<gemm::LionEpilogue>,
}

impl AttnProjectionBackward {
	pub fn new(device: &Rc<CudaDevice>, dim: usize, diag: &mut Diagnostics) -> Result<Self> {
		Ok(Self {
			da_kernel: create_attn_da_kernel(device.clone(), dim, diag)?,
			dw_y_kernel: create_attn_dw_y_kernel(device.clone(), dim, diag)?,
		})
	}
}

/// Reusable FFN backward kernels and scratch. Lion state belongs to the layer.
pub struct FfnBackward {
	dw_y_kernel: gemm::GemmKernel<gemm::LionEpilogue>,
	df_kernel: gemm::GemmKernel<gemm::GeGluEpilogue>,
	dw_f_kernel: gemm::GemmKernel<gemm::LionEpilogue>,
	dx_kernel: gemm::GemmKernel<gemm::ScaleEpilogue>,
	pub factors_or_dz: Tensor,
}

impl FfnBackward {
	pub fn new(device: &Rc<CudaDevice>, dim: usize, tokens: usize, diag: &mut Diagnostics) -> Result<Self> {
		Ok(Self {
			dw_y_kernel: create_ffn_dw_y_kernel(device.clone(), dim, F_WIDTH, diag)?,
			df_kernel: create_ffn_df_kernel(device.clone(), dim, F_WIDTH, diag)?,
			dw_f_kernel: create_ffn_dw_f_kernel(device.clone(), 2 * F_WIDTH, dim, diag)?,
			dx_kernel: create_ffn_dx_kernel(device.clone(), 2 * F_WIDTH, dim, diag)?,
			factors_or_dz: Tensor::new_empty(&[tokens, 2 * F_WIDTH], DType::E4m3, device.clone())?,
		})
	}
}

/// Retained per attention layer for the backward pass.
pub struct AttnCache {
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
	pub fn load(dir: &Path, device: &Rc<CudaDevice>, dim: usize, heads: usize, train: bool) -> Result<Self> {
		let i8 = |name, shape| load_tensor(dir, name, device, shape, DType::Int8);
		let q_width = heads * HEAD_DIM;
		let y_shape = [dim, ATTN_WIDTH];
		let y_optimizer = if train {
			let state = dir.join("lion");
			if !state.is_dir() {
				return Err(invalid_data(format!(
					"Missing {}. Run python init_model.py --add-attn-lion for this model", state.display(),
				)).into());
			}
			Some(LionState::load(&state, "y_", device, y_shape)?)
		} else {
			None
		};
		Ok(Self {
			q: i8("q", [q_width, dim])?,
			gate: i8("gate", [N_HEADS, dim])?,
			kv: i8("kv", [q_width + ATTN_WIDTH, dim])?,
			y: i8("y", y_shape)?,
			y_optimizer,
			sinks_k: i8("sinks_k", [heads, HEAD_DIM])?,
			sinks_v: i8("sinks_v", [N_HEADS, HEAD_DIM])?,
			temperature: load_tensor(dir, "temperature", device, [N_HEADS, 1], DType::F32)?,
		})
	}

	pub fn attention_args<'a>(
		&'a self, scratch: &'a AttnScratch, saved_m: Option<&'a Tensor>,
	) -> attn::AttnKernelArgs<'a> {
		attn::AttnKernelArgs {
			q: &scratch.q,
			gate_logits: &scratch.gate_logits,
			kv: &scratch.kv,
			sink_k: &self.sinks_k,
			sink_v: &self.sinks_v,
			attn_temperature: &self.temperature,
			out: &scratch.out,
			saved_m,
			window_size: WINDOW_SIZE,
		}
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
			self.attention_args(scratch, Some(&cache.saved_m)),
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

	/// Read W_y before Lion updates it. Replay consumes dA at dY's token scale
	/// and regenerates the gated INT8 input needed by the weight reduction.
	/// Return the replay node so dQ and dKV can run alongside the weight update.
	pub fn add_output_backward<'a>(
		&'a self,
		graph: &mut CudaGraph<'a>,
		kernels: &'a AttnKernels,
		bwd: &'a AttnProjectionBackward,
		scratch: &'a AttnScratch,
		dy: &'a Tensor,
		gradients: attn::AttnReplayArgs<'a>,
		dy_ready: Node,
	) -> Result<Node> {
		let opt = self.y_optimizer.as_ref()
			.ok_or_else(|| invalid_data("attention output backward requires Lion state".into()))?;
		let grad_scale = gradients.scale;
		let da_done = graph.add_kernel(&bwd.da_kernel, gemm::GemmArgs {
			a: dy, b: &self.y, c: gradients.da, extra: gemm::NoExtraArgs::new(),
		}, &[dy_ready])?;
		let replay = kernels.attention.add_replay(
			graph, self.attention_args(scratch, None), gradients, &[da_done],
		)?;
		graph.add_kernel(&bwd.dw_y_kernel, gemm::GemmArgs {
			a: dy, b: &scratch.out, c: &self.y, extra: opt.args(grad_scale),
		}, &[replay])?;
		Ok(replay)
	}
}

impl FfnLayer {
	pub fn load(dir: &Path, device: &Rc<CudaDevice>, dim: usize, train: bool) -> Result<Self> {
		let f_shape = [2 * F_WIDTH, dim];
		let y_shape = [dim, F_WIDTH];
		let optimizer = if train {
			let state = dir.join("lion");
			if !state.is_dir() {
				return Err(invalid_data(format!(
					"Missing {}. Run python init_model.py --add-ffn-lion for this model", state.display(),
				)).into());
			}
			Some(FfnOptimizer {
				f: LionState::load(&state, "f_", device, f_shape)?,
				y: LionState::load(&state, "y_", device, y_shape)?,
			})
		} else {
			None
		};
		Ok(Self {
			f: load_tensor(dir, "f", device, f_shape, DType::Int8)?,
			y: load_tensor(dir, "y", device, y_shape, DType::Int8)?,
			optimizer,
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

	/// Replace dY with dX at its existing scale and update both weights in place.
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
	) -> Result<Node> {
		let opt = self.optimizer.as_ref().ok_or_else(|| invalid_data("FFN backward requires Lion state".into()))?;
		let dz = &bwd.factors_or_dz;
		let replay = self.add_geglu(graph, kernels, x, scratch, Some(dz), deps)?;
		// Read W_y before updating it. Each dF tile preloads its factors before overwriting them.
		let df = graph.add_kernel(&bwd.df_kernel, gemm::GemmArgs {
			a: dy, b: &self.y, c: dz,
			extra: gemm::GeGluExtraArgs { backvec: Some(dz) },
		}, &[replay])?;
		let dw_y = graph.add_kernel(&bwd.dw_y_kernel, gemm::GemmArgs {
			a: dy, b: &scratch.f, c: &self.y, extra: opt.y.args(grad_scale),
		}, &[df])?;
		// dX overwrites dY after its last reader and consumes the old W_f.
		let dx = graph.add_kernel(&bwd.dx_kernel, gemm::GemmArgs {
			a: dz, b: &self.f, c: dy,
			extra: gemm::NoExtraArgs::new(),
		}, &[dw_y])?;
		Ok(graph.add_kernel(&bwd.dw_f_kernel, gemm::GemmArgs {
			a: dz, b: x, c: &self.f, extra: opt.f.args(grad_scale),
		}, &[dx])?)
	}
}
