//! Per-layer parameters and launches. Kernels and workspace are shared across depth.

use std::path::Path;
use std::rc::Rc;

use x17ai::Diagnostics;
use x17ai::device::cpu::CPUDevice;
use x17ai::device::cuda::graph::{CudaGraph, Node};
use x17ai::device::cuda::{CudaDevice, attn, gemm};
use x17ai::dtype::DType;
use x17ai::tensor::Tensor;

use super::{
	ATTN_OUT_I8_SCALE, ATTN_WIDTH, FIXED_I8_SCALE, F_WIDTH, HEAD_DIM, N_HEADS,
	create_attn_da_kernel, create_attn_dw_y_kernel, create_attn_kernel, create_attn_kv_kernel,
	create_ffn_df_kernel, create_ffn_dw_y_kernel, create_ffn_f_kernel, create_ffn_y_kernel,
	create_i8_projection_kernel, create_input_dw_kernel, create_input_dx_kernel, invalid_data,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct AttnLayer {
	window_size: usize,
	pub qg: Tensor,
	q: Tensor,
	gate: Tensor,
	pub kv: Tensor,
	pub y: Tensor,
	pub optimizer: Option<AttnOptimizer>,
	pub sinks_k: Tensor,
	pub sinks_v: Tensor,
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

	pub fn args<'a>(&'a self, grad_scale: Option<&'a Tensor>) -> gemm::LionExtraArgs<'a> {
		gemm::LionExtraArgs {
			grad_scale, remainder: &self.remainder, momentum: &self.momentum, params: super::LION,
		}
	}
}

pub struct AttnOptimizer {
	pub qg: LionState,
	pub sink_master: Tensor,
	pub sink_momentum: Tensor,
	pub temperature_momentum: Tensor,
	pub kv: LionState,
	pub y: LionState,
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

/// The graph fuses both weight updates. The standalone runner exports FP32 dW.
pub struct AttnInputBackward<E: gemm::GemmEpilogue> {
	pub dx_qg: gemm::GemmKernel<gemm::ScaleEpilogue>,
	pub dx_kv: gemm::GemmKernel<gemm::ScaleEpilogue<true>>,
	pub dw_qg: gemm::GemmKernel<E>,
	pub dw_kv: gemm::GemmKernel<E>,
}

impl<E: gemm::GemmEpilogue<Config = gemm::ScaleConfig>> AttnInputBackward<E> {
	pub fn new(device: &Rc<CudaDevice>, dim: usize, heads: usize, diag: &mut Diagnostics) -> Result<Self> {
		let q = heads * HEAD_DIM;
		let kv = q + ATTN_WIDTH;
		Ok(Self {
			dx_qg: create_input_dx_kernel(device.clone(), "attn_d_x_qg", q + N_HEADS, dim, diag)?,
			dx_kv: create_input_dx_kernel(device.clone(), "attn_d_x_kv", kv, dim, diag)?,
			dw_qg: create_input_dw_kernel(device.clone(), "attn_d_qg_weights", q + N_HEADS, dim, diag)?,
			dw_kv: create_input_dw_kernel(device.clone(), "attn_d_kv_weights", kv, dim, diag)?,
		})
	}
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
			dw_f_kernel: create_input_dw_kernel(device.clone(), "ffn_d_f_weights", 2 * F_WIDTH, dim, diag)?,
			dx_kernel: create_input_dx_kernel(device.clone(), "ffn_d_x", 2 * F_WIDTH, dim, diag)?,
			factors_or_dz: Tensor::new_empty(&[tokens, 2 * F_WIDTH], DType::Bf16, device.clone())?,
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

/// Keep independent files and forward views, but give both backward GEMMs one matrix.
pub fn load_qg(
	device: &Rc<CudaDevice>, q_path: &Path, gate_path: &Path,
) -> Result<(Tensor, Tensor, Tensor)> {
	let q = Tensor::from_safetensors_file(q_path, CPUDevice::new())?;
	let gate = Tensor::from_safetensors_file(gate_path, CPUDevice::new())?;
	let &[rows, dim] = q.shape() else {
		return Err(invalid_data("Q must be a matrix".into()).into());
	};
	if q.dtype() != gate.dtype() || gate.shape() != [N_HEADS, dim] {
		return Err(invalid_data(format!("incompatible Q and gate files {} and {}", q_path.display(), gate_path.display())).into());
	}
	let packed = Tensor::new_empty(&[rows + N_HEADS, dim], q.dtype(), device.clone())?;
	let prefix = packed.rows(0..rows)?;
	let suffix = packed.rows(rows..rows + N_HEADS)?;
	prefix.copy_from_cpu(&q)?;
	suffix.copy_from_cpu(&gate)?;
	Ok((packed, prefix, suffix))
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
	pub fn load(
		dir: &Path, device: &Rc<CudaDevice>, dim: usize, heads: usize, window_size: usize, train: bool,
	) -> Result<Self> {
		let i8 = |name, shape| load_tensor(dir, name, device, shape, DType::Int8);
		let q_width = heads * HEAD_DIM;
		let y_shape = [dim, ATTN_WIDTH];
		let (qg, q, gate) = load_qg(device, &dir.join("q.safetensors"), &dir.join("gate.safetensors"))?;
		if q.shape() != [q_width, dim] || q.dtype() != DType::Int8 {
			return Err(invalid_data("unexpected Q and gate weights".into()).into());
		}
		let optimizer = if train {
			let state = dir.join("lion");
			if !state.join("temperature_momentum.safetensors").is_file() {
				return Err(invalid_data(format!(
					"Missing temperature momentum in {}. Run python init_model.py --add-attn-lion for this model", state.display(),
				)).into());
			}
			for name in ["q", "gate", "kv", "y"] {
				if state.join(format!("{name}_remainder.safetensors")).is_file() {
					continue;
				}
				return Err(invalid_data(format!(
					"Missing {name} Lion state in {}. Run python init_model.py --add-attn-lion for this model", state.display(),
				)).into());
			}
			let packed = |kind, dtype| -> Result<Tensor> {
				let (t, _, _) = load_qg(device, &state.join(format!("q_{kind}.safetensors")),
					&state.join(format!("gate_{kind}.safetensors")))?;
				if t.shape() != qg.shape() || t.dtype() != dtype {
					return Err(invalid_data(format!("invalid Q and gate {kind}")).into());
				}
				Ok(t)
			};
			let sinks = [heads + N_HEADS, HEAD_DIM];
			Some(AttnOptimizer {
				qg: LionState {
					remainder: packed("remainder", DType::Int16)?,
					momentum: packed("momentum", DType::Bf16)?,
				},
				sink_master: load_tensor(&state, "sinks_master", device, sinks, DType::F32)?,
				sink_momentum: load_tensor(&state, "sinks_momentum", device, sinks, DType::Bf16)?,
				temperature_momentum: load_tensor(&state, "temperature_momentum", device, [N_HEADS, 1], DType::Bf16)?,
				kv: LionState::load(&state, "kv_", device, [q_width + ATTN_WIDTH, dim])?,
				y: LionState::load(&state, "y_", device, y_shape)?,
			})
		} else {
			None
		};
		Ok(Self {
			window_size, qg, q, gate,
			kv: i8("kv", [q_width + ATTN_WIDTH, dim])?,
			y: i8("y", y_shape)?,
			optimizer,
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
			window_size: self.window_size,
		}
	}

	/// Forward and replay share the three independent projections. Only
	/// forward saves the normalization multipliers used by dKV.
	pub fn add_input_projections<'a>(
		&'a self,
		graph: &mut CudaGraph<'a>,
		kernels: &'a AttnKernels,
		x: &'a Tensor,
		scratch: &'a AttnScratch,
		kv_rrms: Option<&'a Tensor>,
		deps: &[Node],
	) -> Result<[Node; 3]> {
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
				extra: gemm::RMSNormExtraArgs { rrms: kv_rrms },
			},
			deps,
		)?;
		Ok([q, gate, kv])
	}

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
		let projections = self.add_input_projections(graph, kernels, x, scratch, Some(&cache.kv_rrms), deps)?;
		let mut wait_for = Vec::from(projections);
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

	/// Read W_y before Lion updates it. Replay consumes full-magnitude BF16 dA
	/// and regenerates the gated INT8 input needed by the weight reduction.
	/// Return the replay and update nodes. The update is the last reader of A and dY.
	pub fn add_output_backward<'a>(
		&'a self,
		graph: &mut CudaGraph<'a>,
		kernels: &'a AttnKernels,
		bwd: &'a AttnProjectionBackward,
		scratch: &'a AttnScratch,
		dy: &'a Tensor,
		gradients: attn::AttnReplayArgs<'a>,
		dy_ready: Node,
		[q, gate, kv]: [Node; 3],
	) -> Result<(Node, Node)> {
		let opt = self.optimizer.as_ref()
			.ok_or_else(|| invalid_data("attention output backward requires Lion state".into()))?;
		let da_done = graph.add_kernel(&bwd.da_kernel, gemm::GemmArgs {
			a: dy, b: &self.y, c: gradients.da, extra: gemm::NoExtraArgs::new(),
		}, &[dy_ready])?;
		let replay = kernels.attention.add_replay(
			graph, self.attention_args(scratch, None), gradients, &[da_done, q, gate, kv],
		)?;
		let updated = graph.add_kernel(&bwd.dw_y_kernel, gemm::GemmArgs {
			a: dy, b: &scratch.out, c: &self.y, extra: opt.y.args(None),
		}, &[replay])?;
		Ok((replay, updated))
	}

	/// The output update must finish reading dY before dX overwrites it.
	/// Each Lion writer waits until its own dX product has read the old weights.
	pub fn add_input_backward<'a>(
		&'a self,
		graph: &mut CudaGraph<'a>,
		bwd: &'a AttnInputBackward<gemm::LionEpilogue>,
		x: &'a Tensor,
		(dqg, q_ready): (&'a Tensor, Node),
		(dkv, kv_ready): (&'a Tensor, Node),
		(dx, output_updated): (&'a Tensor, Node),
	) -> Result<[Node; 2]> {
		let opt = self.optimizer.as_ref()
			.ok_or_else(|| invalid_data("attention input backward requires Lion state".into()))?;
		let dx_qg = graph.add_kernel(&bwd.dx_qg, gemm::GemmArgs {
			a: dqg, b: &self.qg, c: dx, extra: gemm::NoExtraArgs::new(),
		}, &[q_ready, output_updated])?;
		let dw_qg = graph.add_kernel(&bwd.dw_qg, gemm::GemmArgs {
			a: dqg, b: x, c: &self.qg, extra: opt.qg.args(None),
		}, &[dx_qg])?;
		// The Q and gate terms are already in dX. Add the KV term in the epilogue.
		let dx_kv = graph.add_kernel(&bwd.dx_kv, gemm::GemmArgs {
			a: dkv, b: &self.kv, c: dx, extra: gemm::NoExtraArgs::new(),
		}, &[kv_ready, dx_qg])?;
		let dw_kv = graph.add_kernel(&bwd.dw_kv, gemm::GemmArgs {
			a: dkv, b: x, c: &self.kv, extra: opt.kv.args(None),
		}, &[dx_kv])?;
		Ok([dw_qg, dw_kv])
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

	/// Replace BF16 dY with BF16 dX and update both weights in place.
	pub fn add_backward<'a>(
		&'a self,
		graph: &mut CudaGraph<'a>,
		kernels: &'a FfnKernels,
		scratch: &'a FfnScratch,
		bwd: &'a FfnBackward,
		x: &'a Tensor,
		dy: &'a Tensor,
		deps: &[Node],
	) -> Result<Node> {
		let opt = self.optimizer.as_ref().ok_or_else(|| invalid_data("FFN backward requires Lion state".into()))?;
		let dz = &bwd.factors_or_dz;
		let replay = self.add_geglu(graph, kernels, x, scratch, Some(dz), deps)?;
		// Read W_y before updating it. Each lane replaces its own BF16 factors with dZ.
		let df = graph.add_kernel(&bwd.df_kernel, gemm::GemmArgs {
			a: dy, b: &self.y, c: dz,
			extra: gemm::GeGluExtraArgs { backvec: Some(dz) },
		}, &[replay])?;
		let dw_y = graph.add_kernel(&bwd.dw_y_kernel, gemm::GemmArgs {
			a: dy, b: &scratch.f, c: &self.y, extra: opt.y.args(None),
		}, &[df])?;
		// dX overwrites dY after its last reader and consumes the old W_f.
		let dx = graph.add_kernel(&bwd.dx_kernel, gemm::GemmArgs {
			a: dz, b: &self.f, c: dy,
			extra: gemm::NoExtraArgs::new(),
		}, &[dw_y])?;
		Ok(graph.add_kernel(&bwd.dw_f_kernel, gemm::GemmArgs {
			a: dz, b: x, c: &self.f, extra: opt.f.args(None),
		}, &[dx])?)
	}
}
