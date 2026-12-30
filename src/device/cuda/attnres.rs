use std::ffi::c_void;
use std::path::Path;
use std::rc::Rc;

use askama::Template;

use crate::dtype::DType;
use crate::tensor::Tensor;
use crate::{Diagnostics, ErrPack, KernelGeneratorError, TensorOpError};

use super::graph::{CudaGraph, Direct, GraphKernel, LaunchTarget, Node};
use super::{CudaDevice, cuda_shim::CudaKernel, kernel_build, tensor_check};

const THREADS: usize = 128;

#[derive(Template)]
#[template(escape = "none", path = "attnres/kernel.cu")]
struct AttnResTemplate {
	model_dim: usize,
}

/// Limit the reusable FP32 query reduction scratch to 4 MiB at D = 2048.
pub const QUERY_BLOCKS: usize = 512;

#[derive(Clone, Copy)]
pub struct AttnResBackwardArgs<'a> {
	/// FP32 [count - 1, D]. Keep it unchanged throughout the reverse sweep.
	pub query: &'a Tensor,
	/// E4M3 sources 0..depth, followed by E4M3 projected gradients at RMS 8.
	pub history: &'a Tensor,
	/// Each retired source multiplier becomes the scale of its projected gradient.
	pub rrms: &'a Tensor,
	/// FP32 [count - 1, tokens], one folded offset per query and token.
	pub saved_m: &'a Tensor,
	pub depth: usize,
	/// E4M3 dX [tokens, D]. With no BF16 output, replaced by dY at RMS 8.
	pub grad: &'a Tensor,
	/// FP32 [tokens]. Decode multiplier for dX, reused for E4M3 dY.
	pub grad_scale: &'a Tensor,
	/// Write full-magnitude dY here for attention, leaving dX and its scale intact.
	pub dy_bf16: Option<&'a Tensor>,
	/// FP32 [min(tokens, QUERY_BLOCKS), D], shared across depths.
	pub partials: &'a Tensor,
	/// FP32 [count - 1, D]. Depth one skips dQ, later depths write row depth - 2.
	pub dq: &'a Tensor,
}

// Existing forward-only callers can keep their original import.
pub use AttnResKernel as AttnResForwardKernel;

/// Full AttnRes with one FP32 query per receiver after the first.
pub struct AttnResKernel {
	device: Rc<CudaDevice>,
	kernel: CudaKernel,
	replay_kernel: CudaKernel,
	backward_kernel: CudaKernel,
	backward_bf16: CudaKernel,
	reduce_kernel: CudaKernel,
	model_dim: usize,
}

#[derive(Clone, Copy)]
pub struct AttnResArgs<'a> {
	/// FP32 queries indexed by depth - 2, or a single vector. Unused at depth one.
	pub query: &'a Tensor,
	/// E4M3 history [capacity, tokens, D].
	pub history: &'a Tensor,
	/// Per-source FP32 score multiplier [capacity, tokens], including the base-2 conversion.
	pub rrms: &'a Tensor,
	/// FP32 [queries, tokens], indexed by depth - 2. Unused at depth one.
	pub saved_m: &'a Tensor,
	pub depth: usize,
	/// INT8 ×8 layer input [tokens, D].
	pub output: &'a Tensor,
}

impl<'a> GraphKernel<'a> for AttnResKernel {
	type Args = (AttnResArgs<'a>, f32);

	fn submit<T: LaunchTarget<'a>>(
		&'a self, (args, eps): Self::Args, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		if !eps.is_normal() || eps < 0.0 {
			return Err(ErrPack::new(TensorOpError::Other, format!("Full AttnRes invalid RMSNorm epsilon {eps}")));
		}
		self.run(args, Some(eps), target)
	}
}

impl AttnResKernel {
	pub fn new(
		device: Rc<CudaDevice>, model_dim: usize, diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		if model_dim == 0 || !model_dim.is_multiple_of(16 * THREADS) {
			diag.add_error("AttnRes requires a positive model dimension divisible by 2048".into());
			return Err(KernelGeneratorError);
		}
		let dir = Path::new("cache/kernels").join(format!("attnres_fwd_f8_{model_dim}"));
		std::fs::create_dir_all(&dir).map_err(|err| {
			diag.add_error(format!("failed to create {}: {err}", dir.display()));
			KernelGeneratorError
		})?;
		let source = AttnResTemplate { model_dim }.render().map_err(|err| {
			diag.add_error(format!("failed to render AttnRes kernel: {err}"));
			KernelGeneratorError
		})?;
		let cu = dir.join("kernel.cu");
		let ptx = dir.join("kernel.ptx");
		let cubin = dir.join("kernel.cubin");
		kernel_build::write_generated_file(&cu, source, diag)?;
		kernel_build::compile_kernel_ptx(&cu, &ptx, diag)?;
		kernel_build::compile_kernel_cubin(&ptx, &cubin, diag)?;
		let kernel = kernel_build::load_cubin_kernel(&device.stream, &cubin, "kernel", 0, diag)?;
		let replay_kernel = kernel_build::load_cubin_kernel(&device.stream, &cubin, "replay", 0, diag)?;
		let backward_kernel = kernel_build::load_cubin_kernel(&device.stream, &cubin, "backward", 0, diag)?;
		let backward_bf16 = kernel_build::load_cubin_kernel(&device.stream, &cubin, "backward_bf16", 0, diag)?;
		let reduce_kernel = kernel_build::load_cubin_kernel(&device.stream, &cubin, "reduce_query", 0, diag)?;
		Ok(Self { device, kernel, replay_kernel, backward_kernel, backward_bf16, reduce_kernel, model_dim })
	}

	/// Run from depth = count down to 1. Wait for all other readers of the
	/// newest source before this step replaces it with the projected dX.
	/// The returned node covers dY and, after depth one, the reduction into dQ.
	pub fn add_backward<'a>(
		&'a self, graph: &mut CudaGraph<'a>, args: AttnResBackwardArgs<'a>, deps: &[Node],
	) -> Result<Node, ErrPack<TensorOpError>> {
		let AttnResBackwardArgs { query, history, rrms, saved_m, depth, grad, grad_scale, dy_bf16, partials, dq } = args;
		const OP: &str = "Full AttnRes backward";
		let [count, tokens] = tensor_check::matrix_shape(
			OP, "rrms", rrms, [None, None], &self.device, DType::F32,
		)?;
		let dim = self.model_dim;
		if !(1..=count).contains(&depth) || tokens > i32::MAX as usize
			|| history.shape() != [count, tokens, dim]
		{
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"{OP} invalid depth {depth}, history {:?} or cache {:?}", history.shape(), rrms.shape(),
			)));
		}
		tensor_check::tensor_dtype_and_device(OP, "history", history, &self.device, DType::E4m3)?;
		let blocks = tokens.min(QUERY_BLOCKS);
		for (name, tensor, rows, cols, dtype) in [
			("query", query, count - 1, dim, DType::F32),
			("saved_m", saved_m, count - 1, tokens, DType::F32),
			("grad", grad, tokens, dim, DType::E4m3),
			("partials", partials, blocks, dim, DType::F32),
			("dq", dq, count - 1, dim, DType::F32),
		] {
			tensor_check::matrix_shape(OP, name, tensor, [Some(rows), Some(cols)], &self.device, dtype)?;
		}
		tensor_check::vector_shape(OP, "grad_scale", grad_scale, tokens, &self.device, DType::F32)?;
		if tensor_check::overlaps(history, grad) {
			return Err(ErrPack::new(TensorOpError::Other, format!("{OP} requires grad separate from history")));
		}
		let buffers = [query, rrms, saved_m, grad_scale, partials, dq];
		if let Some(dy) = dy_bf16 {
			tensor_check::matrix_shape(OP, "dy", dy, [Some(tokens), Some(dim)], &self.device, DType::Bf16)?;
			if buffers.iter().chain(&[history, grad]).any(|t| tensor_check::overlaps(dy, t)) {
				return Err(ErrPack::new(TensorOpError::Other, format!("{OP} requires a separate BF16 dY")));
			}
		}
		for (i, buf) in buffers.iter().enumerate() {
			if buffers[..i].iter().any(|b| tensor_check::overlaps(b, buf)) {
				return Err(ErrPack::new(TensorOpError::Other, format!("{OP} requires distinct FP32 buffers")));
			}
		}

		let [mut q, mut y, mut r, mut m, mut g, mut s, mut p] =
			[query, history, rrms, saved_m, grad, grad_scale, partials].map(Tensor::device_ptr);
		let dim32 = |v| u32::try_from(v).map_err(|_| {
			ErrPack::new(TensorOpError::Other, format!("{OP} dimension {v} exceeds u32"))
		});
		let mut n = dim32(tokens)?;
		let mut h = dim32(count)?;
		let mut i = dim32(depth - 1)?;
		let mut rows = dim32(blocks)?;
		let mut dy = dy_bf16.map_or(std::ptr::null_mut(), |t| t.device_ptr().ptr);
		let kernel = if dy_bf16.is_some() { &self.backward_bf16 } else { &self.backward_kernel };
		let mut raw_args = [
			(&raw mut q).cast(), (&raw mut y).cast(), (&raw mut r).cast(),
			(&raw mut m).cast(), (&raw mut n).cast(), (&raw mut h).cast(),
			(&raw mut i).cast(), (&raw mut g).cast(), (&raw mut s).cast(), (&raw mut p).cast(),
			(&raw mut dy).cast(),
		];
		// SAFETY: Types and dimensions match templates/attnres/kernel.cu.
		// Only receivers with a query produce partials and select a dQ row.
		unsafe {
			let ready = (&mut *graph, deps).launch(
				&self.device, kernel, [blocks, 1, 1], [THREADS, 1, 1], 0,
				&mut raw_args[..10 + usize::from(dy_bf16.is_some())],
			)?;
			if depth == 1 {
				return Ok(ready);
			}
			let mut out = dq.device_ptr().as_ptr::<f32>().add((depth - 2)*dim);
			(graph, &[ready][..]).launch(
				&self.device, &self.reduce_kernel, [dim / (THREADS / 32), 1, 1], [THREADS, 1, 1], 0,
				&mut [(&raw mut p).cast(), (&raw mut rows).cast(), (&raw mut out).cast()],
			)
		}
	}

	/// Read the first `depth` entries of E4M3 history [capacity, tokens, D].
	/// The FP32 cache [capacity, tokens] must contain the score multipliers
	/// for the earlier entries, computed with the same epsilon. This call
	/// fills rrms row `depth - 1` and writes INT8 ×8 output [tokens, D].
	/// Depths above one also fill saved_m row `depth - 2`.
	pub fn launch(&self, args: AttnResArgs<'_>, eps: f32) -> Result<(), ErrPack<TensorOpError>> {
		self.submit((args, eps), Direct)
	}

	/// Reconstruct X with the original history and cached multipliers.
	/// Depth one needs only the embedding and its rrms.
	pub fn replay(&self, args: AttnResArgs<'_>) -> Result<(), ErrPack<TensorOpError>> {
		self.run(args, None, Direct)
	}

	pub fn add_replay<'a>(
		&'a self, graph: &mut CudaGraph<'a>, args: AttnResArgs<'a>, deps: &[Node],
	) -> Result<Node, ErrPack<TensorOpError>> {
		self.run(args, None, (graph, deps))
	}

	fn run<'a, T: LaunchTarget<'a>>(
		&'a self, args: AttnResArgs<'a>, mut eps: Option<f32>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		let AttnResArgs { query, history, rrms, saved_m, depth, output } = args;
		const OP: &str = "Full AttnRes";
		let [capacity, tokens] = tensor_check::matrix_shape(
			OP, "rrms", rrms, [None, None], &self.device, DType::F32,
		)?;
		if rrms.device_ptr() == saved_m.device_ptr() {
			return Err(ErrPack::new(TensorOpError::Other, format!("{OP} requires distinct rrms and saved_m caches")));
		}
		if history.shape() != [capacity, tokens, self.model_dim] {
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"{OP} expected history [{capacity}, {tokens}, {}], got {:?}", self.model_dim, history.shape(),
			)));
		}
		tensor_check::tensor_dtype_and_device(OP, "history", history, &self.device, DType::E4m3)?;
		tensor_check::matrix_shape(
			OP, "output", output, [Some(tokens), Some(self.model_dim)], &self.device, DType::Int8,
		)?;
		if !(1..=capacity).contains(&depth) || tokens > i32::MAX as usize {
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"{OP} invalid depth {depth}, capacity {capacity} or tokens {tokens}",
			)));
		}
		let mut q = std::ptr::null_mut::<f32>();
		if depth > 1 {
			let [offset_rows, _] = tensor_check::matrix_shape(
				OP, "saved_m", saved_m, [None, Some(tokens)], &self.device, DType::F32,
			)?;
			if depth - 2 >= offset_rows {
				return Err(ErrPack::new(TensorOpError::Other, format!(
					"{OP} saved_m has {offset_rows} rows for depth {depth}",
				)));
			}
			let row = if let &[rows, cols] = query.shape() && cols == self.model_dim {
				tensor_check::tensor_dtype_and_device(OP, "query", query, &self.device, DType::F32)?;
				if depth - 2 >= rows {
					return Err(ErrPack::new(TensorOpError::Other, format!(
						"{OP} query has {rows} rows for depth {depth}",
					)));
				}
				depth - 2
			} else {
				tensor_check::vector_shape(OP, "query", query, self.model_dim, &self.device, DType::F32)?;
				0
			};
			// SAFETY: The selected FP32 row is in bounds on this CUDA device.
			q = unsafe { query.device_ptr().as_ptr::<f32>().add(row * self.model_dim) };
		}
		let mut depth = u32::try_from(depth).map_err(|_| {
			ErrPack::new(TensorOpError::Other, format!("{OP} depth exceeds u32"))
		})?;
		let [mut y, mut r, mut m, mut out] = [history, rrms, saved_m, output].map(Tensor::device_ptr);
		let mut raw = [
			(&raw mut q).cast::<c_void>(), (&raw mut y).cast(), (&raw mut r).cast(),
			(&raw mut m).cast(), (&raw mut depth).cast(), (&raw mut out).cast(),
			std::ptr::null_mut(),
		];
		let (kernel, params) = if let Some(value) = eps.as_mut() {
			raw[6] = std::ptr::from_mut(value).cast();
			(&self.kernel, &mut raw[..])
		} else {
			(&self.replay_kernel, &mut raw[..6])
		};
		// SAFETY: Both signatures in templates/attnres/kernel.cu share the
		// pointer and u32 depth arguments. Only forward takes an f32 epsilon.
		unsafe {
			target.launch(&self.device, kernel, [tokens, 1, 1], [THREADS, 1, 1], 0, params)
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::literal::{TensorLiteral1D, TensorLiteral2D};

	#[test]
	#[ignore = "requires CUDA, nvcc and python verify_attnres_bwd.py --create-inputs"]
	fn attnres_backward() -> Result<(), Box<dyn std::error::Error>> {
		const D: usize = 2048;
		let device = CudaDevice::new(0)?;
		let mut diag = Diagnostics::new();
		let kernel = AttnResKernel::new(device.clone(), D, &mut diag)
			.map_err(|_| diag.list.into_iter().map(|d| d.message).collect::<Vec<_>>().join("\n"))?;
		for count in [7, 65] {
			let path = Path::new("tmp/attnres_bwd").join(count.to_string());
			let load = |name| Tensor::from_safetensors_file(path.join(name), device.clone());
			let history = load("y.safetensors")?;
			let query = load("q.safetensors")?;
			let grad = load("dx.safetensors")?;
			let grad_scale = load("dx_scales.safetensors")?;
			let tokens = history.size(1);
			let alloc = |shape: &[usize]| Tensor::new_empty(shape, DType::F32, device.clone());
			let rrms = alloc(&[count, tokens])?;
			let saved_m = alloc(&[count - 1, tokens])?;
			let dq = alloc(&[count - 1, D])?;
			let partials = alloc(&[tokens.min(QUERY_BLOCKS), D])?;
			let output = Tensor::new_empty(&[tokens, D], DType::Int8, device.clone())?;
			let grads = (0..count).map(|i| grad.select(i)).collect::<Result<Vec<_>, _>>()?;
			let scales = (0..count).map(|i| grad_scale.select(i)).collect::<Result<Vec<_>, _>>()?;
			// Odd sources are attention outputs. Leave the incoming dX intact for those rows.
			let dy_bf16 = Tensor::new_empty(&[count/2, tokens, D], DType::Bf16, device.clone())?;
			let attn_rows = (0..count/2).map(|i| dy_bf16.select(i)).collect::<Result<Vec<_>, _>>()?;
			let last_y = history.select(count - 1)?;
			let last_r = rrms.select(count - 1)?;
			let mut graph = CudaGraph::new(&device)?;
			let mut deps = vec![];
			for depth in 1..=count {
				let args = AttnResArgs {
					query: &query, history: &history, rrms: &rrms, saved_m: &saved_m,
					depth, output: &output,
				};
				deps = vec![graph.add_kernel(&kernel, (args, 2.0_f32.powi(-70)), &deps)?];
			}
			for (i, row) in grads.iter().enumerate().rev() {
				let args = AttnResBackwardArgs {
					query: &query, history: &history, rrms: &rrms, saved_m: &saved_m,
					depth: i + 1, grad: row, grad_scale: &scales[i],
					dy_bf16: (i % 2 == 1).then(|| &attn_rows[i/2]), partials: &partials, dq: &dq,
				};
				if i == count - 1 {
					assert!(kernel.add_backward(&mut graph, AttnResBackwardArgs { grad: &last_y, ..args }, &deps).is_err());
					assert!(kernel.add_backward(&mut graph, AttnResBackwardArgs { grad_scale: &last_r, ..args }, &deps).is_err());
				}
				deps = vec![kernel.add_backward(&mut graph, args, &deps)?];
			}
			graph.instantiate()?.launch()?;
			for (name, tensor) in [
				("dy", grad), ("dy_scales", grad_scale), ("dy_bf16", dy_bf16),
				("dq", dq), ("history", history), ("scales", rrms),
			] {
				let cpu = tensor.to_cpu()?;
				device.synchronize()?;
				cpu.save_safetensors_file(path.join(format!("{name}.safetensors")))?;
			}
		}
		Ok(())
	}

	#[test]
	#[ignore = "requires CUDA and nvcc"]
	fn attnres_history_prefix() -> Result<(), Box<dyn std::error::Error>> {
		const D: usize = 2048;
		let device = CudaDevice::new(0)?;
		let mut diag = Diagnostics::new();
		let kernel = AttnResKernel::new(device.clone(), D, &mut diag)
			.map_err(|_| diag.list.into_iter().map(|d| d.message).collect::<Vec<_>>().join("\n"))?;

		// Each row is constant. The negative row at four times the magnitude
		// must be normalized for the score, while keeping its full value.
		// E4M3 encodings of +1, -1, -4, +1, -1, -1.
		let bytes = [0x38, 0xb8, 0xc8, 0x38, 0xb8, 0xb8].map(|v| [v; D]);
		let view = safetensors::tensor::TensorView::new(
			safetensors::Dtype::F8_E4M3, vec![3, 2, D], bytes.as_flattened(),
		)?;
		let history = Tensor::from_safetensors_view(&view, device.clone())?;
		let rrms = Tensor::new(&TensorLiteral2D::new(&[[f32::NAN; 2]; 3]), device.clone())?;
		let mut q = [0.0; D];
		q[0] = std::f32::consts::LN_2; // Positive rows receive 4x the weight of negative rows.
		let queries = Tensor::new(&TensorLiteral2D::new(&[[0.0; D], q]), device.clone())?;
		let learned = Tensor::new(&TensorLiteral1D::new(&q), device.clone())?;
		const EPS: f32 = 1e-6;
		let saved_m = Tensor::new(&TensorLiteral2D::new(&[[f32::NAN; 2]; 2]), device.clone())?;
		let output = Tensor::new_empty(&[2, D], DType::Int8, device.clone())?;
		let args = AttnResArgs {
			query: &queries, history: &history, rrms: &rrms, saved_m: &saved_m, depth: 1, output: &output,
		};
		let cases = [
			(args, [8, -8]),
			(AttnResArgs { depth: 2, ..args }, [-8, 0]),
			(AttnResArgs { depth: 3, ..args }, [-8, 8]),
		];
		// Replay in reverse to catch indexing errors and overwritten offsets.
		for (case, expected) in cases {
			let out = Tensor::new_empty(&[2, D], DType::Int8, device.clone())?;
			kernel.launch(AttnResArgs { output: &out, ..case }, EPS)?;
			check_output(out.to_cpu()?, expected);
			if case.depth == 1 {
				let untouched = saved_m.select(0usize)?.to_cpu()?;
				// SAFETY: the CPU copy owns both FP32 offsets of the first row.
				let values = unsafe { std::slice::from_raw_parts(untouched.device_ptr().as_ptr::<f32>(), untouched.elems()) };
				assert!(values.iter().all(|v| v.is_nan()), "depth one wrote an offset");
			}
		}
		for (case, expected) in cases.into_iter().rev() {
			let out = Tensor::new_empty(&[2, D], DType::Int8, device.clone())?;
			kernel.replay(AttnResArgs { output: &out, ..case })?;
			check_output(out.to_cpu()?, expected);
		}
		fn check_output(cpu: Tensor, expected: [i8; 2]) {
			// SAFETY: The CPU copy owns 2*D contiguous i8 values for the lifetime of this slice.
			let actual = unsafe { std::slice::from_raw_parts(cpu.device_ptr().as_ptr::<i8>(), cpu.elems()) };
			for (row, value) in actual.chunks_exact(D).zip(expected) {
				assert!(row.iter().all(|&x| x == value));
			}
		}

		let offsets = Tensor::new_empty(&[1, 2], DType::F32, device.clone())?;
		let short = Tensor::new_empty(&[1, D], DType::F32, device.clone())?;
		assert!(kernel.replay(AttnResArgs { depth: 3, query: &short, ..args }).is_err());
		assert!(kernel.replay(AttnResArgs { depth: 3, saved_m: &offsets, ..args }).is_err());
		assert!(kernel.launch(AttnResArgs { saved_m: &rrms, ..args }, EPS).is_err());
		for depth in [0, 4] {
			assert!(kernel.launch(AttnResArgs { depth, ..args }, EPS).is_err());
		}

		// An intentionally different prefix scale changes the first token's
		// mixture from near zero to positive. Only row 1 may be replaced.
		let probe = Tensor::new(&TensorLiteral2D::new(&[
			[2.0, 3.0], [f32::NAN; 2], [4.0, 5.0],
		]), device.clone())?;
		// Depth one must use rrms / log2(e), independent of later offsets.
		let probe_out = Tensor::new_empty(&[2, D], DType::Int8, device.clone())?;
		kernel.replay(AttnResArgs { rrms: &probe, output: &probe_out, ..args })?;
		check_output(probe_out.to_cpu()?, [11, -17]);
		kernel.launch(AttnResArgs {
			query: &learned, rrms: &probe, saved_m: &offsets, depth: 2, ..args
		}, EPS)?;
		let result = output.to_cpu()?;
		let probe = probe.to_cpu()?;
		// SAFETY: Both copies are on the CPU and own their respective arrays.
		assert_eq!(unsafe { *result.device_ptr().as_ptr::<i8>() }, 8);
		let rows = unsafe { std::slice::from_raw_parts(probe.device_ptr().as_ptr::<f32>(), probe.elems()) };
		assert_eq!(&rows[..2], &[2.0, 3.0]);
		assert_eq!(&rows[4..], &[4.0, 5.0]);

		// Equal and opposite values at depth two give an exactly zero mixture.
		// The epsilon term keeps the saved offset finite even in this case.
		let saved = saved_m.to_cpu()?;
		// SAFETY: This CPU copy contains two rows of two FP32 offsets.
		let offsets = unsafe { std::slice::from_raw_parts(saved.device_ptr().as_ptr::<f32>(), saved.elems()) };
		assert!(offsets.iter().all(|x| x.is_finite()));
		// With m = 0 and zero accumulator, the output scale is 1 / sqrt(eps).
		assert!((offsets[1] - EPS.sqrt().log2()).abs() < 2e-6);

		let cache = rrms.to_cpu()?;
		// SAFETY: The CPU copy owns the six contiguous FP32 cache elements.
		let values = unsafe { std::slice::from_raw_parts(cache.device_ptr().as_ptr::<f32>(), cache.elems()) };
		for (&actual, code) in values.iter().zip([1.0_f32, -1.0, -4.0, 1.0, -1.0, -1.0]) {
			let scaled = code / std::f32::consts::LOG2_E;
			let expected = (scaled * scaled + EPS).sqrt().recip();
			assert!((actual - expected).abs() < 2e-7, "expected {expected}, got {actual}");
		}
		Ok(())
	}
}
