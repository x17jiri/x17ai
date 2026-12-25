use std::ffi::c_void;
use std::path::Path;
use std::rc::Rc;

use askama::Template;

use crate::dtype::DType;
use crate::tensor::Tensor;
use crate::{Diagnostics, ErrPack, KernelGeneratorError, TensorOpError};

use super::graph::{Direct, GraphKernel, LaunchTarget};
use super::{CudaDevice, cuda_shim::CudaKernel, kernel_build, tensor_check};

const THREADS: usize = 128;

#[derive(Template)]
#[template(escape = "none", path = "attnres/kernel.cu")]
struct AttnResTemplate {
	model_dim: usize,
}

/// Full AttnRes with one FP32 query and one CUDA block per token.
pub struct AttnResForwardKernel {
	device: Rc<CudaDevice>,
	kernel: CudaKernel,
	replay_kernel: CudaKernel,
	model_dim: usize,
}

#[derive(Clone, Copy)]
pub struct AttnResArgs<'a> {
	/// FP32 queries [layers, D] indexed by depth - 1, or a single query vector.
	pub query: &'a Tensor,
	pub history: &'a Tensor,
	/// Per-source FP32 score multiplier [capacity, tokens], including the base-2 conversion.
	pub rrms: &'a Tensor,
	/// Per-receiver FP32 log offsets [layers, tokens], indexed by depth - 1.
	pub saved_m: &'a Tensor,
	pub depth: usize,
	pub output: &'a Tensor,
}

impl<'a> GraphKernel<'a> for AttnResForwardKernel {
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

impl AttnResForwardKernel {
	pub fn new(
		device: Rc<CudaDevice>, model_dim: usize, diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		if model_dim == 0 || !model_dim.is_multiple_of(16 * THREADS) {
			diag.add_error("AttnRes requires a positive model dimension divisible by 2048".into());
			return Err(KernelGeneratorError);
		}
		let dir = Path::new("cache/kernels").join(format!("attnres_fwd_i8_{model_dim}"));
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
		Ok(Self { device, kernel, replay_kernel, model_dim })
	}

	/// Read the first `depth` entries of INT8 ×8 history [capacity, tokens, D].
	/// The FP32 cache [capacity, tokens] must contain the score multipliers
	/// for the earlier entries, computed with the same epsilon. This call
	/// fills row `depth - 1` of both caches and writes INT8 ×8 output [tokens, D].
	/// At depth one the cache needs no initialization.
	pub fn launch(&self, args: AttnResArgs<'_>, eps: f32) -> Result<(), ErrPack<TensorOpError>> {
		self.submit((args, eps), Direct)
	}

	/// Reconstruct X with the original query, history and both caches from
	/// `launch`. The folded offset already includes the RMSNorm epsilon.
	pub fn replay(&self, args: AttnResArgs<'_>) -> Result<(), ErrPack<TensorOpError>> {
		self.run(args, None, Direct)
	}

	fn run<'a, T: LaunchTarget<'a>>(
		&'a self, args: AttnResArgs<'a>, mut eps: Option<f32>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		let AttnResArgs { query, history, rrms, saved_m, depth, output } = args;
		const OP: &str = "Full AttnRes";
		let [capacity, tokens] = tensor_check::matrix_shape(
			OP, "rrms", rrms, [None, None], &self.device, DType::F32,
		)?;
		let [layers, _] = tensor_check::matrix_shape(
			OP, "saved_m", saved_m, [None, Some(tokens)], &self.device, DType::F32,
		)?;
		if rrms.device_ptr() == saved_m.device_ptr() {
			return Err(ErrPack::new(TensorOpError::Other, format!("{OP} requires distinct rrms and saved_m caches")));
		}
		if history.shape() != [capacity, tokens, self.model_dim] {
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"{OP} expected history [{capacity}, {tokens}, {}], got {:?}", self.model_dim, history.shape(),
			)));
		}
		tensor_check::tensor_dtype_and_device(OP, "history", history, &self.device, DType::Int8)?;
		tensor_check::matrix_shape(
			OP, "output", output, [Some(tokens), Some(self.model_dim)], &self.device, DType::Int8,
		)?;
		if !(1..=capacity.min(layers)).contains(&depth) || tokens > i32::MAX as usize {
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"{OP} invalid depth {depth}, capacity {capacity}, layers {layers} or tokens {tokens}",
			)));
		}
		let query_row = match query.shape() {
			&[rows, cols] if cols == self.model_dim => {
				tensor_check::tensor_dtype_and_device(OP, "query", query, &self.device, DType::F32)?;
				if depth > rows {
					return Err(ErrPack::new(TensorOpError::Other, format!(
						"{OP} query has {rows} rows for depth {depth}",
					)));
				}
				depth - 1
			},
			_ => {
				tensor_check::vector_shape(OP, "query", query, self.model_dim, &self.device, DType::F32)?;
				0
			},
		};
		// SAFETY: The selected FP32 row is in bounds on this CUDA device.
		let mut q = unsafe { query.device_ptr().as_ptr::<f32>() }.wrapping_add(query_row * self.model_dim);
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
	#[ignore = "requires CUDA and nvcc"]
	fn attnres_history_prefix() -> Result<(), Box<dyn std::error::Error>> {
		const D: usize = 2048;
		let device = CudaDevice::new(0)?;
		let mut diag = Diagnostics::new();
		let kernel = AttnResForwardKernel::new(device.clone(), D, &mut diag)
			.map_err(|_| diag.list.into_iter().map(|d| d.message).collect::<Vec<_>>().join("\n"))?;

		// Each row is constant. The negative row at four times the magnitude
		// must be normalized for the score, while keeping its full value.
		let bytes = [8_i8, -8, -32, 8, -8, -8].map(|v| [v.cast_unsigned(); D]);
		let view = safetensors::tensor::TensorView::new(
			safetensors::Dtype::I8, vec![3, 2, D], bytes.as_flattened(),
		)?;
		let history = Tensor::from_safetensors_view(&view, device.clone())?;
		let rrms = Tensor::new(&TensorLiteral2D::new(&[[f32::NAN; 2]; 3]), device.clone())?;
		let mut q = [0.0; D];
		q[0] = std::f32::consts::LN_2; // Positive rows receive 4x the weight of negative rows.
		let queries = Tensor::new(&TensorLiteral2D::new(&[[0.0; D], [0.0; D], q]), device.clone())?;
		let learned = Tensor::new(&TensorLiteral1D::new(&q), device.clone())?;
		const EPS: f32 = 1e-6;
		let saved_m = Tensor::new(&TensorLiteral2D::new(&[[f32::NAN; 2]; 3]), device.clone())?;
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

		let offsets = Tensor::new_empty(&[2, 2], DType::F32, device.clone())?;
		let short = Tensor::new_empty(&[2, D], DType::F32, device.clone())?;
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
		// SAFETY: This CPU copy contains three rows of two FP32 offsets.
		let offsets = unsafe { std::slice::from_raw_parts(saved.device_ptr().as_ptr::<f32>(), saved.elems()) };
		assert!(offsets.iter().all(|x| x.is_finite()));
		// With m = 0 and zero accumulator, the output scale is 1 / sqrt(eps).
		assert!((offsets[3] - EPS.sqrt().log2()).abs() < 2e-6);

		let cache = rrms.to_cpu()?;
		// SAFETY: The CPU copy owns the six contiguous FP32 cache elements.
		let values = unsafe { std::slice::from_raw_parts(cache.device_ptr().as_ptr::<f32>(), cache.elems()) };
		for (&actual, row) in values.iter().zip(bytes.iter()) {
			let code = f32::from(row[0].cast_signed());
			let scaled = code / std::f32::consts::LOG2_E;
			let expected = (scaled * scaled + EPS).sqrt().recip();
			assert!((actual - expected).abs() < 2e-7, "expected {expected}, got {actual}");
		}
		Ok(())
	}
}
