use std::ffi::c_void;
use std::path::Path;
use std::rc::Rc;

use crate::dtype::DType;
use crate::tensor::Tensor;
use crate::{Diagnostics, ErrPack, KernelGeneratorError, TensorOpError};

use super::cuda_shim::CudaKernel;
use super::graph::{Direct, GraphKernel, LaunchTarget};
use super::{CudaDevice, kernel_build, tensor_check};

const THREADS: usize = 128;
const STRIPE: usize = 16 * THREADS;

pub struct EmbeddingKernel {
	device: Rc<CudaDevice>,
	kernel: CudaKernel,
}

#[derive(Clone, Copy)]
pub struct EmbeddingArgs<'a> {
	/// Unsigned 16-bit token IDs. Out-of-vocabulary IDs trigger a CUDA device assertion.
	/// Omit for precomputed input rows in token order.
	pub ids: Option<&'a Tensor>,
	/// INT8 ×8 [vocabulary, model_dim] or [tokens, model_dim].
	pub weights: &'a Tensor,
	/// E4M3 [tokens, model_dim], typically history slot zero.
	pub output: &'a Tensor,
}

impl EmbeddingKernel {
	pub fn new(
		device: Rc<CudaDevice>,
		diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		let dir = Path::new("cache/kernels/embedding_fwd_i8");
		std::fs::create_dir_all(dir).map_err(|err| {
			diag.add_error(format!("failed to create {}: {err}", dir.display()));
			KernelGeneratorError
		})?;
		let ptx = dir.join("kernel.ptx");
		let cubin = dir.join("kernel.cubin");
		kernel_build::compile_kernel_ptx(Path::new("cuda/embedding_fwd_i8.cu"), &ptx, diag)?;
		kernel_build::compile_kernel_cubin(&ptx, &cubin, diag)?;
		let kernel = kernel_build::load_cubin_kernel(&device.stream, &cubin, "kernel", 0, diag)?;
		Ok(Self { device, kernel })
	}

	pub fn launch(&self, args: EmbeddingArgs<'_>) -> Result<(), ErrPack<TensorOpError>> {
		self.submit(args, Direct)
	}
}

impl<'a> GraphKernel<'a> for EmbeddingKernel {
	type Args = EmbeddingArgs<'a>;

	fn submit<T: LaunchTarget<'a>>(
		&'a self,
		args: Self::Args,
		target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		const OP: &str = "Embedding";
		let EmbeddingArgs { ids, weights, output } = args;
		let [vocab, dim] = tensor_check::matrix_shape(
			OP,
			"weights",
			weights,
			[None, None],
			&self.device,
			DType::Int8,
		)?;
		let [tokens, _] = tensor_check::matrix_shape(
			OP,
			"output",
			output,
			[ids.is_none().then_some(vocab), Some(dim)],
			&self.device,
			DType::E4m3,
		)?;
		if let Some(ids) = ids {
			tensor_check::vector_shape(OP, "ids", ids, tokens, &self.device, DType::UInt16)?;
		}
		if (ids.is_some() && vocab > 65536)
			|| !dim.is_multiple_of(STRIPE)
			|| dim / STRIPE > 65535
			|| tokens > i32::MAX as usize
		{
			return Err(ErrPack::new(
				TensorOpError::Other,
				format!(
					"Invalid embedding shape [{vocab}, {dim}] for {tokens} tokens, expected width divisible by {STRIPE}"
				),
			));
		}
		if weights.device_ptr() == output.device_ptr() {
			return Err(ErrPack::new(
				TensorOpError::Other,
				"Embedding cannot overwrite its weights",
			));
		}
		let mut ids = ids.map_or(crate::device::DevicePtr::new(std::ptr::null_mut()), Tensor::device_ptr);
		let [mut weights, mut output] = [weights, output].map(Tensor::device_ptr);
		let mut vocab = vocab as u32;
		let mut raw = [
			(&raw mut ids).cast::<c_void>(),
			(&raw mut weights).cast(),
			(&raw mut output).cast(),
			(&raw mut vocab).cast(),
		];
		// SAFETY: Matches embedding_fwd_i8.cu. Each block converts a full aligned stripe.
		unsafe {
			target.launch(
				&self.device,
				&self.kernel,
				[tokens, dim / STRIPE, 1],
				[THREADS, 1, 1],
				0,
				&mut raw,
			)
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::device::cuda::graph::{CudaGraph, PinnedCPUDevice};
	use crate::literal::TensorLiteral1D;

	#[test]
	#[ignore = "requires CUDA and nvcc"]
	fn embedding_lookup() -> Result<(), Box<dyn std::error::Error>> {
		let device = CudaDevice::new(0)?;
		let host = PinnedCPUDevice::new(device.clone());
		let mut diag = Diagnostics::new();
		let kernel = EmbeddingKernel::new(device.clone(), &mut diag)
			.map_err(|_| diag.list.into_iter().map(|d| d.message).collect::<Vec<_>>().join("\n"))?;
		let input = Tensor::new(&TensorLiteral1D::new(&[0_u16; 5]), host.clone())?;
		let ids = Tensor::new_empty(input.shape(), DType::UInt16, device.clone())?;
		for dim in [2048, 4096] {
			let bytes: Vec<_> = (0..5 * dim).map(|i| (i * 13 + i / 256) as u8).collect();
			let view =
				safetensors::tensor::TensorView::new(safetensors::Dtype::I8, vec![5, dim], &bytes)?;
			let weights = Tensor::from_safetensors_view(&view, device.clone())?;
			let history = Tensor::new_empty(&[2, 5, dim], DType::E4m3, device.clone())?;
			let output = history.select(0)?;
			let result = Tensor::new_empty(output.shape(), DType::E4m3, host.clone())?;
			let args = EmbeddingArgs {
				ids: Some(&ids),
				weights: &weights,
				output: &output,
			};
			assert!(kernel.launch(EmbeddingArgs { output: &weights, ..args }).is_err());
			assert!(kernel.launch(EmbeddingArgs { ids: Some(&output), ..args }).is_err());
			let mut graph = CudaGraph::new(&device)?;
			let uploaded = graph.add_upload(&input, &ids, &[])?;
			let lookup = graph.add_kernel(&kernel, args, &[uploaded])?;
			graph.add_download(&output, &result, &[lookup])?;
			let exec = graph.instantiate()?;
			for batch in [[4_u16, 0, 1, 4, 3], [2, 3, 0, 4, 1]] {
				input.copy_from_cpu(&Tensor::new(&TensorLiteral1D::new(&batch), host.clone())?)?;
				exec.launch()?;
				// SAFETY: synchronized graph download wrote all bytes to the pinned CPU tensor.
				let actual = unsafe {
					std::slice::from_raw_parts(result.device_ptr().as_ptr::<u8>(), result.bytes())
				};
				for (row, id) in actual.chunks_exact(dim).zip(batch.map(usize::from)) {
					for (&code, &input) in row.iter().zip(&bytes[id * dim..(id + 1) * dim]) {
						let x = f32::from(input.cast_signed()) / 8.0;
						let expected = if x == 0.0 { 0 } else {
							let exp = x.abs().log2().floor() as i32;
							let mag = (exp + 6) * 8 + (x.abs() * 2.0_f32.powi(3 - exp)).round() as i32;
							mag as u8 | (input & 128)
						};
						assert_eq!(code, expected, "input {x}");
					}
				}
			}
		}
		Ok(())
	}
}
