use std::ffi::c_void;
use std::path::Path;
use std::rc::Rc;

use crate::dtype::DType;
use crate::tensor::Tensor;
use crate::{Diagnostics, ErrPack, KernelGeneratorError, TensorOpError};

use super::cuda_shim::CudaKernel;
use super::graph::{CudaGraph, Direct, GraphKernel, LaunchTarget, Node};
use super::lion::Lion;
use super::{CudaDevice, kernel_build, tensor_check};

const THREADS: usize = 128;
const STRIPE: usize = 16 * THREADS;

pub struct EmbeddingKernel {
	device: Rc<CudaDevice>,
	kernel: CudaKernel,
	backward_lion: CudaKernel,
}

#[derive(Clone, Copy)]
pub struct EmbeddingArgs<'a> {
	/// Unsigned 16-bit token IDs. Out-of-vocabulary IDs trigger a CUDA device assertion.
	pub ids: &'a Tensor,
	/// E4M3 [vocabulary, model_dim].
	pub weights: &'a Tensor,
	/// E4M3 [tokens, model_dim], typically history slot zero.
	pub output: &'a Tensor,
}

#[derive(Clone, Copy)]
pub struct EmbeddingBackwardArgs<'a> {
	/// The input IDs used by the forward lookup, before the next-token shift.
	pub ids: &'a Tensor,
	/// Full-magnitude BF16 gradient from AttnRes depth one, [tokens, model_dim].
	pub dy: &'a Tensor,
	/// E4M3 lookup table, FP32 master and BF16 momentum, [vocabulary, model_dim].
	pub weights: &'a Tensor,
	pub master: &'a Tensor,
	pub momentum: &'a Tensor,
	pub params: Lion,
}

impl EmbeddingKernel {
	pub fn new(
		device: Rc<CudaDevice>,
		diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		let dir = Path::new("cache/kernels/embedding");
		std::fs::create_dir_all(dir).map_err(|err| {
			diag.add_error(format!("failed to create {}: {err}", dir.display()));
			KernelGeneratorError
		})?;
		let ptx = dir.join("kernel.ptx");
		let cubin = dir.join("kernel.cubin");
		kernel_build::compile_kernel_ptx(Path::new("cuda/embedding.cu"), &ptx, diag)?;
		kernel_build::compile_kernel_cubin(&ptx, &cubin, diag)?;
		let kernel = kernel_build::load_cubin_kernel(&device.stream, &cubin, "kernel", 0, diag)?;
		let backward_lion = kernel_build::load_cubin_kernel(&device.stream, &cubin, "backward_lion", 0, diag)?;
		Ok(Self { device, kernel, backward_lion })
	}

	pub fn launch(&self, args: EmbeddingArgs<'_>) -> Result<(), ErrPack<TensorOpError>> {
		self.submit(args, Direct)
	}

	fn dimensions(
		&self, ids: &Tensor, weights: &Tensor, rows: &Tensor, dtype: DType,
	) -> Result<[usize; 3], ErrPack<TensorOpError>> {
		const OP: &str = "Embedding";
		let [vocab, dim] = tensor_check::matrix_shape(
			OP,
			"weights",
			weights,
			[None, None],
			&self.device,
			DType::E4m3,
		)?;
		let [tokens, _] = tensor_check::matrix_shape(
			OP,
			"token rows",
			rows,
			[None, Some(dim)],
			&self.device,
			dtype,
		)?;
		tensor_check::vector_shape(OP, "ids", ids, tokens, &self.device, DType::UInt16)?;
		if vocab > 65536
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
		if tensor_check::overlaps(weights, rows) || tensor_check::overlaps(ids, rows)
			|| tensor_check::overlaps(ids, weights)
		{
			return Err(ErrPack::new(
				TensorOpError::Other,
				"Embedding requires distinct IDs, weights and token rows",
			));
		}
		Ok([tokens, vocab, dim])
	}

	/// Run after the last AttnRes backward call, with the same IDs as lookup.
	pub fn add_backward<'a>(
		&'a self, graph: &mut CudaGraph<'a>, args: EmbeddingBackwardArgs<'a>, deps: &[Node],
	) -> Result<Node, ErrPack<TensorOpError>> {
		const OP: &str = "Embedding backward";
		let EmbeddingBackwardArgs { ids, weights, dy, master, momentum, mut params } = args;
		let [tokens, vocab, dim] = self.dimensions(ids, weights, dy, DType::Bf16)?;
		let shape = [Some(vocab), Some(dim)];
		tensor_check::matrix_shape(OP, "master", master, shape, &self.device, DType::F32)?;
		tensor_check::matrix_shape(OP, "momentum", momentum, shape, &self.device, DType::Bf16)?;
		// Tensor views can start inside a CUDA allocation. Lion::Four<T> uses
		// vector loads and stores aligned to four elements of the operand.
		for t in [weights, dy, master, momentum] {
			if !t.device_ptr().ptr.addr().is_multiple_of(4 * t.dtype().bits() / 8) {
				return Err(ErrPack::new(TensorOpError::Other, "misaligned embedding backward buffer"));
			}
		}
		if !params.valid() {
			return Err(ErrPack::new(TensorOpError::Other, "invalid embedding Lion parameters"));
		}
		let overlaps = |t| tensor_check::overlaps(t, master) || tensor_check::overlaps(t, momentum);
		if tensor_check::overlaps(master, momentum) || [ids, weights, dy].into_iter().any(overlaps) {
			return Err(ErrPack::new(TensorOpError::Other, "embedding optimizer requires distinct buffers"));
		}
		let [mut ids, mut dy, mut w, mut m, mut codes] =
			[ids, dy, master, momentum, weights].map(Tensor::device_ptr);
		let mut vocab = vocab as u32;
		// SAFETY: Matches backward_lion in embedding.cu. A block updates a complete stripe.
		unsafe {
			(graph, deps).launch(
				&self.device, &self.backward_lion, [tokens, dim / STRIPE, 1], [THREADS, 1, 1], 0,
				&mut [
					(&raw mut ids).cast(), (&raw mut vocab).cast(), (&raw mut dy).cast(),
					(&raw mut w).cast(), (&raw mut m).cast(), (&raw mut codes).cast(),
					(&raw mut params).cast(),
				],
			)
		}
	}
}

impl<'a> GraphKernel<'a> for EmbeddingKernel {
	type Args = EmbeddingArgs<'a>;

	fn submit<T: LaunchTarget<'a>>(
		&'a self,
		args: Self::Args,
		target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		let EmbeddingArgs { ids, weights, output } = args;
		let [tokens, vocab, dim] = self.dimensions(ids, weights, output, DType::E4m3)?;
		if [weights, output].iter().any(|t| !t.device_ptr().ptr.addr().is_multiple_of(16)) {
			return Err(ErrPack::new(TensorOpError::Other, "misaligned embedding lookup buffer"));
		}
		let [mut ids, mut weights, mut output] = [ids, weights, output].map(Tensor::device_ptr);
		let mut vocab = vocab as u32;
		let mut raw = [
			(&raw mut ids).cast::<c_void>(),
			(&raw mut weights).cast(),
			(&raw mut output).cast(),
			(&raw mut vocab).cast(),
		];
		// SAFETY: Matches embedding.cu. Each block copies a full aligned stripe.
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
				safetensors::tensor::TensorView::new(safetensors::Dtype::F8_E4M3, vec![5, dim], &bytes)?;
			let weights = Tensor::from_safetensors_view(&view, device.clone())?;
			let history = Tensor::new_empty(&[2, 5, dim], DType::E4m3, device.clone())?;
			let output = history.select(0)?;
			let result = Tensor::new_empty(output.shape(), DType::E4m3, host.clone())?;
			let args = EmbeddingArgs {
				ids: &ids,
				weights: &weights,
				output: &output,
			};
			assert!(kernel.launch(EmbeddingArgs { output: &weights, ..args }).is_err());
			assert!(kernel.launch(EmbeddingArgs { ids: &output, ..args }).is_err());
			let int8 = Tensor::new_empty(weights.shape(), DType::Int8, device.clone())?;
			assert!(kernel.launch(EmbeddingArgs { weights: &int8, ..args }).is_err());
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
					assert_eq!(row, &bytes[id * dim..(id + 1) * dim], "embedding ID {id}");
				}
			}
		}
		Ok(())
	}
}
