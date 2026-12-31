//! Vocabulary projection and cross-entropy, followed by an optional in-place Lion step.

use std::ffi::c_void;
use std::path::Path;
use std::rc::Rc;

use super::cuda_shim::CudaKernel;
use super::graph::{GraphKernel, LaunchTarget};
use super::{CudaDevice, kernel_build, tensor_check};
use crate::dtype::DType;
use crate::tensor::Tensor;
use crate::{Diagnostics, ErrPack, KernelGeneratorError, TensorOpError};

// Checked against the CUDA constants in cuda/vocab.cu.
pub const DIM: usize = 2048;
pub const VOCAB: usize = 16384;
const THREADS: usize = 128;
const SMEM: usize = 66 * 1024;

pub struct VocabKernel {
	device: Rc<CudaDevice>,
	forward_dx: CudaKernel,
	backward_lion: CudaKernel,
}

pub use super::lion::Lion;

pub enum VocabOp<'a> {
	/// Writes FP32 loss in nats, base-2 L, full-magnitude BF16 dX and one hit flag per token.
	ForwardDx { loss: &'a Tensor, dx: &'a Tensor, hits: &'a Tensor },
	/// Reads L from ForwardDx before overwriting all three weight buffers.
	BackwardLion { remainder: &'a Tensor, momentum: &'a Tensor, params: Lion },
}

pub struct VocabArgs<'a> {
	pub x: &'a Tensor,
	pub weights: &'a Tensor,
	pub targets: &'a Tensor,
	pub lse: &'a Tensor,
	pub op: VocabOp<'a>,
}

impl VocabKernel {
	pub fn new(
		device: Rc<CudaDevice>,
		diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		let dir = Path::new("cache/kernels/vocab");
		std::fs::create_dir_all(dir).map_err(|err| {
			diag.add_error(format!("failed to create {}: {err}", dir.display()));
			KernelGeneratorError
		})?;
		let ptx = dir.join("kernel.ptx");
		let cubin = dir.join("kernel.cubin");
		kernel_build::compile_kernel_ptx(Path::new("cuda/vocab.cu"), &ptx, diag)?;
		kernel_build::compile_kernel_cubin(&ptx, &cubin, diag)?;
		let load = |name, diag: &mut Diagnostics| {
			kernel_build::load_cubin_kernel(&device.stream, &cubin, name, SMEM, diag)
		};
		let forward_dx = load("forward_dx", diag)?;
		let backward_lion = load("backward_lion", diag)?;
		Ok(Self { device, forward_dx, backward_lion })
	}
}

impl<'a> GraphKernel<'a> for VocabKernel {
	type Args = VocabArgs<'a>;

	fn submit<T: LaunchTarget<'a>>(
		&'a self,
		args: Self::Args,
		target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		const OP: &str = "Vocabulary";
		let VocabArgs { x, weights, targets, lse, op } = args;
		let device = &self.device;
		let [tokens, _] =
			tensor_check::matrix_shape(OP, "x", x, [None, Some(DIM)], device, DType::Int8)?;
		let shape = [Some(VOCAB), Some(DIM)];
		tensor_check::matrix_shape(OP, "weights", weights, shape, device, DType::Int8)?;
		tensor_check::vector_shape(OP, "targets", targets, tokens, device, DType::UInt16)?;
		tensor_check::vector_shape(OP, "lse", lse, tokens, device, DType::F32)?;
		if tokens > u32::MAX as usize / DIM || x.device_ptr() == weights.device_ptr() {
			return Err(ErrPack::new(
				TensorOpError::Other,
				"invalid vocabulary input size or alias",
			));
		}
		let [mut x, mut w, mut ids, mut l] = [x, weights, targets, lse].map(Tensor::device_ptr);
		let common = [
			(&raw mut x).cast::<c_void>(),
			(&raw mut w).cast(),
			(&raw mut ids).cast(),
			(&raw mut l).cast(),
		];
		let block = [THREADS, 1, 1];
		match op {
			VocabOp::ForwardDx { loss, dx, hits } => {
				tensor_check::vector_shape(OP, "loss", loss, tokens, device, DType::F32)?;
				tensor_check::vector_shape(OP, "hits", hits, tokens, device, DType::UInt16)?;
				tensor_check::matrix_shape(
					OP,
					"dx",
					dx,
					[Some(tokens), Some(DIM)],
					device,
					DType::Bf16,
				)?;
				if !tokens.is_multiple_of(8) || tensor_check::overlaps(loss, lse)
					|| tensor_check::overlaps(dx, loss) || tensor_check::overlaps(dx, lse)
					|| [args.x, args.weights, args.targets, args.lse, loss, dx].iter().any(|t| tensor_check::overlaps(t, hits))
				{
					return Err(ErrPack::new(
						TensorOpError::Other,
						"forward_dx requires 8-token tiles and distinct loss, L, dX and hit flags",
					));
				}
				let [mut loss, mut dx, mut hits] = [loss, dx, hits].map(Tensor::device_ptr);
				let [x, w, ids, l] = common;
				let mut raw = [x, w, ids, l, (&raw mut loss).cast(), (&raw mut dx).cast(), (&raw mut hits).cast()];
				// SAFETY: Seven device pointers in forward_dx order, one block per eight tokens.
				unsafe {
					target.launch(
						device,
						&self.forward_dx,
						[tokens / 8, 1, 1],
						block,
						SMEM,
						&mut raw,
					)
				}
			},
			VocabOp::BackwardLion { remainder, momentum, mut params } => {
				tensor_check::matrix_shape(
					OP,
					"remainder",
					remainder,
					shape,
					device,
					DType::Int16,
				)?;
				tensor_check::matrix_shape(OP, "momentum", momentum, shape, device, DType::Bf16)?;
				if !tokens.is_multiple_of(16) || !params.valid() {
					return Err(ErrPack::new(
						TensorOpError::Other,
						"backward_lion requires 16-token tiles and valid Lion parameters",
					));
				}
				let mut n = tokens as u32;
				let [mut r, mut m] = [remainder, momentum].map(Tensor::device_ptr);
				let [x, w, ids, l] = common;
				let mut raw = [
					(&raw mut n).cast(),
					x,
					w,
					ids,
					l,
					(&raw mut r).cast(),
					(&raw mut m).cast(),
					(&raw mut params).cast(),
				];
				// SAFETY: backward_lion takes u32 tokens, six device pointers and a C-layout Lion by value.
				unsafe {
					target.launch(
						device,
						&self.backward_lion,
						[VOCAB / 8, 1, 1],
						block,
						SMEM,
						&mut raw,
					)
				}
			},
		}
	}
}

#[test]
#[ignore = "requires CUDA and nvcc"]
fn vocab_target_at_maximum() -> Result<(), Box<dyn std::error::Error>> {
	use super::graph::Direct;
	use crate::literal::TensorLiteral1D;
	use safetensors::tensor::{Dtype, TensorView};

	let device = CudaDevice::new(0)?;
	let mut diag = Diagnostics::new();
	let kernel = VocabKernel::new(device.clone(), &mut diag)
		.map_err(|_| diag.list.into_iter().map(|d| d.message).collect::<Vec<_>>().join("\n"))?;
	// Positive inputs have two tied winners in different vocabulary tiles.
	// Negative inputs have a unique winner. Zero ties every vocabulary item.
	let mut codes = vec![0_u8; VOCAB * DIM];
	codes[DIM..2*DIM].fill(3);
	codes[(VOCAB-1)*DIM..].fill(3);
	codes[2*DIM..3*DIM].fill((-2_i8) as u8);
	let view = TensorView::new(Dtype::I8, vec![VOCAB, DIM], &codes)?;
	let weights = Tensor::from_safetensors_view(&view, device.clone())?;
	let rows = [1_i8, 2, 1, -3, -1, 0, 0, 7].map(|v| [v as u8; DIM]);
	let ids = [1_u16, (VOCAB-1) as u16, 2, 2, 0, 0, 1, 0];
	let view = TensorView::new(Dtype::I8, vec![8, DIM], rows.as_flattened())?;
	let x = Tensor::from_safetensors_view(&view, device.clone())?;
	let targets = Tensor::new(&TensorLiteral1D::new(&ids), device.clone())?;
	let lse = Tensor::new_empty(&[8], DType::F32, device.clone())?;
	let loss = Tensor::new_empty(&[8], DType::F32, device.clone())?;
	let hits = Tensor::new_empty(&[8], DType::UInt16, device.clone())?;
	let dx = Tensor::new_empty(&[8, DIM], DType::Bf16, device.clone())?;
	let op = VocabOp::ForwardDx { loss: &loss, dx: &dx, hits: &hits };
	kernel.submit(VocabArgs { x: &x, weights: &weights, targets: &targets, lse: &lse, op }, Direct)?;
	let result = hits.copy_to_cpu()?;
	device.synchronize()?;
	// SAFETY: Synchronized CPU copy of eight u16 hit flags.
	let actual = unsafe { std::slice::from_raw_parts(result.device_ptr().as_ptr::<u16>(), 8) };
	assert_eq!(actual, [1, 1, 0, 1, 0, 1, 1, 0]);
	Ok(())
}
