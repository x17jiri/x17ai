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
pub const VOCAB: usize = 32768;
const THREADS: usize = 128;
const SMEM: usize = 66 * 1024;

pub struct VocabKernel {
	device: Rc<CudaDevice>,
	forward_dx: CudaKernel,
	backward_lion: CudaKernel,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lion {
	pub lr: f32,
	pub beta1: f32,
	pub beta2: f32,
	pub decay: f32,
}

pub enum VocabOp<'a> {
	/// Writes FP32 loss in nats, base-2 L, E4M3 dX at RMS 8 and its FP32 decode scale.
	ForwardDx { loss: &'a Tensor, dx: &'a Tensor, dx_scale: &'a Tensor },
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
			VocabOp::ForwardDx { loss, dx, dx_scale } => {
				tensor_check::vector_shape(OP, "loss", loss, tokens, device, DType::F32)?;
				tensor_check::vector_shape(OP, "dx_scale", dx_scale, tokens, device, DType::F32)?;
				tensor_check::matrix_shape(
					OP,
					"dx",
					dx,
					[Some(tokens), Some(DIM)],
					device,
					DType::E4m3,
				)?;
				if !tokens.is_multiple_of(8) || tensor_check::overlaps(loss, lse)
					|| tensor_check::overlaps(dx_scale, loss) || tensor_check::overlaps(dx_scale, lse)
				{
					return Err(ErrPack::new(
						TensorOpError::Other,
						"forward_dx requires 8-token tiles and distinct loss, L and dX scale",
					));
				}
				let [mut loss, mut dx, mut scale] = [loss, dx, dx_scale].map(Tensor::device_ptr);
				let [x, w, ids, l] = common;
				let mut raw = [x, w, ids, l, (&raw mut loss).cast(), (&raw mut dx).cast(), (&raw mut scale).cast()];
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
				if !tokens.is_multiple_of(16)
					|| !params.lr.is_finite()
					|| params.lr < 0.0
					|| !params.decay.is_finite()
					|| params.decay < 0.0
					|| !(0.0..1.0).contains(&params.beta1)
					|| !(0.0..1.0).contains(&params.beta2)
				{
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
