use std::ffi::c_void;
use std::path::Path;
use std::rc::Rc;

use crate::dtype::DType;
use crate::tensor::Tensor;
use crate::{Diagnostics, ErrPack, KernelGeneratorError, TensorOpError};

use super::{CudaDevice, cuda_shim::CudaKernel, kernel_build, tensor_check};

pub struct ResidualBackwardKernel {
	device: Rc<CudaDevice>,
	kernel: CudaKernel,
}

impl ResidualBackwardKernel {
	pub fn new(device: Rc<CudaDevice>, diag: &mut Diagnostics) -> Result<Self, KernelGeneratorError> {
		let dir = Path::new("cache/kernels/residual_bwd_f8");
		std::fs::create_dir_all(dir).map_err(|err| {
			diag.add_error(format!("failed to create {}: {err}", dir.display()));
			KernelGeneratorError
		})?;
		let ptx = dir.join("kernel.ptx");
		let cubin = dir.join("kernel.cubin");
		kernel_build::compile_kernel_ptx(Path::new("cuda/residual_bwd_f8.cu"), &ptx, diag)?;
		kernel_build::compile_kernel_cubin(&ptx, &cubin, diag)?;
		let kernel = kernel_build::load_cubin_kernel(&device.stream, &cubin, "kernel", 0, diag)?;
		Ok(Self { device, kernel })
	}

	/// All tensors use E4M3 with subnormals flushed to zero. The paired columns
	/// of backvec and dp follow the gate/update order of the output projection.
	pub fn launch(
		&self, dy: &Tensor, backvec: &Tensor, dx_skip: &Tensor, dp: &Tensor,
	) -> Result<(), ErrPack<TensorOpError>> {
		const OP: &str = "Gated residual backward";
		const THREADS: usize = 128;
		const ELEMS_PER_BLOCK: usize = 4 * THREADS;
		let [rows, cols] = tensor_check::matrix_shape(
			OP, "dy", dy, [None, None], &self.device, DType::E4m3,
		)?;
		// The CUDA kernel indexes the flat dy array in groups of four.
		if dy.elems() > u32::MAX as usize || dy.elems() % ELEMS_PER_BLOCK != 0 {
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"{OP} requires a multiple of {ELEMS_PER_BLOCK} elements fitting in u32, got {}",
				dy.elems(),
			)));
		}
		for (name, tensor, width) in [("backvec", backvec, 2*cols), ("dx_skip", dx_skip, cols), ("dp", dp, 2*cols)] {
			tensor_check::matrix_shape(
				OP, name, tensor, [Some(rows), Some(width)], &self.device, DType::E4m3,
			)?;
		}

		// DevicePtr is transparent over a pointer. The driver copies each pointer
		// argument from host storage in the order of the CUDA kernel signature.
		let mut ptrs = [dy, backvec, dx_skip, dp].map(Tensor::device_ptr);
		let mut args = ptrs.each_mut().map(|p| std::ptr::from_mut(p).cast::<c_void>());
		unsafe {
			self.kernel.launch(
				&self.device.stream, [dy.elems() / ELEMS_PER_BLOCK, 1, 1],
				[THREADS, 1, 1], 0, &mut args,
			)
		}
	}
}
