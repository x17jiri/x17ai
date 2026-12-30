//------------------------------------------------------------------------------
//
// Copyright 2025 Jiri Bobek. All rights reserved.
// License: GPL 3.0 or later. See LICENSE.txt for details.
//
//------------------------------------------------------------------------------

use std::hint::cold_path;
use std::path::Path;
use std::ptr::NonNull;
use std::rc::Rc;

use crate::device::cpu::CPUDevice;
use crate::device::{Device, DevicePtr};
use crate::dtype::{DType, UnsupportedDTypeError};
use crate::literal::TensorLiteral;
use crate::shape::ShapeHelper;
use crate::tensor::dim_index::DimIndex;
use crate::{DeviceAllocError, ErrPack, ShapeOverflowError, TensorOpError};

pub mod dim_index;

// Tensor views keep the allocation alive and only the base pointer is freed.
struct Storage {
	device_is_cpu: bool,
	device: Rc<dyn Device>,
	device_ptr: DevicePtr,
	bytes: usize,
}

pub struct Tensor {
	dtype: DType,

	device_ptr: DevicePtr,
	elems: usize,
	bytes: usize,

	storage: Rc<Storage>,

	shape: Box<[usize]>,
}

impl Tensor {
	pub fn dtype(&self) -> DType {
		self.dtype
	}

	pub fn ndim(&self) -> usize {
		self.shape.len()
	}

	pub fn shape(&self) -> &[usize] {
		&self.shape
	}

	/// Reinterpret the same contiguous bytes without converting or copying them.
	/// The caller schedules writes after the old view's last reader.
	pub fn view_dtype(&self, dtype: DType, shape: &[usize]) -> Result<Self, ErrPack<TensorOpError>> {
		let layout = ShapeHelper::new(dtype, shape)?;
		// SAFETY: Only inspect the alignment of the CPU or CUDA byte address.
		let address = unsafe { self.device_ptr.as_ptr::<u8>().addr() };
		if layout.bytes() != self.bytes || !address.is_multiple_of(dtype.bits() / 8) {
			return Err(ErrPack::new(TensorOpError::Other, "tensor view requires equal byte size and aligned storage"));
		}
		Ok(Self {
			dtype,
			device_ptr: self.device_ptr,
			elems: layout.elems(),
			bytes: self.bytes,
			storage: self.storage.clone(),
			shape: shape.into(),
		})
	}

	/// Reuse a contiguous prefix of this view, with the same element type.
	pub fn prefix(&self, shape: &[usize]) -> Result<Self, ErrPack<TensorOpError>> {
		let layout = ShapeHelper::new(self.dtype, shape)?;
		if layout.bytes() > self.bytes {
			return Err(ErrPack::new(TensorOpError::Other, "tensor prefix exceeds the current view"));
		}
		Ok(Self {
			dtype: self.dtype,
			device_ptr: self.device_ptr,
			elems: layout.elems(),
			bytes: layout.bytes(),
			storage: self.storage.clone(),
			shape: shape.into(),
		})
	}

	#[inline(never)]
	pub fn reshape(mut self, shape: &[usize]) -> Result<Self, ErrPack<TensorOpError>> {
		let Ok(shape_helper) = ShapeHelper::new(self.dtype, shape) else {
			cold_path();
			return Err(ShapeOverflowError.into());
		};
		if shape_helper.elems() != self.elems || shape_helper.bytes() != self.bytes {
			cold_path();
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"cannot reshape tensor with shape {:?} to {:?}",
				self.shape,
				shape,
			)));
		}
		self.shape = shape.into();
		Ok(self)
	}

	pub fn size<D: DimIndex>(&self, dim: D) -> usize {
		match dim.resolve_index(self.shape.len()) {
			Ok(d) => unsafe { *self.shape.get_unchecked(d) },
			Err(_) => 1,
		}
	}

	pub fn elems(&self) -> usize {
		self.elems
	}

	pub fn bytes(&self) -> usize {
		self.bytes
	}

	pub fn is_on_cpu(&self) -> bool {
		self.storage.device_is_cpu
	}

	pub fn is_pinned(&self) -> bool {
		self.storage.device.is_pinned()
	}

	#[inline]
	pub fn is_on_device(&self, device: &dyn Device) -> bool {
		let device = device as *const dyn Device as *const ();
		let my_device = self.storage.device.as_ref() as *const dyn Device as *const ();
		my_device == device
	}

	pub fn device_ptr(&self) -> DevicePtr {
		self.device_ptr
	}

	/// View a contiguous range of rows without copying the matrix.
	pub fn rows(&self, range: std::ops::Range<usize>) -> Result<Self, ErrPack<TensorOpError>> {
		let &[rows, cols] = self.shape() else {
			return Err(ErrPack::new(TensorOpError::Other, "rows requires a matrix"));
		};
		if range.start >= range.end || range.end > rows {
			return Err(ErrPack::new(TensorOpError::Other, "invalid matrix row range"));
		}
		let mut view = self.prefix(&[range.len(), cols])?;
		// SAFETY: The range is within this contiguous view and rows is nonzero.
		view.device_ptr = unsafe {
			self.storage.device.offset_ptr(self.device_ptr, range.start * (self.bytes / rows))
		};
		Ok(view)
	}

	/// Select one entry along the first axis, sharing storage with the parent.
	/// Shape [n, ...] becomes [...]. Negative indices count from the end.
	pub fn select<I: DimIndex>(&self, index: I) -> Result<Self, ErrPack<TensorOpError>> {
		let Some((&count, shape)) = self.shape().split_first() else {
			return Err(ErrPack::new(TensorOpError::Other, "cannot select from a scalar"));
		};
		let index = match index.resolve_index(count) {
			Ok(i) if i < count => i,
			_ => return Err(ErrPack::new(TensorOpError::Other, format!(
				"selection index out of bounds for first dimension of size {count}",
			))),
		};

		// All supported dtypes occupy whole bytes. Use this view's pointer
		// so repeated selections compose even after a reshape.
		let bytes = self.bytes / count;
		Ok(Self {
			dtype: self.dtype,
			device_ptr: unsafe {
				self.storage.device.offset_ptr(self.device_ptr, index * bytes)
			},
			elems: self.elems / count,
			bytes,
			storage: self.storage.clone(),
			shape: shape.into(),
		})
	}

	/// Upload into an existing device tensor, including a view.
	pub fn copy_from_cpu(&self, src: &Self) -> Result<(), ErrPack<TensorOpError>> {
		if !src.is_on_cpu() || src.dtype != self.dtype || src.shape != self.shape {
			return Err(ErrPack::new(TensorOpError::Other, "expected matching CPU source and destination"));
		}
		if self.is_on_cpu() {
			// Pinned staging buffers can be refilled between graph launches.
			// SAFETY: Both are host ranges of the same size, possibly overlapping views.
			unsafe {
				std::ptr::copy(src.device_ptr.as_ptr::<u8>(), self.device_ptr.as_ptr(), self.bytes);
			}
			return Ok(());
		}
		// SAFETY: Source is host memory and both allocations cover the same byte count.
		unsafe {
			self.storage.device.upload_data(
				NonNull::new_unchecked(src.device_ptr.as_ptr::<u8>()), self.device_ptr, self.bytes,
			)
		}
	}

	#[inline(never)]
	pub fn to_cpu(self) -> Result<Self, ErrPack<TensorOpError>> {
		if self.storage.device_is_cpu {
			return Ok(self);
		}
		self.copy_to_cpu()
	}

	/// Take a snapshot while keeping the original allocation available for replay.
	pub fn copy_to_cpu(&self) -> Result<Self, ErrPack<TensorOpError>> {
		let result = Self::new_empty(self.shape(), self.dtype, CPUDevice::new())?;
		if self.is_on_cpu() {
			result.copy_from_cpu(self)?;
			return Ok(result);
		}
		unsafe {
			self.storage.device.download_data(
				self.device_ptr,
				NonNull::new_unchecked(result.device_ptr.as_ptr::<u8>()),
				self.bytes(),
			)?;
		}
		Ok(result)
	}

	#[inline(never)]
	pub fn new(
		literal: &dyn TensorLiteral,
		device: Rc<dyn Device>,
	) -> Result<Self, ErrPack<TensorOpError>> {
		let result = Self::new_empty(literal.shape(), literal.dtype(), device)?;
		unsafe {
			result.storage.device.upload_data(
				NonNull::from_ref(literal.data()).cast(),
				result.device_ptr,
				literal.data().len(),
			)?;
		}
		Ok(result)
	}

	#[inline(never)]
	pub fn from_safetensors_view(
		view: &safetensors::tensor::TensorView<'_>,
		device: Rc<dyn Device>,
	) -> Result<Self, ErrPack<TensorOpError>> {
		let Ok(dtype) = DType::try_from(safetensors::tensor::View::dtype(&view)) else {
			cold_path();
			return Err(UnsupportedDTypeError.into());
		};

		let data = safetensors::tensor::View::data(&view);
		let result = Self::new_empty(safetensors::tensor::View::shape(&view), dtype, device)?;
		debug_assert_eq!(data.len(), result.bytes());

		unsafe {
			result.storage.device.upload_data(
				NonNull::from_ref(data.as_ref()).cast(),
				result.device_ptr,
				result.bytes(),
			)?;
		}
		Ok(result)
	}

	#[inline(never)]
	pub fn from_safetensors_file(
		filename: impl AsRef<std::path::Path>,
		device: Rc<dyn Device>,
	) -> Result<Self, ErrPack<TensorOpError>> {
		let file = std::fs::File::open(filename)?;
		// SAFETY: The mapping is read-only and kept alive until after the tensor bytes are uploaded.
		let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
		let safetensors = safetensors::SafeTensors::deserialize(&mmap)?;
		let mut tensors = safetensors.tensors();
		if tensors.len() != 1 {
			cold_path();
			return Err(ErrPack::new(
				TensorOpError::InvalidSafeTensors,
				format!("expected exactly one tensor, found {}", tensors.len()),
			));
		}
		let Some((_name, view)) = tensors.pop() else {
			cold_path();
			return Err(ErrPack::new(
				TensorOpError::InvalidSafeTensors,
				"expected exactly one tensor, found 0",
			));
		};
		Self::from_safetensors_view(&view, device)
	}

	#[inline(never)]
	pub fn new_empty(
		shape: &[usize],
		dtype: DType,
		device: Rc<dyn Device>,
	) -> Result<Self, ErrPack<TensorOpError>> {
		let Ok(shape_helper) = ShapeHelper::new(dtype, shape) else {
			cold_path();
			return Err(ShapeOverflowError.into());
		};

		let elems = shape_helper.elems();
		let bytes = shape_helper.bytes();
		let device_is_cpu = device.is_cpu();

		// Empty tensors still need a valid allocation on CPU and CUDA.
		let allocation_bytes = bytes.max(1);
		let Ok(device_ptr) = (unsafe { device.new_buffer(allocation_bytes) }) else {
			cold_path();
			return Err(DeviceAllocError.into());
		};

		Ok(Self {
			dtype,
			device_ptr,
			elems,
			bytes,
			storage: Rc::new(Storage { device_is_cpu, device, device_ptr, bytes: allocation_bytes }),
			shape: shape.into(),
		})
	}

	#[inline(never)]
	pub fn save_safetensors_file(
		&self,
		filename: impl AsRef<Path>,
	) -> Result<(), ErrPack<TensorOpError>> {
		let path = filename.as_ref();
		if let Some(parent) = path.parent() && !parent.as_os_str().is_empty() {
			match std::fs::create_dir_all(parent) {
				Ok(()) => {},
				Err(err) => {
					return Err(TensorOpError::new_io_error(format!(
						"failed to create tensor output directory {}: {err}",
						parent.display()
					)));
				},
			}
		}

		if !self.storage.device_is_cpu {
			return Err(ErrPack::new(
				TensorOpError::Device,
				"save_safetensors_file requires a CPU tensor; call to_cpu() first",
			));
		}

		let data = if self.bytes() == 0 {
			&[]
		} else {
			unsafe { std::slice::from_raw_parts(self.device_ptr.as_ptr::<u8>(), self.bytes()) }
		};
		let view = safetensors::tensor::TensorView::new(
			self.dtype.into(),
			self.shape.to_vec(),
			data,
		)?;
		safetensors::serialize_to_file([("tensor", view)], &None, path)?;
		Ok(())
	}
}

impl Drop for Storage {
	fn drop(&mut self) {
		unsafe { self.device.drop_buffer(self.device_ptr, self.bytes) };
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::literal::TensorLiteral2D;

	#[test]
	fn scratch_dtype_view() -> Result<(), ErrPack<TensorOpError>> {
		let scratch = Tensor::new_empty(&[2, 64], DType::E4m3, CPUDevice::new())?;
		assert!(scratch.view_dtype(DType::Bf16, &[2, 64]).is_err());
		let g = scratch.view_dtype(DType::Bf16, &[2, 32])?;
		assert!(g.device_ptr() == scratch.device_ptr());
		assert_eq!(g.dtype(), DType::Bf16);
		assert_eq!(g.elems(), 64);
		drop(scratch);
		assert_eq!(g.select(1)?.bytes(), 64);
		Ok(())
	}

	#[test]
	fn select_nested_views() -> Result<(), ErrPack<TensorOpError>> {
		let matrix = Tensor::new(
			&TensorLiteral2D::new(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), CPUDevice::new(),
		)?;
		let tail = matrix.rows(1..2)?;
		assert_eq!(tail.shape(), &[1, 3]);
		assert!(tail.device_ptr() == matrix.select(1)?.device_ptr());
		assert!(tail.rows(0..2).is_err());
		assert!(tail.rows(1..1).is_err());
		let row = matrix.select(-1)?;
		assert_eq!(row.shape(), &[3]);
		assert_eq!(row.bytes(), 12);
		assert_eq!(row.dtype(), DType::F32);
		let prefix = row.prefix(&[1, 2])?;
		assert_eq!(prefix.shape(), &[1, 2]);
		assert_eq!(prefix.bytes(), 8);
		assert!(prefix.device_ptr() == row.device_ptr());
		assert!(prefix.prefix(&[3]).is_err());
		// SAFETY: The second row starts three floats into this CPU allocation.
		unsafe {
			assert_eq!(row.device_ptr().as_ptr::<f32>(), matrix.device_ptr().as_ptr::<f32>().add(3));
		}
		drop(matrix);
		let scalar = row.reshape(&[1, 1, 1, 3])?.select(0)?.select(0)?.select(0)?.select(1)?;
		assert_eq!(scalar.ndim(), 0);
		assert_eq!(scalar.elems(), 1);
		assert_eq!(scalar.bytes(), 4);
		assert!(scalar.select(0).is_err());
		// SAFETY: The scalar retains the original CPU storage.
		assert_eq!(unsafe { *scalar.device_ptr().as_ptr::<f32>() }, 5.0);
		Ok(())
	}

	#[test]
	fn select_bounds_and_empty_dimensions() -> Result<(), ErrPack<TensorOpError>> {
		let tensor = Tensor::new_empty(&[2, 0, 3], DType::Int8, CPUDevice::new())?;
		assert!(tensor.select(2_usize).is_err());
		assert!(tensor.select(-3).is_err());
		let empty = tensor.select(-2)?;
		assert_eq!(empty.shape(), &[0, 3]);
		assert_eq!(empty.bytes(), 0);
		assert_eq!(empty.elems(), 0);
		assert!(empty.select(0).is_err());
		Ok(())
	}

	#[test]
	#[ignore = "requires CUDA"]
	fn select_cuda_row() -> Result<(), ErrPack<TensorOpError>> {
		let device = crate::device::cuda::CudaDevice::new(0)?;
		let matrix = Tensor::new(
			&TensorLiteral2D::new(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), device.clone(),
		)?;
		let value = matrix.select(1)?.select(-1)?;
		assert!(value.is_on_device(device.as_ref()));
		drop(matrix);
		let cpu = value.to_cpu()?;
		device.synchronize()?;
		// SAFETY: The completed download contains one FP32 value.
		assert_eq!(unsafe { *cpu.device_ptr().as_ptr::<f32>() }, 6.0);
		Ok(())
	}
}
