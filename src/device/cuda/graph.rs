//! Explicit CUDA graphs for fixed buffers. Dependencies must include buffer
//! reuse as well as data flow. Independent nodes may run concurrently.

use std::ffi::{CStr, c_char, c_void};
use std::ptr::{self, NonNull};
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

use smallvec::SmallVec;

use super::CudaDevice;
use super::cuda_shim::{CudaKernel, CudaKernelHandle, CudaStreamHandle};
use crate::device::{Device, DevicePtr};
use crate::tensor::Tensor;
use crate::{DeviceAllocError, ErrPack, TensorOpError};

type Result<T> = std::result::Result<T, ErrPack<TensorOpError>>;
type Handle = *mut c_void;

// Keep versioned CUDA parameter structs in the C++ shim.
unsafe extern "C" {
	fn cuGetErrorString(error: i32, message: *mut *const c_char) -> i32;
	fn cuGraphCreate(graph: *mut Handle, flags: u32) -> i32;
	fn cuGraphDestroy(graph: Handle) -> i32;
	fn x17ai_graph_instantiate(context: Handle, exec: *mut Handle, graph: Handle) -> i32;
	fn cuGraphExecDestroy(exec: Handle) -> i32;
	fn cuGraphLaunch(exec: Handle, stream: *mut CudaStreamHandle) -> i32;
	fn x17ai_graph_kernel(
		node: *mut Handle,
		graph: Handle,
		deps: *const Handle,
		count: usize,
		kernel: *mut CudaKernelHandle,
		grid: *const u32,
		block: *const u32,
		smem: u32,
		args: *mut Handle,
	) -> i32;
	fn x17ai_graph_copy(
		node: *mut Handle,
		graph: Handle,
		deps: *const Handle,
		count: usize,
		context: Handle,
		upload: bool,
		host: Handle,
		device: Handle,
		bytes: usize,
	) -> i32;
	fn x17ai_pinned_alloc(context: Handle, ptr: *mut Handle, bytes: usize) -> i32;
	fn cuMemFreeHost(ptr: Handle) -> i32;
}

fn check(op: &str, code: i32) -> Result<()> {
	if code == 0 {
		return Ok(());
	}
	let mut msg = ptr::null();
	// SAFETY: CUDA provides a static, null-terminated string for known errors.
	let reason = unsafe {
		if cuGetErrorString(code, &raw mut msg) == 0 && !msg.is_null() {
			CStr::from_ptr(msg).to_string_lossy()
		} else {
			"unknown CUDA error".into()
		}
	};
	Err(ErrPack::new(TensorOpError::Device, format!("{op} failed ({code}): {reason}")))
}

// Drop cannot propagate driver errors. Report failures without panicking during unwinding.
fn cleanup(op: &str, code: i32) {
	if let Err(error) = check(op, code) {
		eprintln!("{error}");
	}
}

/// Host storage for graph transfers. Allocate once and reuse across launches.
pub struct PinnedCPUDevice(Rc<CudaDevice>);

impl PinnedCPUDevice {
	pub fn new(device: Rc<CudaDevice>) -> Rc<Self> {
		Rc::new(Self(device))
	}
}

impl Device for PinnedCPUDevice {
	fn name(&self) -> &'static str {
		"Pinned CPU"
	}
	fn is_cpu(&self) -> bool {
		true
	}
	fn is_pinned(&self) -> bool {
		true
	}

	unsafe fn new_buffer(&self, bytes: usize) -> std::result::Result<DevicePtr, DeviceAllocError> {
		let mut ptr = ptr::null_mut();
		let code = unsafe { x17ai_pinned_alloc(self.0.stream.cuda_context(), &raw mut ptr, bytes) };
		if code != 0 {
			return Err(DeviceAllocError);
		}
		Ok(DevicePtr::new(ptr.cast()))
	}

	unsafe fn drop_buffer(&self, ptr: DevicePtr, _bytes: usize) {
		cleanup("cuMemFreeHost", unsafe { cuMemFreeHost(ptr.as_ptr()) });
	}

	unsafe fn upload_data(&self, src: NonNull<u8>, dst: DevicePtr, bytes: usize) -> Result<()> {
		unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst.as_ptr(), bytes) };
		Ok(())
	}

	unsafe fn download_data(&self, src: DevicePtr, dst: NonNull<u8>, bytes: usize) -> Result<()> {
		unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst.as_ptr(), bytes) };
		Ok(())
	}
}

/// An operation already added to this graph.
#[derive(Clone, Copy)]
pub struct Node {
	owner: usize,
	handle: Handle,
}

/// Builds an explicit graph. The device, kernels and tensors are borrowed
/// through the lifetime of the executable returned by `instantiate`.
pub struct CudaGraph<'a> {
	device: &'a CudaDevice,
	id: usize,
	handle: Handle,
}

impl<'a> CudaGraph<'a> {
	pub fn new(device: &'a CudaDevice) -> Result<Self> {
		static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
		let mut handle = ptr::null_mut();
		check("cuGraphCreate", unsafe { cuGraphCreate(&raw mut handle, 0) })?;
		Ok(Self {
			device,
			id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
			handle,
		})
	}

	fn insert(
		&self,
		deps: &[Node],
		op: &str,
		add: impl FnOnce(*mut Handle, Handle, *const Handle, usize) -> i32,
	) -> Result<Node> {
		let mut handles = SmallVec::<[Handle; 4]>::new();
		for dep in deps {
			if dep.owner != self.id || handles.contains(&dep.handle) {
				return Err(ErrPack::new(
					TensorOpError::Other,
					"foreign or duplicate graph dependency",
				));
			}
			handles.push(dep.handle);
		}
		let mut handle = ptr::null_mut();
		let base = if handles.is_empty() { ptr::null() } else { handles.as_ptr() };
		check(op, add(&raw mut handle, self.handle, base, handles.len()))?;
		Ok(Node { owner: self.id, handle })
	}

	/// Add a typed kernel launch. Pass the usual kernel arguments, or
	/// `(args, eps)` for the AttnRes forward kernel.
	pub fn add_kernel<K: GraphKernel<'a>>(
		&mut self,
		kernel: &'a K,
		args: K::Args,
		deps: &[Node],
	) -> Result<Node> {
		kernel.submit(args, (self, deps))
	}

	/// Copy an entire pinned host tensor to a matching CUDA tensor.
	pub fn add_upload(&mut self, src: &'a Tensor, dst: &'a Tensor, deps: &[Node]) -> Result<Node> {
		self.copy(src, dst, true, deps)
	}

	/// Copy an entire CUDA tensor to a matching pinned host tensor.
	pub fn add_download(
		&mut self,
		src: &'a Tensor,
		dst: &'a Tensor,
		deps: &[Node],
	) -> Result<Node> {
		self.copy(dst, src, false, deps)
	}

	fn copy(
		&mut self,
		host: &'a Tensor,
		gpu: &'a Tensor,
		upload: bool,
		deps: &[Node],
	) -> Result<Node> {
		if !host.is_on_cpu() || !host.is_pinned() || !gpu.is_on_device(self.device) {
			return Err(ErrPack::new(
				TensorOpError::Device,
				"graph copy requires pinned CPU storage and a tensor on the graph device",
			));
		}
		if host.dtype() != gpu.dtype() || host.shape() != gpu.shape() || host.bytes() == 0 {
			return Err(ErrPack::new(
				TensorOpError::Other,
				"graph copy requires nonempty tensors of matching shape and dtype",
			));
		}
		let context = self.device.stream.cuda_context();
		// SAFETY: Both allocations cover the transfer and are borrowed through execution.
		self.insert(deps, "cuGraphAddMemcpyNode", |node, graph, list, count| unsafe {
			x17ai_graph_copy(
				node,
				graph,
				list,
				count,
				context,
				upload,
				host.device_ptr().as_ptr(),
				gpu.device_ptr().as_ptr(),
				host.bytes(),
			)
		})
	}

	/// Finalize the dependencies and create a reusable executable.
	pub fn instantiate(self) -> Result<CudaGraphExec<'a>> {
		let mut handle = ptr::null_mut();
		check("cuGraphInstantiate", unsafe {
			x17ai_graph_instantiate(self.device.stream.cuda_context(), &raw mut handle, self.handle)
		})?;
		Ok(CudaGraphExec { device: self.device, handle })
	}
}

impl Drop for CudaGraph<'_> {
	fn drop(&mut self) {
		cleanup("cuGraphDestroy", unsafe { cuGraphDestroy(self.handle) });
	}
}

/// Borrows the graph's kernels and buffers for all replays.
pub struct CudaGraphExec<'a> {
	device: &'a CudaDevice,
	handle: Handle,
}

impl CudaGraphExec<'_> {
	/// Submit the entire graph and wait once before returning host buffers to the caller.
	pub fn launch(&self) -> Result<()> {
		check("cuGraphLaunch", unsafe { cuGraphLaunch(self.handle, self.device.stream.handle()) })?;
		self.device.synchronize()
	}
}

impl Drop for CudaGraphExec<'_> {
	fn drop(&mut self) {
		cleanup("cuGraphExecDestroy", unsafe { cuGraphExecDestroy(self.handle) });
	}
}

/// A typed launcher that shares its argument preparation with direct execution.
pub trait GraphKernel<'a> {
	type Args;
	#[doc(hidden)]
	fn submit<T: LaunchTarget<'a>>(&'a self, args: Self::Args, target: T) -> Result<T::Output>;
}

#[doc(hidden)]
pub trait LaunchTarget<'a>: Sized {
	type Output;
	/// # Safety
	/// Arguments must match the kernel ABI. Referenced storage must live for 'a.
	unsafe fn launch(
		self,
		device: &'a CudaDevice,
		kernel: &'a CudaKernel,
		grid: [usize; 3],
		block: [usize; 3],
		smem: usize,
		args: &mut [Handle],
	) -> Result<Self::Output>;
}

pub(super) struct Direct;

impl<'a> LaunchTarget<'a> for Direct {
	type Output = ();
	unsafe fn launch(
		self,
		device: &'a CudaDevice,
		kernel: &'a CudaKernel,
		grid: [usize; 3],
		block: [usize; 3],
		smem: usize,
		args: &mut [Handle],
	) -> Result<()> {
		unsafe { kernel.launch(&device.stream, grid, block, smem, args) }
	}
}

impl<'a> LaunchTarget<'a> for (&mut CudaGraph<'a>, &[Node]) {
	type Output = Node;
	unsafe fn launch(
		self,
		device: &'a CudaDevice,
		kernel: &'a CudaKernel,
		grid: [usize; 3],
		block: [usize; 3],
		smem: usize,
		args: &mut [Handle],
	) -> Result<Node> {
		let (graph, deps) = self;
		if !ptr::eq(graph.device, device) {
			return Err(ErrPack::new(TensorOpError::Device, "kernel belongs to another device"));
		}
		let dim = |v| {
			u32::try_from(v).map_err(|_| {
				ErrPack::new(TensorOpError::Other, "CUDA launch dimension exceeds u32")
			})
		};
		let grid = grid.try_map(dim)?;
		let block = block.try_map(dim)?;
		let smem = dim(smem)?;
		// CUDA copies the parameter values before this call returns.
		graph.insert(deps, "cuGraphAddKernelNode", |node, graph, list, count| unsafe {
			x17ai_graph_kernel(
				node,
				graph,
				list,
				count,
				kernel.handle(),
				grid.as_ptr(),
				block.as_ptr(),
				smem,
				args.as_mut_ptr(),
			)
		})
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::Diagnostics;
	use crate::device::cpu::CPUDevice;
	use crate::device::cuda::attnres::{AttnResArgs, AttnResForwardKernel};
	use crate::dtype::DType;
	use crate::literal::TensorLiteral1D;

	#[test]
	#[ignore = "requires CUDA and nvcc"]
	fn graph_upload_kernel_download() -> std::result::Result<(), Box<dyn std::error::Error>> {
		const D: usize = 2048;
		let device = CudaDevice::new(0)?;
		let host = PinnedCPUDevice::new(device.clone());
		let input = Tensor::new_empty(&[1, 1, D], DType::E4m3, host.clone())?;
		let result = Tensor::new_empty(&[1, D], DType::Int8, host.clone())?;
		let query = Tensor::new(&TensorLiteral1D::new(&[0.0; D]), host)?;
		let q = Tensor::new_empty(query.shape(), DType::F32, device.clone())?;
		let history = Tensor::new_empty(input.shape(), DType::E4m3, device.clone())?;
		let output = Tensor::new_empty(result.shape(), DType::Int8, device.clone())?;
		let rrms = Tensor::new_empty(&[1, 1], DType::F32, device.clone())?;
		let saved_m = Tensor::new_empty(&[1, 1], DType::F32, device.clone())?;
		let mut diag = Diagnostics::new();
		let kernel = AttnResForwardKernel::new(device.clone(), D, &mut diag)
			.map_err(|_| diag.list.into_iter().map(|d| d.message).collect::<Vec<_>>().join("\n"))?;

		let pageable = Tensor::new_empty(input.shape(), DType::E4m3, CPUDevice::new())?;
		let mut graph = CudaGraph::new(&device)?;
		assert!(graph.add_upload(&pageable, &history, &[]).is_err());
		assert!(graph.add_upload(&input, &output, &[]).is_err());
		assert!(graph.add_download(&input, &history, &[]).is_err());
		let a = graph.add_upload(&input, &history, &[])?;
		let b = graph.add_upload(&query, &q, &[])?;
		let mut other = CudaGraph::new(&device)?;
		assert!(other.add_upload(&input, &history, &[a]).is_err());
		let args = AttnResArgs {
			query: &q,
			history: &history,
			rrms: &rrms,
			saved_m: &saved_m,
			depth: 1,
			output: &output,
		};
		let mix = graph.add_kernel(&kernel, (args, 1e-6), &[a, b])?;
		graph.add_download(&output, &result, &[mix])?;
		let exec = graph.instantiate()?;

		// At depth one, a constant input normalizes to +1 or -1 (INT8 at ×8).
		for sign in [1_i8, -1] {
			let bytes = [if sign > 0 { 0x40 } else { 0xc0 }; D]; // E4M3 ±2
			let view = safetensors::tensor::TensorView::new(
				safetensors::Dtype::F8_E4M3,
				input.shape().to_vec(),
				&bytes,
			)?;
			input.copy_from_cpu(&Tensor::from_safetensors_view(&view, CPUDevice::new())?)?;
			exec.launch()?;
			// SAFETY: The completed download filled all D host bytes.
			let codes =
				unsafe { std::slice::from_raw_parts(result.device_ptr().as_ptr::<i8>(), D) };
			assert!(codes.iter().all(|&code| code == sign * 8));
		}
		Ok(())
	}
}
