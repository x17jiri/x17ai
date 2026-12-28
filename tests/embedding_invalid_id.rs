// A device assertion invalidates the CUDA context. Keep this test in its own process.
use x17ai::Diagnostics;
use x17ai::device::cuda::CudaDevice;
use x17ai::device::cuda::embedding::{EmbeddingArgs, EmbeddingKernel};
use x17ai::device::cuda::graph::{CudaGraph, PinnedCPUDevice};
use x17ai::dtype::DType;
use x17ai::literal::TensorLiteral1D;
use x17ai::tensor::Tensor;

#[test]
#[ignore = "requires CUDA and nvcc"]
fn invalid_id_on_replay() -> Result<(), Box<dyn std::error::Error>> {
	let device = CudaDevice::new(0)?;
	let host = PinnedCPUDevice::new(device.clone());
	let input = Tensor::new(&TensorLiteral1D::new(&[0_u16, 1]), host.clone())?;
	let ids = Tensor::new_empty(&[2], DType::UInt16, device.clone())?;
	let weights = Tensor::new_empty(&[2, 2048], DType::Int8, device.clone())?;
	let output = Tensor::new_empty(&[2, 2048], DType::E4m3, device.clone())?;
	let kernel = EmbeddingKernel::new(device.clone(), &mut Diagnostics::new())
		.map_err(|_| "failed to build embedding kernel")?;
	let mut graph = CudaGraph::new(&device)?;
	let upload = graph.add_upload(&input, &ids, &[])?;
	let args = EmbeddingArgs {
		ids: Some(&ids),
		weights: &weights,
		output: &output,
	};
	graph.add_kernel(&kernel, args, &[upload])?;
	let exec = graph.instantiate()?;
	exec.launch()?;

	input.copy_from_cpu(&Tensor::new(&TensorLiteral1D::new(&[0_u16, 2]), host)?)?;
	let err = exec.launch().expect_err("ID equal to vocabulary size must fail");
	assert!(err.to_string().contains("assert"), "{err}");
	Ok(())
}
