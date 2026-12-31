//! The output table is independent of the embedding table. Only a Lion
//! launch needs the two additional state tensors.

use std::path::Path;
use std::rc::Rc;

use x17ai::Diagnostics;
use x17ai::device::cuda::CudaDevice;
use x17ai::device::cuda::graph::{CudaGraph, Node, PinnedCPUDevice};
use x17ai::device::cuda::vocab::{DIM, VOCAB, VocabArgs, VocabKernel, VocabOp};
use x17ai::dtype::DType;
use x17ai::tensor::Tensor;

use super::layers::{LionState, load_tensor};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct VocabHead {
	kernel: VocabKernel,
	weights: Tensor,
	optimizer: Option<LionState>,
	pub host_targets: Tensor,
	pub hits: Tensor,
	targets: Tensor,
	lse: Tensor,
	loss: Tensor,
	pub host_loss: Tensor,
	/// BF16 vocabulary dX, reused in place for FFN dY, FFN dX and attention dY.
	pub grad: Tensor,
}

impl VocabHead {
	pub fn load(
		dir: &Path,
		device: &Rc<CudaDevice>,
		host_targets: Tensor,
		lion: bool,
		diag: &mut Diagnostics,
	) -> Result<Self> {
		let tokens = host_targets.elems();
		let load = |name, dtype| load_tensor(dir, name, device, [VOCAB, DIM], dtype);
		let optimizer = if lion {
			Some(LionState::load(dir, "", device, [VOCAB, DIM])?)
		} else {
			None
		};
		Ok(Self {
			kernel: VocabKernel::new(device.clone(), diag)
				.map_err(|_| "failed to generate vocabulary kernels")?,
			weights: load("weights", DType::Int8)?,
			optimizer,
			host_targets,
			hits: Tensor::new_empty(&[tokens], DType::UInt16, device.clone())?,
			targets: Tensor::new_empty(&[tokens], DType::UInt16, device.clone())?,
			lse: Tensor::new_empty(&[tokens], DType::F32, device.clone())?,
			loss: Tensor::new_empty(&[tokens], DType::F32, device.clone())?,
			host_loss: Tensor::new_empty(
				&[tokens],
				DType::F32,
				PinnedCPUDevice::new(device.clone()),
			)?,
			grad: Tensor::new_empty(&[tokens, DIM], DType::Bf16, device.clone())?,
		})
	}

	pub fn training(&self) -> bool {
		self.optimizer.is_some()
	}

	/// Return the node producing dX and the last reader of X. The vocabulary
	/// update can run alongside backward until another kernel overwrites X.
	pub fn add<'a>(&'a self, graph: &mut CudaGraph<'a>, x: &'a Tensor, ready: Node, train: bool) -> Result<(Node, Node)> {
		let upload = graph.add_upload(&self.host_targets, &self.targets, &[])?;
		let args = |op| VocabArgs {
			x,
			weights: &self.weights,
			targets: &self.targets,
			lse: &self.lse,
			op,
		};
		let forward = graph.add_kernel(
			&self.kernel,
			args(VocabOp::ForwardDx { loss: &self.loss, dx: &self.grad, hits: &self.hits }),
			&[ready, upload],
		)?;
		graph.add_download(&self.loss, &self.host_loss, &[forward])?;
		let x_free = if train && let Some(opt) = &self.optimizer {
			// Only forward_dx reads the old weights outside the updating block.
			graph.add_kernel(
				&self.kernel,
				args(VocabOp::BackwardLion {
					remainder: &opt.remainder,
					momentum: &opt.momentum,
					params: super::LION,
				}),
				&[forward],
			)?
		} else {
			forward
		};
		Ok((forward, x_free))
	}

	/// Read only after the graph has synchronized the loss download.
	pub fn mean_loss(&self) -> f64 {
		let t = &self.host_loss;
		// SAFETY: host_loss is a contiguous pinned F32 vector owned by this head.
		let values =
			unsafe { std::slice::from_raw_parts(t.device_ptr().as_ptr::<f32>(), t.elems()) };
		values.iter().copied().map(f64::from).sum::<f64>() / values.len() as f64
	}
}
