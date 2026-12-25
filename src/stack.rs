//! Full AttnRes forward. Embeddings occupy history slot zero. Each projection
//! writes the next slot, which becomes visible to the following AttnRes call.

use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use serde::Deserialize;
use x17ai::Diagnostics;
use x17ai::device::cuda::CudaDevice;
use x17ai::device::cuda::attnres::{AttnResArgs, AttnResForwardKernel};
use x17ai::device::cuda::graph::{CudaGraph, CudaGraphExec, PinnedCPUDevice};
use x17ai::dtype::DType;
use x17ai::tensor::Tensor;

use super::layers::{
	AttnCache, AttnKernels, AttnLayer, AttnScratch, FfnKernels, FfnLayer, FfnScratch, load_tensor,
};
use super::{
	ATTN_WIDTH, F_WIDTH, FIXED_I8_SCALE, HEAD_DIM, K_I8_SCALE, L2_NORM_EPS, N_HEADS, invalid_data,
	output_path, print_diagnostics,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Debug, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
struct Config {
	#[serde(rename = "layers")]
	layers: usize,
	#[serde(rename = "pairs")]
	pairs: usize,
	model_dim: usize,
	f_width: usize,
	head_dim: usize,
	n_heads: usize,
	n_positional_heads: usize,
	fixed_i8_scale: f64,
	k_i8_scale: f64,
}

impl Config {
	fn validate(&self) -> Result<()> {
		if self.layers == 0
			|| self.pairs.checked_mul(2) != Some(self.layers)
			|| self.model_dim == 0
			|| !self.model_dim.is_multiple_of(2048)
			|| self.f_width != F_WIDTH
			|| self.head_dim != HEAD_DIM
			|| self.n_heads != N_HEADS
			|| self.n_positional_heads >= N_HEADS
			|| !self.n_positional_heads.is_multiple_of(4)
			|| self.fixed_i8_scale != FIXED_I8_SCALE
			|| self.k_i8_scale != K_I8_SCALE
		{
			return Err(invalid_data(format!("incompatible model configuration {self:?}")).into());
		}
		Ok(())
	}

	fn learned_heads(&self) -> usize {
		self.n_heads - self.n_positional_heads
	}
}

struct Model {
	config: Config,
	queries: Tensor,
	pairs: Vec<(AttnLayer, FfnLayer)>,
}

impl Model {
	fn load(dir: &Path, device: &Rc<CudaDevice>) -> Result<Self> {
		let config: Config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
		config.validate()?;
		let dim = config.model_dim;
		let queries = load_tensor(
			&dir.join("attnres"),
			"attnres_q",
			device,
			[config.layers, dim],
			DType::F32,
		)?;
		let mut pairs = Vec::new();
		for i in 0..config.pairs {
			let path = dir.join(format!("layer_{i}"));
			pairs.push((
				AttnLayer::load(&path.join("attn"), device, dim, config.learned_heads())?,
				FfnLayer::load(&path.join("ffn"), device, dim)?,
			));
		}
		Ok(Self { config, queries, pairs })
	}
}

struct Kernels {
	attnres: AttnResForwardKernel,
	attn: AttnKernels,
	ffn: FfnKernels,
}

impl Kernels {
	fn new(device: &Rc<CudaDevice>, config: &Config, diag: &mut Diagnostics) -> Result<Self> {
		let dim = config.model_dim;
		Ok(Self {
			attnres: AttnResForwardKernel::new(device.clone(), dim, diag)
				.map_err(|_| "failed to generate AttnRes forward kernel")?,
			attn: AttnKernels::new(device, dim, config.learned_heads(), diag)?,
			ffn: FfnKernels::new(device, dim, diag)?,
		})
	}
}

struct ForwardState {
	history: Tensor,
	history_slots: Vec<Tensor>,
	rrms: Tensor,
	saved_m: Tensor,
	cache: Vec<AttnCache>,
	// Reused at every depth.
	x: Tensor,
	attn_scratch: AttnScratch,
	ffn_scratch: FfnScratch,
}

impl ForwardState {
	fn new(device: &Rc<CudaDevice>, config: &Config, input: &Tensor) -> Result<Self> {
		let dim = config.model_dim;
		let heads = config.learned_heads();
		let tokens = input.size(0);
		if input.dtype() != DType::Int8
			|| input.shape() != [tokens, dim]
			|| tokens == 0
			|| !tokens.is_multiple_of(64)
		{
			return Err(invalid_data(format!(
				"expected INT8 input [tokens, {dim}] with tokens divisible by 64, got {:?} {}",
				input.shape(),
				input.dtype(),
			))
			.into());
		}

		let count = config.layers + 1;
		let history = Tensor::new_empty(&[count, tokens, dim], DType::Int8, device.clone())?;
		let mut history_slots = Vec::with_capacity(count);
		for i in 0..count {
			history_slots.push(history.select(i)?);
		}

		let new_matrix =
			|rows, cols, dtype| Tensor::new_empty(&[rows, cols], dtype, device.clone());

		let mut cache = Vec::new();
		for _ in 0..config.pairs {
			cache.push(AttnCache {
				k_rrms: new_matrix(tokens, heads, DType::F32)?,
				l: new_matrix(heads, tokens, DType::F32)?,
			});
		}
		Ok(Self {
			history,
			history_slots,
			cache,
			rrms: new_matrix(count, tokens, DType::F32)?,
			saved_m: new_matrix(config.layers, tokens, DType::F32)?,
			x: new_matrix(tokens, dim, DType::Int8)?,
			attn_scratch: AttnScratch {
				q: new_matrix(tokens, heads * HEAD_DIM, DType::Int8)?,
				kv: new_matrix(tokens, heads * HEAD_DIM + ATTN_WIDTH, DType::Int8)?,
				out: new_matrix(tokens, ATTN_WIDTH, DType::Int8)?,
			},
			ffn_scratch: FfnScratch {
				f: new_matrix(tokens, F_WIDTH, DType::E4m3)?,
			},
		})
	}

	fn build_graph<'a>(
		&'a self,
		device: &'a CudaDevice,
		model: &'a Model,
		kernels: &'a Kernels,
		input: &'a Tensor,
		output: &'a Tensor,
	) -> Result<CudaGraphExec<'a>> {
		let mut graph = CudaGraph::new(device)?;
		let mix = |depth| {
			(
				AttnResArgs {
					query: &model.queries,
					history: &self.history,
					rrms: &self.rrms,
					saved_m: &self.saved_m,
					depth,
					output: &self.x,
				},
				L2_NORM_EPS as f32,
			)
		};

		// Completing the newest history slot also releases the shared scratch
		// and X buffers for reuse by the next layer.
		let mut ready = graph.add_upload(input, &self.history_slots[0], &[])?;
		for (i, (attn, ffn)) in model.pairs.iter().enumerate() {
			let depth = 2 * i + 1;
			let x_attn = graph.add_kernel(&kernels.attnres, mix(depth), &[ready])?;
			let attn_y = attn.add_forward(
				&mut graph,
				&kernels.attn,
				&self.x,
				&self.attn_scratch,
				&self.cache[i],
				&self.history_slots[depth],
				&[x_attn],
			)?;
			let x_ffn = graph.add_kernel(&kernels.attnres, mix(depth + 1), &[attn_y])?;
			ready = ffn.add_forward(
				&mut graph,
				&kernels.ffn,
				&self.x,
				&self.ffn_scratch,
				&self.history_slots[depth + 1],
				None,
				&[x_ffn],
			)?;
		}
		graph.add_download(&self.history_slots[model.config.layers], output, &[ready])?;
		Ok(graph.instantiate()?)
	}
}

pub fn run(dir: &Path, input_path: &Path) -> Result<()> {
	let device = CudaDevice::new(0)?;
	let host = PinnedCPUDevice::new(device.clone());
	let input = Tensor::from_safetensors_file(input_path, host.clone())?;
	let model = Model::load(dir, &device)?;
	let state = ForwardState::new(&device, &model.config, &input)?;
	let output = Tensor::new_empty(input.shape(), input.dtype(), host)?;
	println!("Loaded {} layers, input {:?}", model.config.layers, input.shape());
	let mut diag = Diagnostics::new();
	let kernels = Kernels::new(&device, &model.config, &mut diag);
	print_diagnostics(&diag);
	let kernels = kernels?;
	let exec = state.build_graph(&device, &model, &kernels, &input, &output)?;
	device.synchronize()?;
	let start = Instant::now();
	exec.launch()?;
	let ms = start.elapsed().as_secs_f64() * 1000.0;
	let path = output_path("stack_y_i8.safetensors");
	output.save_safetensors_file(&path)?;
	println!("Forward graph {ms:.3} ms including transfers, saved {}", path.display());
	Ok(())
}

#[test]
#[ignore = "requires CUDA, nvcc and zero-initialized AttnRes queries from init_model.py"]
fn stack_forward() -> Result<()> {
	let device = CudaDevice::new(0)?;
	let model = Model::load(Path::new("model"), &device)?;
	let dim = model.config.model_dim;
	let tokens = 64;
	let host = PinnedCPUDevice::new(device.clone());
	let input = Tensor::new_empty(&[tokens, dim], DType::Int8, host.clone())?;
	let output = Tensor::new_empty(input.shape(), input.dtype(), host)?;
	let state = ForwardState::new(&device, &model.config, &input)?;
	assert!(state.history.select(state.history_slots.len()).is_err());
	let kernels = Kernels::new(&device, &model.config, &mut Diagnostics::new())?;
	{
		let exec = state.build_graph(&device, &model, &kernels, &input, &output)?;
		let run = |value: i8| -> Result<()> {
			let bytes = vec![value.cast_unsigned(); input.elems()];
			let view = safetensors::tensor::TensorView::new(
				safetensors::Dtype::I8,
				input.shape().to_vec(),
				&bytes,
			)?;
			let cpu = Tensor::from_safetensors_view(&view, x17ai::device::cpu::CPUDevice::new())?;
			input.copy_from_cpu(&cpu)?;
			Ok(exec.launch()?)
		};

		// Changing the embeddings must replace the history and caches on every launch.
		run(8)?;
		let first = codes(&output).to_vec();
		run(-8)?;
		assert!(codes(&output) != first, "graph reused the previous input or output");
		run(8)?;
		assert!(codes(&output) == first, "replay depended on stale history");
	}

	// Recompute the final projection with the GeGLU factors enabled.
	let factors = Tensor::new_empty(&[tokens, 2 * F_WIDTH], DType::E4m3, device.clone())?;
	let y = Tensor::new_empty(input.shape(), DType::Int8, device.clone())?;
	let (_, ffn) = model.pairs.last().unwrap();
	let mut graph = CudaGraph::new(&device)?;
	ffn.add_forward(
		&mut graph,
		&kernels.ffn,
		&state.x,
		&state.ffn_scratch,
		&y,
		Some(&factors),
		&[],
	)?;
	graph.instantiate()?.launch()?;

	let history = state.history.to_cpu()?;
	let offsets = state.saved_m.to_cpu()?;
	let last_x = state.x.to_cpu()?;
	let y = y.to_cpu()?;
	device.synchronize()?;
	fn codes(cpu: &Tensor) -> &[i8] {
		assert!(cpu.is_on_cpu() && cpu.dtype() == DType::Int8);
		// SAFETY: Each synchronized CPU allocation holds elems contiguous INT8 codes.
		unsafe { std::slice::from_raw_parts(cpu.device_ptr().as_ptr::<i8>(), cpu.elems()) }
	}
	// SAFETY: saved_m contains one FP32 offset for each layer and token.
	let offsets = unsafe {
		std::slice::from_raw_parts(offsets.device_ptr().as_ptr::<f32>(), offsets.elems())
	};
	let (prefix, last) = codes(&history).split_at(model.config.layers * tokens * dim);
	assert!(prefix[..tokens * dim].iter().all(|&x| x == 8));
	assert!(last == codes(&output));
	assert!(last == codes(&y));

	// With zero queries, each input is the normalized sum of all earlier
	// history slots. Check the first token at every depth without accumulating
	// differences between CPU and GPU projections.
	let mut sum = vec![0.0_f64; dim];
	for (i, slot) in prefix.chunks_exact(tokens * dim).enumerate() {
		assert!(slot[..dim].iter().any(|&v| v != 0));
		for (acc, &v) in sum.iter_mut().zip(slot) {
			*acc += f64::from(v);
		}
		let rms = (sum.iter().map(|v| v * v).sum::<f64>() / dim as f64).sqrt() / FIXED_I8_SCALE;
		assert!((f64::from(offsets[i * tokens]) - rms.log2()).abs() < 1e-5, "query {i}");
		if i + 1 == model.config.layers {
			for (&acc, &code) in sum.iter().zip(codes(&last_x)) {
				assert!((acc / rms - f64::from(code)).abs() <= 0.501);
			}
		}
	}
	Ok(())
}
