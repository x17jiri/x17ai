//! Full AttnRes forward. Embeddings occupy history slot zero. Each projection
//! writes the next slot, which becomes visible to the following AttnRes call.

use std::io::Read;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use serde::Deserialize;
use x17ai::Diagnostics;
use x17ai::device::cuda::CudaDevice;
use x17ai::device::cuda::attnres::{AttnResArgs, AttnResBackwardArgs, AttnResKernel, QUERY_BLOCKS};
use x17ai::device::cuda::embedding::{EmbeddingArgs, EmbeddingKernel};
use x17ai::device::cuda::graph::{CudaGraph, CudaGraphExec, Node, PinnedCPUDevice};
use x17ai::dtype::DType;
use x17ai::tensor::Tensor;

use super::layers::{
	AttnCache, AttnKernels, AttnLayer, AttnScratch, FfnBackward, FfnKernels, FfnLayer, FfnScratch, load_tensor,
};
use super::vocab::VocabHead;
use super::{
	ATTN_OUT_I8_SCALE, ATTN_WIDTH, F_WIDTH, FIXED_I8_SCALE, HEAD_DIM, K_I8_SCALE, L2_NORM_EPS,
	N_HEADS, invalid_data,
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
	#[serde(default)] // Older models accept precomputed embeddings only.
	vocab_size: usize,
	f_width: usize,
	head_dim: usize,
	n_heads: usize,
	n_positional_heads: usize,
	fixed_i8_scale: f64,
	k_i8_scale: f64,
	attn_out_i8_scale: f64,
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
			|| self.attn_out_i8_scale != ATTN_OUT_I8_SCALE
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
			// The first attention input only needs RMSNorm. The vocabulary adds one query.
			[config.layers - 1 + usize::from(dir.join("vocab").is_dir()), dim],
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
	attnres: AttnResKernel,
	attn: AttnKernels,
	ffn: FfnKernels,
}

impl Kernels {
	fn new(device: &Rc<CudaDevice>, config: &Config, diag: &mut Diagnostics) -> Result<Self> {
		let dim = config.model_dim;
		Ok(Self {
			attnres: AttnResKernel::new(device.clone(), dim, diag)
				.map_err(|_| "failed to generate AttnRes kernels")?,
			attn: AttnKernels::new(device, dim, config.learned_heads(), diag)?,
			ffn: FfnKernels::new(device, dim, diag)?,
		})
	}
}

enum StackInput {
	Embedded(Tensor),
	Tokens {
		host: Tensor,
		ids: Tensor,
		weights: Tensor,
		lookup: EmbeddingKernel,
		head: Option<Box<VocabHead>>,
	},
}

impl StackInput {
	fn load(
		path: &Path,
		dir: &Path,
		config: &Config,
		device: &Rc<CudaDevice>,
		lion: bool,
		diag: &mut Diagnostics,
	) -> Result<Self> {
		let pinned = PinnedCPUDevice::new(device.clone());
		let tokens = path.extension().is_some_and(|ext| ext == "bin");
		let vocab = dir.join("vocab");
		let with_head = tokens && vocab.is_dir();
		if lion && !with_head {
			return Err(invalid_data("--lion requires a .bin corpus and model/vocab".into()).into());
		}
		if !tokens {
			return Ok(Self::Embedded(Tensor::from_safetensors_file(path, pinned)?));
		}
		if !(1..=65536).contains(&config.vocab_size) {
			return Err(invalid_data("token input requires VOCAB_SIZE in 1..=65536".into()).into());
		}
		// Read one sequence from the start of the little-endian u16 corpus.
		const TOKENS: usize = 16384;
		let mut bytes = vec![0; 2 * (TOKENS + usize::from(with_head))];
		std::fs::File::open(path)?.read_exact(&mut bytes)?;
		for (i, pair) in bytes.chunks_exact(2).enumerate() {
			let id = u16::from_le_bytes([pair[0], pair[1]]);
			if usize::from(id) >= config.vocab_size {
				return Err(invalid_data(format!(
					"token ID {id} at position {i} is outside the vocabulary"
				))
				.into());
			}
		}
		let sequence = |data: &[u8]| -> Result<Tensor> {
			let view =
				safetensors::tensor::TensorView::new(safetensors::Dtype::U16, vec![TOKENS], data)?;
			Ok(Tensor::from_safetensors_view(&view, pinned.clone())?)
		};
		let head = if with_head {
			use x17ai::device::cuda::vocab::{DIM, VOCAB};
			if config.vocab_size != VOCAB || config.model_dim != DIM {
				return Err(
					invalid_data(format!("vocabulary kernel requires [{VOCAB}, {DIM}]")).into()
				);
			}
			Some(Box::new(VocabHead::load(&vocab, device, sequence(&bytes[2..])?, lion, diag)?))
		} else {
			None
		};
		Ok(Self::Tokens {
			head,
			host: sequence(&bytes[..2 * TOKENS])?,
			ids: Tensor::new_empty(&[TOKENS], DType::UInt16, device.clone())?,
			weights: load_tensor(
				dir,
				"embedding",
				device,
				[config.vocab_size, config.model_dim],
				DType::E4m3,
			)?,
			lookup: EmbeddingKernel::new(device.clone(), diag)
				.map_err(|_| "failed to generate embedding kernel")?,
		})
	}

	fn head(&self) -> Option<&VocabHead> {
		match self {
			Self::Embedded(_) => None,
			Self::Tokens { head, .. } => head.as_deref(),
		}
	}

	fn host(&self) -> &Tensor {
		match self {
			Self::Embedded(x) => x,
			Self::Tokens { host, .. } => host,
		}
	}

	fn add<'a>(&'a self, graph: &mut CudaGraph<'a>, output: &'a Tensor) -> Result<Node> {
		match self {
			Self::Embedded(host) => Ok(graph.add_upload(host, output, &[])?),
			Self::Tokens { host, ids, weights, lookup, .. } => {
				let upload = graph.add_upload(host, ids, &[])?;
				Ok(graph.add_kernel(lookup, EmbeddingArgs { ids, weights, output }, &[upload])?)
			},
		}
	}
}

struct BackwardState {
	dq: Tensor,
	partials: Tensor,
	ffn: FfnBackward,
	// Preserve the inputs for the fixture's weight-gradient checks before dX reuses dY.
	#[cfg(test)]
	ffn_dy: Tensor,
	#[cfg(test)]
	ffn_scale: Tensor,
}

struct ForwardState {
	backward: Option<BackwardState>,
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
	fn new(
		device: &Rc<CudaDevice>, config: &Config, input: &StackInput, diag: &mut Diagnostics,
	) -> Result<Self> {
		let dim = config.model_dim;
		let heads = config.learned_heads();
		let tokens = input.host().shape().first().copied().unwrap_or(0);
		if tokens == 0 || !tokens.is_multiple_of(64) {
			return Err(invalid_data(format!(
				"expected a positive multiple of 64 tokens, got {tokens}"
			))
			.into());
		}
		if let StackInput::Embedded(x) = input
			&& (x.dtype() != DType::E4m3 || x.shape() != [tokens, dim])
		{
			return Err(invalid_data(format!(
				"expected E4M3 input [tokens, {dim}], got {:?} {}",
				x.shape(),
				x.dtype()
			))
			.into());
		}

		let count = config.layers + 1;
		let history = Tensor::new_empty(&[count, tokens, dim], DType::E4m3, device.clone())?;
		let mut history_slots = Vec::with_capacity(count);
		for i in 0..count {
			history_slots.push(history.select(i)?);
		}

		let new_matrix =
			|rows, cols, dtype| Tensor::new_empty(&[rows, cols], dtype, device.clone());

		let host_out = Tensor::new_empty(
			&[config.pairs, tokens, ATTN_WIDTH],
			DType::Int8,
			PinnedCPUDevice::new(device.clone()),
		)?;
		let mut cache = Vec::with_capacity(config.pairs);
		for i in 0..config.pairs {
			cache.push(AttnCache {
				host_out: host_out.select(i)?,
				kv_rrms: new_matrix(tokens, N_HEADS, DType::F32)?,
				saved_m: new_matrix(heads, tokens, DType::F32)?,
			});
		}
		let backward = if input.head().is_some_and(VocabHead::training) {
			Some(BackwardState {
				dq: new_matrix(count - 1, dim, DType::F32)?,
				partials: new_matrix(tokens.min(QUERY_BLOCKS), dim, DType::F32)?,
				ffn: FfnBackward::new(device, dim, tokens, diag)?,
				#[cfg(test)]
				ffn_dy: Tensor::new_empty(&[tokens, dim], DType::E4m3, PinnedCPUDevice::new(device.clone()))?,
				#[cfg(test)]
				ffn_scale: Tensor::new_empty(&[tokens], DType::F32, PinnedCPUDevice::new(device.clone()))?,
			})
		} else {
			None
		};
		Ok(Self {
			backward,
			history,
			history_slots,
			cache,
			rrms: new_matrix(count, tokens, DType::F32)?,
			saved_m: new_matrix(count - 1, tokens, DType::F32)?,
			x: new_matrix(tokens, dim, DType::Int8)?,
			attn_scratch: AttnScratch {
				q: new_matrix(tokens, heads * HEAD_DIM, DType::Int8)?,
				gate_logits: new_matrix(tokens, N_HEADS, DType::Bf16)?,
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
		input: &'a StackInput,
		output: &'a Tensor,
		download_attention: bool,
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

		// History and the shared attention output have distinct dependencies.
		let mut previous_download = None;
		let mut ready = input.add(&mut graph, &self.history_slots[0])?;
		for (i, (attn, ffn)) in model.pairs.iter().enumerate() {
			let depth = 2 * i + 1;
			let x_attn = graph.add_kernel(&kernels.attnres, mix(depth), &[ready])?;
			let (attention, attn_y) = attn.add_forward(
				&mut graph,
				&kernels.attn,
				&self.x,
				&self.attn_scratch,
				&self.cache[i],
				&self.history_slots[depth],
				&[x_attn],
				previous_download,
			)?;
			if download_attention {
				// This copy and the output projection can read scratch.out in parallel.
				previous_download = Some(graph.add_download(
					&self.attn_scratch.out,
					&self.cache[i].host_out,
					&[attention],
				)?);
			}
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
		let downloaded = graph.add_download(&self.history_slots[model.config.layers], output, &[ready])?;
		if let Some(head) = input.head() {
			let final_x =
				graph.add_kernel(&kernels.attnres, mix(self.history_slots.len()), &[ready])?;
			let dx = head.add(&mut graph, &self.x, final_x)?;
			if let Some(bwd) = &self.backward {
				// The vocabulary weight update can run in parallel. The host
				// copy must finish before the final history slot is reused.
				let backward = AttnResBackwardArgs {
					query: &model.queries,
					history: &self.history,
					rrms: &self.rrms,
					saved_m: &self.saved_m,
					depth: self.history_slots.len(),
					grad: &head.grad,
					grad_scale: &head.grad_scale,
					partials: &bwd.partials,
					dq: &bwd.dq,
				};
				let dy = kernels.attnres.add_backward(&mut graph, backward, &[dx, downloaded])?;
				// The vocabulary update still reads self.x. Reuse the equal-width
				// attention buffer after its final host download instead.
				let x = &self.attn_scratch.out;
				let mut deps = vec![dy];
				deps.extend(previous_download);
				#[cfg(test)]
				{
					deps.push(graph.add_download(&head.grad, &bwd.ffn_dy, &[dy])?);
					deps.push(graph.add_download(&head.grad_scale, &bwd.ffn_scale, &[dy])?);
				}
				let replay = kernels.attnres.add_replay(
					&mut graph,
					AttnResArgs { output: x, ..mix(model.config.layers).0 },
					&deps,
				)?;
				let (_, ffn) = model.pairs.last().unwrap();
				let ffn_done = ffn.add_backward(
					&mut graph, &kernels.ffn, &self.ffn_scratch, &bwd.ffn,
					x, &head.grad, &head.grad_scale, &[replay],
				)?;
				// dX shares dY's decode scale. dW_f must finish reading it before
				// AttnRes replaces it with the scale of the last attention dY.
				kernels.attnres.add_backward(
					&mut graph, AttnResBackwardArgs { depth: model.config.layers, ..backward }, &ffn_done,
				)?;
			}
		}
		Ok(graph.instantiate()?)
	}
}

pub fn run(dir: &Path, input_path: &Path, lion: bool) -> Result<()> {
	let device = CudaDevice::new(0)?;
	let host = PinnedCPUDevice::new(device.clone());
	let model = Model::load(dir, &device)?;
	let mut diag = Diagnostics::new();
	let input = StackInput::load(input_path, dir, &model.config, &device, lion, &mut diag);
	print_diagnostics(&diag);
	let input = input?;
	let state = ForwardState::new(&device, &model.config, &input, &mut diag);
	print_diagnostics(&diag);
	let state = state?;
	let output = Tensor::new_empty(state.history_slots[0].shape(), DType::E4m3, host)?;
	println!(
		"Loaded {} layers, input {:?} {}",
		model.config.layers,
		input.host().shape(),
		input.host().dtype()
	);
	let mut diag = Diagnostics::new();
	let kernels = Kernels::new(&device, &model.config, &mut diag);
	print_diagnostics(&diag);
	let kernels = kernels?;
	let exec = state.build_graph(&device, &model, &kernels, &input, &output, true)?;
	device.synchronize()?;
	let start = Instant::now();
	exec.launch()?;
	let ms = start.elapsed().as_secs_f64() * 1000.0;
	let path = output_path("stack_y_f8.safetensors");
	output.save_safetensors_file(&path)?;
	println!("Stack graph {ms:.3} ms including transfers, saved {}", path.display());
	if let Some(head) = input.head() {
		let loss = head.mean_loss();
		if !loss.is_finite() {
			return Err(invalid_data(format!("non-finite vocabulary loss {loss}")).into());
		}
		head.host_loss.save_safetensors_file(output_path("vocab_loss_f32.safetensors"))?;
		println!(
			"Mean next-token cross-entropy {loss:.6} nats over {} tokens",
			head.host_loss.elems()
		);
		if lion {
			println!(
				"Applied one vocabulary Lion step in memory. Reported loss precedes the update."
			);
		}
	}
	Ok(())
}

#[cfg(test)]
fn decode_e4m3(code: i8) -> f64 {
	let mag = code & 0x7f;
	if mag == 0 { return 0.0; }
	let significand = f64::from(8 + (mag & 7));
	let value = significand * 2.0_f64.powi(i32::from(mag >> 3) - 10);
	if code < 0 { -value } else { value }
}

#[cfg(test)]
fn codes(cpu: &Tensor) -> &[i8] {
	assert!(cpu.is_on_cpu() && matches!(cpu.dtype(), DType::Int8 | DType::E4m3));
	// SAFETY: Each synchronized CPU allocation holds elems contiguous bytes.
	unsafe { std::slice::from_raw_parts(cpu.device_ptr().as_ptr::<i8>(), cpu.elems()) }
}

#[test]
#[ignore = "requires CUDA, nvcc and zero-initialized AttnRes queries from init_model.py"]
fn stack_forward() -> Result<()> {
	let device = CudaDevice::new(0)?;
	let model = Model::load(Path::new("model"), &device)?;
	let dim = model.config.model_dim;
	let tokens = 64;
	let host = PinnedCPUDevice::new(device.clone());
	let input = Tensor::new_empty(&[tokens, dim], DType::E4m3, host.clone())?;
	let output = Tensor::new_empty(input.shape(), DType::E4m3, host)?;
	let input = StackInput::Embedded(input);
	let state = ForwardState::new(&device, &model.config, &input, &mut Diagnostics::new())?;
	assert!(state.history.select(state.history_slots.len()).is_err());
	let kernels = Kernels::new(&device, &model.config, &mut Diagnostics::new())?;
	{
		let exec = state.build_graph(&device, &model, &kernels, &input, &output, true)?;
		let run = |code: u8| -> Result<()> {
			let bytes = vec![code; input.host().elems()];
			let view = safetensors::tensor::TensorView::new(
				safetensors::Dtype::F8_E4M3,
				input.host().shape().to_vec(),
				&bytes,
			)?;
			let cpu = Tensor::from_safetensors_view(&view, x17ai::device::cpu::CPUDevice::new())?;
			input.host().copy_from_cpu(&cpu)?;
			Ok(exec.launch()?)
		};

		// Changing the embeddings must replace the history and caches on every launch.
		run(0x38)?; // +1 in E4M3
		let first = codes(&output).to_vec();
		run(0xb8)?; // -1 in E4M3
		assert!(codes(&output) != first, "graph reused the previous input or output");
		run(0x38)?;
		assert!(codes(&output) == first, "replay depended on stale history");
	}

	// Recompute the final projection with the GeGLU factors enabled.
	let factors = Tensor::new_empty(&[tokens, 2 * F_WIDTH], DType::E4m3, device.clone())?;
	let y = Tensor::new_empty(output.shape(), DType::E4m3, device.clone())?;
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
	let recomputed = y.to_cpu()?;
	device.synchronize()?;
	// SAFETY: saved_m contains one FP32 offset per query and token.
	let offsets = unsafe {
		std::slice::from_raw_parts(offsets.device_ptr().as_ptr::<f32>(), offsets.elems())
	};
	let (prefix, last) = codes(&history).split_at(model.config.layers * tokens * dim);
	assert!(&prefix[..tokens * dim] == codes(input.host()), "history[0] differs from the upload");
	assert!(last == codes(&output));
	assert!(last == codes(&recomputed));

	// Each host slot must still contain its own pre-projection attention output.
	let y = Tensor::new_empty(output.shape(), DType::E4m3, device.clone())?;
	for (i, (attn, _)) in model.pairs.iter().enumerate() {
		let mut graph = CudaGraph::new(&device)?;
		let a = &state.attn_scratch.out;
		let uploaded = graph.add_upload(&state.cache[i].host_out, a, &[])?;
		let projected = attn.add_output_projection(&mut graph, &kernels.attn, a, &y, uploaded)?;
		graph.add_download(&y, &output, &[projected])?;
		graph.instantiate()?.launch()?;
		let start = (2 * i + 1) * tokens * dim;
		assert!(codes(&output) == &prefix[start..start + tokens * dim], "attention pair {i}");
	}

	// With zero queries, each input is the normalized sum of all earlier
	// history slots. Check the first token at every depth without accumulating
	// differences between CPU and GPU projections.
	let mut sum = vec![0.0_f64; dim];
	for (i, slot) in prefix.chunks_exact(tokens * dim).enumerate() {
		assert!(slot[..dim].iter().any(|&v| v != 0));
		for (acc, &v) in sum.iter_mut().zip(slot) {
			*acc += decode_e4m3(v);
		}
		let rms = (sum.iter().map(|v| v * v).sum::<f64>() / dim as f64).sqrt();
		if i > 0 {
			assert!((f64::from(offsets[(i - 1) * tokens]) - rms.log2()).abs() < 1e-5, "receiver {i}");
		}
		if i + 1 == model.config.layers {
			for (&acc, &code) in sum.iter().zip(codes(&last_x)) {
				assert!((acc * FIXED_I8_SCALE / rms - f64::from(code)).abs() <= 0.501);
			}
		}
	}
	Ok(())
}

#[test]
#[ignore = "requires CUDA, nvcc, model and the full input fixture"]
fn benchmark_attention_downloads() -> Result<()> {
	let device = CudaDevice::new(0)?;
	let host = PinnedCPUDevice::new(device.clone());
	let input =
		Tensor::from_safetensors_file(super::tensor_path("x_f8.safetensors"), host.clone())?;
	let output = Tensor::new_empty(input.shape(), DType::E4m3, host.clone())?;
	let baseline = Tensor::new_empty(input.shape(), DType::E4m3, host)?;
	let model = Model::load(Path::new("model"), &device)?;
	let input = StackInput::Embedded(input);
	let state = ForwardState::new(&device, &model.config, &input, &mut Diagnostics::new())?;
	let kernels = Kernels::new(&device, &model.config, &mut Diagnostics::new())?;
	let graphs = [
		state.build_graph(&device, &model, &kernels, &input, &baseline, false)?,
		state.build_graph(&device, &model, &kernels, &input, &output, true)?,
	];
	let bytes: usize = state.cache.iter().map(|cache| cache.host_out.bytes()).sum();
	println!("{} attention downloads, {} MiB total", state.cache.len(), bytes / (1 << 20));
	// Alternate the order within each pair to balance clock and temperature drift.
	let mut samples = [Vec::new(), Vec::new()];
	const WARMUP: usize = 2;
	const PAIRS: usize = 10;
	for i in 0..WARMUP + PAIRS {
		let mut ms = [0.0; 2];
		for variant in [i % 2, 1 - i % 2] {
			let start = Instant::now();
			graphs[variant].launch()?;
			ms[variant] = start.elapsed().as_secs_f64() * 1000.0;
			if i >= WARMUP {
				samples[variant].push(ms[variant]);
			}
		}
		println!("pair {i}: baseline {:.3} ms, downloads {:.3} ms", ms[0], ms[1]);
	}
	let [before, after] = samples.map(|mut times| {
		times.sort_by(f64::total_cmp);
		(times[(PAIRS - 1) / 2] + times[PAIRS / 2]) / 2.0
	});
	println!("Median: {before:.3} -> {after:.3} ms ({:+.3}%)", 100.0 * (after / before - 1.0));
	assert!(codes(&baseline) == codes(&output), "attention downloads changed the final output");
	Ok(())
}

#[test]
#[ignore = "requires CUDA, nvcc, model/embedding.safetensors and data/train/0000.bin"]
fn benchmark_embedding() -> Result<()> {
	let device = CudaDevice::new(0)?;
	let dir = Path::new("model");
	let config: Config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
	let input = StackInput::load(
		Path::new("data/train/0000.bin"),
		dir,
		&config,
		&device,
		false,
		&mut Diagnostics::new(),
	)?;
	let StackInput::Tokens { host, ids, weights, lookup, .. } = input else { unreachable!() };
	let dim = config.model_dim;
	let output = Tensor::new_empty(&[ids.elems(), dim], DType::E4m3, device.clone())?;
	ids.copy_from_cpu(&host)?;
	let args = EmbeddingArgs {
		ids: &ids,
		weights: &weights,
		output: &output,
	};
	for _ in 0..10 {
		lookup.launch(args)?;
	}
	let timer = x17ai::device::cuda::CudaTimer::new(&device)?;
	timer.start()?;
	for _ in 0..100 {
		lookup.launch(args)?;
	}
	timer.stop()?;
	device.synchronize()?;
	let us = timer.elapsed_seconds()? * 1e6 / 100.0;
	println!("Embedding lookup {:.2} us for {} tokens", us, ids.elems());

	let actual = output.to_cpu()?;
	let table = weights.to_cpu()?;
	device.synchronize()?;
	// SAFETY: host contains the complete aligned u16 sequence read by StackInput.
	let tokens =
		unsafe { std::slice::from_raw_parts(host.device_ptr().as_ptr::<u16>(), host.elems()) };
	for (row, &id) in codes(&actual).chunks_exact(dim).zip(tokens) {
		let start = usize::from(id) * dim;
		assert_eq!(row, &codes(&table)[start..start + dim], "embedding ID {id}");
	}
	Ok(())
}

#[test]
#[ignore = "exports final AttnRes output for the vocabulary benchmark, requires CUDA and prepared data"]
fn vocab_fixture() -> Result<()> {
	let device = CudaDevice::new(0)?;
	let dir = Path::new("model");
	let model = Model::load(dir, &device)?;
	let mut diag = Diagnostics::new();
	let input = StackInput::load(
		Path::new("data/train/0000.bin"),
		dir,
		&model.config,
		&device,
		true,
		&mut diag,
	)?;
	let state = ForwardState::new(&device, &model.config, &input, &mut diag)?;
	let kernels = Kernels::new(&device, &model.config, &mut diag)?;
	let output =
		Tensor::new_empty(state.x.shape(), DType::E4m3, PinnedCPUDevice::new(device.clone()))?;
	let exec = state.build_graph(&device, &model, &kernels, &input, &output, true)?;
	exec.launch()?;

	let head = input.head().expect("run init_model.py --add-vocab for a legacy model");
	let last_y = codes(&output).to_vec();
	let loss = head.mean_loss();
	assert!(loss.is_finite() && loss > 0.0);
	println!("Mean loss {loss:.6} nats");
	head.host_loss.save_safetensors_file(output_path("vocab_loss_f32.safetensors"))?;
	// Replaying must consume the updated codes and refresh L. The stack is frozen.
	exec.launch()?;
	let next_loss = head.mean_loss();
	println!("Mean loss after the vocabulary step {next_loss:.6} nats");
	assert!(next_loss.is_finite() && next_loss != loss);
	assert!(codes(&output) == last_y, "backward overwrote the final FFN download");
	drop(exec);

	// Both AttnRes steps write a query gradient and retire a history slot.
	let last = model.config.layers;
	let bwd = state.backward.unwrap();
	let dq = bwd.dq.select(last - 1)?.to_cpu()?;
	let dq_ffn = bwd.dq.select(last - 2)?.to_cpu()?;
	let dy = head.grad.select(0)?.to_cpu()?;
	let dy_scale = head.grad_scale.select(0)?.to_cpu()?;
	let g = state.history_slots[last].select(0)?.to_cpu()?;
	let g_scale = state.rrms.select(last)?.select(0)?.to_cpu()?;
	let g_ffn = state.history_slots[last - 1].select(0)?.to_cpu()?;
	let g_ffn_scale = state.rrms.select(last - 1)?.select(0)?.to_cpu()?;
	device.synchronize()?;
	for q in [floats(&dq), floats(&dq_ffn)] {
		assert!(q.iter().all(|v| v.is_finite()) && q.iter().any(|&v| v != 0.0));
	}
	for (row, scale) in [(&g, &g_scale), (&g_ffn, &g_ffn_scale), (&dy, &dy_scale)] {
		// SAFETY: Each scale is a synchronized FP32 scalar on the CPU.
		let scale = unsafe { *scale.device_ptr().as_ptr::<f32>() };
		assert!(scale.is_finite() && scale > 0.0);
		let sum_sq = codes(row).iter().map(|&v| decode_e4m3(v).powi(2)).sum::<f64>();
		assert!(((sum_sq / row.elems() as f64).sqrt() - 8.0).abs() < 0.1);
	}
	let x = state.x.to_cpu()?;
	device.synchronize()?;
	x.save_safetensors_file(output_path("vocab_x_i8.safetensors"))?;

	// Check the actual AttnRes multipliers and replayed operands at both
	// projections, including the in-place transition from factors to dZ.
	let ffn = bwd.ffn;
	let scales = bwd.ffn_scale;
	let dy = bwd.ffn_dy;
	let f = state.ffn_scratch.f.to_cpu()?;
	let dz = ffn.factors_or_dz.to_cpu()?;
	let x = state.attn_scratch.out.to_cpu()?;
	let dw_y = ffn.dw_y.to_cpu()?;
	let dw_f = ffn.dw_f.to_cpu()?;
	device.synchronize()?;
	fn floats(t: &Tensor) -> &[f32] {
		assert!(t.is_on_cpu() && t.dtype() == DType::F32);
		// SAFETY: All inputs are synchronized CPU tensors of contiguous FP32 values.
		unsafe { std::slice::from_raw_parts(t.device_ptr().as_ptr::<f32>(), t.elems()) }
	}
	let scale_y = super::ffn_y_scale(F_WIDTH);
	let scale_f = 1.0 / (super::FFN_DZ_SCALE * FIXED_I8_SCALE * (model.config.model_dim as f64).sqrt());
	for (grad, activation, dw, factor) in [(&dy, &f, &dw_y, scale_y), (&dz, &x, &dw_f, scale_f)] {
		let mut error = 0.0;
		let mut norm = 0.0;
		let a_codes = codes(activation);
		let grad_codes = codes(grad);
		for i in 0..16 {
			let row = i * (grad.size(1) - 1) / 15;
			let col = (i * 13 % 16) * (activation.size(1) - 1) / 15;
			let expected = floats(&scales).iter().enumerate().map(|(t, &s)| {
				let g = decode_e4m3(grad_codes[t * grad.size(1) + row]);
				let a = a_codes[t * activation.size(1) + col];
				let v = if activation.dtype() == DType::E4m3 { decode_e4m3(a) } else { f64::from(a) };
				g * f64::from(s) * v
			}).sum::<f64>() * factor;
			let actual = f64::from(floats(dw)[row * dw.size(1) + col]);
			error += (expected - actual).powi(2);
			norm += expected.powi(2);
		}
		assert!((error / norm).sqrt() < 0.005);
	}
	Ok(())
}
