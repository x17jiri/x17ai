//! Full AttnRes forward. Embeddings occupy history slot zero. Each projection
//! writes the next slot, which becomes visible to the following AttnRes call.

pub mod overfit;

use std::io::Read;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

use serde::Deserialize;
use x17ai::Diagnostics;
use x17ai::device::cuda::CudaDevice;
use x17ai::device::cuda::attn::{AttnDKVArgs, AttnDQArgs, AttnReplayArgs, SinkLionArgs, TemperatureLionArgs};
use x17ai::device::cuda::attnres::{AttnResArgs, AttnResBackwardArgs, AttnResKernel, QUERY_BLOCKS};
use x17ai::device::cuda::embedding::{EmbeddingArgs, EmbeddingBackwardArgs, EmbeddingKernel};
use x17ai::device::cuda::graph::{CudaGraph, CudaGraphExec, Node, PinnedCPUDevice};
use x17ai::dtype::DType;
use x17ai::tensor::Tensor;

use super::layers::{
	AttnCache, AttnInputBackward, AttnKernels, AttnLayer, AttnProjectionBackward, AttnScratch,
	FfnBackward, FfnKernels, FfnLayer, FfnScratch, load_tensor,
};
use super::vocab::VocabHead;
use super::{
	ATTN_OUT_I8_SCALE, ATTN_WIDTH, F_WIDTH, FIXED_I8_SCALE, HEAD_DIM, K_I8_SCALE, L2_NORM_EPS,
	N_HEADS, invalid_data,
	output_path, print_diagnostics,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Older model directories predate the per-attention-layer schedule.
fn default_attention_windows() -> Vec<usize> {
	vec![128, 256, 512, 1024, 2048, 4096, 8192, 0]
}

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
	#[serde(default = "default_attention_windows")]
	attention_windows: Vec<usize>,
	fixed_i8_scale: f64,
	k_i8_scale: f64,
	attn_out_i8_scale: f64,
}

impl Config {
	fn validate(&self) -> Result<()> {
		if self.attention_windows.is_empty()
			|| self.attention_windows.iter().any(|w| !w.is_multiple_of(16))
		{
			return Err(invalid_data(
				"ATTENTION_WINDOWS must be a nonempty list of multiples of 16 (0 for unlimited)".into(),
			).into());
		}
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

	// Each zero-based pair contains one attention layer and one FFN.
	fn attention_window(&self, pair: usize) -> usize {
		self.attention_windows[pair % self.attention_windows.len()]
	}

	fn load_pair(
		&self, dir: &Path, device: &Rc<CudaDevice>, index: usize, lion: bool,
	) -> Result<(AttnLayer, FfnLayer)> {
		let path = dir.join(format!("layer_{index}"));
		Ok((
			AttnLayer::load(
				&path.join("attn"), device, self.model_dim, self.learned_heads(),
				self.attention_window(index), lion,
			)?,
			FfnLayer::load(&path.join("ffn"), device, self.model_dim, lion)?,
		))
	}
}

#[test]
fn attention_window_schedule() -> Result<()> {
	let mut json = serde_json::json!({
		"layers": 56, "pairs": 28, "MODEL_DIM": 2048, "F_WIDTH": F_WIDTH,
		"HEAD_DIM": HEAD_DIM, "N_HEADS": N_HEADS, "N_POSITIONAL_HEADS": 4,
		"FIXED_I8_SCALE": FIXED_I8_SCALE, "K_I8_SCALE": K_I8_SCALE,
		"ATTN_OUT_I8_SCALE": ATTN_OUT_I8_SCALE,
	});
	let config: Config = serde_json::from_value(json.clone())?;
	config.validate()?;
	for i in 0..config.pairs {
		let expected = if i % 8 == 7 { 0 } else { 128 << (i % 8) };
		assert_eq!(config.attention_window(i), expected, "attention layer {}", i + 1);
	}
	json["ATTENTION_WINDOWS"] = serde_json::json!([0]);
	let mut config: Config = serde_json::from_value(json)?;
	config.validate()?;
	assert!((0..config.pairs).all(|i| config.attention_window(i) == 0));
	config.attention_windows = vec![128, 129];
	assert!(config.validate().is_err());
	config.attention_windows.clear();
	assert!(config.validate().is_err());
	Ok(())
}

struct Model {
	config: Config,
	queries: Tensor,
	query_momentum: Option<Tensor>,
	pairs: Vec<(AttnLayer, FfnLayer)>,
}

impl Model {
	fn load(dir: &Path, device: &Rc<CudaDevice>, lion: bool) -> Result<Self> {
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
		let query_momentum = if lion {
			let state = dir.join("attnres/lion");
			if !state.join("q_momentum.safetensors").is_file() {
				return Err(invalid_data(format!(
					"Missing AttnRes momentum. Run python init_model.py --add-attnres-lion --output {}", dir.display(),
				)).into());
			}
			Some(load_tensor(&state, "q_momentum", device, [config.layers, dim], DType::Bf16)?)
		} else {
			None
		};
		let mut pairs = Vec::with_capacity(config.pairs);
		for i in 0..config.pairs {
			pairs.push(config.load_pair(dir, device, i, lion)?);
		}
		Ok(Self { config, queries, query_momentum, pairs })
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

struct EmbeddingOptimizer {
	master: Tensor,
	momentum: Tensor,
}

enum StackInput {
	Embedded(Tensor),
	Tokens {
		host: Tensor,
		ids: Tensor,
		weights: Tensor,
		lookup: EmbeddingKernel,
		optimizer: Option<Box<EmbeddingOptimizer>>,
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
		Self::load_n(path, dir, config, device, lion, diag, 16384)
	}

	fn read_ids(
		path: &Path, config: &Config, pinned: Rc<PinnedCPUDevice>, tokens: usize, with_head: bool,
	) -> Result<(Tensor, Option<Tensor>)> {
		// Read one sequence from the start of the little-endian u16 corpus.
		let mut bytes = vec![0; 2 * (tokens + usize::from(with_head))];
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
				safetensors::tensor::TensorView::new(safetensors::Dtype::U16, vec![tokens], data)?;
			Ok(Tensor::from_safetensors_view(&view, pinned.clone())?)
		};
		let host = sequence(&bytes[..2 * tokens])?;
		let targets = if with_head { Some(sequence(&bytes[2..])?) } else { None };
		Ok((host, targets))
	}

	fn load_n(
		path: &Path, dir: &Path, config: &Config, device: &Rc<CudaDevice>,
		lion: bool, diag: &mut Diagnostics, count: usize,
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
		let (host, targets) = Self::read_ids(path, config, pinned, count, with_head)?;
		let head = if let Some(targets) = targets {
			use x17ai::device::cuda::vocab::{DIM, VOCAB};
			if config.vocab_size != VOCAB || config.model_dim != DIM {
				return Err(
					invalid_data(format!("vocabulary kernel requires [{VOCAB}, {DIM}]")).into()
				);
			}
			Some(Box::new(VocabHead::load(&vocab, device, targets, lion, diag)?))
		} else {
			None
		};
		let shape = [config.vocab_size, config.model_dim];
		let optimizer = if lion {
			let state = dir.join("embedding/lion");
			if !state.is_dir() {
				return Err(invalid_data(format!(
					"Missing embedding state. Run python init_model.py --add-embedding-lion --output {}", dir.display(),
				)).into());
			}
			Some(Box::new(EmbeddingOptimizer {
				master: load_tensor(&state, "master", device, shape, DType::F32)?,
				momentum: load_tensor(&state, "momentum", device, shape, DType::Bf16)?,
			}))
		} else {
			None
		};
		Ok(Self::Tokens {
			head,
			optimizer,
			host,
			ids: Tensor::new_empty(&[count], DType::UInt16, device.clone())?,
			weights: load_tensor(dir, "embedding", device, shape, DType::E4m3)?,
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

	fn add_backward<'a>(&'a self, graph: &mut CudaGraph<'a>, dy: &'a Tensor, deps: &[Node]) -> Result<Node> {
		let Self::Tokens { ids, weights, lookup, optimizer: Some(opt), .. } = self else {
			return Err(invalid_data("embedding backward requires token IDs and Lion state".into()).into());
		};
		let args = EmbeddingBackwardArgs {
			ids, weights, dy, master: &opt.master, momentum: &opt.momentum, params: super::LION,
		};
		Ok(lookup.add_backward(graph, args, deps)?)
	}
}

struct BackwardState {
	dq: Tensor,
	partials: Tensor,
	ffn: FfnBackward,
	attn_projection: AttnProjectionBackward,
	attn_input: AttnInputBackward<x17ai::device::cuda::gemm::LionEpilogue>,
	// Replay replaces BF16 dA with BF16 G in place.
	attn_g: Tensor,
	attn_dqg: Tensor,
	attn_dkv: Tensor,
	dt_partials: Tensor,
	// Keep the FP32 gradients for diagnostics after the fused temperature updates.
	attn_dt: Vec<Tensor>,
	sink_partials: Tensor,
	attn_dsinks: Tensor,
	// Preserve projection operands before the graph reuses their buffers.
	#[cfg(test)]
	attn_dy: Tensor,
	#[cfg(test)]
	vocab_x: Tensor,
	#[cfg(test)]
	attn_x: Tensor,
	#[cfg(test)]
	ffn_dy: Tensor,
	#[cfg(test)]
	ffn_x: Tensor,
	#[cfg(test)]
	ffn_forward_x: Tensor,
	#[cfg(test)]
	ffn_f: Tensor,
	#[cfg(test)]
	ffn_dz: Tensor,
}

impl BackwardState {
	fn attn_dq_args(&self, pair: usize) -> AttnDQArgs<'_> {
		AttnDQArgs {
			g: &self.attn_g, dqg: &self.attn_dqg, partials: &self.dt_partials,
			d_temperature: &self.attn_dt[pair], sink_partials: &self.sink_partials,
			d_sinks: &self.attn_dsinks, update_sinks: None,
		}
	}

	fn attn_dkv_args<'a>(&'a self, cache: &'a AttnCache, model_dim: usize) -> AttnDKVArgs<'a> {
		AttnDKVArgs {
			g: &self.attn_g, kv_rrms: &cache.kv_rrms, dkv: &self.attn_dkv, model_dim,
		}
	}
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

		let mut cache = Vec::with_capacity(config.pairs);
		for _ in 0..config.pairs {
			cache.push(AttnCache {
				kv_rrms: new_matrix(tokens, N_HEADS, DType::F32)?,
				saved_m: new_matrix(heads, tokens, DType::F32)?,
			});
		}
		let backward = if input.head().is_some_and(VocabHead::training) {
			let ffn = FfnBackward::new(device, dim, tokens, diag)?;
			let partials = new_matrix(tokens.min(QUERY_BLOCKS), dim, DType::F32)?;
			// The FFN update finishes reading dZ before attention computes dKV.
			let kv_width = heads * HEAD_DIM + ATTN_WIDTH;
			let attn_dkv = if kv_width <= 2 * F_WIDTH {
				ffn.factors_or_dz.prefix(&[tokens, kv_width])?
			} else {
				new_matrix(tokens, kv_width, DType::Bf16)?
			};
			// AttnRes is done with its reduction scratch before dQ starts.
			let rows = 2 * heads * (tokens / 64);
			let sink_partials = if rows * HEAD_DIM <= partials.elems() {
				partials.prefix(&[rows, HEAD_DIM])?
			} else {
				new_matrix(rows, HEAD_DIM, DType::F32)?
			};
			Some(BackwardState {
				dq: new_matrix(count - 1, dim, DType::F32)?,
				partials,
				ffn,
				attn_g: new_matrix(tokens, ATTN_WIDTH, DType::Bf16)?,
				attn_dqg: new_matrix(tokens, heads * HEAD_DIM + N_HEADS, DType::Bf16)?,
				attn_dkv,
				dt_partials: new_matrix(heads, tokens / 16, DType::F32)?,
				attn_dt: (0..config.pairs).map(|_| new_matrix(N_HEADS, 1, DType::F32))
					.collect::<std::result::Result<_, _>>()?,
				sink_partials,
				attn_dsinks: new_matrix(heads + N_HEADS, HEAD_DIM, DType::F32)?,
				attn_projection: AttnProjectionBackward::new(device, dim, diag)?,
				attn_input: AttnInputBackward::new(device, dim, heads, diag)?,
				#[cfg(test)]
				attn_dy: Tensor::new_empty(&[tokens, dim], DType::Bf16, PinnedCPUDevice::new(device.clone()))?,
				#[cfg(test)]
				vocab_x: Tensor::new_empty(&[tokens, dim], DType::Int8, PinnedCPUDevice::new(device.clone()))?,
				#[cfg(test)]
				attn_x: Tensor::new_empty(&[tokens, dim], DType::Int8, PinnedCPUDevice::new(device.clone()))?,
				#[cfg(test)]
				ffn_dy: Tensor::new_empty(&[tokens, dim], DType::Bf16, PinnedCPUDevice::new(device.clone()))?,
				#[cfg(test)]
				ffn_x: Tensor::new_empty(&[tokens, dim], DType::Int8, PinnedCPUDevice::new(device.clone()))?,
				#[cfg(test)]
				ffn_forward_x: Tensor::new_empty(&[tokens, dim], DType::Int8, PinnedCPUDevice::new(device.clone()))?,
				#[cfg(test)]
				ffn_f: Tensor::new_empty(&[tokens, F_WIDTH], DType::E4m3, PinnedCPUDevice::new(device.clone()))?,
				#[cfg(test)]
				ffn_dz: Tensor::new_empty(&[tokens, 2 * F_WIDTH], DType::Bf16, PinnedCPUDevice::new(device.clone()))?,
			})
		} else {
			None
		};
		// During training the last reader of F is the FFN weight update, before dA.
		// Without backward, F is dead by the time the vocabulary kernel writes dX.
		let spare = backward.as_ref().map(|b| &b.attn_g)
			.or_else(|| input.head().map(|head| &head.grad));
		let f = if let Some(buf) = spare && buf.bytes() >= tokens * F_WIDTH {
			buf.view_dtype(DType::E4m3, &[buf.bytes()])?.prefix(&[tokens, F_WIDTH])?
		} else {
			new_matrix(tokens, F_WIDTH, DType::E4m3)?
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
			ffn_scratch: FfnScratch { f },
		})
	}

	fn build_graph<'a>(
		&'a self,
		device: &'a CudaDevice,
		model: &'a Model,
		kernels: &'a Kernels,
		input: &'a StackInput,
		output: &'a Tensor,
		// Only the diagnostic tests request a host copy of each attention output.
		downloads: Option<&'a [Tensor]>,
	) -> Result<CudaGraphExec<'a>> {
		self.graph(device, model, kernels, input, output, downloads, self.backward.as_ref())
	}

	// An evaluation graph shares the live weights and workspace, with all updates omitted.
	fn graph<'a>(
		&'a self, device: &'a CudaDevice, model: &'a Model, kernels: &'a Kernels,
		input: &'a StackInput, output: &'a Tensor, downloads: Option<&'a [Tensor]>,
		backward: Option<&'a BackwardState>,
	) -> Result<CudaGraphExec<'a>> {
		let mut graph = CudaGraph::new(device)?;
		// Recompute both branch inputs with the same online summation and
		// rounding as forward. Only the destination buffer may differ.
		let mix = |depth, output| {
			(
				AttnResArgs {
					query: &model.queries,
					history: &self.history,
					rrms: &self.rrms,
					saved_m: &self.saved_m,
					depth,
					output,
				},
				L2_NORM_EPS as f32,
			)
		};

		// History and the shared attention output have distinct dependencies.
		let mut previous_download = None;
		let mut ready = input.add(&mut graph, &self.history_slots[0])?;
		for (i, (attn, ffn)) in model.pairs.iter().enumerate() {
			let depth = 2 * i + 1;
			let x_attn = graph.add_kernel(&kernels.attnres, mix(depth, &self.x), &[ready])?;
			#[cfg(test)]
			let x_attn = if let Some(bwd) = backward.filter(|_| i + 1 == model.config.pairs) {
				graph.add_download(&self.x, &bwd.attn_x, &[x_attn])?
			} else {
				x_attn
			};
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
			if let Some(downloads) = downloads {
				// This copy and the output projection can read scratch.out in parallel.
				previous_download = Some(graph.add_download(
					&self.attn_scratch.out,
					&downloads[i],
					&[attention],
				)?);
			}
			let x_ffn = graph.add_kernel(&kernels.attnres, mix(depth + 1, &self.x), &[attn_y])?;
			#[cfg(test)]
			let x_ffn = if let Some(bwd) = backward.filter(|_| i + 1 == model.config.pairs) {
				graph.add_download(&self.x, &bwd.ffn_forward_x, &[x_ffn])?
			} else {
				x_ffn
			};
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
				graph.add_kernel(&kernels.attnres, mix(self.history_slots.len(), &self.x), &[ready])?;
			let (dx, x_free) = head.add(&mut graph, &self.x, final_x, backward.is_some())?;
			if let Some(bwd) = backward {
				// The vocabulary weight update can run in parallel. The host
				// copy must finish before the final history slot is reused.
				let backward = AttnResBackwardArgs {
					query: &model.queries,
					history: &self.history,
					rrms: &self.rrms,
					saved_m: &self.saved_m,
					depth: self.history_slots.len(),
					grad: &head.grad,
					partials: &bwd.partials,
					dq: &bwd.dq,
				};
				#[cfg(test)]
				let x_free = graph.add_download(&self.x, &bwd.vocab_x, &[x_free])?;
				let mut ready = [dx, downloaded];
				// Each pair uses the same workspace. Both input weight updates
				// must finish before the next pair can reuse X, dQG and dKV.
				for (i, (attn, ffn)) in model.pairs.iter().enumerate().rev() {
					let Some(opt) = &attn.optimizer else { break };
					let depth = 2 * i + 1;
					let dy = kernels.attnres.add_backward(
						&mut graph, AttnResBackwardArgs { depth: depth + 2, ..backward }, &ready,
					)?;
					// FFN borrows A so its replay can overlap the vocabulary update.
					let ffn_x = &self.attn_scratch.out;
					let mut deps = vec![dy];
					deps.extend(previous_download.take());
					#[cfg(test)]
					deps.push(graph.add_download(&head.grad, &bwd.ffn_dy, &[dy])?);
					let replay = graph.add_kernel(&kernels.attnres, mix(depth + 1, ffn_x), &deps)?;
					let ffn_done = ffn.add_backward(
						&mut graph, &kernels.ffn, &self.ffn_scratch, &bwd.ffn,
						ffn_x, &head.grad, &[replay],
					)?;
					#[cfg(test)]
					let ffn_done = graph.add_download(ffn_x, &bwd.ffn_x, &[ffn_done])?;
					#[cfg(test)]
					let ffn_done = graph.add_download(&self.ffn_scratch.f, &bwd.ffn_f, &[ffn_done])?;
					#[cfg(test)]
					let ffn_done = graph.add_download(&bwd.ffn.factors_or_dz, &bwd.ffn_dz, &[ffn_done])?;
					let dy = kernels.attnres.add_backward(
						&mut graph, AttnResBackwardArgs { depth: depth + 1, ..backward }, &[ffn_done],
					)?;

					// Keep X through both input weight updates. dA can run while
					// AttnRes and the three projections reconstruct the attention inputs.
					let x_ready = graph.add_kernel(&kernels.attnres, mix(depth, &self.x), &[dy, x_free])?;
					let projections = attn.add_input_projections(
						&mut graph, &kernels.attn, &self.x, &self.attn_scratch, None, &[x_ready],
					)?;
					let (replay, updated) = attn.add_output_backward(
						&mut graph, &kernels.attn, &bwd.attn_projection, &self.attn_scratch, &head.grad,
						AttnReplayArgs { da: &bwd.attn_g, g: &bwd.attn_g, dqg: &bwd.attn_dqg }, dy, projections,
					)?;
					// The output update, dQ and dKV all read replay results independently.
					let cache = &self.cache[i];
					let args = attn.attention_args(&self.attn_scratch, Some(&cache.saved_m));
					let (q_ready, kv_ready) = kernels.attn.attention.add_backward_lion(
						&mut graph, args, AttnDQArgs {
							update_sinks: Some(SinkLionArgs {
								master: &opt.sink_master, momentum: &opt.sink_momentum, params: super::LION,
							}),
							..bwd.attn_dq_args(i)
						},
						bwd.attn_dkv_args(cache, model.config.model_dim),
						TemperatureLionArgs {
							momentum: &opt.temperature_momentum, params: super::TEMPERATURE_LION,
						}, &[replay],
					)?;
					#[cfg(test)]
					let updated = graph.add_download(&head.grad, &bwd.attn_dy, &[updated])?;
					ready = attn.add_input_backward(
						&mut graph, &bwd.attn_input, &self.x, (&bwd.attn_dqg, q_ready), (&bwd.attn_dkv, kv_ready),
						(&head.grad, updated),
					)?;
					if i == 0 {
						// The embedding is the last source that needs the old queries.
						// Its optimizer and the query update can then run in parallel.
						let dy = kernels.attnres.add_backward(
							&mut graph, AttnResBackwardArgs { depth: 1, ..backward }, &ready,
						)?;
						input.add_backward(&mut graph, &head.grad, &[dy])?;
						if let Some(momentum) = &model.query_momentum {
							kernels.attnres.add_query_update(
								&mut graph, &model.queries, &bwd.dq, momentum, super::LION, &[dy],
							)?;
						}
					}
				}
			}
		}
		Ok(graph.instantiate()?)
	}
}

fn floats(t: &Tensor) -> &[f32] {
	assert!(t.is_on_cpu() && t.dtype() == DType::F32);
	// SAFETY: All inputs are synchronized CPU tensors of contiguous FP32 values.
	unsafe { std::slice::from_raw_parts(t.device_ptr().as_ptr::<f32>(), t.elems()) }
}

pub fn run(dir: &Path, input_path: &Path, lion: bool) -> Result<()> {
	let device = CudaDevice::new(0)?;
	let host = PinnedCPUDevice::new(device.clone());
	let model = Model::load(dir, &device, lion)?;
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
	let exec = state.build_graph(&device, &model, &kernels, &input, &output, None)?;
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
		if let Some(bwd) = &state.backward {
			println!(
				"Applied one Lion step to active embeddings, vocabulary, AttnRes queries and all {} pairs' projections, sinks and learned temperatures in memory. Reported loss precedes the update.",
				model.config.pairs,
			);
			// Only the learned heads contribute. Read these small vectors outside graph timing.
			let heads = model.config.learned_heads();
			let temperature = model.pairs.last().unwrap().0.temperature.copy_to_cpu()?;
			let dt = bwd.attn_dt.last().unwrap().copy_to_cpu()?;
			device.synchronize()?;
			for (name, tensor) in [("temperature after update", &temperature), ("dTemperature", &dt)] {
				let values = &floats(tensor)[..heads];
				if let Some(i) = values.iter().position(|v| !v.is_finite()) {
					return Err(invalid_data(format!("non-finite {name} in final attention head {i}")).into());
				}
				let min = values.iter().copied().fold(f32::INFINITY, f32::min);
				let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
				println!("Final attention {name} over {heads} learned heads [{min:.6e}, {max:.6e}]");
			}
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

#[cfg(test)]
fn attention_download_buffers(device: &Rc<CudaDevice>, layers: usize, tokens: usize) -> Result<Vec<Tensor>> {
	let host = Tensor::new_empty(
		&[layers, tokens, ATTN_WIDTH], DType::Int8, PinnedCPUDevice::new(device.clone()),
	)?;
	(0..layers).map(|i| Ok(host.select(i)?)).collect()
}

#[test]
#[ignore = "requires CUDA, nvcc and zero-initialized AttnRes queries from init_model.py"]
fn stack_forward() -> Result<()> {
	let device = CudaDevice::new(0)?;
	let model = Model::load(Path::new("model"), &device, false)?;
	let dim = model.config.model_dim;
	let tokens = 64;
	let host = PinnedCPUDevice::new(device.clone());
	let input = Tensor::new_empty(&[tokens, dim], DType::E4m3, host.clone())?;
	let output = Tensor::new_empty(input.shape(), DType::E4m3, host)?;
	let input = StackInput::Embedded(input);
	let state = ForwardState::new(&device, &model.config, &input, &mut Diagnostics::new())?;
	assert!(state.history.select(state.history_slots.len()).is_err());
	let kernels = Kernels::new(&device, &model.config, &mut Diagnostics::new())?;
	let downloads = attention_download_buffers(&device, model.config.pairs, tokens)?;
	{
		let exec = state.build_graph(&device, &model, &kernels, &input, &output, Some(&downloads))?;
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
	let factors = Tensor::new_empty(&[tokens, 2 * F_WIDTH], DType::Bf16, device.clone())?;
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
		let uploaded = graph.add_upload(&downloads[i], a, &[])?;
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
	let model = Model::load(Path::new("model"), &device, false)?;
	let input = StackInput::Embedded(input);
	let state = ForwardState::new(&device, &model.config, &input, &mut Diagnostics::new())?;
	let kernels = Kernels::new(&device, &model.config, &mut Diagnostics::new())?;
	let downloads = attention_download_buffers(&device, model.config.pairs, output.size(0))?;
	let graphs = [
		state.build_graph(&device, &model, &kernels, &input, &baseline, None)?,
		state.build_graph(&device, &model, &kernels, &input, &output, Some(&downloads))?,
	];
	let bytes: usize = downloads.iter().map(Tensor::bytes).sum();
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
#[ignore = "requires CUDA and nvcc"]
fn sparse_embedding_lion() -> Result<()> {
	use safetensors::Dtype;
	use x17ai::device::cuda::lion::Lion;
	use x17ai::literal::TensorLiteral1D;
	const D: usize = 4096;
	const V: usize = 5;
	const T: usize = 35;
	let device = CudaDevice::new(0)?;
	let host = PinnedCPUDevice::new(device.clone());
	let kernel = EmbeddingKernel::new(device.clone(), &mut Diagnostics::new())
		.map_err(|_| "failed to generate embedding kernels")?;
	let input = Tensor::new_empty(&[T], DType::UInt16, host.clone())?;
	let ids = Tensor::new_empty(&[T], DType::UInt16, device.clone())?;
	let matrix = |dtype, rows, bytes: &[u8]| -> Result<Tensor> {
		let view = safetensors::tensor::TensorView::new(dtype, vec![rows, D], bytes)?;
		Ok(Tensor::from_safetensors_view(&view, device.clone())?)
	};
	let weights = matrix(Dtype::F8_E4M3, V, &vec![0x38; V*D])?;
	let master = matrix(Dtype::F32, V, &1.0_f32.to_le_bytes().repeat(V*D))?;
	let momentum = matrix(Dtype::BF16, V, &vec![0; 2*V*D])?;
	// Opposite contributions at 31 and 32 cancel across a warp boundary.
	let grad = |t: usize, d: usize| if (t + d).is_multiple_of(2) { 1.0_f32 } else { -1.0 };
	let bytes: Vec<_> = (0..T*D)
		.flat_map(|i| ((grad(i/D, i%D).to_bits() >> 16) as u16).to_le_bytes()).collect();
	let dy = matrix(Dtype::BF16, T, &bytes)?;
	// Binary fractions make both steps exact, including the BF16 momentum.
	let params = Lion { lr: 0.125, beta1: 0.5, beta2: 0.75, decay: 0.5 };
	let args = EmbeddingBackwardArgs {
		ids: &ids, weights: &weights, master: &master, momentum: &momentum, dy: &dy, params,
	};
	let aliased = dy.prefix(&[V, D])?;
	let mut graph = CudaGraph::new(&device)?;
	let upload = graph.add_upload(&input, &ids, &[])?;
	for invalid in [
		EmbeddingBackwardArgs { dy: &weights, ..args },
		EmbeddingBackwardArgs { momentum: &aliased, ..args },
	] {
		assert!(kernel.add_backward(&mut graph, invalid, &[upload]).is_err());
	}
	kernel.add_backward(&mut graph, args, &[upload])?;
	let exec = graph.instantiate()?;
	let mut w = vec![1.0_f32; V*D];
	let mut m = vec![0.0_f32; V*D];
	let mut first = [0_u16; T];
	first[31..].copy_from_slice(&[1, 1, 4, 2]);
	// ID 0 becomes absent with nonzero momentum. ID 3 is new on replay.
	let mut second = [3_u16; T];
	second[1] = 4;
	second[34] = 2;
	for batch in [first, second] {
		input.copy_from_cpu(&Tensor::new(&TensorLiteral1D::new(&batch), host.clone())?)?;
		exec.launch()?;
		let actual_w = master.copy_to_cpu()?;
		let actual_m = momentum.copy_to_cpu()?;
		let actual_codes = weights.copy_to_cpu()?;
		device.synchronize()?;
		for i in 0..V*D {
			let id = (i / D) as u16;
			if batch.contains(&id) {
				let g = (0..T).filter(|&t| batch[t] == id).map(|t| grad(t, i%D)).sum::<f32>();
				let u = params.beta1 * m[i] + (1.0 - params.beta1) * g;
				let sign = if u == 0.0 { 0.0 } else { u.signum() };
				w[i] -= params.lr * (sign + params.decay * w[i]);
				m[i] = params.beta2 * m[i] + (1.0 - params.beta2) * g;
			}
			assert_eq!(floats(&actual_w)[i], w[i], "embedding master {i}");
			assert_eq!(words(&actual_m)[i] as u16, (m[i].to_bits() >> 16) as u16, "momentum {i}");
			// All masters stay between 0.5 and 2, with ties rounded away from zero.
			let code = if w[i] < 1.0 { 0x30 + ((w[i] - 0.5)*16.0).round() as i8 }
				else { 0x38 + ((w[i] - 1.0)*8.0).round() as i8 };
			assert_eq!(codes(&actual_codes)[i], code, "embedding code {i}");
		}
	}
	Ok(())
}

#[test]
#[ignore = "requires CUDA, nvcc, two prepared Lion pairs and data/train/0000.bin"]
fn attention_replay_across_pairs() -> Result<()> {
	let device = CudaDevice::new(0)?;
	let dir = Path::new("model");
	let mut config: Config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
	config.validate()?;
	// The second pair uses a different window and overwrites all three projections.
	let dim = config.model_dim;
	config.pairs = 2;
	config.layers = 4;
	config.attention_windows = vec![128, 256];
	let pairs = vec![
		config.load_pair(dir, &device, 0, true)?,
		config.load_pair(dir, &device, 1, true)?,
	];
	let queries = Tensor::from_safetensors_file(dir.join("attnres/attnres_q.safetensors"), device.clone())?;
	let model = Model { queries: queries.rows(0..config.layers)?, query_momentum: None, pairs, config };
	let mut diag = Diagnostics::new();
	let input = StackInput::load(Path::new("data/train/0000.bin"), dir, &model.config, &device, true, &mut diag)?;
	let state = ForwardState::new(&device, &model.config, &input, &mut diag)?;
	let kernels = Kernels::new(&device, &model.config, &mut diag)?;
	let host = PinnedCPUDevice::new(device.clone());
	let output = Tensor::new_empty(state.x.shape(), DType::E4m3, host)?;
	let downloads = attention_download_buffers(&device, model.config.pairs, output.size(0))?;
	let exec = state.build_graph(&device, &model, &kernels, &input, &output, Some(&downloads))?;
	for _ in 0..2 {
		exec.launch()?;
		let a = state.attn_scratch.out.copy_to_cpu()?;
		let dq = state.backward.as_ref().unwrap().dq.copy_to_cpu()?;
		device.synchronize()?;
		assert!(codes(&downloads[0]) != codes(&downloads[1]));
		// At depth one AttnRes replay reconstructs the embedding input exactly.
		assert!(codes(&a) == codes(&downloads[0]), "first attention replay used stale projections");
		for row in floats(&dq).chunks_exact(dim) {
			assert!(row.iter().all(|v| v.is_finite()) && row.iter().any(|&v| v != 0.0));
		}
	}
	// The last replay leaves the first layer's projections in scratch. Use the same
	// post-update sinks and temperatures for both direct launches.
	let args = model.pairs[0].0.attention_args(&state.attn_scratch, None);
	assert_eq!(args.window_size, 128);
	assert_eq!(model.pairs[1].0.attention_args(&state.attn_scratch, None).window_size, 256);
	let tokens = output.size(0);
	for window in [0, args.window_size, tokens * 2] {
		let scores: usize = (0..tokens).map(|t| 1 + if window == 0 { t } else { t.min(window) }).sum();
		let ops = 4 * model.config.learned_heads() * HEAD_DIM * scores;
		assert_eq!(kernels.attn.attention.n_ops(tokens, window), ops as f64);
	}
	kernels.attn.attention.launch(args)?;
	let limited = args.out.copy_to_cpu()?;
	let mut unrestricted = args;
	unrestricted.window_size = 0;
	kernels.attn.attention.launch(unrestricted)?;
	let full = args.out.copy_to_cpu()?;
	device.synchronize()?;
	// At t = 128 all 128 previous tokens are still visible.
	let end = (args.window_size + 1) * ATTN_WIDTH;
	assert!(codes(&limited)[..end] == codes(&full)[..end]);
	assert!(codes(&limited)[end..] != codes(&full)[end..]);
	Ok(())
}

#[cfg(test)]
fn words(t: &Tensor) -> &[i16] {
	assert!(t.is_on_cpu() && matches!(t.dtype(), DType::Int16 | DType::F16 | DType::Bf16));
	// SAFETY: All types are contiguous 16-bit values in synchronized CPU storage.
	unsafe { std::slice::from_raw_parts(t.device_ptr().as_ptr::<i16>(), t.elems()) }
}

#[test]
#[ignore = "requires CUDA, all Lion states, a corpus and the full training VRAM budget"]
fn lion_all_pairs() -> Result<()> {
	let device = CudaDevice::new(0)?;
	let dir = Path::new("model");
	let model = Model::load(dir, &device, true)?;
	let mut diag = Diagnostics::new();
	let input = StackInput::load(Path::new("data/train/0000.bin"), dir, &model.config, &device, true, &mut diag)?;
	let state = ForwardState::new(&device, &model.config, &input, &mut diag)?;
	let kernels = Kernels::new(&device, &model.config, &mut diag)?;
	let output = Tensor::new_empty(state.x.shape(), DType::E4m3, PinnedCPUDevice::new(device.clone()))?;
	let exec = state.build_graph(&device, &model, &kernels, &input, &output, None)?;

	// Sample momentum on the host. A step can change the master without changing INT8 codes.
	let sample = || -> Result<_> {
		let mut rows = Vec::new();
		for (attn, ffn) in &model.pairs {
			let a = attn.optimizer.as_ref().unwrap();
			let f = ffn.optimizer.as_ref().unwrap();
			let gate = model.config.learned_heads() * HEAD_DIM;
			for (m, row) in [
				(&a.qg.momentum, 0), (&a.qg.momentum, gate), (&a.kv.momentum, 0),
				(&a.y.momentum, 0), (&a.sink_momentum, 0), (&f.f.momentum, 0), (&f.y.momentum, 0),
			] {
				rows.push(m.select(row)?.to_cpu()?);
			}
		}
		device.synchronize()?;
		Ok(rows)
	};
	// Check the first update and a replay that reads nonzero queries and momentum.
	let before = sample()?;
	let momentum = model.query_momentum.as_ref().unwrap();
	let bwd = state.backward.as_ref().unwrap();
	// Check the most frequent input ID against a CPU sum of its actual depth-one dY rows.
	let StackInput::Tokens { host, optimizer: Some(embedding), .. } = &input else { unreachable!() };
	// SAFETY: StackInput loaded a contiguous pinned vector of u16 token IDs.
	let ids = unsafe { std::slice::from_raw_parts(host.device_ptr().as_ptr::<u16>(), host.elems()) };
	let mut counts = vec![0; model.config.vocab_size];
	for &id in ids { counts[usize::from(id)] += 1; }
	let id = counts.iter().enumerate().max_by_key(|(_, n)| **n).unwrap().0;
	let positions: Vec<_> = (0..ids.len()).filter(|&t| usize::from(ids[t]) == id).collect();
	let embedding_row = || -> Result<_> {
		Ok((embedding.master.select(id)?.to_cpu()?, embedding.momentum.select(id)?.to_cpu()?))
	};
	let temperatures = || -> Result<Vec<_>> {
		model.pairs.iter().map(|(attn, _)| {
			let opt = attn.optimizer.as_ref().unwrap();
			Ok((attn.temperature.copy_to_cpu()?, opt.temperature_momentum.copy_to_cpu()?))
		}).collect()
	};
	let mut temp = temperatures()?;
	let (mut ew, mut em) = embedding_row()?;
	let mut q = model.queries.copy_to_cpu()?;
	let mut m = momentum.copy_to_cpu()?;
	device.synchronize()?;
	for _ in 0..2 {
		exec.launch()?;
		let next_temp = temperatures()?;
		let dt = bwd.attn_dt.iter().map(Tensor::copy_to_cpu).collect::<std::result::Result<Vec<_>, _>>()?;
		let (next_ew, next_em) = embedding_row()?;
		let dy = input.head().unwrap().grad.copy_to_cpu()?;
		let next_q = model.queries.copy_to_cpu()?;
		let next_m = momentum.copy_to_cpu()?;
		let dq = bwd.dq.copy_to_cpu()?;
		device.synchronize()?;
		for (i, row) in floats(&dq).chunks_exact(model.config.model_dim).enumerate() {
			assert!(row.iter().all(|v| v.is_finite()) && row.iter().any(|&v| v != 0.0), "invalid query gradient {i}");
		}
		let lion = super::LION;
		let bf = |t: &Tensor, i: usize| f32::from_bits((words(t)[i] as u32) << 16);
		let check = |name: &str, i, grad: f32, lr: f32, w: &Tensor, m: &Tensor, next_w: &Tensor, next_m: &Tensor| {
			let weight = floats(w)[i];
			let prev = bf(m, i);
			let u = lion.beta1 * prev + (1.0 - lion.beta1) * grad;
			let sign = if u == 0.0 { 0.0 } else { u.signum() };
			let expected_w = weight - lr * (sign + lion.decay * weight);
			let expected_m = lion.beta2 * prev + (1.0 - lion.beta2) * grad;
			let tol = 0.004 * expected_m.abs() + 1e-7 * (prev.abs() + grad.abs());
			assert!((bf(next_m, i) - expected_m).abs() <= tol, "{name} momentum {i}");
			assert!((floats(next_w)[i] - expected_w).abs() <= 2e-7 * (weight.abs() + lr), "{name} weight {i}");
		};
		for (pair, ((w, m), (nw, nm))) in temp.iter().zip(&next_temp).enumerate() {
			let name = format!("temperature in pair {pair}");
			for (h, &g) in floats(&dt[pair]).iter().enumerate() {
				if h < model.config.learned_heads() {
					check(&name, h, g, lion.lr / 10.0, w, m, nw, nm);
				} else {
					assert_eq!(g, 0.0);
					assert_eq!(floats(nw)[h], floats(w)[h]);
					assert_eq!(words(nm)[h], words(m)[h]);
				}
			}
		}
		temp = next_temp;
		for (i, &grad) in floats(&dq).iter().enumerate() {
			check("AttnRes", i, grad, lion.lr, &q, &m, &next_q, &next_m);
		}
		let dim = model.config.model_dim;
		for i in 0..dim {
			let grad = positions.iter().map(|&t| bf(&dy, t * dim + i)).sum();
			check("embedding", i, grad, lion.lr, &ew, &em, &next_ew, &next_em);
		}
		assert_ne!(words(&em), words(&next_em));
		(ew, em) = (next_ew, next_em);
		q = next_q;
		m = next_m;
	}
	let after = sample()?;
	for (i, (old, new)) in before.iter().zip(&after).enumerate() {
		assert!(words(old) != words(new), "unchanged momentum in pair {}, sample {}", i / 7, i % 7);
		assert!(words(new).iter().all(|v| v & 0x7f80 != 0x7f80), "non-finite momentum in pair {}", i / 7);
	}
	// Time the sparse update alone on the same IDs and final embedding gradient.
	let mut graph = CudaGraph::new(&device)?;
	input.add_backward(&mut graph, &input.head().unwrap().grad, &[])?;
	let update = graph.instantiate()?;
	let timer = x17ai::device::cuda::CudaTimer::new(&device)?;
	let mut times = Vec::new();
	for _ in 0..25 {
		timer.start()?;
		update.launch()?;
		timer.stop()?;
		device.synchronize()?;
		times.push(timer.elapsed_seconds()? * 1e3);
	}
	times.sort_by(f64::total_cmp);
	println!("Embedding backward + Lion, {} active IDs, median {:.3} ms",
		counts.iter().filter(|&&n| n > 0).count(), times[times.len()/2]);
	Ok(())
}

#[test]
#[ignore = "exports final AttnRes output for the vocabulary benchmark, requires CUDA and prepared data"]
fn vocab_fixture() -> Result<()> {
	let device = CudaDevice::new(0)?;
	let dir = Path::new("model");
	// Keep the final pair's scratch live for comparison with unfused kernels.
	let mut model = Model::load(dir, &device, false)?;
	let last_pair = model.config.pairs - 1;
	model.pairs[last_pair] = model.config.load_pair(dir, &device, last_pair, true)?;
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
	let exec = state.build_graph(&device, &model, &kernels, &input, &output, None)?;
	let (attn, layer) = model.pairs.last().unwrap();
	let attn_opt = attn.optimizer.as_ref().unwrap();
	let opt = layer.optimizer.as_ref().unwrap();
	let params = [
		(&attn.y, &attn_opt.y), (&layer.y, &opt.y), (&layer.f, &opt.f),
		(&attn.qg, &attn_opt.qg), (&attn.kv, &attn_opt.kv),
	];
	let initial_sinks = [attn.sinks_k.copy_to_cpu()?, attn.sinks_v.copy_to_cpu()?];
	let initial_temp = attn.temperature.copy_to_cpu()?;
	let initial_codes = params.iter().map(|(w, _)| w.copy_to_cpu()).collect::<std::result::Result<Vec<_>, _>>()?;
	device.synchronize()?;
	exec.launch()?;

	let head = input.head().expect("run init_model.py --add-vocab for a legacy model");
	let last_y = codes(&output).to_vec();
	let loss = head.mean_loss();
	assert!(loss.is_finite() && loss > 0.0);
	println!("Mean loss {loss:.6} nats");
	head.host_loss.save_safetensors_file(output_path("vocab_loss_f32.safetensors"))?;
	// Export X from the same launch as the loss, before the updates affect the next forward.
	let x = &state.backward.as_ref().unwrap().vocab_x;
	let snapshot = || -> Result<_> {
		let mut result = Vec::new();
		for (w, state) in params {
			result.push([w.copy_to_cpu()?, state.remainder.copy_to_cpu()?, state.momentum.copy_to_cpu()?]);
		}
		device.synchronize()?;
		Ok(result)
	};
	let before = snapshot()?;
	let old_sinks = [attn.sinks_k.copy_to_cpu()?, attn.sinks_v.copy_to_cpu()?];
	let old_temp = attn.temperature.copy_to_cpu()?;
	let old_master = attn_opt.sink_master.copy_to_cpu()?;
	let old_momentum = attn_opt.sink_momentum.copy_to_cpu()?;
	device.synchronize()?;
	// FP32 temperature changes can affect attention even when all INT8 codes stay fixed.
	let changed = initial_codes.iter().zip(&before).any(|(old, step)| codes(old) != codes(&step[0]))
		|| initial_sinks.iter().zip(&old_sinks).any(|(old, step)| codes(old) != codes(step))
		|| floats(&initial_temp) != floats(&old_temp);
	x.save_safetensors_file(output_path("vocab_x_i8.safetensors"))?;
	exec.launch()?;
	let next_loss = head.mean_loss();
	println!("Mean loss after the vocabulary, attention projections and FFN step {next_loss:.6} nats");
	assert!(next_loss.is_finite() && next_loss != loss);
	assert_eq!(codes(&output) != last_y, changed, "unexpected final FFN output on replay");
	drop(exec);
	let after = snapshot()?;
	let next_sinks = [attn.sinks_k.copy_to_cpu()?, attn.sinks_v.copy_to_cpu()?];
	let next_master = attn_opt.sink_master.copy_to_cpu()?;
	let next_momentum = attn_opt.sink_momentum.copy_to_cpu()?;
	device.synchronize()?;
	// Direct replay, dQ and dKV must all see the second launch's pre-update weights.
	attn.sinks_k.copy_from_cpu(&old_sinks[0])?;
	attn.sinks_v.copy_from_cpu(&old_sinks[1])?;
	attn.temperature.copy_from_cpu(&old_temp)?;

	// Both AttnRes steps write a query gradient and retire a history slot.
	let last = model.config.layers;
	let bwd = state.backward.unwrap();
	let dq = bwd.dq.select(last - 1)?.to_cpu()?;
	let dq_ffn = bwd.dq.select(last - 2)?.to_cpu()?;
	let dy = &bwd.attn_dy;
	let graph_dx = head.grad.copy_to_cpu()?;
	let attn_x = state.x.copy_to_cpu()?;
	let g = state.history_slots[last].select(0)?.to_cpu()?;
	let g_scale = state.rrms.select(last)?.select(0)?.to_cpu()?;
	let g_ffn = state.history_slots[last - 1].select(0)?.to_cpu()?;
	let g_ffn_scale = state.rrms.select(last - 1)?.select(0)?.to_cpu()?;
	device.synchronize()?;
	for q in [floats(&dq), floats(&dq_ffn)] {
		assert!(q.iter().all(|v| v.is_finite()) && q.iter().any(|&v| v != 0.0));
	}
	for grad in [dy, &graph_dx] {
		assert!(words(grad).iter().all(|&v| v & 0x7f80 != 0x7f80));
		assert!(words(grad).iter().any(|&v| v != 0));
	}
	assert!(codes(&attn_x) == codes(&bwd.attn_x), "attention X changed during replay");
	assert!(codes(&bwd.ffn_x) == codes(&bwd.ffn_forward_x), "FFN X changed during replay");
	for (row, scale) in [(&g, &g_scale), (&g_ffn, &g_ffn_scale)] {
		// SAFETY: Each scale is a synchronized FP32 scalar on the CPU.
		let scale = unsafe { *scale.device_ptr().as_ptr::<f32>() };
		assert!(scale.is_finite() && scale > 0.0);
		let sum_sq = codes(row).iter().map(|&v| decode_e4m3(v).powi(2)).sum::<f64>();
		assert!(((sum_sq / row.elems() as f64).sqrt() - 8.0).abs() < 0.1);
	}
	// Run the unfused reference on the same inputs as the second graph launch.
	// Only the fixture materializes FP32 weight gradients.
	use x17ai::device::cuda::gemm;
	let dim = model.config.model_dim;
	let weight_gradient = |kernel: &gemm::GemmKernel<gemm::WeightGradEpilogue>,
	                       a: &Tensor, b: &Tensor, weight: &Tensor| -> Result<Tensor> {
		let dw = Tensor::new_empty(weight.shape(), DType::F32, device.clone())?;
		kernel.launch(gemm::GemmArgs {
			a, b, c: &dw, extra: gemm::WeightGradExtraArgs { grad_scale: None },
		})?;
		let cpu = dw.to_cpu()?;
		device.synchronize()?;
		Ok(cpu)
	};
	let a = &state.attn_scratch.out;
	// Direct replay uses disjoint dA and G to verify the in-place graph.
	let da = Tensor::new_empty(a.shape(), DType::Bf16, device.clone())?;
	let replayed = a.copy_to_cpu()?;
	head.grad.copy_from_cpu(dy)?;
	let graph_g = bwd.attn_g.copy_to_cpu()?;
	let graph_dq = bwd.attn_dqg.copy_to_cpu()?;
	let graph_dkv = bwd.attn_dkv.copy_to_cpu()?;
	let graph_dt = bwd.attn_dt[last_pair].copy_to_cpu()?;
	let graph_dsinks = bwd.attn_dsinks.copy_to_cpu()?;
	kernels.attn.attention.launch(attn.attention_args(&state.attn_scratch, None))?;
	let forward = a.copy_to_cpu()?;
	// Reproduce dA using the codes from just before the second launch.
	let old_y = Tensor::new_empty(attn.y.shape(), DType::Int8, device.clone())?;
	old_y.copy_from_cpu(&before[0][0])?;
	let ref_da = super::create_attn_da_kernel(device.clone(), dim, &mut diag)?;
	ref_da.launch(gemm::GemmArgs {
		a: &head.grad, b: &old_y, c: &da, extra: gemm::NoExtraArgs::new(),
	})?;
	kernels.attn.attention.replay(
		attn.attention_args(&state.attn_scratch, None),
		AttnReplayArgs { da: &da, g: &bwd.attn_g, dqg: &bwd.attn_dqg },
	)?;
	let cache = state.cache.last().unwrap();
	let args = attn.attention_args(&state.attn_scratch, Some(&cache.saved_m));
	kernels.attn.attention.dq(args, bwd.attn_dq_args(last_pair))?;
	kernels.attn.attention.dkv(args, bwd.attn_dkv_args(cache, dim))?;
	let direct_dq = bwd.attn_dqg.copy_to_cpu()?;
	let direct_dkv = bwd.attn_dkv.copy_to_cpu()?;
	let direct_dt = bwd.attn_dt[last_pair].copy_to_cpu()?;
	let direct_temp = attn.temperature.copy_to_cpu()?;
	let direct_g = bwd.attn_g.copy_to_cpu()?;
	let direct_dsinks = bwd.attn_dsinks.copy_to_cpu()?;
	device.synchronize()?;
	assert!(codes(&replayed) == codes(&forward), "attention replay changed A");
	for (name, graph, direct) in [
		("G", &graph_g, &direct_g), ("dQG", &graph_dq, &direct_dq), ("dKV", &graph_dkv, &direct_dkv),
	] {
		assert_eq!(graph.dtype(), DType::Bf16);
		assert!(words(graph) == words(direct), "{name} differs between graph and direct launches");
		assert!(words(graph).iter().any(|&v| v != 0), "zero {name}");
		assert!(words(graph).iter().all(|&v| v & 0x7f80 != 0x7f80), "non-finite {name}");
	}
	assert_eq!(floats(&graph_dt), floats(&direct_dt));
	assert_eq!(floats(&direct_temp), floats(&old_temp), "standalone dQ changed temperature");
	assert!(floats(&graph_dt).iter().all(|x| x.is_finite()));
	assert!(floats(&graph_dt).iter().any(|&x| x != 0.0));
	assert_eq!(floats(&graph_dsinks), floats(&direct_dsinks));
	assert!(floats(&graph_dsinks).iter().all(|v| v.is_finite()));
	assert!(floats(&graph_dsinks).iter().any(|&v| v != 0.0));
	let ref_attn = super::create_attn_dw_y_kernel(device.clone(), dim, &mut diag)?;
	let attn_dw = weight_gradient(&ref_attn, &head.grad, a, &attn.y)?;

	// The graph keeps X live and replaces dY with dX. Reproduce the sum with the pre-update weights.
	let ref_q = super::create_input_dw_kernel(device.clone(), "attn_d_qg_weights", attn.qg.size(0), dim, &mut diag)?;
	let ref_kv = super::create_input_dw_kernel(device.clone(), "attn_d_kv_weights", attn.kv.size(0), dim, &mut diag)?;
	let dw_q = weight_gradient(&ref_q, &bwd.attn_dqg, &state.x, &attn.qg)?;
	let dw_kv = weight_gradient(&ref_kv, &bwd.attn_dkv, &state.x, &attn.kv)?;
	let old_q = Tensor::new_empty(attn.qg.shape(), DType::Int8, device.clone())?;
	let old_kv = Tensor::new_empty(attn.kv.shape(), DType::Int8, device.clone())?;
	old_q.copy_from_cpu(&before[3][0])?;
	old_kv.copy_from_cpu(&before[4][0])?;
	bwd.attn_input.dx_qg.launch(gemm::GemmArgs {
		a: &bwd.attn_dqg, b: &old_q, c: &head.grad, extra: gemm::NoExtraArgs::new(),
	})?;
	bwd.attn_input.dx_kv.launch(gemm::GemmArgs {
		a: &bwd.attn_dkv, b: &old_kv, c: &head.grad, extra: gemm::NoExtraArgs::new(),
	})?;
	let direct_dx = head.grad.copy_to_cpu()?;
	device.synchronize()?;
	assert!(words(&direct_dx) == words(&graph_dx), "Q + gate + KV dX differs between graph and direct launches");

	let dy = bwd.ffn_dy;
	let f = bwd.ffn_f;
	let x = bwd.ffn_x;
	head.grad.copy_from_cpu(&dy)?;
	state.ffn_scratch.f.copy_from_cpu(&f)?;
	state.attn_scratch.out.copy_from_cpu(&x)?;
	let dz = bwd.ffn_dz;
	bwd.ffn.factors_or_dz.copy_from_cpu(&dz)?;
	let ref_y = super::create_ffn_dw_y_kernel(device.clone(), dim, F_WIDTH, &mut diag)?;
	let ref_f = super::create_input_dw_kernel(device.clone(), "ffn_d_f_weights", 2*F_WIDTH, dim, &mut diag)?;
	let gradients = [
		attn_dw,
		weight_gradient(&ref_y, &head.grad, &state.ffn_scratch.f, &layer.y)?,
		weight_gradient(&ref_f, &bwd.ffn.factors_or_dz, &state.attn_scratch.out, &layer.f)?,
		dw_q, dw_kv,
	];

	let lion = super::LION;
	// Independently differentiate each sink's master RMSNorm and verify the Lion
	// update, including re-encoding K and both V scales for the next forward.
	let bf = |t: &Tensor, i: usize| f32::from_bits((words(t)[i] as u32) << 16);
	let learned = model.config.learned_heads();
	for row in 0..learned + N_HEADS {
		let base = row * HEAD_DIM;
		let slice = |t: &Tensor| floats(t)[base..base+HEAD_DIM].to_vec();
		let w = slice(&old_master);
		let d = slice(&graph_dsinks);
		let next = slice(&next_master);
		let rrms = |x: &[f32]| {
			(x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / HEAD_DIM as f64 + L2_NORM_EPS).sqrt().recip()
		};
		let r = rrms(&w);
		let proj = w.iter().zip(&d).map(|(&a, &b)| f64::from(a)*f64::from(b)).sum::<f64>()
			* r*r / HEAD_DIM as f64;
		let (table, offset, scale) = if row < learned {
			(0, base, K_I8_SCALE)
		} else {
			(1, base - learned*HEAD_DIM, if row < 2*learned { FIXED_I8_SCALE } else { ATTN_OUT_I8_SCALE })
		};
		let encode = scale * rrms(&next);
		for j in 0..HEAD_DIM {
			let grad = (r * (f64::from(d[j]) - proj*f64::from(w[j]))) as f32;
			let prev = bf(&old_momentum, base+j);
			let expected = lion.beta2 * prev + (1.0 - lion.beta2) * grad;
			let actual = bf(&next_momentum, base+j);
			let tol = 0.004 * expected.abs() + 1e-7 * (d[j].abs() + grad.abs()) + 1e-12;
			assert!((actual - expected).abs() <= tol, "sink momentum {row}/{j}: {actual} vs {expected}");
			let u = lion.beta1 * prev + (1.0 - lion.beta1) * grad;
			let sign = if u == 0.0 { 0.0 } else { u.signum() };
			let expected = w[j] - lion.lr * (sign + lion.decay*w[j]);
			assert!((next[j] - expected).abs() < 1e-6, "sink master {row}/{j}");
			let code = f64::from(next[j]) * encode;
			assert!((f64::from(codes(&next_sinks[table])[offset+j]) - code).abs() <= 0.50001,
				"sink quantization {row}/{j}");
		}
	}
	for ((old, new), dw) in before.iter().zip(&after).zip(&gradients) {
		let master = |w: &[Tensor; 3], i: usize| {
			i32::from(codes(&w[0])[i]) * 65536 + i32::from(words(&w[1])[i])
		};
		let momentum = |w: &[Tensor; 3], i: usize| f32::from_bits((words(&w[2])[i] as u32) << 16);
		for (i, &g) in floats(dw).iter().enumerate() {
			let prev = momentum(old, i);
			let expected = lion.beta2 * prev + (1.0 - lion.beta2) * g;
			let actual = momentum(new, i);
			assert!((actual - expected).abs() <= 0.004 * expected.abs() + 1e-12, "momentum at {i}");
			let u = lion.beta1 * prev + (1.0 - lion.beta1) * g;
			let sign = if u == 0.0 { 0.0 } else { u.signum() };
			let w = master(old, i);
			let delta = lion.lr * (sign * 524288.0 + lion.decay * w as f32);
			let next = (w - delta.round_ties_even() as i32).clamp(-127*65536, 127*65536);
			assert_eq!(master(new, i), next, "master at {i}");
		}
	}
	let scale_y = super::ffn_y_scale(F_WIDTH);
	let scale_f = 1.0 / (FIXED_I8_SCALE * (model.config.model_dim as f64).sqrt());
	for (grad, activation, dw, factor) in [
		(&dy, &f, &gradients[1], scale_y), (&dz, &x, &gradients[2], scale_f),
		(&graph_dq, &attn_x, &gradients[3], scale_f), (&graph_dkv, &attn_x, &gradients[4], scale_f),
	] {
		let mut error = 0.0;
		let mut norm = 0.0;
		let a_codes = codes(activation);
		let grad_words = words(grad);
		for i in 0..16 {
			let row = i * (grad.size(1) - 1) / 15;
			let col = (i * 13 % 16) * (activation.size(1) - 1) / 15;
			let expected = (0..grad.size(0)).map(|t| {
				let bits = (grad_words[t * grad.size(1) + row] as u32) << 16;
				let g = f64::from(f32::from_bits(bits));
				let a = a_codes[t * activation.size(1) + col];
				let v = if activation.dtype() == DType::E4m3 { decode_e4m3(a) } else { f64::from(a) };
				g * v
			}).sum::<f64>() * factor;
			let actual = f64::from(floats(dw)[row * dw.size(1) + col]);
			error += (expected - actual).powi(2);
			norm += expected.powi(2);
		}
		assert!((error / norm).sqrt() < 0.005);
	}
	Ok(())
}
