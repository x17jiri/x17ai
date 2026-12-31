//! Memorization check. One training sequence, one held-out sequence and no checkpoint writes.
use super::*;
use std::io::Write;

pub fn run(dir: &Path, train: &Path, validation: &Path, steps: usize, tokens: usize) -> Result<()> {
	if steps == 0 || tokens == 0 || tokens > 16384 || !tokens.is_multiple_of(64) {
		return Err("expected positive steps and a multiple of 64 tokens up to 16384".into());
	}
	if ![train, validation].iter().all(|p| p.extension().is_some_and(|ext| ext == "bin")) {
		return Err("overfit requires training and validation .bin files".into());
	}
	if train.canonicalize()? == validation.canonicalize()? {
		return Err("provide a separate validation sequence".into());
	}
	let device = CudaDevice::new(0)?;
	let pinned = PinnedCPUDevice::new(device.clone());
	let model = Model::load(dir, &device, true)?;
	let mut diag = Diagnostics::new();
	let input = StackInput::load_n(train, dir, &model.config, &device, true, &mut diag, tokens)?;
	let head = input.head().ok_or("training requires a vocabulary head")?;
	let train_ids = input.host().copy_to_cpu()?;
	let train_targets = head.host_targets.copy_to_cpu()?;
	let (val_ids, val_targets) = StackInput::read_ids(validation, &model.config, pinned.clone(), tokens, true)?;
	let val_targets = val_targets.ok_or("missing validation targets")?;
	let state = ForwardState::new(&device, &model.config, &input, &mut diag)?;
	let output = Tensor::new_empty(state.history_slots[0].shape(), DType::E4m3, pinned)?;
	let kernels = Kernels::new(&device, &model.config, &mut diag);
	print_diagnostics(&diag);
	let kernels = kernels?;
	let update = state.build_graph(&device, &model, &kernels, &input, &output, None)?;
	let evaluate = state.graph(&device, &model, &kernels, &input, &output, None, None)?;
	device.synchronize()?;

	let path = output_path(&format!("overfit_{tokens}_{steps}.csv"));
	std::fs::create_dir_all(path.parent().unwrap())?;
	let mut csv = std::fs::File::create(&path)?;
	println!("{} layers, {tokens} tokens, Lion lr {}, {}", model.config.layers, crate::LION.lr, path.display());
	let mut log = |line: String| -> Result<()> {
		println!("{line}");
		writeln!(csv, "{line}")?;
		Ok(())
	};
	log("updates,split,loss_nats,hits,tokens,accuracy,graph_ms".into())?;
	let mut measure = |n: usize, split: &str, graph: &CudaGraphExec<'_>| -> Result<()> {
		let start = Instant::now();
		graph.launch()?;
		let ms = start.elapsed().as_secs_f64() * 1000.0;
		let loss = head.mean_loss();
		if !loss.is_finite() {
			return Err(format!("non-finite {split} loss after {n} updates").into());
		}
		let hits = head.hits.copy_to_cpu()?;
		device.synchronize()?;
		// SAFETY: synchronized CPU copy of the u16 per-token hit flags.
		let flags = unsafe { std::slice::from_raw_parts(hits.device_ptr().as_ptr::<u16>(), tokens) };
		let correct = flags.iter().filter(|&&hit| hit == 1).count();
		let accuracy = correct as f64 / tokens as f64;
		log(format!("{n},{split},{loss:.8},{correct},{tokens},{accuracy:.8},{ms:.3}"))
	};
	// All launches synchronize. Replace the two pinned upload buffers together.
	// Loss and hits precede the update, so the final point needs a read-only launch.
	for n in 0..=steps {
		if n % 16 == 0 || n == steps {
			input.host().copy_from_cpu(&val_ids)?;
			head.host_targets.copy_from_cpu(&val_targets)?;
			measure(n, "validation", &evaluate)?;
			input.host().copy_from_cpu(&train_ids)?;
			head.host_targets.copy_from_cpu(&train_targets)?;
		}
		measure(n, "train", if n == steps { &evaluate } else { &update })?;
	}
	let temperatures = model.pairs.iter().map(|(attn, _)| attn.temperature.copy_to_cpu())
		.collect::<std::result::Result<Vec<_>, _>>()?;
	device.synchronize()?;
	let learned = model.config.learned_heads();
	let (mut min, mut max) = (f32::INFINITY, f32::NEG_INFINITY);
	for t in &temperatures {
		let (heads, unused) = floats(t).split_at(learned);
		if !heads.iter().all(|t| t.is_finite()) || unused.iter().any(|&t| t != 0.0) {
			return Err("invalid head temperature after training".into());
		}
		for &t in heads {
			min = min.min(t);
			max = max.max(t);
		}
	}
	println!("Final learned temperatures [{min:.6}, {max:.6}]");
	Ok(())
}
