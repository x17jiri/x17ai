//! CPU-only helper for init_model.py. Build directly with rustc so initialization
//! doesn't need the CUDA launcher or any of its dependencies.
mod rng;

use std::io::{self, BufWriter, Read, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
	let count: usize = std::env::args().nth(1).ok_or("missing sample count")?.parse()?;
	let mut seed = [0; 48];
	io::stdin().read_exact(&mut seed)?;
	let mut generator = rng::Rng::new(&seed);
	let mut out = BufWriter::with_capacity(65536, io::stdout().lock());
	for _ in 0..count {
		let x = generator.get_normal_clamped() as f32;
		out.write_all(&x.to_ne_bytes())?;
	}
	out.flush()?;
	Ok(())
}
