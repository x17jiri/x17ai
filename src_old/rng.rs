//------------------------------------------------------------------------------
//
// Copyright 2025 Jiri Bobek. All rights reserved.
// License: GPL 3.0 or later. See LICENSE.txt for details.
//
//------------------------------------------------------------------------------

use crate::tensor::device::cpu::cpu_float_methods::FromToF64;

#[path = "../src/rng.rs"]
mod shared;
pub use shared::Rng;

impl Rng {
	pub fn randn<T: FromToF64>(&mut self, out: &mut [T]) {
		for v in out.iter_mut() {
			*v = T::from_f64(self.get_normal_clamped());
		}
	}
}

//--------------------------------------------------------------------------------------------------
