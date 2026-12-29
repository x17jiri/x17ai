//! Kernel argument shared by the vocabulary and matrix projection updates.

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Lion {
	pub lr: f32,
	pub beta1: f32,
	pub beta2: f32,
	pub decay: f32,
}

impl Lion {
	pub(super) fn valid(self) -> bool {
		self.lr.is_finite() && self.lr >= 0.0
			&& self.decay.is_finite() && self.decay >= 0.0
			&& (0.0..1.0).contains(&self.beta1)
			&& (0.0..1.0).contains(&self.beta2)
	}
}
