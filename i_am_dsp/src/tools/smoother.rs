//! Smoother for rapidly changing signals.

use i_am_dsp_derive::Parameters;

/// The one-pole coefficient that reaches about 63 % of a step in the given time.
///
/// A smoother multiplies by this and adds the rest of the new value; an envelope
/// charges toward its target with it. The time is whatever the caller passes: a
/// zero is an instant step (`exp(-inf)` is zero), and a floor is the caller's
/// policy, not this arithmetic's.
pub fn time_coefficient(milliseconds: f32, sample_rate: f32) -> f32 {
	// A negative time is not a time: it flips the exponent's sign and hands back a
	// coefficient above one, which grows instead of smoothing. A zero-length stage
	// is an instant step, and `-0.0` counts as zero.
	let samples = milliseconds.max(0.0) * 0.001 * sample_rate;

	if samples <= 0.0 {
		return 0.0;
	}

	if !samples.is_finite() {
		// An endless time never settles; inert is the safe reading of a nonsense one.
		return 1.0;
	}

	(-1.0 / samples).exp()
}

/// Double time constant smoother.
#[derive(Parameters)]
#[default_float_range(min = 0.0, max = 4000.0)]
#[default_int_range(min = 0, max = 2147483647)]
pub struct DoubleTimeConstant<const CHANNELS: usize = 2> {
	/// Attack time in milliseconds.
	#[unit(milliseconds)]
	pub attack_time: f32,
	/// Release time in milliseconds.
	#[unit(milliseconds)]
	pub release_time: f32,
	#[skip]
	sample_rate: usize,
	#[skip]
	value: [f32; CHANNELS],
}

impl<const CHANNELS: usize> DoubleTimeConstant<CHANNELS> {
	/// Create a new smoother with the given attack and release times in milliseconds,
	pub fn new(
		attack_time: f32,
		release_time: f32,
		default_value: f32,
		sample_rate: usize,
	) -> Self {
		Self {
			attack_time,
			release_time,
			value: [default_value; CHANNELS],
			sample_rate,
		}
	}

	/// Input a new value to the smoother
	///
	/// to get smoothed result, call [`Self::get_smoothed_result()`]
	pub fn input_value(&mut self, input_value: &[f32; CHANNELS]) {
		let sample_rate = self.sample_rate as f32;
		let attack_factor = 1.0 - time_coefficient(self.attack_time, sample_rate);
		let release_factor = 1.0 - time_coefficient(self.release_time, sample_rate);
		for (input_value, value) in input_value.iter().zip(self.value.iter_mut()) {
			if input_value < value {
				*value = attack_factor * input_value + (1.0 - attack_factor) * *value;
			} else {
				*value = (1.0 - release_factor) * *value + release_factor * input_value;
			}
		}
	}

	/// Get the smoothed result of the last input value.
	pub fn get_smoothed_result(&self) -> [f32; CHANNELS] {
		self.value
	}
}
#[cfg(test)]
mod tests {
	use super::*;

	/// A zero-length stage is an instant step, and a negative time is not a time:
	/// it used to flip the exponent and return a coefficient above one.
	#[test]
	fn a_time_below_zero_is_an_instant_step() {
		assert_eq!(time_coefficient(0.0, 48_000.0), 0.0);
		assert_eq!(time_coefficient(-0.0, 48_000.0), 0.0);
		assert_eq!(time_coefficient(-5.0, 48_000.0), 0.0);

		let settled = time_coefficient(10.0, 48_000.0);
		assert!((0.0..1.0).contains(&settled), "{settled}");
	}
}
