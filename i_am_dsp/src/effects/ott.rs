//! The OTT DSP: a three-band upward/downward compressor in the spirit of
//! Xfer's OTT, ported from the LV2 reimplementation by Rui-727.
//!
//! The constants and the shape of the algorithm follow Rui-727/OTT, an MIT
//! licensed LV2 reimplementation of the Xfer design.
//!
//! One deliberate difference: the low band carries a 2nd-order allpass at the
//! high split. `LP4 + HP4` is that allpass, so without it the three bands do
//! not add back up to one; the reference implementation leaves it out, and the
//! sum stays within 0.02 dB of flat anyway because the low band has almost no
//! energy where the phase turns. The compensation is there for the sum to be
//! the allpass a crossover is allowed to be.

use std::sync::atomic::{AtomicI32, Ordering};

use super::biquad_design as design;

use crate::tools::smoother::time_coefficient;

/// The low/mid crossover.
const XO_LOW: f32 = 88.3;
/// The mid/high crossover.
const XO_HIGH: f32 = 2500.0;
/// Attack at time = 1.
const ATTACK_MS: f32 = 5.0;
/// Release at time = 1.
const RELEASE_MS: f32 = 50.0;
/// RMS detector window.
const RMS_MS: f32 = 2.5;
/// Soft knee width, in dB.
const KNEE_DB: f32 = 6.0;
/// Upward ratio.
const UP_RATIO: f32 = 4.0;
/// Downward ratio for the low and mid bands; the high band is a limiter.
const DOWN_RATIO_LM: f32 = 66.7;
/// Floor for the dB conversion.
const DB_FLOOR: f32 = 1e-10;
/// Denormals below this are flushed to zero.
const DENORMAL: f32 = 1e-20;
/// The most upward boost, in dB.
const GR_MIN: f32 = -24.0;
/// The most downward reduction, in dB.
const GR_MAX: f32 = 60.0;

/// The controls, in the form the core wants them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OttSettings {
	/// How much of the effect is mixed in, 0..1.
	pub depth: f32,
	/// The average time constant, as a fraction of the band attack/release.
	pub time: f32,
	/// The upward compression amount.
	pub upward: f32,
	/// The downward compression amount.
	pub downward: f32,
	/// Input gain in dB.
	pub input_gain: f32,
	/// Output gain in dB.
	pub output_gain: f32,
	/// Per-band downward thresholds in dB.
	pub band_threshold: [f32; 3],
	/// Per-band makeup gains in dB.
	pub band_gain: [f32; 3],
}

impl Default for OttSettings {
	fn default() -> Self {
		Self {
			depth: 1.0,
			time: 0.5,
			upward: 1.0,
			downward: 1.0,
			input_gain: 5.2,
			output_gain: 0.0,
			band_threshold: [-30.0; 3],
			band_gain: [10.3, 5.7, 10.3],
		}
	}
}

fn db_to_lin(db: f32) -> f32 {
	10.0_f32.powf(db / 20.0)
}

fn flush(value: f32) -> f32 {
	if value.abs() < DENORMAL { 0.0 } else { value }
}

fn clamp_gain(gain: f32) -> f32 {
	if !gain.is_finite() {
		return 0.0;
	}

	gain.clamp(1e-6, 100.0)
}

fn clamp_gr(gr: f32) -> f32 {
	if !gr.is_finite() {
		return 0.0;
	}

	gr.clamp(GR_MIN, GR_MAX)
}

#[derive(Clone, Copy, Default)]
struct Biquad {
	b0: f32,
	b1: f32,
	b2: f32,
	a1: f32,
	a2: f32,
}

impl Biquad {
	fn lowpass(frequency: f32, sample_rate: f32) -> Self {
		let w0 = design::w0(sample_rate, frequency);
		let alpha = w0.sin() * std::f32::consts::FRAC_1_SQRT_2;
		let ([b0, b1, b2], [a1, a2]) = design::low_pass(w0, alpha);

		Self { b0, b1, b2, a1, a2 }
	}

	fn highpass(frequency: f32, sample_rate: f32) -> Self {
		let w0 = design::w0(sample_rate, frequency);
		let alpha = w0.sin() * std::f32::consts::FRAC_1_SQRT_2;
		let ([b0, b1, b2], [a1, a2]) = design::high_pass(w0, alpha);

		Self { b0, b1, b2, a1, a2 }
	}

	/// The allpass that has this lowpass's poles: the numerator is the
	/// denominator reversed.
	///
	/// `LP4 + HP4` is that allpass, so a band that passes the low split has to
	/// carry it as well, or the three bands do not add back up.
	fn allpass(&self) -> Self {
		Self {
			b0: self.a2,
			b1: self.a1,
			b2: 1.0,
			a1: self.a1,
			a2: self.a2,
		}
	}
}

#[derive(Clone, Copy, Default)]
struct BiquadState {
	x1: f32,
	x2: f32,
	y1: f32,
	y2: f32,
}

impl BiquadState {
	fn process(&mut self, coef: Biquad, x: f32) -> f32 {
		let y = coef.b0 * x + coef.b1 * self.x1 + coef.b2 * self.x2
			- coef.a1 * self.y1
			- coef.a2 * self.y2;

		self.x2 = self.x1;
		self.x1 = x;
		self.y2 = self.y1;
		self.y1 = y;

		y
	}
}

struct Lr4 {
	coef: Biquad,
	first: BiquadState,
	second: BiquadState,
}

impl Lr4 {
	fn new(coef: Biquad) -> Self {
		Self {
			coef,
			first: BiquadState::default(),
			second: BiquadState::default(),
		}
	}

	fn process(&mut self, x: f32) -> f32 {
		let y = self.first.process(self.coef, x);
		self.second.process(self.coef, y)
	}

	fn reset(&mut self) {
		self.first = BiquadState::default();
		self.second = BiquadState::default();
	}
}

#[derive(Clone, Copy, Default)]
struct BandState {
	rms_down_sq: f32,
	rms_down_right_sq: f32,
	env_down_ac: f32,
	env_down_ra: f32,
	rms_up_sq: f32,
	rms_up_right_sq: f32,
	env_up_ac: f32,
	env_up_ra: f32,
}

fn gain_down(level_db: f32, threshold: f32, slope: f32, width: f32) -> f32 {
	let overshoot = level_db - threshold;
	let knee = width * 0.5;

	if overshoot <= -knee {
		return 0.0;
	}

	if overshoot < knee {
		let t = overshoot + knee;
		return 0.5 * slope * t * t / width;
	}

	slope * overshoot
}

fn gain_up(level_db: f32, threshold: f32, slope: f32, width: f32) -> f32 {
	let undershoot = threshold - level_db;

	// The knee starts at `-knee`, like the downward one: starting it at zero made
	// the gain jump by a quarter of `slope * knee` at the threshold.
	let knee = width * 0.5;

	if undershoot <= -knee {
		return 0.0;
	}

	if undershoot < knee {
		let t = undershoot + knee;
		return -0.5 * slope * t * t / width;
	}

	if undershoot > 30.0 {
		// Downward compression stops 30 dB below the threshold; falling back to
		// zero there was a step of `slope * 30`.
		return -slope * 30.0;
	}

	-slope * undershoot
}

fn ballistics(target: f32, state1: &mut f32, state2: &mut f32, attack: f32, release: f32) -> f32 {
	let released = release * *state2 + (1.0 - release) * target;
	*state2 = if target > released { target } else { released };
	*state1 = attack * *state1 + (1.0 - attack) * *state2;
	*state1
}

/// The three-band compressor core.
pub struct OttCore {
	sample_rate: f32,
	settings: OttSettings,
	lp_low: Lr4,
	hp_low: Lr4,
	lp_mid: Lr4,
	hp_high: Lr4,
	lp_low_right: Lr4,
	hp_low_right: Lr4,
	lp_mid_right: Lr4,
	hp_high_right: Lr4,
	/// The phase the high split adds, which the low band carries.
	low_allpass: Biquad,
	low_allpass_left: BiquadState,
	low_allpass_right: BiquadState,
	bands: [BandState; 3],
	alpha_attack: f32,
	alpha_release: f32,
	alpha_rms: f32,
	input_gain_lin: f32,
	output_gain_lin: f32,
	band_gain_lin: [f32; 3],
	slope_down: [f32; 3],
	slope_up: [f32; 3],
	meters: [f32; 3],
}

impl OttCore {
	/// A core for a sample rate, with the default settings.
	pub fn new(sample_rate: f32) -> Self {
		let settings = OttSettings::default();
		let mut core = Self {
			sample_rate,
			settings,
			lp_low: Lr4::new(Biquad::lowpass(XO_LOW, sample_rate)),
			hp_low: Lr4::new(Biquad::highpass(XO_LOW, sample_rate)),
			lp_mid: Lr4::new(Biquad::lowpass(XO_HIGH, sample_rate)),
			hp_high: Lr4::new(Biquad::highpass(XO_HIGH, sample_rate)),
			lp_low_right: Lr4::new(Biquad::lowpass(XO_LOW, sample_rate)),
			hp_low_right: Lr4::new(Biquad::highpass(XO_LOW, sample_rate)),
			lp_mid_right: Lr4::new(Biquad::lowpass(XO_HIGH, sample_rate)),
			hp_high_right: Lr4::new(Biquad::highpass(XO_HIGH, sample_rate)),
			low_allpass: Biquad::lowpass(XO_HIGH, sample_rate).allpass(),
			low_allpass_left: BiquadState::default(),
			low_allpass_right: BiquadState::default(),
			bands: [BandState::default(); 3],
			alpha_attack: 0.0,
			alpha_release: 0.0,
			alpha_rms: 0.0,
			input_gain_lin: 1.0,
			output_gain_lin: 1.0,
			band_gain_lin: [1.0; 3],
			slope_down: [0.0; 3],
			slope_up: [0.0; 3],
			meters: [0.0; 3],
		};

		core.set_settings(settings);
		core.reset();
		core
	}

	/// Applies new settings.
	pub fn set_settings(&mut self, settings: OttSettings) {
		self.settings = settings;

		let time = settings.time.clamp(0.0, 1.0);
		let time_scale = 0.1 + 1.9 * time;
		let tau_attack = ATTACK_MS * time_scale;
		let tau_release = RELEASE_MS * time_scale;
		let tau_rms = RMS_MS;
		let fs = self.sample_rate;

		self.alpha_attack = time_coefficient(tau_attack, fs);
		self.alpha_release = time_coefficient(tau_release, fs);
		self.alpha_rms = time_coefficient(tau_rms, fs);

		self.input_gain_lin = db_to_lin(settings.input_gain);
		self.output_gain_lin = db_to_lin(settings.output_gain);
		for band in 0..3 {
			self.band_gain_lin[band] = db_to_lin(settings.band_gain[band]);
		}

		let down = settings.downward.clamp(0.0, 1.0);
		let up = settings.upward.clamp(0.0, 1.0);
		let slope_down_lm = 1.0 - 1.0 / DOWN_RATIO_LM;
		let slope_up = 1.0 - 1.0 / UP_RATIO;

		self.slope_down = [slope_down_lm * down, slope_down_lm * down, down];
		self.slope_up = [slope_up * up; 3];
	}

	/// Clears the filters and puts the detectors at the threshold.
	pub fn reset(&mut self) {
		self.lp_low.reset();
		self.hp_low.reset();
		self.lp_mid.reset();
		self.hp_high.reset();
		self.lp_low_right.reset();
		self.hp_low_right.reset();
		self.lp_mid_right.reset();
		self.hp_high_right.reset();
		self.low_allpass_left = BiquadState::default();
		self.low_allpass_right = BiquadState::default();

		let threshold = db_to_lin(self.settings.band_threshold[0]);
		let threshold_sq = threshold * threshold;

		for band in &mut self.bands {
			*band = BandState::default();
			band.rms_down_sq = threshold_sq;
			band.rms_down_right_sq = threshold_sq;
			band.rms_up_sq = threshold_sq;
			band.rms_up_right_sq = threshold_sq;
		}

		self.meters = [0.0; 3];
	}

	/// Splits one sample into low, mid and high, input gain included.
	#[cfg(test)]
	pub fn crossover_split(&mut self, input: f32) -> [f32; 3] {
		let x = flush(input) * self.input_gain_lin;
		let low = self
			.low_allpass_left
			.process(self.low_allpass, self.lp_low.process(x));
		let mid_high = self.hp_low.process(x);
		let mid = self.lp_mid.process(mid_high);
		let high = self.hp_high.process(mid_high);

		[low, mid, high]
	}

	/// Processes one stereo frame.
	pub fn process(&mut self, left: f32, right: f32) -> (f32, f32) {
		let settings = self.settings;
		let depth = settings.depth.clamp(0.0, 1.0);

		if depth <= 0.0 {
			return (left, right);
		}

		let input_gain = self.input_gain_lin;
		let output_gain = self.output_gain_lin;
		let alpha_attack = self.alpha_attack;
		let alpha_release = self.alpha_release;
		let alpha_rms = self.alpha_rms;
		let slopes_down = self.slope_down;
		let slopes_up = self.slope_up;
		let gains = self.band_gain_lin;

		let x_left = flush(left) * input_gain;
		let x_right = flush(right) * input_gain;

		// The low band carries the high split's phase: `LP4 + HP4` is that
		// allpass, so only a low band that has it adds back up with the other two.
		let low_left = self
			.low_allpass_left
			.process(self.low_allpass, self.lp_low.process(x_left));
		let mid_high_left = self.hp_low.process(x_left);
		let mid_left = self.lp_mid.process(mid_high_left);
		let high_left = self.hp_high.process(mid_high_left);

		let low_right = self
			.low_allpass_right
			.process(self.low_allpass, self.lp_low_right.process(x_right));
		let mid_high_right = self.hp_low_right.process(x_right);
		let mid_right = self.lp_mid_right.process(mid_high_right);
		let high_right = self.hp_high_right.process(mid_high_right);

		let bands_left = [low_left, mid_left, high_left];
		let bands_right = [low_right, mid_right, high_right];

		// The dry path is the bands added back up, not the raw input: the
		// crossover shifts the phase of everything it splits, so a half wet mix of
		// the raw input and the bands cancelled at every band edge. With the gain
		// out this sum is the allpass the split is, so the mix has nothing to fight.
		let dry_left = bands_left.iter().sum::<f32>();
		let dry_right = bands_right.iter().sum::<f32>();

		let mut wet_left = 0.0;
		let mut wet_right = 0.0;

		for band in 0..3 {
			let mut band_left = bands_left[band];
			let mut band_right = bands_right[band];
			let state = &mut self.bands[band];
			let threshold = settings.band_threshold[band];

			// Downward, with the louder channel driving the linked detector.
			state.rms_down_sq =
				alpha_rms * state.rms_down_sq + (1.0 - alpha_rms) * (band_left * band_left);
			state.rms_down_right_sq =
				alpha_rms * state.rms_down_right_sq + (1.0 - alpha_rms) * (band_right * band_right);

			let level_left = state.rms_down_sq.sqrt();
			let level_right = state.rms_down_right_sq.sqrt();
			let level = level_left.max(level_right);
			let level_db = 20.0 * (level + DB_FLOOR).log10();
			let gr_raw = gain_down(level_db, threshold, slopes_down[band], KNEE_DB);
			let gr_down = ballistics(
				gr_raw,
				&mut state.env_down_ac,
				&mut state.env_down_ra,
				alpha_attack,
				alpha_release,
			);
			let gr_down = clamp_gr(gr_down);
			let gain = clamp_gain((-gr_down * std::f32::consts::LN_10 / 20.0).exp());
			band_left *= gain;
			band_right *= gain;

			// Upward, on the post-downward signal.
			state.rms_up_sq =
				alpha_rms * state.rms_up_sq + (1.0 - alpha_rms) * (band_left * band_left);
			state.rms_up_right_sq =
				alpha_rms * state.rms_up_right_sq + (1.0 - alpha_rms) * (band_right * band_right);

			let level_left = state.rms_up_sq.sqrt();
			let level_right = state.rms_up_right_sq.sqrt();
			let level = level_left.max(level_right);
			let level_db = 20.0 * (level + DB_FLOOR).log10();
			let gr_raw = gain_up(level_db, threshold, slopes_up[band], KNEE_DB);
			let gr_up = ballistics(
				gr_raw,
				&mut state.env_up_ac,
				&mut state.env_up_ra,
				alpha_attack,
				alpha_release,
			);
			let gr_up = clamp_gr(gr_up);
			let gain = clamp_gain((-gr_up * std::f32::consts::LN_10 / 20.0).exp());
			band_left *= gain;
			band_right *= gain;

			self.meters[band] = gr_down + gr_up;
			wet_left += band_left * gains[band];
			wet_right += band_right * gains[band];
		}

		wet_left *= output_gain;
		wet_right *= output_gain;

		let out_left = dry_left * (1.0 - depth) + wet_left * depth;
		let out_right = dry_right * (1.0 - depth) + wet_right * depth;

		(finish(out_left), finish(out_right))
	}

	/// The net gain in dB per band, for the meter.
	pub fn meters(&self) -> [f32; 3] {
		self.meters
	}
}

fn finish(value: f32) -> f32 {
	if value.is_finite() { flush(value) } else { 0.0 }
}

/// The three band meters the page reads.
pub struct OttMeters {
	bands: [AtomicI32; 3],
}

impl Default for OttMeters {
	fn default() -> Self {
		Self {
			bands: [AtomicI32::new(0), AtomicI32::new(0), AtomicI32::new(0)],
		}
	}
}

impl OttMeters {
	/// Stores the net gain in dB, in hundredths.
	pub fn set(&self, bands: [f32; 3]) {
		for (meter, value) in self.bands.iter().zip(bands) {
			meter.store(
				(value.clamp(GR_MIN, GR_MAX) * 100.0) as i32,
				Ordering::Relaxed,
			);
		}
	}

	/// The last stored values, in dB.
	pub fn get(&self) -> [f32; 3] {
		[
			self.bands[0].load(Ordering::Relaxed) as f32 / 100.0,
			self.bands[1].load(Ordering::Relaxed) as f32 / 100.0,
			self.bands[2].load(Ordering::Relaxed) as f32 / 100.0,
		]
	}
}

#[cfg(test)]
mod moved_tests {
	use super::*;

	/// A half wet mix has to be the same signal as the fully wet one when nothing
	/// is compressing: the dry path carries the crossover's phase, so the two do
	/// not cancel at the band edges.
	#[test]
	fn a_half_wet_mix_matches_the_wet_one() {
		let neutral = |depth: f32| OttSettings {
			depth,
			upward: 0.0,
			downward: 0.0,
			input_gain: 0.0,
			output_gain: 0.0,
			band_gain: [0.0; 3],
			..OttSettings::default()
		};
		let mut half = OttCore::new(48_000.0);
		half.set_settings(neutral(0.5));
		let mut full = OttCore::new(48_000.0);
		full.set_settings(neutral(1.0));

		for index in 0..4_800 {
			let phase = std::f32::consts::TAU * 1_000.0 * index as f32 / 48_000.0;
			let x = 0.5 * phase.sin();
			let (half_out, _) = half.process(x, x);
			let (full_out, _) = full.process(x, x);

			assert!(
				(half_out - full_out).abs() < 1e-5,
				"the half mix differs by {} at {index}",
				half_out - full_out
			);
		}
	}

	/// The expander's knee starts where its gain is still zero: started at zero
	/// instead, the curve jumped at the threshold and again 30 dB below it.
	#[test]
	fn the_upward_knee_is_continuous() {
		let (threshold, slope, width) = (-30.0_f32, 0.75_f32, 6.0_f32);
		let knee = width * 0.5;

		assert_eq!(gain_up(threshold + knee, threshold, slope, width), 0.0);

		// It runs into the straight part without a step.
		let inside = gain_up(threshold - knee + 0.001, threshold, slope, width);
		let straight = -slope * (knee - 0.001);

		assert!(
			(inside - straight).abs() < 0.01,
			"the knee ends at {inside}, the line at {straight}"
		);

		// The 30 dB limit holds its value instead of falling back to zero.
		let at = gain_up(threshold - 30.0 + 0.001, threshold, slope, width);
		let past = gain_up(threshold - 31.0, threshold, slope, width);

		assert!(
			(at - past).abs() < 0.01,
			"{at} against {past} past the limit"
		);
	}

	#[test]
	fn the_crossover_sums_flat() {
		let mut core = OttCore::new(44_100.0);
		core.set_settings(OttSettings {
			input_gain: 0.0,
			..Default::default()
		});

		let mut input_sq = 0.0_f64;
		let mut sum_sq = 0.0_f64;
		let mut state = 0xdead_beef_u32;

		for _ in 0..65_536 {
			state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
			let x = (state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
			let bands = core.crossover_split(x);
			let sum = bands[0] + bands[1] + bands[2];
			input_sq += (x as f64) * (x as f64);
			sum_sq += (sum as f64) * (sum as f64);
		}

		let ratio = (sum_sq / input_sq).sqrt();
		assert!(ratio > 0.99 && ratio < 1.01, "{ratio}");
	}

	/// The three bands add up to what the low split's two halves add up to,
	/// through the allpass the high split is. That is the compensation: without
	/// it the low band arrives without the phase the other two carry and the sum
	/// is not the one allpass.
	#[test]
	fn the_split_sums_to_the_allpass() {
		let mut core = OttCore::new(48_000.0);
		core.set_settings(OttSettings {
			input_gain: 0.0,
			..Default::default()
		});

		// The reference, built the other way round: LP4 + HP4 at the low split,
		// then the allpass the high split adds.
		let mut low = Lr4::new(Biquad::lowpass(XO_LOW, 48_000.0));
		let mut high = Lr4::new(Biquad::highpass(XO_LOW, 48_000.0));
		let allpass = Biquad::lowpass(XO_HIGH, 48_000.0).allpass();
		let mut allpass_state = BiquadState::default();

		for index in 0..2_048 {
			let impulse = if index == 0 { 1.0 } else { 0.0 };
			let bands = core.crossover_split(impulse);
			let sum = bands[0] + bands[1] + bands[2];
			let reference =
				allpass_state.process(allpass, low.process(impulse) + high.process(impulse));

			assert!(
				(sum - reference).abs() < 1e-5,
				"{index}: {sum} against {reference}"
			);
		}
	}
}
