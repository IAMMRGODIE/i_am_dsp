//! The oscillators' tests: the shapes and the warps they play.

use super::*;

/// Records the driver calls the boxed forwarding test checks.
struct Recorder {
	pitches: std::sync::Arc<std::sync::atomic::AtomicUsize>,
	syncs: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl Parameters for Recorder {
	fn get_parameters(&self) -> Vec<Parameter> {
		Vec::new()
	}

	fn set_parameter(&mut self, _: &str, _: SetValue) -> bool {
		false
	}
}

impl Oscillator<1> for Recorder {
	fn play_at(&self, _: f32, _: f32, phase: [f32; 1]) -> [f32; 1] {
		phase
	}

	fn set_pitch(&mut self, _: f32, _: usize) {
		self.pitches
			.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
	}

	fn sync(&mut self) {
		self.syncs
			.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
	}

	fn absolute_time(&self) -> bool {
		true
	}
}

/// A time past the last point lands on a zero-length segment when the curve
/// ends at 1.0; the sampler must not divide by it, because a NaN here is a
/// NaN in the modulation.
#[test]
fn sampling_the_end_of_a_curve_is_finite() {
	let mut lfo = EditableLfo::new();
	lfo.add_point(0.0, 0.0, 0.0);
	lfo.add_point(1.0, 1.0, 0.0);

	for time in [0.0, 0.5, 0.999_999, 1.0, 1.5] {
		let value = lfo.sample(time, 0);
		assert!(value.is_finite(), "t = {time} gave {value}");
	}
}

/// A curve that ends before 1.0 ramps to zero, which is what the sampler's
/// fallback segment is for. Only a one-shot reaches past the end; a looping
/// LFO wraps back to the start.
#[test]
fn a_curve_that_ends_early_falls_to_zero() {
	let mut lfo = EditableLfo::new();
	lfo.one_shot = true;
	lfo.add_point(0.0, 1.0, 0.0);
	lfo.add_point(0.5, 1.0, 0.0);

	assert!(lfo.sample(0.75, 0) > 0.4 && lfo.sample(0.75, 0) < 0.6);
	assert!(lfo.sample(1.0, 0).abs() < 1e-6);
}

/// A negative phase must wrap, not saturate: `%` on a negative float stays
/// negative, and the table reader turns that into garbage.
#[test]
fn a_negative_phase_does_not_fall_to_zero() {
	use crate::generators::wavetable::{Oscillator, TableOsc};

	let osc = TableOsc(vec![1.0f32; 8]);
	let output = Oscillator::<1>::play_at(&osc, 440.0, 0.0, [-0.25]);

	assert!((output[0] - 1.0).abs() < 1e-3, "{output:?}");
}

/// The index is a phase offset in cycles, so a quarter cycle lands on the
/// ramp quarter way up.
#[test]
fn the_pm_index_moves_the_carrier_phase() {
	use crate::generators::wavetable::Oscillator;

	let ramp: Vec<f32> = (0..1_024).map(|index| index as f32 / 1_023.0).collect();
	let mut pm = PmOsc::new(ramp, vec![1.0f32; 4]);
	let plain = Oscillator::<1>::play_at(&pm, 440.0, 0.0, [0.0])[0];

	pm.index = 0.25;

	let shifted = Oscillator::<1>::play_at(&pm, 440.0, 0.0, [0.0])[0];

	assert!(plain.abs() < 1e-3, "the carrier starts at zero: {plain}");
	assert!(
		(shifted - 0.25).abs() < 1e-2,
		"a quarter cycle offset should land on 0.25: {shifted}"
	);
}

/// AM at depth 1 with a full modulator doubles the carrier; at depth 0 it is
/// the carrier itself.
#[test]
fn am_scales_the_carrier_with_the_modulator() {
	use crate::generators::wavetable::Oscillator;

	let mut am = AmOsc::new(vec![0.5f32; 4], vec![1.0f32; 4]);
	let plain = Oscillator::<1>::play_at(&am, 440.0, 0.0, [0.0])[0];

	am.depth = 1.0;

	let modulated = Oscillator::<1>::play_at(&am, 440.0, 0.0, [0.0])[0];

	assert!((plain - 0.5).abs() < 1e-3, "{plain}");
	assert!((modulated - 1.0).abs() < 1e-3, "{modulated}");
}

/// The decimator's kernel sums to one, so the fundamental passes unchanged.
#[test]
fn the_oversampler_passes_the_fundamental() {
	use crate::generators::wavetable::{BendWarp, Oscillator, SineWave};

	let mut osc = WarpOsc::new(SineWave, BendWarp::new());
	Oscillator::<1>::set_pitch(&mut osc, 440.0, 48_000);

	let value = Oscillator::<1>::play_at(&osc, 440.0, 0.0, [0.25])[0];

	assert!((value - 1.0).abs() < 2e-2, "{value}");
}

/// A hard warp still has to stay inside the table's range.
#[test]
fn a_hard_warp_stays_bounded() {
	use crate::generators::wavetable::{Oscillator, QuantizeWarp, SineWave};

	let mut warp = QuantizeWarp::new();
	warp.steps = 8.0;

	let mut osc = WarpOsc::new(SineWave, warp);
	Oscillator::<1>::set_pitch(&mut osc, 1_000.0, 48_000);

	for index in 0..512 {
		let time = index as f32 / 48_000.0;
		let value = Oscillator::<1>::play_at(&osc, 1_000.0, time, [0.0])[0];

		assert!(value.is_finite() && value.abs() <= 1.01, "{time}: {value}");
	}
}

/// The FM integral closes at the end of the cycle, so the phase does not
/// jump when the modulator wraps.
#[test]
fn the_fm_integral_closes_at_the_end_of_the_cycle() {
	use crate::generators::wavetable::SineWave;

	let fm = FmOsc::new(SineWave, SineWave);

	assert!(
		fm.integral.at(0.9999).abs() < 1e-2,
		"{}",
		fm.integral.at(0.9999)
	);
}

/// At zero depth the carrier plays untouched.
#[test]
fn fm_at_zero_depth_is_the_carrier() {
	use crate::generators::wavetable::{Oscillator, SineWave, TableOsc};

	let fm = FmOsc::new(SineWave, SineWave);
	let carrier = TableOsc(SineWave);

	for index in 0..32 {
		let phase = [index as f32 / 32.0];

		assert_eq!(
			Oscillator::<1>::play_at(&fm, 440.0, 0.0, phase),
			Oscillator::<1>::play_at(&carrier, 440.0, 0.0, phase)
		);
	}
}

/// The phase moves by the depth times the integral of the modulator.
#[test]
fn fm_shifts_the_phase_by_the_integral() {
	use crate::generators::wavetable::{Oscillator, SineWave};

	let mut fm = FmOsc::new(SineWave, SineWave);
	fm.depth = 1.0;
	fm.ratio = 1.0;

	// The integral of a unit sine at a half cycle is 1/pi cycles, so the
	// carrier reads at 0.5 + 1/pi and a sine carrier gives sin(pi + 2).
	let value = Oscillator::<1>::play_at(&fm, 440.0, 0.0, [0.5])[0];
	let expected = (std::f32::consts::PI + 2.0).sin();

	assert!(
		(value - expected).abs() < 1e-3,
		"{value} against {expected}"
	);
}

/// FM is periodic with the note: a whole carrier cycle later is the same
/// sample, because the integral returns to zero.
#[test]
fn fm_is_periodic_with_the_note() {
	use crate::generators::wavetable::{Oscillator, SineWave};

	let mut fm = FmOsc::new(SineWave, SineWave);
	fm.depth = 2.0;
	fm.ratio = 1.0;

	let start = Oscillator::<1>::play_at(&fm, 480.0, 0.0, [0.0])[0];
	let later = Oscillator::<1>::play_at(&fm, 480.0, 1.0 / 480.0, [0.0])[0];

	assert!((start - later).abs() < 1e-4, "{start} against {later}");
}

/// A modulator with its own controls has to reach the integral: the shape is
/// checked every few samples and rebuilt when it moved.
#[test]
fn a_modulator_change_rebuilds_the_integral() {
	use crate::generators::wavetable::{Oscillator, SineWave};

	let sine: Vec<f32> = (0..1_024)
		.map(|index| (std::f32::consts::TAU * index as f32 / 1_024.0).sin())
		.collect();
	let mut fm = FmOsc::new(SineWave, sine);
	fm.depth = 1.0;
	fm.ratio = 1.0;

	let before = Oscillator::<1>::play_at(&fm, 440.0, 0.0, [0.5])[0];

	fm.modulator.0 = (0..1_024)
		.map(|index| -(std::f32::consts::TAU * index as f32 / 1_024.0).sin())
		.collect();

	for _ in 0..FM_RECHECK {
		Oscillator::<1>::sync(&mut fm);
	}

	let after = Oscillator::<1>::play_at(&fm, 440.0, 0.0, [0.5])[0];

	assert!(
		(after - before).abs() > 0.5,
		"{before} did not become {after}"
	);
}

/// A boxed oscillator forwards the driver calls to the oscillator inside:
/// losing `set_pitch` would silently remove the band limiting.
#[test]
fn a_boxed_oscillator_forwards_the_driver_calls() {
	use std::sync::Arc;
	use std::sync::atomic::{AtomicUsize, Ordering};

	let pitches = Arc::new(AtomicUsize::new(0));
	let syncs = Arc::new(AtomicUsize::new(0));
	let mut boxed: Box<dyn Oscillator<1> + Send + Sync> = Box::new(Recorder {
		pitches: pitches.clone(),
		syncs: syncs.clone(),
	});

	Oscillator::<1>::set_pitch(&mut boxed, 440.0, 48_000);
	Oscillator::<1>::sync(&mut boxed);

	assert_eq!(pitches.load(Ordering::Relaxed), 1);
	assert_eq!(syncs.load(Ordering::Relaxed), 1);
	assert!(Oscillator::<1>::absolute_time(&boxed));
}

/// A boxed table reads exactly like the table it holds.
#[test]
fn a_boxed_table_reads_the_same() {
	use crate::generators::wavetable::TableOsc;

	let boxed: Box<dyn Oscillator<1> + Send + Sync> = Box::new(TableOsc(vec![1.0f32; 8]));

	assert_eq!(Oscillator::<1>::play_at(&boxed, 440.0, 0.0, [0.25]), [1.0]);
}

/// The warp moves where the carrier reads, without changing its shape.
#[test]
fn the_warp_moves_the_read_position() {
	use crate::generators::wavetable::{BendWarp, Oscillator};

	let ramp: Vec<f32> = (0..1_024).map(|index| index as f32 / 1_023.0).collect();
	let mut osc = WarpOsc::new(ramp, BendWarp::new());
	let plain = Oscillator::<1>::play_at(&osc, 440.0, 0.0, [0.5])[0];

	osc.warper.power = 2.0;

	let warped = Oscillator::<1>::play_at(&osc, 440.0, 0.0, [0.5])[0];

	assert!((plain - 0.5).abs() < 1e-2, "{plain}");
	assert!((warped - 0.25).abs() < 1e-2, "{warped}");
}

/// Ring modulation at full depth is the product of the two waves.
#[test]
fn ring_at_full_depth_multiplies_the_two_waves() {
	use crate::generators::wavetable::Oscillator;

	let mut rm = RmOsc::new(vec![0.5f32; 4], vec![0.5f32; 4]);
	let plain = Oscillator::<1>::play_at(&rm, 440.0, 0.0, [0.0])[0];

	rm.depth = 1.0;

	let modulated = Oscillator::<1>::play_at(&rm, 440.0, 0.0, [0.0])[0];

	assert!((plain - 0.5).abs() < 1e-3, "{plain}");
	assert!((modulated - 0.25).abs() < 1e-3, "{modulated}");
}
