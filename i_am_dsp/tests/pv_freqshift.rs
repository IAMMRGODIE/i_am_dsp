//! A frequency shift moves every bin by the same number of hertz.

use i_am_dsp::effects::phase_vocoder::{FreqShift, PhaseVocoder};
use i_am_dsp::prelude::Effect;

/// The energy of `samples` at `frequency`, as a Goertzel sum.
fn energy_at(samples: &[f32], frequency: f32, rate: f32) -> f32 {
	let (mut real, mut imaginary) = (0.0f32, 0.0f32);

	for (index, sample) in samples.iter().enumerate() {
		let phase = std::f32::consts::TAU * frequency * index as f32 / rate;
		real += sample * phase.cos();
		imaginary += sample * phase.sin();
	}

	real * real + imaginary * imaginary
}

/// A 1 kHz tone shifted down 300 Hz comes out at 700 Hz: a bin's deviation from
/// its centre is kept for an additive move, not scaled by the frequency ratio
/// (which lands it a few hertz off and smears the lobe).
#[test]
fn a_frequency_shift_lands_on_the_sum() {
	let rate = 48_000.0;
	let mut vocoder: PhaseVocoder<FreqShift, 2> =
		PhaseVocoder::new(FreqShift { freq: -300.0 }, 2048, 48_000);
	let mut context: Box<dyn i_am_dsp::ProcessContext> = Box::new(());
	let mut output = Vec::new();

	for index in 0..96_000 {
		let phase = std::f32::consts::TAU * 1_000.0 * index as f32 / rate;
		let value = 0.5 * phase.sin();
		let mut frame = [value, value];

		vocoder.process(&mut frame, &[], &mut context);
		output.push(frame[0]);
	}

	let tail = &output[48_000..];
	let at_target = energy_at(tail, 700.0, rate);
	let below = energy_at(tail, 696.5, rate);
	let above = energy_at(tail, 703.5, rate);

	println!("700: {at_target}, 696.5: {below}, 703.5: {above}");
	assert!(
		at_target > 4.0 * below.max(above),
		"the shift did not land on 700 Hz: {at_target} against {below} and {above}"
	);
}
