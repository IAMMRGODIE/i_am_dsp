//! The band vocoder's response across the band edges.

use std::sync::Arc;

use i_am_dsp::effects::vocoder::{VocoderEffect, VocoderMeters};
use i_am_dsp::prelude::Effect;

fn level_at(frequency: f32) -> f32 {
	let meters = Arc::new(VocoderMeters::default());
	let mut vocoder = VocoderEffect::<2>::new(48_000, meters);
	let mut context: Box<dyn i_am_dsp::ProcessContext> = Box::new(());
	let mut input = Vec::new();
	let mut output = Vec::new();

	for index in 0..24_000 {
		let phase = std::f32::consts::TAU * frequency * index as f32 / 48_000.0;
		let value = 0.5 * phase.sin();
		let mut frame = [value, value];

		vocoder.process(&mut frame, &[], &mut context);
		input.push(value);
		output.push(frame[0]);
	}

	let rms = |samples: &[f32]| {
		(samples.iter().map(|value| value * value).sum::<f32>() / samples.len() as f32).sqrt()
	};

	rms(&output[12_000..]) / rms(&input[12_000..]).max(1e-9)
}

#[test]
fn the_band_bank_is_flat_across_the_crossovers() {
	let mut worst = 1.0_f32;
	let mut best = f32::INFINITY;
	let mut worst_at = 0.0;

	for step in 0..48 {
		let frequency = 100.0 * 2.0_f32.powf(step as f32 * 6.5 / 48.0);
		let level = level_at(frequency);

		if level < best {
			best = level;
			worst_at = frequency;
		}
		worst = worst.max(level);
	}

	println!("band response: best {best} worst {worst} at {worst_at}");

	// Summed with one sign the bank dips to about 1/42 of its loudest point (the
	// adjacent bands meet 90° apart, so the crossover cancels); alternating the
	// sign brings that to about 1/5. The rest is the bandpass shape itself.
	assert!(
		worst / best < 10.0,
		"a crossover dips to {best} against {worst} at {worst_at}"
	);
}
