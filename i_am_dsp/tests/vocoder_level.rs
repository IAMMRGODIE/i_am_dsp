//! The STFT vocoder's level through itself.

use i_am_dsp::effects::vocoder::StftVocoderEffect;
use i_am_dsp::prelude::Effect;

/// A sine in, the same sine as its own modulator: the output should come out at
/// about the input's level. It used to be 12 dB quiet, the overlap gain of the
/// four frames missing from the synthesis.
#[test]
fn a_self_vocoded_sine_keeps_its_level() {
	let mut vocoder = StftVocoderEffect::<2>::new(48_000);
	let mut context: Box<dyn i_am_dsp::ProcessContext> = Box::new(());
	let mut input = Vec::new();
	let mut output = Vec::new();

	for index in 0..48_000 {
		let phase = std::f32::consts::TAU * 440.0 * index as f32 / 48_000.0;
		let value = 0.5 * phase.sin();
		let mut frame = [value, value];

		vocoder.process(&mut frame, &[], &mut context);
		input.push(value);
		output.push(frame[0]);
	}

	let rms = |samples: &[f32]| {
		(samples.iter().map(|value| value * value).sum::<f32>() / samples.len() as f32).sqrt()
	};
	let ratio = rms(&output[24_000..]) / rms(&input[24_000..]);

	assert!(
		(0.7..=1.3).contains(&ratio),
		"a self-vocoded sine came out at {ratio}"
	);
}
