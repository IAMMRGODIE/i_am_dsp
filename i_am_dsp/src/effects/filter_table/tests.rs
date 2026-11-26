//! The filter table's tests: the curve it draws and the sound it makes.

use super::*;
use crate::{ProcessContext, ProcessInfos};

struct TestContext(ProcessInfos);

impl ProcessContext for TestContext {
	fn infos(&self) -> &ProcessInfos {
		&self.0
	}
	fn next_event(&mut self) -> Option<crate::NoteEvent> {
		None
	}
	fn send_event(&mut self, _: crate::NoteEvent) {}
	fn events(&self) -> &[crate::NoteEvent] {
		&[]
	}
	fn clear_events(&mut self) {}
}

#[test]
fn a_silent_kernel_passes_the_dry_signal_at_zero_mix() {
	let frame = FilterFrame::new();
	let mut effect = FilterTableEffect::with_frame(48_000, frame);
	effect.mix = 0.0;
	let mut context: Box<dyn ProcessContext> = Box::new(TestContext(ProcessInfos {
		sample_rate: 48_000,
		..ProcessInfos::default()
	}));
	let mut frame = [0.25f32, -0.5f32];

	effect.process(&mut frame, &[], &mut context);

	assert!((frame[0] - 0.25).abs() < 1e-5);
	assert!((frame[1] + 0.5).abs() < 1e-5);
}

#[test]
fn the_kernel_is_finite_and_changes_with_cutoff() {
	let frame = FilterFrame::new();
	let mut effect = FilterTableEffect::with_frame(48_000, frame);
	effect.cutoff = 200.0;
	effect.rebuild();
	let low = effect.kernel;
	effect.cutoff = 8000.0;
	effect.rebuild();
	let high = effect.kernel;
	assert!(low.iter().all(|value| value.is_finite()));
	assert!(high.iter().all(|value| value.is_finite()));
	assert_ne!(low, high);
}

#[test]
fn a_frame_edit_moves_the_kernel() {
	let frame = FilterFrame::new();
	let mut effect = FilterTableEffect::with_frame(48_000, frame.clone());
	let before = effect.kernel;
	frame.set_points(vec![
		FilterPoint {
			time: 0.0,
			value: 0.0,
			bend: 0.0,
		},
		FilterPoint {
			time: 0.5,
			value: 1.0,
			bend: 0.0,
		},
		FilterPoint {
			time: 1.0,
			value: 0.0,
			bend: 0.0,
		},
	]);
	effect.rebuild();
	assert_ne!(before, effect.kernel);
}

#[test]
fn linear_phase_centres_the_kernel_and_reports_its_latency() {
	let frame = FilterFrame::new();
	let mut effect = FilterTableEffect::with_frame(48_000, frame);
	effect.phase = 1;
	effect.rebuild();

	assert_eq!(effect.delay(), TAPS / 2);
	assert!(effect.kernel.iter().all(|value| value.is_finite()));

	for offset in 1..TAPS / 2 {
		let left = effect.kernel[(TAPS / 2 + offset) % TAPS];
		let right = effect.kernel[(TAPS / 2 - offset + TAPS) % TAPS];
		assert!(
			(left - right).abs() < 1e-3,
			"offset {offset}: {left} vs {right}"
		);
	}
}

#[test]
fn minimum_phase_is_causal() {
	let frame = FilterFrame::new();
	let mut effect = FilterTableEffect::with_frame(48_000, frame);
	effect.phase = 2;
	effect.rebuild();

	assert_eq!(effect.delay(), 0);
	let front: f32 = effect.kernel[..TAPS / 2]
		.iter()
		.map(|value| value * value)
		.sum();
	let back: f32 = effect.kernel[TAPS / 2..]
		.iter()
		.map(|value| value * value)
		.sum();
	assert!(
		front > back,
		"energy is not front-loaded: {front} vs {back}"
	);
}

#[test]
fn a_one_sample_kernel_delays_by_one() {
	let frame = FilterFrame::new();
	let mut effect = FilterTableEffect::with_frame(48_000, frame);
	effect.mix = 1.0;
	effect.blend = 1.0;
	effect.kernel = [0.0; TAPS];
	effect.kernel[1] = 1.0;
	effect.kernel_rev = [0.0; TAPS];
	effect.kernel_rev[TAPS - 2] = 1.0;
	effect.previous = effect.kernel;
	effect.previous_rev = effect.kernel_rev;
	effect.next = effect.kernel;
	effect.next_rev = effect.kernel_rev;
	effect.seen_generation = effect.frame.generation();
	effect.seen_cutoff = effect.cutoff;
	effect.seen_resonance = effect.resonance;
	effect.seen_phase = effect.phase;
	let mut context: Box<dyn ProcessContext> = Box::new(TestContext(ProcessInfos {
		sample_rate: 48_000,
		..ProcessInfos::default()
	}));
	let mut first = [1.0f32, 1.0f32];
	let mut second = [0.0f32; 2];

	effect.process(&mut first, &[], &mut context);
	effect.process(&mut second, &[], &mut context);

	assert!((second[0] - 1.0).abs() < 1e-5, "{second:?}");
	assert!((second[1] - 1.0).abs() < 1e-5, "{second:?}");
}

#[test]
fn morph_moves_between_pages() {
	let frame = FilterFrame::new();
	frame.set_pages(vec![
		vec![
			FilterPoint {
				time: 0.0,
				value: 0.0,
				bend: 0.0,
			},
			FilterPoint {
				time: 1.0,
				value: 1.0,
				bend: 0.0,
			},
		],
		vec![
			FilterPoint {
				time: 0.0,
				value: 1.0,
				bend: 0.0,
			},
			FilterPoint {
				time: 1.0,
				value: 0.0,
				bend: 0.0,
			},
		],
	]);
	let mut effect = FilterTableEffect::with_frame(48_000, frame);
	effect.morph = 0.0;
	effect.rebuild();
	let first = effect.kernel;
	effect.morph = 1.0;
	effect.rebuild();
	let second = effect.kernel;

	assert_ne!(first, second);
}

#[test]
fn a_low_cutoff_runs_the_decimated_path() {
	let frame = FilterFrame::new();
	let mut effect = FilterTableEffect::with_frame(48_000, frame);
	effect.cutoff = 60.0;
	effect.phase = 1;
	effect.rebuild();
	assert_eq!(effect.factor(), 8);
	assert_eq!(effect.delay(), TAPS / 2 * 8);
	let mut context: Box<dyn ProcessContext> = Box::new(TestContext(ProcessInfos {
		sample_rate: 48_000,
		..ProcessInfos::default()
	}));

	for index in 0..10_000 {
		let mut sample = [(index as f32 * 0.01).sin(), 0.0];
		effect.process(&mut sample, &[], &mut context);
		assert!(sample[0].is_finite());
	}
}

#[test]
fn the_kernel_has_unit_energy() {
	let frame = FilterFrame::new();
	let effect = FilterTableEffect::with_frame(48_000, frame);
	let energy = effect.kernel.iter().map(|value| value * value).sum::<f32>();
	assert!((energy - 1.0).abs() < 1e-3, "energy {energy}");
}

/// A response kernel for a 1 kHz sidechain at the given controls.
fn sidechain_response(cutoff: f32, resonance: f32) -> [f32; TAPS] {
	let mut effect = FilterTableEffect::with_frame(48_000, FilterFrame::new());
	effect.mode = 1;
	effect.cutoff = cutoff;
	effect.resonance = resonance;
	let mut context: Box<dyn ProcessContext> = Box::new(());

	for index in 0..TAPS {
		let phase = std::f32::consts::TAU * 1_000.0 * index as f32 / 48_000.0;
		let sidechain = [phase.sin() * 0.5; 2];
		let zero = [0.0f32; 2];
		let other: [&[f32; 2]; 2] = [&zero, &sidechain];
		let mut samples = [0.0f32; 2];

		effect.process(&mut samples, &other, &mut context);
	}

	effect.kernel
}

/// The strongest bin of a kernel, in Hz.
fn peak_frequency(kernel: &[f32; TAPS]) -> f32 {
	let mut buffer: Vec<Complex<f32>> = kernel
		.iter()
		.map(|sample| Complex::new(*sample, 0.0))
		.collect();
	FftPlanner::<f32>::new()
		.plan_fft_forward(TAPS)
		.process(&mut buffer);

	let mut best = 1;
	let mut best_value = 0.0;

	for (bin, value) in buffer.iter().enumerate().take(TAPS / 2).skip(1) {
		if value.norm() > best_value {
			best_value = value.norm();
			best = bin;
		}
	}

	best as f32 * 48_000.0 / TAPS as f32
}

/// The cutoff scales the sidechain's spectrum: 500 Hz moves the peak an
/// octave down, 2 kHz an octave up.
#[test]
fn the_cutoff_scales_the_sidechain_spectrum() {
	let neutral = peak_frequency(&sidechain_response(1_000.0, 0.0));
	let low = peak_frequency(&sidechain_response(500.0, 0.0));
	let high = peak_frequency(&sidechain_response(2_000.0, 0.0));

	assert!(
		(neutral - 1_000.0).abs() < 60.0,
		"neutral peaked at {neutral}"
	);
	assert!((low - 500.0).abs() < 60.0, "500 Hz cutoff peaked at {low}");
	assert!(
		(high - 2_000.0).abs() < 60.0,
		"2 kHz cutoff peaked at {high}"
	);
}

/// The resonance comb still shapes the response, as it does on the table.
#[test]
fn the_resonance_changes_the_response() {
	let flat = sidechain_response(1_000.0, 0.0);
	let emphasised = sidechain_response(1_000.0, 0.8);
	let difference = flat
		.iter()
		.zip(emphasised.iter())
		.map(|(left, right)| (left - right) * (left - right))
		.sum::<f32>()
		.sqrt();

	assert!(difference > 0.05, "the comb changed nothing: {difference}");
}

/// The sidechain's spectrum becomes the kernel's magnitude response.
#[test]
fn the_sidechain_shapes_the_kernel() {
	let frame = FilterFrame::new();
	let mut effect = FilterTableEffect::with_frame(48_000, frame);
	effect.mode = 1;
	let mut context: Box<dyn ProcessContext> = Box::new(());

	for index in 0..8_192 {
		let phase = std::f32::consts::TAU * 1_000.0 * index as f32 / 48_000.0;
		let sidechain = [phase.sin() * 0.5; 2];
		let other: [&[f32; 2]; 1] = [&sidechain];
		let mut samples = [0.0f32; 2];

		effect.process(&mut samples, &other, &mut context);
	}

	let magnitude = |frequency: f32| {
		let bin = (frequency * TAPS as f32 / 48_000.0).round() as usize;
		let mut buffer: Vec<Complex<f32>> = effect
			.kernel
			.iter()
			.map(|sample| Complex::new(*sample, 0.0))
			.collect();

		FftPlanner::<f32>::new()
			.plan_fft_forward(TAPS)
			.process(&mut buffer);

		buffer[bin].norm()
	};

	assert!(
		magnitude(1_000.0) > magnitude(4_000.0) * 4.0,
		"1 kHz {}, 4 kHz {}",
		magnitude(1_000.0),
		magnitude(4_000.0)
	);
}

/// The sidechain kernel is minimum phase, so it reports no latency even when
/// the table's phase choice says linear.
#[test]
fn the_sidechain_mode_reports_no_latency() {
	let mut effect = FilterTableEffect::with_frame(48_000, FilterFrame::new());
	effect.phase = 1;
	effect.mode = 1;

	assert_eq!(effect.delay(), 0);
}

/// A paused sidechain keeps the kernel it had: fading to silence every time
/// the sidechain rests would pump the mix.
#[test]
fn a_silent_sidechain_keeps_the_kernel() {
	let frame = FilterFrame::new();
	let mut effect = FilterTableEffect::with_frame(48_000, frame);
	effect.mode = 1;
	let mut context: Box<dyn ProcessContext> = Box::new(());

	for index in 0..4_096 {
		let phase = std::f32::consts::TAU * 500.0 * index as f32 / 48_000.0;
		let sidechain = [phase.sin() * 0.5; 2];
		let other: [&[f32; 2]; 1] = [&sidechain];
		let mut samples = [0.0f32; 2];

		effect.process(&mut samples, &other, &mut context);
	}

	let before = effect.kernel;

	for _ in 0..4_096 {
		let sidechain = [0.0f32; 2];
		let other: [&[f32; 2]; 1] = [&sidechain];
		let mut samples = [0.0f32; 2];

		effect.process(&mut samples, &other, &mut context);
	}

	assert_eq!(before, effect.kernel);
}

/// In kernel mode the sidechain's own waveform is the impulse response.
#[test]
fn the_sidechain_kernel_is_the_input_window() {
	let frame = FilterFrame::new();
	let mut effect = FilterTableEffect::with_frame(48_000, frame);
	effect.mode = 2;
	let mut context: Box<dyn ProcessContext> = Box::new(());

	for index in 0..TAPS {
		let phase = std::f32::consts::TAU * 1_000.0 * index as f32 / 48_000.0;
		let sidechain = [phase.sin() * 0.5; 2];
		let zero = [0.0f32; 2];
		let other: [&[f32; 2]; 2] = [&zero, &sidechain];
		let mut samples = [0.0f32; 2];

		effect.process(&mut samples, &other, &mut context);
	}

	// The window the sidechain filled, hann weighted and normalised.
	let mut expected = [0.0f32; TAPS];
	for (index, value) in expected.iter_mut().enumerate() {
		let phase = std::f32::consts::TAU * 1_000.0 * index as f32 / 48_000.0;
		let window = 0.5 - 0.5 * (std::f32::consts::TAU * index as f32 / TAPS as f32).cos();
		*value = phase.sin() * 0.5 * window;
	}
	normalize(&mut expected);

	for (index, value) in effect.kernel.iter().enumerate() {
		assert!(
			(value - expected[index]).abs() < 1e-5,
			"sample {index}: {value} against {}",
			expected[index]
		);
	}
}

/// The two sidechain modes have to sound different: one keeps the phase, the
/// other drops it.
#[test]
fn the_two_sidechain_modes_build_different_kernels() {
	fn kernel(mode: i32) -> [f32; TAPS] {
		let mut effect = FilterTableEffect::with_frame(48_000, FilterFrame::new());
		effect.mode = mode;
		let mut context: Box<dyn ProcessContext> = Box::new(());

		for index in 0..TAPS {
			let phase = std::f32::consts::TAU * 1_000.0 * index as f32 / 48_000.0;
			let sidechain = [phase.sin() * 0.5; 2];
			let zero = [0.0f32; 2];
			let other: [&[f32; 2]; 2] = [&zero, &sidechain];
			let mut samples = [0.0f32; 2];

			effect.process(&mut samples, &other, &mut context);
		}

		effect.kernel
	}

	let response = kernel(1);
	let direct = kernel(2);
	let difference = response
		.iter()
		.zip(direct.iter())
		.map(|(left, right)| (left - right) * (left - right))
		.sum::<f32>()
		.sqrt();

	assert!(difference > 0.1, "the kernels are too close: {difference}");
}

/// Switching into the sidechain keeps the signal finite, table kernel and all.
#[test]
fn switching_to_the_sidechain_stays_finite() {
	let frame = FilterFrame::new();
	let mut effect = FilterTableEffect::with_frame(48_000, frame);
	let mut context: Box<dyn ProcessContext> = Box::new(());

	for index in 0..2_048 {
		let phase = std::f32::consts::TAU * 220.0 * index as f32 / 48_000.0;
		let mut samples = [phase.sin() * 0.3; 2];

		effect.process(&mut samples, &[], &mut context);
		assert!(samples[0].is_finite() && samples[1].is_finite());
	}

	effect.mode = 1;

	for index in 0..4_096 {
		let phase = std::f32::consts::TAU * 1_000.0 * index as f32 / 48_000.0;
		let sidechain = [phase.sin() * 0.5; 2];
		let other: [&[f32; 2]; 1] = [&sidechain];
		let mut samples = [0.0f32; 2];

		effect.process(&mut samples, &other, &mut context);
		assert!(
			samples[0].is_finite() && samples[1].is_finite(),
			"non-finite at {index}"
		);
	}
}
