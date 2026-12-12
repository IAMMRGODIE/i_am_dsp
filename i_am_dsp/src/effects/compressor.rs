//! A basic compressor effect

use i_am_dsp_derive::Parameters;

use crate::tools::ring_buffer::RingBuffer;
use crate::{
	Effect, ProcessContext,
	prelude::Enveloper,
	tools::{
		audio_io_chooser::AudioIoChooser, gain_computer::compressor_gain_db,
		smoother::DoubleTimeConstant,
	},
};

#[cfg(feature = "real_time_demo")]
const HISTORY_LEN: usize = 32768;

/// A basic compressor effect
#[derive(Parameters)]
pub struct Compressor<Envelope: Enveloper<CHANNELS>, const CHANNELS: usize = 2> {
	#[range(min = -60.0, max = 0.0)]
	/// The threshold for the compressor, saves in dB
	#[unit(decibels)]
	pub threshold: f32,
	#[range(min = 1.0, max = 10.0)]
	/// The ratio for the compressor, Should always be less than 1.0
	pub ratio: f32,
	#[sub_param]
	/// The audio input/output chooser
	pub audio_io_chooser: AudioIoChooser,
	/// The sample rate of the audio, saves in Hz
	#[skip]
	pub sample_rate: usize,
	/// The smoother for the gain factor
	#[sub_param]
	pub smoother: DoubleTimeConstant<1>,
	/// The output gain factor, saves in linear scale
	#[range(min = 0.0, max = 4.0)]
	#[logarithmic]
	pub gain_linear: f32,
	#[sub_param]
	/// The enveloper for the input signal
	pub enveloper: Envelope,
	#[range(min = 0.0, max = 1.0)]
	#[logarithmic]
	/// The gain factor for the output signal, saves in linear scale
	pub gain_factor: f32,
	/// The lookahead of the compressor, saves in samples.
	///
	/// The audio path is delayed by this amount while the gain is computed
	/// from the undelayed input, letting the compressor react to a transient
	/// before it reaches the output.
	#[range(min = 0, max = 4096)]
	#[unit(samples)]
	pub lookahead: usize,
	#[skip]
	/// Per-channel delay line used to implement the lookahead.
	delay_buffer: [RingBuffer<f32>; CHANNELS],

	#[cfg(feature = "real_time_demo")]
	#[skip]
	history: RingBuffer<f32>,
}

impl<Envelope: Enveloper<CHANNELS>, const CHANNELS: usize> Compressor<Envelope, CHANNELS> {
	/// Creates a new compressor effect with the given parameters.
	///
	/// # Panics
	///
	/// if `CHANNELS` is 0.
	pub fn new(
		enveloper: Envelope,
		sample_rate: usize,
		attack_time: f32,
		release_time: f32,
		threshold: f32,
		ratio: f32,
	) -> Self {
		assert!(CHANNELS > 0, "CHANNELS must be greater than 0");

		Self {
			enveloper,
			smoother: DoubleTimeConstant::new(attack_time, release_time, 0.0, sample_rate),
			threshold,
			ratio,
			sample_rate,
			audio_io_chooser: AudioIoChooser::Current,
			gain_factor: 1.0,
			gain_linear: 1.0,
			lookahead: 0,
			delay_buffer: core::array::from_fn(|_| RingBuffer::new(0)),

			#[cfg(feature = "real_time_demo")]
			history: RingBuffer::new(HISTORY_LEN),
		}
	}
}

impl<Envelope: Enveloper<CHANNELS> + Send + Sync, const CHANNELS: usize> Effect<CHANNELS>
	for Compressor<Envelope, CHANNELS>
{
	fn delay(&self) -> usize {
		self.enveloper.delay() + self.lookahead
	}

	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"Compressor"
	}

	fn process(
		&mut self,
		samples: &mut [f32; CHANNELS],
		other: &[&[f32; CHANNELS]],
		_: &mut Box<dyn ProcessContext>,
	) {
		self.ratio = self.ratio.abs();
		let mut io_to_envelop = *self.audio_io_chooser.choose(samples, other);
		self.enveloper.input_value(&mut io_to_envelop);
		let envelope = self.enveloper.get_current_envelope();
		// The root mean square across the frame: a sum made the same signal on two
		// channels three decibels louder than it is, so a stereo track compressed
		// harder than a mono one with the same level.
		let envelop_db = 20.0
			* ((envelope.iter().map(|x| x * x).sum::<f32>() / CHANNELS as f32)
				.sqrt()
				.max(1e-6))
			.log10();
		let target_db = compressor_gain_db(envelop_db, self.threshold, self.ratio);

		self.smoother.input_value(&[target_db]);
		self.gain_factor = self.smoother.get_smoothed_result()[0];
		self.gain_factor = 10.0_f32.powf(self.gain_factor / 20.0);

		// Keep the per-channel delay lines in sync with the lookahead
		// parameter (it may have been changed at runtime).
		if self.delay_buffer[0].capacity() != self.lookahead {
			for buffer in self.delay_buffer.iter_mut() {
				buffer.resize(self.lookahead);
			}
		}

		#[cfg(feature = "real_time_demo")]
		{
			self.history.push(self.gain_factor);
		}

		if self.lookahead > 0 {
			// The gain was computed from the *undelayed* input above, so the
			// compressor already reacts to transients that will only reach the
			// output lookahead samples later. Apply it to the delayed audio.
			for (i, sample) in samples.iter_mut().enumerate() {
				let delayed = self.delay_buffer[i][0];
				self.delay_buffer[i].push(*sample);
				*sample = delayed * self.gain_factor * self.gain_linear;
			}
		} else {
			for sample in samples.iter_mut() {
				*sample *= self.gain_factor * self.gain_linear;
			}
		}
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		use crate::tools::ui_tools::{draw_envelope, gain_ui};
		use egui::emath::RectTransform;
		use egui::*;

		ui.horizontal(|ui| {
			let avaliable_width = ui.available_width();

			Resize::default()
				.id_salt(format!("{}_compresser_resize", id_prefix))
				.max_width(avaliable_width * 0.35)
				.max_height(avaliable_width * 0.35)
				.show(ui, |ui| {
					Frame::canvas(ui.style()).show(ui, |ui| {
						let (_, rect) = ui.allocate_space(Vec2::splat(ui.available_width()));
						let to_screen = RectTransform::from_to(
							Rect::from_x_y_ranges(0.0..=1.0, -1.0..=0.0),
							rect,
						);
						let threshold_linear = 10.0_f32.powf(self.threshold / 20.0);
						let compressed = if self.ratio.is_infinite() {
							threshold_linear
						} else if self.ratio <= 0.0 {
							1.0
						} else {
							(1.0 - threshold_linear) / self.ratio + threshold_linear
						};
						let points = vec![
							to_screen * pos2(0.0, 0.0),
							to_screen * pos2(threshold_linear, -threshold_linear),
							to_screen * pos2(1.0, -compressed),
						];

						ui.painter()
							.extend([Shape::line(points, (2.0, Color32::WHITE))]);
					})
				});

			ui.vertical(|ui| {
				let width = ui.available_width();
				Resize::default()
					.max_width(width)
					.min_width(width)
					.id_salt(format!("{}_compresser_env_in", id_prefix))
					.max_height(avaliable_width * 0.35 / 2.0)
					.show(ui, |ui| {
						self.enveloper
							.demo_ui(ui, format!("{}_compresser_env_in", id_prefix))
					});

				Resize::default()
					.id_salt(format!("{}_compresser_env_out", id_prefix))
					.max_height(avaliable_width * 0.35 / 2.0)
					.max_width(width)
					.min_width(width)
					.show(ui, |ui| {
						let history = std::mem::take(&mut self.history);
						draw_envelope(ui, &[&history], false);
						self.history = history;
					});
			})
		});

		gain_ui(ui, &mut self.gain_linear, None, false);

		ui.add(Slider::new(&mut self.smoother.attack_time, 0.0..=1000.0).text("Attack time (ms)"));
		ui.add(
			Slider::new(&mut self.smoother.release_time, 0.0..=1000.0).text("Release time (ms)"),
		);
		ui.add(Slider::new(&mut self.threshold, -60.0..=0.0).text("Threshold (dB)"));
		ui.add(Slider::new(&mut self.ratio, 1.0..=10.0).text("Ratio"));
		ui.add(Slider::new(&mut self.lookahead, 0..=4096).text("Lookahead (samples)"));

		// self.enveloper.demo_ui(ui, format!("{}_compresser_env_gui", id_prefix));
	}
}
#[cfg(test)]
mod tests {
	use super::*;
	use crate::prelude::RectifyEnvelope;

	/// With no actual compression (ratio 1), lookahead = L simply delays the
	/// signal by L samples: out[n] == in[n - L]. Also checks that delay()
	/// reports the added latency.
	#[test]
	fn lookahead_delays_signal() {
		let lookahead = 64usize;
		let mut compressor = Compressor::new(
			RectifyEnvelope::<1>::new(48_000, 48_000.0),
			48_000,
			1.0,
			1.0,
			0.0,
			1.0,
		);
		compressor.lookahead = lookahead;

		assert_eq!(compressor.delay(), lookahead);

		let input: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.05).sin()).collect();
		let mut output = Vec::with_capacity(input.len());
		let mut context: Box<dyn ProcessContext> = Box::new(());
		for &x in &input {
			let mut block = [x];
			compressor.process(&mut block, &[], &mut context);
			output.push(block[0]);
		}

		// The first `lookahead` samples come from the zero-filled delay line,
		// everything after must exactly match the delayed input.
		assert!(output[..lookahead].iter().all(|&s| s == 0.0));
		for n in lookahead..input.len() {
			let diff = (output[n] - input[n - lookahead]).abs();
			assert!(
				diff < 1e-5,
				"mismatch at {n}: output={} input={}",
				output[n],
				input[n - lookahead]
			);
		}
	}

	/// The detector reads the frame's RMS, not the sum of its channels: the same
	/// signal on two channels is the same level, not three decibels louder.
	#[test]
	fn a_stereo_frame_is_the_same_level_as_a_mono_one() {
		let mut mono: Compressor<RectifyEnvelope<1>, 1> = Compressor::new(
			RectifyEnvelope::new(48_000, 48_000.0),
			48_000,
			1.0,
			40.0,
			-20.0,
			4.0,
		);
		let mut stereo: Compressor<RectifyEnvelope<2>, 2> = Compressor::new(
			RectifyEnvelope::new(48_000, 48_000.0),
			48_000,
			1.0,
			40.0,
			-20.0,
			4.0,
		);
		mono.lookahead = 0;
		stereo.lookahead = 0;

		let mut context: Box<dyn ProcessContext> = Box::new(());
		let mut mono_out = Vec::new();
		let mut stereo_out = Vec::new();

		for index in 0..9_600 {
			let value = 0.5 * (index as f32 * 0.1).sin();
			let mut one = [value];
			let mut two = [value, value];

			mono.process(&mut one, &[], &mut context);
			stereo.process(&mut two, &[], &mut context);

			if index > 4_800 {
				mono_out.push(one[0]);
				stereo_out.push(two[0]);
			}
		}

		let rms = |samples: &[f32]| {
			(samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt()
		};
		let difference = 20.0 * (rms(&stereo_out) / rms(&mono_out)).log10();

		assert!(
			difference.abs() < 0.5,
			"the stereo frame was {difference} dB from the mono one"
		);
	}

	/// lookahead = 0 keeps the original (already delayed by enveloper only)
	/// pass-through behaviour: out[n] == in[n] when nothing compresses.
	#[test]
	fn zero_lookahead_is_passthrough() {
		let mut compressor = Compressor::new(
			RectifyEnvelope::<1>::new(48_000, 48_000.0),
			48_000,
			1.0,
			1.0,
			0.0,
			1.0,
		);
		compressor.lookahead = 0;

		let input: Vec<f32> = (0..256).map(|i| (i as f32 * 0.1).cos()).collect();
		let mut context: Box<dyn ProcessContext> = Box::new(());
		for (i, &x) in input.iter().enumerate() {
			let mut block = [x];
			compressor.process(&mut block, &[], &mut context);
			assert!((block[0] - x).abs() < 1e-6, "mismatch at {i}");
		}
	}

	/// Changing lookahead at runtime must resize the delay line without
	/// panicking and keep the delay correct afterwards.
	#[test]
	fn runtime_lookahead_change_resizes_delay_line() {
		let mut compressor = Compressor::new(
			RectifyEnvelope::<1>::new(48_000, 48_000.0),
			48_000,
			1.0,
			1.0,
			0.0,
			1.0,
		);
		let mut context: Box<dyn ProcessContext> = Box::new(());

		// warm up with lookahead = 8
		compressor.lookahead = 8;
		let input: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.05).sin()).collect();
		let mut output = Vec::with_capacity(input.len());
		for &x in &input {
			let mut block = [x];
			compressor.process(&mut block, &[], &mut context);
			output.push(block[0]);
		}
		for n in 8..input.len() {
			assert!(
				(output[n] - input[n - 8]).abs() < 1e-5,
				"delay=8 mismatch at {n}"
			);
		}

		// switch to lookahead = 32
		compressor.lookahead = 32;
		let mut output = Vec::with_capacity(input.len());
		for &x in &input {
			let mut block = [x];
			compressor.process(&mut block, &[], &mut context);
			output.push(block[0]);
		}
		for n in 32..input.len() {
			assert!(
				(output[n] - input[n - 32]).abs() < 1e-5,
				"delay=32 mismatch at {n}"
			);
		}
	}
}
