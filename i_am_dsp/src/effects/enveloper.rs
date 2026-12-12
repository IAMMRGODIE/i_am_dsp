//! Envelope Getter

use i_am_dsp_derive::Parameters;

use crate::{
	Effect, ProcessContext,
	effects::prelude::{Convolver, HilbertTransform, hilbert_transform},
	prelude::{Parameters, SyncedTime},
	tools::{ring_buffer::RingBuffer, smoother::time_coefficient},
};

/// The main trait for envelopes
pub trait Enveloper<const CHANNELS: usize = 2>: Parameters {
	/// Get the delay of the envelope
	fn delay(&self) -> usize;
	/// Input a value to the envelope
	fn input_value(&mut self, input: &mut [f32; CHANNELS]);
	/// Get the current envelope value
	fn get_current_envelope(&self) -> [f32; CHANNELS];
	/// Told the process settings before a block is processed.
	///
	/// A tempo an envelope is syncing to only lives here, so an envelope that follows the
	/// tempo reads it once a block rather than once a sample. The default does nothing.
	fn set_infos(&mut self, infos: &crate::ProcessInfos) {
		let _ = infos;
	}

	#[cfg(feature = "real_time_demo")]
	/// The name of the envelope, used to identify the envelope in the demo UI
	fn name(&self) -> &str {
		"Anonymous Enveloper"
	}

	#[cfg(feature = "real_time_demo")]
	/// The UI for the envelope, used in the demo UI
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		let _ = id_prefix;
		ui.label("Unimplemented");
	}
}

impl<const CHANNELS: usize, T: Enveloper<CHANNELS> + Sync + Send> Effect<CHANNELS> for T {
	fn process(
		&mut self,
		samples: &mut [f32; CHANNELS],
		_: &[&[f32; CHANNELS]],
		ctx: &mut Box<dyn ProcessContext>,
	) {
		self.set_infos(ctx.infos());
		self.input_value(samples);
	}

	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		self.name()
	}

	fn delay(&self) -> usize {
		self.delay()
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		self.demo_ui(ui, id_prefix)
	}
}

/// An envelope with history
///
/// This is mainly used for the demo UI, to show the history of the envelope
#[derive(Parameters)]
pub struct EnvelopeWithHistory<T: Enveloper<CHANNELS>, const CHANNELS: usize = 2> {
	#[skip]
	env_history: [RingBuffer<f32>; CHANNELS],
	#[sub_param]
	envelope: T,
}

impl<const CHANNELS: usize, T: Enveloper<CHANNELS>> EnvelopeWithHistory<T, CHANNELS> {
	/// Create a new envelope with history
	///
	/// # Panics
	///
	/// Panics if `CHANNELS` is 0;
	pub fn new(env: T, history_len: usize) -> Self {
		assert!(CHANNELS > 0, "CHANNELS must be greater than 0");

		let env_history = core::array::from_fn(|_| RingBuffer::new(history_len));
		Self {
			env_history,
			envelope: env,
		}
	}

	/// Change the length of the history
	///
	/// This will clear the history
	pub fn change_length(&mut self, history_len: usize) {
		self.env_history = core::array::from_fn(|_| RingBuffer::new(history_len));
	}
}

impl<const CHANNELS: usize, T: Enveloper<CHANNELS>> Enveloper<CHANNELS>
	for EnvelopeWithHistory<T, CHANNELS>
{
	fn input_value(&mut self, input: &mut [f32; CHANNELS]) {
		self.envelope.input_value(input);
		for (i, val) in self.envelope.get_current_envelope().into_iter().enumerate() {
			self.env_history[i].push(val);
		}
	}

	fn get_current_envelope(&self) -> [f32; CHANNELS] {
		let mut result = [0.0; CHANNELS];
		for (i, buffer) in self.env_history.iter().enumerate() {
			result[i] = buffer[-1]
		}
		result
	}

	fn delay(&self) -> usize {
		self.envelope.delay()
	}

	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		self.envelope.name()
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		use crate::tools::ui_tools::draw_envelope;
		use egui::*;

		egui::Resize::default()
			.resizable([false, true])
			.min_width(ui.available_width())
			.max_width(ui.available_width())
			.id_salt(format!("{id_prefix}_envelope_with_history"))
			.show(ui, |ui| {
				draw_envelope(
					ui,
					&self.env_history.iter().collect::<Vec<&RingBuffer<f32>>>(),
					false,
				)
			});

		ScrollArea::neither().show(ui, |ui| {
			ui.allocate_space(Vec2::new(ui.available_width(), 1.0));
			self.envelope
				.demo_ui(ui, format!("{} with history", id_prefix))
		});
	}
}

/// Get the envelope using an IIR Hilbert Transform
#[derive(Parameters)]
pub struct IIRHilbertEnvelope<const ORDER: usize, const CHANNELS: usize = 2> {
	#[sub_param]
	hilbert_transformer: HilbertTransform<ORDER, CHANNELS>,
	#[skip]
	history: [f32; CHANNELS],
	/// The gain factor of the envelope, saves in linear scale.
	#[range(min = 0.0, max = 4.0)]
	#[logarithmic]
	pub gain_factor: f32,
}

impl<const ORDER: usize, const CHANNELS: usize> IIRHilbertEnvelope<ORDER, CHANNELS> {
	/// Create a new IIR Hilbert Envelope
	///
	/// Paniics if `CHANNELS` is 0;
	pub fn new(sample_rate: usize) -> Self {
		assert!(CHANNELS > 0, "CHANNELS must be greater than 0");

		Self {
			hilbert_transformer: HilbertTransform::new(sample_rate),
			history: [0.0; CHANNELS],
			gain_factor: 1.0,
		}
	}
}

impl<const ORDER: usize, const CHANNELS: usize> Enveloper<CHANNELS>
	for IIRHilbertEnvelope<ORDER, CHANNELS>
{
	fn delay(&self) -> usize {
		0
	}

	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"IIR Hilbert Envelope"
	}

	fn get_current_envelope(&self) -> [f32; CHANNELS] {
		let mut out = self.history;
		for val in out.iter_mut() {
			*val *= self.gain_factor
		}
		out
	}

	fn input_value(&mut self, input: &mut [f32; CHANNELS]) {
		// Apply Hilbert transform to get complex analytic signal
		let complex_samples = self.hilbert_transformer.apply_transform(input);

		for (i, val) in self.history.iter_mut().enumerate() {
			// The gain is applied on the way out, like every other enveloper: doing
			// it here as well squared it.
			*val = complex_samples[i].magnitude();
		}
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, _: String) {
		use crate::tools::ui_tools::gain_ui;

		gain_ui(ui, &mut self.gain_factor, None, false);
	}
}

/// Get the envelope by low-passing the rectified signal
#[derive(Parameters)]
pub struct RectifyEnvelope<const CHANNELS: usize = 2> {
	#[skip]
	envlope_history: [f32; CHANNELS],
	#[range(min = 10.0, max = 20000.0)]
	cutoff: f32,
	#[skip]
	sample_rate: usize,
	/// The gain factor of the envelope, saves in linear scale.
	#[range(min = 0.0, max = 4.0)]
	#[logarithmic]
	pub gain_factor: f32,
}

impl<const CHANNELS: usize> RectifyEnvelope<CHANNELS> {
	/// Create a new Rectify Envelope
	///
	/// Paniics if `CHANNELS` is 0;
	pub const fn new(sample_rate: usize, cutoff: f32) -> Self {
		assert!(CHANNELS > 0, "CHANNELS must be greater than 0");
		let envlope_history = [0.0; CHANNELS];
		Self {
			envlope_history,
			cutoff,
			sample_rate,
			gain_factor: 1.0,
		}
	}

	/// Set the cutoff frequency
	pub fn set_cutoff(&mut self, cutoff: f32) {
		self.cutoff = cutoff
	}

	/// Set the sample rate
	pub fn set_sample_rate(&mut self, sample_rate: usize) {
		self.sample_rate = sample_rate
	}
}

impl<const CHANNELS: usize> Enveloper<CHANNELS> for RectifyEnvelope<CHANNELS> {
	fn delay(&self) -> usize {
		0
	}

	fn get_current_envelope(&self) -> [f32; CHANNELS] {
		let mut out = self.envlope_history;
		for val in out.iter_mut() {
			*val *= self.gain_factor
		}
		out
	}

	fn input_value(&mut self, input: &mut [f32; CHANNELS]) {
		// A one pole time constant, in radians: the cutoff is in hertz and the
		// rate in samples, and without the 2π the envelope followed the cutoff
		// 6.28 times faster than its name says.
		let alpha = 1.0 - (-std::f32::consts::TAU * self.cutoff / self.sample_rate as f32).exp();

		for (i, val) in self.envlope_history.iter_mut().enumerate() {
			*val = input[i].abs() * alpha + *val * (1.0 - alpha)
		}
	}

	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"Rectify Envelope"
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, _: String) {
		use crate::{effects::filter::MIN_FREQUENCY, tools::ui_tools::gain_ui};
		let max_freq = self.sample_rate as f32 / 2.0;

		ui.add(
			egui::Slider::new(&mut self.cutoff, MIN_FREQUENCY..=max_freq - MIN_FREQUENCY)
				.text("Cutoff Frequency (Hz)")
				.logarithmic(true),
		);
		gain_ui(ui, &mut self.gain_factor, None, false);
	}
}

/// Get the envelope by detact the peaks in the signal, and smooth it.
#[derive(Parameters)]
pub struct PeakDetector<const CHANNELS: usize = 2> {
	/// The attack time of the envelope in milliseconds.
	#[range(min = 0.0, max = 1000.0)]
	#[unit(milliseconds)]
	pub attack_time: f32,
	/// The attack time in musical time: a sixteenth note stays a sixteenth note whatever the
	/// host is playing at.
	#[sub_param]
	#[id(display = "Attack")]
	pub attack: SyncedTime,
	/// The release time of the envelope in milliseconds.
	#[range(min = 0.0, max = 1000.0)]
	#[unit(milliseconds)]
	pub release_time: f32,
	/// The same stage length in musical time.
	#[sub_param]
	#[id(display = "Release")]
	pub release: SyncedTime,
	/// The lengths this block runs at, read from the tempo by [`Enveloper::set_infos`].
	#[skip]
	attack_ms: f32,
	#[skip]
	release_ms: f32,
	#[skip]
	/// The sample rate of the signal.
	pub sample_rate: usize,
	#[skip]
	envlope_history: [f32; CHANNELS],
	/// The gain factor of the envelope, saves in linear scale.
	#[range(min = 0.0, max = 4.0)]
	#[logarithmic]
	pub gain_factor: f32,
}

impl<const CHANNELS: usize> PeakDetector<CHANNELS> {
	/// Create a new Peak Detector
	///
	/// `attack_time` and `release_time` are in milliseconds.
	///
	/// Panics if `CHANNELS` is 0;
	pub const fn new(sample_rate: usize, attack_time: f32, release_time: f32) -> Self {
		assert!(CHANNELS > 0, "CHANNELS must be greater than 0");
		let envlope_history = [0.0; CHANNELS];
		Self {
			attack_time,
			attack: SyncedTime {
				sync: false,
				beats: 1.0,
			},
			release_time,
			release: SyncedTime {
				sync: false,
				beats: 1.0,
			},
			attack_ms: attack_time,
			release_ms: release_time,
			sample_rate,
			envlope_history,
			gain_factor: 1.0,
		}
	}
}

impl<const CHANNELS: usize> Enveloper<CHANNELS> for PeakDetector<CHANNELS> {
	fn delay(&self) -> usize {
		0
	}

	fn get_current_envelope(&self) -> [f32; CHANNELS] {
		let mut out = self.envlope_history;

		for val in out.iter_mut() {
			*val *= self.gain_factor
		}

		out
	}

	fn set_infos(&mut self, infos: &crate::ProcessInfos) {
		self.attack_ms = self.attack.seconds(infos, self.attack_time) * 1000.0;
		self.release_ms = self.release.seconds(infos, self.release_time) * 1000.0;
	}

	fn input_value(&mut self, input: &mut [f32; CHANNELS]) {
		let sample_rate = self.sample_rate as f32;
		let attack_factor = 1.0 - time_coefficient(self.attack_ms, sample_rate);
		let release_factor = 1.0 - time_coefficient(self.release_ms, sample_rate);

		let attack_factor = attack_factor.min(1.0);
		let release_factor = release_factor.min(1.0);

		for (i, val) in self.envlope_history.iter_mut().enumerate() {
			// Compare the magnitude with the envelope it is charging, not with the
			// last sample: the signed comparison made every negative half cycle a
			// release, and a steady level decayed to nothing.
			let magnitude = input[i].abs();

			if magnitude > *val {
				*val = attack_factor * magnitude + (1.0 - attack_factor) * *val;
			} else {
				*val *= 1.0 - release_factor;
			}
		}
	}

	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"Peak Detector"
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, _: String) {
		use crate::tools::ui_tools::{gain_ui, synced_time_ui};

		synced_time_ui(
			ui,
			"peak_attack",
			&mut self.attack,
			&mut self.attack_time,
			0.0..=1000.0,
			"Attack Time (ms)",
		);
		synced_time_ui(
			ui,
			"peak_release",
			&mut self.release,
			&mut self.release_time,
			0.0..=1000.0,
			"Release Time (ms)",
		);
		gain_ui(ui, &mut self.gain_factor, None, false);
	}
}

/// Teager-Kaiser Energy Operator Envelope
#[derive(Parameters)]
pub struct TkeoEnvelope<const CHANNELS: usize = 2> {
	#[skip]
	data_history: [[f32; CHANNELS]; 3],
	#[skip]
	envlope_history: [f32; CHANNELS],
	/// The gain factor of the envelope, saves in linear scale.
	#[range(min = 0.0, max = 4.0)]
	#[logarithmic]
	pub gain_factor: f32,
}

impl<const CHANNELS: usize> Default for TkeoEnvelope<CHANNELS> {
	fn default() -> Self {
		Self::new()
	}
}

impl<const CHANNELS: usize> TkeoEnvelope<CHANNELS> {
	/// Create a new Tkeo Envelope
	///
	/// Panics if `CHANNELS` is 0;
	pub const fn new() -> Self {
		assert!(CHANNELS > 0, "CHANNELS must be greater than 0");
		let data_history = [[0.0; CHANNELS]; 3];
		let envlope_history = [0.0; CHANNELS];
		Self {
			data_history,
			envlope_history,
			gain_factor: 1.0,
		}
	}
}

impl<const CHANNELS: usize> Enveloper<CHANNELS> for TkeoEnvelope<CHANNELS> {
	fn delay(&self) -> usize {
		1
	}

	fn get_current_envelope(&self) -> [f32; CHANNELS] {
		let mut out = self.envlope_history;
		for val in out.iter_mut() {
			*val *= self.gain_factor
		}
		out
	}

	fn input_value(&mut self, input: &mut [f32; CHANNELS]) {
		self.data_history[0] = self.data_history[1];
		self.data_history[1] = self.data_history[2];
		self.data_history[2] = *input;

		*input = self.data_history[1];

		for (i, val) in self.envlope_history.iter_mut().enumerate() {
			*val = (self.data_history[1][i] * self.data_history[1][i]
				- self.data_history[0][i] * self.data_history[2][i])
				.abs()
				.sqrt();
		}
	}

	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"Tkeo Envelope"
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, _: String) {
		use crate::tools::ui_tools::gain_ui;

		gain_ui(ui, &mut self.gain_factor, None, false);
	}
}

/// Get the envelope by using a FIR Hilbert Transform
#[derive(Parameters)]
pub struct FIRHilbertEnvelope<const CHANNELS: usize> {
	#[sub_param]
	convolver: Convolver<CHANNELS>,
	#[skip]
	ir_len: usize,
	#[skip]
	output_envlope: [f32; CHANNELS],
	/// The gain factor of the envelope, saves in linear scale.
	#[range(min = 0.0, max = 4.0)]
	#[logarithmic]
	pub gain_factor: f32,
}

impl<const CHANNELS: usize> FIRHilbertEnvelope<CHANNELS> {
	/// Create a new FIR Hilbert Envelope
	///
	/// Panic if `ir_len` is not odd or `CHANNELS` is zero.
	pub fn new(ir_len: usize) -> Self {
		assert!(CHANNELS > 0 && ir_len % 2 == 1);
		let convolver = Convolver::new(
			hilbert_transform(ir_len),
			&crate::effects::prelude::DelyaCaculateMode::Fir,
		);
		Self {
			convolver,
			ir_len,
			output_envlope: [0.0; CHANNELS],
			gain_factor: 1.0,
		}
	}

	/// Set the impulse response length.
	pub fn set_ir_len(&mut self, ir_len: usize) {
		assert!(ir_len % 2 == 1);
		self.ir_len = ir_len;
		self.convolver.replace_ir(
			hilbert_transform(ir_len),
			&crate::effects::prelude::DelyaCaculateMode::Fir,
		);
	}
}

impl<const CHANNELS: usize> Enveloper<CHANNELS> for FIRHilbertEnvelope<CHANNELS> {
	fn delay(&self) -> usize {
		self.convolver.delay()
	}

	fn get_current_envelope(&self) -> [f32; CHANNELS] {
		let mut out = self.output_envlope;
		for val in out.iter_mut() {
			*val *= self.gain_factor
		}
		out
	}

	fn input_value(&mut self, input: &mut [f32; CHANNELS]) {
		let mut imag_part = *input;
		let mut ctx = Box::new(()) as Box<dyn ProcessContext>;
		self.convolver.process(&mut imag_part, &[], &mut ctx);
		let history = self.convolver.get_history();
		for (i, val) in imag_part.into_iter().enumerate() {
			let real_part = history[i][(self.convolver.delay() - 1) / 2];
			self.output_envlope[i] = real_part.hypot(val)
		}
	}

	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"FIR Hilbert Envelope"
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, _: String) {
		use crate::tools::ui_tools::gain_ui;

		let mut ir_len = self.ir_len;
		ui.add(egui::Slider::new(&mut ir_len, 15..=1023).text("IR Length (samples)"));

		gain_ui(ui, &mut self.gain_factor, None, false);

		if ir_len != self.ir_len {
			if ir_len.is_multiple_of(2) {
				ir_len += 1;
			}
			self.set_ir_len(ir_len);
		}
	}
}
#[cfg(test)]
mod tests {
	use super::*;
	use crate::ProcessInfos;

	/// A steady level stays where it is: the detector compares the magnitude with
	/// the envelope, not with the last sample, so a constant input does not decay.
	#[test]
	fn a_steady_level_holds() {
		let mut detector = PeakDetector::<1>::new(48_000, 10.0, 20.0);

		for _ in 0..48_000 {
			let mut input = [0.5];
			detector.input_value(&mut input);
		}

		let level = detector.get_current_envelope()[0];

		assert!(
			(level - 0.5).abs() < 0.02,
			"a steady 0.5 settled at {level}"
		);
	}

	/// The negative half of a sine still charges the envelope: the comparison used
	/// to be signed, so only the positive half attacked.
	#[test]
	fn the_negative_half_cycle_attacks() {
		let mut detector = PeakDetector::<1>::new(48_000, 1.0, 100.0);

		for index in 0..4_800 {
			let phase = std::f32::consts::TAU * 100.0 * index as f32 / 48_000.0;
			let mut input = [0.8 * phase.sin()];

			detector.input_value(&mut input);
		}

		let level = detector.get_current_envelope()[0];

		assert!(
			level > 0.6,
			"the envelope sat at {level} instead of following the sine"
		);
	}

	fn infos_with_tempo(tempo: f32) -> ProcessInfos {
		ProcessInfos {
			sample_rate: 48_000,
			trustable: true,
			playing: true,
			tempo: Some(tempo),
			..ProcessInfos::default()
		}
	}

	/// A synced follower takes its stages from the tempo, and an unsynced one keeps the
	/// milliseconds it was built with.
	#[test]
	fn a_synced_follower_follows_the_tempo() {
		let mut detector = PeakDetector::<2>::new(48_000, 10.0, 20.0);
		detector.attack = SyncedTime::synced(1.0);
		detector.release = SyncedTime::synced(0.5);

		// A beat and half a beat at 120 bpm.
		detector.set_infos(&infos_with_tempo(120.0));
		assert!(
			(detector.attack_ms - 500.0).abs() < 1e-3,
			"attack {}",
			detector.attack_ms
		);
		assert!(
			(detector.release_ms - 250.0).abs() < 1e-3,
			"release {}",
			detector.release_ms
		);

		detector.attack = SyncedTime::default();
		detector.release = SyncedTime::default();
		detector.set_infos(&infos_with_tempo(120.0));
		assert_eq!(detector.attack_ms, 10.0);
		assert_eq!(detector.release_ms, 20.0);
	}

	/// A synced follower is still a follower: it tracks the signal it is given, and its
	/// release is the length the tempo asked for.
	#[test]
	fn a_synced_follower_still_tracks_the_signal() {
		// An instant attack, and a release synced to a sixteenth note.
		let mut detector = PeakDetector::<1>::new(48_000, 0.0, 10.0);
		detector.release = SyncedTime::synced(0.25);
		detector.set_infos(&infos_with_tempo(120.0));

		// A sixteenth note at 120 bpm is 125 ms, which is 6_000 samples.
		assert!(
			(detector.release_ms - 125.0).abs() < 1e-3,
			"{}",
			detector.release_ms
		);

		// A rise is followed at once.
		let mut input = [1.0];
		detector.input_value(&mut input);
		let peak = detector.get_current_envelope()[0];
		assert!((peak - 1.0).abs() < 1e-3, "peak {peak}");

		// The detector releases when the signal stops rising, so a silence of one time
		// constant leaves a 1/e of it — and the time constant is the synced one, not the
		// 10 ms the free value would have given.
		input = [0.0];
		for _ in 0..6_000 {
			detector.input_value(&mut input);
		}

		let level = detector.get_current_envelope()[0];
		assert!((level - (-1.0_f32).exp()).abs() < 0.02, "level {level}");
	}
}
