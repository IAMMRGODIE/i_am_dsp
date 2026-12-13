//! Phase Vocoder effect implementation, can be used for frequency remapping.

use std::{f32::consts::PI, sync::Arc};

use i_am_dsp_derive::Parameters;
use rustfft::{Fft, FftPlanner, num_complex::Complex};

use crate::{Effect, prelude::Parameters, tools::ring_buffer::RingBuffer};

pub(crate) const OVERLAP_RATIO: usize = 4;

/// A Mapper trait for frequency remapping.
pub trait FrequencyMapper: Parameters {
	/// Maps a frequency and amplitude to a new frequency and amplitude.
	fn map_frequency(&mut self, frequency: f32, amplitude: f32) -> (f32, f32);

	/// Told the analysis settings before the first bin is mapped.
	///
	/// A mapper that carries per-bin state sizes it here; a mapper that keeps
	/// nothing between bins leaves the default alone. The window size changes
	/// only when the vocoder is rebuilt, so this is the one place a per-bin
	/// table can be allocated without doing it per frame.
	fn prepare(&mut self, sample_rate: usize, window_size: usize, window_factor: f32) {
		let _ = (sample_rate, window_size, window_factor);
	}

	/// Returns the phase a mapped bin is synthesized with.
	///
	/// `analysis_phase` is the phase the bin was measured with, and
	/// `propagated_phase` is `analysis_phase` advanced by the phase a bin at
	/// `frequency` gains over one frame hop. The default returns the propagated
	/// phase, which is what a bin that is moved to another frequency needs: it
	/// keeps the synthesis continuous across frames. A mapper that only changes
	/// magnitudes leaves every bin where it is, and should return the analysis
	/// phase instead, so that the overlapping frames add back up instead of
	/// cancelling each other.
	fn synthesis_phase(
		&mut self,
		frequency: f32,
		analysis_phase: f32,
		propagated_phase: f32,
	) -> f32 {
		let _ = (frequency, analysis_phase);
		propagated_phase
	}

	/// Whether a move scales the frequency or adds to it.
	///
	/// The synthesis phase carries a bin's own deviation from its centre. A scaling
	/// map (`f * k`) puts the partial at `k * c + k * d`, so the deviation is scaled
	/// by the same ratio; an additive map (`f + s`) puts it at `c + s + d`, so the
	/// deviation is kept as it is. Reading it the wrong way spreads one lobe's bins
	/// over different frequencies, which is heard as roughness.
	fn multiplicative(&self) -> bool {
		true
	}

	/// Whether the mapping has to be asked once per channel.
	///
	/// The vocoder maps a bin once for every channel that shares it: a mapper that
	/// moves bins is one mapping of the whole signal, and asking it twice ran a
	/// mapper's own per-bin state twice a frame. A mapper that returns a *gain* is
	/// part of each ear's sound, though: a random one has to draw again for the
	/// second ear, or both ears get the same scatter and the stereo image collapses.
	fn per_channel(&self) -> bool {
		false
	}

	/// Told which channel the next [map_frequency](Self::map_frequency) is for,
	/// when [per_channel](Self::per_channel) is on.
	///
	/// A mapper that gives each ear its own draw needs to know which ear it is
	/// drawing for; a mapper that ignores this behaves the same either way.
	fn set_channel(&mut self, _channel: usize) {}

	#[cfg(feature = "real_time_demo")]
	/// UI for the frequency mapper.
	///
	/// A mapper that only exists in a non-iced front end has nothing to draw in
	/// the demo window, so the default is a no-op.
	fn demo_ui(&mut self, _ui: &mut egui::Ui, _id_prefix: String) {}
}

fn window(window_size: usize, index: usize, offset: usize, window_factor: f32) -> f32 {
	let index = (index + offset) % window_size;
	0.5 * (window_factor
		- (1.0 - window_factor) * (2.0 * PI * index as f32 / window_size as f32).cos())
}

fn bin_frequencie(sample_rate: usize, window_size: usize, k: usize) -> f32 {
	k as f32 * sample_rate as f32 / window_size as f32
}

/// Wraps a phase into -pi..pi.
fn wrap_phase(phase: f32) -> f32 {
	(phase + PI).rem_euclid(2.0 * PI) - PI
}

/// The gain the overlap add gives a signal whose bins the vocoder leaves alone.
///
/// Every frame is windowed on the way in and windowed again on the way out with
/// the same window, so with an overlap ratio of four the frames add up to
/// `4 * (w^2 + (1 - w)^2 / 2)` times the input, where `w` is the window factor:
/// the flattest window adds up to four times the signal and the widest cosine
/// window to half of that. Dividing it out of [`PhaseVocoder::gain`] makes a
/// mapper that only changes magnitudes a pass through.
pub fn overlap_add_gain(window_factor: f32) -> f32 {
	4.0 * (window_factor * window_factor + (1.0 - window_factor).powi(2) / 2.0)
}

/// The Phase Vocoder effect.
///
/// The window function is as follows:
/// $$
/// w(n) = \frac{1}{2}(window_factor - (1.0 - window_factor) * \cos(\frac{2 \pi (n + window_offset \% window_size)}{window_size})
/// $$
#[derive(Parameters)]
pub struct PhaseVocoder<Mapper: FrequencyMapper, const CHANNELS: usize> {
	/// The mapper to use for frequency remapping.
	#[sub_param]
	pub mapper: Mapper,
	/// The window factor to use for the window function.
	pub window_factor: f32,
	/// The window offset to use for the window function.
	#[range(min = 0, max = 4096)]
	pub window_offset: usize,
	/// The output gain, saves in linear scale
	#[range(min = 0.0, max = 4.0)]
	pub gain: f32,
	/// The sample rate of the input signal.
	#[skip]
	pub sample_rate: usize,

	#[range(min = 256, max = 4096)]
	#[logarithmic]
	window_size: usize,
	#[skip]
	frame_hop: usize,

	#[skip]
	fft: Arc<dyn Fft<f32>>,
	#[skip]
	ifft: Arc<dyn Fft<f32>>,
	/// rustfft's scratch for both plans, so a frame does not allocate.
	#[skip]
	scratch: Vec<Complex<f32>>,

	#[skip]
	input_buffer: [RingBuffer<f32>; CHANNELS],
	#[skip]
	output_buffer: [RingBuffer<f32>; CHANNELS],
	#[skip]
	prev_analysis_phase: [Vec<f32>; CHANNELS],
	#[skip]
	prev_synthesis_phase: [Vec<f32>; CHANNELS],

	#[skip]
	temp_buffer: [Vec<Complex<f32>>; CHANNELS],
	#[skip]
	output_temp_buffer: [Vec<Complex<f32>>; CHANNELS],

	#[skip]
	input_count: usize,
	#[skip]
	output_count: usize,
}

impl<Mapper: FrequencyMapper, const CHANNELS: usize> PhaseVocoder<Mapper, CHANNELS> {
	/// Creates a new Phase Vocoder effect with the given mapper and window size.
	///
	/// Panics if `CHANNELS` is 0
	pub fn new(mapper: Mapper, window_size: usize, sample_rate: usize) -> Self {
		assert!(CHANNELS > 0, "CHANNELS must be greater than 0");

		let window_size = window_size.next_power_of_two();
		let window_size = window_size.max(OVERLAP_RATIO);

		let frame_hop = window_size / OVERLAP_RATIO;

		let input_buffer = core::array::from_fn(|_| RingBuffer::new(window_size));
		let output_buffer = core::array::from_fn(|_| RingBuffer::new(window_size));

		let mut planner = FftPlanner::new();
		let fft = planner.plan_fft_forward(window_size);
		let ifft = planner.plan_fft_inverse(window_size);
		let scratch = vec![
			Complex::ZERO;
			fft.get_inplace_scratch_len()
				.max(ifft.get_inplace_scratch_len())
		];

		let prev_analysis_phase = core::array::from_fn(|_| vec![0.0; window_size]);
		let prev_synthesis_phase = core::array::from_fn(|_| vec![0.0; window_size]);

		let temp_buffer = core::array::from_fn(|_| vec![Complex::ZERO; window_size]);
		let output_temp_buffer = core::array::from_fn(|_| vec![Complex::ZERO; window_size]);

		let mut effect = Self {
			mapper,
			window_factor: 0.54,
			window_offset: 0,
			gain: 1.0,

			window_size,
			frame_hop,
			input_buffer,
			output_buffer,
			fft,
			ifft,
			scratch,
			prev_analysis_phase,
			prev_synthesis_phase,
			sample_rate,
			temp_buffer,
			output_temp_buffer,
			input_count: 0,
			output_count: 0,
		};

		effect
			.mapper
			.prepare(sample_rate, window_size, effect.window_factor);

		effect
	}

	/// Returns the window size in samples.
	///
	/// The overlapping frames delay the signal by one window, which is what an
	/// effect built on the vocoder reports from its own `delay`.
	pub fn window_size(&self) -> usize {
		self.window_size
	}

	/// Renews the window size of the effect.
	pub fn renew_window_size(&mut self, window_size: usize) -> Option<usize> {
		let window_size = window_size.next_power_of_two();
		let window_size = window_size.max(OVERLAP_RATIO);

		if window_size == self.window_size {
			return None;
		}

		self.window_size = window_size;
		self.frame_hop = window_size / OVERLAP_RATIO;

		self.input_buffer = core::array::from_fn(|_| RingBuffer::new(window_size));
		self.output_buffer = core::array::from_fn(|_| RingBuffer::new(window_size));

		let mut planner = FftPlanner::new();
		self.fft = planner.plan_fft_forward(window_size);
		self.ifft = planner.plan_fft_inverse(window_size);
		self.scratch = vec![
			Complex::ZERO;
			self.fft
				.get_inplace_scratch_len()
				.max(self.ifft.get_inplace_scratch_len())
		];

		self.prev_analysis_phase = core::array::from_fn(|_| vec![0.0; window_size]);
		self.prev_synthesis_phase = core::array::from_fn(|_| vec![0.0; window_size]);

		self.temp_buffer = core::array::from_fn(|_| vec![Complex::ZERO; window_size]);
		self.output_temp_buffer = core::array::from_fn(|_| vec![Complex::ZERO; window_size]);

		self.input_count = 0;
		self.output_count = 0;

		self.mapper
			.prepare(self.sample_rate, window_size, self.window_factor);

		Some(window_size)
	}

	/// Maps one channel's bin: the phase question, then the placement.
	///
	/// `mapped_freq` and `gain` are the mapper's answer for this channel. The phase
	/// is asked here, right after that answer, so whatever the mapper remembers about
	/// the mapping it just gave is still true when it is asked.
	fn map_bin(
		&mut self,
		channel: usize,
		k: usize,
		bin_center_freq: f32,
		mapped_freq: f32,
		gain: f32,
		top: usize,
	) {
		let value = self.temp_buffer[channel][k];
		let magnitude = value.norm() * gain;

		// The phase a bin at the mapped frequency gains over one hop, plus the
		// input's own phase deviation from its bin centre. The synthesis phase
		// accumulates, so a bin moved to another frequency keeps a consistent phase
		// from frame to frame instead of following the input bin's phase and beating
		// against its new position.
		let center_advance =
			2.0 * PI * bin_center_freq * self.frame_hop as f32 / self.sample_rate as f32;
		let deviation =
			wrap_phase(value.arg() - self.prev_analysis_phase[channel][k] - center_advance);
		// A bin that sits off its centre is sharpened by the same ratio the mapping
		// applies to the centre, so a pitch shift keeps the exact input frequency
		// instead of shifting it by the raw deviation.
		let ratio = if self.mapper.multiplicative() && bin_center_freq > 0.0 {
			mapped_freq / bin_center_freq
		} else {
			1.0
		};
		let propagated_phase = self.prev_synthesis_phase[channel][k]
			+ 2.0 * PI * mapped_freq * self.frame_hop as f32 / self.sample_rate as f32
			+ deviation * ratio;

		self.prev_analysis_phase[channel][k] = value.arg();

		let new_phase = self
			.mapper
			.synthesis_phase(bin_center_freq, value.arg(), propagated_phase);
		// Stored wrapped: only its sine and cosine are used, and an unwrapped f32
		// loses its low bits after a few minutes of frames.
		self.prev_synthesis_phase[channel][k] = wrap_phase(new_phase);

		// Place the bin at its nearest output bin and let the accumulated phase
		// carry the exact frequency. Splitting it across two bins with the same
		// phase would put two out-of-phase sinusoids into the same frame, which is
		// heard as rough noise.
		let new_idx =
			(mapped_freq / self.sample_rate as f32 * self.window_size as f32).round() as usize;

		if new_idx <= top {
			self.output_temp_buffer[channel][new_idx] += Complex::from_polar(magnitude, new_phase);
		}
	}

	fn process_inner(&mut self) {
		// Analyse every channel first: the mapping below is one pass over the bins
		// and it reads channel 0's magnitudes.
		for channel in 0..CHANNELS {
			for (i, value) in self.temp_buffer[channel].iter_mut().enumerate() {
				*value = Complex::new(
					window(self.window_size, i, self.window_offset, self.window_factor)
						* self.input_buffer[channel][i],
					0.0,
				);
				self.output_temp_buffer[channel][i] = Complex::ZERO;
			}

			self.fft
				.process_with_scratch(&mut self.temp_buffer[channel], &mut self.scratch);
		}

		let top = self.window_size / 2;

		for channel in 0..CHANNELS {
			self.output_temp_buffer[channel][0] = self.temp_buffer[channel][0];
			self.output_temp_buffer[channel][0].im = 0.0;
		}

		// Bin by bin: the mapping, then the phase question. The mapping is asked
		// once when the mapper is one mapping of the whole signal — a mapper carries
		// per-bin state, and asking it per channel ran that state twice a frame and
		// let the second channel overwrite what the first had smoothed. A mapper
		// that scatters the magnitudes opts out through per_channel: its draw is
		// part of each ear, and there the phase question is asked right after each
		// ear's own mapping, because a mapper's answer may depend on what the
		// mapping just said.
		let nyquist = self.sample_rate as f32 / 2.0;

		for k in 1..=top {
			let bin_center_freq = bin_frequencie(self.sample_rate, self.window_size, k);

			if self.mapper.per_channel() {
				for channel in 0..CHANNELS {
					self.mapper.set_channel(channel);
					let magnitude = self.temp_buffer[channel][k].norm();
					let (mapped_freq, mapped_magnitude) =
						self.mapper.map_frequency(bin_center_freq, magnitude);

					if mapped_freq < 0.0 || mapped_freq >= nyquist {
						continue;
					}

					let gain = if magnitude > 1e-9 {
						mapped_magnitude / magnitude
					} else {
						1.0
					};

					self.map_bin(channel, k, bin_center_freq, mapped_freq, gain, top);
				}
			} else {
				let magnitude = self.temp_buffer[0][k].norm();
				let (mapped_freq, mapped_magnitude) =
					self.mapper.map_frequency(bin_center_freq, magnitude);

				if mapped_freq < 0.0 || mapped_freq >= nyquist {
					continue;
				}

				let gain = if magnitude > 1e-9 {
					mapped_magnitude / magnitude
				} else {
					1.0
				};

				for channel in 0..CHANNELS {
					self.map_bin(channel, k, bin_center_freq, mapped_freq, gain, top);
				}
			}
		}

		for channel in 0..CHANNELS {
			self.output_temp_buffer[channel][top].im = 0.0;
			for i in 1..top {
				self.output_temp_buffer[channel][self.window_size - i] =
					self.output_temp_buffer[channel][i].conj();
			}

			self.ifft
				.process_with_scratch(&mut self.output_temp_buffer[channel], &mut self.scratch);

			for i in 0..self.window_size {
				self.output_buffer[channel][i] += self.output_temp_buffer[channel][i].re
					* window(self.window_size, i, self.window_offset, self.window_factor)
					/ self.window_size as f32
					* self.gain;
			}
		}
	}
}

impl<Mapper: FrequencyMapper + Send + Sync, const CHANNELS: usize> Effect<CHANNELS>
	for PhaseVocoder<Mapper, CHANNELS>
{
	fn clear_tail(&mut self) {
		// The analysis and synthesis rings, and the phase each bin was last seen
		// with: nothing else in the vocoder remembers a sound.
		for buffer in &mut self.input_buffer {
			buffer.clear();
		}

		for buffer in &mut self.output_buffer {
			buffer.clear();
		}

		for phases in &mut self.prev_analysis_phase {
			phases.fill(0.0);
		}

		for phases in &mut self.prev_synthesis_phase {
			phases.fill(0.0);
		}

		self.input_count = 0;
		self.output_count = 0;
	}

	fn delay(&self) -> usize {
		// The impulse test says the whole window: the frame is windowed in, added
		// to the output ring and only played out from its far end.
		self.window_size
	}

	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"Frequency Mapper(Phase Vocoder)"
	}

	fn process(
		&mut self,
		samples: &mut [f32; CHANNELS],
		_: &[&[f32; CHANNELS]],
		_: &mut Box<dyn crate::ProcessContext>,
	) {
		for (i, sample) in samples.iter_mut().enumerate() {
			self.input_buffer[i].push(*sample);
			*sample = self.output_buffer[i][self.output_count] * 4.0;
		}

		self.output_count = (self.output_count + 1) % self.output_buffer[0].capacity();
		self.input_count += 1;

		if self.input_count >= self.frame_hop {
			for buffer in self.output_buffer.iter_mut() {
				buffer.extend_defaults(self.frame_hop);
			}
			self.input_count -= self.frame_hop;
			self.output_count = (self.output_count + self.output_buffer[0].capacity()
				- self.frame_hop)
				% self.output_buffer[0].capacity();
			self.process_inner();
		}
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		use crate::tools::ui_tools::gain_ui;
		use egui::*;

		self.mapper.demo_ui(ui, format!("{}_mapper", id_prefix));

		let window_size_backup = usize::BITS - self.window_size.leading_zeros();
		let mut window_size = window_size_backup;
		ui.add(
			Slider::new(&mut window_size, 7..=12)
				.text("Window Size")
				.custom_formatter(|val, _| {
					let size = 2usize.pow(val as u32);
					format!("{}", size)
				}),
		);

		if window_size_backup != window_size {
			let _ = self.renew_window_size(2usize.pow(window_size));
		}

		ui.add(Slider::new(&mut self.window_factor, 0.0..=1.0).text("Window Factor"));
		ui.add(Slider::new(&mut self.window_offset, 0..=4096).text("Window Offset"));
		gain_ui(ui, &mut self.gain, None, false);
	}
}

/// A pitch shifter frequency mapper.
#[derive(Parameters)]
pub struct PitchShift {
	/// Shift amount in ratio.
	#[range(min = 0.25, max = 4.0)]
	#[logarithmic]
	pub shift: f32,
}

impl FrequencyMapper for PitchShift {
	fn map_frequency(&mut self, frequency: f32, amplitude: f32) -> (f32, f32) {
		let new_freq = frequency * self.shift;
		(new_freq, amplitude)
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, _: String) {
		use egui::*;

		ui.add(
			Slider::new(&mut self.shift, 0.25..=4.0)
				.text("Pitch Shift")
				.logarithmic(true),
		);
	}
}

impl Default for PitchShift {
	fn default() -> Self {
		Self { shift: 1.0 }
	}
}

#[derive(Default)]
/// A frequency shifter frequency mapper.
#[derive(Parameters)]
pub struct FreqShift {
	/// Shift amount in Hz.
	#[range(min = -2000.0, max = 2000.0)]
	#[unit(hertz)]
	pub freq: f32,
}

impl FrequencyMapper for FreqShift {
	fn map_frequency(&mut self, frequency: f32, amplitude: f32) -> (f32, f32) {
		let new_freq = frequency + self.freq;
		(new_freq, amplitude)
	}

	/// Every bin moves by the same number of hertz, so a partial's deviation from
	/// its centre moves with it unchanged.
	fn multiplicative(&self) -> bool {
		false
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, _: String) {
		use egui::*;

		ui.add(Slider::new(&mut self.freq, -2000.0..=2000.0).text("Frequency Shift"));
	}
}

/// A frequency mapper that shifts every bin around an anchor frequency.
///
/// A bin at `f` is moved to `f * shift + anchor * (1 - shift)`: the anchor
/// keeps its frequency while everything else is transposed around it, so a
/// note sitting on the anchor stays in tune while the rest of the sound drifts
/// away from it. This is the mapping behind the `i_am_unstablizer` plug-in.
#[derive(Parameters)]
pub struct NoteAnchoredShift {
	/// The shift amount, as a frequency ratio.
	#[range(min = 0.25, max = 4.0)]
	#[logarithmic]
	pub shift: f32,
	/// The frequency that keeps its pitch, in Hz.
	#[range(min = 20.0, max = 20000.0)]
	#[logarithmic]
	#[unit(hertz)]
	pub anchor: f32,
	/// Whether the mapping is bypassed, leaving every bin where it is.
	///
	/// The unstablizer sets this while its note port is on and no note has ever
	/// arrived: with no anchor to hold there is nothing to warp around, and the
	/// anchor setting belongs to the other mode.
	#[skip]
	pub neutral: bool,
}

impl Default for NoteAnchoredShift {
	fn default() -> Self {
		Self {
			shift: 1.0,
			anchor: 440.0,
			neutral: false,
		}
	}
}

impl FrequencyMapper for NoteAnchoredShift {
	fn map_frequency(&mut self, frequency: f32, amplitude: f32) -> (f32, f32) {
		if self.neutral {
			return (frequency, amplitude);
		}

		let new_freq = frequency * self.shift + self.anchor * (1.0 - self.shift);
		(new_freq, amplitude)
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, _: String) {
		use egui::*;

		ui.add(
			Slider::new(&mut self.shift, 0.25..=4.0)
				.text("Shift")
				.logarithmic(true),
		);
		ui.add(
			Slider::new(&mut self.anchor, 20.0..=20000.0)
				.text("Anchor (Hz)")
				.logarithmic(true),
		);
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::Effect;
	use std::sync::atomic::{AtomicUsize, Ordering};

	/// A mapper that counts how often it is asked for a bin.
	struct Counting {
		calls: std::sync::Arc<AtomicUsize>,
	}

	impl crate::prelude::Parameters for Counting {
		fn get_parameters(&self) -> Vec<crate::prelude::Parameter> {
			Vec::new()
		}

		fn set_parameter(&mut self, _: &str, _: crate::prelude::SetValue) -> bool {
			false
		}
	}

	impl FrequencyMapper for Counting {
		fn map_frequency(&mut self, frequency: f32, amplitude: f32) -> (f32, f32) {
			self.calls.fetch_add(1, Ordering::Relaxed);

			(frequency, amplitude)
		}
	}

	/// The mapping runs once per bin per frame, not once per channel. A stereo
	/// vocoder used to smooth every spectral gain twice a frame and let the second
	/// channel overwrite what the first had just smoothed.
	#[test]
	fn a_stereo_vocoder_maps_each_bin_once() {
		let calls = std::sync::Arc::new(AtomicUsize::new(0));
		let window_size = 2_048;
		let hop = window_size / OVERLAP_RATIO;
		let frames = 4;
		let mut vocoder: PhaseVocoder<Counting, 2> = PhaseVocoder::new(
			Counting {
				calls: calls.clone(),
			},
			window_size,
			48_000,
		);
		let mut context: Box<dyn crate::ProcessContext> = Box::new(());

		for _ in 0..hop * frames {
			let mut frame = [0.25_f32, 0.25];

			vocoder.process(&mut frame, &[], &mut context);
		}

		let mapped = calls.load(Ordering::Relaxed);
		let expected = (window_size / 2) * frames;

		assert_eq!(
			mapped, expected,
			"the mapping ran {mapped} times for {frames} stereo frames"
		);
	}

	/// A mapper that draws per channel: it records the ear it was asked for and
	/// answers with a gain that depends on it.
	struct PerEar {
		calls: std::sync::Arc<AtomicUsize>,
		ears: std::sync::Arc<std::sync::Mutex<Vec<usize>>>,
		channel: usize,
	}

	impl crate::prelude::Parameters for PerEar {
		fn get_parameters(&self) -> Vec<crate::prelude::Parameter> {
			Vec::new()
		}

		fn set_parameter(&mut self, _: &str, _: crate::prelude::SetValue) -> bool {
			false
		}
	}

	impl FrequencyMapper for PerEar {
		fn map_frequency(&mut self, frequency: f32, _: f32) -> (f32, f32) {
			self.calls.fetch_add(1, Ordering::Relaxed);
			self.ears.lock().expect("ears").push(self.channel);

			(frequency, 1.0 + 0.5 * self.channel as f32)
		}

		fn per_channel(&self) -> bool {
			true
		}

		fn set_channel(&mut self, channel: usize) {
			self.channel = channel;
		}
	}

	/// A per-ear mapper is asked for each channel and told which one: the two ears
	/// get their own answers.
	#[test]
	fn a_per_ear_mapper_is_asked_for_each_channel() {
		let calls = std::sync::Arc::new(AtomicUsize::new(0));
		let ears = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
		let window_size = 2_048;
		let hop = window_size / OVERLAP_RATIO;
		let frames = 4;
		let mut vocoder: PhaseVocoder<PerEar, 2> = PhaseVocoder::new(
			PerEar {
				calls: calls.clone(),
				ears: ears.clone(),
				channel: 0,
			},
			window_size,
			48_000,
		);
		let mut context: Box<dyn crate::ProcessContext> = Box::new(());

		for _ in 0..hop * frames {
			let mut frame = [0.25_f32, 0.25];

			vocoder.process(&mut frame, &[], &mut context);
		}

		let expected = (window_size / 2) * frames * 2;

		assert_eq!(
			calls.load(Ordering::Relaxed),
			expected,
			"the mapper was not asked once per ear"
		);

		let ears = ears.lock().expect("ears");

		assert!(
			ears.iter().step_by(2).all(|ear| *ear == 0),
			"the left ear was not asked first"
		);
		assert!(
			ears.iter().skip(1).step_by(2).all(|ear| *ear == 1),
			"the right ear was not asked second"
		);
	}

	/// A mapper that leaves the spectrum alone, so the output should be the input.
	#[derive(i_am_dsp_derive::Parameters)]
	struct Identity {
		#[range(min = 0.0, max = 1.0)]
		keep_phase: f32,
	}

	impl FrequencyMapper for Identity {
		fn map_frequency(&mut self, frequency: f32, amplitude: f32) -> (f32, f32) {
			(frequency, amplitude)
		}

		fn synthesis_phase(&mut self, _: f32, analysis_phase: f32, propagated_phase: f32) -> f32 {
			if self.keep_phase > 0.5 {
				analysis_phase
			} else {
				propagated_phase
			}
		}

		#[cfg(feature = "real_time_demo")]
		fn demo_ui(&mut self, _: &mut egui::Ui, _: String) {}
	}

	fn root_mean_square(samples: &[f32]) -> f32 {
		(samples.iter().map(|sample| sample * sample).sum::<f32>() / samples.len() as f32).sqrt()
	}

	fn pass_through_gain(keep_phase: bool, window_factor: f32) -> f32 {
		let sample_rate = 48000;
		let window_size = 2048;
		let mut vocoder: PhaseVocoder<Identity, 1> = PhaseVocoder::new(
			Identity {
				keep_phase: if keep_phase { 1.0 } else { 0.0 },
			},
			window_size,
			sample_rate,
		);
		vocoder.window_factor = window_factor;

		let total = window_size * 8;
		let mut input = vec![0.0; total];
		let mut output = vec![0.0; total];
		let mut context: Box<dyn crate::ProcessContext> = Box::new(());

		for i in 0..total {
			let sample = (2.0 * PI * 1000.0 * i as f32 / sample_rate as f32).sin();
			input[i] = sample;
			let mut frame = [sample];
			vocoder.process(&mut frame, &[], &mut context);
			output[i] = frame[0];
		}

		// The first frames are still filling the buffers.
		let skip = window_size * 4;
		root_mean_square(&output[skip..]) / root_mean_square(&input[skip..])
	}

	/// A mapper that only changes magnitudes has to keep the phase it measured,
	/// and then the frames add back up to exactly the overlap add gain.
	#[test]
	fn a_kept_phase_adds_back_up_to_the_overlap_gain() {
		for window_factor in [0.0, 0.25, 0.54, 0.75, 1.0] {
			let gain = pass_through_gain(true, window_factor);
			let expected = overlap_add_gain(window_factor);
			assert!(
				(gain - expected).abs() < expected * 0.01,
				"window factor {window_factor}: measured {gain}, expected {expected}",
			);
		}
	}

	/// The propagated phase now accumulates per bin with the input's phase
	/// deviation, so a mapper that leaves the bins where they are also adds back
	/// up instead of beating against the analysis phase.
	#[test]
	fn the_propagated_phase_also_reconstructs_a_pass_through() {
		for window_factor in [0.0, 0.25, 0.54, 0.75, 1.0] {
			let gain = pass_through_gain(false, window_factor);
			let expected = overlap_add_gain(window_factor);
			assert!(
				(gain - expected).abs() < expected * 0.01,
				"window factor {window_factor}: measured {gain}, expected {expected}",
			);
		}
	}

	/// The vocoder's own latency, which `delay()` reports to the host: an impulse
	/// comes out this many samples later.
	#[test]
	fn the_reported_latency_is_where_the_impulse_lands() {
		let sample_rate = 48_000;
		let window_size = 2_048;
		let mut vocoder: PhaseVocoder<Identity, 1> =
			PhaseVocoder::new(Identity { keep_phase: 1.0 }, window_size, sample_rate);

		let total = window_size * 8;
		let mut output = vec![0.0_f32; total];
		let mut context: Box<dyn crate::ProcessContext> = Box::new(());

		for (index, out) in output.iter_mut().enumerate() {
			let mut frame = [if index == 0 { 1.0 } else { 0.0 }];

			vocoder.process(&mut frame, &[], &mut context);
			*out = frame[0];
		}

		let peak = output
			.iter()
			.enumerate()
			.fold((0usize, 0.0f32), |best, (index, value)| {
				if value.abs() > best.1 {
					(index, value.abs())
				} else {
					best
				}
			})
			.0;

		assert_eq!(
			peak,
			vocoder.delay(),
			"the impulse lands at {peak}, delay() says {}",
			vocoder.delay()
		);
	}
}
