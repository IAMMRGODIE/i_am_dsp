//! A simple convolver implementation.

use std::{f32::consts::PI, ops::Range};

use i_am_dsp_derive::Parameters;
use wide::f32x4;

use crate::{Effect, ProcessContext, tools::ring_buffer::RingBuffer};

pub(crate) fn format_ir<const CHANNELS: usize>(ir: &[Vec<f32>; CHANNELS]) -> Vec<u8> {
	let samples: usize = ir.iter().map(Vec::len).sum();
	let mut bytes = Vec::with_capacity((samples + CHANNELS) * std::mem::size_of::<f32>());

	for channel in ir {
		for sample in channel {
			bytes.extend_from_slice(&sample.to_le_bytes());
		}
	}

	// The length rides at the end of the data, in the space a sample would take.
	for channel in ir.iter().rev() {
		bytes.extend_from_slice(&(channel.len() as u32).to_le_bytes());
	}

	bytes
}

pub(crate) fn parse_ir<const CHANNELS: usize>(data: Vec<u8>) -> [Vec<f32>; CHANNELS] {
	if data.is_empty() {
		panic!("Invalid data length");
	}

	assert_eq!(std::mem::size_of::<f32>(), 4);

	if !data.len().is_multiple_of(std::mem::size_of::<f32>()) {
		panic!("Invalid data length");
	}

	let mut ir_data: Vec<f32> = data
		.as_chunks::<{ std::mem::size_of::<f32>() }>()
		.0
		.iter()
		.map(|chunk| f32::from_le_bytes(*chunk))
		.collect();

	// let channels = ir_data.pop().expect("Invalid PCM data: missing channel count").to_bits() as usize;
	let mut data_len = [0usize; CHANNELS];

	for length in &mut data_len {
		*length = ir_data
			.pop()
			.expect("Invalid PCM data: missing channel length")
			.to_bits() as usize;
	}

	// The channels went in first to last, so they come back out of the end of the
	// stream in that order.
	let mut outputs: [Vec<f32>; CHANNELS] = core::array::from_fn(|_| Vec::new());

	for index in (0..CHANNELS).rev() {
		let start = ir_data.len().saturating_sub(data_len[index]);

		outputs[index] = ir_data.split_off(start);
	}

	outputs
}

#[derive(Debug, Clone)]
/// The mode to calculate the delay.
pub enum DelyaCaculateMode {
	/// Fixed delay
	Custom(usize),
	/// Threshold and min_consecutive
	Epsilon(f32, usize),
	/// Noise area, k value and min_consecutive
	Snr(Range<usize>, f32, usize),
	/// FIR filter, use (N - 1) / 2 as delay, N must be odd
	Fir,
}

impl Default for DelyaCaculateMode {
	fn default() -> Self {
		DelyaCaculateMode::Custom(0)
	}
}

impl DelyaCaculateMode {
	/// Calculate the delay based on the given mode and pcm data.
	///
	/// Panics
	/// 1. if the mode is `Fir` and the length of the IR is not odd.
	/// 2. pcm_data is empty.
	pub fn calculate_delay<const CHANNELS: usize>(&self, pcm_data: &[Vec<f32>; CHANNELS]) -> usize {
		match self {
			DelyaCaculateMode::Custom(delay) => *delay,
			DelyaCaculateMode::Epsilon(epsilon, min_consecutive) => {
				let mut consecutive_count = 0;
				let total_len = pcm_data[0].len();
				for i in 0..total_len {
					let sample = pcm_data
						.iter()
						.map(|x| x[i])
						.min_by_key(|float| (float.abs() * 1000.0) as usize)
						.unwrap_or(0.0);

					if sample.abs() > *epsilon {
						consecutive_count += 1;
						if consecutive_count >= *min_consecutive {
							return i - consecutive_count + 1;
						}
					} else {
						consecutive_count = 0;
					}
				}
				pcm_data.len()
			}
			DelyaCaculateMode::Snr(noise_area, k, min_consecutive) => {
				let total_len = pcm_data[0].len();
				let end = if noise_area.start >= pcm_data.len() {
					return 0;
				} else if noise_area.end > pcm_data.len() {
					pcm_data.len()
				} else {
					noise_area.end
				};
				let start = noise_area.start;

				if end - start <= 1 {
					return 0;
				}

				let avg = pcm_data
					.iter()
					.map(|inner| inner[start..end].iter().sum::<f32>() / (end - start) as f32)
					.min_by_key(|x| (x.abs() * 1000.0) as usize)
					.unwrap_or(0.0);

				let std = (pcm_data
					.iter()
					.map(|inner| {
						inner[start..end]
							.iter()
							.map(|&x| (x - avg).powi(2))
							.sum::<f32>()
							/ (end - start - 1) as f32
					})
					.min_by_key(|x| (x.abs() * 1000.0) as usize)
					.unwrap_or(0.0))
				.sqrt();

				let threshold_std = k * std;
				let mut consecutive_count = 0;
				for i in 0..total_len {
					let sample = pcm_data
						.iter()
						.map(|x| x[i])
						.min_by_key(|float| (float.abs() * 1000.0) as usize)
						.unwrap_or(0.0);

					if sample.abs() > threshold_std {
						consecutive_count += 1;
						if consecutive_count >= *min_consecutive {
							return i - consecutive_count + 1;
						}
					} else {
						consecutive_count = 0;
					}
				}
				pcm_data.len()
			}
			DelyaCaculateMode::Fir => {
				let n = pcm_data[0].len();
				assert!(n % 2 == 1, "The length of the IR must be odd");
				(n - 1) / 2
			}
		}
	}
}

/// The classical convolver, which is a FIR filter.
///
/// Note: The time complexity of this convolver is O(n*m), for o(l log l) implementation, see [`FftConvolver`].
#[derive(Parameters)]
pub struct Convolver<const CHANNELS: usize = 2> {
	#[persist(serialize = "format_ir", deserialize = "parse_ir")]
	ir: [Vec<f32>; CHANNELS],
	#[skip]
	history: [RingBuffer<f32>; CHANNELS],
	#[serde]
	delay: usize,

	#[cfg(feature = "real_time_demo")]
	#[skip]
	gui_state: (DelyaCaculateMode, Option<String>),

	#[cfg(feature = "real_time_demo")]
	#[skip]
	allow_change_ir: bool,

	#[skip]
	#[cfg(feature = "real_time_demo")]
	opened_file: Option<std::path::PathBuf>,
	#[cfg(feature = "real_time_demo")]
	#[skip]
	dialog: Option<egui_file::FileDialog>,
}

impl<const CHANNELS: usize> Convolver<CHANNELS> {
	/// Create a new convolver with the given IR and delta_caulate_mode.
	///
	/// # Panics
	///
	/// Panics if `CHANNELS` is 0.
	pub fn new(ir: [Vec<f32>; CHANNELS], delta_caulate_mode: &DelyaCaculateMode) -> Self {
		assert!(CHANNELS > 0, "CHANNELS must be greater than 0");
		let delay = delta_caulate_mode.calculate_delay(&ir);
		// The history has to hold the whole impulse response: tap k is the sample
		// from k samples ago. `delay` is only the offset this reports to the host,
		// and a mode that says zero would otherwise make a one-sample ring.
		let capacity = ir.iter().map(Vec::len).max().unwrap_or(0).max(1);
		let history = core::array::from_fn(|_| RingBuffer::new(capacity));
		Self {
			ir,
			history,
			delay,

			#[cfg(feature = "real_time_demo")]
			gui_state: (delta_caulate_mode.clone(), None),

			#[cfg(feature = "real_time_demo")]
			allow_change_ir: false,

			#[cfg(feature = "real_time_demo")]
			dialog: None,
			#[cfg(feature = "real_time_demo")]
			opened_file: None,
		}
	}

	/// Replace the IR.
	pub fn replace_ir(&mut self, ir: [Vec<f32>; CHANNELS], delta_caulate_mode: &DelyaCaculateMode) {
		self.delay = delta_caulate_mode.calculate_delay(&ir);
		self.history = core::array::from_fn(|_| RingBuffer::new(ir[0].len()));
		self.ir = ir;

		#[cfg(feature = "real_time_demo")]
		{
			self.gui_state.0 = delta_caulate_mode.clone();
		}
	}

	/// Recalculate the delay based on the given mode.
	pub fn recaculate_delay(&mut self, delta_caulate_mode: &DelyaCaculateMode) {
		self.delay = delta_caulate_mode.calculate_delay(&self.ir);

		#[cfg(feature = "real_time_demo")]
		{
			self.gui_state.0 = delta_caulate_mode.clone();
		}
	}

	/// Get the history of the convolver.
	pub fn get_history(&self) -> &[RingBuffer<f32>; CHANNELS] {
		&self.history
	}
}

impl<const CHANNELS: usize> Effect<CHANNELS> for Convolver<CHANNELS> {
	fn clear_tail(&mut self) {
		// The history is the whole of the convolver's state: it holds the tail of
		// the impulse response that has already gone past.
		for buffer in &mut self.history {
			buffer.clear();
		}
	}

	fn delay(&self) -> usize {
		self.delay
	}

	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"Convolver"
	}

	fn process(
		&mut self,
		samples: &mut [f32; CHANNELS],
		_: &[&[f32; CHANNELS]],
		_: &mut Box<dyn ProcessContext>,
	) {
		for (i, sample) in samples.iter_mut().enumerate() {
			self.history[i].push(*sample);
			*sample = 0.0;

			// Tap k is the sample from k samples ago, which the ring keeps at
			// `len - 1 - k`: its index 0 is the oldest. It used to read `len - k`,
			// so the whole response ran one sample late and backwards.
			let taps = self.ir[i].len().min(self.history[i].capacity());
			let mut j = 0;

			while j + 4 <= taps {
				let ir_samples = f32x4::from(&self.ir[i][j..j + 4]);
				let history_samples = f32x4::from([
					self.history[i][taps - 1 - j],
					self.history[i][taps - 2 - j],
					self.history[i][taps - 3 - j],
					self.history[i][taps - 4 - j],
				]);

				*sample += (ir_samples * history_samples).reduce_add();
				j += 4;
			}

			// The tail: fewer than four taps left, so the subtraction would go
			// below zero.
			while j < taps {
				*sample += self.ir[i][j] * self.history[i][taps - 1 - j];
				j += 1;
			}
		}
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		use crate::tools::pcm_data::PcmOutput;
		use crate::tools::pcm_data::load_from_file;
		use crate::tools::ui_tools::draw_waveform;
		use egui::*;

		let mut clear_error = false;
		if let Some(error) = self.gui_state.1.as_ref() {
			ui.colored_label(Color32::RED, error);

			if ui.button("clear error").clicked() {
				clear_error = true;
			}
		}

		if clear_error {
			self.gui_state.1 = None;
		}

		egui::Resize::default()
			.resizable([false, true])
			// .auto_sized()
			.min_width(ui.available_width())
			.max_width(ui.available_width())
			.id_salt(format!("{id_prefix}_convolver"))
			.show(ui, |ui| {
				let ir_ref = self
					.ir
					.iter()
					.map(|inner| inner.as_slice())
					.collect::<Vec<_>>();
				draw_waveform(ui, None, &ir_ref, &None, false, false);
			});

		ScrollArea::horizontal().show(ui, |ui| {
			ui.label(format!("Delay: {}", self.delay));
			ui.horizontal(|ui| {
				if ui
					.selectable_label(
						matches!(self.gui_state.0, DelyaCaculateMode::Custom(_)),
						"Fixed delay",
					)
					.clicked()
				{
					self.gui_state.0 = DelyaCaculateMode::Custom(self.delay);
					self.recaculate_delay(&DelyaCaculateMode::Custom(self.delay));
				}

				if ui
					.selectable_label(
						matches!(self.gui_state.0, DelyaCaculateMode::Epsilon(_, _)),
						"Threshold Method",
					)
					.clicked()
				{
					self.gui_state.0 = DelyaCaculateMode::Epsilon(0.01, 1);
					self.recaculate_delay(&DelyaCaculateMode::Epsilon(0.01, 1));
				}

				if ui
					.selectable_label(
						matches!(self.gui_state.0, DelyaCaculateMode::Snr { .. }),
						"SNR Method",
					)
					.clicked()
				{
					self.gui_state.0 = DelyaCaculateMode::Snr(0..10, 1.0, 1);
					self.recaculate_delay(&DelyaCaculateMode::Snr(0..10, 1.0, 1));
				}

				if ui
					.selectable_label(
						matches!(self.gui_state.0, DelyaCaculateMode::Fir),
						"FIR filter",
					)
					.clicked()
				{
					self.gui_state.0 = DelyaCaculateMode::Fir;
					self.recaculate_delay(&DelyaCaculateMode::Fir);
				}
			});
			ui.horizontal(|ui| match &mut self.gui_state.0 {
				DelyaCaculateMode::Custom(delay) => {
					ui.add(Slider::new(delay, 0..=self.ir[0].len()).text("Delay"));
				}
				DelyaCaculateMode::Epsilon(epsilon, min_consecutive) => {
					ui.add(Slider::new(epsilon, 0.0..=1.0).text("Epsilon"));
					ui.add(Slider::new(min_consecutive, 1..=10).text("Min consecutive"));
				}
				DelyaCaculateMode::Snr(noise_area, k, min_consecutive) => {
					ui.add(
						Slider::new(&mut noise_area.start, 0..=self.ir[0].len())
							.text("Noise start"),
					);
					ui.add(
						Slider::new(&mut noise_area.end, 0..=self.ir[0].len()).text("Noise end"),
					);
					ui.add(Slider::new(k, 0.0..=10.0).text("K"));
					ui.add(Slider::new(min_consecutive, 1..=10).text("Min consecutive"));
				}
				DelyaCaculateMode::Fir => {
					ui.label("FIR filter, Delay = (N - 1) / 2");
				}
			});
			ui.horizontal(|ui| {
				let mut path = None;

				if self.allow_change_ir {
					ui.input(|input| {
						path = input
							.raw
							.dropped_files
							.first()
							.map(|inner| inner.path().to_path_buf());
					});
				}

				if ui.button("replace ir").clicked() {
					use egui_file::FileDialog;
					use std::ffi::OsStr;

					let filter = Box::new({
						let ext = Some(OsStr::new("wav"));
						move |path: &std::path::Path| -> bool { path.extension() == ext }
					});
					let mut dialog = FileDialog::open_file().show_files_filter(filter);
					if let Some(opened_file) = &self.opened_file {
						dialog = dialog.initial_path(
							opened_file
								.parent()
								.map(|inner| inner.to_path_buf())
								.unwrap_or(std::path::PathBuf::from(".")),
						)
					}
					dialog.open();

					self.dialog = Some(dialog);
				}

				if let Some(dialog) = self.dialog.as_mut() {
					let dialog = dialog.show(ui.ctx());
					if dialog.selected() {
						path = dialog.path().map(|path| path.to_path_buf());
					}
				}

				if let Some(path) = path {
					if path
						.extension()
						.map(|ext| ext.to_string_lossy().to_lowercase() != "wav")
						.unwrap_or(true)
					{
						return;
					}

					self.opened_file = Some(path.clone());

					match load_from_file::<CHANNELS>(path) {
						Ok(PcmOutput { pcm_data, .. }) => {
							let delta_caculate_mode = self.gui_state.0.clone();
							self.replace_ir(pcm_data, &delta_caculate_mode);
						}
						Err(e) => {
							self.gui_state.1 = Some(format!("Error: {}", e));
						}
					}
				}
				if ui.button("hilbert transform").clicked() {
					self.gui_state.0 = DelyaCaculateMode::Fir;
					self.replace_ir(hilbert_transform(511), &DelyaCaculateMode::Fir);
				}
				if ui
					.selectable_label(self.allow_change_ir, "Allow Replace IR")
					.clicked()
				{
					self.allow_change_ir = !self.allow_change_ir;
				}
			});
		});
	}
}

/// Generate a Hilbert transform filter.
///
/// Panics if the length of the filter is not odd.
pub fn hilbert_transform<const CHANNELS: usize>(filter_len: usize) -> [Vec<f32>; CHANNELS] {
	assert!(filter_len % 2 == 1, "The length of the filter must be odd");

	let filter_delty = (filter_len - 1) / 2;
	let mut output = core::array::from_fn(|_| vec![0.0; filter_len]);

	for i in 0..filter_len {
		if i != filter_delty {
			let n_val = i as isize - filter_delty as isize;
			let sample = 2.0 / (PI * n_val as f32) * (PI * n_val as f32 / 2.0).sin().powi(2);
			for output_array in output.iter_mut().take(CHANNELS) {
				output_array[i] = sample;
			}
		}
	}

	// println!("{:?}", output[0]);

	output
}

mod fft;

pub use fft::FftConvolver;

/// Generate a convolve ir that does nothing.
pub fn convolve_identity<const CHANNELS: usize>(len: usize) -> [Vec<f32>; CHANNELS] {
	core::array::from_fn(|_| (0..len).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect())
}

#[cfg(test)]
mod tests {
	use super::*;

	fn pass(ir: [Vec<f32>; 1], input: &[f32]) -> Vec<f32> {
		let mut convolver = Convolver::<1>::new(ir, &DelyaCaculateMode::Custom(0));
		let mut context: Box<dyn ProcessContext> = Box::new(());

		input
			.iter()
			.map(|sample| {
				let mut frame = [*sample];

				convolver.process(&mut frame, &[], &mut context);
				frame[0]
			})
			.collect()
	}

	/// A one-tap IR of one passes the signal through: the first tap is the sample
	/// that just arrived, not the oldest one in the ring.
	#[test]
	fn a_unit_impulse_passes_the_signal_through() {
		let output = pass([vec![1.0]], &[1.0, 0.5, -0.25, 0.0]);

		assert!((output[0] - 1.0).abs() < 1e-6);
		assert!((output[1] - 0.5).abs() < 1e-6);
		assert!((output[2] + 0.25).abs() < 1e-6);
	}

	/// An impulse comes back as the IR itself, in order and one sample per tap.
	#[test]
	fn an_impulse_comes_back_as_the_impulse_response() {
		let output = pass([vec![0.5, 0.25, -0.125]], &[1.0, 0.0, 0.0, 0.0, 0.0]);

		assert!((output[0] - 0.5).abs() < 1e-6);
		assert!((output[1] - 0.25).abs() < 1e-6);
		assert!((output[2] + 0.125).abs() < 1e-6);
		assert!(output[3].abs() < 1e-6);
	}

	/// A payload round-trips with the channels in the order they went in.
	#[test]
	fn an_ir_payload_round_trips() {
		let ir: [Vec<f32>; 2] = [vec![0.0, 0.5], vec![0.25]];
		let bytes = format_ir(&ir);
		let back = parse_ir::<2>(bytes);

		assert_eq!(back[0], vec![0.0, 0.5]);
		assert_eq!(back[1], vec![0.25]);
	}
}
