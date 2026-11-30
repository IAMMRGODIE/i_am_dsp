//! The synthesizer products.
//!
//! An instrument is a plug-in with no audio input and a note input, and its face
//! is the same web faceplate the effects use: the parameter metadata is the whole
//! layout, and i_am_web_gui draws it. The one thing an instrument needs that an
//! effect does not is a preset: choosing an instrument has to move the other
//! controls as well, which a single parameter cannot do, so the editor answers the
//! preset choice itself before the generic command parser sees it.
//!
//! Each product lives in its own module; this one only keeps the body they share
//! and the names the bundle exports. The CLAP and VST3 entry points live in
//! i_am_synths_bundle, because clap_entry is a global symbol.

/// Implements the two traits every instrument forwards unchanged.
///
/// A product owns its window, its descriptor and its editor -- that is what it
/// is -- and keeps its `processor`, `scope` and `bypass` fields. The parameter
/// map a host reads and the note-to-sound path `play_synth` plays are the same
/// for all of them, so they are written here once. A product with a custom
/// parameter setter -- the drummer writes a kit's knobs when the kit changes --
/// takes `synth_processor!` alone and keeps its own `Parameters` impl.
///
/// The macro has to stay above the `mod` declarations: a `macro_rules!` is
/// visible only to the items that follow it.
macro_rules! synth_processor {
	($name:ident) => {
		impl i_am_dsp::Processor for $name {
			type Message = i_am_plugin::processor::EffectMessage;

			fn delay(&self) -> usize {
				i_am_dsp::Processor::delay(&self.processor)
			}

			/// A bypassed instrument has nothing to play either: the page would see a
			/// flat line, and that is what silence is.
			fn is_idle(&self, input_is_silent: bool) -> bool {
				self.bypass.load(std::sync::atomic::Ordering::Relaxed)
					|| i_am_dsp::Processor::is_idle(&self.processor, input_is_silent)
			}

			fn process(
				&mut self,
				samples: &mut [f32; 2],
				other: &[[f32; 2]],
				process_context: &mut Box<dyn i_am_dsp::ProcessContext>,
			) {
				$crate::play_synth(
					&mut self.processor,
					&self.scope,
					&self.bypass,
					samples,
					other,
					process_context,
				);
			}

			fn on_message(&self, message: Self::Message) {
				i_am_dsp::Processor::on_message(&self.processor, message);
			}

			fn glide_from(&mut self, channel: u8, note: usize) {
				i_am_dsp::Processor::glide_from(&mut self.processor, channel, note);
			}
		}
	};
}

macro_rules! synth_product {
	($name:ident) => {
		impl i_am_dsp::prelude::Parameters for $name {
			fn get_parameters(&self) -> Vec<i_am_dsp::prelude::Parameter> {
				self.processor.parameters()
			}

			fn set_parameter(
				&mut self,
				identifier: &str,
				value: i_am_dsp::prelude::SetValue,
			) -> bool {
				self.processor.set_parameter(identifier, value)
			}

			/// The parameters the instrument inside declares, which is where the
			/// `#[smooth]` attributes live.
			fn smoothed(&self) -> &'static [i_am_dsp::prelude::Smoothed] {
				i_am_dsp::prelude::Parameters::smoothed(&self.processor)
			}
		}

		synth_processor!($name);
	};
}

mod additive;
mod canvas;
mod drummer;
mod feed;
mod fitted;
mod sampler;
mod script;
mod shapes;
mod spectrum;
mod strings;

pub use additive::{AdditiveWeb, additive_faceplate};
pub use canvas::{CanvasHandle, CanvasOscillator, CanvasWeb, canvas_faceplate, canvas_shape};
pub use drummer::{DrummerHandle, DrummerWeb, faceplate as drummer_faceplate};
pub use feed::VoiceFeed;
pub use fitted::{FittedWeb, faceplate as fitted_faceplate};
pub use sampler::{
	SamplerWeb, edit_slices, generate_slices, import_sample, sample_preview, sampler_faceplate,
};
pub use script::{ScriptHandle, ScriptOscillator, ScriptWeb, script_faceplate};
pub use shapes::{ShapesWeb, edit_waves, import_waves, shapes_faceplate, waves_preview};
pub use spectrum::{SpectrumHandle, SpectrumWeb, spectrum_faceplate};
pub use strings::{StringWeb, faceplate};

use std::sync::atomic::Ordering;

use i_am_dsp::prelude::{ParamMap, Parameters, StringInstrument};
use i_am_dsp::{NoteEvent, ProcessContext, Processor};
use i_am_web_gui::Scope;

pub(crate) use i_am_web_gui::json_escape;

/// The body every instrument shares: the note badge, the bypass and the audio.
///
/// An instrument has nothing to pass through, so bypass is silence, and the scope
/// always sees silence as its input: the pictures draw the sound the voice made.
fn play_synth<P: Processor>(
	processor: &mut P,
	scope: &Scope,
	bypass: &std::sync::atomic::AtomicBool,
	samples: &mut [f32; 2],
	other: &[[f32; 2]],
	process_context: &mut Box<dyn ProcessContext>,
) {
	// The note badge: the page shows the note the host is playing.
	for event in process_context.events() {
		match event {
			NoteEvent::NoteOn { note, .. } => scope.set_note(*note as i32),
			NoteEvent::NoteOff { note, .. } | NoteEvent::Stop { note, .. } => {
				if scope.note() == *note as i32 {
					scope.set_note(-1);
				}
			}
			NoteEvent::ImmediateStop => scope.set_note(-1),
			_ => {}
		}
	}

	if bypass.load(Ordering::Relaxed) {
		*samples = [0.0; 2];
		scope.push_stereo([0.0; 2], [0.0; 2], 0.0);
		return;
	}

	Processor::process(processor, samples, other, process_context);

	scope.push_stereo([0.0; 2], *samples, 0.0);
}

/// Answers the preset choice before the generic parameter parser sees it.
///
/// The DSP follows the preset parameter every block, so it switches the string
/// and the body on its own, but the other controls are independent parameters:
/// loading a patch means moving all of them. The map is the shared state the page
/// and the audio thread both read, so writing them here is the whole operation.
fn apply_preset_command(map: &ParamMap, rate: usize, body: &str) -> bool {
	let Some(value) = body.strip_prefix("preset=") else {
		return false;
	};

	let Ok(index) = value.trim().parse::<i32>() else {
		return false;
	};

	apply_preset(map, rate, index);

	true
}

/// Moves every control to the preset's values, except the performance controls.
fn apply_preset(map: &ParamMap, rate: usize, index: i32) {
	let mut instrument = StringInstrument::new(rate);
	instrument.select_preset(index);

	for parameter in instrument.get_parameters() {
		// The transpose is a performance control, not part of an instrument; the
		// DSP's own preset loading leaves it alone and so does this.
		if parameter.identifier == "transpose" {
			continue;
		}

		let identifier = parameter.identifier;
		let value = parameter.value.to_set_value();
		map.set(&identifier, value, Ordering::Relaxed);
	}
}

#[cfg(test)]
mod tests;

#[cfg(test)]
/// A mono 16-bit WAV file, for the tests that import one.
///
/// Written out by hand because every reader in the workspace goes through
/// symphonia, which decodes but never encodes: a fixture is a header and the
/// samples, and the header is four small chunks.
pub(crate) fn wav(samples: &[f32], rate: u32) -> Vec<u8> {
	let data: Vec<u8> = samples
		.iter()
		.flat_map(|sample| ((sample.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes())
		.collect();

	let mut bytes = Vec::with_capacity(44 + data.len());

	bytes.extend_from_slice(b"RIFF");
	bytes.extend_from_slice(&((36 + data.len()) as u32).to_le_bytes());
	bytes.extend_from_slice(b"WAVEfmt ");
	bytes.extend_from_slice(&16u32.to_le_bytes());
	bytes.extend_from_slice(&1u16.to_le_bytes());
	bytes.extend_from_slice(&1u16.to_le_bytes());
	bytes.extend_from_slice(&rate.to_le_bytes());
	bytes.extend_from_slice(&(rate * 2).to_le_bytes());
	bytes.extend_from_slice(&2u16.to_le_bytes());
	bytes.extend_from_slice(&16u16.to_le_bytes());
	bytes.extend_from_slice(b"data");
	bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
	bytes.extend_from_slice(&data);

	bytes
}

/// Every product this crate exports, for the bundle crate that holds `clap_entry`.
///
/// The list lives here, next to the registrations, so adding a product is one
/// edit; the bundle stays separate because `clap_entry` is a global symbol and
/// this crate can be linked into another plug-in.
#[macro_export]
macro_rules! export_all {
	() => {
		i_am_plugin::export_plugin!(
			$crate::StringWeb,
			$crate::FittedWeb,
			$crate::ShapesWeb,
			$crate::AdditiveWeb,
			$crate::SpectrumWeb,
			$crate::ScriptWeb,
			$crate::CanvasWeb,
			$crate::DrummerWeb,
			$crate::SamplerWeb
		);
	};
}
