//! This is a simple dsp library for real-time audio processing.

#![warn(missing_docs)]

use std::any::Any;

use crate::prelude::{Parameter, Parameters};

extern crate self as i_am_dsp;

#[cfg(feature = "real_time_demo")]
pub mod real_time_demo;

pub mod parameters;

pub mod effects;
pub mod generators;
pub mod prelude;
pub mod processor;
pub mod tools;

#[cfg(any(test, feature = "testing"))]
pub mod test_support;

pub use processor::{GeneratorEffect, Message, Processor};

#[doc(hidden)]
pub use phf;

/// Turns on flush to zero and denormals are zero for the calling thread.
///
/// Anything that decays, like a reverb tail or the output of a convolution,
/// walks through the subnormal range on its way to silence, and on x86 every
/// operation on a subnormal costs an order of magnitude more than a normal
/// one: a convolution measured 29 times slower when it was fed subnormals.
/// An audio thread should call this once before it starts rendering. It is a
/// no-op on targets that have no such control register.
#[cfg(target_arch = "x86_64")]
pub fn enable_flush_to_zero() {
	/// Flush to zero.
	const FLUSH_TO_ZERO: u32 = 1 << 15;
	/// Denormals are zero.
	const DENORMALS_ARE_ZERO: u32 = 1 << 6;

	// The intrinsics that read and write the control register are deprecated,
	// so it is touched directly. An asm block without 'nomem' is assumed to
	// read and write memory, so the local is reloaded as it should be.
	unsafe {
		let mut control: u32 = 0;
		core::arch::asm!(
			"stmxcsr [{}]",
			in(reg) core::ptr::addr_of_mut!(control),
			options(nostack, preserves_flags)
		);
		control |= FLUSH_TO_ZERO | DENORMALS_ARE_ZERO;
		core::arch::asm!(
			"ldmxcsr [{}]",
			in(reg) core::ptr::addr_of!(control),
			options(nostack, preserves_flags)
		);
	}
}

/// Turns on flush to zero and denormals are zero for the calling thread.
///
/// On this target the mode lives in the floating point control register, and
/// setting it also makes denormal inputs read as zero, which is the same
/// behaviour as the x86 control register above.
#[cfg(target_arch = "aarch64")]
pub fn enable_flush_to_zero() {
	/// Flush to zero.
	const FLUSH_TO_ZERO: u64 = 1 << 24;

	unsafe {
		let mut control: u64 = 0;
		core::arch::asm!(
			"mrs {}, fpcr",
			out(reg) control,
			options(nomem, nostack, preserves_flags)
		);
		control |= FLUSH_TO_ZERO;
		core::arch::asm!(
			"msr fpcr, {}",
			in(reg) control,
			options(nomem, nostack, preserves_flags)
		);
	}
}

/// Turns on flush to zero for the calling thread.
///
/// This target has no control register this library knows about, so nothing
/// has to be done: the behaviour is defined by the platform.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub fn enable_flush_to_zero() {}

// /// re-export lazy_static for derive macro
// ///
// /// See https://crates.io/crates/lazy_static for more information.
// pub use lazy_static::lazy_static;

/// Main trait for effects.
pub trait Effect<const CHANNELS: usize = 2>: Send + Sync + Parameters {
	/// Process the given samples.
	///
	/// `samples` is the input and output buffer, user should modify it in place.
	/// `other` contains other input buffers, you may use it to imply effect like sidechain.
	/// `process_context` contains information about the process, like sample rate, tempo, etc.
	fn process(
		&mut self,
		samples: &mut [f32; CHANNELS],
		other: &[&[f32; CHANNELS]],
		process_context: &mut Box<dyn ProcessContext>,
	);

	/// Returns the delay of the effect in samples.
	fn delay(&self) -> usize;

	/// Whether a block that starts like this one would come out silent.
	///
	/// The wrapper skips the DSP for a block when no event arrives, the input carries no
	/// signal, and this says there is nothing left to hear. That makes it a promise, not a
	/// hint: an effect that says yes and has a tail -- a reverb still ringing, a delay still
	/// repeating -- cuts the tail off. The default is to run, because a wrong yes is silent
	/// and a wrong no only costs time.
	///
	/// `input_is_silent` is the wrapper's answer for this block, not a guess: every input
	/// channel the plug-in has, including a sidechain, is exactly zero.
	fn is_idle(&self, input_is_silent: bool) -> bool {
		let _ = input_is_silent;

		false
	}

	/// The note mask this effect is tuning to, when it follows the host's notes.
	///
	/// A host draws it to show which notes an autotune may sing. An effect that
	/// does not follow notes returns `None`, which is also what a page shows as
	/// "no live notes".
	fn allowed_notes(&self) -> Option<u16> {
		None
	}

	/// The three gain-reduction values an OTT-style card draws, in dB.
	fn gain_reduction(&self) -> Option<[f32; 3]> {
		None
	}

	/// The band envelopes a vocoder-style card draws: how many bands, and the
	/// input and output level of each, written into the slices.
	fn band_meters(&self, input: &mut [f32], output: &mut [f32]) -> usize {
		let _ = (input, output);
		0
	}

	/// Drops the effect's stored history, so a reverb or delay tail stops now.
	///
	/// Most effects have no tail; the ones that do override this. It runs on the
	/// audio thread, so it must only clear state that is already allocated.
	fn clear_tail(&mut self) {}

	/// Tells the effect the note the next one should glide from.
	///
	/// A voice that is rebuilt for every note — the patcher does that — has no memory
	/// of the note before it, so the caller primes the instance it is about to start.
	/// An effect that does not glide ignores this, which is why it defaults to nothing.
	fn glide_from(&mut self, _channel: u8, _note: usize) {}

	/// Returns the name of the effect.
	///
	/// Used to identify the effect in the real-time demo.
	#[cfg(feature = "real_time_demo")]
	#[cfg_attr(docsrs, doc(cfg(feature = "real_time_demo")))]
	fn name(&self) -> &str {
		"Unnamed"
	}

	#[cfg(feature = "real_time_demo")]
	#[cfg_attr(docsrs, doc(cfg(feature = "real_time_demo")))]
	/// Real time demo UI for the effect
	///
	/// By default, it just shows a label with the name of the effect.
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		let _ = id_prefix;
		ui.label("nothing");
	}
}

/// Main trait for generators.
pub trait Generator<const CHANNELS: usize = 2>: Send + Sync + Parameters {
	/// Generate a new sample.
	///
	/// `process_context` contains information about the process, like sample rate, tempo, etc.
	fn generate(&mut self, process_context: &mut Box<dyn ProcessContext>) -> [f32; CHANNELS];

	/// Whether there is anything left to play.
	///
	/// A generator makes its own sound, so the input says nothing about it: this is the
	/// voice list being empty, asked before a block instead of per sample. The wrapper
	/// skips the whole block when it says yes and no note arrives, which is why a wrong
	/// yes is a note that never sounds.
	fn is_idle(&self) -> bool {
		false
	}

	/// Tells the generator the note the next one should glide from.
	///
	/// The patcher builds a fresh voice for every note, so the envelope inside it
	/// cannot remember the note before it; the caller primes the new instance with
	/// the note the slide starts from. A generator that does not glide ignores this.
	fn glide_from(&mut self, _channel: u8, _note: usize) {}

	#[cfg(feature = "real_time_demo")]
	#[cfg_attr(docsrs, doc(cfg(feature = "real_time_demo")))]
	/// Returns the name of the generator.
	///
	/// Used to identify the generator in the real-time demo.
	fn name(&self) -> &str {
		"Unnamed"
	}

	#[cfg(feature = "real_time_demo")]
	#[cfg_attr(docsrs, doc(cfg(feature = "real_time_demo")))]
	/// Real time demo UI for the generator.
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		let _ = id_prefix;
		ui.label("nothing");
	}
}

impl<const CHANNELS: usize, T: Effect<CHANNELS>> Effect<CHANNELS> for Vec<T> {
	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"Anonymous Effect Chain"
	}

	fn clear_tail(&mut self) {
		for effect in self.iter_mut() {
			effect.clear_tail();
		}
	}

	fn delay(&self) -> usize {
		self.iter().map(|effect| effect.delay()).sum()
	}

	fn is_idle(&self, input_is_silent: bool) -> bool {
		// An empty chain passes the signal through, so it is never idle: claiming
		// otherwise lets the wrapper skip a block it should have played.
		!self.is_empty() && self.iter().all(|effect| effect.is_idle(input_is_silent))
	}

	fn process(
		&mut self,
		samples: &mut [f32; CHANNELS],
		other: &[&[f32; CHANNELS]],
		process_context: &mut Box<dyn ProcessContext>,
	) {
		for effect in self {
			effect.process(samples, other, process_context);
		}
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		for (i, effect) in self.iter_mut().enumerate() {
			let effect_id = format!("{}_effect_{}", id_prefix, i);
			ui.collapsing(effect_id.clone(), |ui| {
				effect.demo_ui(ui, effect_id);
			});
		}
	}
}

impl<const CHANNELS: usize> Parameters for Vec<Box<dyn Effect<CHANNELS>>> {
	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, identifier: &str, value: prelude::SetValue) -> bool {
		// "3.cutoff": the chain's index, a dot, then the effect's own identifier.
		// The host calls this per parameter per block, so it neither allocates a
		// Vec and a String here nor panics on an id it does not know.
		let Some((index, rest)) = identifier.split_once('.') else {
			return false;
		};

		let Ok(index) = index.parse::<usize>() else {
			return false;
		};

		self.get_mut(index)
			.is_some_and(|effect| effect.set_parameter(rest, value))
	}
}

impl<const CHANNELS: usize> Effect<CHANNELS> for Vec<Box<dyn Effect<CHANNELS>>> {
	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"Anonymous Effect Chain"
	}

	fn clear_tail(&mut self) {
		for effect in self.iter_mut() {
			effect.clear_tail();
		}
	}

	fn delay(&self) -> usize {
		self.iter().map(|effect| effect.delay()).sum()
	}

	fn is_idle(&self, input_is_silent: bool) -> bool {
		!self.is_empty() && self.iter().all(|effect| effect.is_idle(input_is_silent))
	}

	fn process(
		&mut self,
		samples: &mut [f32; CHANNELS],
		other: &[&[f32; CHANNELS]],
		process_context: &mut Box<dyn ProcessContext>,
	) {
		for effect in self {
			effect.process(samples, other, process_context);
		}
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		for (i, effect) in self.iter_mut().enumerate() {
			let effect_id = format!("{}_effect_{}", id_prefix, i);
			ui.collapsing(effect_id.clone(), |ui| {
				effect.demo_ui(ui, effect_id);
			});
		}
	}
}

impl<const CHANNELS: usize> Generator<CHANNELS> for () {
	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"Null Generator"
	}

	fn generate(&mut self, _: &mut Box<dyn ProcessContext>) -> [f32; CHANNELS] {
		[0.0; CHANNELS]
	}

	fn is_idle(&self) -> bool {
		true
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		let _ = (ui, id_prefix);
	}
}

impl<const CHANNELS: usize> Effect<CHANNELS> for () {
	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"Null Effect"
	}

	fn delay(&self) -> usize {
		0
	}

	fn is_idle(&self, input_is_silent: bool) -> bool {
		input_is_silent
	}

	fn process(
		&mut self,
		samples: &mut [f32; CHANNELS],
		other: &[&[f32; CHANNELS]],
		_: &mut Box<dyn ProcessContext>,
	) {
		let _ = (samples, other);
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		let _ = (ui, id_prefix);
	}
}

/// Main trait for process context.
pub trait ProcessContext: Any {
	/// Returns the process infos.
	fn infos(&self) -> &ProcessInfos;
	/// Returns the next note event in the process.
	///
	/// this is useful for midi processing.
	fn next_event(&mut self) -> Option<NoteEvent>;
	/// Send a note event to the process.
	///
	/// This may be used for midi effects.
	fn send_event(&mut self, event: NoteEvent);
	/// Returns the note events sent to the process, but not consumed them.
	fn events(&self) -> &[NoteEvent];
	/// Clear all note events in the process.
	fn clear_events(&mut self);

	/// Starts the block's events over for the node about to run.
	///
	/// One note can have more than one listener in a patch: a generator plays it,
	/// and an effect after it follows the same note to hold something in tune. A
	/// context hands its events to one node at a time, so a consumer that has
	/// already read them would leave the next one with silence. The engine calls
	/// this before each node; a context that reads from a cursor starts it over.
	/// The default does nothing, which is right for a context with one reader.
	fn rewind_events(&mut self) {}

	/// Tells the context which sample of the current block is about to be rendered.
	///
	/// The process loop calls this once per sample, before handing the context to an
	/// effect, so a context that knows the musical timeline can publish a sample-accurate
	/// [`ProcessInfos::position_beats`]: an effect is only handed the context, never a
	/// sample offset, so without this it could not tell where inside the block it is.
	///
	/// Contexts with no timeline keep the default no-op, and the position stays [`None`].
	fn set_sample_offset(&mut self, _sample_offset: usize) {}

	/// Which sample of the current block the process is about to render.
	///
	/// The process loop sets this once per sample, so a processor that is handed one
	/// sample at a time can tell the top of a block from the middle of one. A context
	/// that does not say keeps zero, which reads as "always the top of a block" -- the
	/// safe answer for anything that does its work once per block.
	fn sample_offset(&self) -> usize {
		0
	}

	/// Whether the process should stop immediately or not.
	fn should_stop(&self) -> bool {
		self.events().contains(&NoteEvent::ImmediateStop)
	}
}

lazy_static::lazy_static! {
	static ref DEFAULT_PROCESS_INFO: ProcessInfos = ProcessInfos::default();
}

impl ProcessContext for () {
	fn infos(&self) -> &ProcessInfos {
		&DEFAULT_PROCESS_INFO
	}

	fn next_event(&mut self) -> Option<NoteEvent> {
		None
	}

	fn send_event(&mut self, _: NoteEvent) {}

	fn clear_events(&mut self) {}

	fn events(&self) -> &[NoteEvent] {
		&[]
	}
}

impl<T: ProcessContext> ProcessContext for Box<T> {
	fn infos(&self) -> &ProcessInfos {
		self.as_ref().infos()
	}

	fn next_event(&mut self) -> Option<NoteEvent> {
		self.as_mut().next_event()
	}

	fn send_event(&mut self, event: NoteEvent) {
		self.as_mut().send_event(event)
	}

	fn clear_events(&mut self) {
		self.as_mut().clear_events()
	}

	fn rewind_events(&mut self) {
		self.as_mut().rewind_events()
	}

	fn events(&self) -> &[NoteEvent] {
		self.as_ref().events()
	}

	fn set_sample_offset(&mut self, sample_offset: usize) {
		self.as_mut().set_sample_offset(sample_offset)
	}

	fn sample_offset(&self) -> usize {
		self.as_ref().sample_offset()
	}

	fn should_stop(&self) -> bool {
		self.as_ref().should_stop()
	}
}

#[derive(Clone, Debug, PartialEq, Default)]
#[non_exhaustive]
/// Information about the process in current frame.
pub struct ProcessInfos {
	/// Whether the process info is trustable or not.
	///
	/// If it's not trustable, the user shouldn't rely the info on it,
	pub trustable: bool,
	/// The sample rate of the process.
	pub sample_rate: usize,
	/// Whether the host is playing or not.
	pub playing: bool,
	/// The tempo of the process.
	pub tempo: Option<f32>,
	/// The song position in quarter-note beats, at the sample being rendered.
	///
	/// This is the field to sync to. A context that knows the timeline advances it once per
	/// sample, so it is sample-accurate inside a block, and it is re-anchored whenever the
	/// host reports a transport change, so a seek or a loop wrap is picked up instead of
	/// accumulating drift.
	///
	/// It is [`None`] when there is nothing to sync to: no host transport, or a transport
	/// with no beat timeline. It can move *backwards* (the host sought or looped), so an
	/// effect that tracks a phase has to cope with a jump rather than assume it only grows.
	///
	/// The position is `f64` on purpose: an `f32` beat count loses the sub-millisecond
	/// resolution long before a song ends.
	pub position_beats: Option<f64>,
	/// The song position in beats, as a lossy `f32`.
	///
	/// A legacy view of [`Self::position_beats`], kept in step with it for the effects that
	/// were written before the precise field existed. Prefer [`Self::position_beats`]: this
	/// one rounds (an `f32` beat count loses the sub-millisecond resolution long before a song
	/// ends), and it is only present when a context fills it.
	///
	/// The trunc part is current beat number.
	/// the fract part is how long have passed in the current beat(in percentage).
	#[deprecated(
		note = "use `position_beats`: it is `f64`, and it is the field the clock keeps sample-accurate"
	)]
	pub current_beat_number: Option<f32>,
	/// The time signature of the process.
	///
	/// The first element is the numerator, the second element is the denominator.
	pub time_signature: Option<(usize, usize)>,
	/// The current time of the process, in seconds.
	pub current_time: f32,
}

impl ProcessInfos {
	/// Create a new process infos with default values.
	pub fn new() -> Self {
		Self::default()
	}

	/// Sets the musical position, keeping the legacy [`Self::current_beat_number`] view in
	/// step so the two can never disagree.
	// The deprecated field is written on purpose: it exists so older readers keep working.
	#[allow(deprecated)]
	pub fn set_position_beats(&mut self, position_beats: Option<f64>) {
		self.position_beats = position_beats;
		self.current_beat_number = position_beats.map(|beats| beats as f32);
	}
}

// #[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
/// A note event that can be used to represent a midi event.
///
/// May change in the future.
pub enum NoteEvent {
	/// Note on event.
	NoteOn {
		/// the channel of the event.
		///
		/// in 0..16 for most cases.
		channel: u8,
		/// The pitch of the note.
		///
		/// in 0..128 for most cases, 60 = middle C.
		note: usize,
		/// The velocity of the note.
		///
		/// in 0.0..=1.0 for most cases.
		velocity: f32,
	},
	/// Note off event.
	NoteOff {
		/// the channel of the event.
		///
		/// in 0..16 for most cases.
		channel: u8,
		/// The pitch of the note.
		///
		/// in 0..128 for most cases, 60 = middle C.
		note: usize,
		/// The velocity of the note.
		///
		/// in 0.0..=1.0 for most cases.
		velocity: f32,
	},
	/// Stop note event.
	///
	/// If you receive this event, you should stop the note attached to it immediately.
	Stop {
		/// the channel of the event.
		channel: u8,
		/// The pitch of the note.
		note: usize,
	},
	/// Note end event.
	///
	/// This usually to be sent to the host by the plugin when the note is finished playing.
	NoteEnd {
		/// the channel of the event.
		channel: u8,
		/// The pitch of the note.
		note: usize,
	},
	/// Midi CC event.
	MidiCC {
		/// the channel of the event.
		///
		/// in 0..16 for most cases.
		channel: u8,
		/// The controller number.
		cc: u8,
		/// The value of the controller.
		value: f32,
	},
	/// Stop all sound event.
	///
	/// If you receive this event, you should stop all sound immediately.
	ImmediateStop,
}

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod flush_to_zero_tests {
	use super::enable_flush_to_zero;

	#[test]
	fn subnormals_are_flushed_to_zero() {
		enable_flush_to_zero();

		// A plain product of constants would be folded at compile time, and the compiler does not
		// model the control register, so both operands go through an opaque call.
		let half_of_the_smallest_normal =
			std::hint::black_box(f32::MIN_POSITIVE) * std::hint::black_box(0.5);

		assert_eq!(
			half_of_the_smallest_normal, 0.0,
			"flush to zero is not enabled"
		);
	}
}

const NOTE_NAMES: [&str; 12] = [
	"C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
];

/// Format a note number as a string.
pub fn format_note(note: usize) -> String {
	let note_index = note % 12;
	// Middle C is MIDI 60 and the books call it C4, so the octave count starts one
	// below the twelve-note groups.
	let octave = (note / 12) as isize - 1;
	format!("{}{}", NOTE_NAMES[note_index], octave)
}
