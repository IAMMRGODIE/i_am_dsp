//! The block the engine runs on, and the buffers between nodes.

use i_am_dsp::prelude::{NoteEvent, ProcessContext, ProcessInfos};

/// How many frames one process call covers.
pub const BLOCK: usize = 64;

/// A stereo block of audio, planar per channel.
#[derive(Clone, Copy)]
pub struct AudioBlock {
	/// How many frames are actually valid.
	pub frames: usize,
	/// Left and right.
	pub channels: [[f32; BLOCK]; 2],
}

impl AudioBlock {
	/// A silent block of the given length.
	pub fn silent(frames: usize) -> Self {
		Self {
			frames: frames.min(BLOCK),
			channels: [[0.0; BLOCK]; 2],
		}
	}

	/// Fills every frame with zero.
	pub fn clear(&mut self) {
		for channel in &mut self.channels {
			channel.fill(0.0);
		}
	}

	/// Adds another block into this one.
	pub fn add(&mut self, other: &Self) {
		let frames = self.frames.min(other.frames);

		for channel in 0..2 {
			for frame in 0..frames {
				self.channels[channel][frame] += other.channels[channel][frame];
			}
		}
	}

	/// Copies another block into this one.
	pub fn copy_from(&mut self, other: &Self) {
		let frames = self.frames.min(other.frames);
		self.frames = frames;

		for channel in 0..2 {
			self.channels[channel][..frames].copy_from_slice(&other.channels[channel][..frames]);
		}
	}

	/// One interleaved frame.
	#[inline]
	pub fn frame(&self, frame: usize) -> [f32; 2] {
		[self.channels[0][frame], self.channels[1][frame]]
	}
}

/// What travels along one edge.
///
/// The audio variant is much larger than the other two, but it is fixed-size
/// and stack-allocated: one buffer per port, created once when the engine is
/// built, so boxing it would only move the copy to the heap.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy)]
pub enum Buffer {
	/// A stereo audio block.
	Audio(AudioBlock),
	/// One control value for the whole block.
	Control(f32),
	/// Note events, which the context carries instead of the buffer.
	Midi,
}

impl Buffer {
	/// A silent buffer of the same kind.
	pub fn silent_of(self, frames: usize) -> Self {
		match self {
			Self::Audio(_) => Self::Audio(AudioBlock::silent(frames)),
			Self::Control(_) => Self::Control(0.0),
			Self::Midi => Self::Midi,
		}
	}

	/// Adds another buffer of the same kind.
	pub fn add(&mut self, other: &Self) {
		match (self, other) {
			(Self::Audio(into), Self::Audio(from)) => into.add(from),
			(Self::Control(into), Self::Control(from)) => *into += from,
			_ => {}
		}
	}

	/// The audio block inside, if this is one.
	pub fn audio(&self) -> Option<&AudioBlock> {
		match self {
			Self::Audio(block) => Some(block),
			_ => None,
		}
	}
}

/// What a node needs to know about one process call.
pub struct BlockContext {
	/// How many frames to write.
	pub frames: usize,
	/// The sample rate.
	pub rate: usize,
	/// A running block counter.
	pub block: u64,
	/// The note events of this block.
	pub events: Vec<NoteEvent>,
	/// The context a product effect is handed.
	pub context: Box<dyn ProcessContext>,
}

/// A process context for an effect that only needs the sample rate.
pub struct PatchContext {
	infos: ProcessInfos,
	events: Vec<NoteEvent>,
	/// How many of the block's events the node being processed has read.
	///
	/// A read is a cursor, not a take: a generator and the effect after it both
	/// listen to the same note, so the engine starts the cursor over per node
	/// instead of the first consumer eating the event for everyone.
	taken: usize,
	/// Which frame of the block is being processed.
	///
	/// A note belongs to the frame it arrives on, the way a host hands its events
	/// over, so a node that walks the block frame by frame sees it once. Without
	/// this a synth following the events starts a new voice on every frame of the
	/// block, which is sixty-four voices per note.
	sample: usize,
}

impl PatchContext {
	/// A context at the given rate.
	pub fn new(rate: usize) -> Self {
		let mut infos = ProcessInfos::new();
		infos.trustable = true;
		infos.sample_rate = rate;
		infos.playing = true;

		Self {
			infos,
			events: Vec::new(),
			taken: 0,
			sample: 0,
		}
	}

	/// The host's tempo and song position, for the sources that sync.
	pub fn set_transport(&mut self, tempo: Option<f32>, position_beats: Option<f32>) {
		self.infos.tempo = tempo;
		self.infos.position_beats = position_beats.map(|value| value as f64);
	}
}

impl ProcessContext for PatchContext {
	fn infos(&self) -> &ProcessInfos {
		&self.infos
	}

	fn next_event(&mut self) -> Option<NoteEvent> {
		if self.sample != 0 {
			return None;
		}

		let event = self.events.get(self.taken)?.clone();
		self.taken += 1;
		Some(event)
	}

	fn send_event(&mut self, event: NoteEvent) {
		self.events.push(event);
	}

	fn events(&self) -> &[NoteEvent] {
		if self.sample == 0 {
			&self.events[self.taken.min(self.events.len())..]
		} else {
			&[]
		}
	}

	fn clear_events(&mut self) {
		self.taken = self.events.len();
	}

	fn rewind_events(&mut self) {
		self.taken = 0;
		self.sample = 0;
	}

	fn set_sample_offset(&mut self, sample: usize) {
		self.sample = sample;
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn a_note() -> NoteEvent {
		NoteEvent::NoteOn {
			channel: 0,
			note: 60,
			velocity: 1.0,
		}
	}

	/// Two listeners in one block both hear the note: a read is a cursor, so the
	/// first one reading it does not take it away from the second.
	#[test]
	fn a_note_is_read_once_per_listener() {
		let mut context = PatchContext::new(48_000);
		context.send_event(a_note());

		context.rewind_events();
		assert_eq!(context.events().len(), 1);
		assert!(context.next_event().is_some());
		assert!(context.events().is_empty());

		// The next node starts over.
		context.rewind_events();
		assert_eq!(context.events().len(), 1);
	}

	/// A node that clears the events says "I am done with them", not "there were
	/// none": the block still has them for the node after it.
	#[test]
	fn clearing_the_events_leaves_them_for_the_next_listener() {
		let mut context = PatchContext::new(48_000);
		context.send_event(a_note());

		context.rewind_events();
		context.clear_events();
		assert!(context.events().is_empty());

		context.rewind_events();
		assert_eq!(context.events().len(), 1);
	}

	/// A note belongs to the frame it arrives on: a node that walks the block
	/// frame by frame sees it at the top and not again.
	#[test]
	fn a_note_belongs_to_the_top_of_the_block() {
		let mut context = PatchContext::new(48_000);
		context.send_event(a_note());

		context.rewind_events();
		assert_eq!(context.events().len(), 1);

		context.set_sample_offset(1);
		assert!(context.events().is_empty());
		assert!(context.next_event().is_none());
	}
}
