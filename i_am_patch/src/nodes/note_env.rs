//! The note-triggered envelope: a control source for per-note contours.

use i_am_dsp::prelude::{Dahdsr, EnvelopeTimes};

use super::*;

/// An ADSR driven by the notes, as a control source.
///
/// The audio `AdsrNode` is a voice: it owns an oscillator and writes audio. This
/// one owns nothing but its contour, so a patch can shape a parameter per note --
/// a filter on a pluck -- without borrowing the amplitude envelope and forcing
/// the two shapes to agree.
///
/// The contour itself is the audio envelope's: `i_am_dsp` keeps one implementation
/// of the stages and the curve ([Dahdsr]), and this node only drives its clock from
/// the note events and the block time.
///
/// Inside the VOICE group every note gets its own copy (the group is rebuilt on a
/// note), so a polyphonic patch has one contour per voice. Outside it, the newest
/// note takes the single contour over, the way the MIDI source behaves.
pub(super) struct NoteEnvNode {
	envelope: Dahdsr,
	times: EnvelopeTimes,
	/// How much of the note's velocity reaches the contour.
	velocity: f32,
	/// The velocity of the note that is playing.
	played: f32,
}

impl NoteEnvNode {
	pub(super) fn new(params: &BTreeMap<&'static str, f32>) -> Self {
		let mut node = Self {
			envelope: Dahdsr::new(),
			// The control source has no delay or hold: a note starts the contour.
			times: EnvelopeTimes {
				delay: 0.0,
				attack: 10.0,
				hold: 0.0,
				decay: 200.0,
				release: 200.0,
			},
			velocity: 0.5,
			played: 1.0,
		};

		for (name, value) in params {
			node.set_param(name, *value);
		}

		node.envelope.set_times(node.times);

		node
	}
}

impl BlockNode for NoteEnvNode {
	fn process(&mut self, context: &mut BlockContext, _: &[Buffer], outputs: &mut [Buffer]) {
		for event in &context.events {
			match event {
				NoteEvent::NoteOn { velocity, .. } => {
					self.played = velocity.clamp(0.0, 1.0);
					self.envelope.gate_on();
				}
				NoteEvent::NoteOff { .. } | NoteEvent::Stop { .. } | NoteEvent::ImmediateStop => {
					self.envelope.gate_off();
				}
				_ => {}
			}
		}

		let frames = context.frames.min(BLOCK);
		let milliseconds = frames as f32 / context.rate as f32 * 1000.0;
		let level = self.envelope.advance(milliseconds);
		// The velocity scales the whole contour, the way the audio envelope scales
		// a voice: a soft note is quieter at the sustain too, not only at the peak.
		let gain = 1.0 - self.velocity + self.velocity * self.played;

		if let Some(Buffer::Control(value)) = outputs.first_mut() {
			*value = (level * gain).clamp(0.0, 1.0);
		}
	}

	fn set_param(&mut self, name: &str, value: f32) {
		match name {
			"attack" => {
				self.times.attack = value.max(0.0);
				self.envelope.set_times(self.times);
			}
			"decay" => {
				self.times.decay = value.max(0.0);
				self.envelope.set_times(self.times);
			}
			"release" => {
				self.times.release = value.max(0.0);
				self.envelope.set_times(self.times);
			}
			"sustain" => self.envelope.set_sustain(value),
			"velocity" => self.velocity = value.clamp(0.0, 1.0),
			_ => {}
		}
	}
}
