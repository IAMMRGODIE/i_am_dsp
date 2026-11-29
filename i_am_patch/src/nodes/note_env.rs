//! The note-triggered envelope: a control source for per-note contours.

use super::*;

/// Where the envelope is in its contour.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
	/// Waiting for a note.
	Idle,
	/// Climbing to the note's peak.
	Attack,
	/// Falling from the peak to the sustain level.
	Decay,
	/// Holding the sustain level while the note is held.
	Sustain,
	/// Falling to silence after the note ends.
	Release,
}

/// An ADSR driven by the notes, as a control source.
///
/// The audio `AdsrNode` is a voice: it owns an oscillator and writes audio. This
/// one owns nothing but its contour, so a patch can shape a parameter per note --
/// a filter on a pluck -- without borrowing the amplitude envelope and forcing
/// the two shapes to agree.
///
/// Inside the VOICE group every note gets its own copy (the group is rebuilt on a
/// note), so a polyphonic patch has one contour per voice. Outside it, the newest
/// note takes the single contour over, the way the MIDI source behaves.
pub(super) struct NoteEnvNode {
	stage: Stage,
	level: f32,
	/// The level the attack climbs to: the note's velocity, scaled by how much of
	/// it the patch asked to hear.
	peak: f32,
	/// The level a release falls from, so a note released mid-attack still takes
	/// the release time it asked for.
	falling: f32,
	attack: f32,
	decay: f32,
	sustain: f32,
	release: f32,
	velocity: f32,
}

impl NoteEnvNode {
	pub(super) fn new(params: &BTreeMap<&'static str, f32>) -> Self {
		Self {
			stage: Stage::Idle,
			level: 0.0,
			peak: 1.0,
			falling: 0.0,
			attack: param(params, "attack", 10.0),
			decay: param(params, "decay", 200.0),
			sustain: param(params, "sustain", 0.5),
			release: param(params, "release", 200.0),
			velocity: param(params, "velocity", 0.5),
		}
	}

	/// How far the envelope moves in one sample, so the stage takes the time it
	/// asked for whatever the block size.
	fn step(amount: f32, milliseconds: f32, rate: f32) -> f32 {
		let samples = (milliseconds / 1000.0 * rate).max(1.0);

		amount.max(0.0) / samples
	}
}

impl BlockNode for NoteEnvNode {
	fn process(&mut self, context: &mut BlockContext, _: &[Buffer], outputs: &mut [Buffer]) {
		for event in &context.events {
			match event {
				NoteEvent::NoteOn { velocity, .. } => {
					self.peak = 1.0 - self.velocity + self.velocity * velocity.clamp(0.0, 1.0);
					self.stage = Stage::Attack;
				}
				NoteEvent::NoteOff { .. } | NoteEvent::Stop { .. } | NoteEvent::ImmediateStop
					if self.stage != Stage::Idle =>
				{
					self.falling = self.level;
					self.stage = Stage::Release;
				}
				_ => {}
			}
		}

		let frames = context.frames.min(BLOCK);
		let rate = context.rate as f32;
		let attack = Self::step(1.0, self.attack, rate);
		let decay = Self::step(self.peak - self.sustain, self.decay, rate);
		let release = Self::step(self.falling, self.release, rate);

		for _ in 0..frames {
			match self.stage {
				Stage::Attack => {
					self.level += attack;

					if self.level >= self.peak {
						self.level = self.peak;
						self.stage = Stage::Decay;
					}
				}
				Stage::Decay => {
					self.level = (self.level - decay).max(self.sustain);

					if self.level <= self.sustain {
						self.level = self.sustain;
						self.stage = Stage::Sustain;
					}
				}
				Stage::Sustain => self.level = self.sustain,
				Stage::Release => {
					self.level -= release;

					if self.level <= 0.0 {
						self.level = 0.0;
						self.stage = Stage::Idle;
					}
				}
				Stage::Idle => self.level = 0.0,
			}
		}

		if let Some(Buffer::Control(value)) = outputs.first_mut() {
			*value = self.level.clamp(0.0, 1.0);
		}
	}

	fn set_param(&mut self, name: &str, value: f32) {
		match name {
			"attack" => self.attack = value.max(0.0),
			"decay" => self.decay = value.max(0.0),
			"sustain" => self.sustain = value.clamp(0.0, 1.0),
			"release" => self.release = value.max(0.0),
			"velocity" => self.velocity = value.clamp(0.0, 1.0),
			_ => {}
		}
	}
}
