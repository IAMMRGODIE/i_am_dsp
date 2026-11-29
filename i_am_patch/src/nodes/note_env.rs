//! The note-triggered envelope: a control source for per-note contours.

use i_am_dsp::ProcessInfos;
use i_am_dsp::prelude::{Dahdsr, EnvelopeTimes, SyncedTime};

use super::*;

/// The stages, in the order the lengths are kept: delay, attack, hold, decay,
/// release.
const STAGES: usize = 5;

/// An ADSR driven by the notes, as a control source.
///
/// The audio `AdsrNode` is a voice: it owns an oscillator and writes audio. This
/// one owns nothing but its contour, so a patch can shape a parameter per note --
/// a filter on a pluck -- without borrowing the amplitude envelope and forcing
/// the two shapes to agree.
///
/// The contour itself is the audio envelope's: `i_am_dsp` keeps one implementation
/// of the stages and the curve ([Dahdsr]), and this node only drives its clock from
/// the note events and the block time. The parameters carry the envelope's own
/// names (`delay_time`, `attack_time`, …), so the card draws both with the same
/// picture.
///
/// Inside the VOICE group every note gets its own copy (the group is rebuilt on a
/// note), so a polyphonic patch has one contour per voice. Outside it, the newest
/// note takes the single contour over, the way the MIDI source behaves.
pub(super) struct NoteEnvNode {
	envelope: Dahdsr,
	/// The free lengths, in milliseconds: what a stage lasts with Sync off.
	times: EnvelopeTimes,
	/// The musical lengths, one per stage, in quarter-note beats.
	musical: [SyncedTime; STAGES],
	/// Whether every stage follows the host's tempo instead of its own length.
	sync: bool,
	/// The three bends, kept so one parameter change can re-apply all of them.
	bends: [f32; 3],
	/// How much of the note's velocity reaches the contour.
	velocity: f32,
	/// The velocity of the note that is playing.
	played: f32,
}

impl NoteEnvNode {
	pub(super) fn new(params: &BTreeMap<&'static str, f32>) -> Self {
		let mut node = Self {
			envelope: Dahdsr::new(),
			times: EnvelopeTimes {
				delay: 0.0,
				attack: 10.0,
				hold: 0.0,
				decay: 200.0,
				release: 200.0,
			},
			musical: [SyncedTime::synced(1.0); STAGES],
			sync: false,
			bends: [0.0; 3],
			velocity: 0.5,
			played: 1.0,
		};

		for (name, value) in params {
			node.set_param(name, *value);
		}

		node.apply();

		node
	}

	/// The stage lengths for this block, in milliseconds.
	///
	/// With Sync on, a stage takes its length from the host's tempo; a host that
	/// reports none leaves the free length standing, because a guessed tempo would
	/// make the same patch play differently in every host.
	fn times_at(&self, infos: &ProcessInfos) -> EnvelopeTimes {
		let to_ms = |stage: SyncedTime, free: f32| {
			if self.sync {
				stage
					.synced_seconds(infos)
					.map_or(free, |seconds| seconds * 1000.0)
			} else {
				free
			}
		};

		EnvelopeTimes {
			delay: to_ms(self.musical[0], self.times.delay),
			attack: to_ms(self.musical[1], self.times.attack),
			hold: to_ms(self.musical[2], self.times.hold),
			decay: to_ms(self.musical[3], self.times.decay),
			release: to_ms(self.musical[4], self.times.release),
		}
	}

	/// Hands the current free lengths and bends to the contour.
	fn apply(&mut self) {
		self.envelope.set_times(self.times);
		self.envelope
			.set_bends(self.bends[0], self.bends[1], self.bends[2]);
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

		// The tempo moves between blocks, and a synced stage has to follow it, so
		// the lengths are worked out here rather than when a knob moves.
		let times = self.times_at(context.context.infos());
		self.envelope.set_times(times);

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
			"delay_time" => self.times.delay = value.max(0.0),
			"attack_time" => self.times.attack = value.max(0.0),
			"hold_time" => self.times.hold = value.max(0.0),
			"decay_time" => self.times.decay = value.max(0.0),
			"release_time" => self.times.release = value.max(0.0),
			"delay.beats" => self.musical[0].beats = value.clamp(0.03125, 32.0),
			"attack.beats" => self.musical[1].beats = value.clamp(0.03125, 32.0),
			"hold.beats" => self.musical[2].beats = value.clamp(0.03125, 32.0),
			"decay.beats" => self.musical[3].beats = value.clamp(0.03125, 32.0),
			"release.beats" => self.musical[4].beats = value.clamp(0.03125, 32.0),
			"sync" => self.sync = value > 0.5,
			"sustain_level" => self.envelope.set_sustain(value),
			"attack_bend" => self.bends[0] = value,
			"decay_bend" => self.bends[1] = value,
			"release_bend" => self.bends[2] = value,
			"velocity" => self.velocity = value.clamp(0.0, 1.0),
			_ => return,
		}

		self.apply();
	}
}
