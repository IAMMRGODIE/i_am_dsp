//! The envelope's stage lengths and the curve it walks, shared by every envelope.
//!
//! The audio `Adsr` drives this curve from a voice's sample count; a control source
//! has no samples to count, so `Dahdsr` keeps the clock itself. Both read the same
//! function, so a note envelope in a patch and the amplitude envelope of a voice
//! move by the same numbers.

use crate::tools::page::segment_bend;

/// The stage lengths an envelope runs at, in milliseconds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvelopeTimes {
	/// The silence between the note and the attack.
	pub delay: f32,
	/// How long the climb to full takes.
	pub attack: f32,
	/// How long the envelope stays at full once the climb is over.
	pub hold: f32,
	/// How long the fall to the sustain level takes.
	pub decay: f32,
	/// How long the fall to silence takes after the note is let go.
	pub release: f32,
}

impl EnvelopeTimes {
	/// The lengths a fresh envelope starts with, matching a plain ADSR.
	pub const DEFAULT: Self = Self {
		delay: 0.0,
		attack: 10.0,
		hold: 100.0,
		decay: 100.0,
		release: 100.0,
	};

	/// How long the note sounds before it is let go.
	pub fn held(&self) -> f32 {
		self.delay + self.attack + self.hold + self.decay
	}

	/// How long the note sounds in total, release included.
	pub fn total(&self) -> f32 {
		self.held() + self.release
	}
}

/// The shape of one stage: `unit` 0..1 reshaped by `bend`.
///
/// A factor of zero is the straight line; the page editor draws this same
/// function, so a curve a page shows is the curve the audio side reads.
pub fn bend(unit: f32, bend: f32) -> f32 {
	segment_bend(unit, bend)
}

/// The level of a held note, `milliseconds` after it started.
///
/// `sustain` is the level the decay falls to; the two bends shape the attack and
/// the decay. A stage of zero length is skipped rather than divided by.
pub fn level_at(
	times: &EnvelopeTimes,
	sustain: f32,
	attack_bend: f32,
	decay_bend: f32,
	milliseconds: f32,
) -> f32 {
	let mut time = milliseconds;

	if time < times.delay {
		return 0.0;
	}

	time -= times.delay;

	if time < times.attack {
		return bend(time / times.attack, attack_bend);
	}

	time -= times.attack;

	if time < times.hold {
		return 1.0;
	}

	time -= times.hold;

	if time < times.decay {
		let amount = bend(time / times.decay, decay_bend);

		return 1.0 + (sustain - 1.0) * amount;
	}

	sustain
}

/// The share of its level a released note still has, `milliseconds` after it was
/// let go: one at the moment of the release, zero when the release is over.
pub fn release_share(milliseconds: f32, release: f32, release_bend: f32) -> f32 {
	if milliseconds >= release {
		return 0.0;
	}

	1.0 - bend(milliseconds / release, release_bend)
}

/// A DAHDSR contour that keeps its own clock.
///
/// Gate it, advance it by the time that passed, read it: the stages and the curve
/// are the audio envelope's, so a control source and a voice land on the same
/// numbers. A release falls from the level the note was let go at, which is what
/// makes a note released mid-attack take the release time it asked for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dahdsr {
	times: EnvelopeTimes,
	sustain: f32,
	attack_bend: f32,
	decay_bend: f32,
	release_bend: f32,
	/// Milliseconds since the note started.
	elapsed: f32,
	/// Milliseconds since the note was let go, once it was.
	released: Option<f32>,
	/// The level when it was let go: a release falls from there, not from one.
	held: f32,
}

impl Default for Dahdsr {
	fn default() -> Self {
		Self::new()
	}
}

impl Dahdsr {
	/// A fresh contour: the default stage lengths, at rest.
	pub fn new() -> Self {
		Self {
			times: EnvelopeTimes::DEFAULT,
			sustain: 1.0,
			attack_bend: 0.0,
			decay_bend: 0.0,
			release_bend: 0.0,
			elapsed: 0.0,
			// At rest, not gate-on: a fresh contour used to start its attack the
			// moment the node was built, so a patcher envelope played once at load.
			released: Some(0.0),
			held: 0.0,
		}
	}

	/// Sets the stage lengths, in milliseconds.
	pub fn set_times(&mut self, times: EnvelopeTimes) {
		self.times = times;
	}

	/// Sets the level the decay falls to, clamped to 0..1.
	pub fn set_sustain(&mut self, sustain: f32) {
		self.sustain = sustain.clamp(0.0, 1.0);
	}

	/// Sets the curve of each stage: zero is the straight line.
	pub fn set_bends(&mut self, attack: f32, decay: f32, release: f32) {
		self.attack_bend = attack;
		self.decay_bend = decay;
		self.release_bend = release;
	}

	/// A note started: the contour begins again, whatever it was doing.
	pub fn gate_on(&mut self) {
		self.elapsed = 0.0;
		self.released = None;
	}

	/// The note ended: the rest of the contour is the release, from where it is.
	pub fn gate_off(&mut self) {
		if self.released.is_none() {
			self.held = self.value();
			self.released = Some(0.0);
		}
	}

	/// Moves the clock by `milliseconds` and answers the level now.
	pub fn advance(&mut self, milliseconds: f32) -> f32 {
		let milliseconds = milliseconds.max(0.0);

		self.elapsed += milliseconds;

		if let Some(time) = &mut self.released {
			*time += milliseconds;
		}

		self.value()
	}

	/// The level at the clock's current position.
	pub fn value(&self) -> f32 {
		match self.released {
			Some(time) => self.held * release_share(time, self.times.release, self.release_bend),
			None => level_at(
				&self.times,
				self.sustain,
				self.attack_bend,
				self.decay_bend,
				self.elapsed,
			),
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn stages() -> EnvelopeTimes {
		EnvelopeTimes {
			delay: 10.0,
			attack: 10.0,
			hold: 10.0,
			decay: 10.0,
			release: 20.0,
		}
	}

	#[test]
	fn the_curve_walks_its_stages() {
		let times = stages();

		assert_eq!(level_at(&times, 0.25, 0.0, 0.0, 5.0), 0.0);
		assert!((level_at(&times, 0.25, 0.0, 0.0, 15.0) - 0.5).abs() < 1e-4);
		assert!((level_at(&times, 0.25, 0.0, 0.0, 25.0) - 1.0).abs() < 1e-4);
		assert!((level_at(&times, 0.25, 0.0, 0.0, 35.0) - 0.625).abs() < 1e-4);
		assert!((level_at(&times, 0.25, 0.0, 0.0, 45.0) - 0.25).abs() < 1e-4);
	}

	#[test]
	fn a_bend_shapes_the_climb() {
		let times = stages();
		let straight = level_at(&times, 0.25, 0.0, 0.0, 15.0);
		let bent = level_at(&times, 0.25, -4.0, 0.0, 15.0);

		// A negative factor pulls the curve above the diagonal.
		assert!(bent > straight, "{bent} is not above {straight}");
	}

	#[test]
	fn a_release_falls_from_the_level_it_started_at() {
		let mut envelope = Dahdsr::new();
		envelope.set_times(EnvelopeTimes {
			delay: 0.0,
			attack: 10.0,
			hold: 0.0,
			decay: 1_000.0,
			release: 20.0,
		});
		envelope.set_sustain(0.0);
		envelope.gate_on();

		let held = envelope.advance(5.0);
		assert!((held - 0.5).abs() < 1e-4, "{held}");

		envelope.gate_off();

		let half = envelope.advance(10.0);
		assert!((half - 0.25).abs() < 1e-4, "{half}");

		let over = envelope.advance(10.0);
		assert!(over.abs() < 1e-4, "{over}");
	}

	#[test]
	fn a_second_gate_starts_the_contour_again() {
		let mut envelope = Dahdsr::new();
		envelope.set_times(EnvelopeTimes {
			delay: 0.0,
			attack: 100.0,
			hold: 0.0,
			decay: 100.0,
			release: 10.0,
		});
		envelope.set_sustain(1.0);
		envelope.gate_on();
		envelope.advance(50.0);
		envelope.gate_off();
		envelope.advance(20.0);

		envelope.gate_on();

		assert_eq!(envelope.value(), 0.0);
		assert!((envelope.advance(50.0) - 0.5).abs() < 1e-4);
	}
}
