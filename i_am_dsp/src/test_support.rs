//! The helpers the crate's tests share.
//!
//! Test-only: a build of the library does not carry them.

/// The loudness of a signal, which is what a velocity ramp and a decay move.
pub(crate) fn rms(samples: &[f32]) -> f32 {
	(samples.iter().map(|sample| sample * sample).sum::<f32>() / samples.len().max(1) as f32).sqrt()
}

/// A note pressed at full velocity on channel 0.
pub(crate) fn note_on(note: usize) -> crate::NoteEvent {
	crate::NoteEvent::NoteOn {
		channel: 0,
		note,
		velocity: 1.0,
	}
}
