//! The helpers the crate's tests share, and another crate's tests may want.
//!
//! Compiled for this crate's own tests, and for any crate that turns on the
//! `testing` feature: a release build of the library carries none of it.

/// The loudness of a signal, which is what a velocity ramp and a decay move.
pub fn rms(samples: &[f32]) -> f32 {
	(samples.iter().map(|sample| sample * sample).sum::<f32>() / samples.len().max(1) as f32).sqrt()
}

/// The loudest sample of a stereo render.
pub fn peak_frames(frames: &[[f32; 2]]) -> f32 {
	frames
		.iter()
		.flat_map(|frame| frame.iter())
		.fold(0.0_f32, |peak, sample| peak.max(sample.abs()))
}

/// A note pressed at full velocity on channel 0.
pub fn note_on(note: usize) -> crate::NoteEvent {
	crate::NoteEvent::NoteOn {
		channel: 0,
		note,
		velocity: 1.0,
	}
}
