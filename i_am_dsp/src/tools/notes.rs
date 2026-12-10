//! MIDI notes as frequencies.
//!
//! One definition, so the note the resonator, the autotuner and the sampler hear
//! is the same hertz everywhere.

/// The frequency a MIDI note is tuned to: 69 is A4, 440 Hz.
pub fn note_frequency(note: f32) -> f32 {
	440.0 * 2.0_f32.powf((note - 69.0) / 12.0)
}

/// The same note over a reference pitch other than 440 Hz, for the instruments
/// that tune to one.
pub fn note_frequency_from(reference_pitch: f32, note: f32) -> f32 {
	reference_pitch * 2.0_f32.powf((note - 69.0) / 12.0)
}

/// The MIDI note a frequency sits on: the inverse of [`note_frequency`].
pub fn note_of_frequency(frequency: f32) -> f32 {
	69.0 + 12.0 * (frequency / 440.0).log2()
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a4_is_440_and_its_octave_doubles() {
		assert_eq!(note_frequency(69.0), 440.0);
		assert!((note_frequency(81.0) - 880.0).abs() < 1e-3);
		// Middle C, to a hertz's worth of the books.
		assert!((note_frequency(60.0) - 261.6256).abs() < 1e-2);
	}

	#[test]
	fn the_note_of_a_frequency_is_the_note_it_came_from() {
		for note in [57.0, 60.0, 69.0, 76.0, 100.0] {
			let back = note_of_frequency(note_frequency(note));
			assert!((back - note).abs() < 1e-3, "{note} came back as {back}");
		}
	}

	#[test]
	fn a_reference_pitch_moves_the_whole_scale() {
		assert_eq!(note_frequency_from(432.0, 69.0), 432.0);
		assert!((note_frequency_from(432.0, 81.0) - 864.0).abs() < 1e-3);
	}
}
