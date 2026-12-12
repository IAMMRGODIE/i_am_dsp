//! A note number's name and an interval's readout.

use i_am_dsp::format_note;
use i_am_dsp::parameters::Unit;

#[test]
fn a_note_number_reads_as_its_pitch() {
	assert_eq!(format_note(60), "C4");
	assert_eq!(format_note(69), "A4");
	assert_eq!(format_note(0), "C-1");
	assert_eq!(format_note(127), "G9");
}

#[test]
fn a_ratio_reads_as_its_interval() {
	assert_eq!(Unit::Semitones.format(2.0), "+12.00 st");
	assert_eq!(Unit::Semitones.format(1.0), "+0.00 st");
	assert_eq!(Unit::Semitones.format(0.25), "-24.00 st");
}
