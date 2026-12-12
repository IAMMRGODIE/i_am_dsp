//! The fitted instrument's tests.

use super::*;

/// Half a turn is the same partial inverted: the rotation is exactly a phase,
/// not an approximation of one.
#[test]
fn half_a_turn_inverts_every_partial() {
	let instrument = instrument();
	let note = instrument.notes()[0].note;
	let mut plain = Voice::start_from(instrument, note, 1.0, 0.8, 48_000.0, false);
	let mut turned = Voice::start_from(instrument, note, 1.0, 0.8, 48_000.0, false);
	turned.turn(std::f32::consts::PI);

	for index in 0..480 {
		let a = plain.next_sample();
		let b = turned.next_sample();

		assert!((a + b).abs() < 1e-4, "sample {index}: {a} against {b}");
	}
}

/// The fit measures a partial as `a cos + b sin` and packs it as
/// `amp cos(omega t + phase)`. The oscillator has to start on that cosine: a
/// quarter cycle away is the same partial at a different point in its cycle, and
/// the attack of a fitted note is built from how its partials line up.
#[test]
fn a_partial_starts_on_the_fits_cosine() {
	let phase = 0.25_f32;
	let mut oscillator = Oscillator::new(1.0, phase, 100.0, 0.0, 48_000.0, 1.0, Part::Prompt);

	// The constructor takes an angular frequency, the way the bank builds it.
	let step = 100.0 / 48_000.0;
	let expected = (phase + step).cos();
	let first = oscillator.step();

	assert!(
		(first - expected).abs() < 1e-6,
		"the first sample was {first}, not {expected}"
	);
}

#[test]
fn a_measured_note_makes_a_sound() {
	let instrument = instrument();
	let note = instrument.notes()[0].note;
	let mut voice = Voice::start_from(instrument, note, 1.0, 0.8, 48_000.0, false);
	let mut peak = 0.0f32;
	for _ in 0..4_800 {
		peak = peak.max(voice.next_sample().abs());
	}
	assert!(peak > 1e-4, "silent: {peak}");
}

#[test]
fn the_second_table_plays_too() {
	let table = peel();
	let note = table.notes()[0].note;
	let mut voice = Voice::start_from(table, note, 1.0, 0.8, 48_000.0, false);
	let mut peak = 0.0f32;
	for _ in 0..4_800 {
		peak = peak.max(voice.next_sample().abs());
	}
	assert!(peak > 1e-4, "silent: {peak}");
}

#[test]
fn every_table_plays() {
	for table in [instrument(), peel(), bass(), celeste(), harp()] {
		let note = table.notes()[0].note;
		let mut voice = Voice::start_from(table, note, 1.0, 0.8, 48_000.0, false);
		let mut peak = 0.0f32;
		for _ in 0..4_800 {
			peak = peak.max(voice.next_sample().abs());
		}
		assert!(peak > 1e-4, "a table was silent: {peak}");
	}
}

#[test]
fn a_table_can_be_installed_from_bytes() {
	assert!(!install(b"not a table"), "junk was accepted");
	let path = concat!(env!("CARGO_MANIFEST_DIR"), "/assets/peel.bin");
	let bytes = std::fs::read(path).expect("read the table");
	assert!(install(&bytes), "a real table was rejected");
	let custom = installed().expect("the table is installed");
	assert!(!custom.notes().is_empty());
	assert!(!install(&bytes), "the slot was written twice");
}

#[test]
fn an_unmeasured_note_is_derived_or_silent() {
	let instrument = instrument();
	let held: Vec<u8> = instrument.notes().iter().map(|note| note.note).collect();
	let missing = (0u8..=127u8)
		.find(|note| !held.contains(note))
		.expect("a note the table does not hold");
	let quiet = Voice::start_from(instrument, missing, 1.0, 0.8, 48_000.0, false);
	let mut quiet = quiet;
	let mut peak = 0.0f32;
	for _ in 0..4_800 {
		peak = peak.max(quiet.next_sample().abs());
	}
	assert!(peak < 1e-6, "silent note was not silent: {peak}");

	let mut derived = Voice::start_from(instrument, missing, 1.0, 0.8, 48_000.0, true);
	let mut peak = 0.0f32;
	for _ in 0..4_800 {
		peak = peak.max(derived.next_sample().abs());
	}
	assert!(peak > 1e-4, "derived note was silent: {peak}");
}

/// One partial, so a window of the output is a single frequency.
fn partial(frequency: f32, amplitude: f32, t60: f32) -> Mode {
	Mode {
		order: 1.0,
		frequency,
		prompt: amplitude,
		prompt_t60: t60,
		tail_t60: t60,
		..Default::default()
	}
}

/// A table of two notes an octave apart: the lower one soft and short, the
/// upper one loud and long, so a slide can be heard to arrive.
fn an_octave() -> Instrument {
	let note = |note: u8, frequency: f32, amplitude: f32, t60: f32| Note {
		note,
		left: vec![partial(frequency, amplitude, t60)],
		right: vec![partial(frequency, amplitude, t60)],
	};
	let bytes = write_table(
		&[note(57, 220.0, 0.5, 0.2), note(69, 440.0, 1.0, 5.0)],
		&[0.0],
		1,
		1,
	);
	parse_table(&bytes).expect("the table parses")
}

/// The frequency a window of samples is ringing at, from its crossings.
///
/// Counted between the first crossing and the last rather than against the
/// window, so a window that does not hold a whole number of cycles does not
/// round the answer off. A window over a slide measures the frequency
/// averaged over the time it covers, which is what the pitch is doing there.
fn frequency_of(samples: &[f32], rate: f32) -> f32 {
	let mut first = None;
	let mut last = None;
	let mut crossings = 0.0f32;

	for (index, pair) in samples.windows(2).enumerate() {
		if pair[0] <= 0.0 && pair[1] > 0.0 {
			// Where between the two samples the signal crossed, which is what
			// makes the count sub-sample.
			let position = index as f32 + -pair[0] / (pair[1] - pair[0]);
			first.get_or_insert(position);
			last = Some(position);
			crossings += 1.0;
		}
	}

	match (first, last) {
		(Some(first), Some(last)) if crossings > 1.0 => (crossings - 1.0) * rate / (last - first),
		_ => 0.0,
	}
}

/// Play a number of samples and keep them.
fn render(voice: &mut Voice, samples: usize) -> Vec<f32> {
	(0..samples).map(|_| voice.next_sample()).collect()
}

#[test]
fn a_glide_starts_on_the_other_note_and_arrives() {
	let rate = 48_000.0;
	let table = an_octave();
	let mut voice = Voice::start_sliding(
		&table,
		69,
		1.0,
		0.8,
		rate,
		true,
		Slide {
			from: 57,
			seconds: 0.5,
			mode: Glide::Stretch,
		},
	);
	// Half a second of slide: over the first hundred milliseconds the pitch
	// sweeps 220 Hz to 236 Hz, so a window there averages 236; a third of a
	// second later it has arrived.
	let early = frequency_of(&render(&mut voice, 4_800), rate);
	render(&mut voice, 24_000);
	let late = frequency_of(&render(&mut voice, 4_800), rate);
	println!("glide from 220 Hz: {early:.1} Hz over the first 100 ms, {late:.1} Hz after");
	assert!(
		(230.0..243.0).contains(&early),
		"the slide did not leave the note before it: {early:.1} Hz"
	);
	assert!(
		(late - 440.0).abs() < 2.0,
		"the slide did not arrive: {late:.1} Hz"
	);
	assert_eq!(voice.pitch_ratio(), 1.0, "the pitch was left off its note");
}

#[test]
fn a_glide_does_not_click() {
	let rate = 48_000.0;
	let table = an_octave();
	for mode in [Glide::Stretch, Glide::Couple] {
		let mut voice = Voice::start_sliding(
			&table,
			69,
			1.0,
			0.8,
			rate,
			true,
			Slide {
				from: 57,
				seconds: 0.05,
				mode,
			},
		);
		let samples = render(&mut voice, 9_600);
		let peak = samples
			.iter()
			.fold(0.0f32, |peak, sample| peak.max(sample.abs()));
		let worst = samples
			.windows(3)
			.map(|window| (window[2] - 2.0 * window[1] + window[0]).abs())
			.fold(0.0f32, f32::max);
		println!("{mode:?}: worst second difference {worst:.5} of a peak {peak:.5}");
		// A sine turns by (2 pi f / rate)^2 of its amplitude per sample
		// squared, about three thousandths here; a phase jump would be of the
		// order of the amplitude itself.
		assert!(worst < 0.05 * peak, "{mode:?} clicks: {worst} of {peak}");
	}
}

#[test]
fn coupling_takes_the_decay_of_the_note_it_came_from() {
	let rate = 48_000.0;
	let table = an_octave();
	let decay = |t60: f32| (-6.907_755 / t60 / rate).exp();
	let slide = |mode| Slide {
		from: 57,
		seconds: 0.05,
		mode,
	};

	let stretch = Voice::start_sliding(&table, 69, 1.0, 0.8, rate, true, slide(Glide::Stretch));
	assert!(
		(stretch.left[0].decay - decay(5.0)).abs() < 1e-9,
		"stretching moved the decay"
	);
	assert_eq!(stretch.left[0].level, 1.0, "stretching moved the level");

	let mut coupled = Voice::start_sliding(&table, 69, 1.0, 0.8, rate, true, slide(Glide::Couple));
	assert!(
		(coupled.left[0].decay - decay(0.2)).abs() < 1e-9,
		"coupling did not start on the other note's decay"
	);
	assert!(
		(coupled.left[0].level - 0.5).abs() < 1e-6,
		"coupling did not start on the other note's level: {}",
		coupled.left[0].level
	);

	// The ramps land on the note's own values when the pitch does.
	render(&mut coupled, 2_401);
	assert!(
		(coupled.left[0].decay - decay(5.0)).abs() < 1e-6,
		"the decay did not arrive: {}",
		coupled.left[0].decay
	);
	assert!(
		(coupled.left[0].level - 1.0).abs() < 1e-6,
		"the level did not arrive: {}",
		coupled.left[0].level
	);
}

#[test]
fn a_ringing_note_can_be_bent() {
	let rate = 48_000.0;
	let table = an_octave();
	let mut voice = Voice::start_from(&table, 69, 1.0, 0.8, rate, false);
	voice.glide_to(0.5, 0.05);
	render(&mut voice, 12_000);
	let late = frequency_of(&render(&mut voice, 4_800), rate);
	println!("bent down an octave: {late:.1} Hz");
	assert!(
		(late - 220.0).abs() < 3.0,
		"the bend did not arrive: {late:.1} Hz"
	);
	assert!((voice.pitch_ratio() - 0.5).abs() < 1e-6);
}

#[test]
fn a_slide_of_no_seconds_starts_on_pitch() {
	let rate = 48_000.0;
	let table = an_octave();
	let mut voice = Voice::start_sliding(
		&table,
		69,
		1.0,
		0.8,
		rate,
		true,
		Slide {
			from: 57,
			seconds: 0.0,
			mode: Glide::Stretch,
		},
	);
	assert_eq!(voice.pitch_ratio(), 1.0);
	let early = frequency_of(&render(&mut voice, 4_800), rate);
	assert!((early - 440.0).abs() < 2.0, "started at {early:.1} Hz");
}

/// The tables the crate ships hold up to forty-eight partials, so a slide
/// here rebuilds nearly a hundred increments at a time. It must neither
/// blow up nor drift into a value f32 cannot hold.
#[test]
fn a_slide_on_a_measured_table_stays_sane() {
	let rate = 48_000.0;
	let table = instrument();
	let mut plain = Voice::start_from(table, 60, 1.0, 0.8, rate, true);
	let plain_peak = render(&mut plain, 9_600)
		.iter()
		.fold(0.0f32, |peak, sample| peak.max(sample.abs()));

	for mode in [Glide::Stretch, Glide::Couple] {
		let mut voice = Voice::start_sliding(
			table,
			60,
			1.0,
			0.8,
			rate,
			true,
			Slide {
				from: 72,
				seconds: 0.3,
				mode,
			},
		);
		let samples = render(&mut voice, 19_200);
		let peak = samples
			.iter()
			.fold(0.0f32, |peak, sample| peak.max(sample.abs()));
		println!(
			"{mode:?} down an octave: peak {peak:.3} against {plain_peak:.3} plain, {} finite",
			samples.iter().filter(|sample| sample.is_finite()).count()
		);
		assert!(
			samples.iter().all(|sample| sample.is_finite()),
			"{mode:?} left the range of f32"
		);
		assert!(
			peak < 4.0 * plain_peak,
			"{mode:?} exploded: {peak} against {plain_peak}"
		);
	}
}

#[test]
fn a_takeover_retunes_the_ringing_note() {
	let rate = 48_000.0;
	let table = an_octave();
	let mut voice = Voice::start_from(&table, 69, 1.0, 0.8, rate, true);
	render(&mut voice, 2_400);

	voice.retarget(Takeover {
		instrument: &table,
		note: 57,
		velocity: 1.0,
		gain: 0.8,
		derive: true,
		mode: Glide::Stretch,
		seconds: 0.05,
	});
	// The pitch is still the one it was sounding at when the hand landed.
	assert_eq!(voice.pitch_ratio(), 1.0, "the takeover jumped the pitch");

	let samples = render(&mut voice, 7_200);
	let late = frequency_of(&samples[2_400..], rate);
	let peak = samples
		.iter()
		.fold(0.0f32, |peak, sample| peak.max(sample.abs()));
	let worst = samples
		.windows(3)
		.map(|window| (window[2] - 2.0 * window[1] + window[0]).abs())
		.fold(0.0f32, f32::max);
	println!("takeover down an octave: {late:.1} Hz, worst step {worst:.5} of {peak:.5}");

	assert!(
		(late - 220.0).abs() < 2.0,
		"the takeover did not retune the note: {late:.1} Hz"
	);
	assert!((voice.pitch_ratio() - 0.5).abs() < 1e-6);
	assert!(
		worst < 0.05 * peak,
		"the takeover clicked: {worst} of {peak}"
	);
}

#[test]
fn a_coupled_takeover_moves_the_decay_and_the_level() {
	let rate = 48_000.0;
	let table = an_octave();
	let decay = |t60: f32| (-6.907_755 / t60 / rate).exp();
	let takeover = |mode| Takeover {
		instrument: &table,
		note: 57,
		velocity: 1.0,
		gain: 0.8,
		derive: true,
		mode,
		seconds: 0.05,
	};

	let mut stretch = Voice::start_from(&table, 69, 1.0, 0.8, rate, true);
	stretch.retarget(takeover(Glide::Stretch));
	render(&mut stretch, 2_401);
	assert!(
		(stretch.left[0].decay - decay(5.0)).abs() < 1e-6,
		"a stretch moved the decay: {}",
		stretch.left[0].decay
	);

	let mut coupled = Voice::start_from(&table, 69, 1.0, 0.8, rate, true);
	coupled.retarget(takeover(Glide::Couple));
	render(&mut coupled, 2_401);
	assert!(
		(coupled.left[0].decay - decay(0.2)).abs() < 1e-6,
		"the decay did not follow: {}",
		coupled.left[0].decay
	);
	// The note below is half as loud in the table, so the level lands at a
	// half of what the voice was built with.
	assert!(
		(coupled.left[0].level - 0.5).abs() < 1e-5,
		"the level did not follow: {}",
		coupled.left[0].level
	);
}

#[test]
fn a_partial_past_nyquist_is_not_played() {
	let bytes = write_table(
		&[Note {
			note: 69,
			left: vec![partial(6_000.0, 1.0, 1.0)],
			right: vec![partial(6_000.0, 1.0, 1.0)],
		}],
		&[0.0],
		1,
		1,
	);
	let table = parse_table(&bytes).expect("the table parses");
	let voice = Voice::start_from(&table, 69, 1.0, 0.8, 8_000.0, false);
	assert!(
		voice.left.is_empty() && voice.right.is_empty(),
		"a partial at 6 kHz was played at an 8 kHz rate"
	);
}

#[test]
fn the_two_ears_are_not_the_same() {
	let instrument = instrument();
	let note = instrument.notes()[0].note;
	let mut voice = Voice::start_from(instrument, note, 1.0, 0.8, 48_000.0, false);
	let mut difference = 0.0f32;
	let mut total = 0.0f32;
	for _ in 0..4_800 {
		let [left, right] = voice.next_frame();
		difference += (left - right).abs();
		total += left.abs() + right.abs();
	}
	assert!(difference > 0.002 * total, "the channels are identical");
}

/// A mode only one of the two measured notes has is still played by a string
/// tuned to the note asked for: the derivation has to transpose it, or it lands
/// as far off as the interval between the measured notes.
#[test]
fn a_derived_mode_only_one_note_has_is_transposed() {
	let mode = |order: f32, frequency: f32| Mode {
		order,
		frequency,
		prompt: 1.0,
		tail: 0.0,
		prompt_t60: 0.5,
		tail_t60: 0.5,
		..Mode::default()
	};
	let note = |note: u8, modes: Vec<Mode>| Note {
		note,
		left: modes.clone(),
		right: modes,
	};

	let low = note_frequency(60);
	let high = note_frequency(64);
	let notes = vec![
		note(60, vec![mode(1.0, low), mode(2.0, 2.0 * low)]),
		note(64, vec![mode(1.0, high)]),
	];
	let gain = [0.0, 0.0];
	let table = parse_table(&write_table(&notes, &gain, 2, 1)).expect("a table");

	let (left, _) = table.modes_for(62, true).expect("a derived note");
	let second = left
		.iter()
		.find(|mode| mode.order == 2.0)
		.expect("the second mode survived");

	let middle = note_frequency(62);

	assert!(
		(second.frequency - 2.0 * middle).abs() < 1.0,
		"the derived mode sat at {} instead of {}",
		second.frequency,
		2.0 * middle
	);
}
