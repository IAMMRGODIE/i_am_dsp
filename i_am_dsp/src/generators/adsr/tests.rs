//! The envelope's tests: the voice parameters and the note it plays.

use super::*;
use crate::ProcessContext;
use crate::generators::wavetable::{SineWave, TableOsc};
use crate::test_support::{note_on, rms};

type TestAdsr = Adsr<TableOsc<SineWave>, EqualTemperament, 2>;

fn adsr() -> TestAdsr {
	Adsr::new(TableOsc(SineWave), EqualTemperament, 48_000)
}

fn infos_with_tempo(tempo: f32) -> ProcessInfos {
	ProcessInfos {
		sample_rate: 48_000,
		trustable: true,
		playing: true,
		tempo: Some(tempo),
		..ProcessInfos::default()
	}
}

/// Without syncing, the stages keep the milliseconds they were given.
#[test]
fn an_unsynced_envelope_keeps_its_milliseconds() {
	let mut adsr = adsr();
	adsr.attack_time = 20.0;
	adsr.release_time = 300.0;
	adsr.update_times(&infos_with_tempo(120.0));

	assert_eq!(adsr.times.attack, 20.0);
	assert_eq!(adsr.times.release, 300.0);
	// Even at a tempo that would make a synced stage something else entirely.
	adsr.update_times(&infos_with_tempo(240.0));
	assert_eq!(adsr.times.attack, 20.0);
}

/// A synced stage takes its length from the tempo, and the envelope is sampled against
/// that length rather than the free one.
#[test]
fn a_synced_stage_follows_the_tempo() {
	let mut adsr = adsr();
	adsr.attack_time = 10.0;
	adsr.attack = SyncedTime::synced(1.0);
	adsr.update_times(&infos_with_tempo(120.0));

	// A beat at 120 bpm is half a second.
	assert!((adsr.times.attack - 500.0).abs() < 1e-3);

	// 250 ms in is half way through the attack, not past it.
	assert!((adsr.sample_time(250.0) - 0.5).abs() < 1e-3);
	// The free value is over ten times shorter, so an unsynced envelope would be well
	// past its attack by now and sitting at the sustain level.
	adsr.attack = SyncedTime::default();
	adsr.update_times(&infos_with_tempo(120.0));
	assert_eq!(adsr.sample_time(250.0), adsr.sustain_level);

	// Half the tempo, twice the length.
	adsr.attack = SyncedTime::synced(1.0);
	adsr.update_times(&infos_with_tempo(60.0));
	assert!((adsr.times.attack - 1000.0).abs() < 1e-3);
	assert!((adsr.sample_time(250.0) - 0.25).abs() < 1e-3);
}

/// The envelope is read from the lengths, so a synced release ends the note where the
/// tempo says rather than where the milliseconds did.
#[test]
fn a_synced_release_ends_the_note_on_the_beat() {
	let mut adsr = adsr();
	adsr.release_time = 100.0;
	adsr.release = SyncedTime::synced(0.5);
	adsr.update_times(&infos_with_tempo(120.0));

	// Half a beat at 120 bpm is 250 ms.
	assert!((adsr.times.release - 250.0).abs() < 1e-3);
	assert!(adsr.sample_release_time(249.0).is_some());
	assert!(adsr.sample_release_time(251.0).is_none());
}

/// The envelope can be built from a stopped transport too: the times are lengths, so the
/// tempo still says how long a stage is even when the position is not moving.
#[test]
fn a_synced_stage_works_with_the_transport_stopped() {
	let mut adsr = adsr();
	adsr.attack = SyncedTime::synced(1.0);

	let infos = ProcessInfos {
		playing: false,
		..infos_with_tempo(120.0)
	};
	adsr.update_times(&infos);
	assert!((adsr.times.attack - 500.0).abs() < 1e-3);
}

/// The pan moves the voice, and the random spread widens it around wherever it is.
#[test]
fn pan_places_the_voice_and_random_pan_spreads_around_it() {
	let mut adsr = adsr();
	adsr.random_pan = 0.0;

	assert_eq!(adsr.pan_position(0.0), 0.5);
	adsr.pan = -1.0;
	assert_eq!(adsr.pan_position(0.0), 0.0, "hard left");
	adsr.pan = 1.0;
	assert_eq!(adsr.pan_position(0.0), 1.0, "hard right");

	// A spread of one reaches both edges from the centre...
	adsr.pan = 0.0;
	adsr.random_pan = 1.0;
	assert_eq!(adsr.pan_position(-1.0), 0.0);
	assert_eq!(adsr.pan_position(1.0), 1.0);

	// ...and from a side it stays inside the field instead of wrapping.
	adsr.pan = 1.0;
	assert_eq!(adsr.pan_position(1.0), 1.0);
	assert_eq!(adsr.pan_position(-1.0), 0.5);
}
/// A host that never describes a transport reports no rate, and the envelope divides
/// by the rate: without this the voice is NaN from its first sample, which sounds like
/// silence and is easy to take for a missing note.
#[test]
fn a_context_without_a_rate_keeps_the_voices_rate() {
	let mut adsr = adsr();
	let no_rate = ProcessInfos::default();
	assert_eq!(
		no_rate.sample_rate, 0,
		"the default is the case being tested"
	);
	let mut rendered = Vec::new();

	for index in 0..4_800 {
		let mut context: Box<dyn ProcessContext> = Box::new(OneSample {
			infos: no_rate.clone(),
			queue: if index == 0 {
				vec![note_on(60)]
			} else {
				Vec::new()
			},
		});

		rendered.push(adsr.generate(&mut context)[0]);
	}

	assert!(
		rendered.iter().all(|sample| sample.is_finite()),
		"a report of zero per second must not reach the envelope's division"
	);
	assert!(
		rendered.iter().any(|sample| sample.abs() > 0.01),
		"and the note still has to sound"
	);
}

/// A process context that hands the same event list to the one sample it drives.
struct OneSample {
	infos: ProcessInfos,
	queue: Vec<crate::NoteEvent>,
}

impl ProcessContext for OneSample {
	fn infos(&self) -> &ProcessInfos {
		&self.infos
	}

	fn next_event(&mut self) -> Option<crate::NoteEvent> {
		None
	}

	fn send_event(&mut self, _: crate::NoteEvent) {}

	fn clear_events(&mut self) {
		self.queue.clear();
	}

	fn events(&self) -> &[crate::NoteEvent] {
		&self.queue
	}
}

/// Renders `samples` samples, delivering `events` on the first one.
fn render(adsr: &mut TestAdsr, samples: usize, events: &[crate::NoteEvent]) -> Vec<f32> {
	let mut output = Vec::with_capacity(samples);

	for index in 0..samples {
		let mut context: Box<dyn ProcessContext> = Box::new(OneSample {
			infos: infos_with_tempo(120.0),
			queue: if index == 0 {
				events.to_vec()
			} else {
				Vec::new()
			},
		});

		output.push(adsr.generate(&mut context)[0]);
	}

	output
}

/// How sharp the sharpest corner of a signal is, relative to its peak.
///
/// A smooth sine of a few hundred hertz has a second difference of about
/// (2 pi f / rate)^2 — a hundredth of the peak. A phase jump is a corner an
/// order of magnitude sharper, so this one number separates the two.
fn discontinuity(samples: &[f32]) -> f32 {
	let peak = samples
		.iter()
		.fold(0.0_f32, |peak, sample| peak.max(sample.abs()))
		.max(1e-6);
	let mut worst = 0.0_f32;

	for window in samples.windows(3) {
		let second = (window[2] - 2.0 * window[1] + window[0]).abs();
		worst = worst.max(second);
	}

	worst / peak
}

fn note_off(note: usize) -> crate::NoteEvent {
	crate::NoteEvent::NoteOff {
		channel: 0,
		note,
		velocity: 0.0,
	}
}

/// One oscillator serves every unison: it takes a single band limit, from the
/// highest copy. Setting it inside the unison loop left only the last copy's
/// pitch with any effect.
#[test]
fn the_unison_band_limit_covers_the_highest_copy() {
	use std::sync::{Arc, Mutex};

	use crate::prelude::{Parameter, Parameters, SetValue};

	/// Records the pitches the envelope hands the oscillator.
	#[derive(Clone, Default)]
	struct Spy {
		pitches: Arc<Mutex<Vec<f32>>>,
	}

	// Hand written: the derive emits code a struct with no parameters cannot
	// reach.
	impl Parameters for Spy {
		fn get_parameters(&self) -> Vec<Parameter> {
			Vec::new()
		}

		fn set_parameter(&mut self, _: &str, _: SetValue) -> bool {
			false
		}
	}

	impl Oscillator<2> for Spy {
		fn play_at(&self, _: f32, _: f32, _: [f32; 2]) -> [f32; 2] {
			[0.0; 2]
		}

		fn set_pitch(&mut self, frequency: f32, _: usize) {
			self.pitches.lock().expect("pitches").push(frequency);
		}
	}

	let pitches = Arc::new(Mutex::new(Vec::new()));
	let mut adsr: Adsr<Spy, EqualTemperament, 2> = Adsr::new(
		Spy {
			pitches: pitches.clone(),
		},
		EqualTemperament,
		48_000,
	);
	adsr.unisons = 4;
	adsr.random_phase = 0.0;

	let mut context: Box<dyn ProcessContext> = Box::new(OneSample {
		infos: infos_with_tempo(120.0),
		queue: vec![note_on(69)],
	});

	adsr.generate(&mut context);

	let played = pitches.lock().expect("pitches");

	assert_eq!(
		played.len(),
		1,
		"the oscillator was retuned {} times for one note",
		played.len()
	);
	assert!(
		played[0] >= 440.0,
		"the band limit is below the note: {played:?}"
	);
}

/// A note that reuses a retired note's buffers renders like one built from
/// scratch: every field of the pooled note is overwritten for the new note.
#[test]
fn a_reused_note_renders_like_a_fresh_one() {
	let mut reused = adsr();
	reused.random_phase = 0.0;
	reused.unisons = 1;

	// Play and release one note, then let its release run out so it goes back to
	// the pool.
	render(&mut reused, 4_800, &[note_on(60)]);
	render(&mut reused, 1, &[note_off(60)]);
	render(&mut reused, 48_000, &[]);

	let mut fresh = adsr();
	fresh.random_phase = 0.0;
	fresh.unisons = 1;

	let reused_note = render(&mut reused, 4_800, &[note_on(69)]);
	let fresh_note = render(&mut fresh, 4_800, &[note_on(69)]);

	for (index, (reused, fresh)) in reused_note.iter().zip(&fresh_note).enumerate() {
		assert!(
			(reused - fresh).abs() < 1e-6,
			"sample {index}: {reused} against {fresh}"
		);
	}
}

/// A fresh contour is at rest: it makes no sound until a note starts it. It used
/// to be born gate-on, so the patcher's envelope ran once when the node was
/// built.
#[test]
fn a_fresh_contour_is_silent() {
	let mut contour = Dahdsr::new();

	for _ in 0..100 {
		contour.advance(1.0);
	}

	assert_eq!(contour.value(), 0.0);

	contour.gate_on();
	assert!(contour.advance(10.0) > 0.0, "the note did not start it");
}

/// A note pressed twice is two envelopes, and one off ends one of them: the
/// pitch is still held until its own off arrives.
#[test]
fn an_off_ends_one_of_two_notes_on_the_same_pitch() {
	let mut adsr = adsr();
	adsr.attack_time = 1.0;
	adsr.release_time = 50.0;

	render(&mut adsr, 64, &[note_on(60), note_on(60)]);
	assert_eq!(
		adsr.note_playing[&60].len(),
		2,
		"the second note-on did not stack"
	);

	render(&mut adsr, 64, &[note_off(60)]);

	let held = adsr.note_playing[&60]
		.iter()
		.filter(|playing_note| playing_note.release.is_none())
		.count();
	assert_eq!(held, 1, "one off ended every note of the pitch");

	render(&mut adsr, 64, &[note_off(60)]);

	let held = adsr.note_playing[&60]
		.iter()
		.filter(|playing_note| playing_note.release.is_none())
		.count();
	assert_eq!(held, 0, "the second off left a note holding");
}

/// A note pressed at a given velocity.
fn note_on_with(note: usize, velocity: f32) -> crate::NoteEvent {
	crate::NoteEvent::NoteOn {
		channel: 0,
		note,
		velocity,
	}
}

/// The frequency a window of a sine spends its zero crossings on.
fn frequency_of(window: &[f32]) -> f32 {
	let crossings = window
		.windows(2)
		.filter(|pair| pair[0] <= 0.0 && pair[1] > 0.0)
		.count();

	crossings as f32 * 48_000.0 / window.len() as f32
}

/// Playing A4 and then A5, with a glide of 50 ms: the second note has to walk
/// from 440 Hz to 880 Hz instead of jumping, and land exactly on it.
#[test]
fn a_glide_slides_from_the_previous_note() {
	let mut adsr = adsr();
	adsr.glide_time = 50.0;
	adsr.attack_time = 1.0;
	adsr.random_phase = 0.0;

	let first = render(&mut adsr, 3_000, &[note_on(69)]);
	// A 25 ms window is eleven cycles of A4, so the count is within a few Hz.
	assert!((frequency_of(&first[1_200..2_400]) - 440.0).abs() < 40.0);

	// The note before is stopped, so only the new one is in the mix; the glide
	// still starts from where it was.
	render(&mut adsr, 1, &[crate::NoteEvent::ImmediateStop]);

	let after = render(&mut adsr, 3_600, &[note_on(81)]);
	let early = frequency_of(&after[0..600]);
	let late = frequency_of(&after[2_400..3_600]);
	println!(
		"glide: early {early} mid {} late {late}",
		frequency_of(&after[600..1_200])
	);

	assert!(
		early > 440.0 && early < 600.0,
		"the first 12 ms are still near A4: {early}"
	);
	assert!((late - 880.0).abs() < 40.0, "50 ms in, it is A5: {late}");
}

/// Glide zero is the old behaviour: the second note starts at its own pitch.
#[test]
fn a_zero_glide_starts_at_the_new_note() {
	let mut adsr = adsr();
	adsr.glide_time = 0.0;
	adsr.attack_time = 1.0;
	adsr.random_phase = 0.0;

	render(&mut adsr, 200, &[note_on(69)]);
	render(&mut adsr, 1, &[crate::NoteEvent::ImmediateStop]);

	let after = render(&mut adsr, 4_800, &[note_on(81)]);

	// Two 50 ms windows: 44 cycles each, so the count lands within 25 Hz.
	assert!((frequency_of(&after[0..2_400]) - 880.0).abs() < 25.0);
	assert!((frequency_of(&after[2_400..4_800]) - 880.0).abs() < 25.0);
}

/// A glide must not jump the phase: the absolute read that corrects f32 drift
/// assumes the pitch has been what it is now since the note started, which is
/// false while the pitch is sliding.
#[test]
fn a_glide_keeps_the_phase_continuous() {
	let mut adsr = adsr();
	adsr.glide_time = 50.0;
	adsr.attack_time = 1.0;
	adsr.random_phase = 0.0;

	render(&mut adsr, 200, &[note_on(69)]);
	render(&mut adsr, 1, &[crate::NoteEvent::ImmediateStop]);

	let after = render(&mut adsr, 3_600, &[note_on(81)]);

	assert!(
		discontinuity(&after) < 0.05,
		"the slide has a corner in it: {}",
		discontinuity(&after)
	);
}

/// A short glide ends inside the drift-correction window. The resync that
/// follows has to know about the phase the slide travelled, or it jumps.
#[test]
fn a_short_glide_keeps_the_phase_too() {
	for glide in [1.0_f32, 2.0, 3.0, 5.0, 8.0] {
		let mut adsr = adsr();
		adsr.glide_time = glide;
		adsr.attack_time = 1.0;
		adsr.random_phase = 0.0;

		render(&mut adsr, 200, &[note_on(69)]);
		render(&mut adsr, 1, &[crate::NoteEvent::ImmediateStop]);

		let after = render(&mut adsr, 1_500, &[note_on(81)]);

		assert!(
			discontinuity(&after) < 0.05,
			"a glide of {glide} ms has a corner in it: {}",
			discontinuity(&after)
		);
	}
}

/// A pitch that moves quickly must not click either, and nothing here is a
/// glide: the pitch factor itself is swept, the way a bend or a fast vibrato
/// moves it, so several drift corrections land inside the sweep.
#[test]
fn a_fast_pitch_sweep_keeps_the_phase() {
	for cents in [100.0_f32, 700.0, 1_200.0] {
		let mut adsr = adsr();
		adsr.attack_time = 1.0;
		adsr.random_phase = 0.0;
		render(&mut adsr, 300, &[note_on(69)]);

		let bend = 2f32.powf(cents / 1_200.0);
		let mut output = Vec::new();

		// From the note to the bent pitch in a millisecond, then hold it: a
		// step of roughly twenty cents a sample.
		for step in 0..4_800 {
			let position = (step as f32 / 48.0).min(1.0);
			adsr.pitch_factor = 1.0 + (bend - 1.0) * position;
			output.extend(render(&mut adsr, 1, &[]));
		}

		println!("a {cents} cent sweep: {}", discontinuity(&output));
		assert!(
			discontinuity(&output) < 0.05,
			"a {cents} cent sweep clicks: {}",
			discontinuity(&output)
		);
	}
}

/// Legato: the note pressed on top of a held one keeps that voice — same
/// envelope, same phase — so one note sounds, not two.
#[test]
fn a_legato_note_takes_the_voice_over() {
	let mut legato = adsr();
	legato.legato = true;
	legato.attack_time = 1.0;
	legato.random_phase = 0.0;
	render(&mut legato, 1_000, &[note_on(69)]);
	let single = rms(&render(&mut legato, 2_000, &[note_on(81)]));

	let mut plain = adsr();
	plain.attack_time = 1.0;
	plain.random_phase = 0.0;
	render(&mut plain, 1_000, &[note_on(69)]);
	let doubled = rms(&render(&mut plain, 2_000, &[note_on(81)]));

	// One sine at 0.8 is 0.8/sqrt(2); two of them are louder still.
	assert!(
		(single - 0.8 / 2.0_f32.sqrt()).abs() < 0.08,
		"one voice: {single}"
	);
	assert!(doubled > single * 1.2, "two voices: {single} vs {doubled}");
}

/// A softer note pressed legato fades in over the glide instead of jumping
/// down under the hand.
#[test]
fn a_legato_note_slides_its_velocity() {
	let mut adsr = adsr();
	adsr.legato = true;
	adsr.glide_time = 50.0;
	adsr.attack_time = 1.0;
	adsr.random_phase = 0.0;

	render(&mut adsr, 1_000, &[note_on(69)]);

	let after = render(&mut adsr, 3_600, &[note_on_with(81, 0.25)]);

	let single = 0.8 / 2.0_f32.sqrt();
	let early = rms(&after[0..240]);
	let late = rms(&after[2_400..3_600]);

	assert!(
		early > single * 0.8,
		"the fade starts where the voice was: {early}"
	);
	// The velocity is applied once, so a quarter of it is a quarter of the
	// loudness.
	let expected = single * 0.25;

	assert!(
		(late - expected).abs() < 0.02,
		"and lands on the new velocity: {late} instead of {expected}"
	);
}

/// The taken-over voice glides to the new note from where it was sounding.
#[test]
fn a_legato_note_glides_from_where_it_was() {
	let mut adsr = adsr();
	adsr.legato = true;
	adsr.glide_time = 50.0;
	adsr.attack_time = 1.0;
	adsr.random_phase = 0.0;

	render(&mut adsr, 1_000, &[note_on(69)]);

	let after = render(&mut adsr, 3_600, &[note_on(81)]);
	let early = frequency_of(&after[0..600]);
	let late = frequency_of(&after[2_400..3_600]);

	assert!(
		early > 440.0 && early < 600.0,
		"the first 12 ms are still near A4: {early}"
	);
	assert!((late - 880.0).abs() < 40.0, "50 ms in, it is A5: {late}");
}

/// Legato is about notes that overlap: one after a gap starts on its own pitch.
#[test]
fn a_legato_note_after_a_gap_starts_on_pitch() {
	let mut adsr = adsr();
	adsr.legato = true;
	adsr.glide_time = 50.0;
	adsr.attack_time = 1.0;
	adsr.random_phase = 0.0;

	render(&mut adsr, 500, &[note_on(69)]);
	render(&mut adsr, 1, &[crate::NoteEvent::ImmediateStop]);

	let after = render(&mut adsr, 1_200, &[note_on(81)]);

	assert!((frequency_of(&after[0..1_200]) - 880.0).abs() < 40.0);
}

/// A caller that builds a fresh voice per note — the patcher — primes it with
/// the note the slide starts from, and gets the same glide.
#[test]
fn a_primed_voice_glides_from_the_note_it_was_told() {
	let mut adsr = adsr();
	adsr.glide_time = 50.0;
	adsr.attack_time = 1.0;
	adsr.random_phase = 0.0;

	adsr.glide_from(0, 57);

	let after = render(&mut adsr, 3_600, &[note_on(81)]);

	assert!(frequency_of(&after[0..600]) < 600.0);
	assert!((frequency_of(&after[2_400..3_600]) - 880.0).abs() < 40.0);
}
