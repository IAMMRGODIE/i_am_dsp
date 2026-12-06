//! The poly wrapper's tests: which voice a page reads and how a note becomes one.

/// The peak of one note's first forty blocks.
fn play(poly: &mut super::Poly, note: usize) -> f32 {
	use crate::block::BLOCK;

	let input = vec![[0.0f32; 2]; BLOCK];
	let mut output = vec![[0.0f32; 2]; BLOCK];
	let events = vec![NoteEvent::NoteOn {
		channel: 0,
		note,
		velocity: 1.0,
	}];
	let mut peak = 0.0_f32;

	for block in 0..40 {
		let current: &[NoteEvent] = if block == 0 { &events } else { &[] };

		poly.process(&input, current, &mut output);
		peak = peak.max(
			output
				.iter()
				.fold(0.0_f32, |peak, frame| peak.max(frame[0].abs())),
		);
	}

	peak
}

/// A voice that starts after a control moved is born with the value the page
/// left it at: the voice graph the next note is built from has to move too,
/// or the sound jumps back to where it was before the hand.
#[test]
fn a_new_voice_takes_the_parameter_the_hand_moved() {
	let graph = crate::voice_patch();
	let generator = graph
		.nodes
		.iter()
		.find(|node| node.kind.id == "synth:additive")
		.map(|node| node.id)
		.expect("the voice patch has a generator");
	let mut poly = super::Poly::new_with(&graph, 48_000, &crate::Slots::default()).expect("plays");

	let loud = play(&mut poly, 60);

	assert!(loud > 0.01, "the voice patch did not sound: {loud}");

	// The hand turns the generator down, and the next note is a new voice.
	poly.set_param(generator, "gain", 0.05);

	let quiet = play(&mut poly, 62);

	assert!(
		quiet < loud * 0.5,
		"{quiet} did not follow {loud}: the new voice took the old gain"
	);
}

fn off(note: usize) -> NoteEvent {
	NoteEvent::NoteOff {
		channel: 0,
		note,
		velocity: 0.0,
	}
}

/// A repeated note-on starts a voice of its own: the one already playing
/// keeps its tail, which is what re-striking a pluck should sound like. The
/// voice limit is the only thing that takes a voice away.
#[test]
fn a_repeated_note_starts_another_voice() {
	let graph = crate::voice_patch();
	let mut poly = super::Poly::new_with(&graph, 48_000, &crate::Slots::default()).expect("plays");

	let input = vec![[0.0f32; 2]; crate::block::BLOCK];
	let mut output = vec![[0.0f32; 2]; crate::block::BLOCK];

	poly.process(&input, &[note(60)], &mut output);
	assert_eq!(poly.voices.len(), 1, "the first note did not start a voice");

	poly.process(&input, &[note(60)], &mut output);

	assert_eq!(
		poly.voices.len(),
		2,
		"the second note-on did not start a voice"
	);
	assert!(
		poly.voices.iter().all(|voice| voice.fade == 0),
		"a note that was not stolen was faded out"
	);

	// Each off ends the newest voice still holding that note, so a pair of
	// ons and a pair of offs come back to the same place.
	poly.process(&input, &[off(60)], &mut output);
	assert_eq!(
		poly.voices.iter().filter(|voice| voice.released).count(),
		1,
		"the first off released more than one voice"
	);

	poly.process(&input, &[off(60)], &mut output);
	assert_eq!(
		poly.voices.iter().filter(|voice| voice.released).count(),
		2,
		"the second off left a voice holding"
	);
}

/// The voice limit steals the same way: the voice it takes fades out instead
/// of stopping, and the new note still gets its own.
#[test]
fn a_stolen_voice_fades_out() {
	let graph = crate::voice_patch();
	let mut poly = super::Poly::new_with(&graph, 48_000, &crate::Slots::default())
		.expect("plays")
		.with_limit(1);

	let input = vec![[0.0f32; 2]; crate::block::BLOCK];
	let mut output = vec![[0.0f32; 2]; crate::block::BLOCK];

	poly.process(&input, &[note(60)], &mut output);
	poly.process(&input, &[note(64)], &mut output);

	assert_eq!(poly.voices.len(), 2, "the stolen voice was dropped");
	assert_eq!(
		poly.voices.iter().filter(|voice| voice.fade > 0).count(),
		1,
		"the stolen voice is not fading"
	);
}

/// The ramp runs from one to zero, never back up, so the cut it replaces is a
/// slope and not a step.
#[test]
fn a_fade_runs_from_one_to_zero() {
	assert_eq!(super::fade_gain(0, 0), 1.0);
	assert_eq!(super::fade_gain(super::FADE_FRAMES, 0), 1.0);
	assert_eq!(super::fade_gain(1, 0), 0.0);
	assert_eq!(super::fade_gain(super::FADE_FRAMES, 95), 0.0);

	let mut previous = 1.0;
	for frame in 0..super::FADE_FRAMES as usize {
		let gain = super::fade_gain(super::FADE_FRAMES, frame);
		assert!(gain <= previous, "the ramp went back up at {frame}");
		previous = gain;
	}
}

#[test]
fn a_released_voice_expires_even_when_it_keeps_sounding() {
	// Released, still audible, past the two-second window.
	assert!(super::expired(200, 0, true, 1_500, 1_500));
	// Released but the window has not run out.
	assert!(!super::expired(200, 0, true, 1_499, 1_500));
	// A held note stays even when it is quiet: a long attack is not an end.
	assert!(!super::expired(200, 150, false, 0, 1_500));
	assert!(!super::expired(200, 0, false, 9_999, 1_500));
	// A released note goes quiet and is retired.
	assert!(super::expired(200, 150, true, 0, 1_500));
	assert!(super::expired(10_000, 0, false, 0, 1_500));
}

use crate::voice_patch;

use super::*;
use i_am_dsp::prelude::NoteEvent;

fn note(note: usize) -> NoteEvent {
	NoteEvent::NoteOn {
		channel: 0,
		note,
		velocity: 1.0,
	}
}
fn render(poly: &mut Poly, blocks: usize, notes: &[(u64, NoteEvent)]) -> Vec<[f32; 2]> {
	let mut out = Vec::new();

	for block in 0..blocks as u64 {
		let due: Vec<NoteEvent> = notes
			.iter()
			.filter(|(at, _)| *at == block)
			.map(|(_, event)| event.clone())
			.collect();
		let input = vec![[0.0f32; 2]; BLOCK];
		let mut frame = vec![[0.0f32; 2]; BLOCK];

		poly.process(&input, &due, &mut frame);
		out.extend(frame);
	}

	out
}

#[test]
fn a_retired_voice_engine_is_built_into_again() {
	use crate::block::BLOCK;

	let graph = crate::voice_patch();
	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");

	let _ = play(&mut poly, 60);

	let input = vec![[0.0f32; 2]; BLOCK];
	let mut out = vec![[0.0f32; 2]; BLOCK];
	let off = NoteEvent::NoteOff {
		channel: 0,
		note: 60,
		velocity: 0.0,
	};

	poly.process(&input, &[off], &mut out);

	for _ in 0..4_000 {
		if poly.voices.is_empty() {
			break;
		}

		poly.process(&input, &[], &mut out);
	}

	assert!(poly.voices.is_empty(), "the voice never retired");
	assert!(!poly.spare.is_empty(), "the retired engine was dropped");

	let spare = poly.spare.len();

	let _ = play(&mut poly, 62);

	assert!(
		poly.spare.len() < spare,
		"the next note did not take the spare engine"
	);
}

#[test]
fn an_immediate_stop_releases_every_voice() {
	let graph = voice_patch();
	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");

	let _ = render(
		&mut poly,
		8,
		&[(0, note(60)), (2, note(67)), (4, NoteEvent::ImmediateStop)],
	);

	assert!(
		poly.voices.iter().all(|voice| voice.released),
		"a voice kept sounding after the stop"
	);
}

#[test]
fn an_envelope_voice_builds_its_oscillator_from_a_carried_table() {
	use crate::graph::Graph;

	let mut graph = Graph::new();
	let midi = graph.add_node("input:midi", (0.0, 0.0)).expect("midi");
	let table = graph.add_node("table:shape", (0.0, 120.0)).expect("table");
	let voice_in = graph.add_node("voice:in", (50.0, 0.0)).expect("voice in");
	let envelope = graph.add_node("adsr", (150.0, 0.0)).expect("adsr");
	let voice_out = graph
		.add_node("voice:out", (300.0, 0.0))
		.expect("voice out");
	let out = graph.add_node("out:audio", (400.0, 0.0)).expect("out");

	graph.connect((midi, 0), (voice_in, 0));
	graph.connect((voice_in, 0), (envelope, 0));
	graph.connect((table, 0), (envelope, 1));
	graph.connect((envelope, 0), (voice_out, 0));
	graph.connect((voice_out, 0), (out, 0));

	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");
	let out = render(&mut poly, 12, &[(0, note(60)), (1, note(67))]);

	assert!(
		out.iter().any(|frame| frame[0].abs() > 1e-3),
		"the envelope voice was silent"
	);
	assert!(poly.voices.len() >= 2, "the second note took no voice");
}

/// The envelope node inside a voice group is rebuilt for every note, so it has no
/// memory of the note before it: the engine hands the previous note over, and without
/// that handover the glide control does nothing and every note starts on pitch.
#[test]
fn a_voice_glides_from_the_note_before_it() {
	use crate::block::BLOCK;
	use crate::graph::Graph;

	// Two voices to play one note: the envelope node with a table under it, and a
	// synth product, whose envelope sits behind the parameter wrapper.
	fn build(glide: f32, product: bool) -> Graph {
		let mut graph = Graph::new();
		let midi = graph.add_node("input:midi", (0.0, 0.0)).expect("midi");
		let voice_in = graph.add_node("voice:in", (50.0, 0.0)).expect("voice in");
		let voice_out = graph
			.add_node("voice:out", (300.0, 0.0))
			.expect("voice out");
		let out = graph.add_node("out:audio", (400.0, 0.0)).expect("out");

		graph.connect((midi, 0), (voice_in, 0));
		graph.connect((voice_out, 0), (out, 0));

		if product {
			let generator = graph
				.add_node("synth:additive", (150.0, 0.0))
				.expect("generator");
			graph.connect((voice_in, 0), (generator, 0));
			graph.connect((generator, 0), (voice_out, 0));
			graph.set_param(generator, "glide_time", glide);
			graph.set_param(generator, "attack_time", 1.0);
			graph.set_param(generator, "release_time", 5.0);
			// A random start phase would make the crossing count a coin toss.
			graph.set_param(generator, "random_phase", 0.0);
			graph.set_param(generator, "random_pan", 0.0);
		} else {
			let table = graph.add_node("table:shape", (0.0, 120.0)).expect("table");
			let envelope = graph.add_node("adsr", (150.0, 0.0)).expect("adsr");
			graph.connect((voice_in, 0), (envelope, 0));
			graph.connect((table, 0), (envelope, 1));
			graph.connect((envelope, 0), (voice_out, 0));
			graph.set_param(envelope, "glide_time", glide);
			graph.set_param(envelope, "attack_time", 1.0);
			graph.set_param(envelope, "release_time", 5.0);
			graph.set_param(envelope, "random_phase", 0.0);
			graph.set_param(envelope, "random_pan", 0.0);
		}

		graph
	}

	// Zero crossings over the first 32 ms of the second note: 72 on its own is about
	// twice the pitch of 60, so a note that slides up passes through half as many.
	fn crossings(graph: &crate::graph::Graph) -> usize {
		let released = NoteEvent::NoteOff {
			channel: 0,
			note: 60,
			velocity: 0.0,
		};
		let mut poly = Poly::new(graph, 48_000).expect("poly builds");
		let rendered = render(
			&mut poly,
			44,
			&[(0, note(60)), (2, released), (20, note(72))],
		);
		let from = 20 * BLOCK;

		(1..24 * BLOCK)
			.filter(|frame| {
				let frame = from + frame;
				rendered[frame - 1][0] <= 0.0 && rendered[frame][0] > 0.0
			})
			.count()
	}

	for product in [false, true] {
		let still = crossings(&build(0.0, product));
		let gliding = crossings(&build(300.0, product));

		assert!(
			gliding * 4 < still * 3,
			"{}: the second note landed on pitch instead of sliding: {gliding} \
			 crossings against {still} without a glide",
			if product {
				"a synth inside the voice"
			} else {
				"the envelope node"
			},
		);
	}
}

/// Every note-on that arrives in a block of its own is its own voice: a
/// re-struck note keeps the tail of the one before it. The voice limit is what
/// bounds the stack.
#[test]
fn a_repeated_note_stacks_a_voice() {
	let graph = voice_patch();
	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");

	let _ = render(
		&mut poly,
		8,
		&[(0, note(60)), (1, note(60)), (2, note(60)), (3, note(60))],
	);

	assert_eq!(
		poly.voices.len(),
		4,
		"a repeated note-on made {} voices",
		poly.voices.len()
	);
}

/// Two note-ons of one pitch in the same event list are one note: a host that
/// sends duplicates must not double the sound or eat a voice.
#[test]
fn a_duplicate_in_one_block_is_one_voice() {
	let graph = voice_patch();
	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");

	let _ = render(&mut poly, 4, &[(0, note(60)), (0, note(60))]);

	assert_eq!(
		poly.voices.len(),
		1,
		"a duplicated note-on made {} voices",
		poly.voices.len()
	);
}

#[test]
fn a_voice_limit_in_the_graph_caps_the_poly() {
	let mut graph = voice_patch();
	let voice_in = graph
		.nodes
		.iter()
		.find(|node| node.kind.id == "voice:in")
		.expect("voice in")
		.id;
	graph.set_param(voice_in, "voices", 1.0);

	assert_eq!(voices_of(&graph), 1);

	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");
	let _ = render(&mut poly, 8, &[(0, note(60)), (2, note(67))]);

	assert_eq!(poly.voices.len(), 1, "a second note found a second voice");
	assert_eq!(poly.voices[0].note, 67, "the newest note did not take over");
}

#[test]
fn a_graph_without_a_voice_control_keeps_the_default() {
	let graph = voice_patch();

	assert_eq!(voices_of(&graph), POLYPHONY);
}

#[test]
fn a_note_on_with_no_velocity_is_a_note_off() {
	let graph = voice_patch();
	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");
	let silent_off = |note: usize| NoteEvent::NoteOn {
		channel: 0,
		note,
		velocity: 0.0,
	};

	let _ = render(&mut poly, 8, &[(0, note(60)), (2, silent_off(60))]);

	assert_eq!(poly.voices.len(), 1, "the silent note-on stacked a voice");
	assert!(
		poly.voices.iter().all(|voice| voice.released),
		"the silent note-on did not release the voice"
	);
}

#[test]
fn a_note_off_releases_the_note_that_started_last() {
	let graph = voice_patch();
	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");
	let off = |note: usize| NoteEvent::NoteOff {
		channel: 0,
		note,
		velocity: 0.0,
	};

	// The same note twice, the second before the first has finished releasing.
	let _ = render(
		&mut poly,
		8,
		&[(0, note(60)), (2, off(60)), (3, note(60)), (5, off(60))],
	);

	assert!(
		poly.voices.iter().all(|voice| voice.released),
		"a retriggered note was left unreleased"
	);
}

#[test]
fn two_notes_sound_together() {
	let graph = voice_patch();
	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");
	let both = render(&mut poly, 8, &[(0, note(60)), (2, note(72))]);

	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");
	let first_only = render(&mut poly, 8, &[(0, note(60))]);

	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");
	let second_only = render(&mut poly, 8, &[(2, note(72))]);

	assert!(both != first_only, "the second note was lost");
	assert!(both != second_only, "the first note was lost");
}

#[test]
fn a_note_off_lets_the_voice_go_silent() {
	let graph = voice_patch();
	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");
	let frames = render(
		&mut poly,
		140,
		&[
			(0, note(60)),
			(
				8,
				NoteEvent::NoteOff {
					channel: 0,
					note: 60,
					velocity: 0.0,
				},
			),
		],
	);

	let tail = &frames[(140 - 4) * BLOCK..];
	let peak = tail
		.iter()
		.flat_map(|frame| frame.iter())
		.fold(0.0f32, |peak, sample| peak.max(sample.abs()));

	assert!(peak < 1e-4, "the voice did not release: {peak}");
}

#[test]
fn a_graph_without_a_voice_group_is_refused() {
	let mut graph = Graph::new();
	let midi = graph.add_node("input:midi", (0.0, 0.0)).expect("midi");
	let generator = graph.add_node("synth:additive", (100.0, 0.0)).expect("gen");
	let out = graph.add_node("out:audio", (200.0, 0.0)).expect("out");
	graph.connect((midi, 0), (generator, 0));
	graph.connect((generator, 0), (out, 0));

	assert!(matches!(
		Poly::new(&graph, 48_000),
		Err(EngineError::NoVoiceGroup)
	));
}
#[test]
fn a_control_tap_reads_one_voice_not_their_sum() {
	let graph = voice_patch();
	let lfo = graph
		.nodes
		.iter()
		.find(|node| node.kind.id == "lfo")
		.expect("lfo")
		.id;
	let mut poly = Poly::new(&graph, 48_000).expect("poly builds");
	let input = vec![[0.0f32; 2]; BLOCK];
	let mut out = vec![[0.0f32; 2]; BLOCK];

	poly.process(&input, &[note(60)], &mut out);

	for _ in 0..8 {
		poly.process(&input, &[], &mut out);
	}

	poly.process(&input, &[note(67)], &mut out);

	for _ in 0..8 {
		poly.process(&input, &[], &mut out);
	}

	assert_eq!(
		poly.voices.len(),
		2,
		"the second note did not start a voice"
	);

	let newest = poly.voices.last().expect("a voice");
	let step = newest
		.engine
		.step_of(lfo)
		.expect("the lfo is in the voice graph");
	let expected = newest.engine.tap_block(step).expect("a block");
	let tapped = poly.tap_voice_block(lfo).expect("a tap");

	assert_eq!(
		tapped.frame(0),
		expected.frame(0),
		"the tap added the voices up"
	);
	assert!(
		tapped.frame(0)[0].abs() <= 1.0,
		"the value left the lfo's range: {}",
		tapped.frame(0)[0]
	);
	assert_eq!(
		poly.control_phase(lfo),
		newest.engine.control_phase(step),
		"the playhead came from another voice"
	);
}

#[test]
fn a_voice_node_can_be_watched() {
	let mut graph = crate::graph::Graph::new();
	let midi = graph.add_node("input:midi", (0.0, 0.0)).expect("midi");
	let voice_in = graph.add_node("voice:in", (100.0, 0.0)).expect("voice in");
	let generator = graph
		.add_node("synth:additive", (200.0, 0.0))
		.expect("generator");
	let gain = graph.add_node("mod:gain", (300.0, 0.0)).expect("gain");
	let voice_out = graph
		.add_node("voice:out", (400.0, 0.0))
		.expect("voice out");
	let out = graph.add_node("out:audio", (500.0, 0.0)).expect("out");
	graph.connect((midi, 0), (voice_in, 0));
	graph.connect((voice_in, 0), (generator, 0));
	graph.connect((generator, 0), (gain, 0));
	graph.connect((gain, 0), (voice_out, 0));
	graph.connect((voice_out, 0), (out, 0));

	let mut poly = Poly::new(&graph, 48_000).expect("a poly");
	let input = [[0.0f32; 2]; crate::block::BLOCK];
	let mut output = [[0.0f32; 2]; crate::block::BLOCK];
	let event = NoteEvent::NoteOn {
		channel: 0,
		note: 60,
		velocity: 0.8,
	};

	poly.process(&input, &[event], &mut output);

	let block = poly
		.tap_voice_block(gain)
		.expect("the gain inside the voice");
	let peak = block.channels[0]
		.iter()
		.fold(0.0f32, |peak, sample| peak.max(sample.abs()));

	assert!(peak > 1e-4, "the voice node was silent: {peak}");
}
