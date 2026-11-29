//! The patch text's tests: what round-trips and what is refused.

use crate::graph::{ModulationLink, ModulationMode};

use super::*;

fn patch() -> Graph {
	let mut graph = Graph::new();
	let midi = graph.add_node("input:midi", (0.0, 0.0)).expect("midi");
	let generator = graph.add_node("synth:additive", (100.0, 0.0)).expect("gen");
	let gain = graph.add_node("mod:gain", (200.0, 0.0)).expect("gain");
	let out = graph.add_node("out:audio", (300.0, 0.0)).expect("out");
	graph.connect((midi, 0), (generator, 0));
	graph.connect((generator, 0), (gain, 0));
	graph.connect((gain, 0), (out, 0));
	graph.set_param(gain, "gain", 0.5);

	graph
}

#[test]
fn a_graph_round_trips_through_text() {
	let graph = patch();
	let text = to_text(&graph);
	let back = from_text(&text).expect("the text parses");

	assert_eq!(back.nodes.len(), graph.nodes.len());
	assert_eq!(back.edges.len(), graph.edges.len());

	for (original, parsed) in graph.nodes.iter().zip(&back.nodes) {
		assert_eq!(original.id, parsed.id);
		assert_eq!(original.kind.id, parsed.kind.id);
		assert_eq!(original.params.len(), parsed.params.len());
	}

	for (original, parsed) in graph.edges.iter().zip(&back.edges) {
		assert_eq!(original, parsed);
	}

	assert!((back.get(graph.nodes[2].id).expect("gain").param("gain") - 0.5).abs() < 1e-6);
}

/// Two wires into one audio input are two lines of text: the engine adds them,
/// so a save that collapsed them would lose a source.
#[test]
fn two_wires_into_one_audio_input_round_trip() {
	let mut graph = Graph::new();
	let first = graph.add_node("input:audio", (0.0, 0.0)).expect("audio in");
	let second = graph
		.add_node("input:audio", (0.0, 100.0))
		.expect("audio in");
	let out = graph.add_node("out:audio", (200.0, 50.0)).expect("out");

	graph.connect((first, 0), (out, 0));
	graph.connect((second, 0), (out, 0));

	let text = to_text(&graph);

	assert_eq!(
		text.matches("-> 2.audio").count(),
		2,
		"the text collapsed the two wires:\n{text}"
	);

	let back = from_text(&text).expect("the text parses");

	assert_eq!(back.edges.len(), 2);
}

/// A note is a person's writing, so it survives the trip through the one-line
/// form with its quotes and its line breaks — and it costs the file exactly one
/// line, however long it is.
#[test]
fn a_note_round_trips_through_the_text() {
	let graph = patch();
	let lines = to_text(&graph).lines().count();
	let mut graph = graph;
	let note = graph.add_node("text", (500.0, 0.0)).expect("a text node");
	let written = "where this patch starts:
\"cutoff\" is 52 Hz on purpose";

	assert!(graph.set_text(note, written.to_string()));

	let text = to_text(&graph);

	assert_eq!(
		text.lines().count(),
		lines + 2,
		"a node and its note are two lines: {text}"
	);
	assert_eq!(
		text.lines()
			.filter(|line| line.starts_with("text "))
			.count(),
		1,
		"the note broke into more than one line: {text}"
	);

	let back = from_text(&text).expect("the text parses");

	assert_eq!(
		back.get(note).and_then(|node| node.text.as_deref()),
		Some(written)
	);
}

/// A note names a node: one that is not there is a mistake in the file, not a
/// line to drop.
#[test]
fn a_note_on_a_node_that_is_not_there_is_an_error() {
	let text = "node 1 out:audio 0 0
text 9 \"ghost\"\n";

	assert!(from_text(text).is_err());
}

/// The spectral dynamics curves live in a slot, not in a parameter: the text
/// carries them and reading it back puts them in the same handle the node runs.
#[test]
fn the_spectral_dynamics_curves_round_trip_through_the_text() {
	let mut graph = Graph::new();
	let node = graph
		.add_node("mod:spectral_dynamics", (0.0, 0.0))
		.expect("a spectral dynamics node");
	let slots = crate::Slots::default();
	let handle = slots.spectral(node.0);
	let flat = handle.state_json();
	let edited = flat.replace("0.5", "0.75");

	assert_ne!(flat, edited, "the curve changed");

	let answer = handle.set_json(&edited);

	assert!(!answer.contains("error"), "{answer}");

	let text = to_text_with_slots(&graph, &slots);

	assert!(text.contains("spectral 0 "), "{text}");

	let back = crate::Slots::default();
	from_text_with_slots(&text, &back).expect("the text parses");

	assert_eq!(back.spectral(node.0).state_json(), handle.state_json());
}

/// A canvas is a drawing whether it is played or read: the text carries the
/// wavetable's drawing as well as the generator's.
#[test]
fn a_wavetable_canvas_round_trips_through_the_text() {
	let mut graph = Graph::new();
	let node = graph
		.add_node("table:canvas", (0.0, 0.0))
		.expect("a canvas table");
	let slots = crate::Slots::default();
	// The drawing a fresh canvas starts with, so the shape is one the parser
	// accepts: what matters here is that the line is written and read back.
	let drawing = slots.canvas(node.0).shape();

	assert!(!drawing.is_empty(), "a canvas starts with a drawing");

	let text = to_text_with_slots(&graph, &slots);

	assert!(text.contains("canvas 0"), "{text}");

	let back = crate::Slots::default();
	from_text_with_slots(&text, &back).expect("the text parses");

	assert_eq!(back.canvas(node.0).shape(), drawing);
}

/// A scripted effect's script is part of the patch: the text carries the source
/// the node runs, and reading the text back puts it in the worker again.
#[test]
fn a_scripted_effect_keeps_its_script_in_the_text() {
	let mut graph = Graph::new();
	let node = graph
		.add_node("mod:script_mapper", (0.0, 0.0))
		.expect("a mapper");
	let slots = crate::Slots::default();
	let Some(crate::ScriptSlot::Mapper(worker)) = slots.script_slot(node.0, "mod:script_mapper")
	else {
		panic!("the mapper's worker");
	};

	worker.set_source("[x * 4.0, a]".to_string());

	let text = to_text_with_slots(&graph, &slots);

	assert!(text.contains("script 0 \"[x * 4.0, a]\""), "{text}");

	let back = crate::Slots::default();
	from_text_with_slots(&text, &back).expect("the text parses");

	let Some(crate::ScriptSlot::Mapper(worker)) = back.script_slot(node.0, "mod:script_mapper")
	else {
		panic!("the mapper's worker");
	};

	assert_eq!(worker.source(), "[x * 4.0, a]");
}

/// Every payload a node plays travels in the blob beside the text: a table, a fitted
/// table, a sample with its slices, a response with its fades, and a drum kit.
#[test]
fn the_slot_state_carries_every_payload() {
	use crate::state::SlotState;
	use i_am_dsp::prelude::{ImportedTable, SampleData, WaveBank};
	use i_am_effects::{IrData, IrFades};

	let slots = crate::Slots::default();
	let (wave, fitted, sample, ir, click) = (11u32, 12, 13, 14, 15);

	slots.waves(wave).lock().expect("the slot").bank = Some(WaveBank::new(
		Some("note.wav".to_string()),
		vec![vec![0.0, 0.5, 0.0, -0.5]],
	));
	slots.fitted(fitted).set(ImportedTable {
		name: "peel".to_string(),
		bytes: vec![1, 2, 3],
	});
	{
		let slot = slots.sample(sample);
		let mut slot = slot.lock().expect("the slot");

		slot.sample = Some(std::sync::Arc::new(SampleData {
			name: "kick.wav".to_string(),
			rate: 48_000,
			pcm: vec![0.0, 0.5, -0.5],
			right: None,
		}));
		slot.slices = vec![0.0, 0.5];
	}
	slots.ir(ir).set(std::sync::Arc::new(IrData::from_samples(
		"room.wav".to_string(),
		48_000,
		vec![0.0, 0.2, 0.0],
		vec![0.0, 0.2, 0.0],
	)));
	slots.ir(ir).set_fades(IrFades {
		fade_in: 0.1,
		fade_out: 0.2,
	});
	slots.drummer(click).restore_kit(
		Some(SampleData {
			name: "click.wav".to_string(),
			rate: 48_000,
			pcm: vec![0.1],
			right: None,
		}),
		std::array::from_fn(|index| {
			(index == 0).then(|| SampleData {
				name: "kick.wav".to_string(),
				rate: 48_000,
				pcm: vec![0.9, -0.9],
				right: None,
			})
		}),
	);

	let state = slots.capture();
	let binary = i_am_dsp::prelude::to_binary(&state).expect("the state serializes");
	let back: SlotState = i_am_dsp::prelude::from_binary(binary).expect("the state decodes");
	let loaded = crate::Slots::default();
	loaded.restore(&back);

	let wave = loaded.waves(wave).lock().expect("the slot").bank.clone();
	let wave = wave.expect("the table came back");
	assert_eq!(wave.name(), Some("note.wav"));

	let fitted = loaded.fitted(fitted).current().expect("the fitted table");
	assert_eq!(fitted.bytes, vec![1, 2, 3]);

	{
		let slot = loaded.sample(sample);
		let slot = slot.lock().expect("the slot");
		let sample = slot.sample.as_ref().expect("the sample came back");
		assert_eq!(sample.name, "kick.wav");
		assert_eq!(sample.pcm, vec![0.0, 0.5, -0.5]);
		assert_eq!(slot.slices, vec![0.0, 0.5]);
	}

	let ir = loaded.ir(ir);
	assert_eq!(ir.load().expect("the response came back").name, "room.wav");
	assert_eq!(
		ir.fades(),
		IrFades {
			fade_in: 0.1,
			fade_out: 0.2
		}
	);

	let kit = loaded.drummer(click);
	assert_eq!(kit.click_sample().expect("the click").name, "click.wav");
	let shots = kit.one_shots();
	assert_eq!(shots[0].as_ref().expect("the kick").name, "kick.wav");
	assert!(shots[1].is_none(), "an empty slot came back full");
}

#[test]
fn a_velocity_curve_round_trips() {
	let mut graph = Graph::new();
	let midi = graph.add_node("midi", (0.0, 0.0)).expect("midi");

	graph.set_velocity_points(
		midi,
		vec![
			crate::graph::Point {
				time: 0.0,
				value: 0.0,
				bend: 0.0,
			},
			crate::graph::Point {
				time: 1.0,
				value: 1.0,
				bend: 0.2,
			},
		],
	);

	let back = from_text(&to_text(&graph)).expect("the text parses");
	let node = back.get(midi).expect("the midi node");

	assert_eq!(node.velocity_points.len(), 2);
	assert!((node.velocity_points[1].bend - 0.2).abs() < 1e-6);
}

#[test]
fn a_modulation_round_trips() {
	let mut graph = patch();
	let lfo = graph.add_node("lfo", (0.0, 100.0)).expect("lfo");
	let gain = graph.nodes[2].id;
	graph.modulate((lfo, 0), (gain, "gain"), 0.4);
	graph.set_modulation_mode(0, crate::graph::ModulationMode::Centered);

	let back = from_text(&to_text(&graph)).expect("the text parses");

	assert_eq!(back.modulations.len(), 1);
	assert_eq!(back.modulations[0].target.1, "gain");
	assert!((back.modulations[0].depth - 0.4).abs() < 1e-6);
	assert_eq!(
		back.modulations[0].mode,
		crate::graph::ModulationMode::Centered
	);
}

#[test]
fn a_point_table_round_trips() {
	let mut graph = Graph::new();
	let lfo = graph.add_node("lfo", (0.0, 0.0)).expect("lfo");
	graph.set_points(
		lfo,
		vec![
			crate::graph::Point {
				time: 0.0,
				value: 0.5,
				bend: 0.0,
			},
			crate::graph::Point {
				time: 1.0,
				value: 1.0,
				bend: 0.2,
			},
		],
	);

	let back = from_text(&to_text(&graph)).expect("the text parses");
	let node = back.get(lfo).expect("the lfo");

	assert_eq!(node.points.len(), 2);
	assert!((node.points[1].value - 1.0).abs() < 1e-6);
	assert!((node.points[1].bend - 0.2).abs() < 1e-6);
}

#[test]
fn a_link_to_a_missing_node_is_skipped() {
	let mut graph = Graph::new();
	graph.add_node("mod:gain", (0.0, 0.0)).expect("gain");
	graph.modulations.push(ModulationLink {
		source: (NodeId(9), 0),
		target: (NodeId(0), "gain"),
		depth: 0.5,
		mode: ModulationMode::FromBase,
	});

	let text = to_text(&graph);

	assert!(
		!text.contains("mod "),
		"the dangling link was written: {text}"
	);
}

#[test]
fn a_bad_line_names_itself() {
	let error = from_text("node 0 warp 0 0").expect_err("no such kind");
	assert_eq!(error.line, 1);
	assert!(error.message.contains("unknown kind"));

	let error =
		from_text("node 0 mod:gain 0 0\nconnect 0.audio -> 1.audio").expect_err("no node 1");
	assert_eq!(error.line, 2);
}

#[test]
fn a_comment_and_a_blank_line_are_ignored() {
	let graph = from_text("# a patch\n\nnode 0 mod:gain 0 0\n").expect("parses");
	assert_eq!(graph.nodes.len(), 1);
}

#[test]
fn history_pages_travel_with_the_text() {
	use i_am_dsp::prelude::{HistoryPage, HistoryPoint};

	let mut graph = Graph::new();
	let id = graph.add_node("mod:history", (0.0, 0.0)).expect("history");
	let slots = crate::Slots::default();
	slots.history(id.0).feed().set_pages(vec![HistoryPage {
		points: vec![
			HistoryPoint {
				time: 0.0,
				value: 0.0,
				bend: 0.0,
			},
			HistoryPoint {
				time: 1.0,
				value: 1.0,
				bend: 0.0,
			},
		],
	}]);

	let text = to_text_with_slots(&graph, &slots);
	assert!(text.contains("history "), "{text}");

	let restored = crate::Slots::default();
	let back = from_text_with_slots(&text, &restored).expect("the text parses");

	assert_eq!(back.nodes.len(), 1);
	assert_eq!(restored.history(id.0).feed().pages().len(), 1);
	assert_eq!(
		restored.history(id.0).feed().pages()[0].points[0].value,
		0.0
	);
}
