//! What the route table has to answer: the page's calls, the ops and the slots.

use super::*;

use super::api_docs::API_ROUTES;

/// The About panel has no other source: the route must carry the build and the
/// generated crate list, or the panel shows an empty list.
#[test]
fn the_about_route_carries_the_build_and_its_crates() {
	let shared = PatcherShared::default();
	let request = ProtocolRequest {
		method: "GET",
		path: "/about",
		query: None,
		body: &[],
	};
	let answer = route(&request, &shared).expect("the about route");
	let value: serde_json::Value = serde_json::from_slice(&answer.body).expect("json");

	assert_eq!(value["license"], "MPL-2.0");
	assert_eq!(value["version"], env!("CARGO_PKG_VERSION"));
	assert!(
		value["crates"]
			.as_array()
			.map(|crates| crates.len() > 100)
			.unwrap_or(false),
		"the crate list is missing: {}",
		value["crates"]
	);
	assert!(
		value["crates"][0]["name"].is_string(),
		"{}",
		value["crates"][0]
	);
}

/// Every route and op the patcher page asks for.
///
/// The page is the definition of what a person can do to a patch, so it is
/// also the definition of what an agent must be able to do: a control the
/// page offers and the API cannot answer is a hole nothing else would
/// notice. This reads the page's own source and asks the route table for
/// each thing it calls.
#[test]
fn the_api_answers_everything_the_page_asks_for() {
	let page = i_am_patch::PAGE_JS;
	let mut routes: Vec<&str> = Vec::new();
	let mut ops: Vec<&str> = Vec::new();

	for marker in ["fetch(\"", "fetch(`"] {
		for (index, _) in page.match_indices(marker) {
			let rest = &page[index + marker.len()..];
			let end = rest.find(['"', '`', '?', '$']).unwrap_or(0);
			let path = &rest[..end];

			// A path stitched together at run time is not a route this can
			// check; the ones the page really calls are literals.
			if path.starts_with('/') && path.len() > 1 {
				routes.push(path);
			}
		}
	}

	// `snapshot` names an undo step and never sends one: it reads /text
	// into the page's own history stack. Those names are not ops.
	let mut marks: Vec<&str> = Vec::new();
	for (index, _) in page.match_indices("snapshot({ op: \"") {
		let rest = &page[index + 16..];
		let end = rest.find('"').unwrap_or(0);

		if end > 0 {
			marks.push(&rest[..end]);
		}
	}

	for (index, _) in page.match_indices("op: \"") {
		let rest = &page[index + 5..];
		let end = rest.find('"').unwrap_or(0);

		if end > 0 && !marks.contains(&&rest[..end]) {
			ops.push(&rest[..end]);
		}
	}

	routes.sort_unstable();
	routes.dedup();
	ops.sort_unstable();
	ops.dedup();

	println!(
		"the page asks for {} routes and {} ops",
		routes.len(),
		ops.len()
	);

	let shared = PatcherShared::default();
	let mut missing = Vec::new();

	for path in &routes {
		let get = ProtocolRequest {
			method: "GET",
			path,
			query: None,
			body: &[],
		};
		let post = ProtocolRequest {
			method: "POST",
			path,
			query: None,
			body: &[],
		};

		if route(&get, &shared).is_none() && route(&post, &shared).is_none() {
			missing.push(format!("route {path}"));
		}
	}

	for handler in &ops {
		let reply = op(&shared, &format!("{{\"op\":\"{handler}\"}}")).to_string();

		if reply.contains("unknown op") {
			missing.push(format!("op {handler}"));
		}
	}

	assert!(
		missing.is_empty(),
		"the page offers operations the agent's API cannot do: {missing:?}"
	);
}
/// One Save button, two files: the dialog has to offer the extension of the
/// format that was picked, or it writes the bundle out as `.txt`.
#[test]
fn the_save_dialog_offers_the_format_that_was_picked() {
	assert_eq!(save_filter(true), ("Patch bundle", &["iamp"][..]));
	assert_eq!(save_filter(false), ("Patch text", &["txt"][..]));
}

/// The cards that draw an envelope ask the poll for their level, and the answer
/// is one dB per node: the frames stay with the one card the page is watching.
#[test]
fn the_poll_answers_the_level_of_each_card_that_asked() {
	let shared = PatcherShared::default();
	let request = ProtocolRequest {
		method: "GET",
		path: "/scopes",
		query: Some("since=&meters=1,2"),
		body: &[],
	};
	let answer = route(&request, &shared).expect("the scopes route");
	let state: serde_json::Value = serde_json::from_slice(&answer.body).expect("json");
	let meters = state["meters"].as_array().expect("meters");

	assert_eq!(meters.len(), 2);
	assert_eq!(meters[0]["node"], 1);
	assert!(meters[0]["input"].as_f64().is_some(), "{:?}", meters[0]);
	assert!(state["live"].is_null(), "no card is being watched");
}

/// Each scripted effect's card asks its own node: the product's own default
/// source comes back, not one shared with the other scripted products.
#[test]
fn a_scripted_effect_answers_its_own_default() {
	let shared = PatcherShared::default();

	assert!(shared.set_text("node 1 mod:script_mapper 0 0\nnode 2 mod:script_distortion 0 0\n"));

	let source = |node: u32| -> String {
		let query = format!("node={node}");
		let request = ProtocolRequest {
			method: "GET",
			path: "/script",
			query: Some(&query),
			body: &[],
		};
		let answer = route(&request, &shared).expect("the script route");
		let state: serde_json::Value = serde_json::from_slice(&answer.body).expect("json");

		state["source"].as_str().unwrap_or_default().to_string()
	};

	let mapper = source(1);
	let distortion = source(2);

	assert!(!mapper.is_empty(), "the mapper's card got no script");
	assert!(
		!distortion.is_empty(),
		"the distortion's card got no script"
	);
	assert_ne!(mapper, distortion, "both products answered with one script");
}

/// A note is written into the graph, so it saves and undoes with the patch, and
/// it is not a rebuild: the revision must not move under a caret.
#[test]
fn a_note_saves_with_the_patch_and_rebuilds_nothing() {
	use std::sync::atomic::Ordering;

	let shared = PatcherShared::default();
	let before = shared.generation.load(Ordering::Relaxed);
	let node = shared.graph().nodes[0].id.0;
	let body = format!("{{\"op\":\"text\",\"id\":{node},\"text\":\"the low end is folded here\"}}");
	let request = ProtocolRequest {
		method: "POST",
		path: "/op",
		query: None,
		body: body.as_bytes(),
	};
	let answer = route(&request, &shared).expect("the op route owns /op");
	let answer = String::from_utf8(answer.body).expect("utf-8");

	assert!(answer.contains("\"ok\":true"), "{answer}");
	assert_eq!(
		shared.generation.load(Ordering::Relaxed),
		before,
		"a note rebuilt the engine"
	);
	assert!(
		shared.text().contains("the low end is folded here"),
		"the note is not in the patch text"
	);
	assert!(
		patch_json(&shared.graph()).contains("the low end is folded here"),
		"a rebuilt card would not get its note back"
	);
}

use crate::shared::Body;
use i_am_dsp::prelude::NoteEvent;
use i_am_patch::engine::Engine;
use i_am_patch::graph::Graph;
use std::sync::Arc;

/// A 16 bit mono WAV holding one decaying note at 220 Hz.
fn wav(rate: u32) -> Vec<u8> {
	let samples: Vec<f32> = (0..rate)
		.map(|index| {
			let time = index as f32 / rate as f32;
			let decay = (-3.0 * time).exp();
			decay
				* (0.5 * (std::f32::consts::TAU * 220.0 * time).sin()
					+ 0.25 * (std::f32::consts::TAU * 330.0 * time).sin())
		})
		.collect();
	let data = (samples.len() * 2) as u32;
	let mut out = Vec::new();

	out.extend_from_slice(b"RIFF");
	out.extend_from_slice(&(36 + data).to_le_bytes());
	out.extend_from_slice(b"WAVEfmt ");
	out.extend_from_slice(&16u32.to_le_bytes());
	out.extend_from_slice(&1u16.to_le_bytes());
	out.extend_from_slice(&1u16.to_le_bytes());
	out.extend_from_slice(&rate.to_le_bytes());
	out.extend_from_slice(&(rate * 2).to_le_bytes());
	out.extend_from_slice(&2u16.to_le_bytes());
	out.extend_from_slice(&16u16.to_le_bytes());
	out.extend_from_slice(b"data");
	out.extend_from_slice(&data.to_le_bytes());

	for sample in &samples {
		out.extend_from_slice(&((sample.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes());
	}

	out
}

/// A graph with one Modal node feeding the output.
fn modal_graph() -> (Graph, u32) {
	let mut graph = Graph::new();
	let modal = graph
		.add_node("synth:fitted", (100.0, 0.0))
		.expect("a modal node");
	let out = graph.add_node("out:audio", (200.0, 0.0)).expect("out");

	graph.connect((modal, 0), (out, 0));
	(graph, modal.0)
}

/// Posts one recorded note to a node, the way the card does.
fn post(shared: &PatcherShared, node: u32) -> String {
	let bytes = wav(44_100);
	let query = format!("node={node}&name=note_A4_127.wav");
	let request = ProtocolRequest {
		method: "POST",
		path: "/sample",
		query: Some(&query),
		body: &bytes,
	};

	String::from_utf8(route(&request, shared).expect("the sample route").body).expect("utf-8")
}

/// The whole way a knob goes: the page posts an op, the graph takes it, and
/// the body that is already playing follows without a rebuild.
#[test]
fn a_knob_op_moves_the_running_body() {
	let shared = Arc::new(PatcherShared::default());
	let mut body = Body::new(shared.clone());
	let graph = shared.graph();
	let filter = graph
		.nodes
		.iter()
		.find(|node| node.kind.id == "mod:filter")
		.expect("the demo has a filter");

	// C5: the pitch this test was written at, above the filter's default cutoff
	// so opening it has something to add.
	body.push_event(&NoteEvent::NoteOn {
		channel: 0,
		note: 72,
		velocity: 1.0,
	});

	let peak = |body: &mut Body, blocks: usize| {
		let mut best = 0.0_f32;

		for _ in 0..blocks {
			for _ in 0..i_am_patch::block::BLOCK {
				let frame = body.process([0.0; 2], [0.0; 2]);
				best = best.max(frame[0].abs());
			}
		}

		best
	};

	peak(&mut body, 40);
	let before = peak(&mut body, 4);

	assert!(before > 0.01, "the demo did not sound: {before}");

	// A cutoff well above the note's partials, the way the knob's drag ends.
	let request_body = format!(
		r#"{{"op":"param","id":{},"key":"cutoff","value":12000}}"#,
		filter.id.0
	);
	let request = ProtocolRequest {
		method: "POST",
		path: "/op",
		query: None,
		body: request_body.as_bytes(),
	};

	route(&request, &shared).expect("the op route owns /op");

	peak(&mut body, 4);
	let after = peak(&mut body, 4);

	assert!(
		after > before * 1.2,
		"{after} did not follow {before}: the op never reached the body"
	);
}

/// A bundle is the one file a patch moves in: the graph text and the payloads the
/// text cannot carry. A plain text file is refused rather than read as a bundle.
#[test]
fn a_bundle_carries_the_graph_and_its_payloads() {
	use std::sync::Arc;

	use i_am_dsp::prelude::SampleData;

	let shared = PatcherShared::default();
	assert!(shared.set_text("node 1 table:shapes 0 0\n"));

	{
		let slot = shared.slots.sample(1);
		let mut slot = slot.lock().expect("the sample slot");

		slot.sample = Some(Arc::new(SampleData {
			name: "kick.wav".to_string(),
			rate: 48_000,
			pcm: vec![0.1, -0.1],
			right: None,
		}));
	}

	// The text goes through the parser and comes back in its own form.
	let text = shared.text();
	let bytes = bundle(&shared);
	assert_eq!(&bytes[..4], b"IAMP");

	// A fresh instance takes it back, text and payload alike.
	let fresh = PatcherShared::default();
	assert!(
		unbundle(&fresh, &bytes).is_ok(),
		"the bundle did not decode"
	);
	assert_eq!(fresh.text(), text);
	assert!(
		fresh
			.slots
			.sample(1)
			.lock()
			.expect("the slot")
			.sample
			.is_some()
	);

	// What a person would save with the text button is not a bundle.
	assert!(unbundle(&fresh, b"node 0 out:audio 0 0\n").is_err());
}

/// A parameter edit has to reach both halves: the graph, which is the state
/// the host saves and the page reads back, and the engine that is playing.
#[test]
fn a_parameter_op_reaches_the_graph_and_the_engine() {
	let shared = PatcherShared::default();
	let graph = shared.graph();
	let filter = graph
		.nodes
		.iter()
		.find(|node| node.kind.id == "mod:filter")
		.expect("the demo has a filter");
	let body = format!(
		r#"{{"op":"param","id":{},"key":"cutoff","value":2500}}"#,
		filter.id.0
	);
	let request = ProtocolRequest {
		method: "POST",
		path: "/op",
		query: None,
		body: body.as_bytes(),
	};

	let response = route(&request, &shared).expect("the op route owns /op");
	let text = String::from_utf8(response.body).expect("utf-8 json");

	assert!(text.contains("\"ok\":true"), "{text}");

	// The graph is what the page reads back and the host saves.
	let stored = shared
		.graph()
		.get(filter.id)
		.expect("the filter is still there")
		.params
		.get("cutoff")
		.copied();

	assert_eq!(stored, Some(2500.0), "the graph kept the old cutoff");

	// And the engine that is playing is told without a rebuild.
	let queued = shared.edits.lock().expect("the edit queue").len();

	assert_eq!(queued, 1, "the engine was never told");
}

/// A control that moves is not a graph change: it goes to the engine that is
/// already playing, because a rebuild re-creates the nodes and cuts the
/// notes in flight.
#[test]
fn a_control_change_does_not_ask_for_a_rebuild() {
	assert_eq!(
		live_edit(r#"{"op":"param","id":3,"key":"oscillator.gain","value":0.4}"#),
		Some(i_am_patch::edit::Edit::Param {
			node: i_am_patch::graph::NodeId(3),
			key: "oscillator.gain".to_string(),
			value: 0.4,
		})
	);

	assert_eq!(
		live_edit(r#"{"op":"mod_depth","index":1,"depth":-0.25}"#),
		Some(i_am_patch::edit::Edit::Depth {
			index: 1,
			depth: -0.25,
		})
	);

	// Anything that changes the shape of the graph still rebuilds.
	assert_eq!(
		live_edit(r#"{"op":"add","kind":"mixer","x":0,"y":0}"#),
		None
	);
	assert_eq!(
		live_edit(r#"{"op":"connect","from":[1,0],"to":[2,0]}"#),
		None
	);
	assert_eq!(live_edit(r#"{"op":"set_points","id":4,"points":[]}"#), None);
}

/// An audio input sums: the second wire is another source into the same bus, and
/// the same wire again would only be louder, so it is answered instead of stacked.
#[test]
fn a_second_wire_into_an_audio_input_adds() {
	let shared = PatcherShared::default();
	assert!(
		shared
			.set_text("node 0 input:audio 0 0\nnode 1 input:audio 0 100\nnode 2 out:audio 300 0\n")
	);

	let connect = |body: &str| -> serde_json::Value {
		let request = ProtocolRequest {
			method: "POST",
			path: "/op",
			query: None,
			body: body.as_bytes(),
		};

		let answer = route(&request, &shared).expect("the op route owns /op");

		serde_json::from_slice(&answer.body).expect("json")
	};

	let first = connect(r#"{"op":"connect","from":[0,0],"to":[2,0]}"#);
	assert_eq!(first["ok"], true);
	assert_eq!(first["wires"], 1);

	let second = connect(r#"{"op":"connect","from":[1,0],"to":[2,0]}"#);
	assert_eq!(second["ok"], true);
	assert_eq!(second["wires"], 2);

	let again = connect(r#"{"op":"connect","from":[0,0],"to":[2,0]}"#);
	assert_eq!(again["duplicate"], true);

	assert_eq!(
		shared.graph.lock().expect("the graph lock").edges.len(),
		2,
		"a repeated wire stacked a second copy"
	);
}

/// A table input mixes as well: both tables stay wired, and the engine divides
/// what it sums.
#[test]
fn a_second_wire_into_a_table_input_mixes() {
	let shared = PatcherShared::default();
	assert!(
		shared.set_text("node 0 table:shape 0 0\nnode 1 table:shape 0 100\nnode 2 adsr 300 0\n")
	);

	let connect = |body: &str| -> serde_json::Value {
		let request = ProtocolRequest {
			method: "POST",
			path: "/op",
			query: None,
			body: body.as_bytes(),
		};

		let answer = route(&request, &shared).expect("the op route owns /op");

		serde_json::from_slice(&answer.body).expect("json")
	};

	let first = connect(r#"{"op":"connect","from":[0,0],"to":[2,1]}"#);
	assert_eq!(first["wires"], 1);

	let second = connect(r#"{"op":"connect","from":[1,0],"to":[2,1]}"#);
	assert_eq!(second["wires"], 2);

	let again = connect(r#"{"op":"connect","from":[0,0],"to":[2,1]}"#);
	assert_eq!(again["duplicate"], true);

	assert_eq!(
		shared.graph.lock().expect("the graph lock").edges.len(),
		2,
		"the table input dropped one of its wires"
	);
}

#[test]
fn a_sample_posted_to_a_node_is_fitted_into_it() {
	let (graph, modal) = modal_graph();
	let shared = PatcherShared::default();

	*shared.graph.lock().expect("the graph lock") = graph;

	let body = post(&shared, modal);
	assert!(body.contains("\"ok\":true"), "{body}");
	assert!(body.contains("\"note\":57"), "{body}");
	assert!(
		shared.slots.fitted(modal).current().is_some(),
		"the fitted table never reached the node"
	);

	let graph = shared.graph();
	let node = graph
		.get(i_am_patch::graph::NodeId(modal))
		.expect("the node");
	assert_eq!(node.params.get("instrument"), Some(&5.0));
	assert_eq!(node.params.get("derive"), Some(&1.0));
}

#[test]
fn a_node_with_a_fitted_sample_plays() {
	let (graph, modal) = modal_graph();
	let shared = PatcherShared::default();

	*shared.graph.lock().expect("the graph lock") = graph;
	post(&shared, modal);

	let graph = shared.graph();
	let note = NoteEvent::NoteOn {
		channel: 0,
		note: 57,
		velocity: 1.0,
	};
	let rendered =
		Engine::render_graph_with(&graph, 48_000, 0.5, &[(0, note)], &shared.slots, None)
			.expect("the engine");
	let peak = rendered
		.iter()
		.fold(0.0f32, |peak, frame| peak.max(frame[0].abs()));

	assert!(peak > 1e-4, "the fitted node was silent: {peak}");
}

/// The page connects the instance it is looking at: the window is where the user
/// says which broker, so the connect has to be a route and not a flag.
#[test]
fn the_page_connects_the_instance_it_is_looking_at() {
	use i_am_bridge::{AgentLink, BrokerOptions, Mode};

	let broker = i_am_bridge::start(BrokerOptions {
		token: "t".to_string(),
		mode: Mode::Full,
		port: 0,
		publish: None,
	})
	.expect("a broker");
	let shared = std::sync::Arc::new(PatcherShared::default());
	let body = format!(
		"{{\"connect\":{{\"address\":\"{}\",\"token\":\"t\"}}}}",
		broker.address()
	);
	let connect = ProtocolRequest {
		method: "POST",
		path: "/bridge",
		query: None,
		body: body.as_bytes(),
	};
	let answer = route_linked(&connect, &shared, Origin::Page).expect("the bridge route");

	assert_eq!(
		serde_json::from_slice::<Value>(&answer.body).expect("json")["ok"],
		true,
		"{:?}",
		String::from_utf8_lossy(&answer.body)
	);

	let mut agent = AgentLink::connect(&broker.address().to_string(), "t").expect("an agent");
	let mut listed = Vec::new();

	for _ in 0..100 {
		listed = agent.list().expect("a list");

		if !listed.is_empty() {
			break;
		}

		std::thread::sleep(std::time::Duration::from_millis(20));
	}

	assert_eq!(listed.len(), 1, "the instance never reached the broker");
	assert_eq!(listed[0]["online"], true);

	// Leaving the broker takes it off the list again.
	let leave = ProtocolRequest {
		method: "POST",
		path: "/bridge",
		query: None,
		body: br#"{"disconnect":true}"#,
	};

	assert!(route_linked(&leave, &shared, Origin::Page).is_some());

	let gone = ProtocolRequest {
		method: "GET",
		path: "/bridge",
		query: None,
		body: &[],
	};
	let after_leave = route(&gone, &shared).expect("the bridge route").body;

	assert!(
		String::from_utf8_lossy(&after_leave).contains("\"id\":null"),
		"the link is still there: {:?}",
		String::from_utf8_lossy(&after_leave)
	);

	// It stays in the list for a while, marked offline: an agent that was editing
	// it should see that it left rather than find a hole where it was.
	let mut after = Vec::new();

	for _ in 0..250 {
		after = agent.list().expect("a list");

		if after.first().map(|patch| &patch["online"]) == Some(&json!(false)) {
			break;
		}

		std::thread::sleep(std::time::Duration::from_millis(20));
	}

	assert_eq!(after.len(), 1);
	assert_eq!(
		after[0]["online"],
		false,
		"the broker still thinks it is here: {}",
		serde_json::json!({ "patches": after })
	);
	assert_eq!(after[0]["writable"], false);
}

/// A token typed wrong says so, and leaves the instance exactly as it was: no
/// id, no `online`, nothing for an agent to find.
#[test]
fn a_wrong_token_does_not_claim_to_be_connected() {
	use i_am_bridge::{BrokerOptions, Mode};

	let broker = i_am_bridge::start(BrokerOptions {
		token: "t".to_string(),
		mode: Mode::Full,
		port: 0,
		publish: None,
	})
	.expect("a broker");
	let shared = std::sync::Arc::new(PatcherShared::default());
	let body = format!(
		"{{\"connect\":{{\"address\":\"{}\",\"token\":\"wrong\"}}}}",
		broker.address()
	);
	let connect = ProtocolRequest {
		method: "POST",
		path: "/bridge",
		query: None,
		body: body.as_bytes(),
	};
	let answer = route_linked(&connect, &shared, Origin::Page).expect("the bridge route");
	let answer: Value = serde_json::from_slice(&answer.body).expect("json");

	assert_eq!(answer["ok"], false);
	assert!(
		answer["error"]
			.as_str()
			.unwrap_or_default()
			.contains("bad token"),
		"the window has nothing to say: {answer}"
	);

	let state = ProtocolRequest {
		method: "GET",
		path: "/bridge",
		query: None,
		body: &[],
	};
	let state: Value =
		serde_json::from_slice(&route(&state, &shared).expect("the route").body).expect("json");

	assert_eq!(state["id"], Value::Null);
	assert_eq!(
		state["online"], false,
		"a refused link claimed to be online"
	);
}

/// A patch with a voice group is played by voices, so `/render` has to play it
/// the same way: a plain engine renders it silent, which reads as a broken patch.
#[test]
fn a_polyphonic_patch_renders_sound() {
	let shared = PatcherShared::default();
	let graph = "node 0 input:midi 0 120\nnode 1 voice:in 300 120\nnode 2 synth:additive 600 120\nnode 3 voice:out 1200 120\nnode 4 out:audio 1500 120\nconnect 0.midi -> 1.midi\nconnect 1.midi -> 2.notes\nconnect 2.audio -> 3.audio\nconnect 3.audio -> 4.audio\n";
	let text = ProtocolRequest {
		method: "POST",
		path: "/text",
		query: None,
		body: graph.as_bytes(),
	};
	let answer = route(&text, &shared).expect("the text route");
	assert_eq!(
		serde_json::from_slice::<Value>(&answer.body).expect("json")["ok"],
		true,
		"the graph did not load: {:?}",
		String::from_utf8_lossy(&answer.body)
	);

	let render = ProtocolRequest {
		method: "GET",
		path: "/render",
		query: Some("seconds=0.5&note=57"),
		body: &[],
	};
	let wav = route(&render, &shared).expect("the render route").body;
	let data = wav
		.windows(4)
		.position(|window| window == b"data")
		.expect("a data chunk")
		+ 8;

	assert!(
		wav[data..].iter().any(|byte| *byte != 0),
		"a polyphonic patch rendered silence"
	);
}
/// A graph written as text that does not parse says which line, and leaves the
/// graph that was playing alone.
#[test]
fn a_refused_text_names_the_line_and_changes_nothing() {
	let shared = PatcherShared::default();
	let before = shared.text();
	let text = ProtocolRequest {
		method: "POST",
		path: "/text",
		query: None,
		body: b"node 0 input:midi 0 120\nconnect 0.audio -> 9.audio\n",
	};
	let answer = route(&text, &shared).expect("the text route");
	let answer: Value = serde_json::from_slice(&answer.body).expect("json");

	assert_eq!(answer["ok"], false);
	let error = answer["error"].as_str().unwrap_or_default();
	assert!(
		error.starts_with("line 2"),
		"no line in the refusal: {error}"
	);
	assert_eq!(
		shared.text(),
		before,
		"a refused graph replaced the playing one"
	);
}

/// An address with nothing behind it says so in words that name the address.
#[test]
fn an_address_with_no_broker_says_so() {
	let shared = std::sync::Arc::new(PatcherShared::default());
	// Port 1 is never a broker, and nothing else listens there either.
	let connect = ProtocolRequest {
		method: "POST",
		path: "/bridge",
		query: None,
		body: br#"{"connect":{"address":"127.0.0.1:1","token":"t"}}"#,
	};
	let answer = route_linked(&connect, &shared, Origin::Page).expect("the bridge route");
	let answer: Value = serde_json::from_slice(&answer.body).expect("json");

	assert_eq!(answer["ok"], false);
	assert!(
		answer["error"]
			.as_str()
			.unwrap_or_default()
			.contains("no broker at 127.0.0.1:1"),
		"the refusal does not name the address: {answer}"
	);
}
/// An op that cannot be done says what was wrong, with the names to fix: a
/// silent no-op is worse than a refusal, because the caller believes it.
#[test]
fn an_op_that_cannot_be_done_says_why() {
	let shared = PatcherShared::default();
	let cases = [
		(
			"{\"op\":\"add\",\"kind\":\"nope\"}",
			"unknown kind \"nope\"",
		),
		("{\"op\":\"remove\",\"id\":42}", "no node 42"),
		(
			"{\"op\":\"param\",\"id\":99,\"key\":\"gain\",\"value\":1}",
			"no node 99",
		),
		(
			"{\"op\":\"param\",\"id\":0,\"key\":\"nope\",\"value\":1}",
			"has no parameter \"nope\"",
		),
		(
			"{\"op\":\"connect\",\"from\":[0,0],\"to\":[99,0]}",
			"no node 99",
		),
		(
			"{\"op\":\"connect\",\"from\":[0,3],\"to\":[1,0]}",
			"has no output port 3",
		),
		(
			"{\"op\":\"disconnect\",\"index\":40}",
			"there is no wire 40",
		),
	];

	for (body, expected) in cases {
		let request = ProtocolRequest {
			method: "POST",
			path: "/op",
			query: None,
			body: body.as_bytes(),
		};
		let answer = route(&request, &shared).expect("the op route");
		let answer: Value = serde_json::from_slice(&answer.body).expect("json");
		let error = answer["error"].as_str().unwrap_or_default();

		assert_eq!(answer["ok"], false, "{body}");
		assert!(
			error.contains(expected),
			"{body} said {error:?}, not {expected:?}"
		);
	}
}
/// The point of the bridge: an agent outside the host edits a patch through the
/// same routes the page uses, and the graph it touches is the real one.
#[test]
fn an_agent_drives_the_graph_through_the_bridge() {
	use i_am_bridge::{AgentLink, BrokerOptions, Mode};

	let shared = std::sync::Arc::new(PatcherShared::default());
	let broker = i_am_bridge::start(BrokerOptions {
		token: "t".to_string(),
		mode: Mode::Full,
		port: 0,
		publish: None,
	})
	.expect("a broker");
	shared.bridge.lock().expect("the bridge lock").online = true;

	let link = crate::bridge::start(
		shared.clone(),
		crate::bridge::BridgeOptions {
			address: broker.address().to_string(),
			token: "t".to_string(),
			name: "Test".to_string(),
		},
	)
	.expect("a link");
	let mut agent = AgentLink::connect(&broker.address().to_string(), "t").expect("an agent");

	// The instance registers asynchronously; the list is the only way to know.
	let mut id = None;

	for _ in 0..100 {
		if let Some(first) = agent.list().expect("a list").first() {
			id = first["id"].as_str().map(str::to_string);

			break;
		}

		std::thread::sleep(std::time::Duration::from_millis(20));
	}

	let id = id.expect("the instance to register");
	let before = shared.graph().nodes.len();
	let add = br#"{"op":"add","kind":"mod:delay","x":0,"y":600}"#;
	let answer = agent.call(&id, "POST", "/op", None, add).expect("a call");

	assert_eq!(
		answer.status,
		200,
		"{}",
		String::from_utf8_lossy(&answer.body)
	);
	assert_eq!(shared.graph().nodes.len(), before + 1, "the graph moved");

	// The change is attributed: this is what the window shows as "an agent was here".
	let state = route(
		&ProtocolRequest {
			method: "GET",
			path: "/state",
			query: None,
			body: &[],
		},
		&shared,
	)
	.expect("the state route");

	assert!(
		String::from_utf8_lossy(&state.body).contains("\"author\":\"agent\""),
		"{:?}",
		String::from_utf8_lossy(&state.body)
	);

	// A read goes through the same door.
	let text = agent.call(&id, "GET", "/text", None, &[]).expect("a read");

	assert_eq!(text.status, 200);
	assert!(String::from_utf8_lossy(&text.body).contains("mod:delay"));

	// The user's lock reaches the instance: the page flips it, the link pushes it,
	// the broker refuses, and the instance would refuse again if it got through.
	shared.bridge.lock().expect("the bridge lock").locked = true;

	for _ in 0..100 {
		let listed = agent.list().expect("a list");

		if listed.first().map(|patch| &patch["locked"]) == Some(&json!(true)) {
			break;
		}

		std::thread::sleep(std::time::Duration::from_millis(20));
	}

	let refused = agent.call(&id, "POST", "/op", None, add).expect("a call");

	assert_eq!(refused.status, 423);
	assert_eq!(shared.graph().nodes.len(), before + 1, "nothing moved");

	// An agent may ask for a name; the user answers it, so the link queues it and
	// the name does not move until the page says so.
	let asked = agent
		.ask(json!({ "rename": { "to": id, "name": "Lead 2" } }))
		.expect("a request");

	assert_eq!(asked["reply"]["status"], 202);
	assert_eq!(
		agent.list().expect("a list")[0]["name"],
		"Test",
		"a name is not taken without the user"
	);

	let request = ProtocolRequest {
		method: "GET",
		path: "/bridge",
		query: None,
		body: &[],
	};
	let pending = route(&request, &shared).expect("the bridge route").body;

	assert!(
		String::from_utf8_lossy(&pending).contains("Lead 2"),
		"the page has nothing to ask about: {pending:?}"
	);

	let accept = ProtocolRequest {
		method: "POST",
		path: "/bridge",
		query: None,
		body: br#"{"accept": true}"#,
	};

	assert!(route(&accept, &shared).is_some());

	for _ in 0..100 {
		if agent.list().expect("a list")[0]["name"] == json!("Lead 2") {
			break;
		}

		std::thread::sleep(std::time::Duration::from_millis(20));
	}

	assert_eq!(agent.list().expect("a list")[0]["name"], "Lead 2");

	drop(link);
	drop(broker);
}

/// An agent has never seen the page: the index at `/api` is what tells it that a
/// route exists at all. So every route the page calls has to be listed there, and
/// every GET it lists has to be answered -- an index that lies is worse than none.
#[test]
fn the_api_lists_what_the_page_uses() {
	let page = i_am_patch::PAGE_JS;
	let mut asked: Vec<&str> = Vec::new();

	for marker in ["fetch(\"", "fetch(`"] {
		for (index, _) in page.match_indices(marker) {
			let rest = &page[index + marker.len()..];
			let end = rest.find(['"', '`', '?', '$']).unwrap_or(0);
			let path = &rest[..end];

			if path.starts_with('/') && path.len() > 1 {
				asked.push(path);
			}
		}
	}

	for path in &asked {
		assert!(
			API_ROUTES.iter().any(|(_, listed, _)| listed == path),
			"the page calls {path}, which the API index does not list"
		);
	}

	let shared = PatcherShared::default();

	for (method, path, _) in API_ROUTES {
		if !method.contains("GET") {
			continue;
		}

		let request = ProtocolRequest {
			method: "GET",
			path,
			query: None,
			body: &[],
		};

		assert!(
			route(&request, &shared).is_some(),
			"{path} is in the index but nothing answers it"
		);
	}
}

/// A step taken back is a change to the patch, so it is the API's: an agent that
/// edited a graph has to be able to put it back the way a person can. What the
/// page keeps is only *where* a step begins.
#[test]
fn the_api_takes_a_step_back_and_forward() {
	let shared = PatcherShared::default();
	let before = shared.graph().nodes.len();

	assert_eq!(
		shared.history_state(),
		(false, false),
		"a fresh patch has no steps"
	);

	shared.mark_history(Origin::Page);
	let added = op(&shared, r#"{"op":"add","kind":"mod:delay","x":0,"y":600}"#);

	assert_eq!(added["ok"], true, "the node was added: {added}");
	assert_eq!(shared.graph().nodes.len(), before + 1);
	assert_eq!(shared.history_state(), (true, false));

	assert!(shared.undo(Origin::Page), "the step was taken back");
	assert_eq!(shared.graph().nodes.len(), before, "the node came back out");
	assert_eq!(shared.history_state(), (false, true));

	assert!(shared.redo(Origin::Page), "the step was taken again");
	assert_eq!(shared.graph().nodes.len(), before + 1);
	assert_eq!(shared.history_state(), (true, false));

	// A mark over a graph that has not moved is not a second step: the page
	// marks before every op, and a burst of them would fill the stack.
	let fresh = PatcherShared::default();
	fresh.mark_history(Origin::Page);
	fresh.mark_history(Origin::Page);
	assert_eq!(fresh.history_state(), (true, false));

	assert!(fresh.undo(Origin::Page));
	assert!(
		!fresh.undo(Origin::Page),
		"two marks of one graph are one step"
	);
}

/// Everything the page keeps for itself, and why: each one is how the view looks,
/// not what the patch holds. The list is the whole of it -- a new piece of page
/// state has to be added here, which is the moment to ask whether it belongs on
/// the API's side of the line.
const PAGE_OWNED: &[(&str, &str)] = &[
	("card sizes", "i_am_patch.sizes"),
	("the snap switch", "i_am_patch.snap"),
	("the selection", "const selection = new Set()"),
	("the view", "let view = { x: 30, y: 30, zoom: 1 }"),
	("the clipboard", "let clipboard = null"),
	("the tidy layout", "function tidyPlaces"),
	("where a drag begins", "function mutationKey"),
];

#[test]
fn the_page_keeps_only_the_view() {
	let page = i_am_patch::PAGE_JS;

	for (name, marker) in PAGE_OWNED {
		assert!(
			page.contains(marker),
			"{name} is registered as the page's, but {marker:?} is gone: update the list"
		);
	}

	for gone in ["undoStack", "redoStack"] {
		assert!(
			!page.contains(gone),
			"the page keeps {gone}: undo belongs to the API, or an agent cannot do it"
		);
	}
}

/// A headless instance has no host to report a tempo, so the route is where one
/// comes from: a synced envelope then counts in beats the way it does in a DAW.
#[test]
fn the_tempo_can_be_set_without_a_host() {
	let shared = PatcherShared::default();

	let read = || -> serde_json::Value {
		let request = ProtocolRequest {
			method: "GET",
			path: "/transport",
			query: None,
			body: &[],
		};

		serde_json::from_slice(&route(&request, &shared).expect("the transport route").body)
			.expect("json")
	};

	assert_eq!(read()["tempo"], serde_json::Value::Null);

	let request = ProtocolRequest {
		method: "POST",
		path: "/transport",
		query: Some("tempo=140"),
		body: &[],
	};
	route(&request, &shared).expect("the transport route");
	assert_eq!(read()["tempo"], 140.0);

	// A body works too, which is what a JSON client sends.
	let request = ProtocolRequest {
		method: "POST",
		path: "/transport",
		query: None,
		body: br#"{"tempo":90}"#,
	};
	route(&request, &shared).expect("the transport route");
	assert_eq!(shared.tempo(), Some(90.0));

	// Zero is not a tempo, and the answer says so rather than storing it.
	let request = ProtocolRequest {
		method: "POST",
		path: "/transport",
		query: Some("tempo=0"),
		body: &[],
	};
	let answer = route(&request, &shared).expect("the route");
	let answer: serde_json::Value = serde_json::from_slice(&answer.body).expect("json");

	assert_eq!(answer["ok"], false);
	assert_eq!(shared.tempo(), Some(90.0));
}

/// The page's settings are this machine's, not the patch's: a drag that pans here
/// still pans after a restart, and a page that has never written the file is told
/// so rather than being handed a default as if it had chosen one.
#[test]
fn the_page_settings_are_a_file_beside_the_user() {
	let path = std::env::temp_dir().join("i_am_patch_product_prefs_route.json");
	let _ = std::fs::remove_file(&path);

	let mut shared = PatcherShared::default();
	shared.set_prefs_path(&path);

	let read = || -> serde_json::Value {
		let request = ProtocolRequest {
			method: "GET",
			path: "/prefs",
			query: None,
			body: &[],
		};

		serde_json::from_slice(&route(&request, &shared).expect("the prefs route").body)
			.expect("json")
	};

	let before = read();

	assert_eq!(before["canvas_drag"], "box");
	assert_eq!(before["snap"], true);
	assert_eq!(before["stored"], false);

	let request = ProtocolRequest {
		method: "POST",
		path: "/prefs",
		query: None,
		body: br#"{"canvas_drag":"pan","snap":false}"#,
	};
	let answer: serde_json::Value =
		serde_json::from_slice(&route(&request, &shared).expect("the route").body).expect("json");

	assert_eq!(answer["canvas_drag"], "pan");

	// Written, not only answered: the next window reads the file, not this state.
	assert_eq!(shared.prefs().canvas_drag, crate::prefs::DragMode::Pan);
	assert!(!shared.prefs().snap);
	assert_eq!(read()["stored"], true);
	assert_eq!(read()["canvas_drag"], "pan");

	let _ = std::fs::remove_file(&path);
}

/// A value that is not one is refused, and nothing is written for it.
#[test]
fn a_page_setting_that_is_not_one_is_refused() {
	let path = std::env::temp_dir().join("i_am_patch_product_prefs_refused.json");
	let _ = std::fs::remove_file(&path);

	let mut shared = PatcherShared::default();
	shared.set_prefs_path(&path);

	let request = ProtocolRequest {
		method: "POST",
		path: "/prefs",
		query: None,
		body: br#"{"canvas_drag":"orbit"}"#,
	};
	let answer: serde_json::Value =
		serde_json::from_slice(&route(&request, &shared).expect("the route").body).expect("json");

	assert_eq!(answer["ok"], false);
	assert!(
		answer["error"]
			.as_str()
			.unwrap_or_default()
			.contains("box or pan"),
		"{answer}"
	);
	assert!(!path.exists(), "nothing was written for a refused value");

	let _ = std::fs::remove_file(&path);
}
