//! The op dispatcher an agent drives the graph with.

use super::*;

use super::json::{no_node, param_names};

pub(super) fn op(shared: &PatcherShared, body: &str) -> Value {
	let Ok(value) = serde_json::from_str::<Value>(body) else {
		return json!({ "error": "bad json" });
	};
	let mut graph = shared.graph.lock().expect("the graph lock");
	let id = |value: &Value| NodeId(value.as_u64().unwrap_or(u64::MAX) as u32);

	match value["op"].as_str().unwrap_or("") {
		"add" => {
			let kind = value["kind"].as_str().unwrap_or("");
			let x = value["x"].as_f64().unwrap_or(0.0) as f32;
			let y = value["y"].as_f64().unwrap_or(0.0) as f32;

			match graph.add_node(kind, (x, y)) {
				Some(id) => json!({ "ok": true, "id": id.0 }),
				None => refused(format!(
					"unknown kind \"{kind}\": GET /catalog lists the ones there are"
				)),
			}
		}
		"move" => {
			let id = id(&value["id"]);

			if !graph.nodes.iter().any(|node| node.id == id) {
				return no_node(&graph, id);
			}

			if let Some(node) = graph.nodes.iter_mut().find(|node| node.id == id) {
				node.position.0 = value["x"].as_f64().unwrap_or(0.0) as f32;
				node.position.1 = value["y"].as_f64().unwrap_or(0.0) as f32;
			}

			json!({ "ok": true })
		}
		"connect" => {
			let from = (
				id(&value["from"][0]),
				value["from"][1].as_u64().unwrap_or(0) as usize,
			);
			let to = (
				id(&value["to"][0]),
				value["to"][1].as_u64().unwrap_or(0) as usize,
			);
			// An edge to nowhere is not a no-op worth a 200: the caller mistyped an
			// id or a port, and nothing will ever sound.
			let (source_kind, out_ports) = {
				let Some(node) = graph.get(from.0) else {
					return no_node(&graph, from.0);
				};

				(node.kind.id, node.kind.outputs.len())
			};
			let (target_kind, in_ports) = {
				let Some(node) = graph.get(to.0) else {
					return no_node(&graph, to.0);
				};

				(node.kind.id, node.kind.inputs)
			};

			if from.1 >= out_ports {
				return refused(format!(
					"{source_kind} (node {}) has no output port {}: it has {out_ports}",
					from.0.0, from.1
				));
			}

			let Some(input) = in_ports.get(to.1) else {
				return refused(format!(
					"{target_kind} (node {}) has no input port {}: it has {}",
					to.0.0,
					to.1,
					in_ports.len()
				));
			};

			// An audio input sums every wire into it -- the engine adds the buffers
			// (`Engine::plan`) -- so a second one is another source into the same bus,
			// not a replacement. A table or oscillator input is mixed the same way where
			// it is read (`SumTable`/`SumOsc`, divided by the count, so a second table
			// changes the timbre and not the level). The same wire twice would only be
			// louder, so it is answered rather than stacked.
			if matches!(
				input.kind,
				SignalKind::Audio(_) | SignalKind::Wavetable | SignalKind::Osc
			) {
				let wire = i_am_patch::graph::Edge { from, to };

				if graph.edges.contains(&wire) {
					return json!({ "ok": true, "replaced": 0, "duplicate": true });
				}

				graph.connect(from, to);

				return json!({
					"ok": true,
					"replaced": 0,
					"wires": graph.edges.iter().filter(|edge| edge.to == to).count(),
				});
			}

			let mut replaced = 0;

			// Every other kind of input takes one wire: a control or a table has
			// nothing to add, so an older wire into the same input gives way.
			let mut index = 0;

			while index < graph.edges.len() {
				if graph.edges[index].to == to {
					graph.remove_edge(index);
					replaced += 1;
				} else {
					index += 1;
				}
			}

			graph.connect(from, to);
			json!({ "ok": true, "replaced": replaced })
		}
		"disconnect" => {
			let Some(index) = value["index"].as_u64() else {
				return refused("a disconnect needs the wire's index".to_string());
			};
			let index = index as usize;

			if index >= graph.edges.len() {
				return refused(format!(
					"there is no wire {index}: the graph has {}",
					graph.edges.len()
				));
			}

			graph.remove_edge(index);
			json!({ "ok": true })
		}
		"set_points" => {
			let id = id(&value["id"]);
			let mut points = Vec::new();

			if let Some(items) = value["points"].as_array() {
				for item in items {
					points.push(i_am_patch::graph::Point {
						time: item[0].as_f64().unwrap_or(0.0) as f32,
						value: item[1].as_f64().unwrap_or(0.0) as f32,
						bend: item[2].as_f64().unwrap_or(0.0) as f32,
					});
				}
			}

			let ok = if value["curve"].as_str() == Some("velocity") {
				graph.set_velocity_points(id, points)
			} else {
				graph.set_points(id, points)
			};

			json!({ "ok": ok })
		}
		"mod_mode" => {
			let done = graph.set_modulation_mode(
				value["index"].as_u64().unwrap_or(u64::MAX) as usize,
				if value["mode"].as_str() == Some("base") {
					i_am_patch::graph::ModulationMode::FromBase
				} else {
					i_am_patch::graph::ModulationMode::Centered
				},
			);
			json!({ "ok": done })
		}
		"mod_depth" => {
			let done = graph.set_modulation_depth(
				value["index"].as_u64().unwrap_or(u64::MAX) as usize,
				value["depth"].as_f64().unwrap_or(0.0) as f32,
			);
			json!({ "ok": done })
		}
		"unmodulate" => {
			graph.remove_modulation(value["index"].as_u64().unwrap_or(u64::MAX) as usize);
			json!({ "ok": true })
		}
		"duplicate" => {
			let source = id(&value["id"]);
			let Some(node) = graph.get(source).cloned() else {
				return no_node(&graph, source);
			};
			let new_id = graph.add_node(
				node.kind.id,
				(node.position.0 + 40.0, node.position.1 + 40.0),
			);

			if let Some(new_id) = new_id {
				for (key, value) in &node.params {
					graph.set_param(new_id, key, *value);
				}

				if let Some(note) = &node.text {
					graph.set_text(new_id, note.clone());
				}

				// The table, sample or response the source plays comes along: it lives
				// in the slots, by id, not in the parameters this copied.
				shared.slots.copy(source.0, new_id.0);
			}

			json!({ "ok": true, "id": new_id.map(|id| id.0) })
		}
		"replace" => {
			let kind = value["kind"].as_str().unwrap_or("");
			let id = id(&value["id"]);

			if !graph.nodes.iter().any(|node| node.id == id) {
				return no_node(&graph, id);
			}

			if i_am_patch::graph::node(kind).is_none() {
				return refused(format!(
					"unknown kind \"{kind}\": GET /catalog lists the ones there are"
				));
			}

			json!({ "ok": graph.replace_kind(id, kind) })
		}
		"remove" => {
			let id = id(&value["id"]);

			if !graph.nodes.iter().any(|node| node.id == id) {
				return no_node(&graph, id);
			}

			graph.remove_node(id);
			// The node is gone, so is everything it owned: the slot payloads and
			// the bookkeeping are keyed by id, and that id will be handed out again.
			shared.forget_node(id.0);
			json!({ "ok": true })
		}
		"param" => {
			let id = id(&value["id"]);
			let key = value["key"].as_str().unwrap_or("");

			let Some(node) = graph.get(id) else {
				return no_node(&graph, id);
			};

			if !node.kind.params.iter().any(|param| param.name == key) {
				let what = format!(
					"{} (node {}) has no parameter \"{key}\"; it has {}",
					node.kind.id,
					id.0,
					param_names(node)
				);

				return refused(what);
			}

			let done = graph.set_param(id, key, value["value"].as_f64().unwrap_or(0.0) as f32);
			json!({ "ok": done })
		}
		// A note on the canvas. It is written into the graph so it saves and
		// undoes with the patch, but it is not a graph *change*: see the route
		// below, which does not rebuild for it.
		"text" => {
			let note = value["text"].as_str().unwrap_or("").to_string();
			let id = id(&value["id"]);

			if !graph.nodes.iter().any(|node| node.id == id) {
				return no_node(&graph, id);
			}

			let done = graph.set_text(id, note);
			json!({ "ok": done })
		}
		"modulate" => {
			let from = (
				id(&value["from"][0]),
				value["from"][1].as_u64().unwrap_or(0) as usize,
			);
			let target = id(&value["to"][0]);
			let key = value["to"][1].as_str().unwrap_or("");
			let depth = value["depth"].as_f64().unwrap_or(0.0) as f32;
			let Some(node) = graph.get(target) else {
				return no_node(&graph, target);
			};

			let Some(param) = node
				.kind
				.params
				.iter()
				.find(|param| param.name == key)
				.map(|param| param.name)
			else {
				let what = format!(
					"{} (node {}) has no parameter \"{key}\"; it has {}",
					node.kind.id,
					target.0,
					param_names(node)
				);

				return refused(what);
			};

			graph.modulate(from, (target, param), depth);
			json!({ "ok": true })
		}
		other => json!({ "error": format!("unknown op {other}") }),
	}
}
