//! The routes that move a file in: samples, wavetables, impulse responses.

use super::*;

/// The script one node runs, whichever product's it is.
pub(super) fn node_script(shared: &PatcherShared, node: u32) -> Option<i_am_patch::ScriptSlot> {
	let kind = shared
		.graph()
		.get(i_am_patch::graph::NodeId(node))
		.map(|node| node.kind.id)?;

	match kind {
		"mod:script_mapper" | "mod:script_distortion" => shared.slots.script_slot(node, kind),
		"synth:script" | "table:script" => {
			Some(i_am_patch::ScriptSlot::Synth(shared.slots.script(node)))
		}
		_ => None,
	}
}

/// Whether an op only writes a note. Nothing plays a note, so nothing is rebuilt
/// for it: the string reaches the patch text through the graph it was written into.
pub(super) fn writes_text(body: &str) -> bool {
	serde_json::from_str::<Value>(body)
		.ok()
		.and_then(|value| value["op"].as_str().map(|op| op == "text"))
		.unwrap_or(false)
}

/// The edit an op makes without changing the graph's shape, if it is one.
///
/// Everything else — a node, a wire, a curve, a new modulation — needs the
/// engine rebuilt, and a rebuild is what cuts the notes.
pub(super) fn live_edit(body: &str) -> Option<i_am_patch::edit::Edit> {
	let value: Value = serde_json::from_str(body).ok()?;

	match value["op"].as_str()? {
		"param" => Some(i_am_patch::edit::Edit::Param {
			node: i_am_patch::graph::NodeId(value["id"].as_u64()? as u32),
			key: value["key"].as_str()?.to_string(),
			value: value["value"].as_f64()? as f32,
		}),
		"mod_depth" => Some(i_am_patch::edit::Edit::Depth {
			index: value["index"].as_u64()? as usize,
			depth: value["depth"].as_f64()? as f32,
		}),
		"mod_mode" => Some(i_am_patch::edit::Edit::Mode {
			index: value["index"].as_u64()? as usize,
			mode: if value["mode"].as_str() == Some("base") {
				i_am_patch::graph::ModulationMode::FromBase
			} else {
				i_am_patch::graph::ModulationMode::Centered
			},
		}),
		_ => None,
	}
}

/// The sample a sampler node plays: a GET describes it, a POST loads a WAV.
///
/// The slot is the page's, so the import reaches the voice the way the
/// product's own page does, without a rebuild.
pub(super) fn sampler_route(request: &ProtocolRequest<'_>, shared: &PatcherShared) -> String {
	let slot = shared.slots.sample(query_node(request));

	if request.method == "GET" {
		return i_am_patch::sample_preview(&slot);
	}

	// The sampler hero's Slice button works on what the slot already holds, and
	// its gestures add, move and take marks off.
	if let Some(action) = query_value(request, "action") {
		let mode = query_value(request, "mode").unwrap_or("grid");
		let at = query_value(request, "at")
			.and_then(|value| value.parse::<f32>().ok())
			.unwrap_or(0.0);
		let to = query_value(request, "to")
			.and_then(|value| value.parse::<f32>().ok())
			.unwrap_or(at);

		return match action {
			"slices" => match i_am_patch::generate_slices(&slot, mode) {
				Ok(count) => json!({ "ok": true, "slices": count }).to_string(),
				Err(error) => json!({ "ok": false, "error": error }).to_string(),
			},
			_ => match i_am_patch::edit_slices(&slot, action, at, to) {
				Ok(count) => json!({ "ok": true, "slices": count }).to_string(),
				Err(error) => json!({ "ok": false, "error": error }).to_string(),
			},
		};
	}

	let name = query_name(request, "sample");

	match i_am_patch::import_sample(&slot, request.body, &name) {
		Ok((name, samples, seconds)) => json!({
			"ok": true,
			"name": name,
			"samples": samples,
			"seconds": seconds,
		})
		.to_string(),
		Err(error) => json!({ "ok": false, "error": error }).to_string(),
	}
}

/// The wavetable a shapes node plays: a GET describes it, a POST loads a WAV.
pub(super) fn waves_route(request: &ProtocolRequest<'_>, shared: &PatcherShared) -> String {
	let slot = shared.slots.waves(query_node(request));

	if request.method == "GET" {
		return i_am_patch::waves_preview(&slot);
	}

	// The shape hero's buttons edit the table in place; an upload replaces it.
	if let Some(action) = query_value(request, "action") {
		let frame = query_value(request, "frame").and_then(|frame| frame.parse::<usize>().ok());

		return match i_am_patch::edit_waves(&slot, action, frame) {
			Ok(count) => json!({ "ok": true, "count": count }).to_string(),
			Err(error) => json!({ "ok": false, "error": error }).to_string(),
		};
	}

	let name = query_name(request, "table");

	match i_am_patch::import_waves(&slot, request.body, &name, query_value(request, "mode")) {
		Ok((name, frames)) => json!({ "ok": true, "name": name, "frames": frames }).to_string(),
		Err(error) => json!({ "ok": false, "error": error }).to_string(),
	}
}

/// The response a convolver node plays: a GET describes it, a POST loads one.
pub(super) fn ir_route(request: &ProtocolRequest<'_>, shared: &PatcherShared) -> String {
	let slot = shared.slots.ir(query_node(request));

	if request.method == "GET" {
		return slot.json();
	}

	// Dragging the dots on the picture moves the fades; a file replaces the lot.
	if let (Some(fade_in), Some(fade_out)) = (
		query_value(request, "fade_in").and_then(|value| value.parse::<f32>().ok()),
		query_value(request, "fade_out").and_then(|value| value.parse::<f32>().ok()),
	) {
		slot.set_fades(i_am_effects::IrFades {
			fade_in: fade_in.clamp(0.0, 1.0),
			fade_out: fade_out.clamp(0.0, 1.0),
		});

		return json!({ "ok": true }).to_string();
	}

	let name = query_name(request, "impulse");

	match i_am_effects::decode_ir(request.body, slot.host_rate(), name) {
		Ok(ir) => {
			slot.set(std::sync::Arc::new(ir));
			json!({ "ok": true }).to_string()
		}
		Err(error) => {
			slot.fail(error.clone());
			json!({ "ok": false, "error": error }).to_string()
		}
	}
}
