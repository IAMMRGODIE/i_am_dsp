//! The JSON answers: the catalog, the patch, and the query helpers they share.

use super::*;

/// The node a route was asked about.
pub(super) fn query_node(request: &ProtocolRequest<'_>) -> u32 {
	request
		.query
		.unwrap_or("")
		.split('&')
		.find_map(|pair| pair.strip_prefix("node="))
		.and_then(|value| value.parse::<u32>().ok())
		.unwrap_or(0)
}

/// One value out of a query string like name=a%20b&action=slices.
pub(super) fn query_value<'a>(request: &'a ProtocolRequest<'_>, key: &str) -> Option<&'a str> {
	request.query?.split('&').find_map(|pair| {
		let (name, value) = pair.split_once('=')?;

		(name == key).then_some(value)
	})
}

/// The block each source's history had reached at the page's last poll.
pub(super) fn since_cursors(request: &ProtocolRequest<'_>) -> BTreeMap<u32, u64> {
	let mut cursors = BTreeMap::new();
	let Some(value) = query_value(request, "since").map(i_am_web_gui::percent_decode) else {
		return cursors;
	};

	for item in value.split(',') {
		if let Some((node, block)) = item.split_once(':')
			&& let (Ok(node), Ok(block)) = (node.parse::<u32>(), block.parse::<u64>())
		{
			cursors.insert(node, block);
		}
	}

	cursors
}

/// The name a page sent with a file, decoded.
pub(super) fn query_name(request: &ProtocolRequest<'_>, fallback: &str) -> String {
	query_value(request, "name")
		.map(i_am_web_gui::percent_decode)
		.filter(|name| !name.is_empty())
		.unwrap_or_else(|| fallback.to_string())
}

/// Every node kind, with its ports and parameters.
pub fn catalog_json() -> String {
	serde_json::json!(i_am_patch::catalog::kinds_json()).to_string()
}

/// The graph as the page reads it.
pub fn patch_json(graph: &Graph) -> String {
	json!({
		"nodes": graph.nodes.iter().map(|node| {
			let mut entry = json!({
				"id": node.id.0,
				"kind": node.kind.id,
				"x": node.position.0,
				"y": node.position.1,
				"params": node.params.iter().map(|(key, value)| (key.to_string(), json!(value))).collect::<serde_json::Map<_, _>>(),
				"points": node.points.iter().map(|point| json!([point.time, point.value, point.bend])).collect::<Vec<_>>(),
				"velocity_points": node.velocity_points.iter().map(|point| json!([point.time, point.value, point.bend])).collect::<Vec<_>>(),
			});

			// Only a note carries text; every other node leaves the field out
			// rather than sending a null for each of them.
			if let Some(note) = &node.text {
				entry["text"] = json!(note);
			}

			entry
		}).collect::<Vec<_>>(),
		"voice": i_am_patch::compile::voice_group(graph)
			.iter()
			.map(|id| id.0)
			.collect::<Vec<_>>(),
		"edges": graph.edges.iter().map(|edge| json!({
			"from": [edge.from.0 .0, edge.from.1],
			"to": [edge.to.0 .0, edge.to.1],
		})).collect::<Vec<_>>(),
		"mods": graph.modulations.iter().map(|link| json!({
			"from": [link.source.0 .0, link.source.1],
			"to": [link.target.0 .0, link.target.1],
			"depth": link.depth,
			"mode": if link.mode == i_am_patch::graph::ModulationMode::FromBase {
				"base"
			} else {
				"center"
			},
		})).collect::<Vec<_>>(),
	})
	.to_string()
}

/// A refusal that says what was wrong, so the caller can fix it.
pub(super) fn refused(why: String) -> Value {
	json!({ "ok": false, "error": why })
}

/// The ids a graph has, for a message one can act on.
pub(super) fn node_ids(graph: &i_am_patch::graph::Graph) -> String {
	let ids: Vec<String> = graph
		.nodes
		.iter()
		.map(|node| node.id.0.to_string())
		.collect();

	if ids.is_empty() {
		"the graph is empty".to_string()
	} else {
		format!("the graph has {}", ids.join(", "))
	}
}

pub(super) fn no_node(graph: &i_am_patch::graph::Graph, id: NodeId) -> Value {
	refused(format!("no node {}: {}", id.0, node_ids(graph)))
}

/// The parameters a node has, cut short: a synth lists forty.
pub(super) fn param_names(node: &i_am_patch::graph::NodeInstance) -> String {
	let mut names: Vec<&str> = node
		.kind
		.params
		.iter()
		.take(8)
		.map(|param| param.name)
		.collect();
	let more = node.kind.params.len().saturating_sub(names.len());

	if more > 0 {
		names.push("...");
	}

	names.join(", ")
}
