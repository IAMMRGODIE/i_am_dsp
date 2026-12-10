//! The patch graph: nodes, typed ports and the edges between them.
//!
//! The model is pure data: no DSP, no page, no host. A node's kind is a stable
//! string id resolved against the catalog, so a saved patch never depends on the
//! order of an enum.

use std::collections::BTreeMap;

use i_am_dsp::prelude::{Parameter, Parameters, Value};

/// What flows through a port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignalKind {
	/// Note events.
	Midi,
	/// Sample frames.
	Audio(Channels),
	/// One value at the control rate.
	Control,
	/// A single-cycle table, read wherever a phase points.
	Wavetable,
	/// A running oscillator, played at a note's pitch.
	Osc,
}

/// How many channels an audio port carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channels {
	/// One channel.
	Mono,
	/// Left and right.
	Stereo,
}

impl Channels {
	/// The number of channels.
	pub fn count(self) -> usize {
		match self {
			Self::Mono => 1,
			Self::Stereo => 2,
		}
	}
}

/// One port on a node.
#[derive(Debug, Clone, Copy)]
pub struct PortDesc {
	/// The name the page shows.
	pub name: &'static str,
	/// What it carries.
	pub kind: SignalKind,
	/// Whether the node runs without a connection here.
	pub optional: bool,
}

/// One parameter a node exposes: its name, where it starts and how far it goes.
#[derive(Debug, Clone, Copy)]
pub struct ParamDesc {
	/// The stable name a patch stores.
	pub name: &'static str,
	/// The value a new node starts with.
	pub default: f32,
	/// The bottom of its travel.
	pub min: f32,
	/// The top of its travel.
	pub max: f32,
	/// Whether the travel is logarithmic.
	pub logarithmic: bool,
	/// The smallest step it takes; zero is continuous.
	pub step: f32,
	/// Named modes, when the value is a choice.
	pub choices: Option<&'static [&'static str]>,
	/// Whether the page draws it as a switch.
	pub boolean: bool,
	/// How the page shows the value, when the product named a unit.
	pub unit: Option<&'static str>,
}

const fn param(name: &'static str, default: f32, min: f32, max: f32) -> ParamDesc {
	ParamDesc {
		name,
		default,
		min,
		max,
		logarithmic: false,
		step: 0.0,
		choices: None,
		boolean: false,
		unit: None,
	}
}

const fn log_param(name: &'static str, default: f32, min: f32, max: f32) -> ParamDesc {
	ParamDesc {
		name,
		default,
		min,
		max,
		logarithmic: true,
		step: 0.0,
		choices: None,
		boolean: false,
		unit: None,
	}
}

/// A switch: the page draws it as a toggle, and its value is 0 or 1.
const fn toggle_param(name: &'static str, default: f32) -> ParamDesc {
	ParamDesc {
		name,
		default,
		min: 0.0,
		max: 1.0,
		logarithmic: false,
		step: 1.0,
		choices: None,
		boolean: true,
		unit: None,
	}
}

const fn step_param(name: &'static str, default: f32, min: f32, max: f32, step: f32) -> ParamDesc {
	ParamDesc {
		name,
		default,
		min,
		max,
		logarithmic: false,
		step,
		choices: None,
		boolean: false,
		unit: None,
	}
}

const fn bool_param(name: &'static str, default: f32) -> ParamDesc {
	ParamDesc {
		name,
		default,
		min: 0.0,
		max: 1.0,
		logarithmic: false,
		step: 1.0,
		choices: None,
		boolean: true,
		unit: None,
	}
}

const fn choice_param(
	name: &'static str,
	default: f32,
	max: f32,
	choices: &'static [&'static str],
) -> ParamDesc {
	ParamDesc {
		name,
		default,
		min: 0.0,
		max,
		logarithmic: false,
		step: 1.0,
		choices: Some(choices),
		boolean: false,
		unit: None,
	}
}

/// The LFO and table shapes, in the order the sources play them.
const SHAPES: &[&str] = &["Sine", "Triangle", "Saw", "Square"];
/// The shapes the oscillator and table nodes play.
const CONSTRUCTOR_SHAPES: &[&str] = &["Sine", "Triangle", "Saw", "Square", "Noise"];
/// What the MIDI source follows.
const MIDI_MODES: &[&str] = &["Note", "Velocity"];
/// What paces a free random: the song when it has a position, or the system clock.
const TIME_BASES: &[&str] = &["Host", "Song", "Clock"];

/// Whether a kind builds a table or an oscillator instead of running audio.
///
/// A constructor has no side effect of its own, so the voice group counts it as
/// part of the voice it feeds rather than as a node between the boundaries.
pub fn is_constructor_kind(kind: &str) -> bool {
	matches!(
		kind,
		"table:shape"
			| "table:canvas"
			| "table:shapes"
			| "table:additive"
			| "table:spectrum"
			| "table:script"
			| "osc:shape"
			| "osc:am"
			| "osc:rm"
			| "osc:pm"
			| "osc:fm"
			| "warp:bend"
			| "warp:mirror"
			| "warp:sync"
			| "warp:quantize"
			| "warp:remap"
	)
}

/// One node kind.
#[derive(Debug, Clone)]
pub struct NodeDesc {
	/// The stable id a patch stores.
	pub id: &'static str,
	/// The name the page shows.
	pub name: &'static str,
	/// The input ports, in order.
	pub inputs: &'static [PortDesc],
	/// The output ports, in order.
	pub outputs: &'static [PortDesc],
	/// The latency the node adds, in frames.
	pub latency: usize,
	/// The parameters the node exposes.
	pub params: &'static [ParamDesc],
}

impl ParamDesc {
	/// The scale of the smooth logarithmic map a range that reaches zero needs:
	/// 1 % of the larger endpoint.
	///
	/// The page's knobs use the same number (`symlogScale` in `base.js`), because
	/// a modulation depth is read on the knob's own curve: if the two sides put
	/// half the travel in different places, the ring and the sound disagree.
	fn symlog_scale(&self) -> f32 {
		self.min.abs().max(self.max.abs()).max(1e-6) / 100.0
	}

	/// Where a value sits on this parameter's own curve, 0..1.
	///
	/// A logarithmic parameter takes the log of the ratio, so the same step is
	/// the same musical interval rather than the same number of hertz. A range
	/// that reaches zero cannot be logged — a gain of 0 has no ratio — so it takes
	/// the symmetric log its knob draws. A straight line would put a gain of 1 on
	/// a 0..4 range at a quarter of the travel, where the knob shows it at three
	/// quarters: a modulated gain would then move by a different amount than the
	/// hand that set it.
	pub fn normalize(&self, value: f32) -> f32 {
		if self.max <= self.min {
			return 0.0;
		}

		if self.logarithmic && self.min > 0.0 {
			((value.max(self.min).ln() - self.min.ln()) / (self.max.ln() - self.min.ln()))
				.clamp(0.0, 1.0)
		} else if self.logarithmic {
			let scale = self.symlog_scale();
			let low = (self.min / scale).asinh();
			let high = (self.max / scale).asinh();

			if high > low {
				(((value / scale).asinh() - low) / (high - low)).clamp(0.0, 1.0)
			} else {
				0.0
			}
		} else {
			((value - self.min) / (self.max - self.min)).clamp(0.0, 1.0)
		}
	}

	/// Maps 0..1 back into the parameter's units.
	pub fn denormalize(&self, position: f32) -> f32 {
		let position = position.clamp(0.0, 1.0);

		if self.max <= self.min {
			return self.min;
		}

		if self.logarithmic && self.min > 0.0 {
			self.min * (self.max / self.min).powf(position)
		} else if self.logarithmic {
			let scale = self.symlog_scale();
			let low = (self.min / scale).asinh();
			let high = (self.max / scale).asinh();

			if high > low {
				(low + position * (high - low)).sinh() * scale
			} else {
				self.min
			}
		} else {
			self.min + (self.max - self.min) * position
		}
	}
}

impl NodeDesc {
	/// The index of a named input port.
	pub fn input(&self, name: &str) -> Option<usize> {
		self.inputs.iter().position(|port| port.name == name)
	}

	/// The index of a named output port.
	pub fn output(&self, name: &str) -> Option<usize> {
		self.outputs.iter().position(|port| port.name == name)
	}
}

const AUDIO: SignalKind = SignalKind::Audio(Channels::Stereo);

const fn port(name: &'static str, kind: SignalKind) -> PortDesc {
	PortDesc {
		name,
		kind,
		optional: false,
	}
}

const fn optional(name: &'static str, kind: SignalKind) -> PortDesc {
	PortDesc {
		name,
		kind,
		optional: true,
	}
}

mod descriptors;

pub use descriptors::{adsr_parameters, catalog};

/// The descriptor for a kind id.
pub fn node(kind: &str) -> Option<&'static NodeDesc> {
	catalog().iter().find(|desc| desc.id == kind)
}

/// A node's identity inside one graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

/// One point of an editable LFO: time and value in 0..1, and the bend between
/// this point and the next.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Point {
	/// Where it sits in the cycle.
	pub time: f32,
	/// Its value.
	pub value: f32,
	/// How the line bends toward the next point.
	pub bend: f32,
}

impl Point {
	/// One curve's value at `x`, for the nodes that map a control through
	/// points.
	///
	/// A point's `bend` shapes the line to the point after it, which is what the
	/// page draws and drags; outside the first and last point the curve holds
	/// its end value, and a curve with fewer than two points is the identity.
	pub fn curve(points: &[Point], x: f32) -> f32 {
		let x = x.clamp(0.0, 1.0);
		let Some((first, rest)) = points.split_first() else {
			return x;
		};
		if rest.is_empty() || x <= first.time {
			return first.value.clamp(0.0, 1.0);
		}

		for pair in points.windows(2) {
			let (from, to) = (&pair[0], &pair[1]);
			if x > to.time {
				continue;
			}

			let span = to.time - from.time;
			if span <= 1e-6 {
				return to.value.clamp(0.0, 1.0);
			}

			let unit = (x - from.time) / span;
			let shaped = bend(unit, from.bend);
			return (from.value + (to.value - from.value) * shaped).clamp(0.0, 1.0);
		}

		points[points.len() - 1].value.clamp(0.0, 1.0)
	}
}

/// The exponential shape one segment bends by.
///
/// Zero leaves the segment straight; a positive bend ends it steeply and a
/// negative one gently, which is the same family the page's editor draws.
fn bend(t: f32, factor: f32) -> f32 {
	if factor.abs() < 1e-4 {
		return t;
	}

	((t * factor).exp() - 1.0) / (factor.exp() - 1.0)
}

/// One node placed in a graph.
#[derive(Debug, Clone)]
pub struct NodeInstance {
	/// Its id within the graph.
	pub id: NodeId,
	/// Its kind.
	pub kind: &'static NodeDesc,
	/// Where the page draws it.
	pub position: (f32, f32),
	/// The node's controls, keyed by the catalog's names.
	pub params: BTreeMap<&'static str, f32>,
	/// The points of an editable LFO or a MIDI note mapping.
	pub points: Vec<Point>,
	/// The points of a MIDI velocity mapping.
	pub velocity_points: Vec<Point>,
	/// The note a text node carries: page text, not part of the signal.
	///
	/// It lives in the graph so it saves with the patch and undoes with it, but
	/// the string never reaches the engine: a rebuild builds the node and plays
	/// it as silence.
	pub text: Option<String>,
}

impl NodeInstance {
	/// One parameter's value.
	pub fn param(&self, name: &str) -> f32 {
		self.params.get(name).copied().unwrap_or(0.0)
	}
}

/// One connection: an output port into an input port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Edge {
	/// The source node and output port.
	pub from: (NodeId, usize),
	/// The destination node and input port.
	pub to: (NodeId, usize),
}

/// How a source moves the parameter it is assigned to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModulationMode {
	/// Around the base value, ± the depth.
	Centered,
	/// From the base value upward, 0..depth.
	#[default]
	FromBase,
}

/// One control-to-parameter assignment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModulationLink {
	/// The source node and its control output port.
	pub source: (NodeId, usize),
	/// The destination node and the parameter name.
	pub target: (NodeId, &'static str),
	/// How far the control moves the parameter, in parameter units.
	pub depth: f32,
	/// Where the movement starts.
	pub mode: ModulationMode,
}

/// A patch: nodes and the edges between them.
#[derive(Debug, Default, Clone)]
pub struct Graph {
	/// The nodes, in insertion order.
	pub nodes: Vec<NodeInstance>,
	/// The edges.
	pub edges: Vec<Edge>,
	/// The control-to-parameter assignments.
	pub modulations: Vec<ModulationLink>,
}

impl Graph {
	/// An empty patch.
	pub fn new() -> Self {
		Self::default()
	}

	/// Adds a node of the given kind, with the next free id.
	pub fn add_node(&mut self, kind: &str, position: (f32, f32)) -> Option<NodeId> {
		let desc = node(kind)?;
		let id = NodeId(
			self.nodes
				.iter()
				.map(|node| node.id.0)
				.max()
				.map_or(0, |id| id + 1),
		);

		let params = desc.params.iter().map(|p| (p.name, p.default)).collect();

		self.nodes.push(NodeInstance {
			id,
			kind: desc,
			position,
			params,
			points: Vec::new(),
			velocity_points: Vec::new(),
			text: None,
		});

		Some(id)
	}

	/// The node with the given id.
	pub fn get(&self, id: NodeId) -> Option<&NodeInstance> {
		self.nodes.iter().find(|node| node.id == id)
	}

	/// Adds a control-to-parameter assignment, or moves the depth of one that
	/// already drives the same parameter.
	pub fn modulate(
		&mut self,
		source: (NodeId, usize),
		target: (NodeId, &'static str),
		depth: f32,
	) {
		if let Some(link) = self
			.modulations
			.iter_mut()
			.find(|link| link.source == source && link.target == target)
		{
			link.depth = depth;
			return;
		}

		self.modulations.push(ModulationLink {
			source,
			target,
			depth,
			mode: ModulationMode::default(),
		});
	}

	/// Sets one modulation link's mode.
	pub fn set_modulation_mode(&mut self, index: usize, mode: ModulationMode) -> bool {
		let Some(link) = self.modulations.get_mut(index) else {
			return false;
		};

		link.mode = mode;
		true
	}

	/// Sets one modulation link's depth.
	pub fn set_modulation_depth(&mut self, index: usize, depth: f32) -> bool {
		let Some(link) = self.modulations.get_mut(index) else {
			return false;
		};

		link.depth = depth;
		true
	}

	/// Replaces one node's LFO points or MIDI note mapping.
	pub fn set_points(&mut self, id: NodeId, points: Vec<Point>) -> bool {
		let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) else {
			return false;
		};

		node.points = points;
		true
	}

	/// Replaces one node's MIDI velocity mapping.
	pub fn set_velocity_points(&mut self, id: NodeId, points: Vec<Point>) -> bool {
		let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) else {
			return false;
		};

		if node.kind.id != "midi" {
			return false;
		}

		node.velocity_points = points;

		true
	}

	/// Sets one node's parameter, if the kind has it.
	pub fn set_param(&mut self, id: NodeId, name: &str, value: f32) -> bool {
		let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) else {
			return false;
		};

		if !node.params.contains_key(name) {
			return false;
		}

		node.params.insert(
			node.kind
				.params
				.iter()
				.find(|p| p.name == name)
				.map(|p| p.name)
				.expect("the key came from this node's params"),
			value,
		);

		true
	}

	/// Writes the note a text node carries; false when the node is gone.
	///
	/// The empty string is a note that was cleared, so it is kept as one: an empty
	/// field on a card is not the same as a node that never had a note.
	pub fn set_text(&mut self, id: NodeId, text: String) -> bool {
		let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) else {
			return false;
		};

		node.text = Some(text);

		true
	}

	/// Connects one port to another without checking it.
	///
	/// The compiler is what decides whether the connection makes sense; the
	/// page can therefore draw a wire while the user is still choosing a port.
	pub fn connect(&mut self, from: (NodeId, usize), to: (NodeId, usize)) {
		self.edges.push(Edge { from, to });
	}

	/// Removes one modulation link by its index.
	pub fn remove_modulation(&mut self, index: usize) {
		if index < self.modulations.len() {
			self.modulations.remove(index);
		}
	}

	/// Removes one edge by its index in the edge list.
	pub fn remove_edge(&mut self, index: usize) {
		if index < self.edges.len() {
			self.edges.remove(index);
		}
	}

	/// Swaps one node's kind, keeping its id and where it sits.
	///
	/// What the new kind cannot use goes with the old one: a wire into a port it
	/// does not have, or that now carries something else, and a modulation onto a
	/// parameter it does not declare. The parameters the two kinds share keep
	/// their value, so a filter can become another filter without losing its
	/// cutoff.
	pub fn replace_kind(&mut self, id: NodeId, kind: &str) -> bool {
		let Some(desc) = node(kind) else {
			return false;
		};

		let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) else {
			return false;
		};

		let old = node.kind;
		let mut params: BTreeMap<&'static str, f32> = desc
			.params
			.iter()
			.map(|param| (param.name, param.default))
			.collect();

		for (name, value) in &node.params {
			if let Some(param) = desc.params.iter().find(|param| param.name == *name) {
				params.insert(param.name, value.clamp(param.min, param.max));
			}
		}

		node.kind = desc;
		node.params = params;

		// Only the nodes whose curve is their content carry a pasted one.
		if desc.id != "lfo" && desc.id != "midi" && desc.id != "map" {
			node.points.clear();
		}

		if desc.id != "midi" {
			node.velocity_points.clear();
		}

		let survives = |old: &[PortDesc], new: &[PortDesc], index: usize| {
			matches!(
				(old.get(index), new.get(index)),
				(Some(before), Some(after)) if before.kind == after.kind
			)
		};

		self.edges.retain(|edge| {
			(edge.from.0 != id || survives(old.outputs, desc.outputs, edge.from.1))
				&& (edge.to.0 != id || survives(old.inputs, desc.inputs, edge.to.1))
		});

		self.modulations.retain(|link| {
			let source = link.source.0 != id || survives(old.outputs, desc.outputs, link.source.1);
			let target =
				link.target.0 != id || desc.params.iter().any(|param| param.name == link.target.1);

			source && target
		});

		true
	}

	/// Removes a node and every edge and modulation that touched it.
	pub fn remove_node(&mut self, id: NodeId) {
		self.nodes.retain(|node| node.id != id);
		self.edges
			.retain(|edge| edge.from.0 != id && edge.to.0 != id);
		self.modulations
			.retain(|link| link.source.0 != id && link.target.0 != id);
	}
}

#[cfg(test)]
mod port_tests;

#[cfg(test)]
mod tests;
