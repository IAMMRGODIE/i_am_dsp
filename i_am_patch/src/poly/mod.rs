//! Polyphony: one voice group, one engine per note.
//!
//! The group is cut out of the graph; its nodes become the voice graph, which
//! is instantiated once per note. The outer graph keeps everything else and
//! receives the summed voices through the `voice:out` boundary.

use std::collections::BTreeMap;

use i_am_dsp::prelude::NoteEvent;

use crate::block::{AudioBlock, BLOCK};
use crate::compile::voice_group;
use crate::engine::{Engine, EngineError};
use crate::graph::{Edge, Graph, NodeId, NodeInstance, node};

/// How many notes can sound at once, unless the graph asks for fewer.
pub const POLYPHONY: usize = 8;

/// How many voices a graph allows: the `voices` control on its `voice:in`.
///
/// The page writes it as a graph parameter, so it is read when the patch is
/// built; moving the control bumps the generation and the engine is rebuilt.
pub fn voices_of(graph: &Graph) -> usize {
	graph
		.nodes
		.iter()
		.find(|node| node.kind.id == "voice:in")
		.and_then(|node| node.params.get("voices"))
		.map(|voices| (*voices as usize).clamp(1, POLYPHONY))
		.unwrap_or(POLYPHONY)
}

/// How many quiet blocks retire a voice whose graph has already faded out.
const SILENT_BLOCKS: u32 = 150;

/// How long a replaced or stolen voice takes to disappear, in frames: two
/// milliseconds, long enough to hide the step a cut leaves and short enough not
/// to be heard as a delay.
const FADE_FRAMES: u32 = 96;

/// The note a voice reports once it is fading out: no note-on matches it, and
/// the retirement scan knows the ramp has finished.
const NOTE_NONE: usize = usize::MAX;

/// How long a released voice may keep ringing before its slot is free again,
/// in blocks: two seconds, so a long release still finishes.
fn release_blocks(rate: usize) -> u32 {
	(2 * rate / BLOCK).max(1) as u32
}

/// Whether a voice's slot can be reused.
///
/// A note-off starts the release; the voice is retired when its graph goes
/// quiet after that, when the release window runs out (a graph that ignores the note-off
/// must not hold the slot forever), or when it has simply lived too long.
fn expired(age: u64, silent: u32, released: bool, release_age: u32, release_window: u32) -> bool {
	age >= 10_000
		|| (released && silent >= SILENT_BLOCKS)
		|| (released && release_age >= release_window)
}

/// The gain a fading voice applies at `frame`, where `fade` is how many
/// frames of the ramp are left: one at the first frame, zero at the last, so the
/// cut the voice would have made is a slope instead.
fn fade_gain(fade: u32, frame: usize) -> f32 {
	if fade == 0 {
		return 1.0;
	}

	let left = fade.saturating_sub(frame as u32);
	left.saturating_sub(1) as f32 / (FADE_FRAMES as f32 - 1.0)
}

struct Voice {
	engine: Engine,
	pending: Vec<NoteEvent>,
	note: usize,
	age: u64,
	silent: u32,
	released: bool,
	release_age: u32,
	/// Frames of fade left before the voice is retired, when the next note took
	/// its place instead of its own note-off ending it.
	fade: u32,
}

/// A polyphonic patch: one voice group and the graph around it.
pub struct Poly {
	outer: Engine,
	voice_graph: Graph,
	/// Where a page reads the scripts the voices own, by node id.
	scripts: Option<crate::Scripts>,
	/// What the page handed the nodes: fitted tables, samples, responses.
	slots: crate::Slots,
	rate: usize,
	out: NodeId,
	voice_latency: usize,
	tempo: Option<f32>,
	position: Option<f32>,
	/// Which of the voice graph's modulations is the graph's, by index.
	voice_links: Vec<Option<usize>>,
	/// How many voices may sound at once.
	limit: usize,
	voices: Vec<Voice>,
	/// The voice graph's compiled plan, made once: a note builds an engine, not
	/// a plan.
	voice_plan: crate::compile::Plan,
	/// The notes this block already started, so a duplicate note-on in one
	/// event list makes one voice instead of two.
	started: Vec<usize>,
	/// Engines from retired voices, kept for the next note to build into.
	spare: Vec<Engine>,
	/// The last note each channel played, so the next one can glide from it.
	///
	/// A voice is a new engine, and the synth inside it has never seen a note, so
	/// this is the memory the glide needs.
	last_note: [Option<usize>; 16],
}

impl Poly {
	/// Drops the tail the node with this id is holding, in the outer graph and
	/// in every voice.
	pub fn clear_tail(&mut self, node: u32) {
		self.outer.clear_tail(node);

		for voice in &mut self.voices {
			voice.engine.clear_tail(node);
		}
	}

	/// Where a page reads the scripts the voices own. The outer engine's own
	/// scripts are registered here; a voice adds its own as it is built.
	pub fn set_scripts(&mut self, scripts: crate::Scripts) {
		{
			let mut map = scripts.lock().expect("the script lock");
			for (node, script) in self.outer.script_sources() {
				map.insert(node, script);
			}
		}

		self.scripts = Some(scripts);
	}

	/// Splits the graph and builds the outer engine.
	pub fn new(graph: &Graph, rate: usize) -> Result<Self, EngineError> {
		Self::new_with(graph, rate, &crate::Slots::default())
	}

	/// A polyphonic graph over the slots the caller already owns.
	pub fn new_with(graph: &Graph, rate: usize, slots: &crate::Slots) -> Result<Self, EngineError> {
		let group = voice_group(graph);

		if group.is_empty() {
			return Err(EngineError::NoVoiceGroup);
		}

		// A constructor that feeds the group travels with it: a voice engine
		// builds the envelope's oscillator from nodes it owns, so a table can
		// stay outside the voice group and still play every voice.
		let mut carried = group.clone();
		let mut frontier: Vec<NodeId> = group.iter().copied().collect();

		while let Some(id) = frontier.pop() {
			for edge in &graph.edges {
				if edge.to.0 != id || carried.contains(&edge.from.0) {
					continue;
				}

				if graph
					.get(edge.from.0)
					.map(|node| crate::nodes::is_constructor(node.kind.id))
					.unwrap_or(false)
				{
					carried.insert(edge.from.0);
					frontier.push(edge.from.0);
				}
			}
		}

		// Splitting the graph drops the links that cross the boundary, so a
		// mistake there would otherwise vanish into silence. Compile the whole
		// graph first: the same checks, and a build error the page can show.
		crate::compile::compile(graph)?;

		let out = graph
			.nodes
			.iter()
			.find(|node| node.kind.id == "voice:out")
			.map(|node| node.id)
			.ok_or(EngineError::NoVoiceGroup)?;

		// The voice graph: the group's nodes, the edges inside it, and a
		// synthetic output fed by whatever reached the voice boundary.
		let mut voice_graph = Graph::new();
		let ids: BTreeMap<NodeId, NodeId> = carried.iter().map(|id| (*id, *id)).collect();

		for instance in &graph.nodes {
			if carried.contains(&instance.id) {
				voice_graph.nodes.push(instance.clone());
			}
		}

		for edge in &graph.edges {
			if ids.contains_key(&edge.from.0) && ids.contains_key(&edge.to.0) {
				voice_graph.edges.push(*edge);
			}
		}

		for link in &graph.modulations {
			if ids.contains_key(&link.source.0) && ids.contains_key(&link.target.0) {
				voice_graph.modulations.push(*link);
			}
		}

		let out_id = NodeId(
			voice_graph
				.nodes
				.iter()
				.map(|instance| instance.id.0)
				.max()
				.unwrap_or(0)
				+ 1,
		);
		let sink = node("out:audio").ok_or(EngineError::UnknownKind("out:audio".into()))?;

		voice_graph.nodes.push(NodeInstance {
			id: out_id,
			kind: sink,
			position: (0.0, 0.0),
			params: BTreeMap::new(),
			points: Vec::new(),
			velocity_points: Vec::new(),
			text: None,
		});

		for edge in &graph.edges {
			if edge.to.0 == out && carried.contains(&edge.from.0) {
				voice_graph.edges.push(Edge {
					from: edge.from,
					to: (out_id, 0),
				});
			}
		}

		// The outer graph: everything not in the group.
		let mut outer = Graph::new();

		for instance in &graph.nodes {
			if !carried.contains(&instance.id) {
				outer.nodes.push(instance.clone());
			}
		}

		for edge in &graph.edges {
			if !carried.contains(&edge.from.0) && !carried.contains(&edge.to.0) {
				outer.edges.push(*edge);
			}
		}

		for link in &graph.modulations {
			if !group.contains(&link.source.0) && !group.contains(&link.target.0) {
				outer.modulations.push(*link);
			}
		}

		let voice_plan = crate::compile::compile(&voice_graph)?;
		let voice_latency = voice_plan.latency.get(&out_id).copied().unwrap_or(0);

		// Which of the voice graph's links is the graph's link at each index, so a
		// depth turned on the page reaches the voices and the graph they start
		// from, not the wrong row.
		let voice_links = graph
			.modulations
			.iter()
			.map(|link| {
				voice_graph
					.modulations
					.iter()
					.position(|other| other.source == link.source && other.target == link.target)
			})
			.collect();

		Ok(Self {
			scripts: None,
			slots: slots.clone(),
			outer: Engine::new_with(&outer, rate, slots)?,
			voice_graph,
			voice_links,
			rate,
			out,
			voice_latency,
			tempo: None,
			position: None,
			limit: voices_of(graph),
			voices: Vec::new(),
			started: Vec::new(),
			voice_plan,
			spare: Vec::new(),
			last_note: [None; 16],
		})
	}

	/// The same poly, over at most `limit` voices.
	pub fn with_limit(mut self, limit: usize) -> Self {
		self.limit = limit.clamp(1, POLYPHONY);
		self
	}

	/// Where a source's cycle is: the outer graph's, or the newest voice's.
	///
	/// The newest voice is the one whose value the tap reports, so the playhead
	/// and the dot belong to the same cycle; the first voice would be a different
	/// note's, and its phase moves whenever that voice retires.
	pub fn control_phase(&self, id: NodeId) -> Option<f32> {
		self.outer
			.step_of(id)
			.and_then(|step| self.outer.control_phase(step))
			.or_else(|| {
				self.voices.iter().rev().find_map(|voice| {
					voice
						.engine
						.step_of(id)
						.and_then(|step| voice.engine.control_phase(step))
				})
			})
	}

	/// Where a MIDI source's input sits, for its card's mapping point.
	pub fn map_input(&self, id: NodeId) -> Option<f32> {
		self.outer
			.step_of(id)
			.and_then(|step| self.outer.map_input(step))
			.or_else(|| {
				self.voices.iter().rev().find_map(|voice| {
					voice
						.engine
						.step_of(id)
						.and_then(|step| voice.engine.map_input(step))
				})
			})
	}

	pub fn midi_position(&self, id: NodeId) -> Option<f32> {
		self.outer
			.step_of(id)
			.and_then(|step| self.outer.midi_position(step))
			.or_else(|| {
				self.voices.iter().rev().find_map(|voice| {
					voice
						.engine
						.step_of(id)
						.and_then(|step| voice.engine.midi_position(step))
				})
			})
	}

	/// The value each parameter of a node is at now: the outer graph's, or the
	/// newest voice's when the node is part of a voice.
	pub fn values_into(&self, id: NodeId, out: &mut Vec<(&'static str, f32)>) -> bool {
		if self.outer.values_into(id, out) {
			return true;
		}

		self.voices
			.iter()
			.rev()
			.any(|voice| voice.engine.values_into(id, out))
	}

	/// The step a node ended up on, in the outer graph.
	pub fn step_of(&self, id: NodeId) -> Option<usize> {
		self.outer.step_of(id)
	}

	/// One outer node's last audio output, for the page's pictures.
	pub fn output_block(&self, step: usize, port: usize) -> Option<&AudioBlock> {
		self.outer.output_block(step, port)
	}

	/// One outer node's last output as a block.
	pub fn tap_block(&self, step: usize) -> Option<AudioBlock> {
		self.outer.tap_block(step)
	}

	/// A node inside the voice group, as the page watches it: audio summed
	/// across the voices playing it, a control value taken from the newest one.
	/// The page draws one picture, not one per voice.
	pub fn tap_voice_block(&self, id: NodeId) -> Option<AudioBlock> {
		let control = self
			.voices
			.iter()
			.find_map(|voice| {
				voice
					.engine
					.step_of(id)
					.map(|step| voice.engine.is_control(step))
			})
			.unwrap_or(false);

		if control {
			// A control source exists once per voice and holds the same kind of
			// number in each. Adding them would read N times the value with N
			// notes held, so the card's dot leaves its curve; the newest voice is
			// the note that was just played, and it is the one the playhead
			// reports too.
			return self.voices.iter().rev().find_map(|voice| {
				voice
					.engine
					.step_of(id)
					.and_then(|step| voice.engine.tap_block(step))
			});
		}

		let mut sum: Option<AudioBlock> = None;

		for voice in &self.voices {
			if let Some(step) = voice.engine.step_of(id)
				&& let Some(block) = voice.engine.tap_block(step)
			{
				match &mut sum {
					Some(total) => total.add(&block),
					None => sum = Some(block),
				}
			}
		}

		sum
	}

	/// The host's tempo and song position, for the voices and the outer graph.
	/// Moves one parameter of a node in the outer graph, in every voice, and in
	/// the graph the next voice is built from.
	///
	/// A control that moves is not a graph change: rebuilding would re-create
	/// the voices and cut the notes that were playing. The voice graph has to
	/// follow as well, or a note that starts after the hand moved is born with
	/// the value from before it, which is heard as the sound jumping back.
	pub fn set_param(&mut self, node: NodeId, key: &str, value: f32) {
		self.outer.set_param(node, key, value);

		for voice in &mut self.voices {
			voice.engine.set_param(node, key, value);
		}

		if let Some(instance) = self
			.voice_graph
			.nodes
			.iter_mut()
			.find(|instance| instance.id == node)
			&& let Some(stored) = instance.params.get_mut(key)
		{
			*stored = value;
		}
	}

	/// Releases the newest voice still holding `note`.
	///
	/// An off belongs to a note that is still down: with the same pitch stacked
	/// (a re-struck note keeps its tail), the voice an earlier off already
	/// released must not be the one this one takes.
	fn release(&mut self, event: &NoteEvent, note: usize) {
		let index = self
			.voices
			.iter()
			.rposition(|voice| voice.note == note && !voice.released)
			.or_else(|| self.voices.iter().rposition(|voice| voice.note == note));

		if let Some(index) = index {
			let voice = &mut self.voices[index];
			voice.pending.push(event.clone());
			voice.released = true;
			voice.release_age = 0;
		}
	}

	/// One node's last input as a block, for a card that draws both sides.
	pub fn input_block(&self, step: usize) -> Option<crate::block::AudioBlock> {
		self.outer.input_block(step)
	}

	/// Turns one modulation's depth in the outer graph, in every voice, and in
	/// the graph the next voice is built from.
	pub fn set_modulation_depth(&mut self, index: usize, depth: f32) {
		self.outer.set_modulation_depth(index, depth);

		if let Some(Some(voice_index)) = self.voice_links.get(index).copied() {
			for voice in &mut self.voices {
				voice.engine.set_modulation_depth(voice_index, depth);
			}

			if let Some(link) = self.voice_graph.modulations.get_mut(voice_index) {
				link.depth = depth;
			}
		}
	}

	/// Swings one modulation around its base, or only up from it.
	pub fn set_modulation_mode(&mut self, index: usize, mode: crate::graph::ModulationMode) {
		self.outer.set_modulation_mode(index, mode);

		if let Some(Some(voice_index)) = self.voice_links.get(index).copied() {
			for voice in &mut self.voices {
				voice.engine.set_modulation_mode(voice_index, mode);
			}

			if let Some(link) = self.voice_graph.modulations.get_mut(voice_index) {
				link.mode = mode;
			}
		}
	}

	pub fn set_transport(&mut self, tempo: Option<f32>, position: Option<f32>) {
		self.tempo = tempo;
		self.position = position;
		self.outer.set_transport(tempo, position);

		for voice in &mut self.voices {
			voice.engine.set_transport(tempo, position);
		}
	}

	/// How many frames the outer graph and the voice graph delay the output.
	pub fn latency(&self) -> usize {
		self.outer.latency() + self.voice_latency
	}

	/// Renders a graph offline, the way the host plays it: notes arrive at block
	/// boundaries and the voices are summed as they are live.
	///
	/// This is what `/render` uses for a patch with a voice group. A plain
	/// [`Engine`] cannot play one -- nothing inside it spawns a voice -- so the
	/// same graph renders silence, which to whoever asked reads as a broken patch.
	pub fn render_graph_with(
		graph: &Graph,
		rate: usize,
		seconds: f32,
		events: &[(u64, NoteEvent)],
		slots: &crate::Slots,
		tempo: Option<f32>,
	) -> Result<Vec<[f32; 2]>, EngineError> {
		let mut poly = Self::new_with(graph, rate, slots)?;
		poly.set_transport(tempo, None);
		let blocks = (seconds.max(0.01) * rate as f32 / BLOCK as f32).ceil() as u64;
		let mut out = Vec::with_capacity(blocks as usize * BLOCK);

		for block in 0..blocks {
			let due: Vec<NoteEvent> = events
				.iter()
				.filter(|(at, _)| *at == block)
				.map(|(_, event)| event.clone())
				.collect();
			let input = vec![[0.0f32; 2]; BLOCK];
			let mut frame = vec![[0.0f32; 2]; BLOCK];

			poly.process(&input, &due, &mut frame);
			out.extend(frame);
		}

		Ok(out)
	}

	/// Runs one block: notes start voices, the voices are summed and the outer
	/// graph processes the rest.
	pub fn process(&mut self, input: &[[f32; 2]], events: &[NoteEvent], out: &mut [[f32; 2]]) {
		self.process_with_sidechain(input, &[], events, out);
	}

	/// Runs one block with the host's sidechain frames.
	pub fn process_with_sidechain(
		&mut self,
		input: &[[f32; 2]],
		sidechain: &[[f32; 2]],
		events: &[NoteEvent],
		out: &mut [[f32; 2]],
	) {
		let frames = input.len().min(BLOCK).min(out.len());

		self.started.clear();

		for event in events {
			match event {
				// A note-on with no velocity is the MIDI convention for a
				// note-off; treating it as a new note would hold a voice forever.
				NoteEvent::NoteOn { note, velocity, .. } if *velocity <= 0.0 => {
					self.release(event, *note);
				}
				NoteEvent::NoteOn { channel, note, .. } => {
					// A duplicate in one event list is one note, not two voices: a host that
					// sends the same note-on twice means it once.
					if self.started.contains(note) {
						continue;
					}

					self.started.push(*note);

					// Otherwise the note starts a voice of its own: the one already playing
					// keeps its tail, which is what re-striking a pluck should sound like.
					// The voice limit is the only thing that takes a voice away, and it
					// fades the one it takes instead of cutting it off.
					let live = self
						.voices
						.iter()
						.filter(|voice| voice.note != NOTE_NONE)
						.count();

					if live >= self.limit {
						// A released voice is the one to lose; otherwise the oldest.
						let steal = self
							.voices
							.iter()
							.position(|voice| voice.released && voice.note != NOTE_NONE)
							.or_else(|| {
								self.voices.iter().position(|voice| voice.note != NOTE_NONE)
							});

						if let Some(position) = steal {
							self.voices[position].fade = FADE_FRAMES;
							self.voices[position].note = NOTE_NONE;
						}
					}

					// A retired engine is built into again: its buffers are kept,
					// only the nodes (whose state must start clean) are rebuilt.
					let mut engine = self.spare.pop().unwrap_or_else(|| Engine::empty(self.rate));

					if engine
						.rebuild(&self.voice_plan, &self.voice_graph, self.rate, &self.slots)
						.is_ok()
					{
						if let Some(scripts) = &self.scripts {
							let mut scripts = scripts.lock().expect("the script lock");
							for (node, script) in engine.script_sources() {
								scripts.insert(node, script);
							}
						}

						// The envelope inside this voice has never seen a note, so the
						// note to glide from comes from the voice before it.
						let channel = (*channel as usize).min(15);

						if let Some(previous) = self.last_note[channel] {
							engine.glide_from(channel as u8, previous);
						}

						self.last_note[channel] = Some(*note);

						self.voices.push(Voice {
							engine,
							pending: vec![event.clone()],
							note: *note,
							age: 0,
							silent: 0,
							released: false,
							release_age: 0,
							fade: 0,
						});
					}
				}
				NoteEvent::Stop { note, .. } => {
					// A host's immediate stop releases every voice playing that note.
					for voice in self.voices.iter_mut().filter(|voice| voice.note == *note) {
						voice.pending.push(event.clone());
						voice.released = true;
						voice.release_age = 0;
					}
				}
				NoteEvent::ImmediateStop => {
					for voice in &mut self.voices {
						voice.pending.push(event.clone());
						voice.released = true;
						voice.release_age = 0;
					}
				}
				NoteEvent::NoteOff { note, .. } => {
					self.release(event, *note);
				}
				_ => {}
			}
		}

		let mut mix = AudioBlock::silent(frames);
		// Both are one block on the stack: the audio path must not allocate.
		let silence = [[0.0f32; 2]; BLOCK];

		for voice in &mut self.voices {
			let mut buffer = [[0.0f32; 2]; BLOCK];

			voice
				.engine
				.process_with_sidechain(&silence, sidechain, &voice.pending, &mut buffer);
			voice.pending.clear();
			voice.age += 1;

			let fade = voice.fade;

			for (frame, sample) in buffer.iter().take(frames).enumerate() {
				let gain = fade_gain(fade, frame);

				mix.channels[0][frame] += sample[0] * gain;
				mix.channels[1][frame] += sample[1] * gain;
			}

			voice.fade = fade.saturating_sub(frames as u32);

			// A released voice is retired once it has been quiet for a while, or
			// when its release window runs out.
			if voice.released {
				voice.release_age += 1;
			}

			let peak = buffer.iter().take(frames).fold(0.0f32, |peak, frame| {
				peak.max(frame[0].abs()).max(frame[1].abs())
			});

			if peak < 1e-4 {
				voice.silent += 1;
			} else {
				voice.silent = 0;
			}
		}

		let release_window = release_blocks(self.rate);
		let mut index = 0;

		while index < self.voices.len() {
			let voice = &self.voices[index];

			// A replaced voice is gone once its ramp reaches zero, whether or not
			// the graph it ran ever went quiet.
			let faded = voice.fade == 0 && voice.note == NOTE_NONE;

			if faded
				|| expired(
					voice.age,
					voice.silent,
					voice.released,
					voice.release_age,
					release_window,
				) {
				let voice = self.voices.remove(index);

				if self.spare.len() < POLYPHONY {
					self.spare.push(voice.engine);
				}
			} else {
				index += 1;
			}
		}

		self.outer.inject(self.out, mix);
		self.outer
			.process_with_sidechain(input, sidechain, events, out);
	}
}

#[cfg(test)]
mod tests;
