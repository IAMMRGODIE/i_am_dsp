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

/// The node kinds the patcher ships itself.
const BUILTINS: &[NodeDesc] = &[
	NodeDesc {
		id: "input:midi",
		name: "MIDI In",
		inputs: &[],
		outputs: &[port("midi", SignalKind::Midi)],
		latency: 0,
		params: &[],
	},
	NodeDesc {
		id: "input:audio",
		name: "Audio In",
		inputs: &[],
		outputs: &[port("audio", AUDIO)],
		latency: 0,
		params: &[],
	},
	NodeDesc {
		id: "input:sidechain",
		name: "Sidechain In",
		inputs: &[],
		outputs: &[optional("audio", AUDIO)],
		latency: 0,
		params: &[],
	},
	NodeDesc {
		id: "table:shape",
		name: "Table",
		inputs: &[],
		outputs: &[port("wave", SignalKind::Wavetable)],
		latency: 0,
		params: &[choice_param("shape", 0.0, 4.0, CONSTRUCTOR_SHAPES)],
	},
	NodeDesc {
		id: "osc:shape",
		name: "Oscillator",
		inputs: &[],
		outputs: &[port("osc", SignalKind::Osc)],
		latency: 0,
		params: &[choice_param("shape", 0.0, 4.0, CONSTRUCTOR_SHAPES)],
	},
	NodeDesc {
		id: "osc:am",
		name: "AM",
		inputs: &[
			port("carrier", SignalKind::Wavetable),
			port("modulator", SignalKind::Wavetable),
		],
		outputs: &[port("osc", SignalKind::Osc)],
		latency: 0,
		params: &[
			param("depth", 0.5, 0.0, 1.0),
			log_param("ratio", 1.0, 0.0625, 16.0),
		],
	},
	NodeDesc {
		id: "osc:rm",
		name: "RM",
		inputs: &[
			port("carrier", SignalKind::Wavetable),
			port("modulator", SignalKind::Wavetable),
		],
		outputs: &[port("osc", SignalKind::Osc)],
		latency: 0,
		params: &[
			param("depth", 0.5, 0.0, 1.0),
			log_param("ratio", 1.0, 0.0625, 16.0),
		],
	},
	NodeDesc {
		id: "osc:pm",
		name: "PM",
		inputs: &[
			port("carrier", SignalKind::Wavetable),
			port("modulator", SignalKind::Wavetable),
		],
		outputs: &[port("osc", SignalKind::Osc)],
		latency: 0,
		params: &[
			param("depth", 1.0, 0.0, 8.0),
			log_param("ratio", 1.0, 0.0625, 16.0),
		],
	},
	NodeDesc {
		id: "osc:fm",
		name: "FM",
		inputs: &[
			port("carrier", SignalKind::Wavetable),
			port("modulator", SignalKind::Wavetable),
		],
		outputs: &[port("osc", SignalKind::Osc)],
		latency: 0,
		params: &[
			param("depth", 2.0, 0.0, 16.0),
			log_param("ratio", 1.0, 0.0625, 16.0),
		],
	},
	NodeDesc {
		id: "warp:bend",
		name: "Bend",
		inputs: &[port("wave", SignalKind::Wavetable)],
		outputs: &[port("wave", SignalKind::Wavetable)],
		latency: 0,
		params: &[param("power", 1.0, 0.25, 4.0)],
	},
	NodeDesc {
		id: "warp:mirror",
		name: "Mirror",
		inputs: &[port("wave", SignalKind::Wavetable)],
		outputs: &[port("wave", SignalKind::Wavetable)],
		latency: 0,
		params: &[param("amount", 0.0, 0.0, 1.0)],
	},
	NodeDesc {
		id: "warp:sync",
		name: "Sync",
		inputs: &[port("wave", SignalKind::Wavetable)],
		outputs: &[port("wave", SignalKind::Wavetable)],
		latency: 0,
		params: &[log_param("ratio", 1.0, 1.0, 8.0)],
	},
	NodeDesc {
		id: "warp:quantize",
		name: "Quantize",
		inputs: &[port("wave", SignalKind::Wavetable)],
		outputs: &[port("wave", SignalKind::Wavetable)],
		latency: 0,
		params: &[step_param("steps", 1.0, 1.0, 64.0, 1.0)],
	},
	NodeDesc {
		id: "warp:remap",
		name: "Remap",
		inputs: &[
			port("wave", SignalKind::Wavetable),
			// Without a curve the remap reads the table straight through.
			optional("curve", SignalKind::Wavetable),
		],
		outputs: &[port("wave", SignalKind::Wavetable)],
		latency: 0,
		params: &[param("amount", 0.0, 0.0, 1.0)],
	},
	NodeDesc {
		id: "voice:in",
		name: "Voice In",
		inputs: &[port("midi", SignalKind::Midi)],
		outputs: &[port("midi", SignalKind::Midi)],
		latency: 0,
		params: &[step_param("voices", 8.0, 1.0, 8.0, 1.0)],
	},
	NodeDesc {
		id: "voice:out",
		name: "Voice Out",
		inputs: &[port("audio", AUDIO)],
		outputs: &[port("audio", AUDIO)],
		latency: 0,
		params: &[],
	},
	NodeDesc {
		id: "out:audio",
		name: "Audio Out",
		inputs: &[port("audio", AUDIO)],
		outputs: &[],
		latency: 0,
		params: &[param("gain", 1.0, 0.0, 2.0)],
	},
	NodeDesc {
		id: "split:ms",
		name: "M/S Split",
		inputs: &[port("audio", AUDIO)],
		outputs: &[
			port("mid", SignalKind::Audio(Channels::Mono)),
			port("side", SignalKind::Audio(Channels::Mono)),
		],
		latency: 0,
		params: &[],
	},
	NodeDesc {
		id: "split:lr",
		name: "L/R Split",
		inputs: &[port("audio", AUDIO)],
		outputs: &[port("left", AUDIO), port("right", AUDIO)],
		latency: 0,
		params: &[],
	},
	NodeDesc {
		id: "split:bands",
		name: "Band Split",
		inputs: &[port("audio", AUDIO)],
		outputs: &[port("low", AUDIO), port("mid", AUDIO), port("high", AUDIO)],
		latency: 0,
		params: &[
			log_param("low", 120.0, 20.0, 1_000.0),
			log_param("high", 2_000.0, 200.0, 20_000.0),
		],
	},
	NodeDesc {
		id: "mixer",
		name: "Mixer",
		inputs: &[port("a", AUDIO), optional("b", AUDIO)],
		outputs: &[port("audio", AUDIO)],
		latency: 0,
		params: &[param("a", 1.0, 0.0, 2.0), param("b", 1.0, 0.0, 2.0)],
	},
	NodeDesc {
		id: "mix:ms",
		name: "M/S Mix",
		inputs: &[port("mid", AUDIO), port("side", AUDIO)],
		outputs: &[port("audio", AUDIO)],
		latency: 0,
		params: &[],
	},
	NodeDesc {
		id: "mix:lr",
		name: "L/R Mix",
		inputs: &[port("left", AUDIO), port("right", AUDIO)],
		outputs: &[port("audio", AUDIO)],
		latency: 0,
		params: &[],
	},
	NodeDesc {
		id: "mix:bands",
		name: "Band Mix",
		inputs: &[port("low", AUDIO), port("mid", AUDIO), port("high", AUDIO)],
		outputs: &[port("audio", AUDIO)],
		latency: 0,
		params: &[
			param("low", 1.0, 0.0, 2.0),
			param("mid", 1.0, 0.0, 2.0),
			param("high", 1.0, 0.0, 2.0),
		],
	},
	NodeDesc {
		id: "lfo",
		name: "LFO",
		inputs: &[],
		outputs: &[port("control", SignalKind::Control)],
		latency: 0,
		params: &[
			log_param("rate", 1.0, 0.01, 20.0),
			choice_param("shape", 0.0, 3.0, SHAPES),
			bool_param("sync", 0.0),
			log_param("beats", 1.0, 0.03125, 32.0),
			bool_param("one_shot", 0.0),
		],
	},
	NodeDesc {
		id: "macro",
		name: "Macro",
		// No input: the value comes from the host's parameter table, and the port
		// is what a modulation link reads.
		inputs: &[],
		outputs: &[port("control", SignalKind::Control)],
		latency: 0,
		params: &[step_param("index", 1.0, 1.0, 64.0, 1.0)],
	},
	NodeDesc {
		id: "random",
		name: "Random",
		inputs: &[],
		outputs: &[port("control", SignalKind::Control)],
		latency: 0,
		params: &[
			// Smooth sits first: it is the control that stays, while the rate slot
			// trades between hertz and beats with Sync. Behind the rate, switching
			// Sync would move it from one side of the card to the other.
			log_param("smooth", 20.0, 0.1, 500.0),
			log_param("rate", 4.0, 0.01, 20.0),
			bool_param("sync", 0.0),
			log_param("beats", 1.0, 0.03125, 32.0),
			// A note does not restart this: a slow walk under the whole session,
			// rather than a new one per note.
			toggle_param("free", 0.0),
			// The walk's number. Zero keeps the one the node's id hashes to, so a
			// patch written before this parameter sounds exactly as it did.
			step_param("seed", 0.0, 0.0, 4095.0, 1.0),
			// What paces that walk: Host follows the song when there is one and the
			// clock otherwise; Song and Clock say which, and Song without a position
			// is the per-note stream.
			choice_param("timebase", 0.0, 2.0, TIME_BASES),
		],
	},
	NodeDesc {
		id: "table",
		name: "Table",
		inputs: &[],
		outputs: &[port("control", SignalKind::Control)],
		latency: 0,
		params: &[
			log_param("rate", 1.0, 0.01, 20.0),
			choice_param("shape", 0.0, 3.0, SHAPES),
			param("morph", 0.0, 0.0, 1.0),
			bool_param("sync", 0.0),
			log_param("beats", 1.0, 0.03125, 32.0),
		],
	},
	NodeDesc {
		id: "pitch",
		name: "Pitch",
		inputs: &[port("audio", AUDIO)],
		outputs: &[port("control", SignalKind::Control)],
		latency: 0,
		params: &[
			param("clarity", 0.5, 0.0, 1.0),
			log_param("glide", 20.0, 0.1, 1000.0),
		],
	},
	NodeDesc {
		id: "midi",
		name: "MIDI",
		// The events come from the host through the graph; the port is what the
		// page draws, and says the node needs a MIDI source.
		inputs: &[port("midi", SignalKind::Midi)],
		outputs: &[port("control", SignalKind::Control)],
		latency: 0,
		params: &[
			choice_param("mode", 0.0, 1.0, MIDI_MODES),
			step_param("transpose", 0.0, -24.0, 24.0, 1.0),
			param("fine", 0.0, -100.0, 100.0),
		],
	},
	NodeDesc {
		id: "map",
		name: "Map",
		// The one node whose input is a control rather than audio, and whose
		// output is a curve of it: what makes it a mapping instead of a
		// modulation, which just adds to a parameter.
		inputs: &[port("control", SignalKind::Control)],
		outputs: &[port("control", SignalKind::Control)],
		latency: 0,
		params: &[],
	},
	NodeDesc {
		id: "envelope",
		name: "Envelope",
		inputs: &[port("audio", AUDIO)],
		outputs: &[port("control", SignalKind::Control)],
		latency: 0,
		params: &[
			log_param("attack", 10.0, 1.0, 500.0),
			log_param("release", 100.0, 1.0, 500.0),
		],
	},
	// The envelope a note triggers, as a control: the audio `adsr` is the voice,
	// and `envelope` follows audio. Neither gives a parameter a per-note contour.
	NodeDesc {
		id: "env:note",
		name: "Note ADSR",
		inputs: &[],
		outputs: &[port("control", SignalKind::Control)],
		latency: 0,
		// The audio envelope's own names, so the card can draw the same picture
		// with the same hero; the times are milliseconds like theirs.
		params: &[
			param("delay_time", 0.0, 0.0, 5_000.0),
			log_param("attack_time", 10.0, 1.0, 5_000.0),
			param("hold_time", 0.0, 0.0, 5_000.0),
			log_param("decay_time", 200.0, 1.0, 5_000.0),
			param("sustain_level", 0.5, 0.0, 1.0),
			log_param("release_time", 200.0, 1.0, 10_000.0),
			param("attack_bend", 0.0, -10.0, 10.0),
			param("decay_bend", 0.0, -10.0, 10.0),
			param("release_bend", 0.0, -10.0, 10.0),
			param("velocity", 0.5, 0.0, 1.0),
			// One Sync switch for the whole envelope, as the audio envelope has:
			// the musical lengths below are what the switch turns on.
			toggle_param("sync", 0.0),
			log_param("delay.beats", 1.0, 0.03125, 32.0),
			log_param("attack.beats", 1.0, 0.03125, 32.0),
			log_param("hold.beats", 1.0, 0.03125, 32.0),
			log_param("decay.beats", 1.0, 0.03125, 32.0),
			log_param("release.beats", 1.0, 0.03125, 32.0),
		],
	},
	NodeDesc {
		id: "delay",
		name: "Lookahead",
		inputs: &[port("audio", AUDIO)],
		outputs: &[port("audio", AUDIO)],
		latency: 64,
		params: &[
			param("time", 0.25, 1.0, 1000.0),
			param("feedback", 0.3, 0.0, 0.95),
		],
	},
	// A note on the canvas: no ports, no parameters, nothing to play. It exists so
	// a patch can explain itself where it is, and its text rides in the patch text
	// beside the graph rather than in a slot, because it is a person's writing.
	NodeDesc {
		id: "text",
		name: "Text",
		inputs: &[],
		outputs: &[],
		latency: 0,
		params: &[],
	},
];

/// Every node kind: the built-ins and one `mod:<id>` per product module.
pub fn catalog() -> &'static [NodeDesc] {
	static CATALOG: std::sync::OnceLock<Vec<NodeDesc>> = std::sync::OnceLock::new();

	CATALOG.get_or_init(|| {
		let mut kinds = BUILTINS.to_vec();
		kinds.extend(module_catalog());
		kinds.extend(table_catalog());
		kinds.push(adsr_catalog());
		kinds.extend(synth_catalog());
		kinds
	})
}

/// The audio output every product module has.
const MODULE_OUTPUTS: &[PortDesc] = &[PortDesc {
	name: "audio",
	kind: AUDIO,
	optional: false,
}];

/// One kind per module in the effect catalog, with the module's own schema.
fn module_catalog() -> Vec<NodeDesc> {
	let mut kinds = Vec::new();

	for module in i_am_effects::catalog::MODULES {
		let id: &'static str = Box::leak(format!("mod:{}", module.id).into_boxed_str());
		let latency = (module.build)(44_100).delay();
		let mut params: Vec<ParamDesc> = Vec::new();

		for parameter in module.parameters() {
			let name: &'static str = Box::leak(parameter.identifier.clone().into_boxed_str());

			if let Some(desc) = parameter_desc(name, &parameter) {
				params.push(desc);
			}
		}

		// The ports the product declares: a key input for the modules that read a
		// sidechain, a note input for the ones that follow the note being played.
		// The note port is the only way a person can see that a card listens to
		// notes — the notes themselves ride the block's context, the way a host
		// hands them over, so that wire carries no data.
		let io = i_am_effects::catalog::module_io(module.id);
		let mut inputs: Vec<PortDesc> = vec![port("audio", AUDIO)];

		if io.audio_inputs > 1 {
			inputs.push(optional("sidechain", AUDIO));
		}

		if io.notes {
			inputs.push(optional("notes", SignalKind::Midi));
		}

		let inputs: &'static [PortDesc] = Box::leak(inputs.into_boxed_slice());

		kinds.push(NodeDesc {
			id,
			name: module.name,
			inputs,
			outputs: MODULE_OUTPUTS,
			latency,
			params: Box::leak(params.into_boxed_slice()),
		});
	}

	kinds
}

/// One kind per synth product, with a notes input and the product's schema.
/// The envelope node's controls: the products' own ADSR, envelope and voice.
pub fn adsr_parameters() -> Vec<Parameter> {
	use i_am_dsp::prelude::{Adsr, EqualTemperament, SineWave, TableOsc};

	Adsr::<TableOsc<SineWave>, EqualTemperament, 2>::new(
		TableOsc(SineWave),
		EqualTemperament,
		48_000,
	)
	.get_parameters()
}

/// The envelope node: the products' ADSR controls, with the graph's ports.
fn adsr_catalog() -> NodeDesc {
	let mut params: Vec<ParamDesc> = Vec::new();

	for parameter in adsr_parameters() {
		let name: &'static str = Box::leak(parameter.identifier.clone().into_boxed_str());

		if let Some(desc) = parameter_desc(name, &parameter) {
			params.push(desc);
		}
	}

	NodeDesc {
		id: "adsr",
		name: "ADSR",
		inputs: Box::leak(
			vec![port("midi", SignalKind::Midi), port("osc", SignalKind::Osc)].into_boxed_slice(),
		),
		outputs: Box::leak(vec![port("audio", AUDIO)].into_boxed_slice()),
		latency: 0,
		params: Box::leak(params.into_boxed_slice()),
	}
}

/// The product tables, and the parameters their product pages edit.
const TABLE_PRODUCTS: &[(&str, &str)] = &[
	("shapes", "Shapes Table"),
	("additive", "Additive Table"),
	("spectrum", "Spectrum Table"),
	("script", "Script Table"),
	("canvas", "Canvas Table"),
];

/// A table node: the product's own parameters, on the graph's ports.
///
/// The output stage (gain, pitch, pan) stays on the envelope node: a table is
/// read by it, not played by itself.
fn table_catalog() -> Vec<NodeDesc> {
	let mut kinds = Vec::new();

	for (product, name) in TABLE_PRODUCTS {
		let Some(descriptor) = crate::synths::synth(product) else {
			continue;
		};

		let id: &'static str = Box::leak(format!("table:{product}").into_boxed_str());
		let mut params: Vec<ParamDesc> = Vec::new();

		for parameter in (descriptor.parameters)() {
			if matches!(
				parameter.identifier.as_str(),
				"gain" | "pitch" | "pitch_factor" | "pan"
			) {
				continue;
			}

			let param_name: &'static str = Box::leak(parameter.identifier.clone().into_boxed_str());

			if let Some(desc) = parameter_desc(param_name, &parameter) {
				params.push(desc);
			}
		}

		kinds.push(NodeDesc {
			id,
			name,
			inputs: &[],
			outputs: Box::leak(vec![port("wave", SignalKind::Wavetable)].into_boxed_slice()),
			latency: 0,
			params: Box::leak(params.into_boxed_slice()),
		});
	}

	kinds
}

fn synth_catalog() -> Vec<NodeDesc> {
	let mut kinds = Vec::new();

	for descriptor in crate::synths::ALL {
		let id: &'static str = Box::leak(descriptor.kind().into_boxed_str());
		let mut params: Vec<ParamDesc> = Vec::new();

		for parameter in (descriptor.parameters)() {
			let name: &'static str = Box::leak(parameter.identifier.clone().into_boxed_str());

			if let Some(desc) = parameter_desc(name, &parameter) {
				params.push(desc);
			}
		}

		kinds.push(NodeDesc {
			id,
			name: descriptor.name,
			inputs: Box::leak(vec![port("notes", SignalKind::Midi)].into_boxed_slice()),
			outputs: Box::leak(vec![port("audio", AUDIO)].into_boxed_slice()),
			latency: 0,
			params: Box::leak(params.into_boxed_slice()),
		});
	}

	kinds
}

/// One catalog parameter, built from the product's own declaration.
fn parameter_desc(name: &'static str, parameter: &Parameter) -> Option<ParamDesc> {
	// A unit the product did not name is not shown as one.
	let unit = match parameter.meta.unit.name() {
		"none" => None,
		named => Some(named),
	};

	match &parameter.value {
		Value::Float {
			value,
			range,
			logarithmic,
		} => Some(ParamDesc {
			name,
			default: *value,
			min: *range.start(),
			max: *range.end(),
			logarithmic: *logarithmic,
			step: 0.0,
			choices: parameter.meta.choices,
			boolean: false,
			unit,
		}),
		Value::Int {
			value,
			range,
			logarithmic,
		} => Some(ParamDesc {
			name,
			default: *value as f32,
			min: *range.start() as f32,
			max: *range.end() as f32,
			logarithmic: *logarithmic,
			step: 1.0,
			choices: parameter.meta.choices,
			boolean: false,
			unit,
		}),
		Value::Bool(value) => Some(ParamDesc {
			name,
			default: if *value { 1.0 } else { 0.0 },
			min: 0.0,
			max: 1.0,
			logarithmic: false,
			step: 1.0,
			choices: None,
			boolean: true,
			unit: None,
		}),
		_ => None,
	}
}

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
