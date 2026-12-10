//! The node catalog: the kinds the patcher ships, and one descriptor per
//! product module.
//!
//! Kept apart from the graph itself: this is data, and it is long.

use super::*;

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
