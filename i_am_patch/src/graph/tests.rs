//! The graph's tests: nodes, edges and the modulations between them.

#[test]
fn a_table_node_carries_the_product_parameters() {
	let catalog = super::catalog();
	let kind = catalog
		.iter()
		.find(|kind| kind.id == "table:shapes")
		.expect("the shapes table");

	assert!(
		kind.params
			.iter()
			.any(|param| param.name == "oscillator.smooth_factor")
	);
	assert!(!kind.params.iter().any(|param| param.name == "gain"));
}

use super::*;

#[test]
fn a_curve_reads_between_its_points() {
	let point = |time: f32, value: f32, bend: f32| Point { time, value, bend };
	let line = [point(0.0, 0.0, 0.0), point(1.0, 1.0, 0.0)];

	assert_eq!(Point::curve(&[], 0.3), 0.3, "no points is the identity");
	assert!((Point::curve(&line, 0.25) - 0.25).abs() < 1e-6);
	assert_eq!(
		Point::curve(&line, -1.0),
		0.0,
		"outside holds the first value"
	);
	assert_eq!(
		Point::curve(&line, 2.0),
		1.0,
		"outside holds the last value"
	);

	let falling = [point(0.0, 1.0, 0.0), point(1.0, 0.5, 0.0)];
	assert!((Point::curve(&falling, 0.5) - 0.75).abs() < 1e-6);

	let bent = [point(0.0, 0.0, 2.0), point(1.0, 1.0, 0.0)];
	let middle = Point::curve(&bent, 0.5);
	assert!(
		middle < 0.5,
		"a positive bend bows the segment down: {middle}"
	);
}

#[test]
fn a_map_node_has_a_control_on_each_side() {
	let map = node("map").expect("a map node");
	assert_eq!(map.inputs.len(), 1);
	assert_eq!(map.outputs.len(), 1);
	assert_eq!(map.inputs[0].kind, SignalKind::Control);
	assert_eq!(map.outputs[0].kind, SignalKind::Control);
}

#[test]
fn a_parameter_carries_the_range_its_dsp_declares() {
	let gain = node("mod:gain").expect("gain");
	let gain_param = gain.params.iter().find(|p| p.name == "gain").expect("gain");
	assert!(
		gain_param.min <= 0.01 && gain_param.max >= 4.0,
		"{gain_param:?}"
	);
	assert!(gain_param.logarithmic);

	let lfo = node("lfo").expect("lfo");
	let rate = lfo.params.iter().find(|p| p.name == "rate").expect("rate");
	assert_eq!((rate.min, rate.max), (0.01, 20.0));
	assert!(rate.logarithmic);

	let sync = lfo.params.iter().find(|p| p.name == "sync").expect("sync");
	assert!(sync.boolean);
	assert_eq!(sync.step, 1.0);
}

/// Every splitter has a mixer, and the two line up port for port.
#[test]
fn a_split_has_its_mix() {
	for (split_id, mix_id, ports) in [
		("split:ms", "mix:ms", 2),
		("split:lr", "mix:lr", 2),
		("split:bands", "mix:bands", 3),
	] {
		let split = node(split_id).unwrap_or_else(|| panic!("{split_id} is a kind"));
		let mix = node(mix_id).unwrap_or_else(|| panic!("{mix_id} is a kind"));

		assert_eq!(split.outputs.len(), ports, "{split_id}");
		assert_eq!(mix.inputs.len(), ports, "{mix_id}");

		for output in split.outputs {
			assert!(
				mix.inputs.iter().any(|input| input.name == output.name),
				"{mix_id} has no {} input",
				output.name
			);
		}
	}
}

#[test]
fn a_logarithmic_parameter_normalizes_by_ratio() {
	let cutoff = node("mod:filter")
		.expect("filter")
		.params
		.iter()
		.find(|param| param.name == "cutoff")
		.copied()
		.expect("cutoff");

	assert!(cutoff.logarithmic);

	// The geometric middle of a log range is the middle of its curve.
	let middle = (cutoff.min * cutoff.max).sqrt();
	assert!((cutoff.normalize(middle) - 0.5).abs() < 1e-5);
	assert!((cutoff.denormalize(0.5) - middle).abs() < 1.0);

	// Doubling is the same step wherever it starts, which a linear
	// normaliser cannot do.
	let first = cutoff.normalize(cutoff.min * 4.0) - cutoff.normalize(cutoff.min * 2.0);
	let second = cutoff.normalize(cutoff.min * 8.0) - cutoff.normalize(cutoff.min * 4.0);
	assert!((first - second).abs() < 1e-5, "{first} vs {second}");
}

#[test]
fn replacing_a_kind_keeps_the_wires_it_can_carry() {
	let mut graph = Graph::new();
	let input = graph.add_node("input:audio", (0.0, 0.0)).expect("input");
	let gain = graph.add_node("mod:gain", (100.0, 0.0)).expect("gain");
	let out = graph.add_node("out:audio", (200.0, 0.0)).expect("out");
	graph.connect((input, 0), (gain, 0));
	graph.connect((gain, 0), (out, 0));

	assert!(graph.replace_kind(gain, "mod:filter"));

	let node = graph.get(gain).expect("the node kept its id");
	assert_eq!(node.kind.id, "mod:filter");
	assert_eq!(node.position, (100.0, 0.0));
	assert_eq!(graph.edges.len(), 2, "an audio wire on port 0 was dropped");
	assert!(node.params.contains_key("cutoff"));
}

#[test]
fn replacing_a_kind_keeps_a_parameter_it_shares() {
	let mut graph = Graph::new();
	let lfo = graph.add_node("lfo", (0.0, 0.0)).expect("lfo");
	graph.set_param(lfo, "rate", 3.0);
	graph.set_points(
		lfo,
		vec![
			Point {
				time: 0.0,
				value: 0.0,
				bend: 0.0,
			},
			Point {
				time: 1.0,
				value: 1.0,
				bend: 0.0,
			},
		],
	);

	assert!(graph.replace_kind(lfo, "table"));

	let node = graph.get(lfo).expect("the node kept its id");
	assert_eq!(node.params.get("rate"), Some(&3.0));
	assert!(node.points.is_empty(), "a table kept an lfo's curve");
}

#[test]
fn replacing_a_kind_drops_what_the_new_one_cannot_use() {
	let mut graph = Graph::new();
	let lfo = graph.add_node("lfo", (0.0, 0.0)).expect("lfo");
	let filter = graph.add_node("mod:filter", (100.0, 0.0)).expect("filter");
	graph.modulate((lfo, 0), (filter, "cutoff"), 400.0);

	assert!(graph.replace_kind(filter, "mod:reverb"));

	assert!(
		graph.modulations.is_empty(),
		"a link onto a parameter the new kind does not have survived"
	);
}

#[test]
fn the_catalog_includes_the_product_modules() {
	let compressor = node("mod:compressor").expect("the compressor is a kind");
	assert!(
		!compressor.params.is_empty(),
		"no parameters from the schema"
	);
	assert_eq!(compressor.inputs.len(), 2, "main and sidechain");
	assert!(node("mod:distortion").is_some());
	assert!(
		node("mod:filter").is_some(),
		"the effect modules are in the catalog"
	);
}

#[test]
fn a_module_with_a_sidechain_declares_it() {
	let compressor = node("mod:compressor").expect("compressor");
	assert_eq!(compressor.inputs.len(), 2);
	assert_eq!(compressor.inputs[1].name, "sidechain");
	assert!(compressor.inputs[1].optional);

	let gain = node("mod:gain").expect("gain");
	assert_eq!(
		gain.inputs.len(),
		1,
		"only the compressor reads a sidechain"
	);
}

#[test]
fn a_control_source_declares_the_input_it_needs() {
	let pitch = node("pitch").expect("pitch");
	assert_eq!(pitch.inputs.len(), 1, "a pitch tracker reads audio");
	assert_eq!(pitch.inputs[0].name, "audio");
	assert!(matches!(pitch.inputs[0].kind, SignalKind::Audio(_)));

	let midi = node("midi").expect("midi");
	assert_eq!(midi.inputs.len(), 1, "the MIDI source needs a MIDI input");
	assert_eq!(midi.inputs[0].name, "midi");
	assert!(matches!(midi.inputs[0].kind, SignalKind::Midi));

	let envelope = node("envelope").expect("envelope");
	assert!(matches!(envelope.inputs[0].kind, SignalKind::Audio(_)));
}

#[test]
fn removing_a_node_drops_its_modulations() {
	let mut graph = Graph::new();
	let lfo = graph.add_node("lfo", (0.0, 0.0)).expect("lfo");
	let gain = graph.add_node("mod:gain", (0.0, 0.0)).expect("gain");
	graph.modulate((lfo, 0), (gain, "gain"), 0.5);
	assert_eq!(graph.modulations.len(), 1);

	graph.remove_node(lfo);

	assert!(
		graph.modulations.is_empty(),
		"a link from a deleted source would stop the graph compiling"
	);
}

#[test]
fn a_second_link_to_the_same_parameter_moves_the_depth() {
	let mut graph = Graph::new();
	let lfo = graph.add_node("lfo", (0.0, 0.0)).expect("lfo");
	let gain = graph.add_node("mod:gain", (100.0, 0.0)).expect("gain");
	graph.modulate((lfo, 0), (gain, "gain"), 0.5);
	graph.modulate((lfo, 0), (gain, "gain"), 0.9);

	assert_eq!(graph.modulations.len(), 1);
	assert!((graph.modulations[0].depth - 0.9).abs() < 1e-6);
}

#[test]
fn a_depth_can_be_set_by_index() {
	let mut graph = Graph::new();
	let lfo = graph.add_node("lfo", (0.0, 0.0)).expect("lfo");
	let gain = graph.add_node("mod:gain", (100.0, 0.0)).expect("gain");
	graph.modulate((lfo, 0), (gain, "gain"), 0.5);

	assert!(graph.set_modulation_depth(0, 0.25));
	assert!(!graph.set_modulation_depth(9, 0.25));
	assert!((graph.modulations[0].depth - 0.25).abs() < 1e-6);
}

/// A logarithmic range that reaches zero is read on the same symmetric curve its
/// knob draws: half the travel of the gain's 0..4 is 0.28, not 2. A modulation
/// depth the ring shows at half the knob has to move the sound to the place the
/// knob would.
#[test]
fn a_log_range_that_reaches_zero_uses_the_knob_curve() {
	let gain = node("mod:gain")
		.expect("gain")
		.params
		.iter()
		.find(|param| param.name == "gain")
		.copied()
		.expect("gain");

	// 1 % of the endpoint is the scale, the way `symlogScale` in the card has it.
	assert!(
		(gain.normalize(1.0) - 0.7384).abs() < 1e-3,
		"{}",
		gain.normalize(1.0)
	);
	assert!(
		(gain.denormalize(0.5) - 0.2818).abs() < 1e-3,
		"{}",
		gain.denormalize(0.5)
	);
	assert!((gain.denormalize(gain.normalize(1.0)) - 1.0).abs() < 1e-3);

	// The ends stay the ends.
	assert_eq!(gain.normalize(0.0), 0.0);
	assert!((gain.normalize(4.0) - 1.0).abs() < 1e-6);

	// A range that is purely positive still logs: ten times the minimum is a
	// tenth of the travel on an eleven-octave cutoff.
	let cutoff = node("mod:filter")
		.expect("filter")
		.params
		.iter()
		.find(|param| param.name == "cutoff")
		.copied()
		.expect("cutoff");

	assert!((cutoff.normalize(cutoff.min) - 0.0).abs() < 1e-6);
	assert!((cutoff.normalize(cutoff.max) - 1.0).abs() < 1e-6);
	assert!((cutoff.normalize(cutoff.min * 10.0) - 0.301).abs() < 1e-3);
}
