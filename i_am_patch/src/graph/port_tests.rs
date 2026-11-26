//! The graph's tests: nodes, edges and the modulations between them.

use super::*;

/// A module's card draws the ports its product declares: the key input for the
/// modules that read one (even the two that never name it in a parameter), and
/// a note input for the effects that follow the note being played.
#[test]
fn a_module_gets_the_ports_its_product_declares() {
	let inputs = |kind: &str| node(kind).expect("a kind").inputs;

	assert_eq!(
		inputs("mod:filter").len(),
		1,
		"a plain effect has one input"
	);
	assert_eq!(inputs("mod:filter")[0].kind, AUDIO);

	for kind in ["mod:compressor", "mod:ring_mod", "mod:filter_table"] {
		let ports = inputs(kind);

		assert_eq!(ports.len(), 2, "{kind} takes a key signal");
		assert_eq!(ports[1].name, "sidechain");
		assert!(
			ports[1].optional,
			"{kind}: a key input may be left unplugged"
		);
	}

	for kind in [
		"mod:autotune",
		"mod:spectral_retune",
		"mod:resonator",
		"mod:unstablizer",
	] {
		let ports = inputs(kind);

		assert_eq!(ports.len(), 2, "{kind} follows notes");
		assert_eq!(ports[1].kind, SignalKind::Midi, "{kind}");
		assert_eq!(ports[1].name, "notes");
	}

	// The key input stays port 1: the effect reads it there.
	assert_eq!(inputs("mod:vocoder")[1].name, "sidechain");
}
