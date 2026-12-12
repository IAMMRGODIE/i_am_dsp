//! What a chain with nothing in it does, and how it parses an id.

use i_am_dsp::prelude::{Effect, Parameters, SetValue};

/// An empty chain passes the signal through, so it must never claim to be idle:
/// a wrapper that skips the block would drop what the chain was handed.
#[test]
fn an_empty_chain_is_never_idle() {
	let chain: Vec<Box<dyn Effect<2>>> = Vec::new();

	assert!(!chain.is_idle(false), "an empty chain claimed to be idle");
	assert!(!chain.is_idle(true), "an empty chain claimed to be idle");
}

/// A chain's parameter id is "index.name"; anything else is refused instead of
/// panicking on the audio thread.
#[test]
fn a_chain_refuses_a_malformed_parameter_id() {
	let mut chain: Vec<Box<dyn Effect<2>>> = Vec::new();

	assert!(!chain.set_parameter("cutoff", SetValue::Float(1.0)));
	assert!(!chain.set_parameter("first.cutoff", SetValue::Float(1.0)));
	assert!(!chain.set_parameter("0.cutoff", SetValue::Float(1.0)));
}
