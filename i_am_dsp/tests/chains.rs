//! What a chain with nothing in it does.

use i_am_dsp::prelude::Effect;

/// An empty chain passes the signal through, so it must never claim to be idle:
/// a wrapper that skips the block would drop what the chain was handed.
#[test]
fn an_empty_chain_is_never_idle() {
	let chain: Vec<Box<dyn Effect<2>>> = Vec::new();

	assert!(!chain.is_idle(false), "an empty chain claimed to be idle");
	assert!(!chain.is_idle(true), "an empty chain claimed to be idle");
}
