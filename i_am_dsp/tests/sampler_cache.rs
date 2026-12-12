//! The sampler voice reads its slot through a cache; a write the editor makes
//! directly has to be picked up on the next sync.

use std::sync::{Arc, Mutex};

use i_am_dsp::generators::sampler_voice::{SampleData, SampleSlot, SamplerVoice};
use i_am_dsp::prelude::Oscillator;

fn sample(value: f32) -> SampleData {
	SampleData {
		name: "test".into(),
		rate: 48_000,
		pcm: vec![value; 64],
		right: None,
	}
}

#[test]
fn a_slot_written_directly_is_read_on_the_next_sync() {
	let slot = Arc::new(Mutex::new(SampleSlot::default()));
	let mut voice = SamplerVoice::with_slot(slot.clone());

	slot.lock().expect("slot").sample = Some(Arc::new(sample(0.5)));
	voice.sync();

	let first = voice.play_at(440.0, 0.0, [0.0; 2]);
	assert!(first[0].abs() > 0.0, "the sample did not play");

	slot.lock().expect("slot").sample = Some(Arc::new(sample(0.25)));
	voice.sync();

	let second = voice.play_at(440.0, 0.0, [0.0; 2]);
	assert!(
		(second[0] - first[0] * 0.5).abs() < 1e-6,
		"{second:?} after {first:?}"
	);
}
