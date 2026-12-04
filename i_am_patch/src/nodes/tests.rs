//! What the node builders do to the sound: the voices, the sources and the meters.

use super::oscillator::{ShapeTable, VoiceOsc};
use super::table::{WarpedTable, apply_params};
use super::*;

#[cfg(test)]
mod voice_tests {
	use super::*;

	fn sine() -> ShapeTable {
		ShapeTable {
			shape: Arc::new(AtomicU32::new(0)),
		}
	}

	fn shared(value: f32) -> Arc<AtomicU32> {
		Arc::new(AtomicU32::new(value.to_bits()))
	}

	/// The envelope's Voice page mixes value types; each has to reach the DSP.
	/// The mix wrappers are averages: the second source is heard, and the level
	/// stays the level of one.
	#[test]
	fn a_summed_constructor_is_normalized() {
		struct Fixed(f32);

		impl Parameters for Fixed {
			fn get_parameters(&self) -> Vec<Parameter> {
				Vec::new()
			}

			fn set_parameter(&mut self, _: &str, _: SetValue) -> bool {
				false
			}
		}

		impl WaveTable for Fixed {
			fn sample(&self, _: f32, _: usize) -> f32 {
				self.0
			}
		}

		impl Oscillator<2> for Fixed {
			fn play_at(&self, _: f32, _: f32, _: [f32; 2]) -> [f32; 2] {
				[self.0; 2]
			}
		}

		let table = super::table::SumTable::new(vec![Box::new(Fixed(1.0)), Box::new(Fixed(3.0))]);

		assert_eq!(table.sample(0.0, 0), 2.0);

		let oscillator = SumOsc::new(vec![Box::new(Fixed(1.0)), Box::new(Fixed(3.0))]);

		assert_eq!(oscillator.play_at(440.0, 0.0, [0.0; 2]), [2.0; 2]);
	}
	#[test]
	fn an_envelope_takes_its_voice_parameters() {
		use i_am_dsp::prelude::Value as ParamValue;

		let mut node = AdsrNode::new(48_000);

		assert!(node.install(Box::new(TableOsc(sine()))));

		node.set_param("unisons", 4.0);
		node.set_param("random_phase_by_channel", 1.0);

		let inner = node.inner.as_ref().expect("installed");
		let parameters = inner.get_parameters();
		let unisons = parameters
			.iter()
			.find(|parameter| parameter.identifier == "unisons")
			.expect("unisons");
		let channel = parameters
			.iter()
			.find(|parameter| parameter.identifier == "random_phase_by_channel")
			.expect("phase per channel");

		match unisons.value {
			ParamValue::Int { value, .. } => assert_eq!(value, 4),
			_ => panic!("unisons is not an int"),
		}

		match channel.value {
			ParamValue::Bool(value) => assert!(value),
			_ => panic!("phase per channel is not a bool"),
		}
	}

	fn play(kind: ModKind, depth: f32) -> f32 {
		let oscillator = VoiceOsc::new(
			kind,
			Box::new(sine()),
			Box::new(sine()),
			shared(depth),
			shared(1.0),
		);

		oscillator.play_at(440.0, 0.0, [0.25, 0.25])[0]
	}

	/// Ring at zero depth is the carrier; at full depth it is the product.
	#[test]
	fn the_ring_modulation_multiplies_both_tables() {
		let carrier = sine().sample(0.25, 0);

		assert!((play(ModKind::Rm, 0.0) - carrier).abs() < 1e-5);
		assert!((play(ModKind::Rm, 1.0) - carrier * carrier).abs() < 1e-5);
	}

	/// AM keeps the carrier and scales it by the modulator.
	#[test]
	fn the_amplitude_modulation_scales_the_carrier() {
		let carrier = sine().sample(0.25, 0);

		assert!((play(ModKind::Am, 0.0) - carrier).abs() < 1e-5);
		assert!((play(ModKind::Am, 1.0) - carrier * (1.0 + carrier)).abs() < 1e-5);
	}

	/// A product table is a snapshot of the product's fields, so the node keeps the
	/// values and the table follows them through sync: a knob move reaches the note
	/// that is already sounding.
	#[test]
	fn a_product_table_follows_its_node() {
		let kind = crate::graph::node("table:additive").expect("the kind");
		let params: BTreeMap<&'static str, f32> = kind
			.params
			.iter()
			.map(|param| (param.name, param.default))
			.collect();

		let mut node = ProductTableNode::new(
			|| {
				Box::new(OscTable::<2, _>(AdditiveOsc::<BendedSawGen, 64, 2>::new(
					BendedSawGen::default(),
					32,
				)))
			},
			&params,
		);

		let Some(ConstructorSpec::Table(mut table)) = node.constructor_spec() else {
			panic!("a product table is a table");
		};

		let snapshot = |table: &dyn WaveTable| -> Vec<f32> {
			table
				.get_parameters()
				.iter()
				.map(|parameter| match parameter.value.clone().to_set_value() {
					SetValue::Float(value) => value,
					SetValue::Int(value) => value as f32,
					SetValue::Bool(value) => value as u8 as f32,
					_ => f32::NAN,
				})
				.collect()
		};

		let before = snapshot(table.as_ref());

		// Every parameter the card shows, moved somewhere else.
		for param in kind.params.iter() {
			node.set_param(param.name, param.default + 0.25);
		}

		table.sync();

		let after = snapshot(table.as_ref());

		assert_ne!(
			before,
			after,
			"the table kept the values it was built with: {} parameters, none moved",
			kind.params.len()
		);
	}

	/// The card's ids carry the product's path; the table is the oscillator
	/// alone, so the path has to come off before the write.
	#[test]
	fn a_table_strips_the_processor_path() {
		use i_am_dsp::prelude::{Value as ParamValue, WaveSlot};

		let slot = Arc::new(std::sync::Mutex::new(WaveSlot::default()));
		let mut table = OscTable::<2, _>(WaveFramesOsc::with_slot(slot));
		let mut params = BTreeMap::new();

		params.insert("oscillator.smooth_factor", 1.0);
		apply_params(&mut table, &params);

		let found = table
			.get_parameters()
			.into_iter()
			.find(|parameter| parameter.identifier == "smooth_factor")
			.expect("the parameter");

		match found.value {
			ParamValue::Float { value, .. } => assert!((value - 1.0).abs() < 1e-6),
			_ => panic!("the smooth factor is not a float"),
		}
	}

	/// A warp reads the carrier where the phase function points.
	#[test]
	fn a_warp_reads_where_the_phase_points() {
		let table = WarpedTable {
			wave: Box::new(sine()),
			mode: WarpMode::Mirror,
			amount: shared(1.0),
			curve: None,
		};

		// A full fold maps a quarter cycle to a half.
		assert!((table.sample(0.25, 0) - sine().sample(0.5, 0)).abs() < 1e-5);
	}

	/// A remap with no curve is the table itself.
	#[test]
	fn a_remap_without_a_curve_reads_straight_through() {
		let table = WarpedTable {
			wave: Box::new(sine()),
			mode: WarpMode::Remap,
			amount: shared(1.0),
			curve: None,
		};

		assert!((table.sample(0.3, 0) - sine().sample(0.3, 0)).abs() < 1e-6);
	}

	/// The remap warp lerps towards the curve table it is given.
	#[test]
	fn a_remap_warp_follows_its_curve() {
		let curve = ShapeTable {
			shape: Arc::new(AtomicU32::new(0)),
		};
		let table = WarpedTable {
			wave: Box::new(sine()),
			mode: WarpMode::Remap,
			amount: shared(1.0),
			curve: Some(Box::new(ShapeTable {
				shape: Arc::new(AtomicU32::new(0)),
			})),
		};

		// At full amount the read follows the curve table.
		let expected = sine().sample(curve.sample(0.3, 0), 0);

		assert!((table.sample(0.3, 0) - expected).abs() < 1e-5);
	}

	/// PM and FM at zero depth are the carrier too.
	#[test]
	fn the_phase_modulations_at_zero_depth_are_the_carrier() {
		let carrier = sine().sample(0.25, 0);

		assert!((play(ModKind::Pm, 0.0) - carrier).abs() < 1e-5);
		assert!((play(ModKind::Fm, 0.0) - carrier).abs() < 1e-5);
	}
}

#[cfg(test)]
mod source_tests {
	use super::*;

	fn infos() -> i_am_dsp::ProcessInfos {
		i_am_dsp::ProcessInfos::default()
	}

	fn block(rate: usize) -> BlockContext {
		BlockContext {
			frames: BLOCK,
			rate,
			block: 0,
			events: Vec::new(),
			context: Box::new(()),
		}
	}

	fn control(node: &mut super::note_env::NoteEnvNode, context: &mut BlockContext) -> f32 {
		let mut outputs = [Buffer::Control(0.0)];

		node.process(context, &[], &mut outputs);

		match outputs[0] {
			Buffer::Control(value) => value,
			_ => panic!("the note envelope writes a control buffer"),
		}
	}

	fn envelope(
		attack: f32,
		decay: f32,
		sustain: f32,
		release: f32,
		velocity: f32,
	) -> super::note_env::NoteEnvNode {
		let mut params = BTreeMap::new();

		params.insert("attack_time", attack);
		params.insert("decay_time", decay);
		params.insert("sustain_level", sustain);
		params.insert("release_time", release);
		params.insert("velocity", velocity);

		super::note_env::NoteEnvNode::new(&params)
	}

	/// The contour follows the note: up during the attack, down to the sustain
	/// while it is held, and back to silence once it ends.
	#[test]
	fn a_note_envelope_follows_the_note() {
		let rate = 48_000;
		let mut node = envelope(10.0, 1.0, 0.4, 1.0, 0.0);
		let mut context = block(rate);

		context.events.push(NoteEvent::NoteOn {
			channel: 0,
			note: 60,
			velocity: 1.0,
		});

		// The block is shorter than the attack, so the first answer is partway up.
		let rising = control(&mut node, &mut context);
		let expected = BLOCK as f32 / 480.0;

		assert!(
			(rising - expected).abs() < 0.02,
			"{rising} against {expected}"
		);

		context.events.clear();

		let mut settled = rising;
		for _ in 0..10 {
			settled = control(&mut node, &mut context);
		}

		assert!((settled - 0.4).abs() < 1e-4, "{settled}");

		context.events.push(NoteEvent::NoteOff {
			channel: 0,
			note: 60,
			velocity: 0.0,
		});
		let released = control(&mut node, &mut context);
		assert!(released < 1e-4, "{released}");

		// A second note starts the contour again.
		context.events.clear();
		context.events.push(NoteEvent::NoteOn {
			channel: 0,
			note: 62,
			velocity: 1.0,
		});
		let again = control(&mut node, &mut context);
		assert!(
			again > 0.1,
			"a second note did not restart the contour: {again}"
		);
	}

	fn block_at(rate: usize, tempo: Option<f32>) -> BlockContext {
		let mut context = crate::block::PatchContext::new(rate);
		context.set_transport(tempo, None);

		BlockContext {
			frames: BLOCK,
			rate,
			block: 0,
			events: Vec::new(),
			context: Box::new(context),
		}
	}

	/// One Sync switch for the whole envelope: with it on, a stage lasts what the
	/// host's tempo says, and a host with no tempo leaves the free length standing.
	#[test]
	fn a_note_envelope_can_follow_the_tempo() {
		let rate = 48_000;
		let block_ms = BLOCK as f32 / rate as f32 * 1000.0;
		let mut params = BTreeMap::new();

		// A thirty-second of a beat is 15.6 ms at 120 bpm: a delay the test can
		// step over, while the attack below is a whole beat (500 ms).
		params.insert("delay.beats", 0.03125);
		params.insert("attack_time", 10.0);
		params.insert("attack.beats", 1.0);
		params.insert("sync", 1.0);
		params.insert("velocity", 0.0);

		let mut node = super::note_env::NoteEnvNode::new(&params);
		let mut context = block_at(rate, Some(120.0));

		context.events.push(NoteEvent::NoteOn {
			channel: 0,
			note: 60,
			velocity: 1.0,
		});

		assert_eq!(
			control(&mut node, &mut context),
			0.0,
			"the delay was skipped"
		);
		context.events.clear();

		let mut level = 0.0;

		for _ in 0..5 {
			level = control(&mut node, &mut context);
		}

		assert_eq!(level, 0.0, "the delay was not respected");

		// Two dozen blocks is 32 ms: past the delay, and a fraction of the 500 ms
		// beat the attack now lasts. The free 10 ms attack would be at the top.
		for _ in 0..18 {
			level = control(&mut node, &mut context);
		}

		let expected = (24.0 * block_ms - 15.625) / 500.0;

		assert!(
			(level - expected).abs() < 0.01,
			"{level} against {expected}"
		);
		assert!(level < 0.1, "the free length was used instead: {level}");

		// A host with no tempo leaves the free length standing: no guessed 120 bpm.
		let mut node = super::note_env::NoteEnvNode::new(&params);
		let mut context = block_at(rate, None);

		context.events.push(NoteEvent::NoteOn {
			channel: 0,
			note: 60,
			velocity: 1.0,
		});

		let free = control(&mut node, &mut context);
		let expected = block_ms / 10.0;

		assert!((free - expected).abs() < 0.02, "{free} against {expected}");
	}

	/// Delay and hold are stages too: the note waits out the delay, and the hold
	/// keeps it at full before the decay starts.
	#[test]
	fn a_note_envelope_waits_out_its_delay_and_hold() {
		let rate = 48_000;
		let mut params = BTreeMap::new();

		params.insert("delay_time", 10.0);
		params.insert("attack_time", 10.0);
		params.insert("hold_time", 10.0);
		params.insert("decay_time", 1_000.0);
		params.insert("sustain_level", 0.0);
		params.insert("release_time", 1.0);
		params.insert("velocity", 0.0);

		let mut node = super::note_env::NoteEnvNode::new(&params);
		let mut context = block(rate);

		context.events.push(NoteEvent::NoteOn {
			channel: 0,
			note: 60,
			velocity: 1.0,
		});

		// The block is well inside the delay, so nothing has risen yet.
		assert_eq!(control(&mut node, &mut context), 0.0);

		// Past the delay and the attack, the hold keeps it at full.
		context.events.clear();

		let mut level = 0.0;
		for _ in 0..20 {
			level = control(&mut node, &mut context);
		}

		assert!(level > 0.98, "the hold did not sit at full: {level}");
	}

	/// The velocity knob is how much of the note's velocity reaches the contour.
	#[test]
	fn a_note_envelope_follows_the_velocity() {
		let rate = 48_000;

		let mut half = envelope(1.0, 500.0, 0.0, 1.0, 1.0);
		let mut context = block(rate);
		context.events.push(NoteEvent::NoteOn {
			channel: 0,
			note: 60,
			velocity: 0.5,
		});
		let half = control(&mut half, &mut context);
		assert!((half - 0.5).abs() < 0.01, "{half}");

		let mut full = envelope(1.0, 500.0, 0.0, 1.0, 1.0);
		let mut context = block(rate);
		context.events.push(NoteEvent::NoteOn {
			channel: 0,
			note: 60,
			velocity: 1.0,
		});
		let full = control(&mut full, &mut context);
		assert!((full - 1.0).abs() < 0.01, "{full}");

		// With the knob at zero every note reaches the same peak.
		let mut flat = envelope(1.0, 500.0, 0.0, 1.0, 0.0);
		let mut context = block(rate);
		context.events.push(NoteEvent::NoteOn {
			channel: 0,
			note: 60,
			velocity: 0.2,
		});
		let flat = control(&mut flat, &mut context);
		assert!((flat - 1.0).abs() < 0.01, "{flat}");
	}

	fn run(node: &mut SourceNode, context: &mut BlockContext, input: f32) -> f32 {
		let mut outputs = [Buffer::Control(0.0)];
		let audio = AudioBlock {
			frames: BLOCK,
			channels: [[input; BLOCK]; 2],
		};
		let inputs = [Buffer::Audio(audio)];
		node.process(context, &inputs, &mut outputs);

		match outputs[0] {
			Buffer::Control(value) => value,
			_ => panic!("a control source writes a control buffer"),
		}
	}

	#[test]
	fn a_midi_source_says_where_its_input_sits() {
		let rate = 48_000;
		let mut node = SourceNode::new(SourceKind::Midi, rate, &BTreeMap::new(), &[]);
		let mut context = block(rate);

		context.events.push(NoteEvent::NoteOn {
			channel: 0,
			note: 60,
			velocity: 0.8,
		});
		run(&mut node, &mut context, 0.0);

		assert!((node.midi_position().unwrap() - 60.0 / 127.0).abs() < 1e-6);

		let mut params = BTreeMap::new();
		params.insert("mode", 1.0);

		let mut node = SourceNode::new(SourceKind::Midi, rate, &params, &[]);
		let mut context = block(rate);

		context.events.push(NoteEvent::NoteOn {
			channel: 0,
			note: 60,
			velocity: 0.8,
		});
		run(&mut node, &mut context, 0.0);

		assert!((node.midi_position().unwrap() - 0.8).abs() < 1e-6);
	}

	#[test]
	fn a_midi_note_bend_moves_the_output() {
		let rate = 48_000;
		let points = [
			crate::graph::Point {
				time: 0.0,
				value: 0.0,
				bend: 4.0,
			},
			crate::graph::Point {
				time: 1.0,
				value: 1.0,
				bend: 0.0,
			},
		];
		let mut node = SourceNode::new(SourceKind::Midi, rate, &BTreeMap::new(), &points);
		let mut context = block(rate);

		context.events.push(NoteEvent::NoteOn {
			channel: 0,
			note: 60,
			velocity: 0.8,
		});
		let out = run(&mut node, &mut context, 0.0);

		assert!(out > 0.0 && out < 60.0 / 127.0, "{out}");
	}

	#[test]
	fn a_midi_velocity_bend_moves_the_output() {
		let rate = 48_000;
		let mut params = BTreeMap::new();
		params.insert("mode", 1.0);

		let points = [
			crate::graph::Point {
				time: 0.0,
				value: 0.0,
				bend: 4.0,
			},
			crate::graph::Point {
				time: 1.0,
				value: 1.0,
				bend: 0.0,
			},
		];
		let mut node = SourceNode::new(SourceKind::Midi, rate, &params, &[]);

		node.set_velocity_points(&points);

		let mut context = block(rate);
		context.events.push(NoteEvent::NoteOn {
			channel: 0,
			note: 60,
			velocity: 0.8,
		});
		let out = run(&mut node, &mut context, 0.0);

		assert!(out > 0.0 && out < 0.8, "{out}");
	}

	#[test]
	fn a_parameter_takes_the_value_type_its_dsp_declares() {
		assert_eq!(
			super::set_value(super::ParamKind::Int, 2.6),
			SetValue::Int(3)
		);
		assert_eq!(
			super::set_value(super::ParamKind::Bool, 0.0),
			SetValue::Bool(false)
		);
		assert_eq!(
			super::set_value(super::ParamKind::Float, 0.5),
			SetValue::Float(0.5)
		);
	}

	#[test]
	fn an_lfo_node_runs_the_same_lfo_as_a_rack_slot() {
		let rate = 48_000;
		let mut params = BTreeMap::new();
		params.insert("rate", 1.0);
		params.insert("shape", 1.0);

		let mut node = SourceNode::new(SourceKind::Lfo, rate, &params, &[]);
		let settings = node.settings.clone();

		let mut runtime = SourceRuntime::from_settings(SourceKind::Lfo, false, settings, rate, 0);
		let from_node = run(&mut node, &mut block(rate), 0.0);

		for _ in 0..BLOCK {
			runtime.advance(0.0, &infos(), rate, &[]);
		}

		assert!(
			(from_node - runtime.value()).abs() < 1e-6,
			"{from_node} vs {}",
			runtime.value()
		);
	}

	#[test]
	fn a_placed_walk_starts_where_it_is() {
		let rate = 48_000;
		let mut params = BTreeMap::new();
		params.insert("rate", 0.5);
		params.insert("smooth", 80.0);
		params.insert("free", 1.0);

		let node = SourceNode::new(SourceKind::Random, rate, &params, &[]);
		let settings = node.settings.clone();
		let mut at_eleven = infos();
		at_eleven.set_position_beats(Some(11.0));

		let value_after = |primed: usize| -> f32 {
			let mut runtime =
				SourceRuntime::from_settings(SourceKind::Random, false, settings.clone(), rate, 7);

			for _ in 0..primed {
				runtime.advance(0.0, &at_eleven, rate, &[]);
			}

			runtime.advance(0.0, &at_eleven, rate, &[]);
			runtime.value()
		};

		// A voice that begins mid-song holds what the walk holds on its first sample:
		// starting at zero and sliding up would be a fade, and looked like a jump.
		let fresh = value_after(0);
		let played = value_after(2_000);

		assert!((fresh - played).abs() < 1e-6, "{fresh} vs {played}");
	}

	#[test]
	fn a_timebase_says_which_clock_paces_the_walk() {
		let rate = 48_000;
		let mut params = BTreeMap::new();
		params.insert("rate", 0.5);
		params.insert("smooth", 0.0);
		params.insert("free", 1.0);

		let node = SourceNode::new(SourceKind::Random, rate, &params, &[]);
		let settings = node.settings.clone();

		let value = |timebase: f32, position: Option<f64>, clock: f64| -> f32 {
			let mut local = settings.clone();
			local.random_timebase = timebase as i32;

			let mut runtime =
				SourceRuntime::from_settings(SourceKind::Random, false, local, rate, 7);
			let mut infos = infos();
			infos.set_position_beats(position);
			runtime.set_clock(clock);
			runtime.advance(0.0, &infos, rate, &[]);

			runtime.value()
		};

		// Host follows the song when there is one: the position picks the walk, and the
		// clock is not consulted.
		assert!(
			(value(0.0, Some(8.0), 100.0) - value(0.0, Some(12.0), 100.0)).abs() > 1e-3,
			"auto ignored the song"
		);
		// With no position it falls to the clock.
		assert!(
			(value(0.0, None, 100.0) - value(0.0, None, 104.0)).abs() > 1e-3,
			"auto ignored the clock"
		);
		// Clock ignores a position that is there.
		assert!(
			(value(2.0, Some(8.0), 100.0) - value(2.0, Some(8.0), 104.0)).abs() > 1e-3,
			"clock followed the song"
		);
		// Song with no position is the per-note stream: the clock cannot move it.
		assert!(
			(value(1.0, None, 100.0) - value(1.0, None, 104.0)).abs() < 1e-6,
			"song used the clock"
		);

		// The card's select writes it like any other parameter.
		let mut node = SourceNode::new(SourceKind::Random, rate, &params, &[]);
		node.set_param("timebase", 2.0);
		assert_eq!(node.settings.random_timebase, 2);
	}

	#[test]
	fn a_free_random_without_a_transport_is_paced_by_the_clock() {
		let rate = 48_000;
		let mut params = BTreeMap::new();
		params.insert("rate", 0.5);
		params.insert("smooth", 0.0);
		params.insert("free", 1.0);

		let node = SourceNode::new(SourceKind::Random, rate, &params, &[]);
		let settings = node.settings.clone();
		let dry = infos();

		let mut fresh =
			SourceRuntime::from_settings(SourceKind::Random, false, settings.clone(), rate, 7);
		let mut played =
			SourceRuntime::from_settings(SourceKind::Random, false, settings.clone(), rate, 7);
		let mut later = SourceRuntime::from_settings(SourceKind::Random, false, settings, rate, 7);

		for _ in 0..2_000 {
			played.advance(0.0, &dry, rate, &[]);
		}

		// The same wall-clock second for both, whatever the machine's uptime is: they
		// must agree, which is a note joining a walk rather than starting one.
		fresh.set_clock(1_000.25);
		played.set_clock(1_000.25);
		// One hold later, the walk has stepped somewhere else.
		later.set_clock(1_004.25);

		fresh.advance(0.0, &dry, rate, &[]);
		played.advance(0.0, &dry, rate, &[]);
		later.advance(0.0, &dry, rate, &[]);

		assert!(
			(fresh.value() - played.value()).abs() < 1e-6,
			"{} vs {}",
			fresh.value(),
			played.value()
		);
		assert!(
			(fresh.value() - later.value()).abs() > 1e-3,
			"the clock did not move the walk: {} vs {}",
			fresh.value(),
			later.value()
		);
	}

	#[test]
	fn a_reseed_starts_somewhere_else() {
		let rate = 48_000;
		let mut params = BTreeMap::new();
		params.insert("rate", 0.5);
		params.insert("smooth", 0.0);

		let node = SourceNode::new(SourceKind::Random, rate, &params, &[]);
		let mut settings = node.settings.clone();
		let dry = infos();

		let mut start = |seed: f32| -> f32 {
			let mut runtime =
				SourceRuntime::from_settings(SourceKind::Random, false, settings.clone(), rate, 7);
			settings.random_seed = seed;
			runtime.update_settings(SourceKind::Random, false, settings.clone(), rate);
			runtime.advance(0.0, &dry, rate, &[]);

			runtime.value()
		};

		let first = start(1.0);
		let second = start(2.0);

		// Two numbers a button could write must start in different places: reading the
		// high bits of the number alone put them all on the same value.
		assert!((first - second).abs() > 1e-2, "{first} vs {second}");
	}

	#[test]
	fn a_seed_names_the_walk() {
		let rate = 48_000;
		let mut params = BTreeMap::new();
		params.insert("rate", 0.5);
		params.insert("smooth", 0.0);
		params.insert("free", 1.0);

		let node = SourceNode::new(SourceKind::Random, rate, &params, &[]);
		let mut settings = node.settings.clone();
		let mut at_eight = infos();
		at_eight.set_position_beats(Some(8.0));

		let mut placed = |seed: f32| -> f32 {
			settings.random_seed = seed;

			let mut runtime =
				SourceRuntime::from_settings(SourceKind::Random, false, settings.clone(), rate, 7);
			runtime.advance(0.0, &at_eight, rate, &[]);

			runtime.value()
		};

		let twice = (placed(7.0), placed(7.0));
		let other = placed(9.0);

		// The number names the walk: the same one is the same value at the same beat,
		// another one is somewhere else.
		assert!((twice.0 - twice.1).abs() < 1e-6, "{:?}", twice);
		assert!((twice.0 - other).abs() > 1e-3, "{} vs {}", twice.0, other);
	}

	#[test]
	fn a_written_seed_starts_the_walk_over_at_once() {
		let rate = 48_000;
		let mut params = BTreeMap::new();
		params.insert("rate", 0.5);
		params.insert("smooth", 0.0);

		let node = SourceNode::new(SourceKind::Random, rate, &params, &[]);
		let mut settings = node.settings.clone();
		let mut runtime =
			SourceRuntime::from_settings(SourceKind::Random, false, settings.clone(), rate, 7);
		let dry = infos();

		for _ in 0..500 {
			runtime.advance(0.0, &dry, rate, &[]);
		}

		let before = runtime.value();

		// A written number is a new walk on the next sample, not a hold later: the
		// button that writes it is meant to be heard when it is pressed.
		settings.random_seed = 4095.0;
		runtime.update_settings(SourceKind::Random, false, settings.clone(), rate);

		for _ in 0..500 {
			runtime.advance(0.0, &dry, rate, &[]);
		}

		assert!((runtime.value() - before).abs() > 1e-3, "nothing reseeded");
	}

	#[test]
	fn a_free_random_is_placed_by_the_song() {
		let rate = 48_000;
		let mut params = BTreeMap::new();
		params.insert("rate", 0.5);
		params.insert("smooth", 0.0);
		params.insert("free", 1.0);

		let node = SourceNode::new(SourceKind::Random, rate, &params, &[]);
		let settings = node.settings.clone();

		let mut at_eight = infos();
		at_eight.set_position_beats(Some(8.0));

		// One runtime that has played up to here and one that has just been built:
		// at the same beat they hold the same value, which is what a note joining a
		// walk in progress looks like.
		let mut fresh =
			SourceRuntime::from_settings(SourceKind::Random, false, settings.clone(), rate, 7);
		let mut played = SourceRuntime::from_settings(SourceKind::Random, false, settings, rate, 7);

		for _ in 0..2_000 {
			played.advance(0.0, &infos(), rate, &[]);
		}

		fresh.advance(0.0, &at_eight, rate, &[]);
		played.advance(0.0, &at_eight, rate, &[]);

		assert!(
			(fresh.value() - played.value()).abs() < 1e-6,
			"{} vs {}",
			fresh.value(),
			played.value()
		);
	}

	#[test]
	fn a_bipolar_input_is_folded_into_the_curve() {
		let rate = 48_000;
		let build = || super::super::source::MapNode {
			points: vec![
				crate::graph::Point {
					time: 0.0,
					value: 0.0,
					bend: 0.0,
				},
				crate::graph::Point {
					time: 1.0,
					value: 1.0,
					bend: 0.0,
				},
			],
			input: 0.0,
			bipolar: false,
		};
		let run = |node: &mut super::super::source::MapNode, value: f32| -> f32 {
			let mut context = block(rate);
			let inputs = [Buffer::Control(value)];
			let mut outputs = [Buffer::Control(0.0)];

			node.process(&mut context, &inputs, &mut outputs);

			match outputs[0] {
				Buffer::Control(out) => out,
				_ => panic!("a map writes a control"),
			}
		};

		// Inside 0..1 the curve is read as it is; a source that swings around zero
		// is folded first so its negative half is not clipped away.
		let mut flat = build();
		assert!((run(&mut flat, 0.25) - 0.25).abs() < 1e-6);

		let mut folded = build();
		folded.set_bipolar_input(true);
		assert!(
			(run(&mut folded, 0.0) - 0.5).abs() < 1e-6,
			"zero lands mid curve"
		);
		assert!((run(&mut folded, -1.0) - 0.0).abs() < 1e-6);
	}

	#[test]
	fn a_map_says_which_input_it_is_reading() {
		let rate = 48_000;
		let mut node = super::super::source::MapNode {
			points: vec![
				crate::graph::Point {
					time: 0.0,
					value: 0.0,
					bend: 0.0,
				},
				crate::graph::Point {
					time: 1.0,
					value: 1.0,
					bend: 0.0,
				},
			],
			input: 0.0,
			bipolar: false,
		};
		let mut context = block(rate);
		let inputs = [Buffer::Control(0.25)];
		let mut outputs = [Buffer::Control(0.0)];

		node.process(&mut context, &inputs, &mut outputs);

		// The card draws a mark at (input, output): the node has to say both.
		assert_eq!(node.map_input(), Some(0.25));
		assert!(
			matches!(outputs[0], Buffer::Control(value) if (value - 0.25).abs() < 1e-6),
			"the curve is the identity here"
		);
	}

	#[test]
	fn a_free_random_asks_to_outlive_the_note() {
		let rate = 48_000;
		let mut params = BTreeMap::new();
		params.insert("rate", 4.0);

		let mut node = SourceNode::new(SourceKind::Random, rate, &params, &[]);
		assert!(
			!node.keeps_its_state_through_a_note(),
			"a random restarts with the note unless it is asked not to"
		);

		node.set_param("free", 1.0);
		assert!(node.keeps_its_state_through_a_note());

		// The switch belongs to the random: an LFO has no stream to keep between
		// notes, and saying it did would freeze the retrigger of every voice.
		let mut lfo = SourceNode::new(SourceKind::Lfo, rate, &params, &[]);
		lfo.set_param("free", 1.0);
		assert!(!lfo.keeps_its_state_through_a_note());
	}

	#[test]
	fn a_random_node_runs_the_same_stream_as_a_rack_slot() {
		let rate = 48_000;
		let mut params = BTreeMap::new();
		params.insert("rate", 4.0);
		params.insert("smooth", 20.0);

		let mut node = SourceNode::new(SourceKind::Random, rate, &params, &[]);
		let settings = node.settings.clone();

		let mut runtime =
			SourceRuntime::from_settings(SourceKind::Random, false, settings, rate, 0);
		let from_node = run(&mut node, &mut block(rate), 0.0);

		for _ in 0..BLOCK {
			runtime.advance(0.0, &infos(), rate, &[]);
		}

		assert!(
			(from_node - runtime.value()).abs() < 1e-6,
			"{from_node} vs {}",
			runtime.value()
		);
	}

	#[test]
	fn an_envelope_node_follows_the_same_follower_as_a_rack_slot() {
		let rate = 48_000;
		let mut params = BTreeMap::new();
		params.insert("attack", 10.0);
		params.insert("release", 100.0);

		let mut node = SourceNode::new(SourceKind::Envelope, rate, &params, &[]);
		let settings = node.settings.clone();

		let mut runtime =
			SourceRuntime::from_settings(SourceKind::Envelope, false, settings, rate, 0);
		let from_node = run(&mut node, &mut block(rate), 1.0);

		for _ in 0..BLOCK {
			runtime.advance(1.0, &infos(), rate, &[]);
		}

		assert!(
			(from_node - runtime.value()).abs() < 1e-6,
			"{from_node} vs {}",
			runtime.value()
		);
	}
}

#[cfg(test)]
mod meter_tests {
	use super::*;

	fn block(rate: usize) -> BlockContext {
		BlockContext {
			frames: BLOCK,
			rate,
			block: 0,
			events: Vec::new(),
			context: Box::new(()),
		}
	}

	/// The OTT's card draws the bands its effect measures, so the node has to be
	/// built over the same handle the page route reads. A meter made inside the
	/// build is a picture nothing could ever see, which is what the card showed.
	#[test]
	fn an_ott_node_publishes_the_bands_its_card_draws() {
		let rate = 48_000;
		let slots = crate::Slots::default();
		let mut node =
			make_with("mod:ott", 5, rate, &BTreeMap::new(), &[], &[], &slots).expect("an ott node");
		let mut context = block(rate);
		let audio = AudioBlock {
			frames: BLOCK,
			channels: [[0.5; BLOCK]; 2],
		};

		for _ in 0..4 {
			let inputs = [Buffer::Audio(audio)];
			let mut outputs = [Buffer::Audio(AudioBlock::silent(BLOCK))];

			node.process(&mut context, &inputs, &mut outputs);
		}

		let Some(crate::BandMeter::Ott(meters)) = slots.bands(5) else {
			panic!("the ott node published no meter for its card");
		};
		let bands = meters.get();

		assert!(
			bands.iter().any(|band| *band != 0.0),
			"the meter never left zero: {bands:?}"
		);
	}
}
