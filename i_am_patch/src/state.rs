//! What a patch plays, as opposed to what it connects.
//!
//! The text form carries the graph and the small states a page owns -- a script, a
//! drawing, a curve, a history. A table, a sample or an impulse response is a
//! payload: it travels here, in one serialized blob the host saves beside the text,
//! so a project keeps its sound without turning the readable patch into a wall of
//! numbers. Every node's payload is keyed by its id, so a load puts each one back
//! where the graph expects it.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::Slots;
use i_am_dsp::prelude::{ImportedTable, ImportedWave, SampleData, WaveBank};
use i_am_effects::{IrData, IrFades};

/// Everything the slots of one patch hold.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SlotState {
	/// The wavetable a Shape node plays.
	#[serde(default)]
	pub waves: BTreeMap<u32, ImportedWave>,
	/// The fitted table a Fitted node plays.
	#[serde(default)]
	pub fitted: BTreeMap<u32, ImportedTable>,
	/// The sample a Sampler node plays, with its slices.
	#[serde(default)]
	pub samples: BTreeMap<u32, SampleState>,
	/// The response a Convolver node convolves with, and the fades it plays with.
	#[serde(default)]
	pub irs: BTreeMap<u32, IrState>,
	/// The click and the six one-shots a Drummer node plays.
	#[serde(default)]
	pub drummers: BTreeMap<u32, DrummerState>,
}

/// One sampler's sample and the points it is sliced at.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SampleState {
	/// The sample itself, once something was imported.
	#[serde(default)]
	pub sample: Option<SampleData>,
	/// Where each slice starts, as a fraction of the sample.
	#[serde(default)]
	pub slices: Vec<f32>,
}

/// One convolver's response and the fades it is played with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IrState {
	/// The response the slot holds.
	pub ir: IrData,
	/// Its fade in and out, as fractions of its length.
	pub fades: IrFades,
}

/// One drummer's click and its six one-shots.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DrummerState {
	/// The click sample, when one was imported.
	#[serde(default)]
	pub click: Option<SampleData>,
	/// The one-shots, in the order the page lists them.
	#[serde(default)]
	pub shots: [Option<SampleData>; 6],
}

/// A cheap identity for what the slots hold.
///
/// A host that saves a project does not ask whether anything changed, and a payload
/// can be tens of megabytes: encoding it again to learn it is the same costs more than
/// everything else a save does. The stamp is made of pointers, versions and
/// generations — no copy — so the caller can keep the last blob.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SlotStamp(Vec<u64>);

impl Slots {
	/// What the slots hold, as something that fits in a comparison.
	pub fn stamp(&self) -> SlotStamp {
		let mut stamp = Vec::new();

		for (node, slot) in self.waves.lock().expect("the wave slots").iter() {
			if let Some(bank) = &slot.lock().expect("one wave slot").bank {
				stamp.push(*node as u64);
				stamp.push(Arc::as_ptr(bank) as usize as u64);
			}
		}

		for (node, slot) in self.fitted.lock().expect("the fitted slots").iter() {
			if slot.current().is_some() {
				stamp.push(*node as u64);
				stamp.push(slot.version());
			}
		}

		for (node, slot) in self.samples.lock().expect("the sample slots").iter() {
			let slot = slot.lock().expect("one sample slot");

			if let Some(sample) = &slot.sample {
				stamp.push(*node as u64);
				stamp.push(Arc::as_ptr(sample) as usize as u64);
			}

			for slice in &slot.slices {
				stamp.push(slice.to_bits() as u64);
			}
		}

		for (node, slot) in self.irs.lock().expect("the ir slots").iter() {
			if let Some(ir) = slot.load() {
				stamp.push(*node as u64);
				stamp.push(ir.fingerprint);
				stamp.push(slot.fade_generation());
			}
		}

		for (node, handle) in self.drummers.lock().expect("the drummers").iter() {
			if handle.kit_generation() > 0 {
				stamp.push(*node as u64);
				stamp.push(handle.kit_generation());
			}
		}

		SlotStamp(stamp)
	}

	/// Forgets everything the slots hold, payloads and page state alike.
	///
	/// A graph that comes from text carries its own: a table, a sample or an
	/// impulse response is stored per node id, so without this the node 3 of the
	/// next patch inherits the wavetable of the last one -- and a drawing, a
	/// spectrum or a script the new text does not name would still answer for that
	/// id.
	///
	/// The map is emptied rather than each slot reset: slots are handed out as
	/// `Arc`s, so a handle someone still holds keeps what it holds. That is the
	/// intent -- the caller bumps the generation right after, and the rebuilt graph
	/// asks for its slots again, getting fresh ones.
	pub fn clear(&self) {
		self.clear_payloads();
		self.canvases.lock().expect("the canvases").clear();
		self.spectra.lock().expect("the spectra").clear();
		self.filter_tables
			.lock()
			.expect("the filter tables")
			.clear();
		self.histories.lock().expect("the histories").clear();
		self.scripts.lock().expect("the scripts").clear();
		self.effect_scripts
			.lock()
			.expect("the effect scripts")
			.clear();
		self.spectral.lock().expect("the spectral dynamics").clear();
	}

	/// Forgets only what the saved blob carries: the tables, samples and responses.
	///
	/// A host restores `patch` and `patch_slots` in whichever order it likes, and
	/// the drawing, the spectrum, the history and the scripts ride in the text. A
	/// restore that emptied those would leave a canvas node with the factory circle
	/// whenever the blob arrived second -- which is the order the host saved them in.
	pub fn clear_payloads(&self) {
		self.fitted.lock().expect("the fitted slots").clear();
		self.samples.lock().expect("the sample slots").clear();
		self.waves.lock().expect("the wave slots").clear();
		self.irs.lock().expect("the ir slots").clear();
		self.drummers.lock().expect("the drummers").clear();
		// Meters are runtime state, not payloads, but they are keyed by node too:
		// a fresh card on an old id would draw the last patch's band levels.
		self.bands.lock().expect("the band meters").clear();
	}

	/// Everything the slots hold now, for the blob a host saves.
	pub fn capture(&self) -> SlotState {
		let mut state = SlotState::default();

		for (node, slot) in self.waves.lock().expect("the wave slots").iter() {
			if let Some(bank) = &slot.lock().expect("one wave slot").bank {
				state.waves.insert(*node, bank.imported());
			}
		}

		for (node, slot) in self.fitted.lock().expect("the fitted slots").iter() {
			if let Some(table) = slot.current() {
				state.fitted.insert(*node, (*table).clone());
			}
		}

		for (node, slot) in self.samples.lock().expect("the sample slots").iter() {
			let slot = slot.lock().expect("one sample slot");

			if slot.sample.is_some() || !slot.slices.is_empty() {
				state.samples.insert(
					*node,
					SampleState {
						sample: slot.sample.as_ref().map(|sample| (**sample).clone()),
						slices: slot.slices.clone(),
					},
				);
			}
		}

		for (node, slot) in self.irs.lock().expect("the ir slots").iter() {
			if let Some(ir) = slot.load() {
				state.irs.insert(
					*node,
					IrState {
						ir: (*ir).clone(),
						fades: slot.fades(),
					},
				);
			}
		}

		for (node, handle) in self.drummers.lock().expect("the drummers").iter() {
			let click = handle.click_sample();
			let shots = handle.one_shots();

			if click.is_some() || shots.iter().any(Option::is_some) {
				state.drummers.insert(*node, DrummerState { click, shots });
			}
		}

		state
	}

	/// Puts a saved blob back, before the graph is rebuilt around it.
	pub fn restore(&self, state: &SlotState) {
		for (node, wave) in &state.waves {
			let name = (!wave.name.is_empty()).then(|| wave.name.clone());
			let bank = WaveBank::new(name, wave.frames.clone());

			self.waves(*node).lock().expect("one wave slot").bank = Some(bank);
		}

		for (node, table) in &state.fitted {
			self.fitted(*node).set(table.clone());
		}

		for (node, sample) in &state.samples {
			let slot = self.sample(*node);
			let mut slot = slot.lock().expect("one sample slot");

			slot.sample = sample.sample.clone().map(Arc::new);
			slot.slices = sample.slices.clone();
		}

		for (node, ir) in &state.irs {
			let slot = self.ir(*node);

			slot.set(Arc::new(ir.ir.clone()));
			slot.set_fades(ir.fades);
		}

		for (node, kit) in &state.drummers {
			self.drummer(*node)
				.restore_kit(kit.click.clone(), kit.shots.clone());
		}
	}
}
