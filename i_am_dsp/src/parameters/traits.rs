//! The Parameters trait and its implementations.

use super::*;

use std::{
	ops::Index,
	sync::{
		Arc,
		atomic::{AtomicU64, Ordering},
	},
};

use bimap::BiMap;
use ciborium::{from_reader, into_writer};
use rustfft::num_complex::Complex;

use crate::{Effect, Generator};

/// One parameter a wrapper ramps between blocks, with how long the ramp takes.
///
/// The wrapper owns the ramp; the DSP reads a plain number out of the same atomic
/// either way, so naming a parameter here changes nothing above it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Smoothed {
	/// The identifier of the parameter, as [`Parameters`] declares it.
	pub identifier: &'static str,
	/// How long a jump to a new value takes, in milliseconds.
	///
	/// A block is one step of this ramp, so the time is rounded to whole blocks: at
	/// 48 kHz and 64 frames per block, 20 ms is fifteen steps. Zero (or a negative
	/// number) means no smoothing for this parameter.
	pub time_ms: f32,
}

impl Smoothed {
	/// A smoothed parameter with its ramp time, in milliseconds.
	pub const fn new(identifier: &'static str, time_ms: f32) -> Self {
		Self {
			identifier,
			time_ms,
		}
	}
}

/// How long a parameter that declared a knob or a slider is ramped, unless it
/// says otherwise with `#[smooth(ms = ..)]`.
///
/// Five milliseconds is short enough to arrive with the end of a drag, and long
/// enough to spread a block-rate automation step over the whole block instead of
/// one sample of it.
pub const DEFAULT_SMOOTH_MS: f32 = 5.0;

/// A helper trait for report parameters change to hosts.
pub trait Parameters {
	/// Returns a list of parameters with their current values.
	fn get_parameters(&self) -> Vec<Parameter>;

	/// How many parameters [`Self::get_parameters`] would return.
	///
	/// A caller about to collect the list reserves with this, so the default
	/// answers by building the list once; an implementation that knows the answer
	/// says it without one.
	fn param_count(&self) -> usize {
		self.get_parameters().len()
	}
	/// Sets the value of a parameter, will return false if identifier is not found.
	///
	/// Host should call this method to update the value and make sure the value is within the valid range.
	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool;

	/// The parameters a wrapper should ramp between blocks, with their ramp times.
	///
	/// A VST3 host behind `clap-wrapper` reports automation once per block: the shim
	/// keeps the block's last point and drops the rest, so a ramp drawn in the host's
	/// automation lane arrives as a staircase, and a step in a gain or a cutoff is
	/// audible as a click. Walking the value over the ramp time removes the step.
	///
	/// The cost is that the parameter arrives a moment late, which is why this is a
	/// list rather than "everything": a waveform choice must not lag behind the click
	/// that made it. The derive builds the list from `#[smooth(ms = ..)]`, gives a
	/// `widget = knob` or `widget = slider` field [`DEFAULT_SMOOTH_MS`], and leaves
	/// every other parameter out unless it asks.
	fn smoothed(&self) -> &'static [Smoothed] {
		&[]
	}

	/// Sets the value of a parameter by index, will return false if index is out of range.
	///
	/// The `index` is the position in the flattened parameter list returned by
	/// [`Self::get_parameters`]. In derive-based implementations `#[sub_param]` fields
	/// contribute one entry per sub-parameter, so indices are *not* the same as the
	/// struct's field ordinals.
	fn set_parameter_by_index(&mut self, index: usize, value: SetValue) -> bool {
		if index >= self.param_count() {
			return false;
		}

		let params = self.get_parameters();
		let Some(param) = params.get(index) else {
			return false;
		};

		self.set_parameter(&param.identifier, value)
	}

	/// The identifiers whose host-facing id is pinned, as `(identifier, id)` pairs.
	///
	/// A host keys the automation and modulation it stores on a parameter's id, and CLAP
	/// requires an id to never move between releases. [`ParamMap`] derives ids from the
	/// identifiers by default, which covers most cases; this is the escape hatch for the ones
	/// it does not:
	///
	/// - a plugin that already shipped ids before they were derived from identifiers pins them
	///   here, or reproduces them wholesale with [`StableIdScheme::Position`];
	/// - a parameter whose id must survive its field being renamed pins the id so the name can
	///   change freely.
	///
	/// The derive generates this from `#[id(stable = N)]`; a hand-written implementation
	/// returns [`Vec::new`] (the default) and lets the scheme decide.
	fn stable_id_overrides(&self) -> Vec<(String, u32)> {
		Vec::new()
	}
}

impl Parameters for Complex<f32> {
	fn get_parameters(&self) -> Vec<Parameter> {
		vec![
			Parameter::new(
				"re",
				Value::Float {
					value: self.re,
					range: -10000.0..=10000.0,
					logarithmic: false,
				},
			),
			Parameter::new(
				"im",
				Value::Float {
					value: self.im,
					range: -10000.0..=10000.0,
					logarithmic: false,
				},
			),
		]
	}

	fn param_count(&self) -> usize {
		2
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		match identifier {
			"re" => {
				if let SetValue::Float(v) = value {
					self.re = v;
					true
				} else {
					false
				}
			}
			"im" => {
				if let SetValue::Float(v) = value {
					self.im = v;
					true
				} else {
					false
				}
			}
			_ => false,
		}
	}
}

impl<T: Parameters> Parameters for Vec<T> {
	fn param_count(&self) -> usize {
		self.iter().map(Parameters::param_count).sum()
	}

	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		let mut parts = identifier.split(".").collect::<Vec<&str>>();
		let index = parts.remove(0).parse::<usize>().expect("Invalid index");
		let rest_identifier = parts.join(".");
		if index >= self.len() {
			return false;
		}
		self[index].set_parameter(&rest_identifier, value)
	}
}

impl Parameters for Vec<Box<dyn Parameters>> {
	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		let mut parts = identifier.split(".").collect::<Vec<&str>>();
		let index = parts.remove(0).parse::<usize>().expect("Invalid index");
		let rest_identifier = parts.join(".");
		if index >= self.len() {
			return false;
		}
		self[index].set_parameter(&rest_identifier, value)
	}

	fn stable_id_overrides(&self) -> Vec<(String, u32)> {
		// The identifiers of the elements are prefixed with their position, so pinned ids
		// have to be prefixed the same way to keep matching them.
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for (identifier, id) in p.stable_id_overrides() {
				result.push((format!("{i}.{identifier}"), id));
			}
		}
		result
	}
}

impl Parameters for () {
	fn get_parameters(&self) -> Vec<Parameter> {
		Vec::new()
	}

	fn set_parameter(&mut self, _identifier: &str, _value: SetValue) -> bool {
		false
	}
}

impl<T: Parameters> Parameters for &mut [T] {
	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		let mut parts = identifier.split(".").collect::<Vec<&str>>();
		let index = parts.remove(0).parse::<usize>().expect("Invalid index");
		let rest_identifier = parts.join(".");
		if index >= self.len() {
			return false;
		}
		self[index].set_parameter(&rest_identifier, value)
	}
}

impl<T: Parameters> Parameters for [T] {
	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		let mut parts = identifier.split(".").collect::<Vec<&str>>();
		let index = parts.remove(0).parse::<usize>().expect("Invalid index");
		let rest_identifier = parts.join(".");
		if index >= self.len() {
			return false;
		}
		self[index].set_parameter(&rest_identifier, value)
	}
}

impl<T: Parameters> Parameters for &[T] {
	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, _: &str, _: SetValue) -> bool {
		false
	}
}

impl Parameters for f32 {
	fn get_parameters(&self) -> Vec<Parameter> {
		vec![Parameter::new(
			"data",
			Value::Float {
				value: *self,
				range: -10000.0..=10000.0,
				logarithmic: false,
			},
		)]
	}

	fn set_parameter(&mut self, _: &str, value: SetValue) -> bool {
		if let SetValue::Float(v) = value {
			*self = v;
			return true;
		}
		false
	}
}

impl Parameters for String {
	fn get_parameters(&self) -> Vec<Parameter> {
		vec![Parameter::new(
			"data",
			Value::Serialized(self.as_bytes().into()),
		)]
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		if identifier == "data"
			&& let SetValue::Serialized(data) = value
		{
			*self = String::from_utf8_lossy(&data).to_string();
			return true;
		}
		false
	}
}

impl<T: Parameters, const N: usize> Parameters for [T; N] {
	fn param_count(&self) -> usize {
		self.iter().map(Parameters::param_count).sum()
	}

	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		let mut parts = identifier.split(".").collect::<Vec<&str>>();
		let index = parts.remove(0).parse::<usize>().expect("Invalid index");
		let rest_identifier = parts.join(".");
		if index >= N {
			return false;
		}
		self[index].set_parameter(&rest_identifier, value)
	}
}

impl<T: Parameters> Parameters for Option<T> {
	fn param_count(&self) -> usize {
		self.as_ref().map_or(0, Parameters::param_count)
	}

	fn get_parameters(&self) -> Vec<Parameter> {
		if let Some(p) = self {
			p.get_parameters()
		} else {
			Vec::new()
		}
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		if let SetValue::Nothing = value {
			*self = None;
		} else if let Some(p) = self {
			return p.set_parameter(identifier, value);
		}

		false
	}
}

/// A helper function
///
/// It can be used to convert any type implementing the `Serialize` trait to a binary format.
/// We will use cbor as the binary format.
///
/// # Panics
///
/// This function will panic if the value cannot be serialized.
pub fn to_binary<T: serde::Serialize>(
	value: &T,
) -> Result<Vec<u8>, ciborium::ser::Error<std::io::Error>> {
	let mut output = vec![];
	into_writer(value, &mut output)?;
	Ok(output)
}

/// A helper function
///
/// It can be used to convert a binary format to any type implementing the `Deserialize` trait.
/// We will use cbor as the binary format.
///
/// # Panics
///
/// This function will panic if the data cannot be deserialized.
pub fn from_binary<T: serde::de::DeserializeOwned>(
	data: impl AsRef<[u8]>,
) -> Result<T, ciborium::de::Error<std::io::Error>> {
	from_reader(data.as_ref())
}

/// A simple wrapper around a sturct makes it possible to have a sturct with multiple parameter setters.
///
/// Though you need set params manually, it can be useful when you want to parameterize a complex struct.
pub struct Paramed<T: Parameters> {
	/// The struct that we want to parameterize.
	pub value: T,
	params: ParamMap,
	/// How the host-facing ids of the parameters are assigned.
	scheme: StableIdScheme,
	/// The value last handed to the effect, so a host write is noticed even
	/// when it does not raise the changed flag.
	applied: Vec<Option<SetValue>>,
	/// The write count the last scan saw.
	///
	/// The wrapper hands a product one sample at a time, and a scan per sample costs
	/// a load and a compare per parameter. A map nobody wrote since the last scan
	/// cannot hold anything new, so this is what makes the scan cheap between writes.
	synced: u64,
}

impl<T: Parameters> Parameters for Paramed<T> {
	fn get_parameters(&self) -> Vec<Parameter> {
		self.value.get_parameters()
	}

	fn param_count(&self) -> usize {
		self.value.param_count()
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		self.value.set_parameter(identifier, value)
	}

	fn stable_id_overrides(&self) -> Vec<(String, u32)> {
		self.value.stable_id_overrides()
	}

	fn smoothed(&self) -> &'static [Smoothed] {
		self.value.smoothed()
	}
}

impl<const CHANNELS: usize, T: Generator<CHANNELS>> Generator<CHANNELS> for Paramed<T> {
	fn generate(
		&mut self,
		process_context: &mut Box<dyn crate::ProcessContext>,
	) -> [f32; CHANNELS] {
		self.sync_params_if(process_context.sample_offset() == 0);
		self.value.generate(process_context)
	}

	fn is_idle(&self) -> bool {
		self.value.is_idle()
	}

	fn glide_from(&mut self, channel: u8, note: usize) {
		self.value.glide_from(channel, note);
	}

	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		self.value.name()
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		self.value.demo_ui(ui, id_prefix)
	}
}

impl<const CHANNELS: usize, T: Effect<CHANNELS>> Effect<CHANNELS> for Paramed<T> {
	fn delay(&self) -> usize {
		self.value.delay()
	}

	fn process(
		&mut self,
		samples: &mut [f32; CHANNELS],
		other: &[&[f32; CHANNELS]],
		process_context: &mut Box<dyn crate::ProcessContext>,
	) {
		self.sync_params_if(process_context.sample_offset() == 0);
		self.value.process(samples, other, process_context)
	}

	fn is_idle(&self, input_is_silent: bool) -> bool {
		self.value.is_idle(input_is_silent)
	}

	fn glide_from(&mut self, channel: u8, note: usize) {
		self.value.glide_from(channel, note);
	}

	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		self.value.name()
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		self.value.demo_ui(ui, id_prefix)
	}
}

impl<T: Parameters> Paramed<T> {
	/// Create a new parameterized object.
	///
	/// Host-facing ids are derived from the parameter identifiers; see
	/// [`Self::new_with_scheme`] to reproduce the ids an older build handed out.
	pub fn new(to_parameterize: T) -> Self {
		Self::new_with_scheme(to_parameterize, StableIdScheme::default())
	}

	/// Create a new parameterized object with an explicit [`StableIdScheme`].
	///
	/// A plugin that shipped index-based ids before ids were derived from identifiers picks
	/// [`StableIdScheme::Position`] here, so the projects its users already saved keep
	/// addressing the same parameters.
	pub fn new_with_scheme(to_parameterize: T, scheme: StableIdScheme) -> Self {
		let mut empty_self = Self {
			value: to_parameterize,
			params: ParamMap::new(),
			scheme,
			applied: Vec::new(),
			// A map that has never been read: the first sync has to look.
			synced: u64::MAX,
		};
		empty_self.update_map();
		empty_self
	}

	/// The scheme used to assign host-facing ids.
	pub fn stable_id_scheme(&self) -> StableIdScheme {
		self.scheme
	}

	/// Create a new parameterized object with additional parameters.
	pub fn new_with_additional(
		to_parameterize: T,
		additional_params: impl IntoIterator<Item = (String, Arc<AtomicValue>)>,
	) -> Self {
		let mut empty_self = Self {
			value: to_parameterize,
			params: ParamMap::new(),
			scheme: StableIdScheme::default(),
			applied: Vec::new(),
			// A map that has never been read: the first sync has to look.
			synced: u64::MAX,
		};
		empty_self.update_map_with_additional(additional_params);
		empty_self
	}

	/// Synchronize the parameters with the host.
	pub fn sync_params(&mut self) {
		// Only the values that moved may run through `set_parameter`. The changed
		// flag cannot be the test: it reports the interface to the host, and a value
		// the host itself wrote leaves it clear, so the effect remembers what it
		// applied last instead.
		if self.applied.len() != self.params.values.len() {
			self.applied = vec![None; self.params.values.len()];
		}

		for (id, param) in self.params.values.iter().enumerate() {
			let value = param.load(Ordering::SeqCst);

			if self.applied[id].as_ref() == Some(&value) {
				continue;
			}

			if let Some(identifier) = self.params.query_param_id(id) {
				self.value.set_parameter(identifier, value.clone());
			}

			self.applied[id] = Some(value);
		}

		self.synced = self.params.writes();
	}

	/// Synchronizes, unless the caller knows nothing has moved.
	///
	/// The wrapper hands the DSP one sample at a time, and the map only changes when
	/// something writes it, so a scan per sample is a scan of values nobody touched.
	/// `block_start` is the caller saying it is at the top of a block: a full scan
	/// there is what keeps a write nobody announced -- an editor's knob, a preset --
	/// from being missed for longer than one block.
	pub(crate) fn sync_params_if(&mut self, block_start: bool) {
		let writes = self.params.writes();

		if !block_start && writes == self.synced {
			return;
		}

		self.sync_params();
		// The count read before the scan, so a write that landed during it is seen
		// on the next sample instead of being taken for already applied.
		self.synced = writes;
	}

	/// Get the parameter map.
	///
	/// This function will return a [`ParamMap`] object, which can be used to query and set parameter values.
	pub fn param_map(&self) -> ParamMap {
		self.params.clone()
	}

	/// Update the parameter map.
	///
	/// Useful for those structs that have unfixed number of parameters.
	///
	/// Note: this function will **not** affect the previous [`ParamMap`] got from [`Self::param_map`].
	pub fn update_map(&mut self) {
		let entries = self.value.get_parameters().into_iter().map(|param| {
			(
				param.identifier,
				param.meta,
				Arc::new(param.value.to_atomic_value()),
			)
		});

		let overrides = self.value.stable_id_overrides();
		self.params = ParamMap::build(entries, self.scheme, &overrides);
		self.applied.clear();
		// A rebuilt map has to be read once whatever the count says.
		self.synced = u64::MAX;
	}

	/// Update the parameter map and add additional parameters.
	///
	/// Useful for those structs that have unfixed number of parameters.
	///
	/// Note: this function will **not** affect the previous [`ParamMap`] got from [`Self::param_map`].
	pub fn update_map_with_additional(
		&mut self,
		additional_params: impl IntoIterator<Item = (String, Arc<AtomicValue>)>,
	) {
		let mut entries = self
			.value
			.get_parameters()
			.into_iter()
			.map(|param| {
				(
					param.identifier,
					param.meta,
					Arc::new(param.value.to_atomic_value()),
				)
			})
			.collect::<Vec<_>>();

		// Parameters the caller adds by hand carry no metadata; a host falls back to its own
		// defaults for them.
		entries.extend(
			additional_params
				.into_iter()
				.map(|(identifier, value)| (identifier, ParameterMeta::default(), value)),
		);

		let overrides = self.value.stable_id_overrides();
		self.params = ParamMap::build(entries, self.scheme, &overrides);
		self.applied.clear();
		// A rebuilt map has to be read once whatever the count says.
		self.synced = u64::MAX;
	}
}

/// The offset basis of the 32-bit FNV-1a hash.
const FNV_OFFSET_BASIS: u32 = 0x811c_9dc5;
/// The prime of the 32-bit FNV-1a hash.
const FNV_PRIME: u32 = 0x0100_0193;

/// Avalanches a hash, so that two identifiers differing in one character do not end up
/// with ids differing in a few bits.
fn finalize_hash(mut hash: u32) -> u32 {
	hash ^= hash >> 16;
	hash = hash.wrapping_mul(0x85eb_ca6b);
	hash ^= hash >> 13;
	hash = hash.wrapping_mul(0xc2b2_ae35);
	hash ^= hash >> 16;
	hash
}

/// Hashes a parameter identifier.
///
/// `salt` is zero for the canonical id and is only raised to break a collision, which keeps
/// [`stable_parameter_id`] a pure function of the identifier.
pub(crate) fn hash_identifier(identifier: &str, salt: u32) -> u32 {
	let mut hash = FNV_OFFSET_BASIS;

	// The salt goes into the byte stream rather than being folded into the state afterwards.
	// Two identifiers that collide in the state stay collided under any later XOR, so a
	// post-hoc salt could never separate them and the search for a free id would never end.
	for byte in salt.to_le_bytes() {
		hash ^= byte as u32;
		hash = hash.wrapping_mul(FNV_PRIME);
	}

	for byte in identifier.as_bytes() {
		hash ^= *byte as u32;
		hash = hash.wrapping_mul(FNV_PRIME);
	}

	let hash = finalize_hash(hash);

	// Steinberg's SDK reserves the top bit of a VST3 parameter id, and clap-wrapper strips it
	// (`v.id = info->id & 0x7FFFFFFF`) before handing the id to the host — and hands the stripped
	// id back. An id with that bit set would therefore address a different parameter in a VST3
	// host than in a CLAP one, so ids stay inside 31 bits. This also rules out `u32::MAX`, which
	// hosts reserve for "no id".
	hash & 0x7FFF_FFFF
}

/// Returns the stable numeric id of the parameter with the given identifier.
///
/// A host keys everything it persists about a parameter (automation lanes, modulation
/// routings, …) on this number, and CLAP requires a plugin to never change the id of an
/// existing parameter. Deriving that id from the identifier rather than from the
/// parameter's position is what lets an effect gain a field without renumbering every
/// parameter declared after it.
///
/// The id is a pure function of `identifier`: the same identifier always maps to the same
/// id, in any process and on any run. It always fits in 31 bits, so it survives the trip
/// through a VST3 host (whose parameter ids have their top bit reserved) unchanged, and it
/// is never [`u32::MAX`].
///
/// Identifiers come from [`Parameters::get_parameters`]. A named struct field contributes
/// its field name (optionally renamed or prefixed with `#[id(...)]`), a tuple struct field
/// contributes its position, and a nested struct contributes a dotted path — so a
/// parameter whose identifier is positional still has a positional id.
///
/// # Examples
///
/// ```
/// use i_am_dsp::prelude::stable_parameter_id;
///
/// assert_eq!(stable_parameter_id("delay_time"), stable_parameter_id("delay_time"));
/// assert_ne!(stable_parameter_id("delay_time"), stable_parameter_id("decay_factor"));
/// ```
pub fn stable_parameter_id(identifier: &str) -> u32 {
	hash_identifier(identifier, 0)
}

/// How a [`ParamMap`] assigns the host-facing id of a parameter that pins none.
///
/// A pinned id (see [`Parameters::stable_id_overrides`]) always wins; the scheme only
/// decides the rest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StableIdScheme {
	/// Derive the id from the parameter's identifier.
	///
	/// Inserting, removing, reordering or renaming a parameter leaves every *other*
	/// parameter's id alone, which is what a plugin that has not shipped yet wants.
	#[default]
	Identifier,
	/// Use the parameter's position in the flattened parameter list.
	///
	/// This reproduces the ids of a plugin that shipped before ids were derived from
	/// identifiers, so the projects its users already saved keep addressing the same
	/// parameters. It only holds while parameters are appended at the end: inserting or
	/// reordering one moves the id of every parameter after it, so pin the ids of anything
	/// new with [`Parameters::stable_id_overrides`].
	Position,
}

#[derive(Debug, Clone)]
/// A helper struct for managing parameter values for using [`Paramed`] struct.
///
/// This struct should be cheap to clone and will assosiated with one specific parameterized object.
pub struct ParamMap {
	values: Arc<Vec<Arc<AtomicValue>>>,
	id: Arc<BiMap<String, usize>>,
	stable_ids: Arc<Vec<u32>>,
	by_stable_id: Arc<BiMap<u32, usize>>,
	/// What a host needs to present each parameter, by index.
	metas: Arc<Vec<ParameterMeta>>,
	/// How many writes the map has seen.
	///
	/// A reader that is handed the same map every sample can tell a map that moved
	/// from one that did not without walking the values to find out.
	writes: Arc<AtomicU64>,
}

impl Index<usize> for ParamMap {
	type Output = AtomicValue;

	fn index(&self, index: usize) -> &Self::Output {
		&self.values[index]
	}
}

impl Index<&str> for ParamMap {
	type Output = AtomicValue;

	fn index(&self, index: &str) -> &Self::Output {
		let index = self
			.id
			.get_by_left(index)
			.unwrap_or_else(|| panic!("index `{}` not found", index));
		self.values
			.get(*index)
			.unwrap_or_else(|| panic!("index `{}` not found", index))
	}
}

impl Default for ParamMap {
	fn default() -> Self {
		Self::new()
	}
}

impl ParamMap {
	/// Builds a parameter map from identifiers and values.
	///
	/// The position in the iterator is the index that [`Self::get_by_index`] and
	/// [`Self::query_param_index`] address, while the stable id is what a host addresses.
	///
	/// `overrides` pins the id of the parameters it names (see
	/// [`Parameters::stable_id_overrides`]); `scheme` decides the rest.
	pub(crate) fn build(
		entries: impl IntoIterator<Item = (String, ParameterMeta, Arc<AtomicValue>)>,
		scheme: StableIdScheme,
		overrides: &[(String, u32)],
	) -> Self {
		let entries = entries.into_iter().collect::<Vec<_>>();
		let mut values = Vec::with_capacity(entries.len());
		let mut metas = Vec::with_capacity(entries.len());
		let mut id = BiMap::new();
		let mut stable_ids = vec![0u32; entries.len()];
		let mut by_stable_id = BiMap::new();
		let mut assigned = vec![false; entries.len()];

		for (index, (identifier, meta, value)) in entries.iter().enumerate() {
			id.insert(identifier.clone(), index);
			metas.push(meta.clone());
			values.push(value.clone());
		}

		// Pinned ids are handed out first, in declaration order, so the same table always
		// resolves the same way. A pin that collides with an earlier one is left to the scheme
		// rather than aliasing two parameters onto one id.
		for (index, (identifier, _, _)) in entries.iter().enumerate() {
			let Some(id) = overrides
				.iter()
				.find(|(pinned, _)| pinned == identifier)
				.map(|(_, id)| *id)
			else {
				continue;
			};

			if by_stable_id.contains_left(&id) {
				debug_assert!(
					false,
					"two parameters are pinned to the same host id ({id})"
				);
				continue;
			}

			by_stable_id.insert(id, index);
			stable_ids[index] = id;
			assigned[index] = true;
		}

		// Everyone else follows the scheme. Under `Identifier` they are served in identifier
		// order rather than declaration order, so that when two identifiers collide, which of
		// them keeps the canonical id does not depend on how the fields happen to be laid out:
		// the assignment is a pure function of the set of identifiers.
		let mut order = (0..entries.len())
			.filter(|index| !assigned[*index])
			.collect::<Vec<_>>();
		if scheme == StableIdScheme::Identifier {
			order.sort_by(|left, right| entries[*left].0.cmp(&entries[*right].0));
		}

		for index in order {
			let identifier = &entries[index].0;
			let preferred = match scheme {
				StableIdScheme::Identifier => hash_identifier(identifier, 0),
				StableIdScheme::Position => index as u32,
			};

			// A taken id means either two identifiers hashing alike (~1 in 4 billion) or a
			// position that a pinned id already claimed. Either way the parameter draws a fresh
			// id instead of aliasing, and the salt goes into the hash so the draw really varies.
			let mut stable_id = preferred;
			let mut salt = 0u32;
			while by_stable_id.contains_left(&stable_id) {
				salt = salt.wrapping_add(1);
				stable_id = hash_identifier(identifier, salt);
			}

			by_stable_id.insert(stable_id, index);
			stable_ids[index] = stable_id;
		}

		Self {
			values: Arc::new(values),
			id: Arc::new(id),
			stable_ids: Arc::new(stable_ids),
			by_stable_id: Arc::new(by_stable_id),
			metas: Arc::new(metas),
			writes: Arc::new(AtomicU64::new(0)),
		}
	}

	/// Create a new empty parameter map.
	pub fn new() -> Self {
		Self::build(std::iter::empty(), StableIdScheme::default(), &[])
	}

	/// Create a new parameter map with a pre-defined map.
	///
	/// Host-facing ids are derived from the identifiers; use [`ParamMap::new_with_scheme`] to
	/// reproduce the position-based ids an older build handed out.
	pub fn new_with(map: impl IntoIterator<Item = (String, Arc<AtomicValue>)>) -> Self {
		Self::build(
			map.into_iter()
				.map(|(id, value)| (id, ParameterMeta::default(), value)),
			StableIdScheme::default(),
			&[],
		)
	}

	/// Create a new parameter map with a pre-defined map and an explicit [`StableIdScheme`].
	pub fn new_with_scheme(
		map: impl IntoIterator<Item = (String, Arc<AtomicValue>)>,
		scheme: StableIdScheme,
	) -> Self {
		Self::build(
			map.into_iter()
				.map(|(id, value)| (id, ParameterMeta::default(), value)),
			scheme,
			&[],
		)
	}

	/// Check if the parameter map is empty.
	pub fn is_empty(&self) -> bool {
		self.values.is_empty()
	}

	/// Get the number of parameters.
	pub fn len(&self) -> usize {
		self.values.len()
	}

	/// Get the parameter value by its identifier.
	pub fn get(&self, id: &str) -> Option<Arc<AtomicValue>> {
		let index = self.id.get_by_left(id)?;
		let value = self.values.get(*index)?;
		// self.update_queue(*index);

		Some(value.clone())
	}

	/// Set the parameter value by its identifier.
	///
	/// Returns `true` if the parameter is set successfully, `false` otherwise.
	pub fn set(&self, id: &str, to_set: impl Into<SetValue>, ordering: Ordering) -> bool {
		let Some(index) = self.id.get_by_left(id) else {
			return false;
		};
		let Some(value) = self.values.get(*index) else {
			return false;
		};

		value.store(to_set, ordering);
		self.touch();

		true
	}

	/// Marks the map as written.
	///
	/// Writing a value is the one place everybody goes through, but a ramp writes the
	/// float inside an `AtomicValue` itself (the host must not be told about its own
	/// automation), so it says so here instead.
	pub fn touch(&self) {
		self.writes.fetch_add(1, Ordering::Relaxed);
	}

	/// How many writes the map has seen.
	pub fn writes(&self) -> u64 {
		self.writes.load(Ordering::Relaxed)
	}

	/// The write counter, for a writer that has the value and not the map.
	pub fn write_stamp(&self) -> Arc<AtomicU64> {
		self.writes.clone()
	}

	/// Query the parameter value by its index.
	pub fn query_param_index(&self, id: &str) -> Option<usize> {
		self.id.get_by_left(id).copied()
	}

	/// Query the parameter identifier by its index.
	pub fn query_param_id(&self, index: usize) -> Option<&str> {
		self.id.get_by_right(&index).map(|s| s.as_str())
	}

	/// Get the parameter value by its index.
	pub fn get_by_index(&self, index: usize) -> Option<Arc<AtomicValue>> {
		let value = self.values.get(index)?;
		// self.update_queue(index);

		Some(value.clone())
	}

	/// Get the parameter value by its index without adding a reference to it.
	///
	/// [`Self::get_by_index`] hands out an `Arc`, which is a reference count on the
	/// audio thread; a reader that only needs the value takes this.
	pub fn get_ref_by_index(&self, index: usize) -> Option<&AtomicValue> {
		self.values.get(index).map(|value| &**value)
	}

	/// Query the stable id of the parameter at the given index.
	///
	/// This is the id a host knows the parameter by, see [`stable_parameter_id`].
	pub fn query_stable_id(&self, index: usize) -> Option<u32> {
		self.stable_ids.get(index).copied()
	}

	/// Query what a host needs to present the parameter at the given index: its starting value
	/// and how to show it.
	pub fn query_meta(&self, index: usize) -> Option<ParameterMeta> {
		self.metas.get(index).cloned()
	}

	/// Query the index of the parameter with the given stable id.
	pub fn query_param_index_by_stable_id(&self, stable_id: u32) -> Option<usize> {
		self.by_stable_id.get_by_left(&stable_id).copied()
	}

	/// Get the parameter value by its stable id.
	pub fn get_by_stable_id(&self, stable_id: u32) -> Option<Arc<AtomicValue>> {
		let index = self.query_param_index_by_stable_id(stable_id)?;
		self.get_by_index(index)
	}

	/// Iterate over the parameter values.
	pub fn iter(&self) -> impl Iterator<Item = &Arc<AtomicValue>> {
		self.values.iter()
	}

	/// Iterate over the parameter values and their indices.
	///
	/// Will automatically set the `changed` flag to `false` for each value.
	pub fn iter_changed(&self) -> impl Iterator<Item = (usize, &Arc<AtomicValue>)> {
		self.values.iter().enumerate().filter(|(_, val)| {
			let out = val.is_chanegd();
			if out {
				val.set_changed(false, Ordering::SeqCst);
			}
			out
		})
	}
}
