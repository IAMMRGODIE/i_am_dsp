//! The binary form a parameter travels in, and the wrapper that trades one.

use super::*;

use std::sync::{Arc, atomic::Ordering};

use ciborium::{from_reader, into_writer};

use crate::{Effect, Generator};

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
