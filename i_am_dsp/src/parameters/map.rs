//! The parameter map: the values a wrapper publishes, and the ids a host sees.

use super::*;

use std::{
	ops::Index,
	sync::{
		Arc,
		atomic::{AtomicU64, Ordering},
	},
};

use bimap::BiMap;

use super::ids::hash_identifier;

#[derive(Debug, Clone)]
/// A helper struct for managing parameter values for using [`Paramed`] struct.
///
/// This struct should be cheap to clone and will assosiated with one specific parameterized object.
pub struct ParamMap {
	pub(super) values: Arc<Vec<Arc<AtomicValue>>>,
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
