//! The stable parameter ids: an FNV-1a hash a host can keep across saves.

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
