//! A patch as one file: the graph text and the payloads the slots hold.

use super::*;

/// What every saved bundle starts with, so a text file and a bundle can be told apart.
const BUNDLE_MAGIC: &[u8; 4] = b"IAMP";
/// The layout a bundle is written in.
const BUNDLE_VERSION: u32 = 1;

/// The whole patch as one file: the graph text and the payloads the slots hold.
///
/// The host saves the two in separate parameters, and the text alone is what a person
/// reads and an agent writes. A file meant to move a patch to another machine needs
/// both, so it is one container rather than two files somebody has to keep together.
pub(super) fn bundle(shared: &PatcherShared) -> Vec<u8> {
	let text = shared.text().into_bytes();
	let payload = shared.slot_state_bytes();
	let mut bytes = Vec::with_capacity(12 + text.len() + payload.len());

	bytes.extend_from_slice(BUNDLE_MAGIC);
	bytes.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
	bytes.extend_from_slice(&(text.len() as u32).to_le_bytes());
	bytes.extend_from_slice(&text);
	bytes.extend_from_slice(&payload);

	bytes
}

/// Puts a bundle back, text first and then its payloads.
pub(super) fn unbundle(shared: &PatcherShared, bytes: &[u8]) -> Result<(), String> {
	if bytes.len() < 12 || &bytes[..4] != BUNDLE_MAGIC {
		return Err("not a patch bundle".to_string());
	}

	let version = u32::from_le_bytes(bytes[4..8].try_into().expect("four bytes"));

	if version != BUNDLE_VERSION {
		return Err(format!(
			"a bundle version {version}, this build reads {BUNDLE_VERSION}"
		));
	}

	let length = u32::from_le_bytes(bytes[8..12].try_into().expect("four bytes")) as usize;
	let end = 12 + length;

	if end > bytes.len() {
		return Err("the bundle is shorter than its graph".to_string());
	}

	let Ok(text) = std::str::from_utf8(&bytes[12..end]) else {
		return Err("the graph in the bundle is not text".to_string());
	};

	if !shared.set_text(text) {
		return Err("the graph in the bundle did not parse".to_string());
	}

	let payload = &bytes[end..];

	if !payload.is_empty() && !shared.set_slot_state(payload) {
		return Err("the payloads in the bundle did not decode".to_string());
	}

	Ok(())
}

/// The file the save dialog offers, matching the format the page picked.
///
/// One Save button offers both formats, so the filter has to follow the one that
/// was chosen: a bundle put through the text filter would be written with a
/// `.txt` extension by the dialog's own default.
pub(super) fn save_filter(bundled: bool) -> i_am_effects::dialog::Filter {
	if bundled {
		("Patch bundle", &["iamp"])
	} else {
		("Patch text", &["txt"])
	}
}
