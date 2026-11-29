//! The bridge between an agent and the patcher instances inside a host.
//!
//! A host has no port to open. N instances would mean N listeners, N firewall
//! prompts and no way to find them, so instead every instance **connects out**
//! to a broker the user started and the broker relays. This crate is both
//! halves: [`start`] for the broker, [`connect`] for the instance side.
//!
//! Neither half knows the patcher. An instance answers [`Call`]s with its own
//! route table, so what an agent sees through the bridge is the same API the
//! page and `examples/serve` see. What the broker adds is the registry, the
//! token, the gates and the list.
//!
//! See `../patch-bridge-design.md` for the whole shape.

mod agent;
mod broker;
mod client;
mod frame;
mod grants;
pub mod token;

#[cfg(test)]
mod tests;

pub use agent::AgentLink;
pub use broker::{Broker, BrokerOptions, Mode, default_publish_path, start};
pub use client::{Host, PatchConnection, connect};
pub use frame::{decode_base64, encode_base64};
pub use grants::{Grant, Grants, Scope};

/// One request on its way to an instance: what a route table matches on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Call {
	/// The HTTP method: `GET` reads, anything else writes.
	pub method: String,
	/// The path, without a query string.
	pub path: String,
	/// The query string, when there is one.
	pub query: Option<String>,
	/// The body, as bytes: an op's JSON, a sample's audio, a script's source.
	pub body: Vec<u8>,
}

/// What an instance answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
	/// The status the route gave: 200, 404, or a gate's refusal.
	pub status: u16,
	/// The content type, carried through untouched.
	pub content_type: String,
	/// The body, as bytes.
	pub body: Vec<u8>,
}

impl Answer {
	/// A JSON document.
	pub fn json(body: impl Into<Vec<u8>>) -> Self {
		Self {
			status: 200,
			content_type: "application/json".to_string(),
			body: body.into(),
		}
	}

	/// An answer with a status of its own.
	pub fn of(status: u16, content_type: impl Into<String>, body: impl Into<Vec<u8>>) -> Self {
		Self {
			status,
			content_type: content_type.into(),
			body: body.into(),
		}
	}

	/// A refusal, as the JSON a caller can read: `{"error": "locked"}`.
	pub fn error(status: u16, message: &str) -> Self {
		Self::of(
			status,
			"application/json",
			serde_json::json!({ "error": message }).to_string(),
		)
	}
}

/// What an instance tells the broker about itself.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PatchState {
	/// The label the user gave it, and the one an agent sees.
	pub name: String,
	/// Whether the user locked it against writes.
	pub locked: bool,
	/// Whether the editor window is open. An instance may be connected with the
	/// window closed: the audio keeps running, and `full` mode is allowed to edit it.
	pub online: bool,
	/// A small summary for the list, in whatever shape the instance likes.
	pub summary: serde_json::Value,
}
