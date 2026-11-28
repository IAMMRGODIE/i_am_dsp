//! The link to a broker, when the user asked for one.
//!
//! Nothing here is needed for the product to work: a patch with no broker is the
//! ordinary case, and a broker that is not there is reported and forgotten. What
//! it adds is that an agent outside the host can drive this instance through the
//! same routes the page uses -- the bridge is a transport, not a second API.

use std::sync::Arc;

use i_am_bridge::{Answer, Call, Host, PatchConnection};
use i_am_plugin::wry::ProtocolRequest;

use crate::shared::PatcherShared;

/// Where to connect, and what to call this instance.
#[derive(Debug, Clone)]
pub struct BridgeOptions {
	/// The broker's address, such as `127.0.0.1:9400`.
	pub address: String,
	/// The token the broker was started with.
	pub token: String,
	/// The label the user sees in a list, and the one an agent addresses it by.
	pub name: String,
}

/// Connects this instance to a broker and answers through its own routes.
pub fn start(
	shared: Arc<PatcherShared>,
	options: BridgeOptions,
) -> std::io::Result<PatchConnection> {
	{
		let mut bridge = shared.bridge.lock().expect("the bridge lock");
		bridge.name = options.name.clone();
	}

	let routes = Arc::new(Routes {
		shared: shared.clone(),
	});
	let watched = shared;

	i_am_bridge::connect(
		&options.address,
		&options.token,
		Arc::new(move || watched.bridge_state()),
		routes,
	)
}

/// The route table, as a host the bridge can call.
struct Routes {
	shared: Arc<PatcherShared>,
}

impl Host for Routes {
	/// Queued for the window: an agent may ask, only the user may answer.
	fn rename(&self, name: &str) -> Answer {
		self.shared.bridge.lock().expect("the bridge lock").pending = Some(name.to_string());

		Answer::of(
			202,
			"application/json",
			serde_json::json!({ "ok": true, "queued": true }).to_string(),
		)
	}

	fn call(&self, call: Call) -> Answer {
		let request = ProtocolRequest {
			method: &call.method,
			path: &call.path,
			query: call.query.as_deref(),
			body: &call.body,
		};

		match crate::web::route_as(&request, &self.shared, crate::shared::Origin::Agent) {
			Some(response) => Answer {
				status: response.status,
				content_type: response.content_type.to_string(),
				body: response.body,
			},
			None => Answer::error(404, "no such route"),
		}
	}
}
