//! The outbound link a page or an agent asks for.

use super::*;

/// Starts the link a page asked for.
pub(super) fn bridge_connect(shared: &Arc<PatcherShared>, request: &Value) -> ProtocolResponse {
	let address = request["address"]
		.as_str()
		.unwrap_or_default()
		.trim()
		.to_string();
	let token = request["token"].as_str().unwrap_or_default().to_string();

	if !address.contains(':') {
		return ProtocolResponse::json(
			json!({ "ok": false, "error": "an address like 127.0.0.1:9400" }).to_string(),
		);
	}

	// Whatever was there gives way: one link per instance.
	*shared.bridge_link.lock().expect("the bridge link") = None;

	let name = {
		let mut bridge = shared.bridge.lock().expect("the bridge lock");

		if bridge.name.is_empty() {
			bridge.name = "patch".to_string();
		}

		// The hello carries this, so it has to be true before the link says hello;
		// a refusal below puts it back.
		bridge.online = true;

		bridge.name.clone()
	};

	// Kept for the refusal: the options take the address away.
	let shown = address.clone();
	let options = crate::bridge::BridgeOptions {
		address,
		token,
		name,
	};

	match crate::bridge::start(shared.clone(), options) {
		Ok(link) => {
			*shared.bridge_link.lock().expect("the bridge link") = Some(link);

			ProtocolResponse::json(json!({ "ok": true }).to_string())
		}
		Err(error) => {
			// Nothing is listening: the instance is exactly as it was.
			shared.bridge.lock().expect("the bridge lock").online = false;

			// A refused port is the commonest mistake, and the system's own words
			// for it ("connection refused", in the shell's language) explain
			// nothing about what the user was trying to do.
			let why = match error.kind() {
				std::io::ErrorKind::ConnectionRefused => {
					format!("no broker at {shown}: is one running?")
				}
				std::io::ErrorKind::TimedOut => format!("no answer from {shown}"),
				_ => error.to_string(),
			};

			ProtocolResponse::json(json!({ "ok": false, "error": why }).to_string())
		}
	}
}

/// Drops the link, if there is one.
pub(super) fn bridge_disconnect(shared: &PatcherShared) -> ProtocolResponse {
	*shared.bridge_link.lock().expect("the bridge link") = None;
	shared.bridge.lock().expect("the bridge lock").online = false;

	ProtocolResponse::json(json!({ "ok": true }).to_string())
}
