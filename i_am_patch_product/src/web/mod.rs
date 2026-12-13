//! The routes the patcher page owns: the catalog, the graph and the ops.

use std::collections::BTreeMap;
use std::sync::Arc;

use std::sync::atomic::Ordering;

use i_am_dsp::prelude::SetValue;
use i_am_patch::graph::{Graph, NodeId, SignalKind};
use i_am_patch::scope::Scope;
use i_am_plugin::wry::{ProtocolRequest, ProtocolResponse};
use serde_json::{Value, json};

use crate::shared::{Origin, PatcherShared};

mod about;
mod api_docs;
mod bridge;
mod bundle;
mod files;
mod json;
mod op;

use about::about_json;
use api_docs::api_json;
use bridge::{bridge_connect, bridge_disconnect};
use bundle::{bundle, save_filter, unbundle};
use files::{ir_route, live_edit, node_script, sampler_route, waves_route, writes_text};
use json::{query_name, query_node, query_value, refused, since_cursors};
use op::op;

pub use json::{catalog_json, patch_json};

/// Answers a page request, or `None` for the kit's own routes.
pub fn route(request: &ProtocolRequest<'_>, shared: &PatcherShared) -> Option<ProtocolResponse> {
	route_as(request, shared, Origin::Page)
}

/// Answers a request from a caller that holds the instance itself.
///
/// Almost every route only reads the shared state. Connecting to a broker cannot:
/// the link answers through this very table, so it needs an `Arc` that outlives
/// the call. Keeping that here is why the plain [`route`] does not make every test
/// wrap a state in an `Arc` it never clones.
pub fn route_linked(
	request: &ProtocolRequest<'_>,
	shared: &Arc<PatcherShared>,
	origin: Origin,
) -> Option<ProtocolResponse> {
	if request.method == "POST" && request.path == "/bridge" {
		let body: Value = serde_json::from_slice(request.body).unwrap_or(Value::Null);

		if let Some(connect) = body.get("connect") {
			return Some(bridge_connect(shared, connect));
		}

		if body["disconnect"].as_bool() == Some(true) {
			return Some(bridge_disconnect(shared));
		}
	}

	route_as(request, shared, origin)
}

/// Answers a request and says who made it.
///
/// The page and a bridged agent speak the same routes; the only difference is
/// this, so it is a parameter rather than a second table. Every request that is
/// not a read records its author, which is what `/state` reports and the page
/// shows.
pub fn route_as(
	request: &ProtocolRequest<'_>,
	shared: &PatcherShared,
	origin: Origin,
) -> Option<ProtocolResponse> {
	if request.method != "GET" {
		shared.note_origin(origin);
	}

	match (request.method, request.path) {
		("GET", "/catalog") => Some(ProtocolResponse::json(catalog_json())),
		("GET", "/patch") => Some(ProtocolResponse::json(patch_json(&shared.graph()))),
		// The API's own index: an agent that has never seen the page starts here.
		("GET", "/api") => Some(ProtocolResponse::json(api_json())),
		// The About panel: the build, its licence and the crates under it.
		("GET", "/about") => Some(about_json()),
		// An agent cannot hear, so it bounces. The graph as it stands, rendered
		// offline: a generator patch needs a note to play (?note=57 by default),
		// because a graph with nothing playing is silence, and silence reads as a
		// broken patch. An effect patch renders silence too -- nothing feeds it.
		("GET", "/render") => {
			let seconds = query_value(request, "seconds")
				.and_then(|value| value.parse::<f32>().ok())
				.unwrap_or(2.0)
				.clamp(0.05, 60.0);
			let note = query_value(request, "note")
				.and_then(|value| value.parse::<usize>().ok())
				.unwrap_or(57);
			let rate = shared.rate.load(Ordering::Relaxed);
			let events = [(
				0u64,
				i_am_dsp::prelude::NoteEvent::NoteOn {
					channel: 0,
					note,
					velocity: 1.0,
				},
			)];
			let graph = shared.graph();

			// A patch with a voice group is played by `Poly`; a plain `Engine` would
			// render it silent, because nothing in it spawns a voice.
			let rendered = if i_am_patch::compile::voice_group(&graph).is_empty() {
				i_am_patch::engine::Engine::render_graph_with(
					&graph,
					rate,
					seconds,
					&events,
					&shared.slots,
					shared.tempo(),
				)
			} else {
				i_am_patch::poly::Poly::render_graph_with(
					&graph,
					rate,
					seconds,
					&events,
					&shared.slots,
					shared.tempo(),
				)
			};

			match rendered {
				Ok(frames) => {
					let left: Vec<f32> = frames.iter().map(|frame| frame[0]).collect();
					let right: Vec<f32> = frames.iter().map(|frame| frame[1]).collect();

					Some(ProtocolResponse {
						status: 200,
						content_type: "audio/wav",
						body: i_am_dsp::tools::pcm_data::encode_wav(&[left, right], rate),
					})
				}
				Err(error) => Some(ProtocolResponse::json(
					json!({ "ok": false, "error": error.to_string() }).to_string(),
				)),
			}
		}
		// A host reports its tempo every block; a headless instance has none, and a
		// synced envelope would fall back to its free lengths. This is the number the
		// audio thread counts against, so `--tempo` is only its starting value.
		("GET", "/transport") => Some(ProtocolResponse::json(
			json!({ "tempo": shared.tempo() }).to_string(),
		)),
		("POST", "/transport") => {
			let query = query_value(request, "tempo").and_then(|value| value.parse::<f32>().ok());
			let body = serde_json::from_slice::<Value>(request.body)
				.ok()
				.and_then(|body| body["tempo"].as_f64())
				.map(|value| value as f32);

			let Some(tempo) = query.or(body) else {
				return Some(ProtocolResponse::json(
					refused(
						"a tempo is a positive number of beats per minute: POST ?tempo=120"
							.to_string(),
					)
					.to_string(),
				));
			};

			if !(tempo.is_finite() && tempo > 0.0) {
				return Some(ProtocolResponse::json(
					refused(format!(
						"{tempo} is not a tempo: beats per minute is a positive number"
					))
					.to_string(),
				));
			}

			shared.set_tempo(Some(tempo));

			Some(ProtocolResponse::json(
				json!({ "ok": true, "tempo": tempo }).to_string(),
			))
		}
		// The page's own settings. They belong to this machine rather than to the
		// patch, so they are a file beside the broker's card and not anything the
		// host saves. `stored` says the file has never spoken, which is how a page
		// that already had a window-local setting seeds the file instead of losing it.
		("GET", "/prefs") => {
			let mut answer = shared.prefs().json();

			if let Some(object) = answer.as_object_mut() {
				object.insert(
					"stored".to_string(),
					Value::Bool(shared.prefs_path.exists()),
				);
			}

			Some(ProtocolResponse::json(answer.to_string()))
		}
		("POST", "/prefs") => {
			let body = serde_json::from_slice::<Value>(request.body).unwrap_or(Value::Null);
			let mut prefs = shared.prefs();

			match prefs.set(&body) {
				Ok(true) => match prefs.write(&shared.prefs_path) {
					Ok(()) => Some(ProtocolResponse::json(prefs.json().to_string())),
					Err(error) => Some(ProtocolResponse::json(
						refused(format!("the setting could not be kept: {error}")).to_string(),
					)),
				},
				// Nothing this server knows: answer with what it has rather than
				// rewrite a file for a key it would drop.
				Ok(false) => Some(ProtocolResponse::json(prefs.json().to_string())),
				Err(why) => Some(ProtocolResponse::json(refused(why).to_string())),
			}
		}
		("GET", "/status") => Some(ProtocolResponse::json(
			json!({ "error": shared.error() }).to_string(),
		)),
		// The page's Save button: a native save-as beside the editor. The dialog is a
		// modal window on a worker thread, so asking starts it and a poll says how it
		// ended; a page with no host beside it gets told there is no dialog and falls
		// back to the browser's download.
		("POST", "/save") => {
			let bundled = query_value(request, "bundle").is_some();
			let bytes = if bundled {
				bundle(shared)
			} else {
				shared.text().into_bytes()
			};
			let asked = shared.save.ask(
				bytes,
				query_value(request, "name").unwrap_or("patch.txt"),
				save_filter(bundled),
			);

			Some(ProtocolResponse::json(
				match asked {
					crate::save::Asked::Started => json!({ "ok": true, "dialog": true }),
					crate::save::Asked::Busy => {
						json!({ "ok": true, "dialog": true, "pending": true })
					}
					crate::save::Asked::Unavailable => {
						json!({ "ok": false, "reason": "no native dialog" })
					}
				}
				.to_string(),
			))
		}
		("GET", "/save") => Some(ProtocolResponse::json(shared.save.json())),
		// The whole patch as one file, for saving it somewhere the host's own state
		// does not reach: the graph text and the payloads the slots hold.
		("GET", "/bundle") => Some(ProtocolResponse {
			status: 200,
			content_type: "application/octet-stream",
			body: bundle(shared),
		}),
		("POST", "/bundle") => {
			let answer = match unbundle(shared, request.body) {
				Ok(()) => json!({ "ok": true }),
				Err(error) => json!({ "ok": false, "error": error }),
			};

			Some(ProtocolResponse::json(answer.to_string()))
		}
		// The host's macro controls, for the page: it reads them here and writes
		// them through the same atomics a host does, so a drag is automation.
		("GET", "/macros") => {
			let values: Vec<f32> = (0..i_am_patch::MACRO_COUNT)
				.map(|index| {
					shared
						.params
						.get_by_index(index)
						.and_then(|param| match param.load(Ordering::Relaxed) {
							SetValue::Float(value) => Some(value),
							_ => None,
						})
						.unwrap_or(0.0)
				})
				.collect();

			Some(ProtocolResponse::json(
				json!({ "values": values }).to_string(),
			))
		}
		("POST", "/macro") => {
			let index = query_value(request, "index")
				.and_then(|value| value.parse::<usize>().ok())
				.filter(|index| (1..=i_am_patch::MACRO_COUNT).contains(index));
			let value = query_value(request, "value").and_then(|value| value.parse::<f32>().ok());

			let Some((index, value)) = index.zip(value) else {
				return Some(ProtocolResponse::json(
					json!({ "ok": false, "error": "index and value" }).to_string(),
				));
			};

			let ok = shared.params.set(
				&format!("macro{index}"),
				SetValue::Float(value.clamp(0.0, 1.0)),
				Ordering::SeqCst,
			);

			Some(ProtocolResponse::json(json!({ "ok": ok }).to_string()))
		}
		("POST", "/clear") => {
			let node = request
				.query
				.unwrap_or("")
				.split('&')
				.find_map(|pair| pair.strip_prefix("node="))
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);

			if let Ok(mut clears) = shared.clear_requests.lock() {
				clears.push(node);
			}

			Some(ProtocolResponse::json(json!({ "ok": true }).to_string()))
		}
		("GET", "/canvas") | ("POST", "/canvas") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let canvas = shared.slots.canvas(node);
			let answer = if request.method == "POST" {
				canvas.set_shape(String::from_utf8_lossy(request.body).to_string())
			} else {
				canvas.shape_json()
			};

			Some(ProtocolResponse::json(answer))
		}
		("GET", "/spectrum") | ("POST", "/spectrum") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let spectrum = shared.slots.spectrum(node);
			let answer = if request.method == "POST" {
				spectrum.set_json(&String::from_utf8_lossy(request.body))
			} else {
				spectrum.state_json()
			};

			Some(ProtocolResponse::json(answer))
		}
		("GET", "/click") | ("POST", "/click") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let drummer = shared.slots.drummer(node);
			let answer = if request.method == "POST" {
				drummer.set_click(request.body)
			} else {
				drummer.click_json()
			};

			Some(ProtocolResponse::json(answer))
		}
		("GET", "/samples") | ("POST", "/samples") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let drummer = shared.slots.drummer(node);
			let answer = if request.method == "POST" {
				let query = request.query.unwrap_or("");
				let slot = query
					.split('&')
					.find_map(|pair| pair.strip_prefix("slot="))
					.unwrap_or("");
				let clear = query.split('&').any(|pair| pair == "clear=1");

				drummer.set_sample(request.body, slot, clear)
			} else {
				drummer.samples_json()
			};

			Some(ProtocolResponse::json(answer))
		}
		("GET", "/pitch") | ("POST", "/pitch") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let drummer = shared.slots.drummer(node);
			let answer = if request.method == "POST" {
				drummer.set_pitch(request.body)
			} else {
				drummer.pitch_json()
			};

			Some(ProtocolResponse::json(answer))
		}
		("GET", "/amp") | ("POST", "/amp") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let drummer = shared.slots.drummer(node);
			let answer = if request.method == "POST" {
				let drum = query_value(request, "drum")
					.and_then(|value| value.parse::<usize>().ok())
					.unwrap_or(0);

				drummer.set_amp(request.body, drum)
			} else {
				drummer.amp_json()
			};

			Some(ProtocolResponse::json(answer))
		}
		("GET", "/script") | ("POST", "/script") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			// The node says which script the page is asking about: the two
			// scripted effects keep theirs in a worker of their own, the synth
			// products in the handle their node was built with.
			let Some(script) = node_script(shared, node) else {
				return Some(ProtocolResponse::json("{}".to_string()));
			};

			if request.method == "POST" {
				script.set_source(String::from_utf8_lossy(request.body).to_string());
			}

			Some(ProtocolResponse::json(script.state_json()))
		}
		("GET", "/filter-table/import/progress") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);

			Some(ProtocolResponse::json(
				shared.slots.filter_table(node).progress(),
			))
		}
		("POST", "/filter-table/import") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let window = query_value(request, "window")
				.and_then(|value| value.parse::<usize>().ok())
				.unwrap_or(2048);
			let page = query_value(request, "page")
				.and_then(|value| value.parse::<usize>().ok())
				.unwrap_or(0);
			let mode = query_value(request, "mode").unwrap_or("time");
			let slice = query_value(request, "slice").unwrap_or("auto");

			Some(ProtocolResponse::json(
				shared.slots.filter_table(node).start_import(
					request.body.to_vec(),
					window,
					page,
					mode.to_string(),
					slice.to_string(),
				),
			))
		}
		("POST", "/filter-table/edit") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let page = query_value(request, "page")
				.and_then(|value| value.parse::<usize>().ok())
				.unwrap_or(0);
			let action = query_value(request, "action").unwrap_or("");

			Some(ProtocolResponse::json(
				shared.slots.filter_table(node).edit_page(action, page),
			))
		}
		("GET", "/spectral-dynamics") | ("POST", "/spectral-dynamics") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let curves = shared.slots.spectral(node);
			let answer = if request.method == "POST" {
				curves.set_json(&String::from_utf8_lossy(request.body))
			} else {
				curves.state_json()
			};

			Some(ProtocolResponse::json(answer))
		}
		("GET", "/filter-table") | ("POST", "/filter-table") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let table = shared.slots.filter_table(node);
			let answer = if request.method == "POST" {
				table.set_json(&String::from_utf8_lossy(request.body))
			} else {
				table.state_json()
			};

			Some(ProtocolResponse::json(answer))
		}
		("GET", "/history-phase") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);

			Some(ProtocolResponse::json(
				shared.slots.history(node).phase_json(),
			))
		}
		("GET", "/history") | ("POST", "/history") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let history = shared.slots.history(node);
			let answer = if request.method == "POST" {
				history.set_json(&String::from_utf8_lossy(request.body))
			} else {
				history.state_json()
			};

			Some(ProtocolResponse::json(answer))
		}
		("GET", "/sampler") | ("POST", "/sampler") => Some(ProtocolResponse::json(
			sampler_route(request, shared).to_string(),
		)),
		("GET", "/waves") | ("POST", "/waves") => Some(ProtocolResponse::json(
			waves_route(request, shared).to_string(),
		)),
		// A constructor's curve, sampled for the card: the page draws it, it
		// does not appear in the patch, so it is not worth a route of its own
		// on anything but this product.
		("GET", "/wave") => {
			let node = query_value(request, "node")
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let points = query_value(request, "points")
				.and_then(|value| value.parse::<usize>().ok())
				.unwrap_or(192);
			let values = i_am_patch::sample_constructor(
				&shared.graph(),
				&shared.slots,
				shared.rate.load(Ordering::Relaxed).max(1),
				NodeId(node),
				points,
			);

			Some(ProtocolResponse::json(
				json!({ "values": values }).to_string(),
			))
		}
		("GET", "/ir") | ("POST", "/ir") => Some(ProtocolResponse::json(ir_route(request, shared))),
		("POST", "/sample") => {
			// One recorded note, fitted where it is loaded: the table goes into
			// the node's slot, because a graph parameter holds a number and a
			// serialized table cannot travel through it.
			let node = request
				.query
				.unwrap_or("")
				.split('&')
				.find_map(|pair| pair.strip_prefix("node="))
				.and_then(|value| value.parse::<u32>().ok())
				.unwrap_or(0);
			let name = request
				.query
				.unwrap_or("")
				.split('&')
				.find_map(|pair| pair.strip_prefix("name="))
				.map(i_am_web_gui::percent_decode)
				.filter(|name| !name.is_empty())
				.unwrap_or_else(|| "sample".to_string());
			let note = request
				.query
				.unwrap_or("")
				.split('&')
				.find_map(|pair| pair.strip_prefix("note="))
				.and_then(|value| value.parse::<u8>().ok())
				.or_else(|| i_am_dsp::prelude::note_of_name(&name));

			match i_am_dsp::prelude::fit_sample(request.body, note) {
				Ok(fitted) => {
					shared
						.slots
						.fitted(node)
						.set(i_am_dsp::prelude::ImportedTable {
							name,
							bytes: fitted.bytes,
						});

					if let Ok(mut graph) = shared.graph.lock() {
						let id = NodeId(node);

						graph.set_param(id, "instrument", 5.0);
						graph.set_param(id, "derive", 1.0);
						graph.set_param(id, "transpose", 0.0);
					}

					shared.bump();

					Some(ProtocolResponse::json(
						json!({
							"ok": true,
							"note": fitted.note,
							"frequency": fitted.frequency,
							"modes": fitted.modes,
						})
						.to_string(),
					))
				}
				Err(error) => Some(ProtocolResponse::json(
					json!({ "ok": false, "error": error }).to_string(),
				)),
			}
		}
		// One small answer to "did anything change": the page polls this and only
		// reads the whole graph when the revision moved.
		("GET", "/state") => {
			use std::sync::atomic::Ordering;

			Some(ProtocolResponse::json(
				json!({
					"revision": shared.generation.load(Ordering::Relaxed),
					"error": shared.error(),
					// Who changed it last: what the page shows when it was not them.
					"author": shared.author(),
					"changes": shared.changes(),
				})
				.to_string(),
			))
		}
		// The beginning, on request: a whole-graph change like any other, so it
		// is a step on the undo stack rather than something that cannot come back.
		("POST", "/init") => {
			shared.mark_history(origin);
			let ok = shared.reset_to_initial();

			Some(ProtocolResponse::json(json!({ "ok": ok }).to_string()))
		}
		("GET", "/text") => Some(ProtocolResponse::json(json!(shared.text()).to_string())),
		("POST", "/text") => {
			let body = std::str::from_utf8(request.body).unwrap_or("");

			Some(ProtocolResponse::json(
				match shared.set_text_checked(body) {
					Ok(()) => json!({ "ok": true }),
					// The line and the reason: an agent that is told "no" alone
					// cannot fix its text, and the page has nowhere to show a why.
					Err(error) => json!({ "ok": false, "error": error.to_string() }),
				}
				.to_string(),
			))
		}
		// What the bridge carries: the name an agent sees and the lock the user
		// flipped. The page owns both, the link reads them, and a read is what the
		// page shows -- whether a broker is listening is the id here.
		("GET", "/bridge") => {
			let state = shared.bridge_state();
			let id = shared
				.bridge_link
				.lock()
				.expect("the bridge link")
				.as_ref()
				.and_then(|link| link.id());

			Some(ProtocolResponse::json(
				json!({
					"id": id,
					"name": state.name,
					"locked": state.locked,
					"online": state.online,
					"pending": shared.bridge.lock().expect("the bridge lock").pending,
				})
				.to_string(),
			))
		}
		// `{"locked": true}` or `{"name": "Lead"}`: the two things the page owns.
		("POST", "/bridge") => {
			let body = std::str::from_utf8(request.body).unwrap_or("");
			let answer = match serde_json::from_str::<Value>(body) {
				Ok(value) => {
					let mut bridge = shared.bridge.lock().expect("the bridge lock");

					if let Some(locked) = value["locked"].as_bool() {
						bridge.locked = locked;
					}

					if let Some(name) = value["name"].as_str() {
						bridge.name = name.to_string();
					}

					// A rename an agent asked for is the user's to answer: agreeing
					// takes the name it asked for, refusing drops it.
					if value["accept"].as_bool() == Some(true)
						&& let Some(name) = bridge.pending.take()
					{
						bridge.name = name;
					}

					if value["reject"].as_bool() == Some(true) {
						bridge.pending = None;
					}

					json!({ "ok": true })
				}
				Err(error) => json!({ "ok": false, "error": error.to_string() }),
			};

			Some(ProtocolResponse::json(answer.to_string()))
		}
		// The patch's history. It is here rather than in the page because taking
		// a step back changes the patch: an agent that edited a graph has to be
		// able to put it back the way a person can. A mark is where a step
		// begins, which is the caller's decision -- one drag, one step.
		("GET", "/steps") => {
			let (can_undo, can_redo) = shared.history_state();

			Some(ProtocolResponse::json(
				json!({ "can_undo": can_undo, "can_redo": can_redo }).to_string(),
			))
		}
		("POST", "/steps") => {
			shared.mark_history(origin);
			let (can_undo, can_redo) = shared.history_state();

			Some(ProtocolResponse::json(
				json!({ "ok": true, "can_undo": can_undo, "can_redo": can_redo }).to_string(),
			))
		}
		("POST", "/undo") => {
			let ok = shared.undo(origin);
			let (can_undo, can_redo) = shared.history_state();

			Some(ProtocolResponse::json(
				json!({ "ok": ok, "can_undo": can_undo, "can_redo": can_redo }).to_string(),
			))
		}
		("POST", "/redo") => {
			let ok = shared.redo(origin);
			let (can_undo, can_redo) = shared.history_state();

			Some(ProtocolResponse::json(
				json!({ "ok": ok, "can_undo": can_undo, "can_redo": can_redo }).to_string(),
			))
		}
		// The OTT's three bands and the vocoder's bank are measured inside the
		// node's effect, so a card asks the node for them: the product's own page
		// has one product to ask, and a patch has as many as it has cards.
		("GET", "/bands") => {
			let node = query_value(request, "node").and_then(|node| node.parse::<u32>().ok());
			// A node that meters nothing answers with an empty meter rather than a
			// made-up one: the card only asks the nodes that have a meter, and a
			// route the page owns has to own the question too.
			let body = node
				.and_then(|node| shared.slots.bands(node))
				.map_or_else(|| "{\"bands\":[]}".to_string(), |bands| bands.json());

			Some(ProtocolResponse::json(body))
		}
		("GET", "/scope") => {
			use std::sync::atomic::Ordering;

			let node = request
				.query
				.unwrap_or("")
				.split('&')
				.find_map(|pair| pair.strip_prefix("node="))
				.and_then(|value| value.parse::<usize>().ok())
				.unwrap_or(0);
			let which = request
				.query
				.unwrap_or("")
				.split('&')
				.find_map(|pair| pair.strip_prefix("which="))
				.unwrap_or("output");
			let (output, input) = shared.taps_for(node as u32);
			let scope = if which == "input" { input } else { output };

			Some(ProtocolResponse::json(
				json!({
					"rate": shared.rate.load(Ordering::Relaxed),
					"samples": scope.read(2048),
				})
				.to_string(),
			))
		}
		("GET", "/scopes") => {
			use std::sync::atomic::Ordering;

			// The card the page is watching rides along with the sources, so one
			// request per tick feeds every live picture on the page.
			let selected = query_value(request, "node").and_then(|node| node.parse::<u32>().ok());
			let cursors = since_cursors(request);

			// The page only needs the latest value of each source, so the graph is
			// read for its ids and released; cloning it here ran a graph copy on
			// every poll.
			let sources: Vec<u32> = {
				let graph = shared.graph.lock().expect("the graph lock");

				graph
					.nodes
					.iter()
					.filter(|node| {
						matches!(
							node.kind.id,
							"lfo" | "envelope" | "random" | "table" | "pitch" | "midi" | "map"
						)
					})
					.map(|node| node.id.0)
					.collect()
			};

			let mut scopes = Vec::new();

			for node in sources {
				let (scope, _) = shared.taps_for(node);
				let since = cursors.get(&node).copied().unwrap_or(0);
				let (block, blocks) = scope.read_blocks_since(since, Scope::BLOCKS);

				scopes.push(json!({
					"node": node,
					"blocks": blocks,
					"block": block,
					"phase": shared.phase_for(node),
					"input": shared.source_input_for(node),
				}));
			}

			let live = selected.map(|node| {
				let (output, input) = shared.taps_for(node);

				json!({
					"node": node,
					"output": output.read(2048),
					"input": input.read(2048),
				})
			});

			// The level of the cards that draw an envelope, in dB. One number per
			// node per tick is all a dynamics hero needs to keep its window
			// moving, and it is cheap enough for every such card on the page —
			// the full frames stay with the one card the page is watching.
			let meters: Vec<serde_json::Value> = query_value(request, "meters")
				.unwrap_or("")
				.split(',')
				.filter_map(|node| node.parse::<u32>().ok())
				.map(|node| {
					let (output, input) = shared.taps_for(node);
					let level = |scope: &i_am_patch::scope::Scope| -> f32 {
						let frames = scope.read(2048);
						let count = frames.len().max(1) as f32;
						let energy: f32 = frames
							.iter()
							.map(|[left, right]| {
								let sample = (left + right) * 0.5;

								sample * sample
							})
							.sum();

						(energy / count).sqrt()
					};
					let db = |level: f32| 20.0 * level.max(1e-6).log10();

					json!({
						"node": node,
						"input": db(level(&input)),
						"output": db(level(&output)),
					})
				})
				.collect();

			Some(ProtocolResponse::json(
				json!({
					"rate": shared.rate.load(Ordering::Relaxed),
					"block_frames": i_am_patch::block::BLOCK,
					"scopes": scopes,
					"live": live,
					"meters": meters,
					// The cards a modulation moves draw the value the engine is
					// running: one list per such node, in the node's own units.
					"values": shared
						.values()
						.into_iter()
						.map(|(node, list)| {
							let pairs: Vec<serde_json::Value> = list
								.iter()
								.map(|(name, value)| json!([name, value]))
								.collect();

							json!([node, pairs])
						})
						.collect::<Vec<_>>(),
				})
				.to_string(),
			))
		}
		("POST", "/op") => {
			let body = std::str::from_utf8(request.body).unwrap_or("");
			let result = op(shared, body);

			if result.get("ok").and_then(Value::as_bool) == Some(true) {
				// A control that moved is not a graph change: it goes to the
				// engine that is already playing, so the notes in flight keep
				// sounding under the hand.
				match live_edit(body) {
					Some(edit) => shared.edit(edit),
					// A note is text on the canvas, not part of the signal: nothing
					// is rebuilt for it, because a rebuild would close the field it
					// is being typed in.
					None if writes_text(body) => {}
					None => shared.bump(),
				}
			}

			Some(ProtocolResponse::json(result.to_string()))
		}
		_ => None,
	}
}

#[cfg(test)]
mod tests;
