//! The broker, the link and an agent: everything real except a host.

use std::io::BufReader;
use std::net::TcpStream;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};

use crate::frame::{decode_base64, encode_base64, read_frame, write_frame};
use crate::{
	Answer, Broker, BrokerOptions, Call, Host, Mode, PatchConnection, PatchState, connect, start,
};

/// An instance that answers with what it was asked, and counts the calls.
#[derive(Default)]
struct Echo {
	calls: AtomicUsize,
}

impl Host for Echo {
	fn call(&self, call: Call) -> Answer {
		self.calls.fetch_add(1, Ordering::Relaxed);

		Answer::json(format!(
			"{} {} {}",
			call.method,
			call.path,
			String::from_utf8_lossy(&call.body)
		))
	}
}

/// An agent: one request per frame, one answer back.
struct Agent {
	stream: TcpStream,
	reader: BufReader<TcpStream>,
	token: String,
}

impl Agent {
	fn connect(broker: &Broker) -> Self {
		Self::connect_with(broker, broker.token())
	}

	fn connect_with(broker: &Broker, token: &str) -> Self {
		let stream = TcpStream::connect(broker.address()).expect("the broker");
		let reader = BufReader::new(stream.try_clone().expect("a reader"));

		Self {
			stream,
			reader,
			token: token.to_string(),
		}
	}

	fn ask(&mut self, mut request: Value) -> Value {
		request["token"] = json!(self.token);
		write_frame(&mut self.stream, &request).expect("the request");

		read_frame(&mut self.reader)
			.expect("a read")
			.expect("an answer")
	}

	fn list(&mut self) -> Vec<Value> {
		self.ask(json!({ "list": {} }))["patches"]
			.as_array()
			.cloned()
			.unwrap_or_default()
	}
}

fn broker(mode: Mode) -> Broker {
	start(BrokerOptions {
		token: "secret".to_string(),
		mode,
		port: 0,
		publish: None,
	})
	.expect("a broker")
}

/// A connected instance with the state the test wants it to have.
fn patch(
	broker: &Broker,
	name: &str,
	locked: bool,
	online: bool,
) -> (Arc<Mutex<PatchState>>, Arc<Echo>, PatchConnection) {
	let state = Arc::new(Mutex::new(PatchState {
		name: name.to_string(),
		locked,
		online,
		summary: json!({ "nodes": 3 }),
	}));
	let host = Arc::new(Echo::default());
	let watched = state.clone();
	let link = connect(
		&broker.address().to_string(),
		broker.token(),
		Arc::new(move || watched.lock().expect("the state").clone()),
		host.clone(),
	)
	.expect("a link");

	(state, host, link)
}

/// Runs `check` until it holds; the broker registers asynchronously.
fn wait_until(mut check: impl FnMut() -> bool) {
	for _ in 0..100 {
		if check() {
			return;
		}

		thread::sleep(Duration::from_millis(20));
	}

	panic!("the bridge did not settle in two seconds");
}

fn id_of(agent: &mut Agent) -> String {
	wait_until(|| !agent.list().is_empty());

	agent.list()[0]["id"].as_str().expect("an id").to_string()
}

fn status(answer: &Value) -> u64 {
	answer["reply"]["status"].as_u64().unwrap_or(0)
}

fn body(answer: &Value) -> String {
	let text = answer["reply"]["body"].as_str().unwrap_or_default();

	String::from_utf8(decode_base64(text).unwrap_or_default()).unwrap_or_default()
}

#[test]
fn bodies_ride_in_base64() {
	for case in [
		&b""[..],
		&b"a"[..],
		&b"ab"[..],
		&b"abc"[..],
		&[0u8, 255, 17, 0, 0, 127][..],
	] {
		let round = decode_base64(&encode_base64(case)).expect("a decode");

		assert_eq!(round, case);
	}
}

#[test]
fn a_patch_lists_itself_and_answers_a_call() {
	let broker = broker(Mode::Full);
	let (_state, host, _link) = patch(&broker, "Lead", false, true);
	let mut agent = Agent::connect(&broker);
	let id = id_of(&mut agent);

	let listed = agent.list();
	assert_eq!(listed.len(), 1);
	assert_eq!(listed[0]["name"], "Lead");
	assert_eq!(listed[0]["online"], true);
	assert_eq!(listed[0]["writable"], true);
	assert_eq!(listed[0]["summary"]["nodes"], 3);

	let answer = agent.ask(json!({ "call": { "to": id, "method": "GET", "path": "/text" } }));

	assert_eq!(status(&answer), 200);
	assert_eq!(body(&answer), "GET /text ");
	assert_eq!(host.calls.load(Ordering::Relaxed), 1);
}

#[test]
fn the_lock_refuses_a_write_and_lets_a_read_through() {
	let broker = broker(Mode::Full);
	let (_state, host, _link) = patch(&broker, "Lead", true, true);
	let mut agent = Agent::connect(&broker);
	let id = id_of(&mut agent);

	assert_eq!(agent.list()[0]["why"], "locked");
	assert_eq!(agent.list()[0]["writable"], false);

	let write = agent.ask(json!({ "call": { "to": id, "method": "POST", "path": "/op" } }));

	assert_eq!(status(&write), 423);
	assert_eq!(body(&write), "{\"error\":\"locked\"}");
	assert_eq!(
		host.calls.load(Ordering::Relaxed),
		0,
		"a locked patch was still asked to do something"
	);

	let read = agent.ask(json!({ "call": { "to": id, "method": "GET", "path": "/patch" } }));

	assert_eq!(status(&read), 200, "a read is never gated");
}

#[test]
fn online_only_refuses_a_window_that_is_closed() {
	let broker = broker(Mode::OnlineOnly);
	let (_state, host, _link) = patch(&broker, "Pad", false, false);
	let mut agent = Agent::connect(&broker);
	let id = id_of(&mut agent);

	assert_eq!(agent.list()[0]["why"], "offline");

	let write = agent.ask(json!({ "call": { "to": id, "method": "POST", "path": "/op" } }));

	assert_eq!(status(&write), 410);
	assert_eq!(body(&write), "{\"error\":\"offline\"}");
	assert_eq!(host.calls.load(Ordering::Relaxed), 0);

	let read = agent.ask(json!({ "call": { "to": id, "method": "GET", "path": "/patch" } }));

	assert_eq!(status(&read), 200);
}

#[test]
fn full_mode_writes_a_window_that_is_closed() {
	let broker = broker(Mode::Full);
	let (_state, host, _link) = patch(&broker, "Pad", false, false);
	let mut agent = Agent::connect(&broker);
	let id = id_of(&mut agent);

	assert_eq!(agent.list()[0]["why"], Value::Null);

	let write = agent.ask(json!({ "call": { "to": id, "method": "POST", "path": "/op" } }));

	assert_eq!(status(&write), 200);
	assert_eq!(host.calls.load(Ordering::Relaxed), 1);
}

#[test]
fn a_locked_patch_cannot_be_opened_from_the_broker_side_alone() {
	// The gate is the instance's: the broker forwards nothing it refuses, and the
	// instance refuses again, so an unlocked broker cannot write a locked patch.
	let broker = broker(Mode::Full);
	let (state, host, _link) = patch(&broker, "Lead", true, true);
	let mut agent = Agent::connect(&broker);
	let id = id_of(&mut agent);

	assert_eq!(
		status(&agent.ask(json!({ "call": { "to": id, "method": "POST", "path": "/op" } }))),
		423
	);

	// Lifting the lock is what the user does in the window; the list follows.
	state.lock().expect("the state").locked = false;

	wait_until(|| agent.list()[0]["writable"] == json!(true));

	let allowed = agent.ask(json!({ "call": { "to": id, "method": "POST", "path": "/op" } }));

	assert_eq!(status(&allowed), 200);
	assert_eq!(host.calls.load(Ordering::Relaxed), 1);
}

#[test]
fn a_patch_that_left_is_still_listed_as_offline() {
	let broker = broker(Mode::Full);
	let (_state, _host, link) = patch(&broker, "Gone", false, true);
	let mut agent = Agent::connect(&broker);

	assert!(id_of(&mut agent) == "0000");

	drop(link);

	wait_until(|| {
		let listed = agent.list();

		listed.len() == 1 && listed[0]["online"] == json!(false)
	});

	// Gone is gone: `full` mode is about a closed window, not a missing instance.
	assert_eq!(agent.list()[0]["writable"], false);
	assert_eq!(agent.list()[0]["why"], "offline");
}

#[test]
fn a_rename_waits_for_the_instance() {
	let broker = broker(Mode::Full);
	let (_state, _host, _link) = patch(&broker, "Lead", false, true);
	let mut agent = Agent::connect(&broker);
	let id = id_of(&mut agent);

	let answer = agent.ask(json!({ "rename": { "to": id, "name": "Lead 2" } }));

	assert_eq!(
		status(&answer),
		501,
		"an instance with no window cannot ask"
	);
	assert_eq!(body(&answer), "{\"error\":\"a rename needs the window\"}");
}

#[test]
fn the_list_says_what_to_ask_next() {
	let broker = broker(Mode::Full);
	let mut agent = Agent::connect(&broker);
	let answer = agent.ask(json!({ "list": {} }));

	assert!(answer["patches"].is_array());
	assert!(
		answer["api"].as_str().unwrap_or_default().contains("/api"),
		"a fresh agent is not told where the routes are: {answer}"
	);
	assert!(
		answer["bridge"]["call"]
			.as_str()
			.unwrap_or_default()
			.contains("/api"),
		"a fresh agent is not told what a call looks like: {answer}"
	);

	// A request the broker does not know says how to ask properly.
	let puzzled = agent.ask(json!({ "nonsense": true }));
	assert_eq!(puzzled["error"], "unknown request");
	assert!(
		puzzled["hint"]
			.as_str()
			.unwrap_or_default()
			.contains("list")
	);
}

#[test]
fn a_published_broker_leaves_a_card_and_takes_it_back() {
	let card = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../target/bridge-card.json");
	let _ = std::fs::remove_file(&card);

	let broker = start(BrokerOptions {
		token: "secret".to_string(),
		mode: Mode::OnlineOnly,
		port: 0,
		publish: Some(card.clone()),
	})
	.expect("a broker");
	let written: Value =
		serde_json::from_str(&std::fs::read_to_string(&card).expect("the card")).expect("json");

	assert_eq!(written["token"], "secret");
	assert_eq!(written["mode"], "online-only");
	assert_eq!(
		written["address"].as_str().unwrap_or_default(),
		broker.address().to_string(),
		"the card points somewhere else"
	);

	drop(broker);

	assert!(
		!card.exists(),
		"a closed broker left an agent a stale address"
	);
}

#[test]
fn a_wrong_token_is_refused_before_the_link_is_handed_back() {
	let broker = broker(Mode::Full);
	let state = Arc::new(Mutex::new(PatchState {
		name: "Lead".to_string(),
		locked: false,
		online: true,
		summary: json!({}),
	}));
	let watched = state.clone();

	let error = match connect(
		&broker.address().to_string(),
		"wrong",
		Arc::new(move || watched.lock().expect("the state").clone()),
		Arc::new(Echo::default()),
	) {
		Ok(_) => panic!("a wrong token is not a link"),
		Err(error) => error,
	};

	// The message reaches the person who typed the token.
	assert!(error.to_string().contains("bad token"), "{error}");

	// And nothing registered: the list stays empty.
	let mut agent = Agent::connect(&broker);
	wait_until(|| agent.list().is_empty());
	assert!(agent.list().is_empty());
}

#[test]
fn a_wrong_token_is_turned_away() {
	let broker = broker(Mode::Full);
	let mut agent = Agent::connect(&broker);

	agent.token = "guess".to_string();

	let answer = agent.ask(json!({ "list": {} }));

	assert_eq!(answer["error"], "bad token");
}

/// A read grant may look and may not touch: the list and GET pass, everything
/// else comes back refused.
#[test]
fn a_read_grant_may_read_but_not_write() {
	let broker = broker(Mode::Full);
	let (_state, _host, _link) = patch(&broker, "Lead", false, true);

	let mut admin = Agent::connect(&broker);
	let granted = admin.ask(json!({ "grant": { "name": "reader", "scope": "read" } }));
	let token = granted["grant"]["token"]
		.as_str()
		.expect("a token")
		.to_string();

	let mut reader = Agent::connect_with(&broker, &token);
	let listed = reader.list();

	assert_eq!(
		listed.len(),
		1,
		"the reader cannot see the patch: {listed:?}"
	);

	let id = listed[0]["id"].as_str().expect("an id").to_string();
	let read = reader.ask(json!({ "call": { "to": id, "method": "GET", "path": "/api" } }));

	assert_eq!(status(&read), 200, "{read}");

	let write = reader.ask(json!({
		"call": { "to": id, "method": "POST", "path": "/op", "body": "" }
	}));

	assert_eq!(write["error"], "this grant is read-only");

	// The admin's own token still writes.
	let write = admin.ask(json!({
		"call": { "to": id, "method": "POST", "path": "/op", "body": "{}" }
	}));

	assert_eq!(status(&write), 200, "{write}");
}

/// Revoking a grant takes its token with it.
#[test]
fn a_revoked_grant_stops_working() {
	let broker = broker(Mode::Full);
	let mut admin = Agent::connect(&broker);

	let granted = admin.ask(json!({ "grant": { "name": "reader", "scope": "read" } }));
	let token = granted["grant"]["token"]
		.as_str()
		.expect("a token")
		.to_string();

	assert_eq!(
		admin.ask(json!({ "revoke": { "name": "reader" } }))["revoked"],
		"reader"
	);

	let mut reader = Agent::connect_with(&broker, &token);

	assert_eq!(reader.ask(json!({ "list": {} }))["error"], "bad token");
}

/// The code a broker prints is worth one grant, and one only.
#[test]
fn a_pairing_code_grants_once() {
	let broker = broker(Mode::Full);
	let code = broker.pair_code().to_string();

	let mut agent = Agent::connect_with(&broker, "");
	let granted = agent.ask(json!({
		"pair": { "code": code.to_lowercase(), "name": "claude", "scope": "read" },
	}));
	let token = granted["grant"]["token"]
		.as_str()
		.expect("a token")
		.to_string();

	assert_eq!(granted["grant"]["scope"], "read");

	// The grant works, and it is the read-only one it asked for.
	let mut used = Agent::connect_with(&broker, &token);
	let refused = used.ask(json!({ "tokens": {} }));

	assert_eq!(refused["error"], "this grant is read-only");

	// And the code is spent.
	let mut late = Agent::connect_with(&broker, "");
	let answer = late.ask(json!({
		"pair": { "code": code, "name": "late", "scope": "read" },
	}));

	assert!(
		answer["error"]
			.as_str()
			.unwrap_or("")
			.contains("no pairing code"),
		"{answer}"
	);
}

/// Two grants cannot share a name: the list has to stay readable.
#[test]
fn a_grant_needs_a_free_name() {
	let broker = broker(Mode::Full);
	let mut admin = Agent::connect(&broker);

	admin.ask(json!({ "grant": { "name": "claude", "scope": "read" } }));

	let answer = admin.ask(json!({ "grant": { "name": "claude", "scope": "full" } }));

	assert!(
		answer["error"].as_str().unwrap_or("").contains("already"),
		"{answer}"
	);
}
