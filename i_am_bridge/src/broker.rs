//! The broker: a registry of connected instances, and a relay for agents.
//!
//! It knows nothing about patches. A request is forwarded as it arrived, and an
//! answer is handed back as it came; what the broker adds is the token, the
//! gates and the list of who is here.

use std::collections::HashMap;
use std::io::{self, BufReader};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde_json::{Value, json};

use crate::frame::{decode_base64, encode_base64, read_frame, write_frame};
use crate::{Answer, PatchState};

/// How long an agent's call waits for the instance before it is given up on.
const CALL_TIMEOUT: Duration = Duration::from_secs(20);
/// How many instances the broker remembers after they disconnect.
const RECENT: usize = 32;

/// Which instances an agent may write to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
	/// Anything connected, locked patches aside.
	Full,
	/// Only instances whose editor window is open.
	OnlineOnly,
}

/// What the broker needs to know before it starts.
#[derive(Debug, Clone)]
pub struct BrokerOptions {
	/// The secret a patch and an agent both present.
	pub token: String,
	/// Which gate the write side has.
	pub mode: Mode,
	/// The port to listen on. Zero asks the system for one, which is what a test
	/// wants; a person starting a broker wants the address to stay put.
	pub port: u16,
	/// Where to leave the address and token, or `None` to tell nobody.
	///
	/// The list and `/api` answer questions, but an agent needs somewhere to send
	/// the first one: this file is that somewhere. See [`default_publish_path`].
	pub publish: Option<std::path::PathBuf>,
}

/// Where a broker publishes itself unless the caller says otherwise:
/// `~/.i_am_patch/bridge.json`.
///
/// The user's own directory, with the token in it: the same trust the token
/// already assumes, which is that anyone on this machine who can read it can
/// drive an unlocked patch.
pub fn default_publish_path() -> std::path::PathBuf {
	let home = std::env::var_os("USERPROFILE")
		.or_else(|| std::env::var_os("HOME"))
		.map(std::path::PathBuf::from)
		.unwrap_or_default();

	home.join(".i_am_patch").join("bridge.json")
}

/// A running broker. Dropping it stops the listener.
pub struct Broker {
	address: SocketAddr,
	token: String,
	stop: Arc<AtomicBool>,
	thread: Option<JoinHandle<()>>,
	/// The file this broker announced itself in, if it announced at all.
	published: Option<std::path::PathBuf>,
}

impl Broker {
	/// The address it listens on: `127.0.0.1` and the port it was given.
	pub fn address(&self) -> SocketAddr {
		self.address
	}

	/// The token a patch or an agent has to present.
	pub fn token(&self) -> &str {
		&self.token
	}

	/// Where this broker announced itself, when it managed to.
	///
	/// A directory the process cannot write to is not a reason to refuse to be a
	/// broker, so a failed write is reported here rather than returned as an error.
	pub fn published(&self) -> Option<&std::path::Path> {
		self.published.as_deref()
	}

	/// Stops the listener, and waits for it to unwind.
	pub fn stop(mut self) {
		self.shut();
	}

	fn shut(&mut self) {
		self.stop.store(true, Ordering::Relaxed);

		if let Some(thread) = self.thread.take() {
			let _ = thread.join();
		}

		// A stale announcement would send an agent to a port nobody is on.
		if let Some(path) = self.published.take() {
			let _ = std::fs::remove_file(path);
		}
	}
}

impl Drop for Broker {
	fn drop(&mut self) {
		self.shut();
	}
}

/// What every connection shares.
struct Shared {
	patches: Mutex<HashMap<String, Patch>>,
	recent: Mutex<Vec<(String, PatchState)>>,
	mode: Mode,
}

/// One connected instance.
struct Patch {
	state: PatchState,
	frames: Sender<Value>,
	waiting: Arc<Mutex<HashMap<u64, Sender<Answer>>>>,
	next: Arc<AtomicU64>,
	/// One call at a time per instance: an answer is matched by number, and a
	/// second call in flight would need a queue to stay in order.
	one: Arc<Mutex<()>>,
}

impl Patch {
	fn handle(&self) -> Handle {
		Handle {
			frames: self.frames.clone(),
			waiting: self.waiting.clone(),
			next: self.next.clone(),
			one: self.one.clone(),
		}
	}
}

/// The parts of a patch a call needs, cloned out so the registry is not held
/// while the answer is waited for.
struct Handle {
	frames: Sender<Value>,
	waiting: Arc<Mutex<HashMap<u64, Sender<Answer>>>>,
	next: Arc<AtomicU64>,
	one: Arc<Mutex<()>>,
}

/// Starts a broker on `127.0.0.1`, on a port the system picks.
///
/// # Errors
///
/// Fails when the listener cannot bind, which is the only thing that can go
/// wrong before there is a connection.
pub fn start(options: BrokerOptions) -> io::Result<Broker> {
	let listener = TcpListener::bind(("127.0.0.1", options.port))?;
	let address = listener.local_addr()?;
	listener.set_nonblocking(true)?;

	let shared = Arc::new(Shared {
		patches: Mutex::new(HashMap::new()),
		recent: Mutex::new(Vec::new()),
		mode: options.mode,
	});
	let stop = Arc::new(AtomicBool::new(false));
	let flag = stop.clone();
	let token = options.token.clone();
	let accept = shared.clone();

	let thread = thread::spawn(move || {
		let mut next = 0u64;

		while !flag.load(Ordering::Relaxed) {
			match listener.accept() {
				Ok((stream, _)) => {
					// Windows hands an accepted socket the listener's non-blocking
					// flag: a read on one returns `WouldBlock` before the peer has
					// said anything, which looks exactly like a dead link.
					let _ = stream.set_nonblocking(false);
					let id = format!("{:04x}", next);
					next += 1;
					let shared = accept.clone();
					let token = token.clone();

					thread::spawn(move || answer(stream, shared, token, id));
				}
				Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
					thread::sleep(Duration::from_millis(20));
				}
				Err(_) => break,
			}
		}
	});

	let published = options.publish.and_then(|path| {
		let announcement = json!({
			"address": address.to_string(),
			"token": options.token,
			"mode": match options.mode {
				Mode::Full => "full",
				Mode::OnlineOnly => "online-only",
			},
			"pid": std::process::id(),
		})
		.to_string();

		if let Some(parent) = path.parent() {
			let _ = std::fs::create_dir_all(parent);
		}

		std::fs::write(&path, announcement).ok()?;

		#[cfg(unix)]
		{
			use std::os::unix::fs::PermissionsExt;

			let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
		}

		Some(path)
	});

	Ok(Broker {
		address,
		token: options.token,
		stop,
		thread: Some(thread),
		published,
	})
}

/// Takes one connection as far as it goes: a patch, or an agent.
fn answer(stream: TcpStream, shared: Arc<Shared>, token: String, id: String) {
	let Ok(writer) = stream.try_clone() else {
		return;
	};
	let mut reader = BufReader::new(stream);
	let Ok(Some(first)) = read_frame(&mut reader) else {
		return;
	};

	if first.get("hello").is_some() {
		serve_patch(first, reader, writer, shared, token, id);
	} else {
		serve_agent(first, reader, writer, shared, token);
	}
}

/// A patch: registered, then a reader for its answers and a writer for its calls.
fn serve_patch(
	hello: Value,
	mut reader: BufReader<TcpStream>,
	mut writer: TcpStream,
	shared: Arc<Shared>,
	token: String,
	id: String,
) {
	if !crate::token::matches(&token, hello["hello"]["token"].as_str().unwrap_or("")) {
		let _ = write_frame(&mut writer, &json!({ "close": "bad token" }));
		return;
	}

	let state = state_of(&hello["hello"]);
	let (frames, queue) = mpsc::channel::<Value>();
	let waiting: Arc<Mutex<HashMap<u64, Sender<Answer>>>> = Arc::new(Mutex::new(HashMap::new()));
	let Ok(mut out) = writer.try_clone() else {
		return;
	};

	// A writer thread, so a slow socket cannot stall the reader below.
	thread::spawn(move || {
		for frame in queue {
			if write_frame(&mut out, &frame).is_err() {
				break;
			}
		}
	});

	shared.patches.lock().expect("the patch registry").insert(
		id.clone(),
		Patch {
			state: state.clone(),
			frames,
			waiting: waiting.clone(),
			next: Arc::new(AtomicU64::new(0)),
			one: Arc::new(Mutex::new(())),
		},
	);
	let _ = write_frame(&mut writer, &json!({ "welcome": { "id": id } }));

	let mut last = state;

	while let Ok(Some(frame)) = read_frame(&mut reader) {
		if let Some(answer) = frame.get("reply") {
			let number = answer["n"].as_u64().unwrap_or(0);
			let reply = Answer {
				status: answer["status"].as_u64().unwrap_or(0) as u16,
				content_type: answer["content_type"].as_str().unwrap_or("").to_string(),
				body: answer["body"]
					.as_str()
					.and_then(decode_base64)
					.unwrap_or_default(),
			};

			if let Some(waiter) = waiting.lock().expect("the waiting calls").remove(&number) {
				let _ = waiter.send(reply);
			}
		} else if let Some(state) = frame.get("state") {
			last = state_of(state);

			if let Some(patch) = shared
				.patches
				.lock()
				.expect("the patch registry")
				.get_mut(&id)
			{
				patch.state = last.clone();
			}
		}
	}

	shared
		.patches
		.lock()
		.expect("the patch registry")
		.remove(&id);

	let mut recent = shared.recent.lock().expect("the recent list");
	recent.insert(0, (id, last));
	recent.truncate(RECENT);
}

/// An agent: one request per frame, answered in place.
fn serve_agent(
	first: Value,
	mut reader: BufReader<TcpStream>,
	mut writer: TcpStream,
	shared: Arc<Shared>,
	token: String,
) {
	let mut pending = Some(first);

	loop {
		let frame = match pending.take() {
			Some(frame) => frame,
			None => match read_frame(&mut reader) {
				Ok(Some(frame)) => frame,
				_ => return,
			},
		};

		if !crate::token::matches(&token, frame["token"].as_str().unwrap_or("")) {
			let _ = write_frame(&mut writer, &json!({ "error": "bad token" }));
			return;
		}

		let reply = if frame.get("list").is_some() {
			list(&shared)
		} else if let Some(request) = frame.get("call") {
			call(&shared, request)
		} else if let Some(request) = frame.get("rename") {
			rename(&shared, request)
		} else {
			json!({
				"error": "unknown request",
				"hint": "send {\"token\": T, \"list\": {}}",
			})
		};

		if write_frame(&mut writer, &reply).is_err() {
			return;
		}
	}
}

/// Who is here, and whether an agent may write to them.
fn list(shared: &Shared) -> Value {
	let patches = shared.patches.lock().expect("the patch registry");
	let mut entries: Vec<Value> = patches
		.iter()
		.map(|(id, patch)| entry(id, &patch.state, shared.mode, true))
		.collect();

	entries.sort_by(|left, right| {
		left["id"]
			.as_str()
			.unwrap_or("")
			.cmp(right["id"].as_str().unwrap_or(""))
	});

	entries.extend(
		shared
			.recent
			.lock()
			.expect("the recent list")
			.iter()
			.map(|(id, state)| {
				// It is gone, whatever it last said about its window.
				let mut state = state.clone();
				state.online = false;

				entry(id, &state, shared.mode, false)
			}),
	);

	// An agent that has only just connected needs to know what to ask next, and
	// what the frames around these answers look like. Both are here rather than in
	// a document nobody reads.
	json!({
		"patches": entries,
		"api": "every patch answers GET /api: its routes, its ops and its text grammar",
		"bridge": {
			"version": 1,
			"list": "{\"token\": T, \"list\": {}}",
			"call": "{\"token\": T, \"call\": {\"to\": ID, \"method\": \"GET\", \"path\": \"/api\"}}",
			"rename": "{\"token\": T, \"rename\": {\"to\": ID, \"name\": \"Lead\"}}",
		}
	})
}

/// One patch as the list shows it: the gates resolved, so an agent does not have
/// to guess why a write would be refused.
fn entry(id: &str, state: &PatchState, mode: Mode, connected: bool) -> Value {
	let why = refusal(state, mode, connected);

	json!({
		"id": id,
		"name": state.name,
		"locked": state.locked,
		"online": state.online,
		"writable": why.is_none(),
		"why": why,
		"summary": state.summary,
	})
}

/// Why a write would be turned away, if it would.
///
/// A departed instance is refused before any gate is consulted: it is gone, and
/// `writable` on a list entry has to say so even in `full` mode.
fn refusal(state: &PatchState, mode: Mode, connected: bool) -> Option<&'static str> {
	if state.locked {
		Some("locked")
	} else if !connected || (mode == Mode::OnlineOnly && !state.online) {
		Some("offline")
	} else {
		None
	}
}

/// Forwards one call and waits for its answer.
fn call(shared: &Shared, call: &Value) -> Value {
	let to = call["to"].as_str().unwrap_or_default();
	let method = call["method"].as_str().unwrap_or("GET").to_uppercase();
	// A read is always forwarded: the gates are about writes.
	let write = method != "GET";

	let handle = {
		let patches = shared.patches.lock().expect("the patch registry");
		let Some(patch) = patches.get(to) else {
			return refusal_answer(410, "offline");
		};

		if write && let Some(why) = refusal(&patch.state, shared.mode, true) {
			return refusal_answer(if why == "locked" { 423 } else { 410 }, why);
		}

		patch.handle()
	};

	let answer = relay(&handle, |number| {
		json!({
			"call": {
				"n": number,
				"method": method,
				"path": call["path"].as_str().unwrap_or("/"),
				"query": call["query"].as_str(),
				"body": encode_base64(&call["body"].as_str().and_then(decode_base64).unwrap_or_default()),
			},
		})
	});

	wrapped(&answer)
}

/// Sends one frame to an instance and returns its answer.
///
/// One request at a time per instance: the guard is held across the wait, so the
/// numbers cannot overtake each other and a second agent waits its turn.
fn relay(handle: &Handle, frame: impl FnOnce(u64) -> Value) -> Answer {
	let number = handle.next.fetch_add(1, Ordering::Relaxed);
	let (sender, receiver) = mpsc::channel();
	let _one = handle.one.lock().expect("the call lock");

	handle
		.waiting
		.lock()
		.expect("the waiting calls")
		.insert(number, sender);

	if handle.frames.send(frame(number)).is_err() {
		handle
			.waiting
			.lock()
			.expect("the waiting calls")
			.remove(&number);

		return Answer::error(410, "offline");
	}

	match receiver.recv_timeout(CALL_TIMEOUT) {
		Ok(answer) => answer,
		Err(RecvTimeoutError::Timeout) => {
			handle
				.waiting
				.lock()
				.expect("the waiting calls")
				.remove(&number);

			Answer::error(504, "timeout")
		}
		Err(RecvTimeoutError::Disconnected) => Answer::error(410, "offline"),
	}
}

/// An answer as the agent's frame, with its body in base64.
fn wrapped(answer: &Answer) -> Value {
	json!({
		"reply": {
			"status": answer.status,
			"content_type": answer.content_type,
			"body": encode_base64(&answer.body),
		}
	})
}

/// A rename an agent asked for: the instance decides, because the user does.
fn rename(shared: &Shared, rename: &Value) -> Value {
	let to = rename["to"].as_str().unwrap_or_default();
	let handle = {
		let patches = shared.patches.lock().expect("the patch registry");
		let Some(patch) = patches.get(to) else {
			return refusal_answer(410, "offline");
		};

		patch.handle()
	};

	let name = rename["name"].as_str().unwrap_or_default().to_string();
	let answer = relay(
		&handle,
		|number| json!({ "rename": { "n": number, "name": name } }),
	);

	wrapped(&answer)
}

/// An answer with a status and nothing else, as the JSON a caller can read.
fn refusal_answer(status: u16, message: &str) -> Value {
	json!({ "reply": { "status": status, "content_type": "application/json", "body": encode_base64(json!({ "error": message }).to_string().as_bytes()) } })
}

/// The instance's state out of a hello or a state frame.
fn state_of(frame: &Value) -> PatchState {
	PatchState {
		name: frame["name"].as_str().unwrap_or("patch").to_string(),
		locked: frame["locked"].as_bool().unwrap_or(false),
		online: frame["online"].as_bool().unwrap_or(false),
		summary: frame["summary"].clone(),
	}
}
