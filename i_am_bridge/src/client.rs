//! The instance side: connects out to the broker and answers what it is asked.

use std::io::{self, BufReader};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde_json::{Value, json};

use crate::frame::{decode_base64, encode_base64, is_timeout, read_frame, write_frame};
use crate::{Answer, Call, PatchState};

/// How often an idle link looks at its own state for a change to push.
const POLL: Duration = Duration::from_millis(200);

/// What an instance answers: its route table, behind whatever doors it keeps.
pub trait Host: Send + Sync + 'static {
	/// Answers one call. The bridge applies the lock before this is reached, so
	/// a host only has to route.
	fn call(&self, call: Call) -> Answer;

	/// A rename an agent asked for.
	///
	/// The name is the user's: an instance answers by asking them, so the default
	/// says it needs the window rather than renaming behind their back.
	fn rename(&self, name: &str) -> Answer {
		let _ = name;

		Answer::error(501, "a rename needs the window")
	}
}

/// Reads the instance's state as it is right now: the name, the lock, whether a
/// window is open, and whatever summary it wants listed.
///
/// A closure rather than a value: the summary is the graph's, and the lock moves
/// under the user's hand, so the link asks instead of remembering.
pub type StateFn = dyn Fn() -> PatchState + Send + Sync;

/// A connected instance. Dropping it disconnects.
pub struct PatchConnection {
	stop: Arc<AtomicBool>,
	id: Arc<Mutex<Option<String>>>,
	thread: Option<JoinHandle<()>>,
}

impl PatchConnection {
	/// Disconnects and waits for the link to unwind.
	pub fn close(mut self) {
		self.shut();
	}

	/// The id the broker gave this instance, once it has said hello.
	pub fn id(&self) -> Option<String> {
		self.id.lock().ok().and_then(|id| id.clone())
	}

	fn shut(&mut self) {
		self.stop.store(true, Ordering::Relaxed);

		if let Some(thread) = self.thread.take() {
			let _ = thread.join();
		}
	}
}

impl Drop for PatchConnection {
	fn drop(&mut self) {
		self.shut();
	}
}

/// Connects an instance to a broker and answers for it until the link ends.
///
/// The state is shared rather than sent: a lock the user flips in the window and
/// a window that opens or closes both change it, and the link pushes whatever it
/// finds. That is what keeps the broker's list honest without asking anyone.
pub fn connect(
	address: &str,
	token: &str,
	state: Arc<StateFn>,
	host: Arc<dyn Host>,
) -> io::Result<PatchConnection> {
	let stream = TcpStream::connect(address)?;
	stream.set_nodelay(true)?;
	// The read waits for a frame or for the poll below, whichever comes first.
	stream.set_read_timeout(Some(POLL))?;

	let mut writer = stream.try_clone()?;
	let mut reader = BufReader::new(stream);
	let first = state();

	write_frame(
		&mut writer,
		&json!({
			"hello": {
				"token": token,
				"api": 1,
				"name": first.name,
				"locked": first.locked,
				"online": first.online,
				"summary": first.summary,
			},
		}),
	)?;

	let stop = Arc::new(AtomicBool::new(false));
	let flag = stop.clone();
	let id: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
	let assigned = id.clone();
	let thread = thread::spawn(move || {
		let mut last = first;
		let mut writer = writer;

		while !flag.load(Ordering::Relaxed) {
			match read_frame(&mut reader) {
				Ok(Some(frame)) => {
					if !answer(&frame, &*host, &*state, &assigned, &mut writer) {
						break;
					}
				}
				Ok(None) => break,
				Err(error) if is_timeout(&error) => {}
				Err(_) => break,
			}

			let now = state();

			if now != last {
				let pushed = json!({
					"state": {
						"name": now.name,
						"locked": now.locked,
						"online": now.online,
						"summary": now.summary,
					},
				});

				if write_frame(&mut writer, &pushed).is_err() {
					break;
				}

				last = now;
			}
		}
	});

	Ok(PatchConnection {
		stop,
		id,
		thread: Some(thread),
	})
}

/// Answers one frame; false when the link is done.
fn answer(
	frame: &Value,
	host: &dyn Host,
	state: &StateFn,
	id: &Mutex<Option<String>>,
	writer: &mut TcpStream,
) -> bool {
	if let Some(welcome) = frame.get("welcome") {
		if let Some(given) = welcome["id"].as_str()
			&& let Ok(mut slot) = id.lock()
		{
			*slot = Some(given.to_string());
		}

		return true;
	}

	if let Some(call) = frame.get("call") {
		let number = call["n"].as_u64().unwrap_or(0);
		let request = Call {
			method: call["method"].as_str().unwrap_or("GET").to_string(),
			path: call["path"].as_str().unwrap_or("/").to_string(),
			query: call["query"].as_str().map(str::to_string),
			body: call["body"]
				.as_str()
				.and_then(decode_base64)
				.unwrap_or_default(),
		};
		// The lock is the instance's to keep. A broker that is old, replaced or
		// lying must not be able to lift it, so the check is here and not there.
		let locked = state().locked;
		let response = if locked && request.method != "GET" {
			Answer::error(423, "locked")
		} else {
			host.call(request)
		};

		return write_frame(writer, &reply(number, &response)).is_ok();
	}

	if let Some(rename) = frame.get("rename") {
		let number = rename["n"].as_u64().unwrap_or(0);
		let response = host.rename(rename["name"].as_str().unwrap_or_default());

		return write_frame(writer, &reply(number, &response)).is_ok();
	}

	true
}

/// One answer on the wire, numbered so the caller can match it.
fn reply(number: u64, answer: &Answer) -> Value {
	json!({
		"reply": {
			"n": number,
			"status": answer.status,
			"content_type": answer.content_type,
			"body": encode_base64(&answer.body),
		}
	})
}
