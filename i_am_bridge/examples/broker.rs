//! A broker to run beside a host, and the smallest agent that can talk to one.
//!
//! cargo run -p i_am_bridge --example broker -- [--port N] [--token T] [--mode full|online-only]
//! cargo run -p i_am_bridge --example broker -- --list [--port N] [--token T]
//! cargo run -p i_am_bridge --example broker -- --call ID METHOD PATH [--body TEXT] [--port N] [--token T]
//!
//! The second and third forms are an agent: they connect to a broker that is
//! already running and ask it one thing, which is enough to check that a patch
//! found the broker and that a route answers through it.

use std::thread;
use std::time::Duration;

use i_am_bridge::{AgentLink, BrokerOptions, Mode, start};

fn main() {
	let mut port = 9400u16;
	let mut token = String::new();
	let mut mode = Mode::OnlineOnly;
	let mut list = false;
	let mut call: Option<(String, String, String)> = None;
	let mut rename: Option<(String, String)> = None;
	let mut body = String::new();
	let mut card: Option<String> = None;
	let mut args = std::env::args().skip(1);

	while let Some(arg) = args.next() {
		match arg.as_str() {
			"--port" => {
				port = args
					.next()
					.and_then(|value| value.parse().ok())
					.unwrap_or(port)
			}
			"--token" => token = args.next().unwrap_or_default(),
			"--mode" => {
				mode = match args.next().as_deref() {
					Some("full") => Mode::Full,
					_ => Mode::OnlineOnly,
				}
			}
			"--list" => list = true,
			"--card" => card = args.next(),
			"--call" => {
				let id = args.next().unwrap_or_default();
				let method = args.next().unwrap_or_else(|| "GET".to_string());
				let path = args.next().unwrap_or_else(|| "/patch".to_string());

				call = Some((id, method, path));
			}
			"--rename" => {
				let id = args.next().unwrap_or_default();
				let name = args.next().unwrap_or_default();

				rename = Some((id, name));
			}
			"--body" => body = args.next().unwrap_or_default(),
			other => eprintln!("ignoring {other}"),
		}
	}

	let token = if token.is_empty() {
		format!(
			"{:08x}",
			std::time::SystemTime::now()
				.duration_since(std::time::UNIX_EPOCH)
				.map(|elapsed| elapsed.as_nanos())
				.unwrap_or(0) as u64
				& 0xffff_ffff
		)
	} else {
		token
	};

	// An agent asks one question and leaves; a broker stays up.
	if list || call.is_some() || rename.is_some() {
		let address = format!("127.0.0.1:{port}");
		let mut agent = AgentLink::connect(&address, &token).expect("the broker");

		if list {
			// The whole answer, not just the patches: it says what to ask next.
			println!(
				"{}",
				agent
					.ask(serde_json::json!({ "list": {} }))
					.expect("a list")
			);

			return;
		}

		if let Some((id, name)) = rename {
			let answer = agent
				.ask(serde_json::json!({ "rename": { "to": id, "name": name } }))
				.expect("an answer");

			println!("{}", answer["reply"]["status"]);

			return;
		}

		let (id, method, path) = call.expect("a call");
		let answer = agent
			.call(&id, &method, &path, None, body.as_bytes())
			.expect("an answer");
		println!(
			"{} {}",
			answer.status,
			String::from_utf8_lossy(&answer.body)
		);

		return;
	}

	// An agent cannot guess an address, so the broker leaves one behind.
	let published = card
		.map(std::path::PathBuf::from)
		.unwrap_or_else(i_am_bridge::default_publish_path);
	let broker = start(BrokerOptions {
		token,
		mode,
		port,
		publish: Some(published.clone()),
	})
	.expect("a broker");

	println!("broker http://{}", broker.address());
	println!("token  {}", broker.token());
	println!("mode   {mode:?}");
	match broker.published() {
		Some(path) => println!("file   {}", path.display()),
		None => println!("file   (not written: {})", published.display()),
	}

	loop {
		thread::sleep(Duration::from_secs(3600));
	}
}
