//! A broker to run beside a host, and the smallest agent that can talk to one.
//!
//! This is the binary a person installs: `cargo install --path i_am_bridge` puts
//! `i_am_broker` on their PATH, and the plugin connects out to it. Nothing here
//! needs the workspace.
//!
//! ```bash
//! broker                                    # a broker on 9400, online-only
//! broker serve --mode full --token t        # a broker anyone may write through
//! broker list                               # who is connected
//! broker call 7f3a GET /api                 # one route, answered as it comes
//! broker call 7f3a POST /op --body '{"op":"add","kind":"mod:delay","x":0,"y":600}'
//! broker rename 7f3a "Lead 2"               # ask the user for a name
//! ```
//!
//! `serve` is the default. The agent subcommands connect to a broker that is
//! already running, so one binary is both ends of the same protocol.

use std::path::PathBuf;
use std::thread;
use std::time::Duration;

use clap::{Parser, Subcommand, ValueEnum};
use i_am_bridge::{AgentLink, BrokerOptions, Mode, start};

#[derive(Parser)]
#[command(
	name = "broker",
	about = "Relay between an agent and the patcher instances inside a host",
	version
)]
struct Cli {
	/// The port to listen on, or the one an agent asks.
	#[arg(long, global = true, default_value_t = 9400)]
	port: u16,
	/// The token a patch and an agent both present. Generated for a broker.
	#[arg(long, global = true)]
	token: Option<String>,
	#[command(subcommand)]
	command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
	/// Run a broker (the default when no subcommand is given).
	Serve {
		/// Which gate the write side has.
		#[arg(long, value_enum, default_value_t = Gate::OnlineOnly)]
		mode: Gate,
		/// Where to leave the address and token for an agent to find.
		#[arg(long)]
		card: Option<PathBuf>,
	},
	/// Who is connected, and whether an agent may write to them.
	List,
	/// Call one route on one patch.
	Call {
		id: String,
		method: String,
		path: String,
		/// The request body, as text: an op's JSON, a script, a note.
		#[arg(long, default_value = "")]
		body: String,
		/// Write the answer's body here instead of printing it. A render is a wav,
		/// and printing binary to a terminal tells nobody anything.
		#[arg(long)]
		save: Option<PathBuf>,
	},
	/// Ask the user to give a patch another name.
	Rename { id: String, name: String },
}

#[derive(Clone, Copy, ValueEnum)]
enum Gate {
	/// Anything connected, locked patches aside.
	Full,
	/// Only instances whose editor window is open.
	OnlineOnly,
}

impl From<Gate> for Mode {
	fn from(gate: Gate) -> Self {
		match gate {
			Gate::Full => Self::Full,
			Gate::OnlineOnly => Self::OnlineOnly,
		}
	}
}

fn main() {
	let cli = Cli::parse();
	let token = cli.token.unwrap_or_else(token);
	let address = format!("127.0.0.1:{}", cli.port);

	match cli.command {
		None => serve(cli.port, token, Mode::OnlineOnly, None),
		Some(Command::Serve { mode, card }) => serve(cli.port, token, mode.into(), card),
		Some(Command::List) => {
			let mut agent = connect(&address, &token);
			let answer = agent
				.ask(serde_json::json!({ "list": {} }))
				.expect("a list");

			println!("{answer}");
		}
		Some(Command::Call {
			id,
			method,
			path,
			body,
			save,
		}) => {
			// A path may carry its query, as a browser writes it.
			let (path, query) = match path.split_once('?') {
				Some((path, query)) => (path.to_string(), Some(query.to_string())),
				None => (path, None),
			};
			let mut agent = connect(&address, &token);
			let answer = agent
				.call(&id, &method, &path, query.as_deref(), body.as_bytes())
				.expect("an answer");

			match save {
				Some(path) => {
					std::fs::write(&path, &answer.body).expect("the file");
					println!(
						"{} {} bytes to {}",
						answer.status,
						answer.body.len(),
						path.display()
					);
				}
				None => println!(
					"{} {}",
					answer.status,
					String::from_utf8_lossy(&answer.body)
				),
			}
		}
		Some(Command::Rename { id, name }) => {
			let mut agent = connect(&address, &token);
			let answer = agent
				.ask(serde_json::json!({ "rename": { "to": id, "name": name } }))
				.expect("an answer");

			println!("{}", answer["reply"]["status"]);
		}
	}
}

/// Runs a broker until the process is stopped.
fn serve(port: u16, token: String, mode: Mode, card: Option<PathBuf>) {
	let card = card.unwrap_or_else(i_am_bridge::default_publish_path);
	let broker = start(BrokerOptions {
		token,
		mode,
		port,
		publish: Some(card.clone()),
	})
	.expect("a broker");

	println!("broker http://{}", broker.address());
	println!("token  {}", broker.token());
	println!("mode   {mode:?}");
	match broker.published() {
		Some(path) => println!("file   {}", path.display()),
		None => println!("file   (not written: {})", card.display()),
	}

	loop {
		thread::sleep(Duration::from_secs(3600));
	}
}

/// An agent's link, with a message that says what to check.
///
/// A program a person runs should not print a backtrace because a broker is not
/// up: that is the expected state half the time.
fn connect(address: &str, token: &str) -> AgentLink {
	AgentLink::connect(address, token).unwrap_or_else(|error| {
		eprintln!(
			"{}",
			match error.kind() {
				std::io::ErrorKind::ConnectionRefused => format!(
					"no broker at {address}: is one running? its card is ~/.i_am_patch/bridge.json"
				),
				_ => format!("no broker at {address}: {error}"),
			}
		);

		std::process::exit(1);
	})
}

/// A token nobody can guess from the clock, without a random-number crate.
///
/// The obvious source -- nanoseconds since the epoch -- is a counter, not a
/// secret: two brokers started a minute apart share ten of the sixteen hex
/// digits, and the leading ones encode the year. Anyone who knows roughly when
/// one was started can walk the rest. `RandomState` is seeded by the operating
/// system, so hashing the clock through it costs one call and buys the entropy
/// the token is supposed to have.
fn token() -> String {
	use std::collections::hash_map::RandomState;
	use std::hash::BuildHasher;
	use std::time::{SystemTime, UNIX_EPOCH};

	let now = SystemTime::now()
		.duration_since(UNIX_EPOCH)
		.map(|elapsed| elapsed.as_nanos())
		.unwrap_or(0);

	format!(
		"{:016x}",
		RandomState::new().hash_one((now, std::process::id()))
	)
}

#[cfg(test)]
mod tests {
	use super::token;

	#[test]
	fn two_brokers_get_tokens_that_do_not_look_alike() {
		let first = token();
		let second = token();

		assert_eq!(first.len(), 16, "a token is sixteen hex digits: {first}");
		assert_ne!(first, second, "the clock alone would hand out twins");
	}
}
