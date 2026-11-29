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
//! broker token add claude                   # a read-only grant, printed once
//! broker token list                         # every grant, and its scope
//! broker token revoke claude                # take one away again
//! broker pair A1B2-C3D4 --name claude --scope read   # trade a code for a grant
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
use i_am_bridge::{AgentLink, BrokerOptions, Mode, Scope, start};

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
	/// Hand out, list and revoke the grants that may drive the broker.
	Token {
		#[command(subcommand)]
		action: TokenAction,
	},
	/// Trade the broker's one-time pairing code for a grant of your own.
	Pair {
		/// The code the broker printed: `A1B2-C3D4`, dashes optional.
		code: String,
		/// The name this grant is listed under.
		#[arg(long, default_value = "agent")]
		name: String,
		/// What it may do.
		#[arg(long, value_enum, default_value_t = ScopeArg::Read)]
		scope: ScopeArg,
		/// Write the grant to a card file instead of printing it.
		#[arg(long)]
		save: Option<PathBuf>,
	},
}

#[derive(Subcommand)]
enum TokenAction {
	/// Every grant, with its scope.
	List,
	/// Add a named grant: the token is printed once, and never again.
	Add {
		name: String,
		#[arg(long, value_enum, default_value_t = ScopeArg::Read)]
		scope: ScopeArg,
	},
	/// Drop a named grant. The admin grant cannot be revoked.
	Revoke { name: String },
}

#[derive(Clone, Copy, ValueEnum)]
enum ScopeArg {
	/// Reads: the list and GET calls.
	Read,
	/// Everything the gates allow.
	Full,
}

impl From<ScopeArg> for Scope {
	fn from(scope: ScopeArg) -> Self {
		match scope {
			ScopeArg::Read => Self::Read,
			ScopeArg::Full => Self::Full,
		}
	}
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
	let token = cli.token.unwrap_or_else(i_am_bridge::token::fresh);
	let address = format!("127.0.0.1:{}", cli.port);

	match cli.command {
		None => serve(cli.port, token, Mode::OnlineOnly, None),
		Some(Command::Serve { mode, card }) => serve(cli.port, token, mode.into(), card),
		Some(Command::List) => {
			let mut agent = connect(&address, &token);
			let answer = agent
				.ask(serde_json::json!({ "list": {} }))
				.unwrap_or_else(|error| refuse(error));

			refused(&answer);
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
				.unwrap_or_else(|error| refuse(error));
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
		Some(Command::Token { action }) => {
			let mut agent = connect(&address, &token);
			let request = match &action {
				TokenAction::List => serde_json::json!({ "tokens": {} }),
				TokenAction::Add { name, scope } => serde_json::json!({
					"grant": { "name": name, "scope": Scope::from(*scope).name() },
				}),
				TokenAction::Revoke { name } => {
					serde_json::json!({ "revoke": { "name": name } })
				}
			};
			let answer = agent.ask(request).unwrap_or_else(|error| refuse(error));

			refused(&answer);

			match answer.get("tokens").and_then(|tokens| tokens.as_array()) {
				Some(tokens) => {
					for token in tokens {
						println!(
							"{:<12} {}",
							token["name"].as_str().unwrap_or(""),
							token["scope"].as_str().unwrap_or("")
						);
					}
				}
				None => println!("{answer}"),
			}
		}
		Some(Command::Pair {
			code,
			name,
			scope,
			save,
		}) => {
			let mut agent = connect(&address, "");
			let answer = agent
				.ask(serde_json::json!({
					"pair": { "code": code, "name": name, "scope": Scope::from(scope).name() },
				}))
				.unwrap_or_else(|error| refuse(error));

			refused(&answer);

			let grant = &answer["grant"];
			let token = grant["token"].as_str().unwrap_or_default();
			let name = grant["name"].as_str().unwrap_or_default();
			let scope = grant["scope"].as_str().unwrap_or_default();

			match save {
				Some(path) => {
					let card = serde_json::json!({
						"address": address,
						"token": token,
						"name": name,
						"scope": scope,
					})
					.to_string();

					std::fs::write(&path, card).expect("the card");

					println!("file   {}", path.display());
					println!("name   {name} ({scope})");
				}
				None => {
					println!("name   {name}");
					println!("scope  {scope}");
					println!("token  {token}");
				}
			}
		}
		Some(Command::Rename { id, name }) => {
			let mut agent = connect(&address, &token);
			let answer = agent
				.ask(serde_json::json!({ "rename": { "to": id, "name": name } }))
				.expect("an answer");

			refused(&answer);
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
	println!("pair   {}  (one use, ten minutes)", broker.pair_code());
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
/// A broker that turns the token down says so once, and this is a failure: a
/// script asking about patches should not carry on as if it had an answer.
fn refused(answer: &serde_json::Value) {
	if let Some(error) = answer.get("error").and_then(|error| error.as_str()) {
		refuse(std::io::Error::other(error.to_string()));
	}
}

/// The same, for a link that already turned the refusal into an error.
fn refuse(error: std::io::Error) -> ! {
	eprintln!("the broker said: {error}");

	std::process::exit(1);
}
