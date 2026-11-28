//! The agent's side: one request, one answer, on one connection.

use std::io::{self, BufReader};
use std::net::TcpStream;

use serde_json::{Value, json};

use crate::Answer;
use crate::frame::{decode_base64, encode_base64, read_frame, write_frame};

/// A connection to a broker, as an agent.
pub struct AgentLink {
	stream: TcpStream,
	reader: BufReader<TcpStream>,
	token: String,
}

impl AgentLink {
	/// Connects to a broker.
	pub fn connect(address: &str, token: &str) -> io::Result<Self> {
		let stream = TcpStream::connect(address)?;
		stream.set_nodelay(true)?;
		let reader = BufReader::new(stream.try_clone()?);

		Ok(Self {
			stream,
			reader,
			token: token.to_string(),
		})
	}

	/// Sends one request and reads the answer, verbatim: the broker's own shape.
	pub fn ask(&mut self, mut request: Value) -> io::Result<Value> {
		request["token"] = json!(self.token);
		write_frame(&mut self.stream, &request)?;

		read_frame(&mut self.reader)?.ok_or_else(|| {
			io::Error::new(io::ErrorKind::UnexpectedEof, "the broker closed the link")
		})
	}

	/// Who is connected, in the broker's own words: id, name, gates, summary.
	pub fn list(&mut self) -> io::Result<Vec<Value>> {
		let answer = checked(self.ask(json!({ "list": {} }))?)?;

		Ok(answer["patches"].as_array().cloned().unwrap_or_default())
	}

	/// The answer, or the broker's refusal as an error.
	///
	/// A wrong token, an unknown patch or a misspelled request comes back as
	/// `{"error": "…"}` with no `patches` and no `reply`: decoding that as an
	/// empty list or a zero status hides the one thing worth reading.
	/// One call to one instance, decoded into an [`Answer`].
	pub fn call(
		&mut self,
		to: &str,
		method: &str,
		path: &str,
		query: Option<&str>,
		body: &[u8],
	) -> io::Result<Answer> {
		let answer = self.ask(json!({
			"call": {
				"to": to,
				"method": method,
				"path": path,
				"query": query,
				"body": encode_base64(body),
			}
		}))?;
		let answer = checked(answer)?;
		let reply = &answer["reply"];

		Ok(Answer {
			status: reply["status"].as_u64().unwrap_or(0) as u16,
			content_type: reply["content_type"].as_str().unwrap_or("").to_string(),
			body: reply["body"]
				.as_str()
				.and_then(decode_base64)
				.unwrap_or_default(),
		})
	}
}

/// The answer, or the broker's refusal as an error.
///
/// A wrong token or an unknown patch comes back as `{"error": "…"}` with no
/// `patches` and no `reply`: decoding that as an empty list or a zero status
/// hides the one thing worth reading.
fn checked(answer: Value) -> io::Result<Value> {
	if let Some(error) = answer.get("error").and_then(|error| error.as_str()) {
		return Err(io::Error::other(error.to_string()));
	}

	Ok(answer)
}
