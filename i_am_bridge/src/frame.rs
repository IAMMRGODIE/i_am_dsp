//! One frame per line: JSON, with bodies in base64.
//!
//! A line is easy to test by hand (`nc` and a paste), survives a broken peer
//! without desynchronising the reader, and lets a body of audio ride in the same
//! message as the call that carries it.

use std::io::{self, BufRead, Write};

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// A frame as it travels: the JSON of one message.
pub type Frame = serde_json::Value;

/// Writes one frame, newline included, and flushes it.
pub fn write_frame(writer: &mut impl Write, frame: &Frame) -> io::Result<()> {
	let mut line = serde_json::to_vec(frame)
		.map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
	line.push(b'\n');
	writer.write_all(&line)?;

	writer.flush()
}

/// Reads one frame: `None` at the end of the stream.
pub fn read_frame(reader: &mut impl BufRead) -> io::Result<Option<Frame>> {
	let mut line = String::new();

	if reader.read_line(&mut line)? == 0 {
		return Ok(None);
	}

	serde_json::from_str(line.trim())
		.map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
		.map(Some)
}

/// Whether a read error is a poll timeout rather than a dead stream.
pub fn is_timeout(error: &io::Error) -> bool {
	matches!(
		error.kind(),
		io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
	)
}

/// Encodes bytes as base64, padding included.
pub fn encode_base64(bytes: &[u8]) -> String {
	let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);

	for chunk in bytes.chunks(3) {
		let middle = chunk.get(1).copied().unwrap_or(0);
		let last = chunk.get(2).copied().unwrap_or(0);
		let bits = (u32::from(chunk[0]) << 16) | (u32::from(middle) << 8) | u32::from(last);

		out.push(ALPHABET[(bits >> 18) as usize & 63] as char);
		out.push(ALPHABET[(bits >> 12) as usize & 63] as char);
		out.push(if chunk.len() > 1 {
			ALPHABET[(bits >> 6) as usize & 63] as char
		} else {
			'='
		});
		out.push(if chunk.len() > 2 {
			ALPHABET[bits as usize & 63] as char
		} else {
			'='
		});
	}

	out
}

/// Decodes base64; `None` when a character is not part of the alphabet.
pub fn decode_base64(text: &str) -> Option<Vec<u8>> {
	let mut out = Vec::with_capacity(text.len() / 4 * 3);
	let mut bits = 0u32;
	let mut held = 0u32;

	for byte in text.bytes() {
		let value = match byte {
			b'A'..=b'Z' => byte - b'A',
			b'a'..=b'z' => byte - b'a' + 26,
			b'0'..=b'9' => byte - b'0' + 52,
			b'+' => 62,
			b'/' => 63,
			b'=' => break,
			b' ' | b'\n' | b'\r' | b'\t' => continue,
			_ => return None,
		};

		bits = (bits << 6) | u32::from(value);
		held += 6;

		if held >= 8 {
			held -= 8;
			out.push((bits >> held) as u8);
		}
	}

	Some(out)
}
