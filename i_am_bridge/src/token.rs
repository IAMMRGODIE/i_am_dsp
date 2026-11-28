//! The broker's token: where it comes from, and how it is compared.

use subtle::ConstantTimeEq;

/// How many bytes of entropy a generated token carries.
///
/// 32 bytes is the usual answer for a bearer token: guessing one is not a matter
/// of time, and the cipher it protects does not need a longer key than that. It
/// prints as 64 hex digits.
pub const TOKEN_BYTES: usize = 32;

/// A fresh token from the operating system's generator.
///
/// The clock is not a source: nanoseconds since the epoch are a counter, so two
/// brokers started a minute apart share most of their digits and anyone who
/// knows roughly when one started can walk the rest. This asks the kernel, and a
/// failure there is not something a broker can paper over -- it refuses to run
/// rather than invent a token from the time.
///
/// # Panics
///
/// When the operating system cannot produce random bytes, which means the
/// machine has no usable entropy source at all.
pub fn fresh() -> String {
	let mut bytes = [0u8; TOKEN_BYTES];

	getrandom::fill(&mut bytes).expect("the operating system's random generator");

	bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Whether a presented token is the one this broker was started with.
///
/// Compared in constant time: a plain `==` returns at the first byte that
/// differs, so a caller timing the answer learns the token one byte at a time.
/// The length is not a secret (every generated token is the same length), so
/// that check is allowed to be quick.
pub fn matches(expected: &str, presented: &str) -> bool {
	expected.as_bytes().ct_eq(presented.as_bytes()).into()
}

#[cfg(test)]
mod tests {
	use super::{TOKEN_BYTES, fresh, matches};

	#[test]
	fn a_fresh_token_is_a_full_hand_of_hex_digits() {
		let token = fresh();

		assert_eq!(token.len(), TOKEN_BYTES * 2);
		assert!(token.chars().all(|c| c.is_ascii_hexdigit()), "{token}");
		assert_ne!(token, fresh(), "two brokers must not share a token");
	}

	#[test]
	fn only_the_same_token_matches() {
		let token = fresh();

		assert!(matches(&token, &token));
		assert!(!matches(&token, "t"));
		assert!(!matches(&token, ""));
		assert!(!matches(&token, &token[..token.len() - 1]));
	}
}
