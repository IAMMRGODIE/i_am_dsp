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

/// How many characters a pairing code has, when the dashes are dropped.
///
/// Eight characters from a 32-letter alphabet is forty bits: a code is read out
/// loud, typed once and dies with its first use, so it does not have to survive
/// the guessing a long-lived secret would.
pub const CODE_CHARS: usize = 8;

/// The alphabet a code is drawn from: no `I`, `O`, `0` or `1`, because those are
/// the pairs a person reading a code out loud gets wrong.
const CODE_ALPHABET: &[u8] = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";

/// A fresh pairing code, as four and four: `A1B2-C3D4`.
///
/// # Panics
///
/// When the operating system cannot produce random bytes, like [`fresh`].
pub fn code() -> String {
	let mut bytes = [0u8; CODE_CHARS];

	getrandom::fill(&mut bytes).expect("the operating system's random generator");

	let mut text = String::with_capacity(CODE_CHARS + 1);

	for (index, byte) in bytes.iter().enumerate() {
		if index == CODE_CHARS / 2 {
			text.push('-');
		}

		text.push(CODE_ALPHABET[*byte as usize % CODE_ALPHABET.len()] as char);
	}

	text
}

/// Whether a typed code is the one that was printed.
///
/// Case and the dashes are not part of it: a person reads `A1B2-C3D4` and may
/// type `a1b2c3d4`, and both are the same code.
pub fn code_matches(expected: &str, presented: &str) -> bool {
	let clean = |text: &str| {
		text.chars()
			.filter(|character| !character.is_whitespace() && *character != '-')
			.flat_map(char::to_uppercase)
			.collect::<String>()
	};

	matches(&clean(expected), &clean(presented))
}

#[cfg(test)]
mod tests {
	use super::{CODE_CHARS, TOKEN_BYTES, code, code_matches, fresh, matches};

	#[test]
	fn a_fresh_token_is_a_full_hand_of_hex_digits() {
		let token = fresh();

		assert_eq!(token.len(), TOKEN_BYTES * 2);
		assert!(token.chars().all(|c| c.is_ascii_hexdigit()), "{token}");
		assert_ne!(token, fresh(), "two brokers must not share a token");
	}

	#[test]
	fn a_code_is_short_and_readable() {
		let printed = code();

		assert_eq!(printed.len(), CODE_CHARS + 1, "{printed}");
		assert_eq!(
			printed
				.chars()
				.filter(|character| *character == '-')
				.count(),
			1
		);
		assert!(
			printed
				.chars()
				.all(|character| character == '-' || character.is_ascii_alphanumeric()),
			"{printed}"
		);
		assert_ne!(printed, code());
	}

	#[test]
	fn a_code_ignores_case_and_dashes() {
		let printed = code();
		let typed = printed.to_lowercase().replace('-', " ");

		assert!(code_matches(&printed, &typed));
		assert!(!code_matches(&printed, "AAAA-AAAA"));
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
