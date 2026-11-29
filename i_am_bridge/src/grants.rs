//! Who may drive the patches, and how far.

use crate::token;

/// How many named grants a broker will hand out, the admin one included.
///
/// A broker with a hundred credentials is a broker nobody is keeping track of;
/// the cap is here so a runaway agent cannot fill the list.
const MAX_GRANTS: usize = 64;

/// How far a grant may go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
	/// Reads: the list, and GET calls. Nothing that changes a patch.
	Read,
	/// Everything the gates allow: calls of any method, renames, the grants.
	Full,
}

impl Scope {
	/// The word the protocol and the command line use.
	pub fn name(self) -> &'static str {
		match self {
			Self::Read => "read",
			Self::Full => "full",
		}
	}

	/// Reads that word back, when it is one of the two.
	pub fn parse(word: &str) -> Option<Self> {
		match word {
			"read" => Some(Self::Read),
			"full" => Some(Self::Full),
			_ => None,
		}
	}
}

/// One named credential.
#[derive(Debug, Clone)]
pub struct Grant {
	/// The label a person reads in the broker's token list.
	pub name: String,
	/// What it may do.
	pub scope: Scope,
	/// The secret it presents. Handed out once, then never printed again.
	pub token: String,
}

/// The broker's grants, in the order they were handed out.
///
/// The admin grant is the one the broker was started with (or generated): it is
/// part of the list so that "who can write here" has one answer, but it cannot be
/// revoked, because it is how a person gets back in to revoke the others.
#[derive(Debug)]
pub struct Grants {
	items: Vec<Grant>,
}

impl Grants {
	/// A registry holding the admin grant and nothing else.
	pub fn new(admin: Grant) -> Self {
		Self { items: vec![admin] }
	}

	/// Every grant, without the secrets.
	pub fn list(&self) -> Vec<(String, Scope)> {
		self.items
			.iter()
			.map(|grant| (grant.name.clone(), grant.scope))
			.collect()
	}

	/// Hands out a new grant, or says why not.
	///
	/// # Errors
	///
	/// When the name is empty, taken, or the list is full.
	pub fn add(&mut self, name: &str, scope: Scope) -> Result<Grant, String> {
		let name = name.trim();

		if name.is_empty() {
			return Err("a grant needs a name".to_string());
		}

		if self.items.iter().any(|grant| grant.name == name) {
			return Err(format!(
				"there is already a grant called {name}: revoke it first"
			));
		}

		if self.items.len() >= MAX_GRANTS {
			return Err(format!("{MAX_GRANTS} grants is the limit"));
		}

		let grant = Grant {
			name: name.to_string(),
			scope,
			token: token::fresh(),
		};

		self.items.push(grant.clone());

		Ok(grant)
	}

	/// Drops one grant by name; false when there was none, or it is the admin's.
	pub fn revoke(&mut self, name: &str) -> bool {
		if self.items.first().is_some_and(|grant| grant.name == name) {
			return false;
		}

		let before = self.items.len();
		self.items.retain(|grant| grant.name != name);

		self.items.len() != before
	}

	/// The grant a presented token belongs to, if any.
	///
	/// Each comparison is constant time; a caller learns at most that its token
	/// matched one of a handful of 256-bit strings.
	pub fn authorize(&self, presented: &str) -> Option<Grant> {
		self.items
			.iter()
			.find(|grant| token::matches(&grant.token, presented))
			.cloned()
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn admin() -> Grants {
		Grants::new(Grant {
			name: "admin".to_string(),
			scope: Scope::Full,
			token: "admin-token".to_string(),
		})
	}

	#[test]
	fn a_grant_authorizes_only_its_own_token() {
		let mut grants = admin();
		let reader = grants.add("reader", Scope::Read).expect("a grant");

		assert_eq!(
			grants.authorize("admin-token").expect("the admin").name,
			"admin"
		);
		assert_eq!(
			grants.authorize(&reader.token).expect("the reader").scope,
			Scope::Read
		);
		assert!(grants.authorize("nope").is_none());
	}

	#[test]
	fn names_are_unique_and_the_admin_cannot_be_revoked() {
		let mut grants = admin();

		grants.add("reader", Scope::Read).expect("a grant");

		assert!(grants.add("reader", Scope::Full).is_err());
		assert!(grants.add(" ", Scope::Read).is_err());
		assert!(!grants.revoke("admin"), "the way back in was removed");
		assert!(grants.revoke("reader"));
		assert!(!grants.revoke("reader"));
	}

	#[test]
	fn a_revoked_token_stops_authorizing() {
		let mut grants = admin();
		let reader = grants.add("reader", Scope::Read).expect("a grant");

		grants.revoke("reader");

		assert!(grants.authorize(&reader.token).is_none());
	}
}
