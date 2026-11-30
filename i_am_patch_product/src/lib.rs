//! The patcher products: the graph engine behind a host and a page.
//!
//! `i_am_patch` is the library; this crate is the two products a host loads.
//! They share everything but the boundary: the effect takes audio in, the
//! generator does not.

pub mod bridge;
pub mod patcher;
pub mod prefs;
pub mod save;
pub mod shared;
pub mod web;

pub use patcher::{PatcherEffect, PatcherGenerator, SIZE};

/// Every product this crate exports, for the bundle crate that holds `clap_entry`.
///
/// The list lives here, next to the registrations, so adding a product is one
/// edit; the bundle stays separate because `clap_entry` is a global symbol and
/// this crate can be linked into another plug-in.
#[macro_export]
macro_rules! export_all {
	() => {
		i_am_plugin::export_plugin!($crate::PatcherEffect, $crate::PatcherGenerator);
	};
}
