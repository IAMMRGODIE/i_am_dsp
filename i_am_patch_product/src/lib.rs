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

/// Both products, for the .clap file: CLAP lets one library declare an effect and
/// a generator side by side, and a host lists them by their own ids.
#[macro_export]
macro_rules! export_all {
	() => {
		i_am_plugin::export_plugin!($crate::PatcherEffect, $crate::PatcherGenerator);
	};
}

/// The effect, for the bundle that holds `clap_entry` by itself.
///
/// One product per library: a VST3 bundle carries the classes of the library it
/// wraps, and a host sorts a single class into its effect list more reliably than
/// a factory it has to split in two.
#[macro_export]
macro_rules! export_effect {
	() => {
		i_am_plugin::export_plugin!($crate::PatcherEffect);
	};
}

/// The generator, the same way and in its own library.
#[macro_export]
macro_rules! export_generator {
	() => {
		i_am_plugin::export_plugin!($crate::PatcherGenerator);
	};
}
