//! The generator's CLAP and VST3 entry points.
//!
//! Its own library rather than a second class in the effect's: a VST3 bundle wraps
//! one library, and a host that lists effects and instruments apart finds a single
//! category per file.

pub use i_am_patch_product::*;

i_am_patch_product::export_generator!();
