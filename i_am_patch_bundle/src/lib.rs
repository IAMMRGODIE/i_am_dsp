//! The CLAP and VST3 entry points of the patcher effect.

pub use i_am_patch_product::*;

// The list itself lives with the products: this crate only holds the symbol.
//
// CLAP carries the pair in one file; the VST3 build takes one product at a time,
// because the VST3 entry turns each CLAP plugin in the library into a class and a
// host cannot tell two classes of one category apart.
#[cfg(all(feature = "effect-only", feature = "generator-only"))]
compile_error!("effect-only and generator-only pick one product each; enable at most one");

#[cfg(not(any(feature = "effect-only", feature = "generator-only")))]
i_am_patch_product::export_all!();

#[cfg(all(feature = "effect-only", not(feature = "generator-only")))]
i_am_patch_product::export_effect!();

#[cfg(all(feature = "generator-only", not(feature = "effect-only")))]
i_am_patch_product::export_generator!();
