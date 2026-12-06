//! The CLAP and VST3 entry points of the patcher effect.

pub use i_am_patch_product::*;

// The list itself lives with the products: this crate only holds the symbol.
//
// CLAP carries the pair in one file; the VST3 build takes one product at a time,
// because the VST3 entry turns each CLAP plugin in the library into a class and a
// host cannot tell two classes of one category apart.
#[cfg(not(feature = "effect-only"))]
i_am_patch_product::export_all!();

#[cfg(feature = "effect-only")]
i_am_patch_product::export_effect!();
