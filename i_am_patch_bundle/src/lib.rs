//! The CLAP and VST3 entry points of the patcher effect.

pub use i_am_patch_product::*;

// The list itself lives with the products: this crate only holds the symbol.
i_am_patch_product::export_effect!();
