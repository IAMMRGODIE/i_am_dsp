//! A helper trait for report parameters change to hosts.

mod ids;
mod map;
mod meta;
mod serialize;
mod traits;
mod value;

pub use ids::{StableIdScheme, stable_parameter_id};
pub use map::ParamMap;
#[cfg(feature = "layout")]
pub use meta::{ParamLayout, ParamSize, ParamWidget};
pub use meta::{Parameter, ParameterMeta, Unit};
pub use serialize::{Paramed, from_binary, to_binary};
pub use traits::{DEFAULT_SMOOTH_MS, Parameters, Smoothed};
pub use value::{AtomicValue, SetValue, Value};

#[cfg(test)]
mod tests;
