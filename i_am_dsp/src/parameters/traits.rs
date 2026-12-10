//! The Parameters trait and its implementations.

use super::*;

use rustfft::num_complex::Complex;

/// One parameter a wrapper ramps between blocks, with how long the ramp takes.
///
/// The wrapper owns the ramp; the DSP reads a plain number out of the same atomic
/// either way, so naming a parameter here changes nothing above it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Smoothed {
	/// The identifier of the parameter, as [`Parameters`] declares it.
	pub identifier: &'static str,
	/// How long a jump to a new value takes, in milliseconds.
	///
	/// A block is one step of this ramp, so the time is rounded to whole blocks: at
	/// 48 kHz and 64 frames per block, 20 ms is fifteen steps. Zero (or a negative
	/// number) means no smoothing for this parameter.
	pub time_ms: f32,
}

impl Smoothed {
	/// A smoothed parameter with its ramp time, in milliseconds.
	pub const fn new(identifier: &'static str, time_ms: f32) -> Self {
		Self {
			identifier,
			time_ms,
		}
	}
}

/// How long a parameter that declared a knob or a slider is ramped, unless it
/// says otherwise with `#[smooth(ms = ..)]`.
///
/// Five milliseconds is short enough to arrive with the end of a drag, and long
/// enough to spread a block-rate automation step over the whole block instead of
/// one sample of it.
pub const DEFAULT_SMOOTH_MS: f32 = 5.0;

/// A helper trait for report parameters change to hosts.
pub trait Parameters {
	/// Returns a list of parameters with their current values.
	fn get_parameters(&self) -> Vec<Parameter>;

	/// How many parameters [`Self::get_parameters`] would return.
	///
	/// A caller about to collect the list reserves with this, so the default
	/// answers by building the list once; an implementation that knows the answer
	/// says it without one.
	fn param_count(&self) -> usize {
		self.get_parameters().len()
	}
	/// Sets the value of a parameter, will return false if identifier is not found.
	///
	/// Host should call this method to update the value and make sure the value is within the valid range.
	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool;

	/// The parameters a wrapper should ramp between blocks, with their ramp times.
	///
	/// A VST3 host behind `clap-wrapper` reports automation once per block: the shim
	/// keeps the block's last point and drops the rest, so a ramp drawn in the host's
	/// automation lane arrives as a staircase, and a step in a gain or a cutoff is
	/// audible as a click. Walking the value over the ramp time removes the step.
	///
	/// The cost is that the parameter arrives a moment late, which is why this is a
	/// list rather than "everything": a waveform choice must not lag behind the click
	/// that made it. The derive builds the list from `#[smooth(ms = ..)]`, gives a
	/// `widget = knob` or `widget = slider` field [`DEFAULT_SMOOTH_MS`], and leaves
	/// every other parameter out unless it asks.
	fn smoothed(&self) -> &'static [Smoothed] {
		&[]
	}

	/// Sets the value of a parameter by index, will return false if index is out of range.
	///
	/// The `index` is the position in the flattened parameter list returned by
	/// [`Self::get_parameters`]. In derive-based implementations `#[sub_param]` fields
	/// contribute one entry per sub-parameter, so indices are *not* the same as the
	/// struct's field ordinals.
	fn set_parameter_by_index(&mut self, index: usize, value: SetValue) -> bool {
		if index >= self.param_count() {
			return false;
		}

		let params = self.get_parameters();
		let Some(param) = params.get(index) else {
			return false;
		};

		self.set_parameter(&param.identifier, value)
	}

	/// The identifiers whose host-facing id is pinned, as `(identifier, id)` pairs.
	///
	/// A host keys the automation and modulation it stores on a parameter's id, and CLAP
	/// requires an id to never move between releases. [`ParamMap`] derives ids from the
	/// identifiers by default, which covers most cases; this is the escape hatch for the ones
	/// it does not:
	///
	/// - a plugin that already shipped ids before they were derived from identifiers pins them
	///   here, or reproduces them wholesale with [`StableIdScheme::Position`];
	/// - a parameter whose id must survive its field being renamed pins the id so the name can
	///   change freely.
	///
	/// The derive generates this from `#[id(stable = N)]`; a hand-written implementation
	/// returns [`Vec::new`] (the default) and lets the scheme decide.
	fn stable_id_overrides(&self) -> Vec<(String, u32)> {
		Vec::new()
	}
}

impl Parameters for Complex<f32> {
	fn get_parameters(&self) -> Vec<Parameter> {
		vec![
			Parameter::new(
				"re",
				Value::Float {
					value: self.re,
					range: -10000.0..=10000.0,
					logarithmic: false,
				},
			),
			Parameter::new(
				"im",
				Value::Float {
					value: self.im,
					range: -10000.0..=10000.0,
					logarithmic: false,
				},
			),
		]
	}

	fn param_count(&self) -> usize {
		2
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		match identifier {
			"re" => {
				if let SetValue::Float(v) = value {
					self.re = v;
					true
				} else {
					false
				}
			}
			"im" => {
				if let SetValue::Float(v) = value {
					self.im = v;
					true
				} else {
					false
				}
			}
			_ => false,
		}
	}
}

impl<T: Parameters> Parameters for Vec<T> {
	fn param_count(&self) -> usize {
		self.iter().map(Parameters::param_count).sum()
	}

	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		let mut parts = identifier.split(".").collect::<Vec<&str>>();
		let index = parts.remove(0).parse::<usize>().expect("Invalid index");
		let rest_identifier = parts.join(".");
		if index >= self.len() {
			return false;
		}
		self[index].set_parameter(&rest_identifier, value)
	}
}

impl Parameters for Vec<Box<dyn Parameters>> {
	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		let mut parts = identifier.split(".").collect::<Vec<&str>>();
		let index = parts.remove(0).parse::<usize>().expect("Invalid index");
		let rest_identifier = parts.join(".");
		if index >= self.len() {
			return false;
		}
		self[index].set_parameter(&rest_identifier, value)
	}

	fn stable_id_overrides(&self) -> Vec<(String, u32)> {
		// The identifiers of the elements are prefixed with their position, so pinned ids
		// have to be prefixed the same way to keep matching them.
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for (identifier, id) in p.stable_id_overrides() {
				result.push((format!("{i}.{identifier}"), id));
			}
		}
		result
	}
}

impl Parameters for () {
	fn get_parameters(&self) -> Vec<Parameter> {
		Vec::new()
	}

	fn set_parameter(&mut self, _identifier: &str, _value: SetValue) -> bool {
		false
	}
}

impl<T: Parameters> Parameters for &mut [T] {
	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		let mut parts = identifier.split(".").collect::<Vec<&str>>();
		let index = parts.remove(0).parse::<usize>().expect("Invalid index");
		let rest_identifier = parts.join(".");
		if index >= self.len() {
			return false;
		}
		self[index].set_parameter(&rest_identifier, value)
	}
}

impl<T: Parameters> Parameters for [T] {
	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		let mut parts = identifier.split(".").collect::<Vec<&str>>();
		let index = parts.remove(0).parse::<usize>().expect("Invalid index");
		let rest_identifier = parts.join(".");
		if index >= self.len() {
			return false;
		}
		self[index].set_parameter(&rest_identifier, value)
	}
}

impl<T: Parameters> Parameters for &[T] {
	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, _: &str, _: SetValue) -> bool {
		false
	}
}

impl Parameters for f32 {
	fn get_parameters(&self) -> Vec<Parameter> {
		vec![Parameter::new(
			"data",
			Value::Float {
				value: *self,
				range: -10000.0..=10000.0,
				logarithmic: false,
			},
		)]
	}

	fn set_parameter(&mut self, _: &str, value: SetValue) -> bool {
		if let SetValue::Float(v) = value {
			*self = v;
			return true;
		}
		false
	}
}

impl Parameters for String {
	fn get_parameters(&self) -> Vec<Parameter> {
		vec![Parameter::new(
			"data",
			Value::Serialized(self.as_bytes().into()),
		)]
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		if identifier == "data"
			&& let SetValue::Serialized(data) = value
		{
			*self = String::from_utf8_lossy(&data).to_string();
			return true;
		}
		false
	}
}

impl<T: Parameters, const N: usize> Parameters for [T; N] {
	fn param_count(&self) -> usize {
		self.iter().map(Parameters::param_count).sum()
	}

	fn get_parameters(&self) -> Vec<Parameter> {
		let mut result = Vec::new();
		for (i, p) in self.iter().enumerate() {
			for mut param in p.get_parameters() {
				param.identifier = format!("{i}.{}", param.identifier);
				result.push(param);
			}
		}
		result
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		let mut parts = identifier.split(".").collect::<Vec<&str>>();
		let index = parts.remove(0).parse::<usize>().expect("Invalid index");
		let rest_identifier = parts.join(".");
		if index >= N {
			return false;
		}
		self[index].set_parameter(&rest_identifier, value)
	}
}

impl<T: Parameters> Parameters for Option<T> {
	fn param_count(&self) -> usize {
		self.as_ref().map_or(0, Parameters::param_count)
	}

	fn get_parameters(&self) -> Vec<Parameter> {
		if let Some(p) = self {
			p.get_parameters()
		} else {
			Vec::new()
		}
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		if let SetValue::Nothing = value {
			*self = None;
		} else if let Some(p) = self {
			return p.set_parameter(identifier, value);
		}

		false
	}
}
