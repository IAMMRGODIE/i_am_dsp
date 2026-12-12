//! Useful tools for DSP.

pub mod audio_io_chooser;
pub mod beat_clock;
pub mod bpm_syncer;
pub mod curve_pages;
pub mod frequency;
pub mod gain_computer;
pub(crate) mod interpolate;
pub(crate) mod matrix;
pub mod notes;
pub mod oversampling;
pub mod page;
pub mod pcm_data;
pub mod pitch;
pub mod ring_buffer;
pub mod smoother;
pub mod synced_time;
pub mod wsola;

#[cfg(feature = "real_time_demo")]
pub(crate) mod ui_tools;

#[cfg(feature = "rhai")]
pub mod rhat_related;

/// Writes the channels' samples and their lengths as little-endian `f32` bits.
///
/// The bytes are copied rather than reinterpreted: a `Vec<f32>` handed out as a
/// `Vec<u8>` has to be freed with the layout it was allocated with, and the two
/// disagree on alignment.
pub(crate) fn format_pcm_data<const CHANNELS: usize>(
	data: &Option<[Vec<f32>; CHANNELS]>,
) -> Vec<u8> {
	let Some(data) = data else {
		return vec![];
	};

	let samples: usize = data.iter().map(Vec::len).sum();
	let mut bytes = Vec::with_capacity((samples + CHANNELS) * std::mem::size_of::<f32>());

	for channel in data {
		for sample in channel {
			bytes.extend_from_slice(&sample.to_le_bytes());
		}
	}

	// The length rides at the end of the data, in the space a sample would take.
	for channel in data.iter().rev() {
		bytes.extend_from_slice(&(channel.len() as u32).to_le_bytes());
	}

	bytes
}

pub(crate) fn parse_pcm_data<const CHANNELS: usize>(data: Vec<u8>) -> Option<[Vec<f32>; CHANNELS]> {
	if data.is_empty() {
		return None;
	}

	if !data.len().is_multiple_of(std::mem::size_of::<f32>()) {
		panic!("Invalid data length");
	}

	let mut samples: Vec<f32> = data
		.as_chunks::<{ std::mem::size_of::<f32>() }>()
		.0
		.iter()
		.map(|chunk| f32::from_le_bytes(*chunk))
		.collect();

	// let channels = samples.pop().expect("Invalid PCM data: missing channel count").to_bits() as usize;
	let mut data_len = [0usize; CHANNELS];

	for length in &mut data_len {
		*length = samples
			.pop()
			.expect("Invalid PCM data: missing channel length")
			.to_bits() as usize;
	}

	// The channels went in first to last, so they come back out of the end of the
	// stream in the same order: the last length names the last channel.
	let mut outputs: [Vec<f32>; CHANNELS] = core::array::from_fn(|_| Vec::new());

	for index in (0..CHANNELS).rev() {
		let start = samples.len().checked_sub(data_len[index])?;

		outputs[index] = samples.split_off(start);
	}

	Some(outputs)
}

// pub(crate) fn format_vec_f32(data: &[f32]) -> Vec<u8> {
// 	assert_eq!(std::mem::size_of::<f32>(), 4);

// 	let mut samples = vec![];

// 	samples.extend_from_slice(data);

// 	let ptr = samples.as_mut_ptr();
// 	let len = samples.len() * std::mem::size_of::<f32>();
// 	let cap = samples.capacity() * std::mem::size_of::<f32>();

// 	std::mem::forget(samples);

// 	unsafe {
// 		Vec::from_raw_parts(ptr as *mut u8, len, cap)
// 	}
// }

// pub(crate) fn parse_vec_f32(mut data: Vec<u8>) -> Vec<f32> {
// 	assert_eq!(std::mem::size_of::<f32>(), 4);

// 	if !data.len().is_multiple_of(std::mem::size_of::<f32>()) {
// 		panic!("Invalid data length");
// 	}

// 	let ptr = data.as_mut_ptr() as *mut f32;
// 	let len = data.len() / std::mem::size_of::<f32>();
// 	let cap = data.capacity() / std::mem::size_of::<f32>();

// 	std::mem::forget(data);

// 	unsafe {
// 		Vec::from_raw_parts(ptr, len, cap)
// 	}
// }

#[cfg(test)]
mod tests {
	use super::{format_pcm_data, parse_pcm_data};

	/// The payload is a byte copy: the channels come back in the order they went
	/// in, with their lengths, even when the lengths differ.
	#[test]
	fn a_sample_payload_round_trips() {
		let data: Option<[Vec<f32>; 2]> = Some([vec![0.0, 0.5, -0.25], vec![0.25]]);

		let bytes = format_pcm_data(&data);
		let back = parse_pcm_data::<2>(bytes).expect("the payload reads");

		assert_eq!(back[0], vec![0.0, 0.5, -0.25]);
		assert_eq!(back[1], vec![0.25]);
	}

	#[test]
	fn an_empty_payload_is_no_payload() {
		assert!(format_pcm_data::<2>(&None).is_empty());
		assert!(parse_pcm_data::<2>(Vec::new()).is_none());
	}
}
