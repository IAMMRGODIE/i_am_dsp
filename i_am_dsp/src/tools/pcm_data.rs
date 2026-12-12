//! A helper function to load PCM data from a WAV file.

use std::path::Path;

use rubato::{
	Async, FixedAsync, Indexing, Resampler, SincInterpolationParameters, SincInterpolationType,
	WindowFunction,
	audioadapter_buffers::direct::{SequentialSliceOfSlices, SequentialSliceOfVecs},
};
use symphonia::core::{
	codecs::{CodecParameters, audio::AudioDecoderOptions},
	formats::{TrackType, probe::Hint},
	io::{MediaSource, MediaSourceStream},
};

#[derive(Debug, thiserror::Error)]
/// Error type for the `load_from_file` function.
pub enum ReadFileError {
	/// IO error.
	#[error("IO error: {0}")]
	Io(#[from] std::io::Error),
	/// Format error.
	#[error("Format error: {0}")]
	Format(#[from] symphonia::core::errors::Error),
	#[error("No audio track found in file")]
	/// No audio track found in file.
	NoAudioTrack,
	/// Missing sample rate.
	#[error("Missing sample rate")]
	MissingSampleRate,
	/// Resampler construction error.
	#[error("Resampler construction error: {0}")]
	ResamplerConstructionError(#[from] rubato::ResamplerConstructionError),
	/// Resample error.
	#[error("Resample error: {0}")]
	ResampleError(#[from] rubato::ResampleError),
}

/// Output of the `load_from_file` function.
#[non_exhaustive]
pub struct PcmOutput<const CHANNELS: usize> {
	/// Sample rate of the audio data.
	pub sample_rate: usize,
	/// PCM data for each channel.
	pub pcm_data: [Vec<f32>; CHANNELS],
}

/// Load PCM data from a binary file.
pub fn load_from_binary<const CHANNELS: usize>(
	data: impl MediaSource,
) -> Result<PcmOutput<CHANNELS>, ReadFileError> {
	let stream = MediaSourceStream::new(Box::new(data), Default::default());
	// The format comes from the bytes, not from a name we make up: the same probe
	// reads a wav, a flac and an ogg, and the caller may have none of the three.
	let hint = Hint::new();

	let mut format = symphonia::default::get_probe().probe(
		&hint,
		stream,
		Default::default(),
		Default::default(),
	)?;

	// Find the first audio track that has a known (non-null) codec.
	let track = format
		.first_track_known_codec(TrackType::Audio)
		.ok_or(ReadFileError::NoAudioTrack)?;

	let audio_params = match &track.codec_params {
		Some(CodecParameters::Audio(params)) => params,
		_ => return Err(ReadFileError::NoAudioTrack),
	};

	let audio_sample_rate = audio_params
		.sample_rate
		.ok_or(ReadFileError::MissingSampleRate)? as usize;

	let mut decoder = symphonia::default::get_codecs()
		.make_audio_decoder(audio_params, &AudioDecoderOptions::default())?;

	let mut pcm_data = [const { Vec::new() }; CHANNELS];

	while let Some(packet) = format.next_packet()? {
		let buf = decoder.decode(&packet)?;

		let mut frames: Vec<Vec<f32>> = Vec::new();
		buf.copy_to_vecs_planar(&mut frames);
		for (id, plane) in frames.iter().enumerate() {
			if id >= CHANNELS {
				break;
			}
			pcm_data[id].extend_from_slice(plane);
		}
	}

	Ok(PcmOutput {
		sample_rate: audio_sample_rate,
		pcm_data,
	})
}

/// Load PCM data that is already in memory.
pub fn load_from_bytes<const CHANNELS: usize>(
	data: Vec<u8>,
) -> Result<PcmOutput<CHANNELS>, ReadFileError> {
	load_from_binary(std::io::Cursor::new(data))
}

/// Resample PCM data with a windowed-sinc filter.
///
/// An impulse response captured at one rate and convolved at another would change
/// the size of the room, so a loaded IR is brought to the host's rate first.
pub fn resample<const CHANNELS: usize>(
	pcm_data: [Vec<f32>; CHANNELS],
	from: usize,
	to: usize,
) -> Result<[Vec<f32>; CHANNELS], ReadFileError> {
	if from == to || from == 0 || to == 0 {
		return Ok(pcm_data);
	}

	let ratio = to as f64 / from as f64;
	let parameters = SincInterpolationParameters {
		sinc_len: 256,
		f_cutoff: Some(0.95),
		interpolation: SincInterpolationType::Linear,
		oversampling_factor: 256,
		window: WindowFunction::BlackmanHarris2,
	};
	let mut resampler =
		Async::<f32>::new_sinc(ratio, 1.1, &parameters, 4096, CHANNELS, FixedAsync::Input)?;

	let mut output = [const { Vec::new() }; CHANNELS];
	let mut scratch = [const { Vec::new() }; CHANNELS];
	let mut input_frames_next = resampler.input_frames_next();
	let max_output = resampler.output_frames_max();
	let mut rest: Vec<&[f32]> = pcm_data.iter().map(Vec::as_slice).collect();

	for buffer in &mut scratch {
		*buffer = vec![0.0; max_output];
	}

	while rest[0].len() >= input_frames_next {
		let frames_out = resampler.output_frames_next();
		for buffer in &mut scratch {
			if buffer.len() < frames_out {
				*buffer = vec![0.0; frames_out];
			}
		}

		let input = SequentialSliceOfSlices::new(&rest, CHANNELS, input_frames_next)
			.expect("the rest buffers were sized correctly");
		let mut out = SequentialSliceOfVecs::new_mut(&mut scratch[..], CHANNELS, frames_out)
			.expect("the scratch buffers were sized correctly");

		let (consumed, produced) = resampler.process_into_buffer(&input, &mut out, None)?;

		for buffer in &mut rest {
			*buffer = &buffer[consumed..];
		}

		for (channel, data) in scratch.iter().enumerate() {
			output[channel].extend_from_slice(&data[..produced]);
		}

		input_frames_next = resampler.input_frames_next();
	}

	if !rest[0].is_empty() {
		let frames_out = resampler.output_frames_next();
		for buffer in &mut scratch {
			if buffer.len() < frames_out {
				*buffer = vec![0.0; frames_out];
			}
		}

		let input = SequentialSliceOfSlices::new(&rest, CHANNELS, rest[0].len())
			.expect("the rest buffers were sized correctly");
		let mut out = SequentialSliceOfVecs::new_mut(&mut scratch[..], CHANNELS, frames_out)
			.expect("the scratch buffers were sized correctly");
		let indexing = Indexing::new().partial_len(rest[0].len());
		let (_, produced) = resampler.process_into_buffer(&input, &mut out, Some(&indexing))?;

		for (channel, data) in scratch.iter().enumerate() {
			output[channel].extend_from_slice(&data[..produced]);
		}
	}

	// The windowed sinc runs `sinc_len` samples long, so its output comes back
	// late by the filter's group delay: the head is the ramp-up and reads as about
	// two and a half milliseconds of near silence. A loaded file is a known piece
	// of audio, so both ends are put back where they belong: the delay comes off
	// the front and the padding off the back.
	let delay = resampler.output_delay();
	let expected = ((pcm_data[0].len() as f64 * ratio).round() as usize).max(1);

	for channel in &mut output {
		let skip = delay.min(channel.len());

		channel.drain(..skip);
		// The tail is padding as well: cropping the delay can leave the buffer a
		// filter-length shorter than the file it came from, and a caller asks for
		// the file, not for what the filter managed to finish.
		channel.resize(expected, 0.0);
	}

	Ok(output)
}

/// Load PCM data from a WAV file.
pub fn load_from_file<const CHANNELS: usize>(
	path: impl AsRef<Path>,
) -> Result<PcmOutput<CHANNELS>, ReadFileError> {
	let path = path.as_ref();
	if path.extension().map(|ext| ext != "wav").unwrap_or(true) {
		return Err(ReadFileError::Io(std::io::Error::new(
			std::io::ErrorKind::InvalidInput,
			"Only Wav files are supported for now",
		)));
	}

	let file = std::fs::File::open(path)?;
	load_from_binary(file)
}

/// The WAV bytes for PCM data: what [`save_pcm_data`] writes, without a file.
///
/// Written out by hand because the workspace reads every format through
/// symphonia, which has no encoder: a float file is format 3, and the header
/// then carries a `fact` chunk with its frame count -- a reader that took the
/// samples for PCM would resample noise.
///
/// # Panics
///
/// Panics if pcm_data is empty.
pub fn encode_wav(pcm_data: &[Vec<f32>], sample_rate: usize) -> Vec<u8> {
	assert!(!pcm_data.is_empty(), "PCM data must not be empty");

	let channels = pcm_data.len();
	let frames = pcm_data.iter().map(Vec::len).max().unwrap_or(0);
	let block_align = (channels * 4) as u16;
	let data_len = frames * block_align as usize;

	let mut bytes = Vec::with_capacity(56 + data_len);

	bytes.extend_from_slice(b"RIFF");
	bytes.extend_from_slice(&((48 + data_len) as u32).to_le_bytes());
	bytes.extend_from_slice(b"WAVEfmt ");
	bytes.extend_from_slice(&16u32.to_le_bytes());
	bytes.extend_from_slice(&3u16.to_le_bytes());
	bytes.extend_from_slice(&(channels as u16).to_le_bytes());
	bytes.extend_from_slice(&(sample_rate as u32).to_le_bytes());
	bytes.extend_from_slice(&(sample_rate as u32 * block_align as u32).to_le_bytes());
	bytes.extend_from_slice(&block_align.to_le_bytes());
	bytes.extend_from_slice(&32u16.to_le_bytes());
	bytes.extend_from_slice(b"fact");
	bytes.extend_from_slice(&4u32.to_le_bytes());
	bytes.extend_from_slice(&(frames as u32).to_le_bytes());
	bytes.extend_from_slice(b"data");
	bytes.extend_from_slice(&(data_len as u32).to_le_bytes());

	for frame in 0..frames {
		for channel in pcm_data {
			bytes.extend_from_slice(&channel.get(frame).copied().unwrap_or(0.0).to_le_bytes());
		}
	}

	bytes
}

/// Save PCM data to a WAV file.
///
/// # Panics
///
/// Panics if pcm_data is empty.
pub fn save_pcm_data(
	path: impl AsRef<Path>,
	pcm_data: &[Vec<f32>],
	sample_rate: usize,
) -> Result<(), std::io::Error> {
	std::fs::write(path, encode_wav(pcm_data, sample_rate))
}

#[cfg(test)]
mod tests {
	use super::*;

	/// The sinc's group delay comes off the front of the output, so a loaded
	/// impulse keeps the place it was recorded at, and the file keeps its length.
	#[test]
	fn a_resampled_impulse_keeps_its_place() {
		let from = 44_100;
		let to = 48_000;
		let mut input = vec![0.0; from];
		input[1_000] = 1.0;
		let length = input.len();

		let output = resample::<1>([input], from, to).expect("a resampler");
		let peak = output[0]
			.iter()
			.enumerate()
			.max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).expect("finite"))
			.map(|(index, _)| index)
			.expect("an impulse");

		let ratio = to as f64 / from as f64;
		let expected = (1_000.0 * ratio).round() as usize;
		let expected_length = (length as f64 * ratio).round() as usize;

		assert!(
			peak.abs_diff(expected) <= 2,
			"the impulse moved to {peak}, not {expected}"
		);
		assert!(
			output[0].len().abs_diff(expected_length) <= 2,
			"the file is {} long, not {expected_length}",
			output[0].len()
		);
	}
}
