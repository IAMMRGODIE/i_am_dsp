//! ADSR (Attack, Decay, Sustain, Release) envelope generator

use std::collections::HashMap;

use i_am_dsp_derive::Parameters;

#[cfg(feature = "real_time_demo")]
use crate::tools::ring_buffer::RingBuffer;
use crate::{
	Generator, NoteEvent, ProcessInfos,
	prelude::{Oscillator, SyncedTime},
};

#[derive(Clone, Copy, Default)]
pub(crate) struct Note {
	// pub channel: u8,
	pub note: usize,
	pub velocity: f32,
}

mod tuning;
pub use tuning::*;

mod shape;
mod state;

pub(crate) use shape::bend;
pub use shape::{Dahdsr, EnvelopeTimes};

use shape::{level_at, release_share};
use state::*;

/// How often a carried phase is rebuilt from the note's absolute time.
///
/// One block: carrying the phase is what saves a multiply per copy, and 64
/// samples of f32 accumulation is far below anything the ear can place.
const PHASE_RESYNC: usize = 64;

/// A warper to play an oscillator with ADSR envelope.
///
/// Adsr supports Midi Events, but cannot distinguish the note'channel.
///
/// Actually this is AHDSR.
///
/// The Bend function of Adsr is $\frac{\exp(bend_factor * time) - 1}{\exp(bend_factor) - 1}$
#[derive(Parameters)]
#[default_float_range(min = 0.0, max = 4000.0)]
pub struct Adsr<Osc: Oscillator<CHANNELS>, TuningSys: Tuning, const CHANNELS: usize> {
	#[sub_param]
	/// The oscillator to be played with ADSR envelope
	#[id(display = "")]
	#[layout(group = "Shape", order = 0)]
	pub oscillator: Osc,
	#[skip]
	tuning_sys: TuningSys,
	#[skip]
	note_playing: HashMap<usize, Vec<PlayingNote<CHANNELS>>>,
	/// The sample rate of the audio processing system
	///
	/// Saves in Hz
	#[skip]
	pub sample_rate: usize,
	/// The delay time, saves in milliseconds
	#[unit(milliseconds)]
	#[default(0.0)]
	#[id(display = "Delay")]
	#[layout(group = "Envelope", order = 0, widget = knob, hero = "envelope")]
	pub delay_time: f32,
	/// The same stage length in musical time: a sixteenth note of delay stays a sixteenth
	/// note whatever the host is playing at. See `Self::times` for how it is read.
	#[sub_param]
	#[id(display = "Delay")]
	#[layout(group = "Envelope", order = 1)]
	pub delay: SyncedTime,
	/// The attack time, saves in milliseconds
	#[unit(milliseconds)]
	#[default(10.0)]
	#[id(display = "Attack")]
	#[layout(group = "Envelope", order = 2, widget = knob)]
	pub attack_time: f32,
	/// The same stage length in musical time.
	#[sub_param]
	#[id(display = "Attack")]
	#[layout(group = "Envelope", order = 3)]
	pub attack: SyncedTime,
	/// The attack bend, 0.0 for no bend
	#[range(min = -10.0, max = 10.0)]
	#[default(0.0)]
	#[id(display = "Attack Bend")]
	#[layout(group = "Envelope", order = 4, widget = knob, bipolar)]
	pub attack_bend: f32,
	/// The hold time, saves in milliseconds
	#[unit(milliseconds)]
	#[default(100.0)]
	#[id(display = "Hold")]
	#[layout(group = "Envelope", order = 5, widget = knob)]
	pub hold_time: f32,
	/// The same stage length in musical time.
	#[sub_param]
	#[id(display = "Hold")]
	#[layout(group = "Envelope", order = 6)]
	pub hold: SyncedTime,
	/// The decay time, saves in milliseconds
	#[unit(milliseconds)]
	#[default(100.0)]
	#[id(display = "Decay")]
	#[layout(group = "Envelope", order = 7, widget = knob)]
	pub decay_time: f32,
	/// The same stage length in musical time.
	#[sub_param]
	#[id(display = "Decay")]
	#[layout(group = "Envelope", order = 8)]
	pub decay: SyncedTime,
	/// The decay bend, 0.0 for no bend
	#[range(min = -10.0, max = 10.0)]
	#[default(0.0)]
	#[id(display = "Decay Bend")]
	#[layout(group = "Envelope", order = 9, widget = knob, bipolar)]
	pub decay_bend: f32,
	/// The sustain level, saves in linear scale
	#[range(min = 0.0, max = 1.0)]
	#[default(1.0)]
	#[id(display = "Sustain")]
	#[layout(group = "Envelope", order = 10, widget = knob)]
	pub sustain_level: f32,
	/// The release time, saves in milliseconds
	#[unit(milliseconds)]
	#[default(10.0)]
	#[id(display = "Release")]
	#[layout(group = "Envelope", order = 11, widget = knob)]
	pub release_time: f32,
	/// The same stage length in musical time.
	#[sub_param]
	#[id(display = "Release")]
	#[layout(group = "Envelope", order = 12)]
	pub release: SyncedTime,
	/// The release bend, 0.0 for no bend
	#[range(min = -10.0, max = 10.0)]
	#[default(0.0)]
	#[id(display = "Release Bend")]
	#[layout(group = "Envelope", order = 13, widget = knob, bipolar)]
	pub release_bend: f32,
	/// Whether every stage follows the host's tempo instead of its own free length.
	///
	/// One switch for the whole envelope: with it on, every stage takes its length
	/// from the tempo, and the free lengths stand in when the host reports none.
	#[default(false)]
	#[id(display = "Sync")]
	#[layout(group = "Envelope", order = 14, widget = toggle)]
	pub sync: bool,
	/// saves in linear scale
	#[range(min = 0.0, max = 4.0)]
	#[logarithmic]
	#[default(0.8)]
	#[id(display = "Gain")]
	#[layout(group = "Shape", order = 1, widget = knob, size = large, hero = "shape")]
	pub gain: f32,
	/// The number of unison, 1 for no unison
	#[range(min = 1, max = 32)]
	#[default(1)]
	#[id(display = "Unison")]
	#[layout(group = "Voice", order = 0, widget = knob, hero = "unison")]
	pub unisons: usize,
	/// Maxium detune of each unison, the unit is note
	#[range(min = 0.0, max = 2.0)]
	#[default(2.0)]
	#[id(display = "Detune")]
	#[layout(group = "Voice", order = 1, widget = knob)]
	pub unison_detune: f32,
	/// Bend of each unison, 0.0 for no bend
	#[range(min = -10.0, max = 10.0)]
	#[default(0.0)]
	#[id(display = "Unison Bend")]
	#[layout(group = "Voice", order = 2, widget = knob, bipolar)]
	pub unison_bend: f32,
	/// The blend of each unison, 0.0 for no blend
	///
	/// This will lower the amplitude of "side" unison.
	#[range(min = 0.0, max = 1.0)]
	#[default(0.0)]
	#[id(display = "Blend")]
	#[layout(group = "Voice", order = 3, widget = knob)]
	pub unison_blend: f32,
	/// The random phase range of each unison, 0.0 for no random phase
	#[range(min = 0.0, max = 1.0)]
	#[default(1.0)]
	#[id(display = "Random Phase")]
	#[layout(group = "Voice", order = 4, widget = knob)]
	pub random_phase: f32,
	// Four octaves either way: 0.0625 is two octaves down from a quarter, 16 is four
	// up. The knob reads the ratio as semitones, because that is how a person says
	// how far a voice was moved.
	#[range(min = 0.0625, max = 16.0)]
	#[logarithmic]
	#[default(1.0)]
	#[unit(semitones)]
	#[id(display = "Pitch")]
	#[layout(group = "Shape", order = 2, widget = knob)]
	/// The pitch factor of the oscillator, used for pitch shifting.
	pub pitch_factor: f32,
	/// Where the voice sits in the stereo field: -1.0 hard left, 0.0 centre, 1.0 hard right.
	///
	/// [`Self::random_pan`] spreads the unisons around this position, so the two do not
	/// fight: the position moves the whole voice, the spread widens it.
	#[range(min = -1.0, max = 1.0)]
	#[default(0.0)]
	#[id(display = "Pan")]
	#[layout(group = "Shape", order = 3, widget = knob, bipolar)]
	pub pan: f32,
	/// The random pan range of each unison, 0.0 for no random pan
	#[range(min = 0.0, max = 1.0)]
	#[default(1.0)]
	#[id(display = "Random Pan")]
	#[layout(group = "Voice", order = 5, widget = knob)]
	pub random_pan: f32,
	/// If true, the phase of each channel will also apply random phase.
	#[default(false)]
	#[id(display = "Phase per Channel")]
	#[layout(group = "Voice", order = 7, widget = toggle)]
	pub random_phase_by_channel: bool,
	/// The start phase postion of the oscillator, 0.0 for no phase shift.
	#[range(min = 0.0, max = 1.0)]
	#[default(0.0)]
	#[id(display = "Start Phase")]
	#[layout(group = "Voice", order = 6, widget = knob)]
	pub phase_start: f32,
	/// How long a new note slides from the pitch of the one before it.
	///
	/// Zero is off: a note starts at its own pitch. Anything else is portamento, and
	/// the slide is exponential in frequency — linear in pitch — which is what makes
	/// a long glide sound even. The slider is appended to the struct rather than
	/// inserted between the older parameters so a host that addresses them by
	/// position keeps its saved automation.
	#[range(min = 0.0, max = 2000.0)]
	#[logarithmic]
	#[unit(milliseconds)]
	#[default(0.0)]
	#[id(display = "Glide")]
	#[layout(group = "Voice", order = 8, widget = knob)]
	pub glide_time: f32,
	/// Whether a note pressed on top of a held one takes its voice over.
	///
	/// This is the legato of a lead synth: the envelope keeps running instead of
	/// restarting, and only the pitch moves — over [glide_time](Self::glide_time), or
	/// at once when that is zero. A note after a gap is a voice of its own again, so
	/// only overlapping notes glide. Off by default, where every note is a voice.
	#[default(false)]
	#[id(display = "Legato")]
	#[layout(group = "Voice", order = 9, widget = toggle)]
	pub legato: bool,

	/// The stage lengths in milliseconds this block runs at: the free values, or what the
	/// tempo makes of them for the stages that are syncing.
	///
	/// The tempo lives in the process context, which the per sample envelope does not see, so
	/// it is read once a block and kept here.
	#[skip]
	times: EnvelopeTimes,
	/// The effect attach to a single note, if any.
	///
	/// Takes a mutable reference to the buffer, the playing note, and the sample rate.
	///
	/// Note: this field will **not** be saved in the preset file.
	#[skip]
	pub note_effect: Option<NoteProcessor<CHANNELS>>,

	/// The pitch each channel's last note started at, for the glide.
	///
	/// A frequency, not a note number: the tuning system decides what a note means,
	/// so the glide has to slide between the pitches the oscillator really played.
	#[skip]
	last_pitch: [f32; 16],
	/// The note a caller asked the next one to glide from, per channel.
	///
	/// A voice that is rebuilt for every note — the patcher does that — cannot rely
	/// on `last_pitch`, because its instance is new. It primes the one it is about to
	/// start instead.
	#[skip]
	pending_from: [Option<usize>; 16],
	/// The notes that have finished, kept so the next one reuses their buffers
	/// instead of allocating four vectors on the audio thread.
	#[skip]
	note_pool: Vec<PlayingNote<CHANNELS>>,

	#[cfg(feature = "real_time_demo")]
	#[skip]
	history: [RingBuffer<f32>; CHANNELS],
}

impl<Osc: Oscillator<CHANNELS>, TuningSys: Tuning, const CHANNELS: usize>
	Adsr<Osc, TuningSys, CHANNELS>
{
	/// Create a new Adsr with given oscillator and tuning system
	///
	/// # Panics
	///
	/// 1. If `sample_rate` is 0.
	/// 2. If `CHANNELS` is 0.
	pub fn new(oscillator: Osc, tuning_sys: TuningSys, sample_rate: usize) -> Self {
		assert!(CHANNELS > 0);
		assert!(sample_rate > 0);

		Self {
			oscillator,
			tuning_sys,
			note_playing: HashMap::new(),
			sample_rate,
			delay_time: 0.0,
			delay: SyncedTime::default(),
			attack_time: 10.0,
			attack: SyncedTime::default(),
			attack_bend: 0.0,
			hold_time: 100.0,
			hold: SyncedTime::default(),
			decay_time: 100.0,
			decay: SyncedTime::default(),
			decay_bend: 0.0,
			sustain_level: 1.0,
			release_time: 10.0,
			release: SyncedTime::default(),
			release_bend: 0.0,
			sync: false,
			gain: 0.8,
			unisons: 1,
			unison_detune: 2.0,
			unison_bend: 0.0,
			unison_blend: 0.0,
			random_phase: 1.0,
			pitch_factor: 1.0,
			pan: 0.0,
			random_pan: 1.0,
			random_phase_by_channel: false,
			phase_start: 0.0,
			glide_time: 0.0,
			legato: false,
			times: EnvelopeTimes::DEFAULT,
			note_effect: None,
			last_pitch: [f32::NAN; 16],
			pending_from: [None; 16],
			note_pool: Vec::new(),

			#[cfg(feature = "real_time_demo")]
			history: core::array::from_fn(|_| RingBuffer::new(4096)),
		}
	}

	fn sample_count(&self, count: usize) -> f32 {
		let time = count as f32 / self.sample_rate as f32 * 1000.0;
		self.sample_time(time)
	}

	/// Reads the stage lengths for this block, in milliseconds.
	///
	/// A synced stage takes its length from the tempo instead of its own milliseconds. The
	/// tempo changes with the host, so this runs once a block rather than once a sample.
	fn update_times(&mut self, infos: &ProcessInfos) {
		// The envelope's one Sync switch overrides the per-stage synced values: a
		// stage's own switch is a host automation detail, the product only shows
		// the envelope-wide one.
		let sync_all = self.sync;
		let to_ms = |synced: &SyncedTime, free_ms: f32| {
			if sync_all {
				return synced
					.synced_seconds(infos)
					.map_or(free_ms, |seconds| seconds * 1000.0);
			}

			synced.seconds(infos, free_ms) * 1000.0
		};

		self.times = EnvelopeTimes {
			delay: to_ms(&self.delay, self.delay_time),
			attack: to_ms(&self.attack, self.attack_time),
			hold: to_ms(&self.hold, self.hold_time),
			decay: to_ms(&self.decay, self.decay_time),
			release: to_ms(&self.release, self.release_time),
		};
	}

	/// Hands a held voice to a new note, for legato.
	///
	/// Returns whether there was a held note to take over. The voice keeps its phase,
	/// its envelope, its pan and its velocity; only its pitch moves, from wherever it
	/// was to the new note. A second note the channel was still holding is released:
	/// a legato voice is one voice, and leaving the other sounding would make it a
	/// chord.
	fn take_over(&mut self, note: Note, channel: u8) -> bool {
		// Taken out of the field so the map can be walked while the envelope's own
		// timing is read: a release starts at the sample the envelope is at now.
		let mut all = std::mem::take(&mut self.note_playing);
		let mut taken: Option<(usize, usize)> = None;
		let mut newest = usize::MAX;

		for (held, notes) in all.iter() {
			for (position, playing) in notes.iter().enumerate() {
				if playing.channel != channel || playing.release.is_some() {
					continue;
				}

				// The note started latest has counted the fewest samples.
				if playing.count <= newest {
					newest = playing.count;
					taken = Some((*held, position));
				}
			}
		}

		let Some((held, position)) = taken else {
			self.note_playing = all;
			return false;
		};

		for (key, notes) in all.iter_mut() {
			if *key == held {
				continue;
			}

			for playing in notes.iter_mut() {
				if playing.channel == channel && playing.release.is_none() {
					let sample = self.sample_count(playing.count);
					playing.release = Some((sample, playing.count));
				}
			}
		}

		let mut playing = all.get_mut(&held).expect("the held note").remove(position);

		if all.get(&held).is_some_and(|notes| notes.is_empty()) {
			all.remove(&held);
		}

		// Where the voice is sounding right now: the pitch of the note it was
		// playing, times whatever the glide had left of it.
		let from = playing
			.unison_voices
			.first()
			.map(|voice| voice.frequency)
			.unwrap_or(0.0)
			* playing.current_pitch_factor;
		let target = self.tuning_sys.get_frequency(note.note as f32);

		let from_velocity = playing.note.velocity;
		playing.note = note;
		// The copies were tuned to the old note; the next sample rebuilds them.
		playing.unison_voices.clear();
		playing.unison_controls = None;
		playing.pitch_last = f32::NAN;

		let channel = (channel as usize).min(15);
		self.last_pitch[channel] = target;

		let samples = (self.glide_time / 1000.0 * self.sample_rate as f32)
			.round()
			.max(1.0) as u32;

		if self.glide_time > 0.0 && from > 0.0 && target > 0.0 && (from - target).abs() > 0.01 {
			playing.current_pitch_factor = from / target;
			playing.glide_step = (target / from).powf(1.0 / samples as f32);
			playing.glide_left = samples;
		} else {
			playing.current_pitch_factor = 1.0;
			playing.glide_step = 1.0;
			playing.glide_left = 0;
		}

		// The loudness follows the same slide: a note pressed softer fades in from
		// where the voice was rather than jumping down under the hand.
		if self.glide_time > 0.0 && (note.velocity - from_velocity).abs() > 1e-4 {
			playing.note.velocity = from_velocity;
			playing.velocity_target = note.velocity;
			playing.velocity_step = (note.velocity - from_velocity) / samples as f32;
		} else {
			playing.velocity_step = 0.0;
		}

		all.entry(note.note).or_default().push(playing);
		self.note_playing = all;
		true
	}

	/// Fill in the per-unison table for a note.
	///
	/// The detune, blend and pan of a unison only change when one of the controls
	/// moves, so they are computed once here rather than once per unison per
	/// sample: `get_frequency` is a 2^x, and sixteen unisons would ask for it
	/// sixteen times a sample.
	fn rebuild_unisons(&self, playing_note: &mut PlayingNote<CHANNELS>) {
		let unisons = playing_note.phase_start.len();
		let mid_point = (unisons - 1) as f32 / 2.0;
		let mut voices = Vec::with_capacity(unisons);

		for i in 0..unisons {
			let index = if mid_point == 0.0 {
				0.0
			} else {
				(i as f32 - mid_point) / mid_point
			};
			let blend = 1.0 - index.abs() * self.unison_blend;
			let index = if index >= 0.0 {
				bend(index, self.unison_bend)
			} else {
				-bend(index.abs(), self.unison_bend)
			};
			let frequency = self
				.tuning_sys
				.get_frequency(playing_note.note.note as f32 + self.unison_detune * index);
			let mut gains = [0.0; CHANNELS];

			for (channel, gain) in gains.iter_mut().enumerate() {
				*gain = if CHANNELS == 1 {
					1.0
				} else {
					let angle_uniformed = channel as f32 / (CHANNELS - 1) as f32;
					let pan_factor = self.pan_position(playing_note.pan_factors[i]);
					let delta = (angle_uniformed - pan_factor).abs();
					2.0 - delta * 2.0
				};
			}

			let mut weight = [0.0; CHANNELS];

			for (channel, weight) in weight.iter_mut().enumerate() {
				*weight = blend * gains[channel];
			}

			voices.push(UnisonVoice { frequency, weight });
		}

		playing_note.unison_voices = voices;
		// The detune moved, so the copies' frequencies are stale.
		playing_note.pitch_last = f32::NAN;
		playing_note.pitch_applied.clear();
		playing_note.pitch_applied.resize(unisons, f32::NAN);
		playing_note.unison_controls = Some(UnisonControls {
			detune: self.unison_detune,
			bend: self.unison_bend,
			blend: self.unison_blend,
			pan: self.pan,
			random_pan: self.random_pan,
		});
	}

	/// Where a unison sits in the stereo field, 0.0 for hard left and 1.0 for hard right.
	///
	/// `unison_pan` is that unison's random position, which [`Self::random_pan`] scales and
	/// [`Self::pan`] moves.
	fn pan_position(&self, unison_pan: f32) -> f32 {
		(unison_pan / 2.0 * self.random_pan + 0.5 + self.pan / 2.0).clamp(0.0, 1.0)
	}

	/// Sample the ADSR envelope at given time in milliseconds.
	///
	/// The stages and their curve live in [`shape`](super::shape), so a control
	/// source can walk the same envelope without counting samples.
	pub fn sample_time(&self, time: f32) -> f32 {
		level_at(
			&self.times,
			self.sustain_level,
			self.attack_bend,
			self.decay_bend,
			time,
		)
	}

	/// Replaces the attached effect to a single note.
	pub fn replace_note_efftct<T>(&mut self, effect: T)
	where
		T: Fn(&mut [f32; CHANNELS], &PlayingNote<CHANNELS>, usize) + 'static + Send + Sync,
	{
		self.note_effect = Some(Box::new(effect));
	}

	/// Remove the attached effect to a single note.
	pub fn remove_note_effect(&mut self) {
		self.note_effect = None;
	}

	fn sample_release_time(&self, time: f32) -> Option<f32> {
		if time >= self.times.release {
			return None;
		}

		Some(release_share(time, self.times.release, self.release_bend))
	}
}

impl<
	Osc: Oscillator<CHANNELS> + Send + Sync,
	TuningSys: Tuning + Send + Sync,
	const CHANNELS: usize,
> Generator<CHANNELS> for Adsr<Osc, TuningSys, CHANNELS>
{
	#[cfg(feature = "real_time_demo")]
	fn name(&self) -> &str {
		"ADSRed Generator"
	}

	fn glide_from(&mut self, channel: u8, note: usize) {
		let channel = (channel as usize).min(15);
		self.pending_from[channel] = Some(note);
	}

	/// A voice stays in the map while its release runs, so an entry with no notes left
	/// in it is still an entry: the question is whether any voice is left, not whether
	/// the map has been emptied.
	fn is_idle(&self) -> bool {
		self.note_playing.values().all(|notes| notes.is_empty())
	}

	fn generate(
		&mut self,
		process_context: &mut Box<dyn crate::ProcessContext>,
	) -> [f32; CHANNELS] {
		// The driver's other entry point renders the same oscillator, so it has
		// to be told to sync here too: a drawn table or canvas learns about an
		// edit only through it.
		self.oscillator.sync();

		for event in process_context.events() {
			match event {
				NoteEvent::NoteOn {
					note,
					velocity,
					channel,
				} => {
					let played = Note {
						// channel: *channel,
						note: *note,
						velocity: *velocity,
					};

					// Legato: a note pressed while another is held takes that voice
					// over — same phase, same envelope, new pitch — instead of being a
					// voice of its own on top of it.
					if self.legato && self.take_over(played, *channel) {
						continue;
					}

					let note = played;

					// The glide starts from the pitch of the previous note, in the same
					// channel. A caller that rebuilt the voice for this note primed the
					// pitch it should come from; otherwise the last note this instance
					// played is the one to slide away from.
					let channel_index = (*channel as usize).min(15);
					let target = self.tuning_sys.get_frequency(note.note as f32);
					// Legato glides only between overlapping notes, and those took the
					// voice over above; a note that starts on its own starts on pitch.
					let from = if self.legato {
						None
					} else {
						self.pending_from[channel_index]
							.take()
							.map(|note| self.tuning_sys.get_frequency(note as f32))
							.or_else(|| {
								let last = self.last_pitch[channel_index];

								last.is_finite().then_some(last)
							})
					};
					let (pitch_factor, glide_step, glide_left) = match from {
						Some(from)
							if self.glide_time > 0.0
								&& from > 0.0
								&& target > 0.0
								&& (from - target).abs() > 0.01 =>
						{
							let samples = (self.glide_time / 1000.0 * self.sample_rate as f32)
								.round()
								.max(1.0) as u32;

							(
								from / target,
								(target / from).powf(1.0 / samples as f32),
								samples,
							)
						}
						_ => (1.0, 1.0, 0),
					};
					self.last_pitch[channel_index] = target;

					// A note off the pool carries the buffers of the note that played
					// before it; every field is written here, so nothing of that note is
					// heard in this one.
					let mut playing_note = self.note_pool.pop().unwrap_or_default();

					playing_note.note = note;
					playing_note.channel = *channel;
					playing_note.count = 0;
					playing_note.release = None;
					playing_note.last_time = 0.0;
					playing_note.pitch_last = f32::NAN;
					playing_note.current_pitch_factor = pitch_factor;
					playing_note.glide_step = glide_step;
					playing_note.glide_left = glide_left;
					playing_note.anchor_time = 0.0;
					playing_note.velocity_target = 0.0;
					playing_note.velocity_step = 0.0;
					playing_note.unison_controls = None;
					playing_note.anchor_phase.clear();
					playing_note.frequencies.clear();
					playing_note.steps.clear();
					playing_note.unison_voices.clear();

					playing_note.phase_start.clear();

					for _ in 0..self.unisons {
						playing_note.phase_start.push(if self.random_phase != 0.0 {
							std::array::from_fn(|_| {
								(rand::random_range(0.0..=self.random_phase) + self.phase_start)
									% 1.0
							})
						} else {
							[self.phase_start; CHANNELS]
						});
					}

					playing_note.pan_factors.clear();

					for _ in 0..self.unisons {
						playing_note
							.pan_factors
							.push(rand::random_range(-1.0..=1.0));
					}

					let mean = playing_note.pan_factors.iter().sum::<f32>()
						/ playing_note.pan_factors.len() as f32;
					playing_note
						.pan_factors
						.iter_mut()
						.for_each(|inner| *inner -= mean);

					let max = playing_note
						.pan_factors
						.iter()
						.map(|inner| inner.abs())
						.fold(0.0_f32, f32::max);

					if max != 0.0 {
						playing_note
							.pan_factors
							.iter_mut()
							.for_each(|inner| *inner /= max);
					}

					playing_note.last_phase.clear();
					playing_note.last_phase.resize(self.unisons, 0.0);
					playing_note.pitch_applied.clear();
					playing_note.pitch_applied.resize(self.unisons, f32::NAN);

					self.note_playing
						.entry(playing_note.note.note)
						.or_default()
						.push(playing_note);
				}
				NoteEvent::NoteOff { note, .. } => {
					// One off ends one press: with the same pitch stacked (a re-struck
					// note keeps its tail), the newest one still held is the one it ends.
					// `Stop` is the event that ends them all.
					let newest = self.note_playing.get(note).and_then(|playing_notes| {
						playing_notes
							.iter()
							.rposition(|playing_note| playing_note.release.is_none())
					});

					if let Some(index) = newest {
						let count = self.note_playing[note][index].count;
						let sample = self.sample_count(count);

						if let Some(playing_notes) = self.note_playing.get_mut(note) {
							let playing_note = &mut playing_notes[index];
							playing_note.release = Some((sample, playing_note.count));
						}
					}
				}
				NoteEvent::Stop { note, .. } => {
					self.note_playing.remove(note);
				}
				NoteEvent::ImmediateStop => {
					self.note_playing.clear();
				}
				_ => {}
			}
		}

		let mut output = [0.0; CHANNELS];

		// A context that has not been told a rate reports zero, and the envelope divides
		// by it: one such sample turns the whole voice into NaN, which is silent rather
		// than loud and so is easy to miss.
		let reported = process_context.infos().sample_rate;

		if reported != 0 {
			self.sample_rate = reported;
		}

		self.update_times(process_context.infos());
		// An oscillator whose parameters were just changed can rebuild its
		// derived state here, once per sample rather than once per unison.
		self.oscillator.sync();
		let sample_rate = self.sample_rate as f32;
		let mut note_playing = std::mem::take(&mut self.note_playing);
		let mut note_pool = core::mem::take(&mut self.note_pool);
		note_playing.retain(|_note, playing_notes| {
			playing_notes.retain_mut(|playing_note| {
				let unisons = playing_note.phase_start.len();

				// A legato note slides its loudness to the new note's over the same
				// time as its pitch, so a softer note fades in rather than stepping
				// down.
				if playing_note.velocity_step != 0.0 {
					let next = playing_note.note.velocity + playing_note.velocity_step;
					let reached = if playing_note.velocity_step > 0.0 {
						next >= playing_note.velocity_target
					} else {
						next <= playing_note.velocity_target
					};

					if reached {
						playing_note.note.velocity = playing_note.velocity_target;
						playing_note.velocity_step = 0.0;
					} else {
						playing_note.note.velocity = next;
					}
				}

				let gain = if let Some((release, release_count)) = playing_note.release {
					let time = (playing_note.count - release_count) as f32 / sample_rate * 1000.0;
					let Some(gain) = self.sample_release_time(time) else {
						process_context.send_event(NoteEvent::NoteEnd {
							channel: playing_note.channel,
							note: playing_note.note(),
						});

						// The release is over: the note's buffers go back to the pool for the
						// next one to reuse.
						if note_pool.len() < 8 {
							note_pool.push(core::mem::take(playing_note));
						}

						return false;
					};
					gain * playing_note.note.velocity * release
				} else {
					let time = playing_note.count as f32 / sample_rate * 1000.0;
					self.sample_time(time) * playing_note.note.velocity
				};

				let time = playing_note.count as f32 / sample_rate;
				let mut output_samples = [0.0; CHANNELS];
				let controls = UnisonControls {
					detune: self.unison_detune,
					bend: self.unison_bend,
					blend: self.unison_blend,
					pan: self.pan,
					random_pan: self.random_pan,
				};

				if playing_note.unison_voices.len() != unisons
					|| playing_note.unison_controls != Some(controls)
				{
					self.rebuild_unisons(playing_note);
				}

				// A glide walks the factor towards 1.0, one multiplication a sample: the
				// frequency moves by a constant ratio, which is a constant number of
				// cents, so the slide sounds even.
				if playing_note.glide_left > 0 {
					playing_note.glide_left -= 1;
					playing_note.current_pitch_factor = if playing_note.glide_left == 0 {
						1.0
					} else {
						playing_note.current_pitch_factor * playing_note.glide_step
					};
				}

				let pitch = self.pitch_factor * playing_note.current_pitch_factor;
				let elapsed = time - playing_note.last_time;
				let unison_gain = gain / unisons as f32;
				let absolute = self.oscillator.absolute_time();

				// The pitch moves far less often than a sample: when it has not,
				// the copies' frequencies and steps are the ones the last sample
				// computed, and no copy has to be re-tuned.
				if playing_note.pitch_last != pitch {
					if playing_note.frequencies.len() != unisons {
						playing_note.frequencies.resize(unisons, 0.0);
						playing_note.steps.resize(unisons, 0.0);
						playing_note.anchor_phase.resize(unisons, 0.0);
					}

					// The new frequency starts at this sample, so the phase reference
					// is pinned to the sample before it: whatever the pitch does from
					// here, the absolute read stays true.
					playing_note.anchor_time = playing_note.last_time;

					for i in 0..unisons {
						playing_note.anchor_phase[i] = playing_note.last_phase[i];
					}

					let rate = self.sample_rate as f32;
					let mut highest = 0.0_f32;
					let mut retuned = false;

					for i in 0..unisons {
						let frequency = playing_note.unison_voices[i].frequency * pitch;
						playing_note.frequencies[i] = frequency;
						playing_note.steps[i] = frequency / rate;
						highest = highest.max(frequency.abs());

						if playing_note.pitch_applied[i] != frequency {
							playing_note.pitch_applied[i] = frequency;
							retuned = true;
						}
					}

					// One oscillator serves every unison, so it takes one band limit: the
					// highest copy's, which is the only one that does not alias the rest.
					// Setting it inside the loop kept just the last copy's pitch.
					if retuned && highest > 0.0 {
						self.oscillator.set_pitch(highest, self.sample_rate);
					}

					playing_note.pitch_last = pitch;
				}

				// A phase carried forward is one add a copy, but f32 loses the
				// fraction over minutes; the absolute read puts it back periodically.
				let resync = playing_note.count % PHASE_RESYNC == 0;

				for i in 0..unisons {
					let voice = playing_note.unison_voices[i];
					let frequency = playing_note.frequencies[i];
					let t = if absolute {
						frequency * elapsed + playing_note.last_phase[i]
					} else if resync {
						// Read from the pin rather than from the start of the note: the
						// pitch has moved since then — a glide, a bend, a fast vibrato —
						// and `frequency * time` would snap the phase to where it would
						// have been had the pitch never changed.
						crate::generators::wavetable::wrap01(
							playing_note.anchor_phase[i]
								+ frequency * (time - playing_note.anchor_time),
						)
					} else {
						let next = playing_note.last_phase[i] + playing_note.steps[i];

						if next >= 1.0 { next - 1.0 } else { next }
					};

					playing_note.last_phase[i] = t;

					let samples = self.oscillator.play_at(
						1.0,
						t,
						if self.random_phase_by_channel {
							playing_note.phase_start[i]
						} else {
							std::array::from_fn(|_| playing_note.phase_start[i][0])
						},
					);

					for (channel, output_samples) in output_samples.iter_mut().enumerate() {
						*output_samples += samples[channel] * unison_gain * voice.weight[channel];
					}
				}
				playing_note.last_time = time;
				if let Some(processor) = &self.note_effect {
					processor(&mut output_samples, playing_note, self.sample_rate)
				}
				// `output_samples` already carries the envelope and the velocity: the
				// copies were summed through `unison_gain`. Multiplying by `gain` again
				// made both of them square, so a velocity of half was a quarter of the
				// loudness and the attack curve was the attack applied twice.
				for i in 0..CHANNELS {
					output[i] += output_samples[i];
				}

				playing_note.count += 1;

				true
			});
			!playing_notes.is_empty()
		});
		self.note_playing = note_playing;
		self.note_pool = note_pool;

		for (i, output) in output.iter_mut().enumerate() {
			*output *= self.gain;
			#[cfg(feature = "real_time_demo")]
			{
				self.history[i].push(*output);
			}
			let _ = i;
		}

		output
	}

	#[cfg(feature = "real_time_demo")]
	fn demo_ui(&mut self, ui: &mut egui::Ui, id_prefix: String) {
		use crate::tools::ui_tools::draw_envelope;
		use crate::tools::ui_tools::{gain_ui, synced_time_ui};
		use egui::emath::RectTransform;
		use egui::*;

		CollapsingHeader::new("Oscillator Settings")
			.id_salt(format!("{}_oscillator_settings", id_prefix))
			.show(ui, |ui| {
				self.oscillator
					.demo_ui(ui, format!("{}_oscillator", id_prefix));
			});

		ui.horizontal(|ui| {
			Frame::canvas(ui.style()).show(ui, |ui| {
				const POINTS: usize = 128;
				let (_, rect) = ui.allocate_space(Vec2::splat(100.0));
				let total_time = self.times.total();
				let none_release_time = self.times.held();
				let to_screen =
					RectTransform::from_to(Rect::from_x_y_ranges(0.0..=1.0, -1.0..=0.0), rect);

				let mut positions = vec![Pos2::ZERO; POINTS];

				for (i, position) in positions.iter_mut().enumerate() {
					let time = i as f32 / POINTS as f32 * total_time;
					let sample = if time < none_release_time {
						self.sample_time(time)
					} else {
						self.sample_release_time(time - none_release_time)
							.unwrap_or(0.0)
							* self.sustain_level
					};
					*position = pos2(time / total_time, -sample);
					*position = to_screen * *position;
				}

				ui.painter()
					.extend([Shape::line(positions, (3.0, Color32::WHITE))]);
			});

			Frame::canvas(ui.style()).show(ui, |ui| {
				let (_, rect) = ui.allocate_space(Vec2::splat(100.0));
				let to_screen =
					RectTransform::from_to(Rect::from_x_y_ranges(-1.0..=1.0, -1.0..=0.0), rect);

				let mid_point = (self.unisons - 1) as f32 / 2.0;
				let shapes = (0..self.unisons).map(|i| {
					let index = if mid_point == 0.0 {
						0.0
					} else {
						(i as f32 - mid_point) / mid_point
					};
					let blend = 1.0 - index.abs() * self.unison_blend;
					let index = if index >= 0.0 {
						bend(index, self.unison_bend)
					} else {
						-bend(index.abs(), self.unison_bend)
					};
					let detune_factor = self.unison_detune * index / 2.0;
					let position_1 = to_screen * pos2(detune_factor, -blend);
					let position_2 = to_screen * pos2(detune_factor, 0.0);
					Shape::line(vec![position_1, position_2], (3.0, Color32::WHITE))
				});

				ui.painter().extend(shapes);
			});

			let history = self.history.iter().collect::<Vec<_>>();
			draw_envelope(ui, &history, true);
		});

		ui.separator();

		Grid::new(format!("{}_adsr_grid", id_prefix))
			.num_columns(6)
			.show(ui, |ui| {
				ui.label("Delay time");
				synced_time_ui(
					ui,
					"adsr_delay",
					&mut self.delay,
					&mut self.delay_time,
					0.0..=1000.0,
					"Delay (ms)",
				);
				ui.label("Attack time");
				synced_time_ui(
					ui,
					"adsr_attack",
					&mut self.attack,
					&mut self.attack_time,
					0.0..=1000.0,
					"Attack (ms)",
				);
				ui.label("Hold Time");
				synced_time_ui(
					ui,
					"adsr_hold",
					&mut self.hold,
					&mut self.hold_time,
					0.0..=1000.0,
					"Hold (ms)",
				);
				ui.end_row();

				ui.label("Decay Time");
				synced_time_ui(
					ui,
					"adsr_decay",
					&mut self.decay,
					&mut self.decay_time,
					0.0..=1000.0,
					"Decay (ms)",
				);
				ui.label("Sustain Level");
				gain_ui(ui, &mut self.sustain_level, Some("".to_string()), true);
				ui.label("Release Time");
				synced_time_ui(
					ui,
					"adsr_release",
					&mut self.release,
					&mut self.release_time,
					0.0..=1000.0,
					"Release (ms)",
				);
				ui.end_row();

				ui.label("Attack bend");
				ui.add(Slider::new(&mut self.attack_bend, -10.0..=10.0));
				ui.label("Decay bend");
				ui.add(Slider::new(&mut self.decay_bend, -10.0..=10.0));
				ui.label("Release bend");
				ui.add(Slider::new(&mut self.release_bend, -10.0..=10.0));
				ui.end_row();

				ui.label("Unison");
				ui.add(Slider::new(&mut self.unisons, 1..=32).text(""));
				ui.label("Unison detune");
				ui.add(Slider::new(&mut self.unison_detune, 0.0..=2.0).suffix("notes"));
				ui.label("Unison bend");
				ui.add(Slider::new(&mut self.unison_bend, -10.0..=10.0));
				ui.end_row();

				ui.label("Unison blend");
				ui.add(Slider::new(&mut self.unison_blend, 0.0..=1.0));
				ui.label("Random Phase");
				ui.add(Slider::new(&mut self.random_phase, 0.0..=1.0));
				ui.label("Phase Start");
				ui.add(Slider::new(&mut self.phase_start, 0.0..=1.0));
				ui.end_row();

				ui.label("Pan");
				ui.add(Slider::new(&mut self.pan, -1.0..=1.0));
				ui.label("Random Pan");
				ui.add(Slider::new(&mut self.random_pan, 0.0..=1.0));
				ui.label("Pitch Factor");
				ui.add(Slider::new(&mut self.pitch_factor, 0.25..=4.0).logarithmic(true));
				ui.label("Gain");
				gain_ui(ui, &mut self.gain, Some("".to_string()), false);
				ui.end_row();

				if ui
					.selectable_label(self.random_phase_by_channel, "Random Channel")
					.clicked()
				{
					self.random_phase_by_channel = !self.random_phase_by_channel
				}
			});
	}
}

#[cfg(test)]
mod tests;
