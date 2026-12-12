//! Ring buffer implementation.

use std::ops::Index;
use std::ops::IndexMut;
use std::ops::Range;

use rand::random_range;
use rand_distr::uniform::SampleRange;
use rand_distr::uniform::SampleUniform;

use crate::prelude::Parameter;
use crate::prelude::Parameters;
use crate::prelude::SetValue;

/// A ring buffer implementation.
pub struct RingBuffer<T: Default> {
	capacity: usize,
	current_pos: usize,
	buffer: Vec<T>,
}

impl<T: Default + Clone> RingBuffer<T> {
	/// Extends the buffer with the given length by cloning the default value.
	///
	/// Returns `false` if the buffer's capacity is less than the given length.
	pub fn extend_defaults(&mut self, len: usize) -> bool {
		if self.capacity() < len {
			return false;
		}

		for _ in 0..len {
			self.push(T::default());
		}

		true
	}

	/// Resizes the buffer to the given capacity, keeping what it holds.
	///
	/// The samples that survive are the last `min(old, new)` of the old buffer,
	/// oldest first, with the write head after them. Resetting the head instead let
	/// a comb or a delay line replay a one-sample integrator until it refilled.
	pub fn resize(&mut self, new_capacity: usize) {
		let new_capacity = new_capacity.max(1);

		if new_capacity == self.capacity {
			return;
		}

		let keep = self.capacity.min(new_capacity);
		let mut buffer = Vec::with_capacity(new_capacity);

		// The last `keep` samples of the old order, oldest first: growing keeps
		// everything, shrinking keeps what is playing now.
		for index in 0..keep {
			let at = (self.current_pos + self.capacity - keep + index) % self.capacity;

			buffer.push(self.buffer[at].clone());
		}

		buffer.resize(new_capacity, T::default());
		self.buffer = buffer;
		self.capacity = new_capacity;
		self.current_pos = 0;
	}
}

impl<T: Default + SampleUniform> RingBuffer<T> {
	/// using the given range to fill the buffer with random values.
	pub fn fill_random<R: SampleRange<T> + Clone>(&mut self, range: R) {
		for i in 0..self.capacity {
			self.buffer[i] = random_range(range.clone());
		}

		self.current_pos = 0;
	}
}

impl<T: Default> RingBuffer<T> {
	/// Creates a new ring buffer with the given capacity.
	pub fn new(capacity: usize) -> Self {
		Self {
			capacity,
			current_pos: 0,
			buffer: (0..capacity).map(|_| T::default()).collect(),
		}
	}

	/// Returns the capacity of the buffer.
	pub fn capacity(&self) -> usize {
		self.capacity
	}

	/// Pushes a new value to the end of the buffer.
	pub fn push(&mut self, value: T) {
		self.buffer[self.current_pos] = value;
		self.current_pos = (self.current_pos + 1) % self.capacity;
	}

	/// Clears the buffer by setting all values to their default value.
	pub fn clear(&mut self) {
		for i in 0..self.capacity {
			self.buffer[i] = T::default();
		}
		self.current_pos = 0;
	}

	/// Returns the current position of the buffer.
	pub fn current_pos(&self) -> usize {
		self.current_pos
	}

	/// Sets the current position of the buffer.
	pub fn set_current_pos(&mut self, pos: usize) {
		self.current_pos = pos % self.capacity;
	}

	/// Returns a reference to the underlying buffer.
	///
	/// Note: This buffer's start position may not be same with [`Self::current_pos`]
	/// unless [`Self::current_pos`] returns 0.
	pub fn underlying_buffer(&self) -> &[T] {
		&self.buffer
	}

	/// Returns a mutable reference to the underlying buffer.
	///
	/// Note: This buffer's start position may not be same with [`Self::current_pos`]
	/// unless [`Self::current_pos`] returns 0.
	pub fn underlying_buffer_mut(&mut self) -> &mut [T] {
		&mut self.buffer
	}

	/// Returns an iterator over the buffer's values in the given range.
	pub fn range(&'_ self, range: Range<usize>) -> RangendRingBufferIterator<'_, T> {
		RangendRingBufferIterator {
			buffer: &self.buffer,
			current_pos: self.current_pos,
			start: range.start,
			end: range.end,
		}
	}

	/// Returns an iterator over the buffer's values.
	pub fn iter(&'_ self) -> RangendRingBufferIterator<'_, T> {
		self.range(0..self.capacity)
	}

	/// Fills the buffer with the given value.
	pub fn fill_with<F: Fn(usize) -> T>(&mut self, f: F) {
		for i in 0..self.capacity {
			self.buffer[i] = f(i);
		}

		self.current_pos = 0;
	}

	// pub(crate) fn set_current_pos(&mut self, pos: usize) {
	// 	self.current_pos = pos;
	// }

	// pub(crate) fn replace_underlying_buffer(&mut self, buffer: Vec<T>) {
	// 	self.buffer = buffer;
	// }
}

impl<T: Default> Index<usize> for RingBuffer<T> {
	type Output = T;

	fn index(&self, idx: usize) -> &T {
		&self.buffer[(idx + self.current_pos) % self.capacity]
	}
}

// impl<T: Default> Index<usize> for &RingBuffer<T> {
// 	type Output = T;

// 	fn index(&self, idx: usize) -> &T {
// 		&self.buffer[(idx + self.current_pos) % self.capacity]
// 	}
// }

impl<T: Default> Index<isize> for RingBuffer<T> {
	type Output = T;

	fn index(&self, idx: isize) -> &T {
		let mut idx = idx % self.capacity as isize;
		if idx < 0 {
			idx += self.capacity as isize;
		}
		&self[idx as usize]
	}
}

impl<T: Default> IndexMut<usize> for RingBuffer<T> {
	fn index_mut(&mut self, idx: usize) -> &mut T {
		&mut self.buffer[(idx + self.current_pos) % self.capacity]
	}
}

impl<T: Default> IndexMut<isize> for RingBuffer<T> {
	fn index_mut(&mut self, idx: isize) -> &mut T {
		let mut idx = idx % self.capacity as isize;
		if idx < 0 {
			idx += self.capacity as isize;
		}
		&mut self[idx as usize]
	}
}

impl<T: Default> Index<i32> for RingBuffer<T> {
	type Output = T;

	fn index(&self, idx: i32) -> &T {
		let mut idx = idx % self.capacity as i32;
		if idx < 0 {
			idx += self.capacity as i32;
		}
		&self[idx as usize]
	}
}
impl<T: Default> IndexMut<i32> for RingBuffer<T> {
	fn index_mut(&mut self, idx: i32) -> &mut T {
		let mut idx = idx % self.capacity as i32;
		if idx < 0 {
			idx += self.capacity as i32;
		}
		&mut self[idx as usize]
	}
}

impl<T: Default> Default for RingBuffer<T> {
	fn default() -> Self {
		Self::new(0)
	}
}

impl<T: Default + Clone> Clone for RingBuffer<T> {
	fn clone(&self) -> Self {
		Self {
			capacity: self.capacity,
			current_pos: self.current_pos,
			buffer: self.buffer.clone(),
		}
	}
}

/// An iterator over the values in a ring buffer.
pub struct RangendRingBufferIterator<'a, T: Default> {
	buffer: &'a [T],
	current_pos: usize,
	start: usize,
	end: usize,
}

impl<'a, T: Default> DoubleEndedIterator for RangendRingBufferIterator<'a, T> {
	fn next_back(&mut self) -> Option<Self::Item> {
		if self.start == self.end {
			None
		} else {
			self.end -= 1;
			let idx = (self.end + self.current_pos) % self.buffer.len();
			Some(&self.buffer[idx])
		}
	}
}

impl<'a, T: Default> ExactSizeIterator for RangendRingBufferIterator<'a, T> {
	fn len(&self) -> usize {
		self.end - self.start
	}
}

impl<'a, T: Default> Iterator for RangendRingBufferIterator<'a, T> {
	type Item = &'a T;

	fn next(&mut self) -> Option<Self::Item> {
		if self.start == self.end {
			None
		} else {
			let idx = (self.start + self.current_pos) % self.buffer.len();
			let result = &self.buffer[idx];
			self.start += 1;
			Some(result)
		}
	}
}

impl<T: Default + Parameters> Parameters for RingBuffer<T> {
	fn get_parameters(&self) -> Vec<Parameter> {
		self.buffer.get_parameters()
	}

	fn set_parameter(&mut self, identifier: &str, value: SetValue) -> bool {
		self.buffer.set_parameter(identifier, value)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn tail(buffer: &RingBuffer<f32>) -> Vec<f32> {
		(0..4).map(|index| buffer[index]).collect()
	}

	/// Resizing keeps the samples that are still playing, oldest first, so a comb
	/// or a delay line does not replay a one-sample integrator until it refills.
	#[test]
	fn a_resize_keeps_the_tail() {
		let mut buffer = RingBuffer::new(4);

		for value in [1.0_f32, 2.0, 3.0, 4.0] {
			buffer.push(value);
		}

		assert_eq!(tail(&buffer), vec![1.0_f32, 2.0, 3.0, 4.0]);

		buffer.resize(6);

		assert_eq!(tail(&buffer), vec![1.0_f32, 2.0, 3.0, 4.0]);

		buffer.push(5.0);
		assert_eq!(buffer[5], 5.0_f32);
	}

	#[test]
	fn a_resize_down_keeps_the_newest() {
		let mut buffer = RingBuffer::new(4);

		for value in [1.0_f32, 2.0, 3.0, 4.0] {
			buffer.push(value);
		}

		buffer.resize(2);

		assert_eq!(
			(0..2).map(|index| buffer[index]).collect::<Vec<f32>>(),
			vec![3.0, 4.0]
		);
	}
}
