//! Pages a curve editor owns and the audio thread reads.
//!
//! A page editor writes whole pages; a processor reads them while it renders.
//! Copying the points every block would allocate, so the generation is an atomic
//! of its own and the pages behind it are only touched when a processor rebuilds
//! from them: that path allocates anyway, and it is the one moment the pages have
//! to stay still. Nothing here knows what a page point is: the filter's
//! breakpoints, a spectral effect's threshold curve, and a wavetable's frames are
//! all just page lists.
//!
//! Starting the pages and making sure a page has enough points stay with the
//! caller, which is the only one that knows what an empty page should be.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// One immutable set of pages, and the counter that moves when they change.
pub struct PageSnapshot<P> {
	generation: u64,
	pages: Vec<Vec<P>>,
}

impl<P> PageSnapshot<P> {
	/// Moves every time the pages are replaced.
	pub fn generation(&self) -> u64 {
		self.generation
	}

	/// Every page, in the order the morph walks them.
	pub fn pages(&self) -> &[Vec<P>] {
		&self.pages
	}
}

/// The pages a curve editor writes and a processor reads.
///
/// The generation is a plain atomic, so the per-block (and, for a spectral
/// effect, per-bin) question "are these pages stale?" is one load and no
/// reference count. The pages are cloned out of a mutex only when a processor
/// rebuilds from a new set, which is the moment it has to hold them still; that
/// path builds its tables anyway.
///
/// The scheme this replaces swapped an `Arc` pointer and took a strong count on
/// what it loaded. Between the load and the count the writer could drop the old
/// snapshot, freeing it under the reader, and an audio thread that was the last
/// owner would free on the audio thread.
pub struct CurvePages<P> {
	generation: AtomicU64,
	current: Mutex<Arc<PageSnapshot<P>>>,
}

impl<P> CurvePages<P> {
	/// A page set that starts with a single page.
	pub fn new(first: Vec<P>) -> Self {
		Self {
			generation: AtomicU64::new(0),
			current: Mutex::new(Arc::new(PageSnapshot {
				generation: 0,
				pages: vec![first],
			})),
		}
	}

	/// Every page now, for a card or a state save.
	pub fn pages(&self) -> Vec<Vec<P>>
	where
		P: Clone,
	{
		self.snapshot().pages.clone()
	}

	/// Moves whenever the pages change.
	pub fn generation(&self) -> u64 {
		self.generation.load(Ordering::Acquire)
	}

	/// A shared snapshot, for a processor that is about to rebuild from it.
	pub fn snapshot(&self) -> Arc<PageSnapshot<P>> {
		self.current.lock().expect("the curve pages").clone()
	}

	/// Replaces every page.
	///
	/// The list must not be empty: a page set always has at least the page a
	/// caller started with, because a processor indexes it without a check.
	pub fn replace(&self, pages: Vec<Vec<P>>) {
		assert!(!pages.is_empty(), "a page set keeps at least one page");

		let generation = self.generation.load(Ordering::Relaxed) + 1;
		let data = Arc::new(PageSnapshot { generation, pages });

		*self.current.lock().expect("the curve pages") = data;
		// Published after the pages, so a reader that sees the new generation
		// finds the set it belongs to.
		self.generation.store(generation, Ordering::Release);
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// A reader that took a snapshot keeps the pages it started with, even after
	/// the writer replaces them: a processor rebuilds from one stable set.
	#[test]
	fn a_snapshot_survives_a_replacement() {
		let pages = CurvePages::new(vec![1.0, 2.0]);
		let before = pages.snapshot();

		pages.replace(vec![vec![3.0]]);

		assert_eq!(before.pages(), &[vec![1.0, 2.0]]);
		assert_eq!(pages.pages(), vec![vec![3.0]]);
	}

	/// Every replacement moves the generation, which is the only thing a
	/// processor has to compare to know that it is stale.
	#[test]
	fn a_replacement_moves_the_generation() {
		let pages = CurvePages::new(vec![0.0]);
		let first = pages.generation();

		pages.replace(vec![vec![1.0]]);

		assert!(pages.generation() > first);
	}

	/// A page set always starts with the page its owner handed over.
	#[test]
	fn a_new_set_starts_with_its_first_page() {
		let pages = CurvePages::new(vec![7.0, 8.0]);

		assert_eq!(pages.pages(), vec![vec![7.0, 8.0]]);
		assert_eq!(pages.generation(), 0);
	}

	/// A snapshot taken while the writer is replacing is one whole published set:
	/// its pages and its generation move together.
	#[test]
	fn a_snapshot_is_one_published_set() {
		let pages = Arc::new(CurvePages::new(vec![0.0]));
		let writer = {
			let pages = pages.clone();

			std::thread::spawn(move || {
				for index in 1..=200u64 {
					pages.replace(vec![vec![index as f32]]);
				}
			})
		};

		while !writer.is_finished() {
			let snapshot = pages.snapshot();

			assert_eq!(
				snapshot.pages()[0][0],
				snapshot.generation() as f32,
				"a reader saw pages from another generation"
			);
		}

		writer.join().expect("the writer finished");
	}
}
