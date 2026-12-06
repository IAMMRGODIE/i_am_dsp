//! The page's own settings: how a drag on the empty canvas answers, and whether
//! a drop snaps.
//!
//! They belong to the person at this machine, not to the patch. The graph's state
//! travels with the project, so a setting kept there would change the canvas of
//! whoever opened it next; these live in `~/.i_am_patch/prefs.json`, beside the
//! card the broker leaves behind.

use std::path::{Path, PathBuf};

/// What a drag on the empty canvas does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DragMode {
	/// The drag covers a box and picks every card it touches.
	#[default]
	Box,
	/// The drag moves the graph; a pick is then one modifier away.
	Pan,
}

impl DragMode {
	/// The name the page and the file both use for this mode.
	pub fn name(self) -> &'static str {
		match self {
			DragMode::Box => "box",
			DragMode::Pan => "pan",
		}
	}

	/// The mode a name stands for, or `None` when it names none.
	pub fn parse(name: &str) -> Option<Self> {
		match name {
			"box" => Some(DragMode::Box),
			"pan" => Some(DragMode::Pan),
			_ => None,
		}
	}
}

/// What this machine's page does, with the defaults the page shipped with.
///
/// Every field defaults to the behaviour before there was a file: a missing,
/// empty or half-written file is a working page, not a broken one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prefs {
	/// What a drag on the empty canvas does.
	pub canvas_drag: DragMode,
	/// Whether a card dropped on the canvas lands on the grid.
	pub snap: bool,
	/// How finely a curve's editor divides its axis: the number of steps, or 0
	/// for a free hand. Only the ladder below is kept, because a grid nobody can
	/// see is a setting that looks broken.
	pub curve_grid: u32,
}

impl Default for Prefs {
	fn default() -> Self {
		Self {
			canvas_drag: DragMode::Box,
			snap: true,
			curve_grid: 16,
		}
	}
}

/// Where these settings live unless a caller says otherwise:
/// `~/.i_am_patch/prefs.json`, or `I_AM_PATCH_PREFS` when that names a file.
///
/// The same directory as the broker's card, and the same home lookup: one place
/// for what this machine remembers about the patcher. The variable is the
/// page-side equivalent of the broker's `--card`: a second setup on the same
/// machine -- a preview, a test, a host that keeps its own files elsewhere --
/// should be able to keep its own settings instead of writing over the first.
pub fn default_path() -> PathBuf {
	if let Some(path) = std::env::var_os("I_AM_PATCH_PREFS") {
		return PathBuf::from(path);
	}

	let home = std::env::var_os("USERPROFILE")
		.or_else(|| std::env::var_os("HOME"))
		.map(PathBuf::from)
		.unwrap_or_default();

	home.join(".i_am_patch").join("prefs.json")
}

impl Prefs {
	/// The settings in a file, or the defaults when it is missing or is not what
	/// this wrote.
	///
	/// A file edited by hand is the same case: one misspelling must not be a page
	/// that refuses to open, because the page is where it would be put right.
	pub fn read(path: &Path) -> Prefs {
		let Ok(text) = std::fs::read_to_string(path) else {
			return Prefs::default();
		};

		Prefs::default().with(&serde_json::from_str::<serde_json::Value>(&text).unwrap_or_default())
	}

	/// These settings with whatever this value carries applied, ignoring the rest.
	fn with(mut self, value: &serde_json::Value) -> Prefs {
		if let Some(mode) = value
			.get("canvas_drag")
			.and_then(serde_json::Value::as_str)
			.and_then(DragMode::parse)
		{
			self.canvas_drag = mode;
		}

		if let Some(snap) = value.get("snap").and_then(serde_json::Value::as_bool) {
			self.snap = snap;
		}

		if let Some(grid) = value
			.get("curve_grid")
			.and_then(serde_json::Value::as_u64)
			.and_then(|grid| u32::try_from(grid).ok())
			.filter(|grid| is_curve_grid(*grid))
		{
			self.curve_grid = grid;
		}

		self
	}

	/// Applies what a request asked for, and refuses a value that is not one.
	///
	/// True when it applied something. A key this version does not know is
	/// ignored rather than refused, so a page newer than the server is not told
	/// its settings are wrong; and a request that changed nothing does not
	/// rewrite the file.
	pub fn set(&mut self, value: &serde_json::Value) -> Result<bool, String> {
		let mut applied = false;

		if let Some(mode) = value.get("canvas_drag") {
			let name = mode.as_str().unwrap_or_default();

			match DragMode::parse(name) {
				Some(mode) => {
					self.canvas_drag = mode;
					applied = true;
				}
				None => return Err(format!("\"{name}\" is not a drag: box or pan")),
			}
		}

		if let Some(snap) = value.get("snap") {
			match snap.as_bool() {
				Some(on) => {
					self.snap = on;
					applied = true;
				}
				None => return Err("snap is true or false".to_string()),
			}
		}

		if let Some(grid) = value.get("curve_grid") {
			let Some(number) = grid.as_u64().and_then(|grid| u32::try_from(grid).ok()) else {
				return Err("curve_grid is a whole number".to_string());
			};

			if is_curve_grid(number) {
				self.curve_grid = number;
				applied = true;
			} else {
				return Err(format!(
					"{number} is not a curve grid: 4, 8, 16, 32, 64, or 0 for none"
				));
			}
		}

		Ok(applied)
	}

	/// These settings as the page reads them back.
	pub fn json(&self) -> serde_json::Value {
		serde_json::json!({
			"canvas_drag": self.canvas_drag.name(),
			"snap": self.snap,
			"curve_grid": self.curve_grid
		})
	}

	/// Writes the settings, through a temporary file so a crash in the middle
	/// leaves the old ones readable.
	pub fn write(&self, path: &Path) -> std::io::Result<()> {
		if let Some(directory) = path.parent() {
			std::fs::create_dir_all(directory)?;
		}

		let text = format!("{}\n", self.json());
		let temporary = path.with_extension("json.tmp");

		std::fs::write(&temporary, &text)?;

		if std::fs::rename(&temporary, path).is_err() {
			// Windows will not replace a file another handle holds open, and these
			// settings are a line long: writing in place is the fallback rather
			// than a setting that silently stops being kept.
			let _ = std::fs::remove_file(&temporary);
			std::fs::write(path, text)?;
		}

		Ok(())
	}
}

/// Whether a number is a division a curve's grid may take: 0 is a free hand.
///
/// A ladder rather than a range: these are the counts a person divides by, and a
/// grid of 7 has no name.
fn is_curve_grid(divisions: u32) -> bool {
	matches!(divisions, 0 | 4 | 8 | 16 | 32 | 64)
}

#[cfg(test)]
mod tests {
	use super::*;

	/// A file of this test's own, so two tests never race for one path.
	fn scratch(name: &str) -> PathBuf {
		let path = std::env::temp_dir().join(format!("i_am_patch_prefs_{name}.json"));
		let _ = std::fs::remove_file(&path);

		path
	}

	#[test]
	fn the_defaults_are_the_page_that_shipped_without_a_file() {
		let prefs = Prefs::default();

		assert_eq!(prefs.canvas_drag, DragMode::Box);
		assert!(prefs.snap);
		assert_eq!(prefs.curve_grid, 16);
	}

	#[test]
	fn a_missing_file_is_the_defaults() {
		assert_eq!(Prefs::read(&scratch("missing")), Prefs::default());
	}

	#[test]
	fn what_was_written_comes_back() {
		let path = scratch("round_trip");
		let prefs = Prefs {
			canvas_drag: DragMode::Pan,
			snap: false,
			curve_grid: 8,
		};

		prefs.write(&path).expect("a write");
		assert_eq!(Prefs::read(&path), prefs);

		// Twice: the file is replaced, not appended to.
		let other = Prefs {
			canvas_drag: DragMode::Box,
			snap: true,
			curve_grid: 0,
		};

		other.write(&path).expect("a second write");
		assert_eq!(Prefs::read(&path), other);

		let _ = std::fs::remove_file(&path);
	}

	#[test]
	fn a_curve_grid_is_one_of_the_counts_people_divide_by() {
		let mut prefs = Prefs::default();

		assert!(
			prefs
				.set(&serde_json::json!({ "curve_grid": 8 }))
				.expect("a grid")
		);
		assert_eq!(prefs.curve_grid, 8);

		assert!(
			prefs
				.set(&serde_json::json!({ "curve_grid": 0 }))
				.expect("off")
		);
		assert_eq!(prefs.curve_grid, 0);

		// A count nobody can see as a grid is refused rather than kept.
		assert!(prefs.set(&serde_json::json!({ "curve_grid": 7 })).is_err());
		assert_eq!(prefs.curve_grid, 0);
	}

	#[test]
	fn a_file_someone_broke_is_the_defaults() {
		let path = scratch("broken");
		std::fs::write(&path, "{ this is not json").expect("a broken file");

		assert_eq!(Prefs::read(&path), Prefs::default());

		let _ = std::fs::remove_file(&path);
	}

	#[test]
	fn a_file_that_names_one_key_keeps_the_rest() {
		let path = scratch("partial");
		std::fs::write(&path, r#"{"snap": false}"#).expect("a partial file");

		let prefs = Prefs::read(&path);

		assert_eq!(prefs.canvas_drag, DragMode::Box);
		assert!(!prefs.snap);

		let _ = std::fs::remove_file(&path);
	}

	#[test]
	fn a_name_that_is_not_a_drag_is_refused() {
		let mut prefs = Prefs::default();
		let error = prefs
			.set(&serde_json::json!({ "canvas_drag": "orbit" }))
			.expect_err("orbit is not a drag");

		assert!(error.contains("box or pan"), "{error}");
		assert_eq!(prefs, Prefs::default());
	}

	#[test]
	fn a_key_this_version_does_not_know_is_ignored() {
		let mut prefs = Prefs::default();

		assert_eq!(prefs.set(&serde_json::json!({ "wheel": "pan" })), Ok(false));
		assert_eq!(prefs.set(&serde_json::json!({ "snap": false })), Ok(true));
		assert!(!prefs.snap);
	}
}
