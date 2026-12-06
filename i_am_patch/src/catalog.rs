//! The node catalog the patch page draws its menu and cards from.
//!
//! The product pages describe a product once, in its faceplate and its
//! parameter metadata; this module is the other reader of that description, so
//! a product's sections, pages and heroes reach the patch card through the same
//! code the product's own page uses. Both the editor example and the plug-in
//! serve this one catalog, so the two cannot drift.

use serde_json::{Value, json};

use crate::graph::{NodeDesc, PortDesc, SignalKind, catalog};

/// Every node kind, as the page reads it.
pub fn kinds_json() -> Vec<Value> {
	catalog().iter().map(kind_json).collect()
}

/// The product a kind is built from, when it is one.
///
/// The bare `filter` and `gain` names are the rack's, not the graph's; the
/// graph's products are `mod:` and `synth:`.
pub fn product_module(kind: &str) -> Option<&str> {
	match kind {
		"filter" => Some("filter"),
		"gain" => Some("gain"),
		_ => kind.strip_prefix("mod:"),
	}
}

fn kind_json(kind: &NodeDesc) -> Value {
	let port = |port: &PortDesc| {
		json!({
			"name": port.name,
			"kind": match port.kind {
				SignalKind::Midi => "midi",
				SignalKind::Control => "control",
				SignalKind::Audio(_) => "audio",
				SignalKind::Wavetable => "wavetable",
				SignalKind::Osc => "osc",
			},
			"optional": port.optional,
		})
	};

	let mut controls: Vec<Value> = Vec::new();
	let mut hero: Option<String> = None;
	let mut mode: Option<&'static str> = None;
	let mut header: &'static [&'static str] = &[];
	let mut visible: Option<Vec<(i32, Vec<&'static str>)>> = None;
	let mut switches: Vec<Value> = Vec::new();
	let mut accent = "#e07a2f";
	let mut face: Option<(f32, f32)> = None;
	let mut pages: Vec<Value> = Vec::new();
	let mut grouped: Vec<Value> = Vec::new();
	let mut title: Option<String> = None;
	let mut script = false;
	let mut clear = false;

	if let Some(module) = product_module(kind.id)
		&& let Some(descriptor) = i_am_effects::catalog::get(module)
	{
		let sections = i_am_web_gui::sections(&descriptor.parameters());
		hero = sections.iter().find_map(|section| section.hero.clone());
		mode = descriptor.mode;
		header = descriptor.header;
		visible = descriptor.visible.map(|rows| {
			rows.iter()
				.map(|(mode, names)| (*mode, names.to_vec()))
				.collect()
		});
		accent = descriptor.accent;
		face = i_am_effects::catalog::face(descriptor.id);
		switches = descriptor
			.switches
			.iter()
			.map(|row| json!({ "control": row.control, "on": row.on, "off": row.off }))
			.collect::<Vec<Value>>();

		for section in &sections {
			for control in &section.controls {
				controls.push(serde_json::to_value(control).unwrap_or(Value::Null));
			}
		}

		grouped = sections_json(&sections, &[]);
		pages = pages_json(i_am_effects::catalog::pages(module), &sections);
		script = matches!(module, "script_mapper" | "script_distortion");
		clear = matches!(
			module,
			"convolver" | "delay" | "reverb" | "schroeder" | "ir_reverb"
		);
	}

	// A table node shows its product's table page: the same controls, hero and
	// accent as the product, without the envelope and voice pages the graph's
	// own envelope owns.
	if let Some(product) = kind.id.strip_prefix("table:")
		&& let Some(descriptor) = crate::synths::synth(product)
	{
		let faceplate = (descriptor.faceplate)();
		let mut sections: Vec<i_am_web_gui::Section> =
			i_am_web_gui::sections(&(descriptor.parameters)())
				.into_iter()
				.filter(|section| !matches!(section.name.as_deref(), Some("Envelope" | "Voice")))
				.collect();

		// The output stage (gain, pitch, pan) belongs to the envelope node: a
		// table is read by it, not played by itself.
		let hero_name = sections.iter().find_map(|section| section.hero.clone());

		for section in &mut sections {
			section.controls.retain(|control| {
				!matches!(
					control.id.as_str(),
					"gain" | "pitch" | "pitch_factor" | "pan"
				)
			});
		}

		sections.retain(|section| !section.controls.is_empty());

		let hidden = faceplate.hidden.unwrap_or(&[]);

		hero = hero_name;
		accent = faceplate.accent;
		title = Some(faceplate.title.to_string());
		script = faceplate.script;
		// The product's own face size: the table pages were laid out for it, and
		// Additive and Script need the width for their rows.
		face = Some(faceplate.size);

		for section in &sections {
			for control in &section.controls {
				if hidden.contains(&control.id.as_str()) {
					continue;
				}

				controls.push(serde_json::to_value(control).unwrap_or(Value::Null));
			}
		}

		grouped = sections_json(&sections, hidden);
		pages = sections
			.iter()
			.map(|section| {
				let name = section.name.clone().unwrap_or_default();

				json!({ "name": name.clone(), "sections": [name], "hero": section.hero.clone() })
			})
			.collect();
	}

	// A synth product takes its card from its own faceplate and schema.
	if let Some(synth) = kind.id.strip_prefix("synth:")
		&& let Some(descriptor) = crate::synths::synth(synth)
	{
		let faceplate = (descriptor.faceplate)();
		let sections = i_am_web_gui::sections(&(descriptor.parameters)());
		hero = sections.iter().find_map(|section| section.hero.clone());
		accent = faceplate.accent;
		face = Some(faceplate.size);
		title = Some(faceplate.title.to_string());
		mode = faceplate.mode;
		header = faceplate.header.unwrap_or(&[]);
		visible = faceplate.visible.map(|rows| {
			rows.iter()
				.map(|(mode, names)| (*mode, names.to_vec()))
				.collect()
		});
		switches = faceplate
			.switches
			.unwrap_or(&[])
			.iter()
			.map(|row| json!({ "control": row.control, "on": row.on, "off": row.off }))
			.collect::<Vec<Value>>();
		pages = pages_json(faceplate.pages.unwrap_or(&[]), &sections);
		let hidden = faceplate.hidden.unwrap_or(&[]);
		script = faceplate.script;
		clear = faceplate.clear;
		grouped = sections_json(&sections, hidden);

		for section in &sections {
			for control in &section.controls {
				if hidden.contains(&control.id.as_str()) {
					continue;
				}

				controls.push(serde_json::to_value(control).unwrap_or(Value::Null));
			}
		}
	}

	// The envelope node borrows the products' envelope and voice pages: the same
	// controls, heroes and one Sync switch, without a product around them.
	if kind.id == "adsr" {
		let mut sections = i_am_web_gui::sections(&crate::graph::adsr_parameters());

		// The output page's picture is the oscillator the envelope plays, not a
		// product's own drawing.
		for section in &mut sections {
			if section.name.as_deref() == Some("Shape") {
				section.hero = Some("patch-osc".to_string());
			}
		}

		hero = sections.iter().find_map(|section| section.hero.clone());
		// The envelope page holds nine knobs in a row: the card needs the room a
		// product face gives them, and a little more than they strictly take, or the
		// row sits edge to edge with the labels touching each other.
		face = Some((780.0, 380.0));
		header = ADSR_HEADER;
		switches = ADSR_SWITCHES
			.iter()
			.map(|row| json!({ "control": row.control, "on": row.on, "off": row.off }))
			.collect();

		for section in &sections {
			for control in &section.controls {
				if ADSR_HIDDEN.contains(&control.id.as_str()) {
					continue;
				}

				controls.push(serde_json::to_value(control).unwrap_or(Value::Null));
			}
		}

		grouped = sections_json(&sections, ADSR_HIDDEN);
		pages = pages_json(ADSR_PAGES, &sections);
	}

	// The control envelope is the audio envelope's Envelope page, without an
	// oscillator to feed or a voice to spread: the same nine knobs under the same
	// picture, and the note's velocity beside them.
	if kind.id == "env:note" {
		let mut sections = i_am_web_gui::sections(&crate::graph::adsr_parameters());

		sections.retain(|section| section.name.as_deref() == Some("Envelope"));

		for section in &mut sections {
			// The per-stage sync toggles stay the audio envelope's: this node has the
			// one envelope-wide switch in its header, like the audio card.
			section.controls.retain(|control| {
				matches!(
					control.id.as_str(),
					"delay_time"
						| "attack_time"
						| "attack_bend"
						| "hold_time"
						| "decay_time"
						| "decay_bend"
						| "sustain_level"
						| "release_time"
						| "release_bend"
						| "sync"
						| "delay.beats"
						| "attack.beats"
						| "hold.beats"
						| "decay.beats"
						| "release.beats"
				)
			});
			section.controls.push(velocity_control());
		}

		// This card's own picture: it draws delay, hold and the bends, and it knows
		// the Sync switch, which the product envelope hero does not.
		for section in &mut sections {
			section.hero = Some("patch-envelope".to_string());
		}

		hero = sections.iter().find_map(|section| section.hero.clone());
		// The Sync switch trades the free lengths for musical ones, in the header
		// where the audio envelope keeps its own.
		header = &["sync"];
		switches = [i_am_web_gui::Switch::new(
			"sync",
			BEAT_CONTROLS,
			TIME_CONTROLS,
		)]
		.iter()
		.map(|row| json!({ "control": row.control, "on": row.on, "off": row.off }))
		.collect();
		// Eleven controls on one page: the room the audio envelope's page takes.
		face = Some((860.0, 300.0));
		pages = pages_json(
			&[i_am_web_gui::Page::new("Envelope", &["Envelope"])],
			&sections,
		);

		for section in &sections {
			for control in &section.controls {
				controls.push(serde_json::to_value(control).unwrap_or(Value::Null));
			}
		}

		grouped = sections_json(&sections, &[]);
	}

	// A source with a Sync switch trades its free rate for beats.
	switches = match kind.id {
		"lfo" | "random" | "table" => vec![json!({
			"control": "sync",
			"on": ["beats"],
			"off": ["rate"],
		})],
		_ => switches,
	};

	// The control sources keep the rack's colours.
	accent = match kind.id {
		"lfo" => "#4c8dff",
		"envelope" => "#35c77a",
		"random" => "#ff9a3d",
		"table" => "#c8e04a",
		"pitch" => "#b08cff",
		"midi" => "#ff6f91",
		_ => accent,
	};

	json!({
		"id": kind.id,
		"name": kind.name,
		"inputs": kind.inputs.iter().map(port).collect::<Vec<_>>(),
		"outputs": kind.outputs.iter().map(port).collect::<Vec<_>>(),
		"params": kind.params.iter().map(|p| json!([p.name, p.default])).collect::<Vec<_>>(),
		"param_meta": kind.params.iter().map(|p| json!({
			"name": p.name,
			"min": p.min,
			"max": p.max,
			"log": p.logarithmic,
			"step": p.step,
			"choices": p.choices,
			"boolean": p.boolean,
			"unit": p.unit,
		})).collect::<Vec<_>>(),
		"controls": controls,
		"hero": hero,
		"mode": mode,
		"header": header,
		"visible": visible,
		"switches": switches,
		"accent": accent,
		"face": face.map(|(width, height)| [width, height]),
		"title": title,
		"pages": pages,
		"sections": grouped,
		"script": script,
		"clear": clear,
	})
}

/// The sections a product's page draws, with the hidden controls left out.
fn sections_json(sections: &[i_am_web_gui::Section], hidden: &[&str]) -> Vec<Value> {
	sections
		.iter()
		.map(|section| {
			json!({
				"name": section.name.clone().unwrap_or_default(),
				"hero": section.hero.clone(),
				"controls": section
					.controls
					.iter()
					.filter(|control| !hidden.contains(&control.id.as_str()))
					.map(|control| serde_json::to_value(control).unwrap_or(Value::Null))
					.collect::<Vec<Value>>(),
			})
		})
		.collect()
}

/// The five stages' musical lengths, in the order the page shows them.
const BEAT_CONTROLS: &[&str] = &[
	"delay.beats",
	"attack.beats",
	"hold.beats",
	"decay.beats",
	"release.beats",
];

/// The same stages as free lengths, which the Sync switch takes away.
const TIME_CONTROLS: &[&str] = &[
	"delay_time",
	"attack_time",
	"hold_time",
	"decay_time",
	"release_time",
];

/// The note's velocity knob, which the audio envelope does not have: it scales
/// the whole contour rather than one stage of it.
fn velocity_control() -> i_am_web_gui::Control {
	i_am_web_gui::Control {
		id: "velocity".to_string(),
		label: "Velocity".to_string(),
		kind: i_am_web_gui::Kind::Float,
		unit: "percent",
		min: 0.0,
		max: 1.0,
		default: 0.5,
		log: false,
		bipolar: false,
		step: None,
		widget: "knob",
		size: "medium",
		order: Some(20),
		choices: None,
		hint: Some("How much of the note's velocity reaches the contour.".to_string()),
	}
}

/// The envelope node's pages: the oscillator's output stage, the envelope, and
/// the voice's unisons. The products' own pages are not here.
const ADSR_PAGES: &[i_am_web_gui::Page] = &[
	i_am_web_gui::Page::new("Shape", &["Shape"]),
	i_am_web_gui::Page::new("Envelope", &["Envelope"]),
	i_am_web_gui::Page::new("Voice", &["Voice"]),
];

/// The envelope node keeps the sync switch in its header, like a product face.
const ADSR_HEADER: &[&str] = &["sync"];

/// The per-stage sync toggles stay the host's: the face has one for the envelope.
const ADSR_HIDDEN: &[&str] = &[
	"delay.sync",
	"attack.sync",
	"hold.sync",
	"decay.sync",
	"release.sync",
];

/// The envelope's one Sync switch trades the free lengths for musical ones.
const ADSR_SWITCHES: &[i_am_web_gui::Switch] = &[i_am_web_gui::Switch::new(
	"sync",
	&[
		"delay.beats",
		"attack.beats",
		"hold.beats",
		"decay.beats",
		"release.beats",
	],
	&[
		"delay_time",
		"attack_time",
		"hold_time",
		"decay_time",
		"release_time",
	],
)];

/// The pages a product splits into, each naming the sections it shows.
fn pages_json(pages: &[i_am_web_gui::Page], sections: &[i_am_web_gui::Section]) -> Vec<Value> {
	pages
		.iter()
		.map(|page| {
			let hero = page.sections.iter().find_map(|name| {
				sections
					.iter()
					.find(|section| section.name.as_deref() == Some(*name))
					.and_then(|section| section.hero.clone())
			});

			json!({ "name": page.name, "sections": page.sections, "hero": hero })
		})
		.collect()
}

#[cfg(test)]
mod tests {
	use super::*;

	/// Every page names sections the kind has, and every section names controls
	/// the kind has: a page pointing at a section that is not there draws an
	/// empty card, which is the drift this catalog exists to prevent.
	#[test]
	fn the_catalog_is_internally_consistent() {
		for kind in kinds_json() {
			let id = kind["id"].as_str().unwrap_or_default();
			let sections = kind["sections"].as_array().cloned().unwrap_or_default();
			let controls = kind["controls"].as_array().cloned().unwrap_or_default();
			let control_ids = controls
				.iter()
				.filter_map(|control| control["id"].as_str().map(str::to_string))
				.collect::<Vec<_>>();

			for section in &sections {
				let name = section["name"].as_str().unwrap_or_default();

				for control in section["controls"].as_array().cloned().unwrap_or_default() {
					let control_id = control["id"].as_str().unwrap_or_default();
					assert!(
						control_ids.iter().any(|id| id == control_id),
						"{id}: section {name} names control {control_id}, which the kind does not have"
					);
				}
			}

			for page in kind["pages"].as_array().cloned().unwrap_or_default() {
				for section in page["sections"].as_array().cloned().unwrap_or_default() {
					let section = section.as_str().unwrap_or_default();
					assert!(
						sections
							.iter()
							.any(|candidate| candidate["name"].as_str() == Some(section)),
						"{id}: page names section {section}, which the kind does not have"
					);
				}
			}
		}
	}

	/// The compressor's two pages reach the patch card, which is where the
	/// product page and the patch card used to disagree.
	#[test]
	fn the_compressor_keeps_its_pages() {
		let compressor = kinds_json()
			.into_iter()
			.find(|kind| kind["id"] == "mod:compressor")
			.expect("the compressor is in the catalog");
		let pages = compressor["pages"].as_array().expect("pages");
		let names = pages
			.iter()
			.map(|page| page["name"].as_str().unwrap_or_default())
			.collect::<Vec<_>>();

		assert_eq!(names, ["Compressor", "Detector"]);
	}

	/// OTT splits into its three-band controls and the band table: without the pages the
	/// card draws one long body and the switch the product page has disappears.
	#[test]
	fn the_ott_keeps_its_pages() {
		let ott = kinds_json()
			.into_iter()
			.find(|kind| kind["id"] == "mod:ott")
			.expect("the ott is in the catalog");
		let names = ott["pages"]
			.as_array()
			.expect("pages")
			.iter()
			.map(|page| page["name"].as_str().unwrap_or_default())
			.collect::<Vec<_>>();

		assert_eq!(names, ["OTT", "Bands"]);
	}
}
