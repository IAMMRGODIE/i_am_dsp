//! The route table and the notes an agent reads: the API's own manual.

use serde_json::{Value, json};

/// What an agent can ask this server, and what each answer is for.
///
/// The page is one user of these routes; an agent is the other, and it has never
/// seen the page. This table is its index, so a route that is missing here is a
/// route the agent cannot find: a new arm in `route` means a new line here, and
/// `the_api_lists_what_the_page_uses` holds the two together.
pub(super) const API_ROUTES: &[(&str, &str, &str)] = &[
	(
		"GET",
		"/api",
		"this table, the ops, the shapes they take and the text grammar",
	),
	(
		"GET",
		"/about",
		"the build's version, its MPL-2.0 licence and every third-party crate",
	),
	(
		"GET",
		"/catalog",
		"every node kind: ports, parameters with ranges, units and hints",
	),
	(
		"GET",
		"/patch",
		"the graph as JSON: nodes with position and parameters, wires, modulations",
	),
	("POST", "/op", "one edit; see the ops below"),
	("GET", "/text", "the graph as the line format a file holds"),
	("POST", "/text", "replace the whole graph from that text"),
	(
		"POST",
		"/init",
		"put the graph back to the one the product opens with (undoable)",
	),
	(
		"GET",
		"/state",
		"a revision number and the last compile error, for polling",
	),
	("GET", "/status", "the last error, if any"),
	(
		"GET",
		"/render",
		"the graph as an offline WAV: ?seconds=2&note=57",
	),
	(
		"GET|POST",
		"/transport",
		"the tempo a headless instance plays at: POST ?tempo=120, GET to read it",
	),
	(
		"GET|POST",
		"/prefs",
		"this machine's page settings: GET canvas_drag, snap and curve_grid, POST any of them",
	),
	(
		"GET|POST",
		"/bridge",
		"the name and lock an agent sees: POST a locked flag or a new name",
	),
	("GET", "/steps", "whether there is a step to undo or redo"),
	(
		"POST",
		"/steps",
		"mark the graph as a step an undo comes back to",
	),
	("POST", "/undo", "take a step back"),
	("POST", "/redo", "take it again"),
	("POST", "/macro", "set one macro: ?slot=1&value=0.5"),
	("GET", "/macros", "the sixty-four macro values"),
	("POST", "/clear", "clear a node's tail: ?node=3"),
	(
		"POST",
		"/sample",
		"a sampler's sample: the file bytes as the body",
	),
	(
		"GET|POST",
		"/waves",
		"a shape node's wavetable: POST the file bytes, ?mode=auto|fixed|pitch|single",
	),
	(
		"GET",
		"/wave",
		"the waveform a node plays, for a page's picture",
	),
	(
		"GET|POST",
		"/ir",
		"a convolver's impulse response: POST the file bytes",
	),
	(
		"GET|POST",
		"/canvas",
		"a canvas node's drawn pages: POST the JSON",
	),
	(
		"GET|POST",
		"/spectrum",
		"a spectrum node's frames: POST the JSON",
	),
	("GET|POST", "/pitch", "a pitch curve: POST the JSON"),
	("GET|POST", "/amp", "an amplitude curve: POST the JSON"),
	(
		"GET|POST",
		"/click",
		"a drummer's click sample: POST the file bytes",
	),
	(
		"GET|POST",
		"/samples",
		"a drummer's one-shots: POST the file bytes",
	),
	("GET|POST", "/script", "a script node's source, as text"),
	(
		"GET|POST",
		"/spectral-dynamics",
		"the threshold and ratio curves, as JSON",
	),
	(
		"GET|POST",
		"/filter-table",
		"a filter table's pages, as JSON",
	),
	(
		"POST",
		"/filter-table/import",
		"measure an imported file into a filter table",
	),
	(
		"GET",
		"/filter-table/import/progress",
		"how far that import has got",
	),
	(
		"POST",
		"/filter-table/edit",
		"edit one point of a filter table",
	),
	("GET", "/bands", "the OTT and vocoder meters of one node"),
	(
		"GET",
		"/scope",
		"a short window of one node's output: ?node=3&which=input",
	),
	(
		"GET",
		"/scopes",
		"the live poll: modulated values, meters and the watched origins",
	),
	(
		"GET|POST",
		"/bundle",
		"the whole patch as one file: text and payloads",
	),
	(
		"POST",
		"/save",
		"?name=... opens a save-as dialog; GET /save reports how it went",
	),
	("GET", "/save", "where the last save got to"),
	(
		"GET|POST",
		"/sampler",
		"a sampler's slot: slices, view and description",
	),
	("GET|POST", "/history", "a history node's pages"),
	(
		"GET",
		"/history-phase",
		"which page a history node is showing",
	),
];

/// The ops `POST /op` accepts, and nothing else.
const API_OPS: &[&str] = &[
	"add",
	"remove",
	"replace",
	"duplicate",
	"move",
	"connect",
	"disconnect",
	"param",
	"modulate",
	"unmodulate",
	"mod_depth",
	"mod_mode",
	"set_points",
	"text",
];

/// The line format `/text` reads and writes, one statement per line.
const TEXT_GRAMMAR: &str = "\
# voice:in and voice:out fence the group rebuilt on every note: a control that steers
# a node inside it joins it, and a modulation across the fence is refused

node <id> <kind> <x> <y> [<param>=<value> ...]
connect <from>.<out-port> -> <to>.<in-port>
# audio, table and oscillator inputs take several wires (summed); midi takes one
mod <source>.<port> -> <target>.<param> depth=<share of the range> [mode=center]
set <id> <param>=<value> ...
text <id> <note>
points <id> <time>:<value>[:<bend>];...
velocity_points <id> <time>:<value>[:<bend>];...
# a comment runs to the end of the line
";

/// The shapes of the ops that a name alone does not spell out.
const API_OP_NOTES: &[(&str, &str)] = &[
	(
		"set_points",
		"id, points [[time, value, bend], ...]; curve: \"velocity\" writes a MIDI source's velocity map instead of its note map",
	),
	(
		"connect",
		"audio, table and oscillator inputs sum their wires; midi and control take one, and the same wire twice is refused",
	),
	(
		"modulate",
		"from [node, port] to [node, param], depth as a share of the parameter's range; the mode is its own op (mod_mode)",
	),
	(
		"move",
		"x and y in canvas pixels; the snap and the grid are the page's, not the API's",
	),
];

/// Everything an agent needs to start, in one answer.
pub(super) fn api_json() -> String {
	let routes: Vec<Value> = API_ROUTES
		.iter()
		.map(|(method, path, note)| json!({ "method": method, "path": path, "note": note }))
		.collect();

	json!({
		"routes": routes,
		"ops": API_OPS,
		"op_notes": API_OP_NOTES,

		"text": TEXT_GRAMMAR,
	})
	.to_string()
}
