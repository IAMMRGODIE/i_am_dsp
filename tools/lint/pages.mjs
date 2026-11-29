#!/usr/bin/env node
// Lints the page scripts the way the crates build them.
//
// A page is one IIFE split over several files, and the crate's `concat!(include_str!(…))`
// names the pieces and their order. No piece is a program on its own -- `node --check`
// on `state.js` fails on a brace the last file closes -- so checking files one by one
// says nothing. This finds every such concat, builds it in that order, and lints the
// result; a problem is then reported against the file and line it came from.
//
//   node tools/lint/pages.mjs             # every bundle
//   node tools/lint/pages.mjs patch       # only bundles whose crate or name matches
//   node tools/lint/pages.mjs --build     # also leave the built bundles in target/lint
//
// Errors fail the run, warnings do not, like clippy. A syntax error is reported by
// eslint itself, so this also covers what `node --check` used to be for.
import { readdir, readFile, mkdir, writeFile } from "node:fs/promises";
import path from "node:path";
import { ESLint } from "eslint";

const ROOT = path.resolve(import.meta.dirname, "../..");
const OUT = path.join(ROOT, "target", "lint");
const SKIP = new Set(["target", "node_modules", ".git", "vendor", "skills"]);

/// `pub const PAGE_JS: &str = concat!( include_str!("page/…"), … );`
const CONCAT = /const\s+([A-Za-z_]\w*)\s*:\s*&(?:'static\s+)?str\s*=\s*concat!\(([\s\S]*?)\n\s*\);/g;
const INCLUDE = /include_str!\("([^"]+\.js)"\)/g;

async function* rustFiles(dir) {
	for (const entry of await readdir(dir, { withFileTypes: true })) {
		if (SKIP.has(entry.name)) continue;
		const full = path.join(dir, entry.name);
		if (entry.isDirectory()) yield* rustFiles(full);
		else if (entry.name.endsWith(".rs")) yield full;
	}
}

/// Every JavaScript bundle in the workspace, in the order its crate declares it.
async function bundles() {
	const found = [];
	for await (const file of rustFiles(ROOT)) {
		const text = await readFile(file, "utf8");
		if (!text.includes("concat!") || !text.includes("include_str!")) continue;
		for (const [, name, body] of text.matchAll(CONCAT)) {
			const files = [...body.matchAll(INCLUDE)].map((m) => path.resolve(path.dirname(file), m[1]));
			if (files.length === 0) continue;
			found.push({
				name,
				crate: path.relative(ROOT, file).split(path.sep)[0],
				rust: path.relative(ROOT, file),
				files,
				out: path.relative(ROOT, file).split(path.sep)[0] + "." + name + ".js",
			});
		}
	}
	return found;
}

/// The bundle's text, and where each file starts in it.
async function build(bundle) {
	const parts = [];
	let text = "";
	let line = 1;
	for (const file of bundle.files) {
		const source = await readFile(file, "utf8");
		parts.push({ file: path.relative(ROOT, file), start: line });
		text += source;
		line += (source.match(/\n/g) ?? []).length;
	}
	return { text, parts, lines: line - 1 };
}

/// The file and line a line of the concatenation came from.
function origin(parts, line) {
	let from = parts[0];
	for (const part of parts) if (part.start <= line) from = part;
	return { file: from.file, line: line - from.start + 1 };
}

const argv = process.argv.slice(2);
const wantBuild = argv.includes("--build");
const filter = argv.find((arg) => !arg.startsWith("-"));

const all = (await bundles()).filter(
	(bundle) => !filter || bundle.name.toLowerCase().includes(filter.toLowerCase()) || bundle.crate.includes(filter),
);
if (all.length === 0) {
	const known = (await bundles()).map((b) => `${b.crate} ${b.name}`).join(", ");
	console.error(`no bundle matches "${filter}" -- known: ${known}`);
	process.exit(2);
}

if (wantBuild) await mkdir(OUT, { recursive: true });
const eslint = new ESLint({ cwd: ROOT });

let errors = 0;
let warnings = 0;
for (const bundle of all) {
	const { text, parts, lines } = await build(bundle);
	if (wantBuild) await writeFile(path.join(OUT, bundle.out), text);

	const [result] = await eslint.lintText(text, { filePath: path.join(OUT, bundle.out) });
	const problems = result.messages
		.map((message) => ({ ...message, ...origin(parts, message.line ?? 1) }))
		.sort((a, b) => a.file.localeCompare(b.file) || a.line - b.line || (a.column ?? 0) - (b.column ?? 0));

	const name = `${bundle.crate} ${bundle.name}`;
	if (problems.length === 0) {
		console.log(`${name}: ${bundle.files.length} files, ${lines} lines, clean`);
		continue;
	}
	console.log(`${name}: ${bundle.files.length} files, ${lines} lines, ${problems.length} problem${problems.length === 1 ? "" : "s"}`);
	for (const problem of problems) {
		if (problem.severity === 2) errors += 1;
		else warnings += 1;
		const level = problem.severity === 2 ? "error" : "warn ";
		const where = `${problem.file}:${problem.line}:${problem.column ?? 0}`;
		console.log(`  ${level}  ${where}  ${problem.message}  ${problem.ruleId ?? ""}`.trimEnd());
	}
}
if (wantBuild) console.log(`built: ${path.relative(ROOT, OUT)}/`);

const total = errors + warnings;
if (total === 0) process.exit(0);
console.log(`\n${errors} error${errors === 1 ? "" : "s"}, ${warnings} warning${warnings === 1 ? "" : "s"}`);
process.exit(errors > 0 ? 1 : 0);
