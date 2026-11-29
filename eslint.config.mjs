// ESLint for the page scripts.
//
// The pages are one IIFE split over several files, so there is nothing to lint until
// the pieces are concatenated in the order the crate's `concat!` names. That is what
// tools/lint/pages.mjs does; this file only says what "correct" means for the result.
//
// Correctness rules, not style: the repository formats Rust with rustfmt and the
// JavaScript by hand, and a linter that argues about layout would be noise. What this
// catches is the class of mistake only the browser used to catch -- a name that does
// not exist, a function whose late twin replaced it, a helper no longer called.
import globals from "globals";
import { page } from "./tools/lint/rules.mjs";

export default [
	{
		files: ["**/*.js"],
		languageOptions: {
			ecmaVersion: "latest",
			// One IIFE per bundle: no `import`, no `export`, no top-level `await`.
			sourceType: "script",
			globals: {
				...globals.browser,
				// The card bundle is a separate script every page loads first; the patch
				// and rack pages call into it, and it puts its one entry point on the
				// window for them.
				IAmCard: "readonly",
				IAmPage: "readonly",
			},
		},
		linterOptions: {
			reportUnusedDisableDirectives: "warn",
		},
		plugins: { page },
		rules: {
			"page/no-duplicate-function": "error",
			"no-undef": "error",
			"no-dupe-args": "error",
			"no-dupe-keys": "error",
			"no-dupe-class-members": "error",
			"no-dupe-else-if": "error",
			"no-func-assign": "error",
			"no-class-assign": "error",
			"no-const-assign": "error",
			"no-self-assign": "error",
			"no-self-compare": "error",
			"no-cond-assign": ["error", "except-parens"],
			"no-unreachable": "error",
			"no-fallthrough": "error",
			"no-async-promise-executor": "error",
			"no-unexpected-multiline": "error",
			"no-compare-neg-zero": "error",
			"no-irregular-whitespace": "error",
			"valid-typeof": "error",
			"use-isnan": "error",
			// An error a block decides to swallow is named `ignore`: the name is the
			// comment. One that is not named that way is a mistake or an oversight.
			"no-unused-vars": [
				"warn",
				{ args: "none", caughtErrors: "all", caughtErrorsIgnorePattern: "^ignore$", varsIgnorePattern: "^_" },
			],
			"no-loss-of-precision": "warn",
			"no-sparse-arrays": "warn",
			"no-constant-binary-expression": "warn",
			"no-empty": ["warn", { allowEmptyCatch: true }],
		},
	},
];
