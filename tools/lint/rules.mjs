/// Rules this repository needs that eslint does not have.
///
/// The pages are written in one scope, so a name is declared once and read from
/// anywhere: a second `function` of the same name does not fail, it replaces the
/// first, and whatever called the first now calls the second. That is how two
/// helpers with the same name and different units have lived side by side.
///
/// `no-redeclare` would catch it, but it also flags `var` reused across loops in
/// one function, which this code does on purpose and which changes nothing. This
/// rule reports only the case that changes behaviour: two function declarations
/// of one name in one scope.
export const page = {
	rules: {
		"no-duplicate-function": {
			meta: {
				type: "problem",
				docs: {
					description: "a function declaration that a later one in the same scope replaces",
				},
				schema: [],
				messages: {
					duplicate: "'{{name}}' is declared {{count}} times in this scope, so only the last one is reachable.",
				},
			},
			create(context) {
				return {
					"Program:exit"(node) {
						for (const scope of context.sourceCode.scopeManager.scopes) {
							for (const variable of scope.variables) {
								const declared = variable.defs.filter(
									(def) => def.type === "FunctionName" && def.node.type === "FunctionDeclaration",
								);
								if (declared.length < 2) continue;
								for (const def of declared.slice(1)) {
									context.report({
										node: def.name,
										messageId: "duplicate",
										data: { name: variable.name, count: String(declared.length) },
									});
								}
							}
						}
					},
				};
			},
		},
	},
};
