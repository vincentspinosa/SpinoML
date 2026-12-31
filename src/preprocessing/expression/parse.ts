/**
 * Expression parse + allowlist.
 * math.js may parse and validate only. Numerical evaluation is Wasm-only.
 */

import { parse, type MathNode } from "mathjs";

/** Locked function allowlist names (identifiers only). */
export const EXPRESSION_ALLOWLIST = new Set([
  "abs",
  "sqrt",
  "cbrt",
  "exp",
  "log",
  "log10",
  "log1p",
  "log2",
  "sin",
  "cos",
  "tan",
  "asin",
  "acos",
  "atan",
  "sinh",
  "cosh",
  "tanh",
  "asinh",
  "acosh",
  "atanh",
  "gamma",
  "factorial",
  "erf",
  "clip",
  "round",
  "min",
  "max",
  "mean",
  "sum",
  "rank",
  "floor",
  "ceil",
  "sign",
  "trunc",
  "mod",
  "atan2",
  "hypot",
  "if",
  "ismissing",
  "rowmean",
  "rowsum",
  "rowstd",
  "rowmin",
  "rowmax",
  "rowcount",
]);

/** The functions of a formula, for the documentation and the messages. */
export const FORMULA_FUNCTIONS: readonly string[] = [...EXPRESSION_ALLOWLIST].filter((f) => !["mean", "sum", "rank"].includes(f));

export interface ParsedExpression {
  ast: MathNode;
  columnRefs: string[];
  functions: string[];
  source: string;
}

/**
 * Parse with math.js and reject unknown functions. Does not evaluate.
 * Column refs use exact names in brackets: [col].
 */
export function parseExpression(source: string): ParsedExpression {
  const columnRefs: string[] = [];
  const rewritten = source.replace(/\[([^\]]+)\]/g, (_, name: string) => {
    const idx = columnRefs.length;
    columnRefs.push(name);
    return `__col_${idx}`;
  });

  let ast: MathNode;
  try {
    ast = parse(rewritten);
  } catch (err) {
    throw new Error(
      `The formula cannot be read: ${(err instanceof Error ? err.message : String(err)).replace(/ \(char \d+\)$/, "")}.`,
    );
  }

  const functions: string[] = [];
  ast.traverse((node) => {
    if (node.type === "FunctionNode") {
      const fn = (node as unknown as { fn: { name: string } }).fn.name;
      functions.push(fn);
      if (!EXPRESSION_ALLOWLIST.has(fn)) {
        throw new Error(`The function ${fn} does not exist in formulas. The functions: ${FORMULA_FUNCTIONS.join(", ")}.`);
      }
    }
  });

  return { ast, columnRefs, functions, source };
}
