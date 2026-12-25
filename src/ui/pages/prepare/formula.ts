/**
 * Formula editor helpers (UI plan U7.5, audit 4.5), kept free of Preact: tokens for syntax
 * highlighting, completions for [columns] and functions, function signatures, the position of a
 * parse error, and "did you mean" for unknown functions and columns. Evaluation stays in the
 * engine (`previewExpression`, Wasm).
 */
import { EXPRESSION_ALLOWLIST } from "../../../preprocessing/expression";

export type TokenKind = "column" | "function" | "number" | "string" | "operator" | "space" | "other";

export interface Token {
  kind: TokenKind;
  text: string;
  start: number;
}

export function tokenize(src: string): Token[] {
  const out: Token[] = [];
  const re = /(\[[^\]]*\]?)|("(?:[^"\\]|\\.)*"?|'(?:[^'\\]|\\.)*'?)|(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+)|([A-Za-z_][A-Za-z0-9_]*)|(\s+)|([-+*/%^<>=!&|?:(),]+)|(.)/gy;
  let m: RegExpExecArray | null;
  while ((m = re.exec(src))) {
    const text = m[0];
    const kind: TokenKind = m[1] ? "column" : m[2] ? "string" : m[3] ? "number" : m[4] ? (EXPRESSION_ALLOWLIST.has(m[4]) || /^(and|or|not)$/.test(m[4]) ? "function" : "other") : m[5] ? "space" : m[6] ? "operator" : "other";
    out.push({ kind, text, start: m.index });
  }
  return out;
}

/** Signature and one-line meaning of each allow-listed function. */
export const SIGNATURES: Record<string, string> = {
  abs: "abs(x) — absolute value",
  sqrt: "sqrt(x) — square root (x ≥ 0)",
  cbrt: "cbrt(x) — cube root",
  exp: "exp(x) — e to the power x",
  log: "log(x) — natural logarithm (x > 0)",
  log10: "log10(x) — base-10 logarithm",
  log1p: "log1p(x) — log(1 + x), accurate near 0",
  log2: "log2(x) — base-2 logarithm",
  sin: "sin(x)",
  cos: "cos(x)",
  tan: "tan(x)",
  asin: "asin(x)",
  acos: "acos(x)",
  atan: "atan(x)",
  sinh: "sinh(x)",
  cosh: "cosh(x)",
  tanh: "tanh(x)",
  asinh: "asinh(x)",
  acosh: "acosh(x)",
  atanh: "atanh(x)",
  gamma: "gamma(x) — gamma function",
  factorial: "factorial(n) — n! for whole n ≥ 0",
  erf: "erf(x) — error function",
  clip: "clip(x, low, high) — limit x to [low, high]",
  round: "round(x, decimals) — round half to even",
  floor: "floor(x) — round down",
  ceil: "ceil(x) — round up",
  sign: "sign(x) — −1, 0 or 1",
  trunc: "trunc(x) — drop the decimals",
  mod: "mod(a, b) — remainder of a / b",
  atan2: "atan2(y, x) — angle of the point (x, y)",
  hypot: "hypot(a, b) — √(a² + b²)",
  if: "if(condition, a, b) — a where the condition holds, else b",
  ismissing: "ismissing([column]) — 1 where the cell is missing",
  mean: "mean([column]) — column mean (one value for every row)",
  sum: "sum([column]) — column sum",
  min: "min(a, b) — smaller value",
  max: "max(a, b) — larger value",
  rank: "rank([column]) — rank of each value",
  rowmean: "rowmean([a], [b], …) — mean across columns, per row",
  rowsum: "rowsum([a], [b], …) — sum across columns, per row",
  rowstd: "rowstd([a], [b], …) — standard deviation across columns, per row",
  rowmin: "rowmin([a], [b], …)",
  rowmax: "rowmax([a], [b], …)",
  rowcount: "rowcount([a], [b], …) — present values, per row",
};

export interface Completion {
  /** Text inserted in place of [from, to). */
  insert: string;
  label: string;
  kind: "column" | "function";
  from: number;
  to: number;
}

/** Completions at the caret: inside an open "[" → columns; after letters → functions. */
export function completionsAt(src: string, caret: number, columns: readonly string[], max = 8): Completion[] {
  const before = src.slice(0, caret);
  const open = before.lastIndexOf("[");
  if (open >= 0 && !before.slice(open).includes("]")) {
    const prefix = before.slice(open + 1).toLowerCase();
    const end = src.indexOf("]", caret);
    const to = end >= 0 && !src.slice(caret, end).includes("[") ? end + 1 : caret;
    return columns
      .filter((c) => c.toLowerCase().includes(prefix))
      .sort((a, b) => Number(!a.toLowerCase().startsWith(prefix)) - Number(!b.toLowerCase().startsWith(prefix)))
      .slice(0, max)
      .map((c) => ({ insert: `[${c}]`, label: c, kind: "column", from: open, to }));
  }
  const m = /[A-Za-z_][A-Za-z0-9_]*$/.exec(before);
  if (!m) return [];
  const prefix = m[0].toLowerCase();
  return [...EXPRESSION_ALLOWLIST]
    .filter((f) => f.startsWith(prefix) && f !== prefix)
    .sort()
    .slice(0, max)
    .map((f) => ({ insert: `${f}(`, label: SIGNATURES[f] ?? `${f}(…)`, kind: "function", from: caret - m[0].length, to: caret }));
}

/** Signature of the function whose parentheses hold the caret. */
export function signatureAt(src: string, caret: number): string | null {
  let depth = 0;
  for (let i = caret - 1; i >= 0; i--) {
    const ch = src[i];
    if (ch === ")") depth++;
    else if (ch === "(") {
      if (depth === 0) {
        const m = /([A-Za-z_][A-Za-z0-9_]*)\s*$/.exec(src.slice(0, i));
        return m ? (SIGNATURES[m[1]!] ?? null) : null;
      }
      depth--;
    }
  }
  return null;
}

/** 0-based position named by a parse error ("… (char 12)" is 1-based), or null. */
export function errorPosition(message: string): number | null {
  const m = /\(char (\d+)\)/.exec(message);
  return m ? Math.max(0, Number(m[1]) - 1) : null;
}

function distance(a: string, b: string): number {
  const d = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    let prev = d[0]!;
    d[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const tmp = d[j]!;
      d[j] = Math.min(d[j]! + 1, d[j - 1]! + 1, prev + (a[i - 1] === b[j - 1] ? 0 : 1));
      prev = tmp;
    }
  }
  return d[b.length]!;
}

export function closest(word: string, candidates: readonly string[]): string | null {
  let best: string | null = null;
  let bestD = Infinity;
  for (const c of candidates) {
    const dd = distance(word.toLowerCase(), c.toLowerCase());
    if (dd < bestD) {
      bestD = dd;
      best = c;
    }
  }
  return best !== null && bestD <= Math.max(2, Math.floor(word.length / 3)) ? best : null;
}

export interface Suggestion {
  wrong: string;
  right: string;
  kind: "function" | "column";
}

/** "Did you mean" for the unknown functions and columns of a formula. */
export function suggestions(src: string, columns: readonly string[]): Suggestion[] {
  const out: Suggestion[] = [];
  for (const tok of tokenize(src)) {
    if (tok.kind === "other" && /^[A-Za-z_]/.test(tok.text) && !/^(and|or|not|true|false|pi|e)$/.test(tok.text)) {
      const right = closest(tok.text, [...EXPRESSION_ALLOWLIST]);
      if (right) out.push({ wrong: tok.text, right, kind: "function" });
    }
    if (tok.kind === "column") {
      const name = tok.text.replace(/^\[/, "").replace(/\]$/, "");
      if (!columns.includes(name)) {
        const right = closest(name, columns);
        if (right) out.push({ wrong: name, right, kind: "column" });
      }
    }
  }
  return out;
}

/** Replace a function name or a [column] reference everywhere in the formula. */
export function applySuggestion(src: string, s: Suggestion): string {
  return tokenize(src)
    .map((t) => (s.kind === "function" && t.kind === "other" && t.text === s.wrong ? s.right : s.kind === "column" && t.kind === "column" && t.text.replace(/^\[/, "").replace(/\]$/, "") === s.wrong ? `[${s.right}]` : t.text))
    .join("");
}

/** A free output name: `base`, else `base_2`, `base_3`… */
export function freeName(base: string, taken: readonly string[]): string {
  if (!taken.includes(base)) return base;
  let k = 2;
  while (taken.includes(`${base}_${k}`)) k++;
  return `${base}_${k}`;
}
