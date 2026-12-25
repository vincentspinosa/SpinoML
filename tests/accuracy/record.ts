/**
 * Parity assertions for the accuracy suites (Proving scientific accuracy §3–4). One call compares
 * SpinoML's values with the reference's, asserts the tolerance rule, and — when
 * SPINOML_VALIDATION_DIR is set (scripts/accuracy.mjs does it) — writes a record that names the
 * item it proves. Unlike the legacy `recordNear` (tests/accuracy/validation-record.ts), whose
 * records are attributed to items by name, these records count only for the item they name.
 *
 * Rule: |a − b| ≤ tol · max(1, |b|) element-wise (tol = 0: exact equality). Missing values (null,
 * undefined, NaN) must be at the same positions on both sides; ±Infinity must match exactly.
 * Text values must be equal exactly (a text never equals a number).
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { expect } from "vitest";

export type ItemArea = "algorithm" | "operation" | "metric" | "chart" | "annex";
/** parity: an ordinary case; edge: an edge case (§2); fuzz: a differential-fuzzing batch (§3.1). */
export type CaseKind = "parity" | "edge" | "fuzz";
type Num = number | bigint | string | boolean | null | undefined;
export type Values = Num | ReadonlyArray<Num> | ArrayLike<number>;

export interface ParityCase {
  area: ItemArea;
  /** Registry id (e.g. "scale_minmax", "ridge", "r2", "histogram") or annex id ("mlp-optimizer.adam"). */
  id: string;
  /** Short, stable case name ("feature range (-1, 2) on reg_medium"). */
  case: string;
  kind?: CaseKind;
  /** Corpus file the inputs came from (tests/accuracy/corpus/manifest.json name). */
  corpus?: string;
  actual: Values;
  expected: Values;
  /** Relative tolerance (see the rule); 0 for exact equality. */
  tol: number;
}

const isMissing = (v: Num): boolean => v === null || v === undefined || (typeof v === "number" && Number.isNaN(v));
const list = (v: Values): Num[] => (v !== null && typeof v === "object" && "length" in v ? Array.from(v as ArrayLike<Num>) : [v as Num]);
const num = (v: Num): number => (typeof v === "bigint" ? Number(v) : typeof v === "boolean" ? (v ? 1 : 0) : (v as number));

export interface ParityResult {
  n: number;
  maxError: number;
  /** maxError / tol (0 when exact and equal; Infinity when a structural mismatch). */
  ratio: number;
  firstBad: { index: number; actual: Num; expected: Num } | null;
}

export function compareValues(actual: Values, expected: Values, tol: number): ParityResult {
  const a = list(actual);
  const b = list(expected);
  if (a.length !== b.length) return { n: 0, maxError: Infinity, ratio: Infinity, firstBad: { index: -1, actual: a.length, expected: b.length } };
  let maxError = 0;
  let n = 0;
  let firstBad: ParityResult["firstBad"] = null;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    const mx = isMissing(x);
    const my = isMissing(y);
    if (mx || my) {
      if (mx !== my) {
        maxError = Infinity;
        firstBad ??= { index: i, actual: x, expected: y };
      }
      continue;
    }
    n++;
    if (typeof x === "string" || typeof y === "string") {
      if (x !== y) {
        maxError = Infinity;
        firstBad ??= { index: i, actual: x, expected: y };
      }
      continue;
    }
    const xv = num(x);
    const yv = num(y);
    if (!Number.isFinite(xv) || !Number.isFinite(yv)) {
      if (xv !== yv) {
        maxError = Infinity;
        firstBad ??= { index: i, actual: x, expected: y };
      }
      continue;
    }
    const e = Math.abs(xv - yv) / Math.max(1, Math.abs(yv));
    if (e > maxError) maxError = e;
    if (e > tol && !firstBad) firstBad = { index: i, actual: x, expected: y };
  }
  const ratio = tol > 0 ? maxError / tol : maxError === 0 ? 0 : Infinity;
  return { n, maxError, ratio, firstBad };
}

/** Assert one parity case and record it. */
export function expectParity(fileUrl: string, c: ParityCase): ParityResult {
  const r = compareValues(c.actual, c.expected, c.tol);
  const dir = process.env.SPINOML_VALIDATION_DIR;
  if (dir) {
    fs.mkdirSync(dir, { recursive: true });
    const rec = { suite: path.basename(fileURLToPath(fileUrl)), area: c.area, id: c.id, case: c.case, kind: c.kind ?? "parity", corpus: c.corpus ?? null, n: r.n, maxError: Number.isFinite(r.maxError) ? r.maxError : null, tolerance: c.tol, pass: r.ratio <= 1 };
    fs.appendFileSync(path.join(dir, `records-${process.pid}.jsonl`), JSON.stringify(rec) + "\n");
  }
  const where = r.firstBad ? ` first difference at ${r.firstBad.index}: SpinoML ${String(r.firstBad.actual)} vs reference ${String(r.firstBad.expected)}` : "";
  expect(r.ratio, `${c.area} ${c.id} — ${c.case}: max relative error ${r.maxError} > tolerance ${c.tol}.${where}`).toBeLessThanOrEqual(1);
  return r;
}
