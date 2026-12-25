/**
 * Parity records for the validation summary (engines plan 9.1). When SPINOML_VALIDATION_DIR is
 * set, each tolerance comparison appends one JSON line: suite, case, number of values, largest
 * error, tolerance. The rule is the suites' own: |a − b| ≤ tol · max(1, |b|).
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

type Values = number | null | undefined | ReadonlyArray<number | null | undefined>;
const list = (v: Values): Array<number | null | undefined> => (Array.isArray(v) ? [...(v as ReadonlyArray<number | null | undefined>)] : [v as number | null | undefined]);

export function recordNear(fileUrl: string, caseName: string, actual: Values, expected: Values, tol: number): void {
  const dir = process.env.SPINOML_VALIDATION_DIR;
  if (!dir) return;
  const a = list(actual);
  const b = list(expected);
  let maxError = 0;
  let n = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    const x = a[i];
    const y = b[i];
    if (typeof x !== "number" || typeof y !== "number" || !Number.isFinite(x) || !Number.isFinite(y)) continue;
    n++;
    const e = Math.abs(x - y) / Math.max(1, Math.abs(y));
    if (e > maxError) maxError = e;
  }
  const suite = path.basename(fileURLToPath(fileUrl));
  fs.mkdirSync(dir, { recursive: true });
  fs.appendFileSync(path.join(dir, `records-${process.pid}.jsonl`), JSON.stringify({ suite, case: caseName.replace(/\[\d+\].*$/, ""), n, maxError, tolerance: tol }) + "\n");
}
