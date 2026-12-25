/** Model comparison tests (engines plan 7.2). No JS numerics. */
import type { EngineExports } from "./types";
import { alloc, readF64, writeF64 } from "./memory";
import { MetricUndefinedError } from "./metrics-api";

export class CompareError extends Error {
  constructor(public readonly code: number, op: string) {
    super(`${op} failed with code ${code}`);
    this.name = "CompareError";
  }
}
const f64s = (ex: EngineExports, v: number[]) => {
  const p = alloc(ex, Math.max(v.length, 1) * 8);
  if (v.length) writeF64(ex, p, v);
  return p;
};
function run(ex: EngineExports, op: string, n: number, f: (out: number) => number): number[] {
  const out = alloc(ex, n * 8);
  const rc = f(out);
  if (rc === -20) throw new MetricUndefinedError(op);
  if (rc !== 0) throw new CompareError(rc, op);
  return Array.from(readF64(ex, out, n));
}

export interface TestResult {
  statistic: number;
  pValue: number;
}

/** McNemar on the discordant counts (b: A right / B wrong, c: A wrong / B right). */
export function mcnemar(ex: EngineExports, b: number, c: number, exact: boolean): TestResult & { exact: boolean } {
  const v = run(ex, "mcnemar", 2, (o) => ex.cmpMcnemar(b, c, exact ? 1 : 0, o));
  return { statistic: v[0]!, pValue: v[1]!, exact };
}

/** Paired t on differences; testTrainRatio > 0 = Nadeau–Bengio corrected resampled t. */
export function pairedT(ex: EngineExports, d: number[], testTrainRatio = 0): TestResult & { df: number; meanDifference: number } {
  const v = run(ex, "paired_t", 4, (o) => ex.cmpPairedT(f64s(ex, d), d.length, testTrainRatio, alloc(ex, 16), o));
  return { statistic: v[0]!, pValue: v[1]!, df: v[2]!, meanDifference: v[3]! };
}

export function wilcoxon(ex: EngineExports, d: number[]): TestResult & { exact: boolean } {
  const n = d.length;
  const v = run(ex, "wilcoxon", 3, (o) => ex.cmpWilcoxon(f64s(ex, d), n, alloc(ex, (4 * n + (n * (n + 1)) / 2 + 2) * 8), o));
  return { statistic: v[0]!, pValue: v[1]!, exact: v[2] === 1 };
}

export function delong(ex: EngineExports, y01: number[], s1: number[], s2: number[]): { aucA: number; aucB: number; z: number; pValue: number; se: number } {
  const n = y01.length;
  const v = run(ex, "delong", 5, (o) => ex.cmpDeLong(f64s(ex, y01), f64s(ex, s1), f64s(ex, s2), n, alloc(ex, 2 * n * 8), o));
  return { aucA: v[0]!, aucB: v[1]!, z: v[2]!, pValue: v[3]!, se: v[4]! };
}
