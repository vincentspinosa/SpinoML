/** Training-data profile and extrapolation measures (engines plan 7.4). No JS numerics. */
import type { EngineExports } from "./types";
import { alloc, readF64, readI32, writeF64 } from "./memory";

export interface TrainingProfile {
  featureNames: string[];
  min: number[];
  max: number[];
  mean: number[];
  /** Lower Cholesky factor of the (ridge-stabilised) covariance, row-major p × p. */
  chol: number[];
  ridge: number;
  /** Ascending squared Mahalanobis distances of training rows (at most 2001 evenly spaced order statistics). */
  referenceD2: number[];
  nRows: number;
}

const f64s = (ex: EngineExports, v: number[]) => {
  const p = alloc(ex, Math.max(v.length, 1) * 8);
  if (v.length) writeF64(ex, p, v);
  return p;
};

export function fitTrainingProfile(ex: EngineExports, X: number[], nFeatures: number, featureNames: string[]): TrainingProfile {
  const n = X.length / nFeatures;
  const p = nFeatures;
  const o = { min: alloc(ex, p * 8), max: alloc(ex, p * 8), mean: alloc(ex, p * 8), L: alloc(ex, p * p * 8), d2: alloc(ex, n * 8), ridge: alloc(ex, 8) };
  const rc = ex.profileFit(f64s(ex, X), n, p, o.min, o.max, o.mean, o.L, o.d2, alloc(ex, (p * p + p) * 8), o.ridge);
  if (rc !== 0) throw new Error(`training profile failed (${rc})`);
  const idx = alloc(ex, n * 4);
  if (ex.argsort(o.d2, n, idx) !== 0) throw new Error("argsort failed");
  const d2 = readF64(ex, o.d2, n);
  const order = readI32(ex, idx, n);
  const sorted = Array.from(order, (i) => d2[i]!);
  const keep = n <= 2001 ? sorted : Array.from({ length: 2001 }, (_, t) => sorted[Math.round((t * (n - 1)) / 2000)]!);
  return { featureNames, min: Array.from(readF64(ex, o.min, p)), max: Array.from(readF64(ex, o.max, p)), mean: Array.from(readF64(ex, o.mean, p)), chol: Array.from(readF64(ex, o.L, p * p)), ridge: readF64(ex, o.ridge, 1)[0]!, referenceD2: keep, nRows: n };
}

/** Squared Mahalanobis distances of new rows and their percentile among the training rows. */
export function mahalanobisPercentiles(ex: EngineExports, prof: TrainingProfile, X: number[]): { d2: number[]; percentile: number[] } {
  const p = prof.featureNames.length;
  const m = X.length / p;
  const out = alloc(ex, Math.max(m, 1) * 8);
  let rc = ex.profileMahalanobis(f64s(ex, X), m, p, f64s(ex, prof.mean), f64s(ex, prof.chol), alloc(ex, p * 8), out);
  if (rc !== 0) throw new Error(`Mahalanobis distance failed (${rc})`);
  const pct = alloc(ex, Math.max(m, 1) * 8);
  rc = ex.profilePercentile(f64s(ex, prof.referenceD2), prof.referenceD2.length, out, m, pct);
  if (rc !== 0) throw new Error(`percentile failed (${rc})`);
  return { d2: Array.from(readF64(ex, out, m)), percentile: Array.from(readF64(ex, pct, m)) };
}
