/** Wrappers for engines/assembly/prep2.ts. No JS numerical fallback. */
import type { EngineExports } from "./types";
import { STREAM, type StreamName } from "./types";
import { alloc, readF64, readI32, writeF64 } from "./memory";
import { seedPrng } from "./api";

export class Prep2Error extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(code === -20 ? `${label}: undefined for this data (e.g. singular covariance)` : `Wasm ${label} failed with code ${code}`);
    this.name = "Prep2Error";
  }
}

function ok(rc: number, label: string): void {
  if (rc !== 0) throw new Prep2Error(rc, label);
}

function f64s(ex: EngineExports, v: ArrayLike<number>): number {
  const p = alloc(ex, Math.max(1, v.length) * 8);
  if (v.length) writeF64(ex, p, Array.from(v));
  return p;
}

function mask(ex: EngineExports, v: ArrayLike<boolean>): number {
  const p = alloc(ex, Math.max(1, v.length));
  const view = new Uint8Array(ex.memory.buffer, p, v.length);
  for (let i = 0; i < v.length; i++) view[i] = v[i] ? 1 : 0;
  return p;
}

function readMask(ex: EngineExports, p: number, n: number): boolean[] {
  return Array.from(new Uint8Array(ex.memory.buffer, p, n), (b) => b !== 0);
}

/** sklearn KNNImputer on Q (n×p) with donors F (m×p). */
export function knnImpute(
  ex: EngineExports,
  F: number[],
  vf: boolean[],
  m: number,
  Q: number[],
  vq: boolean[],
  n: number,
  p: number,
  k: number,
  weights: "uniform" | "distance",
  colMean: number[],
): { values: number[]; valid: boolean[] } {
  const out = alloc(ex, Math.max(1, n * p) * 8);
  const ov = alloc(ex, Math.max(1, n * p));
  ok(
    ex.knnImpute(f64s(ex, F), mask(ex, vf), m, f64s(ex, Q), mask(ex, vq), n, p, k, weights === "uniform" ? 0 : 1, f64s(ex, colMean), alloc(ex, 2 * m * 8 + 8), out, ov),
    "knnImpute",
  );
  return { values: Array.from(readF64(ex, out, n * p)), valid: readMask(ex, ov, n * p) };
}

/** SMOTE rows (nNew×p) from complete minority rows M (m×p), seeded stream. */
export function smoteGenerate(
  ex: EngineExports,
  M: number[],
  m: number,
  p: number,
  k: number,
  nNew: number,
  seed: bigint,
  stream: StreamName = "sample",
): { rows: number[]; pairs: Array<[number, number]> } {
  seedPrng(ex, seed);
  ok(ex.smoteSelectStream(STREAM[stream]), "smoteSelectStream");
  const out = alloc(ex, Math.max(1, nNew * p) * 8);
  const pairs = alloc(ex, Math.max(1, nNew * 2) * 4);
  ok(ex.smoteGenerate(f64s(ex, M), m, p, k, nNew, alloc(ex, m * k * 4 + k * 8 + 16), out, pairs), "smoteGenerate");
  const pr = readI32(ex, pairs, nNew * 2);
  return { rows: Array.from(readF64(ex, out, nNew * p)), pairs: Array.from({ length: nNew }, (_, s) => [pr[2 * s]!, pr[2 * s + 1]!]) };
}

export function cyclicalEncode(ex: EngineExports, values: number[], valid: boolean[], period: number): { sin: number[]; cos: number[]; valid: boolean[] } {
  const n = values.length;
  const s = alloc(ex, Math.max(1, n) * 8);
  const c = alloc(ex, Math.max(1, n) * 8);
  const ov = alloc(ex, Math.max(1, n));
  ok(ex.cyclicalEncode(f64s(ex, values), mask(ex, valid), n, period, s, c, ov), "cyclicalEncode");
  return { sin: Array.from(readF64(ex, s, n)), cos: Array.from(readF64(ex, c, n)), valid: readMask(ex, ov, n) };
}


/** Target encodings for category codes (−1 = ignored); smooth "auto" or m ≥ 0. */
export function targetEncodeFit(
  ex: EngineExports,
  codes: number[],
  y: number[],
  nCats: number,
  smooth: "auto" | number,
): { encodings: number[]; mean: number; variance: number } {
  const n = codes.length;
  const cp = alloc(ex, Math.max(1, n) * 4);
  new Int32Array(ex.memory.buffer, cp, n).set(codes);
  const enc = alloc(ex, Math.max(1, nCats) * 8);
  const mv = alloc(ex, 16);
  ok(ex.targetEncodeFit(cp, f64s(ex, y), n, nCats, smooth === "auto" ? -1 : smooth, alloc(ex, Math.max(1, 3 * nCats) * 8), enc, mv), "targetEncodeFit");
  const m = readF64(ex, mv, 2);
  return { encodings: Array.from(readF64(ex, enc, nCats)), mean: m[0]!, variance: m[1]! };
}

/** pandas-style shape statistics of finite values (see describeMoments). NaN → null. */
export function describeMoments(
  ex: EngineExports,
  values: number[],
): { skewness: number | null; kurtosis: number | null; zeroCount: number; zeroFraction: number | null; cv: number | null } {
  if (!values.length) return { skewness: null, kurtosis: null, zeroCount: 0, zeroFraction: null, cv: null };
  const out = alloc(ex, 40);
  ok(ex.describeMoments(f64s(ex, values), values.length, out), "describeMoments");
  const r = readF64(ex, out, 5);
  const nn = (v: number) => (Number.isFinite(v) ? v : null);
  return { skewness: nn(r[0]!), kurtosis: nn(r[1]!), zeroCount: r[2]!, zeroFraction: r[4]!, cv: nn(r[3]!) };
}

/** Entropy, normalized entropy, imbalance ratio and majority share of class counts. */
export function classBalance(ex: EngineExports, counts: number[]): { entropy: number; normalizedEntropy: number | null; imbalanceRatio: number; majorityShare: number } {
  const out = alloc(ex, 32);
  ok(ex.classBalance(f64s(ex, counts), counts.length, out), "classBalance");
  const r = readF64(ex, out, 4);
  return { entropy: r[0]!, normalizedEntropy: Number.isFinite(r[1]!) ? r[1]! : null, imbalanceRatio: r[2]!, majorityShare: r[3]! };
}
