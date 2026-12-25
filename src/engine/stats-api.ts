/**
 * Host wrappers for the shared statistical kernels (engines/assembly/stats.ts).
 * No JS numerical fallback: every statistic and p-value is computed in Wasm.
 * Bootstrap statistics are user callbacks over resampled index arrays; the
 * interval arithmetic stays in Wasm.
 */
import type { EngineExports } from "./types";
import { alloc, readF64, readI32, writeF64 } from "./memory";
import { seedPrng } from "./api";
import { pow2ScaleOf } from "./linear-api";

export class StatsError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm stats ${label} failed with code ${code}`);
    this.name = "StatsError";
  }
}

/** The statistic is undefined for this input (constant data, empty cell, …). */
export class StatsUndefinedError extends Error {
  constructor(label: string) {
    super(`${label} is undefined for this input`);
    this.name = "StatsUndefinedError";
  }
}

const ERR_SHAPE = -2;
const ERR_UNDEFINED = -20;

function check(rc: number, label: string): void {
  if (rc === 0) return;
  if (rc === ERR_UNDEFINED) throw new StatsUndefinedError(label);
  if (rc === ERR_SHAPE) throw new StatsError(rc, `${label} (too few values)`);
  throw new StatsError(rc, label);
}

function put(exports: EngineExports, values: ArrayLike<number>): number {
  const ptr = alloc(exports, Math.max(1, values.length) * 8);
  if (values.length) writeF64(exports, ptr, Array.from(values));
  return ptr;
}

function finite(values: ArrayLike<number>, label: string): number[] {
  const v = Array.from(values);
  if (v.some((x) => !Number.isFinite(x))) {
    throw new StatsError(-3, `${label} (non-finite values: filter missing values first)`);
  }
  return v;
}

// ── Distributions ──────────────────────────────────────────────────────────
export const normCdf = (ex: EngineExports, z: number) => ex.statNormCdf(z);
export const normSf = (ex: EngineExports, z: number) => ex.statNormSf(z);
export const tCdf = (ex: EngineExports, t: number, df: number) => ex.statTCdf(t, df);
export const tSf = (ex: EngineExports, t: number, df: number) => ex.statTSf(t, df);
/** Student-t quantile (for confidence intervals: tPpf(1 − α/2, df)). */
export const tPpf = (ex: EngineExports, p: number, df: number) => ex.statTPpf(p, df);
export const fCdf = (ex: EngineExports, f: number, d1: number, d2: number) => ex.statFCdf(f, d1, d2);
export const fSf = (ex: EngineExports, f: number, d1: number, d2: number) => ex.statFSf(f, d1, d2);
export const chi2Cdf = (ex: EngineExports, x: number, k: number) => ex.statChi2Cdf(x, k);
export const chi2Sf = (ex: EngineExports, x: number, k: number) => ex.statChi2Sf(x, k);
export const betaInc = (ex: EngineExports, a: number, b: number, x: number) => ex.statBetaInc(a, b, x);
export const gammaP = (ex: EngineExports, a: number, x: number) => ex.statGammaP(a, x);
export const gammaQ = (ex: EngineExports, a: number, x: number) => ex.statGammaQ(a, x);

export interface TestResult {
  statistic: number;
  pValue: number;
}

// ── Normality and residual diagnostics ─────────────────────────────────────

/** Shapiro–Wilk (Royston, scipy.stats.shapiro). n ≥ 3 (p accurate up to n ≈ 5000). */
export function shapiroWilk(ex: EngineExports, values: ArrayLike<number>): TestResult {
  const v = finite(values, "shapiro_wilk");
  const out = alloc(ex, 16);
  check(ex.statShapiroWilk(put(ex, v), v.length, alloc(ex, (v.length * 2 + 2) * 8), out), "shapiro_wilk");
  const [statistic, pValue] = readF64(ex, out, 2);
  return { statistic: statistic!, pValue: pValue! };
}

/** D'Agostino–Pearson K² (scipy.stats.normaltest). n ≥ 8. */
export function dagostinoK2(
  ex: EngineExports,
  values: ArrayLike<number>,
): TestResult & { zSkew: number; zKurtosis: number } {
  const v = finite(values, "dagostino_k2");
  const out = alloc(ex, 32);
  check(ex.statDagostinoK2(put(ex, v), v.length, alloc(ex, 32), out), "dagostino_k2");
  const r = readF64(ex, out, 4);
  return { statistic: r[0]!, pValue: r[1]!, zSkew: r[2]!, zKurtosis: r[3]! };
}

/** Anderson–Darling, normal with estimated mean/σ (statsmodels normal_ad). */
export function andersonDarling(ex: EngineExports, values: ArrayLike<number>): TestResult {
  const v = finite(values, "anderson_darling");
  const out = alloc(ex, 16);
  check(ex.statAndersonDarling(put(ex, v), v.length, alloc(ex, (v.length + 4) * 8), out), "anderson_darling");
  const r = readF64(ex, out, 2);
  return { statistic: r[0]!, pValue: r[1]! };
}

/**
 * Lilliefors KS test. The Dallal–Wilkinson p-value is valid only up to 0.1:
 * when `pValueIsUpperRange` is true, report "p > 0.10" (pValue holds 0.1).
 */
export function lilliefors(
  ex: EngineExports,
  values: ArrayLike<number>,
): TestResult & { pValueIsUpperRange: boolean } {
  const v = finite(values, "lilliefors");
  const out = alloc(ex, 24);
  check(ex.statLilliefors(put(ex, v), v.length, alloc(ex, (v.length + 4) * 8), out), "lilliefors");
  const r = readF64(ex, out, 3);
  return { statistic: r[0]!, pValue: r[1]!, pValueIsUpperRange: r[2] === 0 };
}

/** Jarque–Bera (scipy.stats.jarque_bera). */
export function jarqueBera(
  ex: EngineExports,
  values: ArrayLike<number>,
): TestResult & { skew: number; kurtosis: number } {
  const v = finite(values, "jarque_bera");
  const out = alloc(ex, 32);
  check(ex.statJarqueBera(put(ex, v), v.length, alloc(ex, 32), out), "jarque_bera");
  const r = readF64(ex, out, 4);
  return { statistic: r[0]!, pValue: r[1]!, skew: r[2]!, kurtosis: r[3]! };
}

/** Durbin–Watson on residuals in time order. */
export function durbinWatson(ex: EngineExports, residuals: ArrayLike<number>): number {
  const v = finite(residuals, "durbin_watson");
  const out = alloc(ex, 8);
  check(ex.statDurbinWatson(put(ex, v), v.length, out), "durbin_watson");
  return readF64(ex, out, 1)[0]!;
}

/**
 * Breusch–Pagan (Koenker, statsmodels het_breuschpagan robust=True).
 * X: m×k row-major regressors WITHOUT the constant column.
 */
export function breuschPagan(
  ex: EngineExports,
  residuals: ArrayLike<number>,
  X: ArrayLike<number>,
  k: number,
): TestResult & { df: number } {
  const e = finite(residuals, "breusch_pagan");
  const m = e.length;
  if (X.length !== m * k) throw new Error("breusch_pagan: X shape");
  const out = alloc(ex, 16);
  const scratch = alloc(ex, ex.statRegressionScratchCells(m, k) * 8);
  check(ex.statBreuschPagan(put(ex, e), put(ex, finite(X, "breusch_pagan")), m, k, scratch, out), "breusch_pagan");
  const r = readF64(ex, out, 2);
  return { statistic: r[0]!, pValue: r[1]!, df: k };
}

/** VIF per column of X (m×k, no constant column): 1/(1 − R²_j); +∞ when perfectly collinear. */
export function vif(ex: EngineExports, X: ArrayLike<number>, k: number): number[] {
  const x = finite(X, "vif");
  const m = x.length / k;
  if (!Number.isInteger(m)) throw new Error("vif: X shape");
  const out = alloc(ex, k * 8);
  const scratch = alloc(ex, ex.statRegressionScratchCells(m, k) * 8);
  check(ex.statVif(put(ex, x), m, k, scratch, out), "vif");
  return Array.from(readF64(ex, out, k));
}

// ── Correlation tests ──────────────────────────────────────────────────────

export interface CorrelationTest {
  coefficient: number;
  pValue: number;
}

function pairs(x: ArrayLike<number>, y: ArrayLike<number>, label: string): [number[], number[]] {
  if (x.length !== y.length) throw new Error(`${label}: x/y length mismatch`);
  return [finite(x, label), finite(y, label)];
}

/** Pearson r, two-sided p (scipy.stats.pearsonr). */
export function pearsonTest(ex: EngineExports, x: ArrayLike<number>, y: ArrayLike<number>): CorrelationTest {
  const [a0, b0] = pairs(x, y, "pearson");
  // r and its p-value do not depend on the scale of each variable: values far from 1 are divided by a power
  // of two (exact), so that the sums of squares neither overflow nor underflow (as scipy normalises).
  const sa = pow2ScaleOf(a0);
  const sb = pow2ScaleOf(b0);
  const a = sa === 1 ? a0 : a0.map((v) => v / sa);
  const b = sb === 1 ? b0 : b0.map((v) => v / sb);
  const out = alloc(ex, 16);
  check(ex.statPearsonTest(put(ex, a), put(ex, b), a.length, out), "pearson");
  const r = readF64(ex, out, 2);
  return { coefficient: r[0]!, pValue: r[1]! };
}

/** Point-biserial r (scipy.stats.pointbiserialr): `binary` must hold only 0/1. */
export function pointBiserialTest(
  ex: EngineExports,
  binary: ArrayLike<number>,
  y: ArrayLike<number>,
): CorrelationTest {
  const b = Array.from(binary);
  if (b.some((v) => v !== 0 && v !== 1)) throw new Error("point_biserial: binary variable must be 0/1");
  return pearsonTest(ex, b, y);
}

/** Spearman ρ with average ranks, two-sided t-approximation p (scipy.stats.spearmanr). */
export function spearmanTest(ex: EngineExports, x: ArrayLike<number>, y: ArrayLike<number>): CorrelationTest {
  const [a, b] = pairs(x, y, "spearman");
  const n = a.length;
  const out = alloc(ex, 16);
  check(ex.statSpearmanTest(put(ex, a), put(ex, b), n, alloc(ex, n * 20 + 8), out), "spearman");
  const r = readF64(ex, out, 2);
  return { coefficient: r[0]!, pValue: r[1]! };
}

/** Kendall τ-b (Knight O(n log n)), asymptotic tie-corrected p (scipy method="asymptotic"). */
export function kendallTauB(
  ex: EngineExports,
  x: ArrayLike<number>,
  y: ArrayLike<number>,
): CorrelationTest & { z: number } {
  const [a, b] = pairs(x, y, "kendall");
  const n = a.length;
  const out = alloc(ex, 24);
  check(ex.statKendallTauB(put(ex, a), put(ex, b), n, alloc(ex, n * 8 + 8), out), "kendall");
  const r = readF64(ex, out, 3);
  return { coefficient: r[0]!, pValue: r[1]!, z: r[2]! };
}

/** Average ranks (1-based; ties share their mean rank). */
export function rankAverage(ex: EngineExports, values: ArrayLike<number>): number[] {
  const v = finite(values, "rank");
  const out = alloc(ex, Math.max(1, v.length) * 8);
  check(ex.statRankAverage(put(ex, v), v.length, alloc(ex, v.length * 4 + 4), out), "rank");
  return Array.from(readF64(ex, out, v.length));
}

/** Cramér's V of a contingency table of counts, with Pearson χ² (no Yates) and p. */
export function cramersV(
  ex: EngineExports,
  table: number[][],
): { v: number; chi2: number; pValue: number; df: number } {
  const r = table.length;
  const c = table[0]?.length ?? 0;
  if (table.some((row) => row.length !== c)) throw new Error("cramers_v: ragged table");
  const out = alloc(ex, 32);
  check(ex.statCramersV(put(ex, table.flat()), r, c, alloc(ex, (r + c) * 8), out), "cramers_v");
  const o = readF64(ex, out, 4);
  return { v: o[0]!, chi2: o[1]!, pValue: o[2]!, df: o[3]! };
}

// ── Bootstrap, Wilson, multiple testing ───────────────────────────────────

export interface BootstrapOptions {
  /** Number of resamples (factory 2000). */
  nResamples?: number;
  /** Confidence level (factory 0.95). */
  confidenceLevel?: number;
  method?: "percentile" | "bca";
  seed?: bigint;
}

export const FACTORY_BOOTSTRAP = {
  nResamples: 2000,
  confidenceLevel: 0.95,
  method: "bca" as const,
  seed: 0n,
};

export interface BootstrapResult {
  low: number;
  high: number;
  estimate: number;
  method: "percentile" | "bca";
  nResamples: number;
  confidenceLevel: number;
  /** BCa only. */
  z0?: number;
  acceleration?: number;
  /** The B bootstrap statistics (for a distribution chart). */
  distribution: number[];
}

/** Resampled index arrays for a sample of size n (bootstrap stream), in batches. */
export function* bootstrapIndexBatches(
  ex: EngineExports,
  n: number,
  nResamples: number,
  seed: bigint,
  batchCells = 1 << 20,
): Generator<Int32Array, void, void> {
  const perBatch = Math.max(1, Math.min(nResamples, Math.floor(batchCells / n)));
  const buf = alloc(ex, perBatch * n * 4);
  seedPrng(ex, seed);
  let done = 0;
  let state: [bigint, bigint, bigint, bigint] | null = null;
  while (done < nResamples) {
    const b = Math.min(perBatch, nResamples - done);
    if (state) {
      const rc = ex.prngSetState(...state);
      if (rc !== 0) throw new StatsError(rc, "bootstrap prngSetState");
    }
    check(ex.statBootstrapIndices(n, b, state ? 1 : 0, buf), "bootstrap_indices");
    state = [
      BigInt.asUintN(64, BigInt(ex.prngState0())),
      BigInt.asUintN(64, BigInt(ex.prngState1())),
      BigInt.asUintN(64, BigInt(ex.prngState2())),
      BigInt.asUintN(64, BigInt(ex.prngState3())),
    ];
    const all = readI32(ex, buf, b * n);
    for (let k = 0; k < b; k++) yield Int32Array.from(all.subarray(k * n, (k + 1) * n));
    done += b;
  }
}

/**
 * Bootstrap confidence interval of `statistic(indices)` over a sample of size
 * n (scipy.stats.bootstrap, one sample). The callback receives the resampled
 * row indices; BCa also evaluates it on the n leave-one-out index arrays.
 */
export function bootstrapInterval(
  ex: EngineExports,
  n: number,
  statistic: (indices: Int32Array) => number,
  options: BootstrapOptions = {},
): BootstrapResult {
  const B = options.nResamples ?? FACTORY_BOOTSTRAP.nResamples;
  const cl = options.confidenceLevel ?? FACTORY_BOOTSTRAP.confidenceLevel;
  const method = options.method ?? FACTORY_BOOTSTRAP.method;
  const seed = options.seed ?? FACTORY_BOOTSTRAP.seed;
  if (n < 2) throw new StatsError(ERR_SHAPE, "bootstrap (n < 2)");
  const theta: number[] = [];
  for (const idx of bootstrapIndexBatches(ex, n, B, seed)) theta.push(statistic(idx));
  const full = Int32Array.from({ length: n }, (_, i) => i);
  const estimate = statistic(full);
  const thetaPtr = put(ex, theta);
  const scratch = alloc(ex, (B + 2) * 8);
  if (method === "percentile") {
    const out = alloc(ex, 16);
    check(ex.statBootstrapPercentile(thetaPtr, B, cl, scratch, out), "bootstrap_percentile");
    const r = readF64(ex, out, 2);
    return { low: r[0]!, high: r[1]!, estimate, method, nResamples: B, confidenceLevel: cl, distribution: theta };
  }
  const jack: number[] = [];
  const loo = new Int32Array(n - 1);
  for (let i = 0; i < n; i++) {
    for (let j = 0, k = 0; j < n; j++) if (j !== i) loo[k++] = j;
    jack.push(statistic(loo));
  }
  const out = alloc(ex, 48);
  check(ex.statBootstrapBca(thetaPtr, B, estimate, put(ex, jack), n, cl, scratch, out), "bootstrap_bca");
  const r = readF64(ex, out, 6);
  return {
    low: r[0]!,
    high: r[1]!,
    estimate,
    method,
    nResamples: B,
    confidenceLevel: cl,
    z0: r[2]!,
    acceleration: r[3]!,
    distribution: theta,
  };
}

/** Wilson score interval for k successes out of n (statsmodels method="wilson"). */
export function wilsonInterval(ex: EngineExports, k: number, n: number, confidenceLevel = 0.95): [number, number] {
  const out = alloc(ex, 16);
  check(ex.statWilsonInterval(k, n, confidenceLevel, out), "wilson");
  const r = readF64(ex, out, 2);
  return [r[0]!, r[1]!];
}

/** Bonferroni or Benjamini–Hochberg adjusted p-values; reject = adjusted ≤ alpha. */
export function adjustPValues(
  ex: EngineExports,
  pValues: ArrayLike<number>,
  method: "bonferroni" | "bh",
  alpha = 0.05,
): { adjusted: number[]; reject: boolean[] } {
  const p = Array.from(pValues);
  const m = p.length;
  const out = alloc(ex, Math.max(1, m) * 8);
  check(
    ex.statAdjustPValues(put(ex, p), m, method === "bonferroni" ? 0 : 1, alloc(ex, m * 4 + 4), out),
    "adjust_p",
  );
  const adjusted = Array.from(readF64(ex, out, m));
  return { adjusted, reject: adjusted.map((v) => v <= alpha) };
}

/** χ² quantile (e.g. a Mahalanobis threshold: chi2Ppf(0.975, p)). */
export const chi2Ppf = (ex: EngineExports, p: number, k: number) => ex.statChi2Ppf(p, k);
