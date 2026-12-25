/** Wrappers for engines/assembly/linear_inference.ts (engines plan 6.3). No JS numerical fallback. */
import type { EngineExports } from "./types";
import { alloc, readF64, writeF64 } from "./memory";
import { pow2ScaleOf } from "./linear-api";

export class LinearInferenceError extends Error {
  constructor(readonly code: number, label: string) {
    super(code === -20 ? `${label}: not identified (collinear features or too few rows)` : `Wasm ${label} failed with code ${code}`);
    this.name = "LinearInferenceError";
  }
}

function f64s(ex: EngineExports, v: ArrayLike<number>): number {
  const p = alloc(ex, Math.max(1, v.length) * 8);
  if (v.length) writeF64(ex, p, Array.from(v));
  return p;
}

export interface OlsInference {
  /** Term names: "const" first when there is an intercept. */
  terms: string[];
  coef: number[];
  se: number[];
  t: number[];
  pValues: number[];
  ciLow: number[];
  ciHigh: number[];
  /** Heteroskedasticity-robust standard errors (White HC0 … HC3). */
  seHC: { HC0: number[]; HC1: number[]; HC2: number[]; HC3: number[] };
  sigma2: number;
  r2: number;
  adjR2: number;
  fStatistic: number | null;
  fPValue: number | null;
  logLik: number;
  aic: number;
  bic: number;
  conditionNumber: number;
  dfResid: number;
  dfModel: number;
  nObs: number;
  confidenceLevel: number;
}

/** statsmodels OLS (or WLS with `weights`) with optional constant. */
export function olsInference(
  ex: EngineExports,
  X: number[],
  y: number[],
  nFeatures: number,
  featureNames: string[],
  options: { intercept?: boolean; weights?: number[]; alpha?: number } = {},
): OlsInference {
  const n = y.length;
  const intercept = options.intercept ?? true;
  const q = nFeatures + (intercept ? 1 : 0);
  const alpha = options.alpha ?? 0.05;
  const out = alloc(ex, (10 * q + 12) * 8);
  const rc = ex.olsInference(f64s(ex, X), f64s(ex, y), options.weights ? f64s(ex, options.weights) : 0, n, nFeatures, intercept ? 1 : 0, alpha, alloc(ex, ex.olsInferenceScratchCells(n, q) * 8), out);
  if (rc !== 0) throw new LinearInferenceError(rc, "OLS inference");
  const r = Array.from(readF64(ex, out, 10 * q + 12));
  const block = (b: number) => r.slice(b * q, (b + 1) * q);
  const s = r.slice(10 * q);
  const fin = (v: number) => (Number.isFinite(v) ? v : null);
  return {
    terms: [...(intercept ? ["const"] : []), ...featureNames],
    coef: block(0),
    se: block(1),
    t: block(2),
    pValues: block(3),
    ciLow: block(4),
    ciHigh: block(5),
    seHC: { HC0: block(6), HC1: block(7), HC2: block(8), HC3: block(9) },
    sigma2: s[0]!,
    r2: s[1]!,
    adjR2: s[2]!,
    fStatistic: fin(s[3]!),
    fPValue: fin(s[4]!),
    logLik: s[5]!,
    aic: s[6]!,
    bic: s[7]!,
    conditionNumber: s[8]!,
    dfResid: s[9]!,
    dfModel: s[10]!,
    nObs: s[11]!,
    confidenceLevel: 1 - alpha,
  };
}

/** Per alpha: effective df, GCV score and exact leave-one-out mean squared error of Ridge. */
export function ridgeDiagnostics(ex: EngineExports, X: number[], y: number[], nFeatures: number, alphas: number[], intercept = true): Array<{ alpha: number; df: number; gcv: number; looMse: number }> {
  const n = y.length;
  const out = alloc(ex, alphas.length * 3 * 8);
  // Values far from 1: X / s and α / s² give the same fits (pow2ScaleOf), so the same df, GCV and LOO error.
  const sc = pow2ScaleOf(X);
  const Xs = sc === 1 ? X : X.map((v) => v / sc);
  const as = sc === 1 ? alphas : alphas.map((a) => Math.min(a / sc / sc, Number.MAX_VALUE));
  const rc = ex.ridgeDiagnostics(f64s(ex, Xs), f64s(ex, y), n, nFeatures, intercept ? 1 : 0, f64s(ex, as), alphas.length, alloc(ex, ex.ridgeDiagnosticsScratchCells(n, nFeatures) * 8), out);
  if (rc !== 0) throw new LinearInferenceError(rc, "Ridge diagnostics");
  const r = readF64(ex, out, alphas.length * 3);
  return alphas.map((alpha, t) => ({ alpha, df: r[3 * t]!, gcv: r[3 * t + 1]!, looMse: r[3 * t + 2]! }));
}

/** Centred copies and means (Wasm). */
export function centerXy(ex: EngineExports, X: number[], y: number[], m: number, n: number): { Xc: number[]; yc: number[]; xMean: number[]; yMean: number } {
  const xc = alloc(ex, Math.max(1, m * n) * 8);
  const yc = alloc(ex, Math.max(1, m) * 8);
  const means = alloc(ex, n * 8);
  const ym = alloc(ex, 8);
  const rc = ex.centerColumns(f64s(ex, X), m, n, f64s(ex, y), means, xc, yc, ym);
  if (rc !== 0) throw new LinearInferenceError(rc, "centerColumns");
  return { Xc: Array.from(readF64(ex, xc, m * n)), yc: Array.from(readF64(ex, yc, m)), xMean: Array.from(readF64(ex, means, n)), yMean: readF64(ex, ym, 1)[0]! };
}

export function interceptFromMeans(ex: EngineExports, xMean: number[], coef: number[], yMean: number): number {
  return ex.interceptFromMeans(f64s(ex, xMean), f64s(ex, coef), coef.length, yMean);
}

/** k log-spaced values from hi down to lo. */
export function logGrid(ex: EngineExports, hi: number, lo: number, k: number): number[] {
  const out = alloc(ex, k * 8);
  const rc = ex.logGrid(hi, lo, k, out);
  if (rc !== 0) throw new LinearInferenceError(rc, "logGrid");
  return Array.from(readF64(ex, out, k));
}

export function enetAlphaMax(ex: EngineExports, Xc: number[], yc: number[], m: number, n: number, l1Ratio: number): number {
  return ex.enetAlphaMax(f64s(ex, Xc), f64s(ex, yc), m, n, l1Ratio);
}

export interface WaldInference {
  terms: string[];
  coef: number[];
  se: number[];
  z: number[];
  pValues: number[];
  ciLow: number[];
  ciHigh: number[];
  confidenceLevel: number;
}

/** statsmodels Logit-style Wald inference for an UNPENALIZED binary logistic fit. */
export function logisticWaldInference(
  ex: EngineExports,
  X: number[],
  nFeatures: number,
  coef: number[],
  intercept: number,
  featureNames: string[],
  options: { fitIntercept?: boolean; weights?: number[]; alpha?: number } = {},
): WaldInference {
  const n = X.length / nFeatures;
  const fi = options.fitIntercept ?? true;
  const q = nFeatures + (fi ? 1 : 0);
  const alpha = options.alpha ?? 0.05;
  const out = alloc(ex, 5 * q * 8);
  const rc = ex.logisticWaldInference(f64s(ex, X), options.weights ? f64s(ex, options.weights) : 0, n, nFeatures, f64s(ex, coef), intercept, fi ? 1 : 0, alpha, alloc(ex, (2 * q * q + q + 4) * 8), out);
  if (rc !== 0) throw new LinearInferenceError(rc, "logistic inference");
  const r = Array.from(readF64(ex, out, 5 * q));
  const block = (b: number) => r.slice(b * q, (b + 1) * q);
  return { terms: [...(fi ? ["const"] : []), ...featureNames], coef: [...(fi ? [intercept] : []), ...coef], se: block(0), z: block(1), pValues: block(2), ciLow: block(3), ciHigh: block(4), confidenceLevel: 1 - alpha };
}
