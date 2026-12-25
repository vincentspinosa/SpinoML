/** Wrappers of the chart computation kernels (engines plan 8.3). No JS numerics. */
import type { EngineExports } from "./types";
import { alloc, readF64, readI32, writeF64, writeI32 } from "./memory";
import { quantileType7 } from "./api";

const f64s = (ex: EngineExports, v: number[]) => {
  const p = alloc(ex, Math.max(v.length, 1) * 8);
  if (v.length) writeF64(ex, p, v);
  return p;
};
function run(ex: EngineExports, op: string, n: number, f: (out: number) => number): number[] {
  const out = alloc(ex, Math.max(n, 1) * 8);
  const rc = f(out);
  if (rc !== 0) throw new Error(`${op} failed (${rc})`);
  return Array.from(readF64(ex, out, n));
}

/** Ascending order of values (Wasm heap argsort). */
export function argsortWasm(ex: EngineExports, v: number[]): number[] {
  const idx = alloc(ex, Math.max(v.length, 1) * 4);
  if (ex.argsort(f64s(ex, v), v.length, idx) !== 0) throw new Error("argsort failed");
  return Array.from(readI32(ex, idx, v.length));
}

export function sortWasm(ex: EngineExports, v: number[]): number[] {
  return argsortWasm(ex, v).map((i) => v[i]!);
}

/** statsmodels lowess on (x, y); returns x sorted and the fitted values. */
export function lowess(ex: EngineExports, x: number[], y: number[], frac = 2 / 3, it = 3): { x: number[]; fit: number[] } {
  const o = argsortWasm(ex, x);
  const xs = o.map((i) => x[i]!);
  const ys = o.map((i) => y[i]!);
  const n = xs.length;
  const fit = run(ex, "lowess", n, (out) => ex.chartLowess(f64s(ex, xs), f64s(ex, ys), n, frac, it, alloc(ex, 4 * n * 8), out));
  return { x: xs, fit };
}

export function olsLine(ex: EngineExports, x: number[], y: number[]): { intercept: number; slope: number } {
  const v = run(ex, "ols_line", 2, (out) => ex.chartOlsLine(f64s(ex, x), f64s(ex, y), x.length, out));
  return { intercept: v[0]!, slope: v[1]! };
}

export function meanCi(ex: EngineExports, v: number[], level = 0.95): { mean: number; se: number; low: number; high: number } {
  const r = run(ex, "mean_ci", 4, (out) => ex.chartMeanCi(f64s(ex, v), v.length, level, out));
  return { mean: r[0]!, se: r[1]!, low: r[2]!, high: r[3]! };
}

export function hist2d(ex: EngineExports, x: number[], y: number[], nx: number, ny: number, xr: [number, number], yr: [number, number]): number[] {
  return run(ex, "hist2d", nx * ny, (out) => ex.chartHist2d(f64s(ex, x), f64s(ex, y), x.length, nx, ny, xr[0], xr[1], yr[0], yr[1], out));
}

export function kde2d(ex: EngineExports, x: number[], y: number[], gx: number[], gy: number[], hx: number, hy: number): number[] {
  return run(ex, "kde2d", gx.length * gy.length, (out) => ex.chartKde2d(f64s(ex, x), f64s(ex, y), x.length, f64s(ex, gx), gx.length, f64s(ex, gy), gy.length, hx, hy, out));
}

/** Type-7 quartiles, whiskers at the most extreme values within 1.5 IQR, outliers. */
export function boxStats(ex: EngineExports, v: number[]): { q1: number; q2: number; q3: number; low: number; high: number; outliers: number[] } {
  const s = sortWasm(ex, v);
  const q1 = quantileType7(ex, s, 0.25);
  const q2 = quantileType7(ex, s, 0.5);
  const q3 = quantileType7(ex, s, 0.75);
  const iqr = q3 - q1; // fences as in charts/compute.ts computeBoxPlot
  const fence = [q1 - 1.5 * iqr, q3 + 1.5 * iqr];
  const inside = s.filter((x) => x >= fence[0]! && x <= fence[1]!);
  return { q1, q2, q3, low: inside[0] ?? q1, high: inside[inside.length - 1] ?? q3, outliers: s.filter((x) => x < fence[0]! || x > fence[1]!) };
}

/** Evenly spaced grid of g points over [a, b]. */
export function linspace(a: number, b: number, g: number): number[] {
  return Array.from({ length: g }, (_, i) => (g === 1 ? a : a + ((b - a) * i) / (g - 1)));
}

// ── model-chart kernels (engines plan 8.3) ──────────────────────────────
function check(rc: number, op: string): void {
  if (rc === -20) throw new Error(`${op}: undefined for this data (one class only, or too few distinct values).`);
  if (rc !== 0) throw new Error(`${op} failed (${rc})`);
}
export interface RocCurve {
  fpr: number[];
  tpr: number[];
  /** First threshold is +∞ (sklearn ≥ 1.3). */
  thresholds: number[];
  auc: number;
}
/** sklearn roc_curve(drop_intermediate=True) + auc. y01: 1 = positive. */
export function rocCurve(ex: EngineExports, y01: number[], score: number[]): RocCurve {
  const n = y01.length;
  const cap = n + 1;
  const [fp, tp, th, info] = [alloc(ex, cap * 8), alloc(ex, cap * 8), alloc(ex, cap * 8), alloc(ex, 16)];
  check(ex.chartRocCurve(f64s(ex, y01), f64s(ex, score), n, alloc(ex, 32 * Math.max(n, 1)), fp, tp, th, info), "ROC curve");
  const [c, auc] = Array.from(readF64(ex, info, 2));
  return { fpr: Array.from(readF64(ex, fp, c!)), tpr: Array.from(readF64(ex, tp, c!)), thresholds: Array.from(readF64(ex, th, c!)), auc: auc! };
}
export interface PrCurve {
  precision: number[];
  recall: number[];
  /** Ascending; precision[i], recall[i], f1[i] belong to thresholds[i]. */
  thresholds: number[];
  f1: number[];
  averagePrecision: number;
}
/** sklearn precision_recall_curve + average_precision_score. */
export function prCurve(ex: EngineExports, y01: number[], score: number[]): PrCurve {
  const n = y01.length;
  const cap = n + 1;
  const [p, r, th, f1, info] = [alloc(ex, cap * 8), alloc(ex, cap * 8), alloc(ex, cap * 8), alloc(ex, cap * 8), alloc(ex, 16)];
  check(ex.chartPrCurve(f64s(ex, y01), f64s(ex, score), n, alloc(ex, 32 * Math.max(n, 1)), p, r, th, f1, info), "Precision–recall curve");
  const [m, ap] = Array.from(readF64(ex, info, 2));
  return { precision: Array.from(readF64(ex, p, m! + 1)), recall: Array.from(readF64(ex, r, m! + 1)), thresholds: Array.from(readF64(ex, th, m!)), f1: Array.from(readF64(ex, f1, m!)), averagePrecision: ap! };
}
export interface CalibrationCurve {
  probPred: number[];
  probTrue: number[];
  counts: number[];
  edges: number[];
}
/** sklearn calibration_curve (uniform or quantile bins); empty bins are dropped. */
export function calibrationCurve(ex: EngineExports, y01: number[], prob: number[], nBins = 10, strategy: "uniform" | "quantile" = "uniform"): CalibrationCurve {
  const n = y01.length;
  const [pp, pt, ct, ed, info] = [alloc(ex, nBins * 8), alloc(ex, nBins * 8), alloc(ex, nBins * 8), alloc(ex, (nBins + 1) * 8), alloc(ex, 8)];
  check(ex.chartCalibrationCurve(f64s(ex, y01), f64s(ex, prob), n, nBins, strategy === "quantile" ? 1 : 0, alloc(ex, 8 * Math.max(n, 1) + 24 * (nBins + 1)), pp, pt, ct, ed, info), "Calibration curve");
  const c = readF64(ex, info, 1)[0]!;
  return { probPred: Array.from(readF64(ex, pp, c)), probTrue: Array.from(readF64(ex, pt, c)), counts: Array.from(readF64(ex, ct, c)), edges: Array.from(readF64(ex, ed, nBins + 1)) };
}
export interface OlsInfluence {
  fitted: number[];
  residuals: number[];
  leverage: number[];
  studentized: number[];
  cooks: number[];
  nParams: number;
  sigma2: number;
}
/** statsmodels OLS(y, [1, X]).get_influence(): hat diagonal, internal studentized residuals, Cook's distance. */
export function olsInfluence(ex: EngineExports, X: number[], y: number[], nFeatures: number, intercept: boolean): OlsInfluence {
  const n = y.length;
  const k = nFeatures + (intercept ? 1 : 0);
  const out = alloc(ex, 5 * n * 8);
  const info = alloc(ex, 16);
  check(ex.chartOlsInfluence(f64s(ex, X), f64s(ex, y), n, nFeatures, intercept ? 1 : 0, alloc(ex, 16 * n * Math.max(k, 1) + 8 * n + 8 * k + 8), out, info), "OLS influence");
  const all = Array.from(readF64(ex, out, 5 * n));
  const [kk, s2] = Array.from(readF64(ex, info, 2));
  return { fitted: all.slice(0, n), residuals: all.slice(n, 2 * n), leverage: all.slice(2 * n, 3 * n), studentized: all.slice(3 * n, 4 * n), cooks: all.slice(4 * n), nParams: kk!, sigma2: s2! };
}
/** sklearn silhouette_samples (euclidean); labels 0..k−1, −1 = noise (NaN, left out). */
export function silhouetteSamples(ex: EngineExports, X: number[], labels: number[], nFeatures: number, k: number): number[] {
  const n = labels.length;
  const lab = alloc(ex, Math.max(n, 1) * 4);
  writeI32(ex, lab, labels);
  const out = alloc(ex, Math.max(n, 1) * 8);
  check(ex.chartSilhouetteSamples(f64s(ex, X), lab, n, nFeatures, k, alloc(ex, 12 * Math.max(k, 1)), out), "Silhouette");
  return Array.from(readF64(ex, out, n));
}
/** Distance of each row to its k-th nearest other row (euclidean). */
export function kDistances(ex: EngineExports, X: number[], nFeatures: number, k: number): number[] {
  const n = X.length / nFeatures;
  const out = alloc(ex, Math.max(n, 1) * 8);
  check(ex.chartKDistance(f64s(ex, X), n, nFeatures, k, alloc(ex, 8 * Math.max(k, 1)), out), "k-distance");
  return Array.from(readF64(ex, out, n));
}
/** scipy mquantiles (default alphap = betap = 0.4, as sklearn's partial-dependence grid uses). */
export function mquantiles(ex: EngineExports, values: number[], probs: number[], alphap = 0.4, betap = 0.4): number[] {
  const s = sortWasm(ex, values);
  const p = f64s(ex, s);
  return probs.map((q) => ex.chartMquantile(p, s.length, q, alphap, betap));
}
