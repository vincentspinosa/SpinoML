/** Wrappers for the metric kernels of the metric registry (engines plan 7.1). No JS numerics. */
import type { EngineExports } from "./types";
import { alloc, readF64, writeF64, writeI32 } from "./memory";
import { MetricKernelError, MetricUndefinedError } from "./metrics-api";

const f64s = (ex: EngineExports, v: ArrayLike<number>) => {
  const p = alloc(ex, Math.max(v.length, 1) * 8);
  if (v.length) writeF64(ex, p, Array.from(v));
  return p;
};
const i32s = (ex: EngineExports, v: ArrayLike<number>) => {
  const p = alloc(ex, Math.max(v.length, 1) * 4);
  if (v.length) writeI32(ex, p, Array.from(v));
  return p;
};
function run(ex: EngineExports, label: string, nOut: number, f: (out: number) => number): number[] {
  const out = alloc(ex, Math.max(nOut, 1) * 8);
  const rc = f(out);
  if (rc === -20) throw new MetricUndefinedError(label);
  if (rc !== 0) throw new MetricKernelError(rc, label);
  return Array.from(readF64(ex, out, nOut));
}

export interface ClassReport {
  precision: number[];
  recall: number[];
  f1: number[];
  support: number[];
  macro: { precision: number; recall: number; f1: number };
  weighted: { precision: number; recall: number; f1: number };
  micro: { precision: number; recall: number; f1: number };
}

/** From a k × k confusion matrix (rows true). zeroDivision: value of undefined ratios (NaN = left out). */
export function classReport(ex: EngineExports, conf: number[], k: number, options: { beta?: number; zeroDivision?: number } = {}): ClassReport {
  const v = run(ex, "class_report", 4 * k + 9, (o) => ex.metricClassReport(f64s(ex, conf), k, options.beta ?? 1, options.zeroDivision ?? 0, o));
  const trio = (at: number) => ({ precision: v[at]!, recall: v[at + 1]!, f1: v[at + 2]! });
  return { precision: v.slice(0, k), recall: v.slice(k, 2 * k), f1: v.slice(2 * k, 3 * k), support: v.slice(3 * k, 4 * k), macro: trio(4 * k), weighted: trio(4 * k + 3), micro: trio(4 * k + 6) };
}

export const mccMulticlass = (ex: EngineExports, conf: number[], k: number) => run(ex, "mcc", 1, (o) => ex.metricMccMulticlass(f64s(ex, conf), k, o))[0]!;
export const kappa = (ex: EngineExports, conf: number[], k: number, weighting: "none" | "linear" | "quadratic" = "none") =>
  run(ex, "cohen_kappa", 1, (o) => ex.metricKappa(f64s(ex, conf), k, weighting === "none" ? 0 : weighting === "linear" ? 1 : 2, o))[0]!;
export const topKAccuracy = (ex: EngineExports, yIds: number[], proba: number[], k: number, topK: number) =>
  run(ex, "top_k_accuracy", 1, (o) => ex.metricTopK(i32s(ex, yIds), f64s(ex, proba), yIds.length, k, topK, o))[0]!;

export interface ThresholdScan {
  youden: { threshold: number; j: number; tpr: number; fpr: number };
  f1: { threshold: number; f1: number; precision: number; recall: number };
}
export function thresholdScan(ex: EngineExports, y01: number[], score: number[]): ThresholdScan {
  const n = y01.length;
  const v = run(ex, "threshold_scan", 8, (o) => ex.metricThresholdScan(f64s(ex, y01), f64s(ex, score), n, alloc(ex, 2 * n * 4), o));
  return { youden: { threshold: v[0]!, j: v[1]!, tpr: v[2]!, fpr: v[3]! }, f1: { threshold: v[4]!, f1: v[5]!, precision: v[6]!, recall: v[7]! } };
}

export function calibrationError(ex: EngineExports, correct: number[], conf: number[], nBins = 10): { ece: number; mce: number } {
  const v = run(ex, "ece", 2, (o) => ex.metricEce(f64s(ex, correct), f64s(ex, conf), correct.length, nBins, alloc(ex, 3 * nBins * 8), o));
  return { ece: v[0]!, mce: v[1]! };
}

export const tweedieDeviance = (ex: EngineExports, y: number[], p: number[], power: number) => run(ex, "tweedie_deviance", 1, (o) => ex.metricTweedieDeviance(f64s(ex, y), f64s(ex, p), y.length, power, o))[0]!;
export const d2Tweedie = (ex: EngineExports, y: number[], p: number[], power: number) =>
  run(ex, "d2_tweedie", 1, (o) => ex.metricD2Tweedie(f64s(ex, y), f64s(ex, p), y.length, power, alloc(ex, (y.length + 1) * 8), o))[0]!;
export const pinballLoss = (ex: EngineExports, y: number[], p: number[], alpha: number) => run(ex, "pinball_loss", 1, (o) => ex.metricPinball(f64s(ex, y), f64s(ex, p), y.length, alpha, o))[0]!;
export const d2Pinball = (ex: EngineExports, y: number[], p: number[], alpha: number) =>
  run(ex, "d2_pinball", 1, (o) => ex.metricD2Pinball(f64s(ex, y), f64s(ex, p), y.length, alpha, alloc(ex, y.length * 8), o))[0]!;
export const wape = (ex: EngineExports, y: number[], p: number[]) => run(ex, "wape", 1, (o) => ex.metricWape(f64s(ex, y), f64s(ex, p), y.length, o))[0]!;
export function intervalCoverage(ex: EngineExports, y: number[], lower: number[], upper: number[]): { coverage: number; meanWidth: number } {
  const v = run(ex, "interval_coverage", 2, (o) => ex.metricIntervalCoverage(f64s(ex, y), f64s(ex, lower), f64s(ex, upper), y.length, o));
  return { coverage: v[0]!, meanWidth: v[1]! };
}
export const weightedAverage = (ex: EngineExports, v: number[], w?: number[]) => run(ex, "weighted_average", 1, (o) => ex.metricWeightedAverage(f64s(ex, v), w ? f64s(ex, w) : 0, v.length, o))[0]!;
export const contingency = (ex: EngineExports, a: number[], b: number[], ka: number, kb: number) => run(ex, "contingency", ka * kb, (o) => ex.metricContingency(i32s(ex, a), i32s(ex, b), a.length, ka, kb, o));
export const amiFromContingency = (ex: EngineExports, cont: number[], ka: number, kb: number) => run(ex, "ami", 1, (o) => ex.metricAmiFromContingency(f64s(ex, cont), ka, kb, alloc(ex, (ka + kb) * 8), o))[0]!;
