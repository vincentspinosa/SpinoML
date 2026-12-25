/**
 * Probability calibration kernels (engines plan 6.6): isotonic regression (PAV) and the
 * Platt sigmoid fitted to its optimum. No JS numerics.
 */
import type { EngineExports } from "./types";
import { alloc, readF64, readI32, writeF64 } from "./memory";

export class CalibrationError extends Error {
  constructor(public readonly code: number, op: string) {
    super(`${op} failed with code ${code}`);
    this.name = "CalibrationError";
  }
}

const f64s = (ex: EngineExports, v: number[]) => {
  const p = alloc(ex, Math.max(v.length, 1) * 8);
  if (v.length) writeF64(ex, p, v);
  return p;
};

export interface IsotonicFit {
  /** Thresholds (increasing x) and fitted values; prediction interpolates linearly, clipped. */
  x: number[];
  y: number[];
}

/** sklearn IsotonicRegression(increasing=True, out_of_bounds="clip").fit(x, y, sample_weight). */
export function isotonicFit(ex: EngineExports, x: number[], y: number[], weights?: number[]): IsotonicFit {
  const n = x.length;
  if (n < 1 || y.length !== n || (weights && weights.length !== n)) throw new Error("isotonic: shape");
  const outX = alloc(ex, n * 8);
  const outY = alloc(ex, n * 8);
  const outW = alloc(ex, n * 8);
  const outM = alloc(ex, 4);
  const rc = ex.isotonicFit(f64s(ex, x), f64s(ex, y), weights ? f64s(ex, weights) : 0, n, alloc(ex, 3 * n * 4), outX, outY, outW, outM);
  if (rc !== 0) throw new CalibrationError(rc, "isotonicFit");
  const m = readI32(ex, outM, 1)[0]!;
  return { x: Array.from(readF64(ex, outX, m)), y: Array.from(readF64(ex, outY, m)) };
}

export function isotonicPredict(ex: EngineExports, fit: IsotonicFit, x: number[]): number[] {
  const out = alloc(ex, Math.max(x.length, 1) * 8);
  const rc = ex.isotonicPredict(f64s(ex, fit.x), f64s(ex, fit.y), fit.x.length, f64s(ex, x), x.length, out);
  if (rc !== 0) throw new CalibrationError(rc, "isotonicPredict");
  return Array.from(readF64(ex, out, x.length));
}

export interface SigmoidFit {
  /** P(y = 1 | f) = 1 / (1 + exp(A·f + B)). */
  a: number;
  b: number;
}

/** Platt scaling with smoothed targets (prior-corrected), fitted to its optimum (sklearn _sigmoid_calibration). */
export function sigmoidFit(ex: EngineExports, f: number[], y01: number[]): SigmoidFit {
  const n = f.length;
  if (n < 1 || y01.length !== n) throw new Error("sigmoid calibration: shape");
  const a = alloc(ex, 8);
  const b = alloc(ex, 8);
  const rc = ex.sigmoidTrainTol(f64s(ex, f), f64s(ex, y01.map((v) => (v > 0 ? 1 : -1))), n, a, b, alloc(ex, n * 8), 1e-11, 200);
  if (rc !== 0) throw new CalibrationError(rc, "sigmoidTrainTol");
  return { a: readF64(ex, a, 1)[0]!, b: readF64(ex, b, 1)[0]! };
}

export function sigmoidPredict(ex: EngineExports, fit: SigmoidFit, f: number[]): number[] {
  return f.map((v) => ex.sigmoidPredict(v, fit.a, fit.b));
}

/** Average of the members' calibrated probabilities (rows normalised as sklearn). cal[m] is n × kc. */
export function combineCalibrated(ex: EngineExports, cal: number[][], n: number, k: number): number[] {
  const kc = k === 2 ? 1 : k;
  const out = alloc(ex, Math.max(n * k, 1) * 8);
  const rc = ex.calibrationCombine(f64s(ex, cal.flat()), cal.length, n, k, kc, out);
  if (rc !== 0) throw new CalibrationError(rc, "calibrationCombine");
  return Array.from(readF64(ex, out, n * k));
}
