/**
 * MET-09 calibration host wrappers. Reliability bins + Brier + log loss.
 * No JS numerical fallback — Wasm kernels only.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64, readI32 } from "./memory";
import {
  brierScore,
  logLossBinary,
  logLossMulticlass,
  MetricKernelError,
  MetricUndefinedError,
} from "./metrics-api";

export const FACTORY_CALIB_BINS = 10;
export const CALIB_EQUAL_WIDTH = 0;
export const CALIB_QUANTILE = 1;

export type CalibBinStrategy = "equal_width" | "quantile";

export interface ReliabilityBin {
  /** Mean predicted probability in the bin. */
  meanPredicted: number;
  /** Fraction of positive labels in the bin. */
  fractionPositive: number;
  count: number;
  binIndex: number;
}

export interface ReliabilityCurve {
  strategy: CalibBinStrategy;
  nBinsRequested: number;
  bins: ReliabilityBin[];
  emptyBinsOmitted: number;
  nonEmptyBins: number;
}

export interface CalibrationResult {
  /** One-vs-rest curves; length 1 for binary. */
  curves: ReliabilityCurve[];
  brier: number | null;
  logLoss: number | null;
  /** True when probabilities were unavailable. */
  undefinedReason?: string;
}

function strategyCode(s: CalibBinStrategy): number {
  return s === "quantile" ? CALIB_QUANTILE : CALIB_EQUAL_WIDTH;
}

/**
 * Binary reliability curve (MET-09). Empty bins omitted and counted.
 */
export function reliabilityCurve(
  exports: EngineExports,
  y01: number[],
  probs: number[],
  options: {
    nBins?: number;
    strategy?: CalibBinStrategy;
  } = {},
): ReliabilityCurve {
  if (y01.length !== probs.length) throw new Error("y/probs length mismatch");
  const n = y01.length;
  const nBins = options.nBins ?? FACTORY_CALIB_BINS;
  const strategy = options.strategy ?? "equal_width";
  if (n < 1) throw new MetricUndefinedError("reliability");

  const yPtr = alloc(exports, n * 8);
  const pPtr = alloc(exports, n * 8);
  writeF64(exports, yPtr, y01);
  writeF64(exports, pPtr, probs);
  const scratchBytes = Math.max(
    exports.metricReliabilityScratchBytes(n, nBins),
    64,
  );
  const scratch = alloc(exports, scratchBytes);
  const outMean = alloc(exports, nBins * 8);
  const outFrac = alloc(exports, nBins * 8);
  const outCount = alloc(exports, nBins * 8);
  const outEmpty = alloc(exports, 4);
  const outNonEmpty = alloc(exports, 4);
  const rc = exports.metricReliabilityCurve(
    yPtr,
    pPtr,
    n,
    nBins,
    strategyCode(strategy),
    scratch,
    outMean,
    outFrac,
    outCount,
    outEmpty,
    outNonEmpty,
  );
  if (rc === -20) throw new MetricUndefinedError("reliability");
  if (rc !== 0) throw new MetricKernelError(rc, "reliability");

  const means = readF64(exports, outMean, nBins);
  const fracs = readF64(exports, outFrac, nBins);
  const counts = readF64(exports, outCount, nBins);
  const emptyBinsOmitted = readI32(exports, outEmpty, 1)[0]!;
  const nonEmptyBins = readI32(exports, outNonEmpty, 1)[0]!;
  const bins: ReliabilityBin[] = [];
  for (let b = 0; b < nBins; b++) {
    const c = counts[b]!;
    if (c === 0) continue;
    bins.push({
      binIndex: b,
      meanPredicted: means[b]!,
      fractionPositive: fracs[b]!,
      count: c,
    });
  }
  return {
    strategy,
    nBinsRequested: nBins,
    bins,
    emptyBinsOmitted,
    nonEmptyBins,
  };
}

/**
 * Full MET-09 panel. Multiclass → one-vs-rest curves.
 * Binary Brier uses positive-class probability; multiclass log loss uses full simplex.
 */
export function calibrationMetrics(
  exports: EngineExports,
  yClassIds: number[],
  /** Row-major n × nClasses probabilities. */
  probsRowMajor: number[],
  nClasses: number,
  options: {
    nBins?: number;
    strategy?: CalibBinStrategy;
    /** Positive class index for binary Brier (default last / 1). */
    positiveClass?: number;
  } = {},
): CalibrationResult {
  const n = yClassIds.length;
  if (nClasses < 2) {
    return { curves: [], brier: null, logLoss: null, undefinedReason: "nClasses < 2" };
  }
  if (probsRowMajor.length !== n * nClasses) {
    throw new Error("probs shape mismatch");
  }
  if (n < 1) {
    return {
      curves: [],
      brier: null,
      logLoss: null,
      undefinedReason: "no rows",
    };
  }

  const strategy = options.strategy ?? "equal_width";
  const nBins = options.nBins ?? FACTORY_CALIB_BINS;
  const curves: ReliabilityCurve[] = [];

  for (let c = 0; c < nClasses; c++) {
    const y01: number[] = [];
    const pC: number[] = [];
    for (let i = 0; i < n; i++) {
      y01.push(yClassIds[i] === c ? 1 : 0);
      pC.push(probsRowMajor[i * nClasses + c]!);
    }
    // Skip OVR class with no positives and no mass — still try; kernel may undefine
    try {
      curves.push(reliabilityCurve(exports, y01, pC, { nBins, strategy }));
    } catch (e) {
      if (e instanceof MetricUndefinedError) continue;
      throw e;
    }
  }

  let brier: number | null = null;
  let logLoss: number | null = null;

  if (nClasses === 2) {
    const pos = options.positiveClass ?? 1;
    const y01 = yClassIds.map((y) => (y === pos ? 1 : 0));
    const pPos = Array.from({ length: n }, (_, i) => probsRowMajor[i * 2 + pos]!);
    brier = brierScore(exports, y01, pPos);
    logLoss = logLossBinary(exports, y01, pPos);
  } else {
    logLoss = logLossMulticlass(exports, yClassIds, probsRowMajor, nClasses);
    // Multiclass Brier (scikit-learn ≥ 1.7 brier_score_loss): mean over samples
    // of Σ_k (p_ik − 1[y_i = k])², i.e. the SUM over classes of the per-class
    // one-vs-rest Brier scores (each a mean over samples). Range [0, 2].
    let sum = 0;
    for (let c = 0; c < nClasses; c++) {
      const y01 = yClassIds.map((y) => (y === c ? 1 : 0));
      const pC = Array.from({ length: n }, (_, i) => probsRowMajor[i * nClasses + c]!);
      sum += brierScore(exports, y01, pC);
    }
    brier = sum;
  }

  if (curves.length === 0) {
    return {
      curves: [],
      brier,
      logLoss,
      undefinedReason: "all reliability curves empty",
    };
  }
  return { curves, brier, logLoss };
}
