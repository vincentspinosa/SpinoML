/**
 * calibration host wrappers. Reliability bins + Brier + log loss.
 * No JS numerical fallback — Wasm kernels only.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64, readI32 } from "./memory";
import {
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

function strategyCode(s: CalibBinStrategy): number {
  return s === "quantile" ? CALIB_QUANTILE : CALIB_EQUAL_WIDTH;
}

/**
 * Binary reliability curve. Empty bins omitted and counted.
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
