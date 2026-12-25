/**
 * MET-09 calibration: reliability curve bins (equal-width factory / quantile).
 * Empty bins are omitted by the host; this kernel reports per-bin counts.
 * Brier and log loss live in metrics.ts — no JS numerical fallback.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import {
  OK,
  ERR_SHAPE,
  ERR_EMPTY,
  ERR_DOMAIN,
  quantileType7,
  argsort,
} from "./kernels";
import { ERR_UNDEFINED } from "./metrics";

export const CALIB_EQUAL_WIDTH: i32 = 0;
export const CALIB_QUANTILE: i32 = 1;

/**
 * Reliability curve for binary y ∈ {0,1} and positive-class probability.
 *
 * strategy: 0 = equal-width on [0,1], 1 = quantile bins on probs.
 * nBins factory 10.
 *
 * outMeanPred / outFracPos / outCount: length nBins (f64).
 * Empty bins have count 0; host omits them and uses emptyCount.
 * outEmptyCount / outNonEmptyCount: i32 scalars.
 *
 * scratch layout (bytes from scratch):
 *   edges: (nBins+1) f64
 *   acc: 3*nBins f64  (sumPred, sumY, count)
 *   sorted: n f64
 *   tmp: n f64
 *   idx: n i32
 */
export function metricReliabilityCurve(
  y: usize,
  probs: usize,
  n: i32,
  nBins: i32,
  strategy: i32,
  scratch: usize,
  outMeanPred: usize,
  outFracPos: usize,
  outCount: usize,
  outEmptyCount: usize,
  outNonEmptyCount: usize,
): i32 {
  if (n < 1) return ERR_EMPTY;
  if (nBins < 1) return ERR_SHAPE;
  if (strategy != CALIB_EQUAL_WIDTH && strategy != CALIB_QUANTILE) {
    return ERR_DOMAIN;
  }

  for (let b = 0; b < nBins; b++) {
    f64Store(outMeanPred, b, 0);
    f64Store(outFracPos, b, 0);
    f64Store(outCount, b, 0);
  }

  for (let i = 0; i < n; i++) {
    const yi = f64Load(y, i);
    const pr = f64Load(probs, i);
    if (yi != 0.0 && yi != 1.0) return ERR_DOMAIN;
    if (!isFinite(pr) || pr < 0.0 || pr > 1.0) return ERR_DOMAIN;
  }

  const edges = scratch;
  const acc = scratch + usize((nBins + 1) * 8);
  const sorted = acc + usize(3 * nBins * 8);
  const tmp = sorted + usize(n * 8);
  const idx = tmp + usize(n * 8);

  if (strategy == CALIB_EQUAL_WIDTH) {
    for (let b = 0; b <= nBins; b++) {
      f64Store(edges, b, f64(b) / f64(nBins));
    }
  } else {
    for (let i = 0; i < n; i++) f64Store(sorted, i, f64Load(probs, i));
    const rcSort = argsort(sorted, n, idx);
    if (rcSort != OK) return rcSort;
    for (let i = 0; i < n; i++) {
      f64Store(tmp, i, f64Load(probs, i32Load(idx, i)));
    }
    for (let i = 0; i < n; i++) f64Store(sorted, i, f64Load(tmp, i));

    f64Store(edges, 0, 0.0);
    f64Store(edges, nBins, 1.0);
    for (let b = 1; b < nBins; b++) {
      const p = f64(b) / f64(nBins);
      const rcQ = quantileType7(sorted, n, p, tmp);
      if (rcQ != OK) return rcQ;
      f64Store(edges, b, f64Load(tmp, 0));
    }
    for (let b = 1; b <= nBins; b++) {
      const prev = f64Load(edges, b - 1);
      const cur = f64Load(edges, b);
      if (cur < prev) f64Store(edges, b, prev);
    }
  }

  for (let b = 0; b < nBins; b++) {
    f64Store(acc, b * 3, 0);
    f64Store(acc, b * 3 + 1, 0);
    f64Store(acc, b * 3 + 2, 0);
  }

  for (let i = 0; i < n; i++) {
    const pr = f64Load(probs, i);
    const yi = f64Load(y, i);
    let bin: i32 = -1;
    for (let b = 0; b < nBins; b++) {
      const lo = f64Load(edges, b);
      const hi = f64Load(edges, b + 1);
      if (b == nBins - 1) {
        if (pr >= lo && pr <= hi) {
          bin = b;
          break;
        }
      } else if (pr >= lo && pr < hi) {
        bin = b;
        break;
      }
    }
    if (bin < 0) {
      for (let b = nBins - 1; b >= 0; b--) {
        if (pr >= f64Load(edges, b) && pr <= f64Load(edges, b + 1)) {
          bin = b;
          break;
        }
      }
    }
    if (bin < 0) return ERR_DOMAIN;
    const base = bin * 3;
    f64Store(acc, base, f64Load(acc, base) + pr);
    f64Store(acc, base + 1, f64Load(acc, base + 1) + yi);
    f64Store(acc, base + 2, f64Load(acc, base + 2) + 1.0);
  }

  let empty: i32 = 0;
  let nonEmpty: i32 = 0;
  for (let b = 0; b < nBins; b++) {
    const c = f64Load(acc, b * 3 + 2);
    f64Store(outCount, b, c);
    if (c == 0.0) {
      empty++;
      f64Store(outMeanPred, b, NaN);
      f64Store(outFracPos, b, NaN);
    } else {
      nonEmpty++;
      f64Store(outMeanPred, b, f64Load(acc, b * 3) / c);
      f64Store(outFracPos, b, f64Load(acc, b * 3 + 1) / c);
    }
  }
  i32Store(outEmptyCount, 0, empty);
  i32Store(outNonEmptyCount, 0, nonEmpty);
  if (nonEmpty == 0) return ERR_UNDEFINED;
  return OK;
}

/** Scratch bytes needed for reliability curve. */
export function metricReliabilityScratchBytes(n: i32, nBins: i32): i32 {
  return (nBins + 1 + 3 * nBins + n + n + 8) * 8 + n * 4;
}
