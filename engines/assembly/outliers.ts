/**
 * Outlier detection and actions (P-26).
 * Stats fit on the provided rows (caller passes training rows only when predictive).
 * Validity: u8 1=present, 0=missing. Missing never flagged as outlier.
 */

import { f64Load, f64Store } from "./memory";
import {
  OK,
  ERR_SHAPE,
  ERR_EMPTY,
  ERR_DOMAIN,
  neumaierSum,
  quantileType7,
} from "./kernels";

export const OUTLIER_Z: i32 = 0;
export const OUTLIER_MOD_Z: i32 = 1;
export const OUTLIER_IQR: i32 = 2;
export const OUTLIER_PERCENTILE: i32 = 3;

export const ACTION_CAP: i32 = 0; // winsorize identical
export const ACTION_REPLACE: i32 = 1;
export const ACTION_FLAG: i32 = 2;
export const ACTION_REMOVE: i32 = 3;

export const FACTORY_Z_THRESHOLD: f64 = 3.0;
export const FACTORY_MOD_Z_THRESHOLD: f64 = 3.5;
export const FACTORY_IQR_MULT: f64 = 1.5;
export const FACTORY_PCT_LO: f64 = 0.01;
export const FACTORY_PCT_HI: f64 = 0.99;
/** Iglewicz–Hoaglin's constant (≈ Φ⁻¹(0.75)): M = 0.6745·|x − median| / MAD, as documented and exported. */
export const MOD_Z_K: f64 = 0.6745;
export const FACTORY_REPLACE: f64 = 0.0;

@inline
function u8Load(ptr: usize, index: i32): u8 {
  return load<u8>(ptr + usize(index));
}

@inline
function u8Store(ptr: usize, index: i32, value: u8): void {
  store<u8>(ptr + usize(index), value);
}

function gatherFinite(
  values: usize,
  valid: usize,
  n: i32,
  dense: usize,
): i32 {
  let k = 0;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) continue;
    const v = f64Load(values, i);
    if (!isFinite(v)) continue;
    f64Store(dense, k, v);
    k++;
  }
  return k;
}

function sortAsc(ptr: usize, n: i32): void {
  for (let start = (n >>> 1) - 1; start >= 0; start--) sift(ptr, start, n);
  for (let end = n - 1; end > 0; end--) {
    const t = f64Load(ptr, 0);
    f64Store(ptr, 0, f64Load(ptr, end));
    f64Store(ptr, end, t);
    sift(ptr, 0, end);
  }
}

function sift(ptr: usize, root: i32, end: i32): void {
  let r = root;
  while (true) {
    let c = (r << 1) + 1;
    if (c >= end) break;
    const right = c + 1;
    if (right < end && f64Load(ptr, right) > f64Load(ptr, c)) c = right;
    if (f64Load(ptr, r) >= f64Load(ptr, c)) break;
    const t = f64Load(ptr, r);
    f64Store(ptr, r, f64Load(ptr, c));
    f64Store(ptr, c, t);
    r = c;
  }
}

function sampleMeanStd(
  dense: usize,
  k: i32,
  outMean: usize,
  outStd: usize,
): i32 {
  if (k < 2) return ERR_EMPTY;
  const rc = neumaierSum(dense, k, outMean);
  if (rc != OK) return rc;
  const mu = f64Load(outMean, 0) / f64(k);
  f64Store(outMean, 0, mu);
  let ss: f64 = 0;
  let c: f64 = 0;
  for (let i = 0; i < k; i++) {
    const d = f64Load(dense, i) - mu;
    const v = d * d;
    const t = ss + v;
    if (abs(ss) >= abs(v)) c += ss - t + v;
    else c += v - t + ss;
    ss = t;
  }
  f64Store(outStd, 0, Math.sqrt((ss + c) / f64(k - 1)));
  return OK;
}

/** Fit Z-score: sample mean + sample std (ddof=1). scratch length ≥ n. */
export function outlierFitZ(
  values: usize,
  valid: usize,
  n: i32,
  scratch: usize,
  outMean: usize,
  outStd: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const k = gatherFinite(values, valid, n, scratch);
  return sampleMeanStd(scratch, k, outMean, outStd);
}

/** Fit modified Z: median + MAD (raw). scratch ≥ n. */
export function outlierFitModZ(
  values: usize,
  valid: usize,
  n: i32,
  scratch: usize,
  outMedian: usize,
  outMad: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const k = gatherFinite(values, valid, n, scratch);
  if (k < 1) return ERR_EMPTY;
  sortAsc(scratch, k);
  const rc = quantileType7(scratch, k, 0.5, outMedian);
  if (rc != OK) return rc;
  const med = f64Load(outMedian, 0);
  const k2 = gatherFinite(values, valid, n, scratch);
  for (let i = 0; i < k2; i++) {
    f64Store(scratch, i, abs(f64Load(scratch, i) - med));
  }
  sortAsc(scratch, k2);
  return quantileType7(scratch, k2, 0.5, outMad);
}

/** Fit IQR bounds with factory multiplier. scratch ≥ n. */
export function outlierFitIqr(
  values: usize,
  valid: usize,
  n: i32,
  mult: f64,
  scratch: usize,
  outLo: usize,
  outHi: usize,
): i32 {
  if (n < 0 || !(mult > 0)) return ERR_SHAPE;
  const k = gatherFinite(values, valid, n, scratch);
  if (k < 1) return ERR_EMPTY;
  sortAsc(scratch, k);
  const rc1 = quantileType7(scratch, k, 0.25, outLo);
  if (rc1 != OK) return rc1;
  const rc2 = quantileType7(scratch, k, 0.75, outHi);
  if (rc2 != OK) return rc2;
  const q1 = f64Load(outLo, 0);
  const q3 = f64Load(outHi, 0);
  const iqr = q3 - q1;
  f64Store(outLo, 0, q1 - mult * iqr);
  f64Store(outHi, 0, q3 + mult * iqr);
  return OK;
}

/** Fit percentile tails (type-7). scratch ≥ n. */
export function outlierFitPercentile(
  values: usize,
  valid: usize,
  n: i32,
  pLo: f64,
  pHi: f64,
  scratch: usize,
  outLo: usize,
  outHi: usize,
): i32 {
  if (n < 0 || pLo < 0 || pHi > 1 || pLo >= pHi) return ERR_SHAPE;
  const k = gatherFinite(values, valid, n, scratch);
  if (k < 1) return ERR_EMPTY;
  sortAsc(scratch, k);
  const rc1 = quantileType7(scratch, k, pLo, outLo);
  if (rc1 != OK) return rc1;
  return quantileType7(scratch, k, pHi, outHi);
}

/** Flag Z-score outliers. Constant column (std=0): no flags. */
export function outlierDetectZ(
  values: usize,
  valid: usize,
  n: i32,
  mean: f64,
  std: f64,
  threshold: f64,
  outFlags: usize,
): i32 {
  if (n < 0 || !(threshold > 0)) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0 || !isFinite(f64Load(values, i)) || std == 0.0) {
      u8Store(outFlags, i, 0);
      continue;
    }
    const z = abs((f64Load(values, i) - mean) / std);
    u8Store(outFlags, i, z > threshold ? 1 : 0);
  }
  return OK;
}

/** Modified Z (Iglewicz–Hoaglin): 0.6745·|x − med| / MAD > threshold. MAD = 0 → no flags. */
export function outlierDetectModZ(
  values: usize,
  valid: usize,
  n: i32,
  median: f64,
  mad: f64,
  threshold: f64,
  outFlags: usize,
): i32 {
  if (n < 0 || !(threshold > 0)) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0 || !isFinite(f64Load(values, i)) || mad == 0.0) {
      u8Store(outFlags, i, 0);
      continue;
    }
    // Compared without dividing: 0.6745·|x − med| > t·MAD.
    u8Store(outFlags, i, MOD_Z_K * abs(f64Load(values, i) - median) > threshold * mad ? 1 : 0);
  }
  return OK;
}

/** Bound-based detect (IQR / percentile). */
export function outlierDetectBounds(
  values: usize,
  valid: usize,
  n: i32,
  lo: f64,
  hi: f64,
  outFlags: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0 || !isFinite(f64Load(values, i))) {
      u8Store(outFlags, i, 0);
      continue;
    }
    const v = f64Load(values, i);
    u8Store(outFlags, i, v < lo || v > hi ? 1 : 0);
  }
  return OK;
}

/**
 * Apply action to flagged cells.
 * CAP: clip to [lo,hi]. REPLACE: constant. FLAG: copy values, flags already set.
 * REMOVE: set valid=0 on flagged cells.
 */
export function outlierApply(
  values: usize,
  valid: usize,
  n: i32,
  flags: usize,
  action: i32,
  lo: f64,
  hi: f64,
  replaceConst: f64,
  outValues: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  if (
    action != ACTION_CAP &&
    action != ACTION_REPLACE &&
    action != ACTION_FLAG &&
    action != ACTION_REMOVE
  ) {
    return ERR_DOMAIN;
  }
  for (let i = 0; i < n; i++) {
    const present = u8Load(valid, i);
    const flagged = u8Load(flags, i);
    if (present == 0) {
      f64Store(outValues, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    const v = f64Load(values, i);
    if (flagged == 0) {
      f64Store(outValues, i, v);
      u8Store(outValid, i, 1);
      continue;
    }
    if (action == ACTION_REMOVE) {
      f64Store(outValues, i, 0);
      u8Store(outValid, i, 0);
    } else if (action == ACTION_REPLACE) {
      f64Store(outValues, i, replaceConst);
      u8Store(outValid, i, 1);
    } else if (action == ACTION_CAP) {
      let y = v;
      if (y < lo) y = lo;
      if (y > hi) y = hi;
      f64Store(outValues, i, y);
      u8Store(outValid, i, 1);
    } else {
      // FLAG: leave value unchanged
      f64Store(outValues, i, v);
      u8Store(outValid, i, 1);
    }
  }
  return OK;
}
