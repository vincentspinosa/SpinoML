/**
 * Feature engineering (P-20 / P-17): polynomials, interactions, lags, rolling, cumulative.
 *
 * Lag / rolling / cumulative operate on an already order-confirmed sequence:
 * the host must pass rows sorted by the confirmed order column (P-17 / P-20).
 * No automatic sort inside Wasm.
 */

import { f64Load, f64Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";

export const FACTORY_LAG: i32 = 1;
export const FACTORY_ROLL_WINDOW: i32 = 3;
export const FACTORY_POLY_DEGREE: i32 = 2;
export const ROLL_MEAN: i32 = 0;
export const ROLL_SUM: i32 = 1;
export const ROLL_MIN: i32 = 2;
export const ROLL_MAX: i32 = 3;
export const ROLL_STD: i32 = 4; // sample std (ddof=1) when count≥2
export const CUM_SUM: i32 = 0;
export const CUM_MEAN: i32 = 1;
export const CUM_MIN: i32 = 2;
export const CUM_MAX: i32 = 3;

@inline
function u8Load(ptr: usize, index: i32): u8 {
  return load<u8>(ptr + usize(index));
}

@inline
function u8Store(ptr: usize, index: i32, value: u8): void {
  store<u8>(ptr + usize(index), value);
}

/**
 * Polynomial powers for one column: writes degree-1 columns of x^2 … x^degree
 * into out row-major n × (degree-1). Degree ∈ [2,5] (P-20).
 * Missing → missing on all powers.
 */
export function featurePolynomialPowers(
  values: usize,
  valid: usize,
  n: i32,
  degree: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  if (degree < 2 || degree > 5) return ERR_DOMAIN;
  const nOut = degree - 1; // powers 2..degree
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) {
      for (let p = 0; p < nOut; p++) {
        f64Store(out, i * nOut + p, 0);
        u8Store(outValid, i * nOut + p, 0);
      }
      continue;
    }
    const x = f64Load(values, i);
    if (!isFinite(x)) {
      for (let p = 0; p < nOut; p++) {
        f64Store(out, i * nOut + p, 0);
        u8Store(outValid, i * nOut + p, 0);
      }
      continue;
    }
    let pow: f64 = x;
    for (let d = 2; d <= degree; d++) {
      pow *= x;
      const j = d - 2;
      f64Store(out, i * nOut + j, pow);
      u8Store(outValid, i * nOut + j, 1);
    }
  }
  return OK;
}

/**
 * Pairwise products of selected columns.
 * X row-major n×nCols; colIndices length nSel (i32); out n × (nSel*(nSel-1)/2).
 */
export function featurePairwiseInteractions(
  X: usize,
  valid: usize,
  n: i32,
  nCols: i32,
  colIndices: usize,
  nSel: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0 || nCols < 0 || nSel < 2) return ERR_SHAPE;
  for (let a = 0; a < nSel; a++) {
    const ca = load<i32>(colIndices + usize(a) * 4);
    if (ca < 0 || ca >= nCols) return ERR_SHAPE;
  }
  const nPairs = (nSel * (nSel - 1)) / 2;
  let pair = 0;
  for (let a = 0; a < nSel; a++) {
    const ca = load<i32>(colIndices + usize(a) * 4);
    for (let b = a + 1; b < nSel; b++) {
      const cb = load<i32>(colIndices + usize(b) * 4);
      for (let i = 0; i < n; i++) {
        const va = u8Load(valid, i * nCols + ca);
        const vb = u8Load(valid, i * nCols + cb);
        if (va == 0 || vb == 0) {
          f64Store(out, i * nPairs + pair, 0);
          u8Store(outValid, i * nPairs + pair, 0);
          continue;
        }
        const xa = f64Load(X, i * nCols + ca);
        const xb = f64Load(X, i * nCols + cb);
        if (!isFinite(xa) || !isFinite(xb)) {
          f64Store(out, i * nPairs + pair, 0);
          u8Store(outValid, i * nPairs + pair, 0);
          continue;
        }
        f64Store(out, i * nPairs + pair, xa * xb);
        u8Store(outValid, i * nPairs + pair, 1);
      }
      pair++;
    }
  }
  return OK;
}

/**
 * Lag feature on an order-confirmed sequence (P-20). Factory lag=1.
 * out[i] = values[i-lag]; first `lag` rows missing.
 */
export function featureLag(
  values: usize,
  valid: usize,
  n: i32,
  lag: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0 || lag < 1) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    if (i < lag) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    const src = i - lag;
    if (u8Load(valid, src) == 0) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    const v = f64Load(values, src);
    if (!isFinite(v)) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    f64Store(out, i, v);
    u8Store(outValid, i, 1);
  }
  return OK;
}

/**
 * Trailing rolling window, inclusive of current row (P-17).
 * minPeriods factory = window. skipMissing: 0 = any missing → missing;
 * 1 = compute over finite present only (still need ≥ minPeriods finite).
 * kind: mean/sum/min/max/std.
 */
export function featureRolling(
  values: usize,
  valid: usize,
  n: i32,
  window: i32,
  minPeriods: i32,
  skipMissing: i32,
  kind: i32,
  scratch: usize,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0 || window < 1 || minPeriods < 1 || minPeriods > window) {
    return ERR_SHAPE;
  }
  if (kind < 0 || kind > 6) return ERR_DOMAIN;
  for (let i = 0; i < n; i++) {
    const start = i - window + 1 < 0 ? 0 : i - window + 1;
    let count = 0;
    let missingInWin = false;
    for (let j = start; j <= i; j++) {
      if (u8Load(valid, j) == 0 || !isFinite(f64Load(values, j))) {
        missingInWin = true;
        continue;
      }
      f64Store(scratch, count, f64Load(values, j));
      count++;
    }
    if (skipMissing == 0 && missingInWin) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    // Window length in rows (not just finite): for skipMissing=0 we already returned.
    // For skipMissing=1, require count ≥ minPeriods.
    // For skipMissing=0, require full window size when i+1≥window, else i+1 ≥ minPeriods
    // and all present.
    const rowSpan = i - start + 1;
    if (skipMissing == 0) {
      if (rowSpan < minPeriods || count != rowSpan) {
        f64Store(out, i, 0);
        u8Store(outValid, i, 0);
        continue;
      }
    } else if (count < minPeriods) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    let y: f64 = 0;
    if (kind == ROLL_SUM || kind == ROLL_MEAN) {
      let s: f64 = 0;
      let c: f64 = 0;
      for (let t = 0; t < count; t++) {
        const v = f64Load(scratch, t);
        const sum = s + v;
        if (abs(s) >= abs(v)) c += s - sum + v;
        else c += v - sum + s;
        s = sum;
      }
      y = s + c;
      if (kind == ROLL_MEAN) y /= f64(count);
    } else if (kind == ROLL_MIN) {
      y = f64Load(scratch, 0);
      for (let t = 1; t < count; t++) {
        const v = f64Load(scratch, t);
        if (v < y) y = v;
      }
    } else if (kind == ROLL_MAX) {
      y = f64Load(scratch, 0);
      for (let t = 1; t < count; t++) {
        const v = f64Load(scratch, t);
        if (v > y) y = v;
      }
    } else if (kind == 5) {
      // median of the window (insertion sort of ≤ window values)
      for (let t = 1; t < count; t++) {
        const v = f64Load(scratch, t);
        let q = t - 1;
        while (q >= 0 && f64Load(scratch, q) > v) {
          f64Store(scratch, q + 1, f64Load(scratch, q));
          q--;
        }
        f64Store(scratch, q + 1, v);
      }
      y = count % 2 == 1 ? f64Load(scratch, count / 2) : 0.5 * (f64Load(scratch, count / 2 - 1) + f64Load(scratch, count / 2));
    } else if (kind == 6) {
      // sample variance (ddof 1)
      if (count < 2) {
        f64Store(out, i, 0);
        u8Store(outValid, i, 0);
        continue;
      }
      let mu: f64 = 0;
      for (let t = 0; t < count; t++) mu += f64Load(scratch, t);
      mu /= f64(count);
      let ss: f64 = 0;
      for (let t = 0; t < count; t++) {
        const d = f64Load(scratch, t) - mu;
        ss += d * d;
      }
      y = ss / f64(count - 1);
    } else {
      // sample std
      if (count < 2) {
        f64Store(out, i, 0);
        u8Store(outValid, i, 0);
        continue;
      }
      let s: f64 = 0;
      for (let t = 0; t < count; t++) s += f64Load(scratch, t);
      const mu = s / f64(count);
      let ss: f64 = 0;
      for (let t = 0; t < count; t++) {
        const d = f64Load(scratch, t) - mu;
        ss += d * d;
      }
      y = Math.sqrt(ss / f64(count - 1));
    }
    f64Store(out, i, y);
    u8Store(outValid, i, 1);
  }
  return OK;
}

/**
 * Cumulative ops on order-confirmed sequence (P-17).
 * Missing: if skipMissing=0, missing stops further output as missing from that point
 * until a present value? Spec: cumulative follow confirmed order; missing stays missing
 * for that row; subsequent rows continue with last finite state (pandas skipna default
 * for cumsum is True). We use: missing row → missing out; running state ignores missing
 * when skipMissing=1; when skipMissing=0, a missing row yields missing and does not
 * update state (pandas cumsum skipna=False propagates NaN forever after first NaN).
 *
 * P-17: "missing values skipped only if the user enables that option" applies to rolling;
 * for cumulative we mirror: skipMissing=0 → after first missing, all subsequent missing;
 * skipMissing=1 → missing rows stay missing but state continues.
 */
export function featureCumulative(
  values: usize,
  valid: usize,
  n: i32,
  kind: i32,
  skipMissing: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  if (kind < 0 || kind > 3) return ERR_DOMAIN;
  let sum: f64 = 0;
  let count: i32 = 0;
  let mn: f64 = 0;
  let mx: f64 = 0;
  let alive = true;
  let started = false;
  for (let i = 0; i < n; i++) {
    const present = u8Load(valid, i) != 0 && isFinite(f64Load(values, i));
    if (!present) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      if (skipMissing == 0) alive = false;
      continue;
    }
    if (!alive) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    const x = f64Load(values, i);
    if (!started) {
      sum = x;
      count = 1;
      mn = x;
      mx = x;
      started = true;
    } else {
      sum += x;
      count++;
      if (x < mn) mn = x;
      if (x > mx) mx = x;
    }
    let y: f64 = 0;
    if (kind == CUM_SUM) y = sum;
    else if (kind == CUM_MEAN) y = sum / f64(count);
    else if (kind == CUM_MIN) y = mn;
    else y = mx;
    f64Store(out, i, y);
    u8Store(outValid, i, 1);
  }
  return OK;
}

/**
 * Difference over k steps (pandas Series.diff / pct_change, periods = k ≥ 1).
 * mode 0: x_t − x_{t−k}; mode 1: x_t / x_{t−k} − 1 (x_{t−k} = 0 → ±∞, 0/0 → missing).
 * The first k rows, and rows whose inputs are missing, are missing.
 */
export function featureDiff(
  values: usize,
  valid: usize,
  n: i32,
  k: i32,
  mode: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0 || k < 1) return ERR_SHAPE;
  if (mode != 0 && mode != 1) return ERR_DOMAIN;
  for (let i = 0; i < n; i++) {
    const j = i - k;
    if (j < 0 || u8Load(valid, i) == 0 || u8Load(valid, j) == 0) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    const a = f64Load(values, i);
    const b = f64Load(values, j);
    const r = mode == 0 ? a - b : a / b - 1.0;
    if (isNaN(r)) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
    } else {
      f64Store(out, i, r);
      u8Store(outValid, i, 1);
    }
  }
  return OK;
}

/**
 * Monomials of k columns (sklearn PolynomialFeatures terms).
 * X: n×k row-major; exps: nTerms×k i32 exponents (row = one term).
 * out: nTerms×n (term-major). A term is missing when a column it uses is missing.
 */
export function featureMonomials(
  X: usize,
  valid: usize,
  n: i32,
  k: i32,
  exps: usize,
  nTerms: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0 || k < 1 || nTerms < 0) return ERR_SHAPE;
  for (let t = 0; t < nTerms; t++) {
    for (let i = 0; i < n; i++) {
      let prod: f64 = 1.0;
      let ok = true;
      for (let j = 0; j < k; j++) {
        const e = load<i32>(exps + usize(t * k + j) * 4);
        if (e < 0) return ERR_DOMAIN;
        if (e == 0) continue;
        if (u8Load(valid, i * k + j) == 0) {
          ok = false;
          break;
        }
        const x = f64Load(X, i * k + j);
        for (let r = 0; r < e; r++) prod *= x;
      }
      f64Store(out, t * n + i, ok ? prod : 0.0);
      u8Store(outValid, t * n + i, ok ? 1 : 0);
    }
  }
  return OK;
}
