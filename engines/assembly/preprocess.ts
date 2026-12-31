/**
 * Wasm-backed numerical preprocessing kernels.
 * Validity masks: u8 1 = present, 0 = missing.
 * Missing stays missing through transforms. No Float32.
 */

import { f64Load, f64Store } from "./memory";
import {
  OK,
  ERR_SHAPE,
  ERR_DOMAIN,
  neumaierSum,
  quantileType7,
} from "./kernels";

export const WARN_CONSTANT: i32 = 1;
export const ERR_ALL_MISSING: i32 = -10;

@inline
function u8Load(ptr: usize, index: i32): u8 {
  return load<u8>(ptr + usize(index));
}

@inline
function u8Store(ptr: usize, index: i32, value: u8): void {
  store<u8>(ptr + usize(index), value);
}

function gatherFiniteOnly(
  values: usize,
  valid: usize,
  n: i32,
  denseOut: usize,
): i32 {
  let k = 0;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) continue;
    const v = f64Load(values, i);
    if (!isFinite(v)) continue;
    f64Store(denseOut, k, v);
    k++;
  }
  return k;
}

function sortAscendingInPlace(ptr: usize, n: i32): void {
  // Heapsort for determinism.
  for (let start = (n >>> 1) - 1; start >= 0; start--) {
    siftDownF64(ptr, start, n);
  }
  for (let end = n - 1; end > 0; end--) {
    const tmp = f64Load(ptr, 0);
    f64Store(ptr, 0, f64Load(ptr, end));
    f64Store(ptr, end, tmp);
    siftDownF64(ptr, 0, end);
  }
}

function siftDownF64(ptr: usize, root: i32, end: i32): void {
  let r = root;
  while (true) {
    let child = (r << 1) + 1;
    if (child >= end) break;
    const right = child + 1;
    if (right < end && f64Load(ptr, right) > f64Load(ptr, child)) child = right;
    if (f64Load(ptr, r) >= f64Load(ptr, child)) break;
    const tmp = f64Load(ptr, r);
    f64Store(ptr, r, f64Load(ptr, child));
    f64Store(ptr, child, tmp);
    r = child;
  }
}

/** Scratch buffer for gather/sort — host must pass a buffer of length >= n. */
export function fitMeanPopStd(
  values: usize,
  valid: usize,
  n: i32,
  scratch: usize,
  outMean: usize,
  outStd: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const k = gatherFiniteOnly(values, valid, n, scratch);
  if (k == 0) return ERR_ALL_MISSING;
  // Mean: Neumaier sum (s, compensation cs), then q = s / k corrected by the exact residual
  // (s − q·k + cs) / k, so the mean is the correctly rounded mean in practice (one division alone
  // can be one ulp off, which (x − μ) exposes on near-constant columns).
  let s: f64 = 0;
  let cs: f64 = 0;
  for (let i = 0; i < k; i++) {
    const v = f64Load(scratch, i);
    const t = s + v;
    if (abs(s) >= abs(v)) cs += s - t + v;
    else cs += v - t + s;
    s = t;
  }
  if (!isFinite(s)) return ERR_DOMAIN;
  const kf = f64(k);
  let mu = s / kf;
  if (isFinite(134217729.0 * mu) && abs(mu) > 1e-280) {
    const p = mu * kf;
    const e = twoProductErr(mu, kf, p); // mu·k = p + e exactly
    mu += ((s - p) - e + cs) / kf;
  }
  f64Store(outMean, 0, mu);
  // Corrected two-pass variance (Björck): Σd² − (Σd)²/k removes the bias (μ − μ_d)² of summing
  // around the rounded mean, which matters when σ is within a few hundred ulps of |μ|.
  // Deviations are scaled by a power of two (exact) so d² neither overflows nor underflows.
  let maxD: f64 = 0;
  for (let i = 0; i < k; i++) maxD = max(maxD, abs(f64Load(scratch, i) - mu));
  const sc: f64 = maxD > 0 && isFinite(maxD) ? Math.pow(2, ceil(Math.log2(maxD))) : 1.0;
  let sumSq: f64 = 0;
  let c: f64 = 0;
  let sumD: f64 = 0;
  for (let i = 0; i < k; i++) {
    const d = (f64Load(scratch, i) - mu) / sc;
    sumD += d;
    const value = d * d;
    const t = sumSq + value;
    if (abs(sumSq) >= abs(value)) c += sumSq - t + value;
    else c += value - t + sumSq;
    sumSq = t;
  }
  // Population std (ddof=0), StandardScaler contract.
  const varPop = max(0.0, (sumSq + c) - (sumD * sumD) / kf) / kf;
  const std = sqrt(varPop) * sc;
  f64Store(outStd, 0, std);
  if (std == 0) return WARN_CONSTANT;
  return OK;
}

export function transformCenterScale(
  values: usize,
  valid: usize,
  n: i32,
  center: f64,
  scale: f64,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    u8Store(outValid, i, u8Load(valid, i));
    if (u8Load(valid, i) == 0) {
      f64Store(out, i, 0);
      continue;
    }
    // Zero scale (constant feature): sklearn `_handle_zeros_in_scale` sets
    // scale = 1 but still centres, so a constant column becomes 0.
    const sc = scale == 0 ? 1.0 : scale;
    f64Store(out, i, (f64Load(values, i) - center) / sc);
  }
  return OK;
}

export function fitMinMax(
  values: usize,
  valid: usize,
  n: i32,
  scratch: usize,
  outMin: usize,
  outMax: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const k = gatherFiniteOnly(values, valid, n, scratch);
  if (k == 0) return ERR_ALL_MISSING;
  let lo = f64Load(scratch, 0);
  let hi = lo;
  for (let i = 1; i < k; i++) {
    const v = f64Load(scratch, i);
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  f64Store(outMin, 0, lo);
  f64Store(outMax, 0, hi);
  if (lo == hi) return WARN_CONSTANT;
  return OK;
}

/**
 * Map to [rangeLow, rangeHigh]. Constant feature (span 0): sklearn
 * MinMaxScaler uses a unit data range, so every value maps to rangeLow.
 */
export function transformMinMax(
  values: usize,
  valid: usize,
  n: i32,
  dataMin: f64,
  dataMax: f64,
  rangeLow: f64,
  rangeHigh: f64,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const span = dataMax - dataMin;
  const rangeSpan = rangeHigh - rangeLow;
  for (let i = 0; i < n; i++) {
    u8Store(outValid, i, u8Load(valid, i));
    if (u8Load(valid, i) == 0) {
      f64Store(out, i, 0);
      continue;
    }
    const x = f64Load(values, i);
    const sp = span == 0 ? 1.0 : span;
    f64Store(out, i, rangeLow + ((x - dataMin) / sp) * rangeSpan);
  }
  return OK;
}

/** Impute mean or median (kind 0=mean, 1=median type-7). Writes fill into outFill. */
export function fitImputeStat(
  values: usize,
  valid: usize,
  n: i32,
  kind: i32,
  scratch: usize,
  outFill: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const k = gatherFiniteOnly(values, valid, n, scratch);
  if (k == 0) return ERR_ALL_MISSING;
  if (kind == 0) {
    const rc = neumaierSum(scratch, k, outFill);
    if (rc != OK) return rc;
    f64Store(outFill, 0, f64Load(outFill, 0) / f64(k));
    return OK;
  }
  if (kind == 1) {
    sortAscendingInPlace(scratch, k);
    return quantileType7(scratch, k, 0.5, outFill);
  }
  return ERR_DOMAIN;
}

/** Element-wise transforms. kind: 0=log, 1=log1p, 2=log2, 3=sqrt. */
export function transformUnary(
  values: usize,
  valid: usize,
  n: i32,
  kind: i32,
  shift: f64,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    // Outside the domain (log of 0 or less, square root of a negative, non-finite) → missing, per value.
    // log1p / log2 / log10 use the dedicated functions: log(1 + x) loses every digit for tiny x, and
    // log(x) / ln 2 is not exact on powers of two (numpy's log2(8) is exactly 3).
    const x = f64Load(values, i) + shift;
    let y: f64 = NaN;
    if (kind == 0) {
      if (x > 0) y = Math.log(x);
    } else if (kind == 1) {
      if (x > -1) y = Math.log1p(x);
    } else if (kind == 2) {
      if (x > 0) y = Math.log2(x);
    } else if (kind == 3) {
      if (x >= 0) y = sqrt(x);
    } else if (kind == 4) {
      if (x > 0) y = Math.log10(x);
    } else {
      return ERR_DOMAIN;
    }
    if (!isFinite(y)) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    f64Store(out, i, y);
    u8Store(outValid, i, 1);
  }
  return OK;
}

/**
 * Average rank for ties. Ranks are 1-based over finite present values.
 * Missing stays missing. Output is Float ranks in original order.
 */
export function transformAverageRank(
  values: usize,
  valid: usize,
  n: i32,
  scratch: usize,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  // scratch: the k finite values (f64), then their indices (i32).
  let k = 0;
  for (let i = 0; i < n; i++) {
    u8Store(outValid, i, 0);
    f64Store(out, i, 0);
    if (u8Load(valid, i) == 0) continue;
    const v = f64Load(values, i);
    if (!isFinite(v)) continue;
    f64Store(scratch, k, v);
    k++;
  }
  if (k == 0) return OK;

  // argsort indices 0..k-1 by scratch values — store indices at scratch+k*8
  const idxBase = scratch + usize(k) * 8;
  for (let i = 0; i < k; i++) store<i32>(idxBase + usize(i) * 4, i);
  // Heapsort indices
  for (let start = (k >>> 1) - 1; start >= 0; start--) {
    siftIdx(scratch, idxBase, start, k);
  }
  for (let end = k - 1; end > 0; end--) {
    const tmp = load<i32>(idxBase);
    store<i32>(idxBase, load<i32>(idxBase + usize(end) * 4));
    store<i32>(idxBase + usize(end) * 4, tmp);
    siftIdx(scratch, idxBase, 0, end);
  }

  // Build original-index list of finite rows
  const origBase = idxBase + usize(k) * 4;
  let t = 0;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) continue;
    if (!isFinite(f64Load(values, i))) continue;
    store<i32>(origBase + usize(t) * 4, i);
    t++;
  }

  // Assign average ranks
  let i = 0;
  while (i < k) {
    let j = i + 1;
    const vi = f64Load(scratch, load<i32>(idxBase + usize(i) * 4));
    while (j < k) {
      const vj = f64Load(scratch, load<i32>(idxBase + usize(j) * 4));
      if (vj != vi) break;
      j++;
    }
    // ranks i+1 .. j (1-based)
    let sumRanks: f64 = 0;
    for (let r = i; r < j; r++) sumRanks += f64(r + 1);
    const avg = sumRanks / f64(j - i);
    for (let r = i; r < j; r++) {
      const dense = load<i32>(idxBase + usize(r) * 4);
      const orig = load<i32>(origBase + usize(dense) * 4);
      f64Store(out, orig, avg);
      u8Store(outValid, orig, 1);
    }
    i = j;
  }
  return OK;
}

function siftIdx(values: usize, idxBase: usize, root: i32, end: i32): void {
  let r = root;
  while (true) {
    let child = (r << 1) + 1;
    if (child >= end) break;
    const right = child + 1;
    if (
      right < end &&
      f64Load(values, load<i32>(idxBase + usize(right) * 4)) >
        f64Load(values, load<i32>(idxBase + usize(child) * 4))
    ) {
      child = right;
    }
    if (
      f64Load(values, load<i32>(idxBase + usize(r) * 4)) >=
      f64Load(values, load<i32>(idxBase + usize(child) * 4))
    ) {
      break;
    }
    const tmp = load<i32>(idxBase + usize(r) * 4);
    store<i32>(
      idxBase + usize(r) * 4,
      load<i32>(idxBase + usize(child) * 4),
    );
    store<i32>(idxBase + usize(child) * 4, tmp);
    r = child;
  }
}

/** Dekker / Veltkamp: a·b = p + e exactly (|a|, |b| well below 1e300). */
function twoProductErr(a: f64, b: f64, p: f64): f64 {
  const ca = 134217729.0 * a;
  const ah = ca - (ca - a);
  const al = a - ah;
  const cb = 134217729.0 * b;
  const bh = cb - (cb - b);
  const bl = b - bh;
  return ((ah * bh - p) + ah * bl + al * bh) + al * bl;
}

/**
 * Linear interpolation of interior missing runs between finite anchors.
 * Endpoints stay missing (no extrapolation). Order confirmed by host.
 * hasX = 1: interpolate along the order values x (rows already sorted by x),
 * like numpy.interp / pandas interpolate(method="values"); a row whose x is not
 * finite stays missing. hasX = 0: x = 0…n−1 (index spacing).
 */
export function linearInterpolate(
  values: usize,
  valid: usize,
  n: i32,
  out: usize,
  outValid: usize,
  xs: usize,
  hasX: i32,
): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    f64Store(out, i, f64Load(values, i));
    u8Store(outValid, i, u8Load(valid, i));
  }
  let i = 0;
  while (i < n) {
    if (u8Load(valid, i) != 0) {
      i++;
      continue;
    }
    const start = i;
    while (i < n && u8Load(valid, i) == 0) i++;
    const end = i; // exclusive
    const left = start - 1;
    const right = end;
    if (left >= 0 && right < n && u8Load(valid, left) != 0 && u8Load(valid, right) != 0) {
      const y0 = f64Load(values, left);
      const y1 = f64Load(values, right);
      if (hasX == 0) {
        const span = f64(right - left);
        for (let j = start; j < end; j++) {
          const t = f64(j - left) / span;
          f64Store(out, j, y0 + t * (y1 - y0));
          u8Store(outValid, j, 1);
        }
      } else {
        const x0 = f64Load(xs, left);
        const x1 = f64Load(xs, right);
        if (!isFinite(x0) || !isFinite(x1) || x1 < x0) continue;
        const span = x1 - x0;
        for (let j = start; j < end; j++) {
          const xj = f64Load(xs, j);
          if (!isFinite(xj) || xj < x0 || xj > x1) continue;
          const t = span > 0.0 ? (xj - x0) / span : 0.0;
          f64Store(out, j, y0 + t * (y1 - y0));
          u8Store(outValid, j, 1);
        }
      }
    }
  }
  return OK;
}

/** Clip to [lo, hi] (either may be ±Infinity). Missing stays missing. */
export function transformClip(
  values: usize,
  valid: usize,
  n: i32,
  lo: f64,
  hi: f64,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  if (!(lo <= hi)) return ERR_DOMAIN;
  for (let i = 0; i < n; i++) {
    const ok = u8Load(valid, i);
    u8Store(outValid, i, ok);
    let v = f64Load(values, i);
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    f64Store(out, i, ok == 0 ? 0.0 : v);
  }
  return OK;
}
