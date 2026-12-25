/**
 * Wasm-backed numerical preprocessing kernels (decision register P-13, P-14,
 * P-21, P-22, P-28, P-29). Validity masks: u8 1 = present, 0 = missing.
 * Missing stays missing through transforms. No Float32 (F-04).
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
export const ERR_ZERO_NORM: i32 = -11;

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
  // Population std (ddof=0), StandardScaler contract P-21.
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

/** Robust: center = type-7 median, scale = type-7 IQR (Q75-Q25). */
export function fitRobust(
  values: usize,
  valid: usize,
  n: i32,
  scratch: usize,
  outMedian: usize,
  outIqr: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const k = gatherFiniteOnly(values, valid, n, scratch);
  if (k == 0) return ERR_ALL_MISSING;
  sortAscendingInPlace(scratch, k);
  // Temporary slots immediately after the dense block (host scratch ≥ n+2).
  const q1Ptr = scratch + usize(k) * 8;
  const q3Ptr = q1Ptr + 8;
  let rc = quantileType7(scratch, k, 0.5, outMedian);
  if (rc != OK) return rc;
  rc = quantileType7(scratch, k, 0.25, q1Ptr);
  if (rc != OK) return rc;
  rc = quantileType7(scratch, k, 0.75, q3Ptr);
  if (rc != OK) return rc;
  const iqr = f64Load(q3Ptr, 0) - f64Load(q1Ptr, 0);
  f64Store(outIqr, 0, iqr);
  if (iqr == 0) return WARN_CONSTANT;
  return OK;
}

export function fitMaxAbs(
  values: usize,
  valid: usize,
  n: i32,
  outMaxAbs: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  let maxa: f64 = 0;
  let any = false;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) continue;
    const v = f64Load(values, i);
    if (!isFinite(v)) continue;
    any = true;
    const a = abs(v);
    if (a > maxa) maxa = a;
  }
  if (!any) return ERR_ALL_MISSING;
  f64Store(outMaxAbs, 0, maxa);
  if (maxa == 0) return WARN_CONSTANT;
  return OK;
}

/**
 * Decimal scaling: divisor = 10^j with j the smallest integer such that
 * max(|x|) / 10^j < 1 (Han & Kamber). For an exact power of ten (e.g. 100)
 * this gives 1000, not 100. For maxAbs == 0, divisor = 1.
 */
/**
 * Decimal scaling: stores the EXPONENT j (smallest with max|x| / 10^j < 1); transformDivPow10 applies it.
 * Comparisons with 10^k are exact for |k| ≤ 22 (10^k exact, or a·10^m split exactly by twoProductErr);
 * beyond, within one rounding. Subnormal maxima work (j ≈ −323), where 10^j itself is not representable.
 */
export function fitDecimalScale(
  values: usize,
  valid: usize,
  n: i32,
  outExp: usize,
): i32 {
  const rc = fitMaxAbs(values, valid, n, outExp);
  if (rc == ERR_ALL_MISSING || rc == ERR_SHAPE) return rc;
  const maxa = f64Load(outExp, 0);
  if (maxa == 0 || !isFinite(maxa)) {
    f64Store(outExp, 0, 0);
    return WARN_CONSTANT;
  }
  let exp = i32(ceil(Math.log10(maxa)));
  while (geqPow10(maxa, exp)) exp += 1;
  while (!geqPow10(maxa, exp - 1)) exp -= 1;
  f64Store(outExp, 0, f64(exp));
  return OK;
}

/** x · 10^m (m ≥ 0): one exact power when m ≤ 22, two steps past the double range. */
function mulPow10(x: f64, m: i32): f64 {
  if (m <= 22) return x * Math.pow(10, f64(m));
  if (m <= 300) return x * Math.pow(10, f64(m));
  return x * 1e300 * Math.pow(10, f64(m - 300));
}

/** a ≥ 10^k, for a > 0 finite. */
function geqPow10(a: f64, k: i32): bool {
  if (k >= 0) return a >= Math.pow(10, f64(k)); // exact for k ≤ 22; 10^k = ∞ past the range
  const m = -k;
  if (m <= 22 && a >= 1e-280) {
    const F = Math.pow(10, f64(m));
    const p = a * F;
    const e = twoProductErr(a, F, p);
    return p > 1.0 || (p == 1.0 && e >= 0);
  }
  return mulPow10(a, m) >= 1.0;
}

/** x / 10^j for every valid value (the decimal-scaling transform). */
export function transformDivPow10(values: usize, valid: usize, n: i32, exp: i32, out: usize, outValid: usize): i32 {
  if (n < 0 || exp < -400 || exp > 400) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    u8Store(outValid, i, u8Load(valid, i));
    if (u8Load(valid, i) == 0) {
      f64Store(out, i, 0);
      continue;
    }
    const x = f64Load(values, i);
    let y: f64;
    if (exp < 0) y = mulPow10(x, -exp);
    else if (exp <= 22) y = x / Math.pow(10, f64(exp));
    else if (exp <= 300) y = x / Math.pow(10, f64(exp));
    else y = x / 1e300 / Math.pow(10, f64(exp - 300));
    f64Store(out, i, y);
  }
  return OK;
}

/** Pareto: center by mean, divide by sqrt(population std). */
export function fitPareto(
  values: usize,
  valid: usize,
  n: i32,
  scratch: usize,
  outMean: usize,
  outScale: usize,
): i32 {
  const rc = fitMeanPopStd(values, valid, n, scratch, outMean, outScale);
  if (rc == ERR_ALL_MISSING || rc == ERR_SHAPE) return rc;
  const std = f64Load(outScale, 0);
  if (std == 0) {
    f64Store(outScale, 0, 0);
    return WARN_CONSTANT;
  }
  f64Store(outScale, 0, sqrt(std));
  return OK;
}

/** Column L1 / L2 / Linf norm for scaling (divide by norm). */
export function fitColumnNorm(
  values: usize,
  valid: usize,
  n: i32,
  which: i32, // 1=L1, 2=L2, 3=Linf
  outNorm: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  let any = false;
  if (which == 1) {
    let sum: f64 = 0;
    for (let i = 0; i < n; i++) {
      if (u8Load(valid, i) == 0) continue;
      const v = f64Load(values, i);
      if (!isFinite(v)) continue;
      any = true;
      sum += abs(v);
    }
    if (!any) return ERR_ALL_MISSING;
    f64Store(outNorm, 0, sum);
    if (sum == 0) return WARN_CONSTANT;
    return OK;
  }
  if (which == 2) {
    let sum: f64 = 0;
    for (let i = 0; i < n; i++) {
      if (u8Load(valid, i) == 0) continue;
      const v = f64Load(values, i);
      if (!isFinite(v)) continue;
      any = true;
      sum += v * v;
    }
    if (!any) return ERR_ALL_MISSING;
    const nrm = sqrt(sum);
    f64Store(outNorm, 0, nrm);
    if (nrm == 0) return WARN_CONSTANT;
    return OK;
  }
  if (which == 3) {
    let m: f64 = 0;
    for (let i = 0; i < n; i++) {
      if (u8Load(valid, i) == 0) continue;
      const v = f64Load(values, i);
      if (!isFinite(v)) continue;
      any = true;
      const a = abs(v);
      if (a > m) m = a;
    }
    if (!any) return ERR_ALL_MISSING;
    f64Store(outNorm, 0, m);
    if (m == 0) return WARN_CONSTANT;
    return OK;
  }
  return ERR_DOMAIN;
}

export function transformDivide(
  values: usize,
  valid: usize,
  n: i32,
  divisor: f64,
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
    if (divisor == 0) {
      f64Store(out, i, f64Load(values, i)); // constant / zero-norm: unchanged
    } else {
      f64Store(out, i, f64Load(values, i) / divisor);
    }
  }
  return OK;
}

/**
 * Row-wise L2: each row length `cols`, row-major matrix of `rows`.
 * Zero-norm row → left unchanged (sklearn Normalizer behaviour).
 */
export function transformRowL2(
  matrix: usize,
  valid: usize,
  rows: i32,
  cols: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (rows <= 0 || cols <= 0) return ERR_SHAPE;
  for (let r = 0; r < rows; r++) {
    let sum: f64 = 0;
    let any = false;
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      u8Store(outValid, idx, u8Load(valid, idx));
      if (u8Load(valid, idx) == 0) continue;
      const v = f64Load(matrix, idx);
      if (!isFinite(v)) continue;
      any = true;
      sum += v * v;
    }
    const nrm = sqrt(sum);
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      if (u8Load(valid, idx) == 0) {
        f64Store(out, idx, 0);
      } else if (!any || nrm == 0) {
        f64Store(out, idx, f64Load(matrix, idx));
      } else {
        f64Store(out, idx, f64Load(matrix, idx) / nrm);
      }
    }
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

export function transformImputeConstant(
  values: usize,
  valid: usize,
  n: i32,
  fill: f64,
  out: usize,
  outValid: usize,
  indicator: usize, // u8[n]; 1 where originally missing
): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) {
      f64Store(out, i, fill);
      u8Store(outValid, i, 1);
      u8Store(indicator, i, 1);
    } else {
      f64Store(out, i, f64Load(values, i));
      u8Store(outValid, i, 1);
      u8Store(indicator, i, 0);
    }
  }
  return OK;
}

/** Element-wise transforms. kind: 0=log, 1=log1p, 2=log2, 3=sqrt. Domain per P-28. */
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
 * Power transform y = (x + shift)^exponent (P-28 factory exponent 2).
 * Non-integer exponents reject negative bases.
 */
export function transformPower(
  values: usize,
  valid: usize,
  n: i32,
  exponent: f64,
  shift: f64,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0 || !isFinite(exponent)) return ERR_SHAPE;
  const integerExp = floor(exponent) == exponent;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    const x = f64Load(values, i) + shift;
    // Undefined results become missing, as documented (a negative base with a fractional
    // exponent, 0 to a negative power, overflow): one value, not the whole step.
    const y: f64 = isFinite(x) && (integerExp || x >= 0) ? Math.pow(x, exponent) : NaN;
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
 * Average rank for ties (P-28). Ranks are 1-based over finite present values.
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
  // Collect finite indices into scratch as i32 pairs? Use scratch for values+index.
  // Layout: scratch[0..k) f64 values, then i32 indices after aligned region.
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

/** Round half away from zero to `decimals` places (P-29). */
export function transformRoundHalfAway(
  values: usize,
  valid: usize,
  n: i32,
  decimals: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0 || decimals < -308 || decimals > 22) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    u8Store(outValid, i, u8Load(valid, i));
    if (u8Load(valid, i) == 0) {
      f64Store(out, i, 0);
      continue;
    }
    f64Store(out, i, roundHalfAwayExact(f64Load(values, i), decimals));
  }
  return OK;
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
 * x rounded to `d` decimals, halves away from zero, decided EXACTLY on the binary value of x
 * (as decimal.Decimal(x).quantize(…, ROUND_HALF_UP) does):
 * - d ≥ 0: x·10^d = y + e exactly (10^d is exact for d ≤ 22); the fractional part y − trunc(y) is
 *   exact, a multiple of ulp(y), so comparing it with 1/2 is exact except at exactly 1/2, where the
 *   sign of e decides; the result n / 10^d is one correctly rounded division.
 * - d < 0: the remainder x mod 10^|d| is exact (fmod), and decides.
 * Values too large to have digits at that position are returned unchanged.
 */
function roundHalfAwayExact(x: f64, d: i32): f64 {
  if (!isFinite(x) || x == 0) return x;
  if (d >= 0) {
    const F = Math.pow(10, f64(d));
    const y = x * F;
    if (!isFinite(y) || abs(y) >= 4503599627370496.0) return x; // ≥ 2^52: no digit left at that position
    const e = twoProductErr(x, F, y);
    const n0 = trunc(y);
    const t = y - n0; // exact
    const at = abs(t);
    let up = false;
    if (at > 0.5) up = true;
    else if (at == 0.5) up = e == 0 || (e > 0) == (t > 0);
    const nn = up ? n0 + (t > 0 ? 1.0 : -1.0) : n0;
    return nn / F;
  }
  const f = Math.pow(10, f64(-d));
  if (!isFinite(f)) return x > 0 ? 0.0 : -0.0;
  const r = x % f; // exact, sign of x
  const base = x - r;
  const ar = abs(r);
  const half = f / 2;
  if (ar > half || ar == half) return base + (x > 0 ? f : -f);
  return base;
}

/**
 * Forward fill along current order. limit < 0 means unlimited (P-14 factory).
 * Integer/Float only at host boundary.
 */
export function forwardFill(
  values: usize,
  valid: usize,
  n: i32,
  limit: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  let last = NaN;
  let lastValid = false;
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) != 0) {
      last = f64Load(values, i);
      lastValid = true;
      run = 0;
      f64Store(out, i, last);
      u8Store(outValid, i, 1);
    } else if (lastValid && (limit < 0 || run < limit)) {
      run++;
      f64Store(out, i, last);
      u8Store(outValid, i, 1);
    } else {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
    }
  }
  return OK;
}

export function backwardFill(
  values: usize,
  valid: usize,
  n: i32,
  limit: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  let next = NaN;
  let nextValid = false;
  let run = 0;
  for (let i = n - 1; i >= 0; i--) {
    if (u8Load(valid, i) != 0) {
      next = f64Load(values, i);
      nextValid = true;
      run = 0;
      f64Store(out, i, next);
      u8Store(outValid, i, 1);
    } else if (nextValid && (limit < 0 || run < limit)) {
      run++;
      f64Store(out, i, next);
      u8Store(outValid, i, 1);
    } else {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
    }
  }
  return OK;
}

/**
 * Linear interpolation of interior missing runs between finite anchors.
 * Endpoints stay missing (no extrapolation). Order confirmed by host (P-14).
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

/**
 * Row-wise norm scaling (sklearn Normalizer): kind 1 = L1, 2 = L2, 3 = max |x|.
 * Missing cells stay missing and are ignored in the norm; zero norm → unchanged.
 */
export function transformRowNorm(
  matrix: usize,
  valid: usize,
  rows: i32,
  cols: i32,
  kind: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (rows <= 0 || cols <= 0) return ERR_SHAPE;
  if (kind < 1 || kind > 3) return ERR_DOMAIN;
  for (let r = 0; r < rows; r++) {
    // Work in the scale of the row's largest |value| (a power of two: exact), so that neither the
    // squares (L2) nor the sum (L1) overflow or underflow: [1e200, 1e200] → [0.7071…, 0.7071…].
    let mx: f64 = 0;
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      if (u8Load(valid, idx) != 0) mx = max(mx, abs(f64Load(matrix, idx)));
    }
    const sc: f64 = mx > 0 && isFinite(mx) ? Math.pow(2, ceil(Math.log2(mx))) : 1.0;
    let acc: f64 = 0;
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      if (u8Load(valid, idx) == 0) continue;
      const a = abs(f64Load(matrix, idx)) / sc;
      if (kind == 1) acc += a;
      else if (kind == 2) acc += a * a;
      else if (a > acc) acc = a;
    }
    const nrm = kind == 2 ? sqrt(acc) : acc; // in units of sc
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      const ok = u8Load(valid, idx);
      u8Store(outValid, idx, ok);
      const v = f64Load(matrix, idx);
      f64Store(out, idx, ok == 0 ? 0.0 : nrm > 0.0 ? v / sc / nrm : v);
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

/** Binarize (sklearn Binarizer): 1 if x > threshold else 0. Missing stays missing. */
export function transformBinarize(
  values: usize,
  valid: usize,
  n: i32,
  threshold: f64,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    const ok = u8Load(valid, i);
    u8Store(outValid, i, ok);
    f64Store(out, i, ok != 0 && f64Load(values, i) > threshold ? 1.0 : 0.0);
  }
  return OK;
}
