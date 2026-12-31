/**
 * Learned transforms: Yeo-Johnson (λ by maximum likelihood) and binning.
 * λ and the edges are fitted on the rows the host supplies (train-only when predictive).
 */

import { f64Load, f64Store } from "./memory";
import {
  OK,
  ERR_SHAPE,
  ERR_EMPTY,
  ERR_DOMAIN,
} from "./kernels";

/** Initial λ search interval (scipy/sklearn Brent bracket) — not a bound. */
const LAMBDA_LO: f64 = -2.0;
const LAMBDA_HI: f64 = 2.0;
export const BIN_QUANTILE: i32 = 0;
export const BIN_UNIFORM: i32 = 1;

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

/** Population variance of k f64s (ddof=0). Empty → NaN. */
function popVar(ptr: usize, k: i32): f64 {
  if (k < 1) return NaN;
  let sum: f64 = 0;
  for (let i = 0; i < k; i++) sum += f64Load(ptr, i);
  const mu = sum / f64(k);
  let ss: f64 = 0;
  for (let i = 0; i < k; i++) {
    const d = f64Load(ptr, i) - mu;
    ss += d * d;
  }
  return ss / f64(k);
}

// expm1 / log1p forms (as scipy and scikit-learn): x^λ − 1 cancels when x^λ is close to 1, and
// log(x + 1) loses the digits of a small x.
function yeoY(x: f64, lam: f64): f64 {
  if (x >= 0.0) {
    if (lam == 0.0) return Math.log1p(x);
    return Math.expm1(lam * Math.log1p(x)) / lam;
  }
  if (lam == 2.0) return -Math.log1p(-x);
  return -Math.expm1((2.0 - lam) * Math.log1p(-x)) / (2.0 - lam);
}

/** Yeo-Johnson llf (scipy): −(n/2)log Var(y) + (λ−1) Σ sign(x) log(|x|+1). */
function yeoLlf(dense: usize, k: i32, lam: f64, work: usize): f64 {
  let sumLog: f64 = 0;
  for (let i = 0; i < k; i++) {
    const x = f64Load(dense, i);
    const ax1 = abs(x) + 1.0;
    sumLog += (x >= 0.0 ? 1.0 : -1.0) * Math.log(ax1);
    f64Store(work, i, yeoY(x, lam));
  }
  const v = popVar(work, k);
  if (!(v > 0.0) || !isFinite(v)) return -Infinity;
  return (lam - 1.0) * sumLog - 0.5 * f64(k) * Math.log(v);
}

/** Golden-section maximisation of the (concave) llf on [a, b]. */
function goldenMax(
  dense: usize,
  k: i32,
  lo: f64,
  hi: f64,
  work: usize,
): f64 {
  const phi: f64 = (Math.sqrt(5.0) - 1.0) / 2.0; // 1/φ
  let a = lo;
  let b = hi;
  let c = b - phi * (b - a);
  let d = a + phi * (b - a);
  let fc = yeoLlf(dense, k, c, work);
  let fd = yeoLlf(dense, k, d, work);
  for (let it = 0; it < 200; it++) {
    if (abs(b - a) < 1e-12 * (1.0 + abs(a) + abs(b))) break;
    if (fc > fd) {
      b = d;
      d = c;
      fd = fc;
      c = b - phi * (b - a);
      fc = yeoLlf(dense, k, c, work);
    } else {
      a = c;
      c = d;
      fc = fd;
      d = a + phi * (b - a);
      fd = yeoLlf(dense, k, d, work);
    }
  }
  return fc > fd ? c : d;
}

/**
 * MLE λ (scipy yeojohnson_normmax / sklearn _yeo_johnson_optimize use Brent with an
 * initial bracket (-2, 2) that is *not* a bound). The llf is concave in λ, so we
 * maximise on [lo, hi] and, while the optimum sits on an edge, expand that edge
 * until the maximum is interior. Safety bound |λ| ≤ LAMBDA_SAFETY; reaching it
 * returns ERR_DOMAIN rather than a silently clamped λ.
 */
const LAMBDA_SAFETY: f64 = 50.0;

function mleLambda(
  dense: usize,
  k: i32,
  lo: f64,
  hi: f64,
  work: usize,
  outLam: usize,
): i32 {
  if (k < 2) return ERR_EMPTY;
  let a = lo;
  let b = hi;
  for (let expand = 0; expand < 64; expand++) {
    const best = goldenMax(dense, k, a, b, work);
    const width = b - a;
    const edgeTol = 1e-6 * width;
    if (best - a > edgeTol && b - best > edgeTol) {
      f64Store(outLam, 0, best);
      return OK;
    }
    if (best - a <= edgeTol) {
      if (a <= -LAMBDA_SAFETY) return ERR_DOMAIN;
      a = a - width;
      if (a < -LAMBDA_SAFETY) a = -LAMBDA_SAFETY;
    } else {
      if (b >= LAMBDA_SAFETY) return ERR_DOMAIN;
      b = b + width;
      if (b > LAMBDA_SAFETY) b = LAMBDA_SAFETY;
    }
  }
  return ERR_DOMAIN;
}

/** Fit Yeo-Johnson λ by MLE (accepts non-positive). */
export function fitYeoJohnsonLambda(
  values: usize,
  valid: usize,
  n: i32,
  scratch: usize,
  work: usize,
  outLam: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const k = gatherFinite(values, valid, n, scratch);
  if (k < 2) return ERR_EMPTY;
  return mleLambda(scratch, k, LAMBDA_LO, LAMBDA_HI, work, outLam);
}

export function transformYeoJohnson(
  values: usize,
  valid: usize,
  n: i32,
  lam: f64,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0 || !isFinite(lam)) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    const x = f64Load(values, i);
    if (!isFinite(x)) return ERR_DOMAIN;
    f64Store(out, i, yeoY(x, lam));
    u8Store(outValid, i, 1);
  }
  return OK;
}

/**
 * Fit bin edges (sklearn KBinsDiscretizer). strategy: 0=quantile (type-7
 * percentiles), 1=uniform. Writes up to nBins+1 edges and the number of
 * edges actually kept into outNEdges[0] (i32):
 * - constant column → 2 edges [−∞, +∞] (one bin), as sklearn;
 * - edges closer than 1e-8 to the previous kept edge are dropped (sklearn
 *   removes bins whose width is too small), so tied quantiles never create
 *   empty bins. scratch ≥ n.
 */
export function fitBinEdges(
  values: usize,
  valid: usize,
  n: i32,
  nBins: i32,
  strategy: i32,
  scratch: usize,
  outEdges: usize,
  outNEdges: usize,
): i32 {
  if (n < 0 || nBins < 1) return ERR_SHAPE;
  if (strategy != BIN_QUANTILE && strategy != BIN_UNIFORM) return ERR_DOMAIN;
  const k = gatherFinite(values, valid, n, scratch);
  if (k < 1) return ERR_EMPTY;
  sortAsc(scratch, k);
  const lo = f64Load(scratch, 0);
  const hi = f64Load(scratch, k - 1);
  if (hi == lo) {
    f64Store(outEdges, 0, -Infinity);
    f64Store(outEdges, 1, Infinity);
    store<i32>(outNEdges, 2);
    return OK;
  }
  if (strategy == BIN_UNIFORM) {
    // numpy.linspace, as scikit-learn: lo + e·((hi − lo) / n), the last edge exactly hi.
    const step = (hi - lo) / f64(nBins);
    for (let e = 0; e < nBins; e++) f64Store(outEdges, e, lo + f64(e) * step);
    f64Store(outEdges, nBins, hi);
  } else {
    // Type-7 quantiles at the exact levels e / n: position h = (k − 1)·e / n in integer arithmetic, so a
    // level that falls on a data point gives that point exactly (a rounded level would interpolate by
    // ~1e-17 and break ties).
    for (let e = 0; e <= nBins; e++) {
      const num = i64(k - 1) * i64(e);
      const j = i32(num / i64(nBins));
      const fr = f64(num % i64(nBins)) / f64(nBins);
      const a = f64Load(scratch, j);
      const b = j + 1 < k ? f64Load(scratch, j + 1) : a;
      f64Store(outEdges, e, fr == 0 ? a : a + fr * (b - a));
    }
  }
  // Drop repeated edges (tied quantiles): fewer bins, reported. Exact equality: an absolute width
  // threshold (scikit-learn's 1e-8) would merge every bin of data measured on a 1e-9 scale.
  let kept = 1;
  for (let e = 1; e <= nBins; e++) {
    const v = f64Load(outEdges, e);
    if (v > f64Load(outEdges, kept - 1)) {
      f64Store(outEdges, kept, v);
      kept++;
    }
  }
  if (kept < 2) {
    f64Store(outEdges, 0, -Infinity);
    f64Store(outEdges, 1, Infinity);
    kept = 2;
  }
  store<i32>(outNEdges, kept);
  return OK;
}

/**
 * Assign bins 0…nBins−1 from edges (length nBins+1), as sklearn
 * KBinsDiscretizer.transform: digitize(x + eps, edges[1:]) clipped to
 * [0, nBins−1], with eps = 1e-8 + 1e-5·|x| (sklearn _ATOL/_RTOL), so a value
 * on (or within tolerance below) an inner edge goes to the upper bin.
 * Missing / non-finite stays missing.
 */
export function transformBin(
  values: usize,
  valid: usize,
  n: i32,
  edges: usize,
  nBins: i32,
  outBins: usize,
  outValid: usize,
): i32 {
  if (n < 0 || nBins < 1) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) {
      f64Store(outBins, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    const x = f64Load(values, i);
    if (!isFinite(x)) {
      f64Store(outBins, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    // numpy.searchsorted(inner edges, x, side="right"), as scikit-learn ≥ 1.3: exact comparison (a
    // nudge such as x + 1e-8 + 1e-5·|x| moves values up to 0.001 % below an edge into the next bin).
    const xe = x;
    let b = 0;
    for (let e = 1; e <= nBins; e++) {
      if (f64Load(edges, e) <= xe) b = e;
      else break;
    }
    if (b > nBins - 1) b = nBins - 1;
    f64Store(outBins, i, f64(b));
    u8Store(outValid, i, 1);
  }
  return OK;
}
