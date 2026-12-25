/**
 * Learned transforms (P-28): Box-Cox / Yeo-Johnson MLE, quantile transform, binning.
 * Fit λ / quantile references / edges on the rows the host supplies (train-only when predictive).
 */

import { f64Load, f64Store } from "./memory";
import {
  OK,
  ERR_SHAPE,
  ERR_EMPTY,
  ERR_DOMAIN,
  quantileType7,
} from "./kernels";
import { invNormCdf } from "./special";

/** Initial λ search interval (scipy/sklearn Brent bracket) — not a bound. */
export const FACTORY_BOXCOX_LO: f64 = -2.0;
export const FACTORY_BOXCOX_HI: f64 = 2.0;
export const FACTORY_N_QUANTILES: i32 = 1000;
export const FACTORY_N_BINS: i32 = 5;
export const BIN_QUANTILE: i32 = 0;
export const BIN_UNIFORM: i32 = 1;
export const BIN_EXPLICIT: i32 = 2;
export const QT_UNIFORM: i32 = 0;
export const QT_NORMAL: i32 = 1;

@inline
function u8Load(ptr: usize, index: i32): u8 {
  return load<u8>(ptr + usize(index));
}

@inline
function u8Store(ptr: usize, index: i32, value: u8): void {
  store<u8>(ptr + usize(index), value);
}

function gatherPositive(
  values: usize,
  valid: usize,
  n: i32,
  dense: usize,
): i32 {
  let k = 0;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) continue;
    const v = f64Load(values, i);
    if (!isFinite(v) || v <= 0.0) continue;
    f64Store(dense, k, v);
    k++;
  }
  return k;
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
function boxcoxY(x: f64, lam: f64): f64 {
  if (lam == 0.0) return Math.log(x);
  return Math.expm1(lam * Math.log(x)) / lam;
}

/**
 * Box-Cox log-likelihood (scipy.stats.boxcox_llf): 
 * (λ−1)Σlog x − (n/2) log Var_pop(y(λ)).
 * dense: positive finite training values; work: scratch length ≥ k.
 */
function boxcoxLlf(dense: usize, k: i32, lam: f64, work: usize): f64 {
  let sumLog: f64 = 0;
  for (let i = 0; i < k; i++) {
    const x = f64Load(dense, i);
    sumLog += Math.log(x);
    f64Store(work, i, boxcoxY(x, lam));
  }
  const v = popVar(work, k);
  if (!(v > 0.0) || !isFinite(v)) return -Infinity;
  return (lam - 1.0) * sumLog - 0.5 * f64(k) * Math.log(v);
}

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

/** Log-likelihood at λ for Box-Cox (kind=0) or Yeo-Johnson (kind=1). */
@inline
function llfAt(dense: usize, k: i32, kind: i32, lam: f64, work: usize): f64 {
  return kind == 0 ? boxcoxLlf(dense, k, lam, work) : yeoLlf(dense, k, lam, work);
}

/** Golden-section maximisation of the (concave) llf on [a, b]. */
function goldenMax(
  dense: usize,
  k: i32,
  kind: i32,
  lo: f64,
  hi: f64,
  work: usize,
): f64 {
  const phi: f64 = (Math.sqrt(5.0) - 1.0) / 2.0; // 1/φ
  let a = lo;
  let b = hi;
  let c = b - phi * (b - a);
  let d = a + phi * (b - a);
  let fc = llfAt(dense, k, kind, c, work);
  let fd = llfAt(dense, k, kind, d, work);
  for (let it = 0; it < 200; it++) {
    if (abs(b - a) < 1e-12 * (1.0 + abs(a) + abs(b))) break;
    if (fc > fd) {
      b = d;
      d = c;
      fd = fc;
      c = b - phi * (b - a);
      fc = llfAt(dense, k, kind, c, work);
    } else {
      a = c;
      c = d;
      fc = fd;
      d = a + phi * (b - a);
      fd = llfAt(dense, k, kind, d, work);
    }
  }
  return fc > fd ? c : d;
}

/**
 * MLE λ (scipy boxcox_normmax / sklearn _yeo_johnson_optimize use Brent with an
 * initial bracket (-2, 2) that is *not* a bound). The llf is concave in λ, so we
 * maximise on [lo, hi] and, while the optimum sits on an edge, expand that edge
 * until the maximum is interior. Safety bound |λ| ≤ LAMBDA_SAFETY; reaching it
 * returns ERR_DOMAIN rather than a silently clamped λ.
 */
const LAMBDA_SAFETY: f64 = 50.0;

function mleLambda(
  dense: usize,
  k: i32,
  kind: i32,
  lo: f64,
  hi: f64,
  work: usize,
  outLam: usize,
): i32 {
  if (k < 2) return ERR_EMPTY;
  let a = lo;
  let b = hi;
  for (let expand = 0; expand < 64; expand++) {
    const best = goldenMax(dense, k, kind, a, b, work);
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

/**
 * Fit Box-Cox λ by MLE on positive training values (P-28).
 * scratch ≥ n; work ≥ n; outLam single f64.
 */
export function fitBoxCoxLambda(
  values: usize,
  valid: usize,
  n: i32,
  scratch: usize,
  work: usize,
  outLam: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const k = gatherPositive(values, valid, n, scratch);
  if (k < 2) return ERR_EMPTY;
  // Reject non-positive present values (domain)
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) continue;
    const v = f64Load(values, i);
    if (!isFinite(v) || v <= 0.0) return ERR_DOMAIN;
  }
  return mleLambda(
    scratch,
    k,
    0,
    FACTORY_BOXCOX_LO,
    FACTORY_BOXCOX_HI,
    work,
    outLam,
  );
}

/** Apply Box-Cox with fixed λ. Non-positive → ERR_DOMAIN. Missing stays missing. */
export function transformBoxCox(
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
    if (!isFinite(x) || x <= 0.0) return ERR_DOMAIN;
    f64Store(out, i, boxcoxY(x, lam));
    u8Store(outValid, i, 1);
  }
  return OK;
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
  return mleLambda(
    scratch,
    k,
    1,
    FACTORY_BOXCOX_LO,
    FACTORY_BOXCOX_HI,
    work,
    outLam,
  );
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
 * Fit quantile references: type-7 quantiles at linspace(0,1,nQuantiles).
 * Writes nQuantiles values to outQuantiles (sorted ascending).
 * Factory nQuantiles=1000 (P-28).
 */
export function fitQuantileTransform(
  values: usize,
  valid: usize,
  n: i32,
  nQuantiles: i32,
  scratch: usize,
  outQuantiles: usize,
): i32 {
  if (n < 0 || nQuantiles < 2) return ERR_SHAPE;
  const k = gatherFinite(values, valid, n, scratch);
  if (k < 1) return ERR_EMPTY;
  sortAsc(scratch, k);
  const nq = nQuantiles < k ? nQuantiles : k;
  // If fewer unique points than requested, still evaluate nQuantiles on sorted sample
  // Type-7 quantiles at the levels i / (nq − 1), with the position h = (k − 1)·i / (nq − 1) in integer
  // arithmetic: a level that falls on a data point gives that point exactly, so tied values keep their
  // whole run of equal quantiles (a rounded level interpolates by ~1e-17, which shifts the mid-rank of
  // tied values by half a step).
  for (let i = 0; i < nQuantiles; i++) {
    const num = i64(k - 1) * i64(i);
    const den = i64(nQuantiles - 1);
    const j = i32(num / den);
    const fr = f64(num % den) / f64(den);
    const a = f64Load(scratch, j);
    const b = j + 1 < k ? f64Load(scratch, j + 1) : a;
    f64Store(outQuantiles + usize(i) * 8, 0, fr == 0 ? a : a + fr * (b - a));
  }
  // silence unused if nq compacted — keep full nQuantiles grid
  if (nq < 0) return ERR_SHAPE;
  return OK;
}

/** sklearn BOUNDS_THRESHOLD for the normal output of QuantileTransformer. */
const QT_BOUNDS: f64 = 1e-7;

/**
 * np.interp(x, q, p) with p_i = i/(nq−1): last index with q_i ≤ x, linear in
 * between (for ties np.interp uses the right-most matching q).
 */
function interpForward(q: usize, nq: i32, x: f64): f64 {
  let lo = 0;
  let hi = nq - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >>> 1;
    if (f64Load(q, mid) <= x) lo = mid;
    else hi = mid;
  }
  const qa = f64Load(q, lo);
  const qb = f64Load(q, hi);
  const pa = f64(lo) / f64(nq - 1);
  const pb = f64(hi) / f64(nq - 1);
  if (qb == qa) return pa;
  return pa + ((x - qa) / (qb - qa)) * (pb - pa);
}

/** −np.interp(−x, −q[::-1], −p[::-1]): the same interpolation from the top. */
function interpBackward(q: usize, nq: i32, x: f64): f64 {
  // Work on reversed, negated arrays: r_j = −q_{nq−1−j} ascending, pr_j = −p_{nq−1−j}.
  const nx = -x;
  let lo = 0;
  let hi = nq - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >>> 1;
    if (-f64Load(q, nq - 1 - mid) <= nx) lo = mid;
    else hi = mid;
  }
  const ra = -f64Load(q, nq - 1 - lo);
  const rb = -f64Load(q, nq - 1 - hi);
  const pa = -f64(nq - 1 - lo) / f64(nq - 1);
  const pb = -f64(nq - 1 - hi) / f64(nq - 1);
  let v: f64;
  if (rb == ra) v = pa;
  else v = pa + ((nx - ra) / (rb - ra)) * (pb - pa);
  return -v;
}

/**
 * Map values through fitted quantiles → uniform [0,1], optionally normal via Φ⁻¹.
 * outputKind: 0=uniform, 1=normal. Extrapolation clamps to [0,1] then maps.
 */
export function transformQuantile(
  values: usize,
  valid: usize,
  n: i32,
  quantiles: usize,
  nQuantiles: i32,
  outputKind: i32,
  out: usize,
  outValid: usize,
): i32 {
  if (n < 0 || nQuantiles < 2) return ERR_SHAPE;
  if (outputKind != QT_UNIFORM && outputKind != QT_NORMAL) return ERR_DOMAIN;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    const x = f64Load(values, i);
    if (!isFinite(x)) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    // sklearn QuantileTransformer._transform_col: average of the forward
    // interpolation and the backward interpolation (on the reversed arrays),
    // which gives tied quantile values the mid-rank instead of the last one.
    const q0 = f64Load(quantiles, 0);
    const qLast = f64Load(quantiles, nQuantiles - 1);
    let u: f64;
    if (x <= q0) {
      u = 0.0;
    } else if (x >= qLast) {
      u = 1.0;
    } else {
      const fwd = interpForward(quantiles, nQuantiles, x);
      const bwd = interpBackward(quantiles, nQuantiles, x);
      u = 0.5 * (fwd + bwd);
    }
    if (u < 0.0) u = 0.0;
    if (u > 1.0) u = 1.0;
    if (outputKind == QT_NORMAL) {
      // sklearn clips to [1e-7, 1 − 1e-7] before Φ⁻¹ so that values at or
      // beyond the fitted extremes map to ±5.2 instead of ±∞.
      let uc = u;
      if (uc < QT_BOUNDS) uc = QT_BOUNDS;
      if (uc > 1.0 - QT_BOUNDS) uc = 1.0 - QT_BOUNDS;
      f64Store(out, i, invNormCdf(uc));
    } else {
      f64Store(out, i, u);
    }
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
    // numpy.searchsorted(inner edges, x, side="right"), as scikit-learn ≥ 1.3: exact comparison (the
    // former nudge x + 1e-8 + 1e-5·|x| moved values up to 0.001 % below an edge into the next bin).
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
