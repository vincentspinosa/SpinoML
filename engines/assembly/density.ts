/**
 * Density estimation for charts (Audit 04, 1.16): bandwidth rules, Gaussian
 * KDE and uniform-width histogram binning. Previously computed in JS.
 *
 * Bandwidth rules (normal-reference, h = A · n^(−1/5)):
 *   rule 0 Scott      A = 1.06 · σ               (σ = sample std, ddof=1)
 *   rule 1 Silverman  A = 0.9 · min(σ, IQR/1.34)  (IQR from type-7 quartiles;
 *                     if IQR = 0, A = 0.9 · σ)
 * A degenerate sample (n < 2 or zero spread) gives h = 1.
 */

import { f64Load, f64Store, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, quantileType7 } from "./kernels";
import { heapSortF64 } from "./metrics";

export const BW_SCOTT: i32 = 0;
export const BW_SILVERMAN: i32 = 1;

/** scratch: n + 1 f64 (sorted copy + quantile output). Writes h to outH. */
export function densityBandwidth(
  values: usize,
  n: i32,
  rule: i32,
  scratch: usize,
  outH: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  if (rule != BW_SCOTT && rule != BW_SILVERMAN) return ERR_DOMAIN;
  if (n < 2) {
    f64Store(outH, 0, 1.0);
    return OK;
  }
  let mean: f64 = 0;
  for (let i = 0; i < n; i++) mean += f64Load(values, i);
  mean /= f64(n);
  let ss: f64 = 0;
  for (let i = 0; i < n; i++) {
    const d = f64Load(values, i) - mean;
    ss += d * d;
  }
  const sd = Math.sqrt(ss / f64(n - 1));
  let a: f64;
  if (rule == BW_SCOTT) {
    a = 1.06 * sd;
  } else {
    for (let i = 0; i < n; i++) f64Store(scratch, i, f64Load(values, i));
    heapSortF64(scratch, n);
    const q = scratch + usize(n) * 8;
    quantileType7(scratch, n, 0.25, q);
    const q1 = f64Load(q, 0);
    quantileType7(scratch, n, 0.75, q);
    const iqr = f64Load(q, 0) - q1;
    const r = iqr / 1.34;
    a = 0.9 * (iqr > 0 && r < sd ? r : sd);
  }
  const h = a * Math.pow(f64(n), -0.2);
  f64Store(outH, 0, h > 0 && isFinite(h) ? h : 1.0);
  return OK;
}

/** out[j] = (1 / (n h √(2π))) Σ_i exp(−½ ((grid[j] − x_i)/h)²). */
export function densityGaussianKde(
  values: usize,
  n: i32,
  grid: usize,
  g: i32,
  h: f64,
  out: usize,
): i32 {
  if (n < 0 || g < 0) return ERR_SHAPE;
  if (!(h > 0) || !isFinite(h)) return ERR_DOMAIN;
  const inv = n > 0 ? 1.0 / (f64(n) * h * Math.sqrt(2.0 * Math.PI)) : 0.0;
  for (let j = 0; j < g; j++) {
    const x = f64Load(grid, j);
    let s: f64 = 0;
    for (let i = 0; i < n; i++) {
      const u = (x - f64Load(values, i)) / h;
      s += Math.exp(-0.5 * u * u);
    }
    f64Store(out, j, s * inv);
  }
  return OK;
}

/**
 * numpy.histogram(values, bins=nBins) semantics: nBins equal-width bins over
 * [min, max]; every bin half-open [e_i, e_{i+1}) except the last, closed.
 * A constant sample uses the range [v − 0.5, v + 0.5] (numpy). Non-finite
 * values must be filtered by the host. outEdges: nBins + 1; outCounts: nBins (i32).
 */
export function densityHistogram(
  values: usize,
  n: i32,
  nBins: i32,
  outEdges: usize,
  outCounts: usize,
): i32 {
  if (n < 0 || nBins < 1) return ERR_SHAPE;
  let lo: f64 = Infinity;
  let hi: f64 = -Infinity;
  for (let i = 0; i < n; i++) {
    const v = f64Load(values, i);
    if (!isFinite(v)) return ERR_DOMAIN;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (n == 0) {
    lo = 0.0;
    hi = 1.0;
  } else if (lo == hi) {
    lo -= 0.5;
    hi += 0.5;
  }
  const step = (hi - lo) / f64(nBins);
  for (let e = 0; e <= nBins; e++) f64Store(outEdges, e, lo + f64(e) * step);
  f64Store(outEdges, nBins, hi);
  for (let b = 0; b < nBins; b++) i32Store(outCounts, b, 0);
  const norm = f64(nBins) / (hi - lo);
  for (let i = 0; i < n; i++) {
    const v = f64Load(values, i);
    let b = i32(Math.floor((v - lo) * norm));
    if (b >= nBins) b = nBins - 1;
    if (b < 0) b = 0;
    // Correct rounding against the stored edges (numpy does the same).
    if (v < f64Load(outEdges, b) && b > 0) b--;
    else if (b + 1 < nBins && v >= f64Load(outEdges, b + 1)) b++;
    const p = outCounts + usize(b) * 4;
    store<i32>(p, load<i32>(p) + 1);
  }
  return OK;
}
