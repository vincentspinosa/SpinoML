/**
 * Training-data profile for extrapolation flags on new data (engines plan 7.4): per-feature
 * min / max, mean, Cholesky factor of the covariance (ddof 1, with a small ridge when singular)
 * and squared Mahalanobis distances.
 */
import { f64Load, f64Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";

function cholesky(A: usize, p: i32, L: usize): bool {
  for (let i = 0; i < p * p; i++) f64Store(L, i, 0.0);
  for (let j = 0; j < p; j++) {
    let s = f64Load(A, j * p + j);
    for (let k = 0; k < j; k++) s -= f64Load(L, j * p + k) * f64Load(L, j * p + k);
    // A pivot that is rounding noise relative to the column's variance means a numerically singular covariance
    // (redundant features): fail, so that the caller adds its ridge instead of dividing by noise.
    if (!(s > 1e-12 * f64Load(A, j * p + j))) return false;
    const d = Math.sqrt(s);
    f64Store(L, j * p + j, d);
    for (let i = j + 1; i < p; i++) {
      let t = f64Load(A, i * p + j);
      for (let k = 0; k < j; k++) t -= f64Load(L, i * p + k) * f64Load(L, j * p + k);
      f64Store(L, i * p + j, t / d);
    }
  }
  return true;
}

function mahal2(x: usize, mean: usize, L: usize, p: i32, z: usize): f64 {
  let s: f64 = 0;
  for (let i = 0; i < p; i++) {
    let t = f64Load(x, i) - f64Load(mean, i);
    for (let k = 0; k < i; k++) t -= f64Load(L, i * p + k) * f64Load(z, k);
    const zi = t / f64Load(L, i * p + i);
    f64Store(z, i, zi);
    s += zi * zi;
  }
  return s;
}

/**
 * X n × p (n ≥ 2). outMin/outMax/outMean: p; outL: p × p; outD2: n; scratch: p × p + p.
 * outRidge[0]: ridge added to the covariance diagonal (0 when not needed).
 */
export function profileFit(X: usize, n: i32, p: i32, outMin: usize, outMax: usize, outMean: usize, outL: usize, outD2: usize, scratch: usize, outRidge: usize): i32 {
  if (n < 2 || p < 1) return ERR_SHAPE;
  for (let j = 0; j < p; j++) {
    let mn = Infinity;
    let mx = -Infinity;
    let s: f64 = 0;
    for (let i = 0; i < n; i++) {
      const v = f64Load(X, i * p + j);
      if (!isFinite(v)) return ERR_DOMAIN;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      s += v;
    }
    f64Store(outMin, j, mn);
    f64Store(outMax, j, mx);
    f64Store(outMean, j, s / f64(n));
  }
  const C = scratch;
  let trace: f64 = 0;
  for (let a = 0; a < p; a++) {
    for (let b = 0; b <= a; b++) {
      let s: f64 = 0;
      const ma = f64Load(outMean, a);
      const mb = f64Load(outMean, b);
      for (let i = 0; i < n; i++) s += (f64Load(X, i * p + a) - ma) * (f64Load(X, i * p + b) - mb);
      const c = s / f64(n - 1);
      f64Store(C, a * p + b, c);
      f64Store(C, b * p + a, c);
    }
    trace += f64Load(C, a * p + a);
  }
  let ridge: f64 = 0;
  let base = trace > 0 ? (1e-10 * trace) / f64(p) : 1e-10;
  let ok = cholesky(C, p, outL);
  for (let t = 0; t < 12 && !ok; t++) {
    const add = base - ridge;
    for (let a = 0; a < p; a++) f64Store(C, a * p + a, f64Load(C, a * p + a) + add);
    ridge = base;
    base *= 10.0;
    ok = cholesky(C, p, outL);
  }
  if (!ok) return ERR_DOMAIN;
  f64Store(outRidge, 0, ridge);
  const z = scratch + usize(p * p) * 8;
  for (let i = 0; i < n; i++) f64Store(outD2, i, mahal2(X + usize(i * p) * 8, outMean, outL, p, z));
  return OK;
}

/** Squared Mahalanobis distance of each row of X (m × p). scratch: p. */
export function profileMahalanobis(X: usize, m: i32, p: i32, mean: usize, L: usize, scratch: usize, out: usize): i32 {
  if (m < 0 || p < 1) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < p; j++) if (!isFinite(f64Load(X, i * p + j))) return ERR_DOMAIN;
    f64Store(out, i, mahal2(X + usize(i * p) * 8, mean, L, p, scratch));
  }
  return OK;
}

/** Percent of the (ascending) reference values ≤ each value (empirical percentile, 0–100). */
export function profilePercentile(sortedRef: usize, r: i32, values: usize, m: i32, out: usize): i32 {
  if (r < 1) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    const v = f64Load(values, i);
    let lo = 0;
    let hi = r; // count of ref ≤ v
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (f64Load(sortedRef, mid) <= v) lo = mid + 1;
      else hi = mid;
    }
    f64Store(out, i, (100.0 * f64(lo)) / f64(r));
  }
  return OK;
}
