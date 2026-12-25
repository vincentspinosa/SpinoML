/**
 * Chart computations (engines plan 8.3): LOWESS (statsmodels.nonparametric.lowess), OLS trend
 * line, mean ± t confidence interval, 2-D histogram and 2-D Gaussian KDE grids.
 */
import { f64Load, f64Store, i32Load } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";
import { ERR_UNDEFINED, heapSortF64 } from "./metrics";
import { statTPpf } from "./stats";

/**
 * LOWESS on x sorted ascending (statsmodels _lowess, delta = 0): k = ⌊frac·n⌋ nearest points
 * (window slid so x_i is central), tricube weights, local linear fit; `it` robustifying
 * iterations with bisquare weights of residuals / (6·median |residual|).
 * scratch: 4n f64 (weights, robustness weights, |residuals|, sort copy).
 */
export function chartLowess(x: usize, y: usize, n: i32, frac: f64, it: i32, scratch: usize, out: usize): i32 {
  if (n < 2) return ERR_SHAPE;
  if (!(frac > 0 && frac <= 1) || it < 0) return ERR_DOMAIN;
  for (let i = 1; i < n; i++) if (!(f64Load(x, i) >= f64Load(x, i - 1))) return ERR_DOMAIN;
  let k = i32(Math.floor(frac * f64(n) + 1e-10));
  if (k < 2) k = 2;
  if (k > n) k = n;
  const w = scratch;
  const rw = scratch + usize(n) * 8;
  const res = rw + usize(n) * 8;
  const srt = res + usize(n) * 8;
  for (let i = 0; i < n; i++) f64Store(rw, i, 1.0);
  for (let rob = 0; rob <= it; rob++) {
    let left = 0;
    let right = k;
    let i = 0;
    let lastFit = -1;
    while (true) {
      // update_neighborhood
      while (right < n) {
        const xi = f64Load(x, i);
        if (xi > (f64Load(x, left) + f64Load(x, right)) / 2.0) {
          left++;
          right++;
        } else break;
      }
      const xi = f64Load(x, i);
      const d1 = xi - f64Load(x, left);
      const d2 = f64Load(x, right - 1) - xi;
      const radius = d1 > d2 ? d1 : d2;
      // weights
      let sw: f64 = 0;
      let nz = 0;
      for (let j = left; j < right; j++) {
        let d = radius > 0 ? abs(f64Load(x, j) - xi) / radius : 0.0;
        let t = 1.0 - d * d * d;
        if (t < 0) t = 0;
        let wj = t * t * t;
        if (rob > 0) wj *= f64Load(rw, j);
        f64Store(w, j, wj);
        sw += wj;
        if (wj != 0) nz++;
      }
      if (sw <= 0 || nz == 1) {
        f64Store(out, i, f64Load(y, i));
      } else {
        let mx: f64 = 0;
        for (let j = left; j < right; j++) {
          const wj = f64Load(w, j) / sw;
          f64Store(w, j, wj);
          mx += wj * f64Load(x, j);
        }
        let sx: f64 = 0;
        for (let j = left; j < right; j++) {
          const dx = f64Load(x, j) - mx;
          sx += f64Load(w, j) * dx * dx;
        }
        let fit: f64 = 0;
        for (let j = left; j < right; j++) {
          let p = f64Load(w, j);
          if (sx > 0) p *= 1.0 + ((xi - mx) * (f64Load(x, j) - mx)) / sx;
          fit += p * f64Load(y, j);
        }
        f64Store(out, i, fit);
      }
      // update_indices with delta = 0: tied x share the fit
      lastFit = i;
      let q = lastFit + 1;
      while (q < n && f64Load(x, q) == xi) {
        f64Store(out, q, f64Load(out, i));
        lastFit = q;
        q++;
      }
      i = lastFit + 1;
      if (lastFit >= n - 1) break;
    }
    if (rob < it) {
      for (let j = 0; j < n; j++) {
        const r = abs(f64Load(y, j) - f64Load(out, j));
        f64Store(res, j, r);
        f64Store(srt, j, r);
      }
      heapSortF64(srt, n);
      const med = (n & 1) == 1 ? f64Load(srt, n >> 1) : 0.5 * (f64Load(srt, (n >> 1) - 1) + f64Load(srt, n >> 1));
      for (let j = 0; j < n; j++) {
        let r = f64Load(res, j);
        if (med == 0) r = r > 0 ? 1.0 : 0.0;
        else r = r / (6.0 * med);
        if (r >= 1.0) r = 1.0;
        const b = 1.0 - r * r;
        f64Store(rw, j, b * b);
      }
    }
  }
  return OK;
}

/** Least-squares line y = a + b·x. out: [intercept, slope]. */
export function chartOlsLine(x: usize, y: usize, n: i32, out: usize): i32 {
  if (n < 2) return ERR_SHAPE;
  let mx: f64 = 0;
  let my: f64 = 0;
  for (let i = 0; i < n; i++) {
    mx += f64Load(x, i);
    my += f64Load(y, i);
  }
  mx /= f64(n);
  my /= f64(n);
  let sxx: f64 = 0;
  let sxy: f64 = 0;
  for (let i = 0; i < n; i++) {
    const dx = f64Load(x, i) - mx;
    sxx += dx * dx;
    sxy += dx * (f64Load(y, i) - my);
  }
  if (sxx == 0) return ERR_UNDEFINED;
  const b = sxy / sxx;
  f64Store(out, 0, my - b * mx);
  f64Store(out, 1, b);
  return OK;
}

/** Mean with a two-sided t confidence interval. out: [mean, standard error, low, high]. */
export function chartMeanCi(v: usize, n: i32, level: f64, out: usize): i32 {
  if (n < 2) return ERR_SHAPE;
  if (!(level > 0 && level < 1)) return ERR_DOMAIN;
  let m: f64 = 0;
  for (let i = 0; i < n; i++) m += f64Load(v, i);
  m /= f64(n);
  let s: f64 = 0;
  for (let i = 0; i < n; i++) {
    const d = f64Load(v, i) - m;
    s += d * d;
  }
  const se = Math.sqrt(s / f64(n - 1) / f64(n));
  const t = statTPpf(0.5 + level / 2.0, f64(n - 1));
  f64Store(out, 0, m);
  f64Store(out, 1, se);
  f64Store(out, 2, m - t * se);
  f64Store(out, 3, m + t * se);
  return OK;
}

/**
 * Bin of v among nb equal bins on [lo, hi], numpy.histogram2d's way: edges lo + k·(hi − lo)/nb (numpy.linspace),
 * a value on an edge goes to the bin on its right, the last bin is closed. The floor estimate is corrected
 * against those edges (a value on an edge could round into the bin on its left).
 */
function binOf(v: f64, lo: f64, hi: f64, nb: i32): i32 {
  const step = (hi - lo) / f64(nb);
  let b = i32(Math.floor((v - lo) / step));
  if (b >= nb) b = nb - 1;
  if (b < 0) b = 0;
  const left = lo + f64(b) * step;
  const right = b + 1 == nb ? hi : lo + f64(b + 1) * step;
  if (v < left && b > 0) b--;
  else if (b + 1 < nb && v >= right) b++;
  return b;
}

/** 2-D histogram on [x0, x1] × [y0, y1] (right edges inclusive in the last bin). out: ny × nx counts. */
export function chartHist2d(x: usize, y: usize, n: i32, nx: i32, ny: i32, x0: f64, x1: f64, y0: f64, y1: f64, out: usize): i32 {
  if (nx < 1 || ny < 1 || !(x1 > x0) || !(y1 > y0)) return ERR_DOMAIN;
  for (let t = 0; t < nx * ny; t++) f64Store(out, t, 0.0);
  for (let i = 0; i < n; i++) {
    const a = f64Load(x, i);
    const b = f64Load(y, i);
    if (!(a >= x0 && a <= x1 && b >= y0 && b <= y1)) continue;
    const ix = binOf(a, x0, x1, nx);
    const iy = binOf(b, y0, y1, ny);
    f64Store(out, iy * nx + ix, f64Load(out, iy * nx + ix) + 1.0);
  }
  return OK;
}

/** Product-Gaussian 2-D KDE on a grid (bandwidths hx, hy). out: ngy × ngx densities. */
export function chartKde2d(x: usize, y: usize, n: i32, gx: usize, ngx: i32, gy: usize, ngy: i32, hx: f64, hy: f64, out: usize): i32 {
  if (n < 1 || !(hx > 0) || !(hy > 0)) return ERR_DOMAIN;
  const c = 1.0 / (2.0 * Math.PI * hx * hy * f64(n));
  for (let a = 0; a < ngy; a++) {
    const yy = f64Load(gy, a);
    for (let b = 0; b < ngx; b++) {
      const xx = f64Load(gx, b);
      let s: f64 = 0;
      for (let i = 0; i < n; i++) {
        const u = (xx - f64Load(x, i)) / hx;
        const v = (yy - f64Load(y, i)) / hy;
        s += Math.exp(-0.5 * (u * u + v * v));
      }
      f64Store(out, a * ngx + b, s * c);
    }
  }
  return OK;
}

/** Linear map of each value to [0, 1] given lo / hi (parallel coordinates). */
export function chartNormalise(v: usize, n: i32, lo: f64, hi: f64, out: usize): i32 {
  const d = hi - lo;
  for (let i = 0; i < n; i++) f64Store(out, i, d > 0 ? (f64Load(v, i) - lo) / d : 0.5);
  return OK;
}

// keep i32Load referenced for future index inputs
export function chartTakeF64(src: usize, idx: usize, m: i32, out: usize): i32 {
  for (let i = 0; i < m; i++) f64Store(out, i, f64Load(src, i32Load(idx, i)));
  return OK;
}
