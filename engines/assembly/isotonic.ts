/**
 * Isotonic regression (increasing), = sklearn IsotonicRegression(out_of_bounds="clip"):
 * sort by (x, y), merge x values closer than 1e-15 (weighted mean of y, summed weights;
 * sklearn _make_unique), weighted pool-adjacent-violators (sklearn
 * _inplace_contiguous_isotonic_regression), keep the ends of flat runs; prediction is
 * np.interp on the thresholds after clipping x to [x_min, x_max].
 */
import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";

@inline
function lessXY(x: usize, y: usize, a: i32, b: i32): bool {
  const xa = f64Load(x, a);
  const xb = f64Load(x, b);
  if (xa < xb) return true;
  if (xa > xb) return false;
  return f64Load(y, a) < f64Load(y, b);
}

/** Stable bottom-up merge sort of indices 0..n−1 by (x, y); result in idx, tmp scratch n. */
function sortByXY(x: usize, y: usize, n: i32, idx: usize, tmp: usize): void {
  for (let i = 0; i < n; i++) i32Store(idx, i, i);
  let src = idx;
  let dst = tmp;
  for (let width = 1; width < n; width *= 2) {
    for (let lo = 0; lo < n; lo += 2 * width) {
      const mid = min(lo + width, n);
      const hi = min(lo + 2 * width, n);
      let a = lo;
      let b = mid;
      let k = lo;
      while (a < mid && b < hi) {
        const ia = i32Load(src, a);
        const ib = i32Load(src, b);
        if (lessXY(x, y, ib, ia)) {
          i32Store(dst, k++, ib);
          b++;
        } else {
          i32Store(dst, k++, ia);
          a++;
        }
      }
      while (a < mid) i32Store(dst, k++, i32Load(src, a++));
      while (b < hi) i32Store(dst, k++, i32Load(src, b++));
    }
    const t = src;
    src = dst;
    dst = t;
  }
  if (src != idx) for (let i = 0; i < n; i++) i32Store(idx, i, i32Load(src, i));
}

/**
 * x, y, w (w = 0 pointer ⇒ unit weights), n ≥ 1.
 * scratch: 3n i32 (idx, tmp, target). outX/outY/outW: ≥ n f64. outM[0] = threshold count.
 */
export function isotonicFit(
  x: usize,
  y: usize,
  w: usize,
  n: i32,
  scratch: usize,
  outX: usize,
  outY: usize,
  outW: usize,
  outM: usize,
): i32 {
  if (n < 1) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    if (!isFinite(f64Load(x, i)) || !isFinite(f64Load(y, i))) return ERR_DOMAIN;
    if (w != 0 && !(f64Load(w, i) >= 0)) return ERR_DOMAIN;
  }
  const idx = scratch;
  const tmp = scratch + usize(n) * 4;
  const target = tmp + usize(n) * 4;
  sortByXY(x, y, n, idx, tmp);

  // _make_unique
  const eps: f64 = 1e-15; // np.finfo(float64).resolution
  let m = 0;
  let i0 = i32Load(idx, 0);
  let curX = f64Load(x, i0);
  let curW = w != 0 ? f64Load(w, i0) : 1.0;
  let curY = f64Load(y, i0) * curW;
  for (let j = 1; j < n; j++) {
    const ij = i32Load(idx, j);
    const xv = f64Load(x, ij);
    const wv = w != 0 ? f64Load(w, ij) : 1.0;
    if (xv - curX >= eps) {
      f64Store(outX, m, curX);
      f64Store(outY, m, curY / curW);
      f64Store(outW, m, curW);
      m++;
      curX = xv;
      curW = wv;
      curY = f64Load(y, ij) * wv;
    } else {
      curW += wv;
      curY += f64Load(y, ij) * wv;
    }
  }
  f64Store(outX, m, curX);
  f64Store(outY, m, curY / curW);
  f64Store(outW, m, curW);
  m++;

  // weighted PAV in place on outY / outW
  for (let i = 0; i < m; i++) i32Store(target, i, i);
  let i = 0;
  while (i < m) {
    let k = i32Load(target, i) + 1;
    if (k == m) break;
    if (f64Load(outY, i) < f64Load(outY, k)) {
      i = k;
      continue;
    }
    let sumWy = f64Load(outW, i) * f64Load(outY, i);
    let sumW = f64Load(outW, i);
    while (true) {
      const prevY = f64Load(outY, k);
      sumWy += f64Load(outW, k) * f64Load(outY, k);
      sumW += f64Load(outW, k);
      k = i32Load(target, k) + 1;
      if (k == m || prevY < f64Load(outY, k)) {
        f64Store(outY, i, sumWy / sumW);
        f64Store(outW, i, sumW);
        i32Store(target, i, k - 1);
        i32Store(target, k - 1, i);
        if (i > 0) i = i32Load(target, i - 1);
        break;
      }
    }
  }
  i = 0;
  while (i < m) {
    const k = i32Load(target, i) + 1;
    const v = f64Load(outY, i);
    for (let j = i + 1; j < k; j++) f64Store(outY, j, v);
    i = k;
  }

  // keep the ends of flat runs (sklearn trim_duplicates)
  let q = 0;
  for (let j = 0; j < m; j++) {
    let keep = true;
    if (j > 0 && j < m - 1) {
      const yv = f64Load(outY, j);
      keep = yv != f64Load(outY, j - 1) || yv != f64Load(outY, j + 1);
    }
    if (keep) {
      f64Store(outX, q, f64Load(outX, j));
      f64Store(outY, q, f64Load(outY, j));
      q++;
    }
  }
  i32Store(outM, 0, q);
  return OK;
}

/** np.interp(clip(x, tx[0], tx[m−1]), tx, ty). */
export function isotonicPredict(tx: usize, ty: usize, m: i32, x: usize, n: i32, out: usize): i32 {
  if (m < 1 || n < 0) return ERR_SHAPE;
  const lo = f64Load(tx, 0);
  const hi = f64Load(tx, m - 1);
  for (let r = 0; r < n; r++) {
    let v = f64Load(x, r);
    if (isNaN(v)) return ERR_DOMAIN;
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    if (m == 1) {
      f64Store(out, r, f64Load(ty, 0));
      continue;
    }
    // binary search: largest j with tx[j] <= v
    let a = 0;
    let b = m - 1;
    while (b - a > 1) {
      const c = (a + b) >> 1;
      if (f64Load(tx, c) <= v) a = c;
      else b = c;
    }
    const x0 = f64Load(tx, a);
    const x1 = f64Load(tx, b);
    const y0 = f64Load(ty, a);
    const y1 = f64Load(ty, b);
    if (v >= x1) f64Store(out, r, y1);
    else f64Store(out, r, y0 + ((v - x0) * (y1 - y0)) / (x1 - x0));
  }
  return OK;
}

/**
 * Calibrated probabilities (sklearn _CalibratedClassifier.predict_proba) averaged over the
 * ensemble members (CalibratedClassifierCV, ensemble=True). cal: nMembers × n × kc calibrated
 * columns (kc = 1: binary, the column of class 1; kc = k: one-vs-rest per class). out: n × k.
 * Multiclass rows are divided by their sum (uniform 1/k when it is 0); values in (1, 1+1e-5]
 * become 1.
 */
export function calibrationCombine(cal: usize, nMembers: i32, n: i32, k: i32, kc: i32, out: usize): i32 {
  if (nMembers < 1 || n < 0 || k < 2 || !(kc == 1 || kc == k)) return ERR_SHAPE;
  if (kc == 1 && k != 2) return ERR_SHAPE;
  for (let t = 0; t < n * k; t++) f64Store(out, t, 0.0);
  for (let m = 0; m < nMembers; m++) {
    const base = m * n * kc;
    for (let i = 0; i < n; i++) {
      if (kc == 1) {
        let p1 = f64Load(cal, base + i);
        let p0 = 1.0 - p1;
        if (p0 > 1.0 && p0 <= 1.0 + 1e-5) p0 = 1.0;
        if (p1 > 1.0 && p1 <= 1.0 + 1e-5) p1 = 1.0;
        f64Store(out, i * 2, f64Load(out, i * 2) + p0);
        f64Store(out, i * 2 + 1, f64Load(out, i * 2 + 1) + p1);
      } else {
        let den: f64 = 0;
        for (let c = 0; c < k; c++) den += f64Load(cal, base + i * k + c);
        for (let c = 0; c < k; c++) {
          let v = den != 0 ? f64Load(cal, base + i * k + c) / den : 1.0 / f64(k);
          if (v > 1.0 && v <= 1.0 + 1e-5) v = 1.0;
          f64Store(out, i * k + c, f64Load(out, i * k + c) + v);
        }
      }
    }
  }
  const inv = f64(nMembers);
  for (let t = 0; t < n * k; t++) f64Store(out, t, f64Load(out, t) / inv);
  return OK;
}
