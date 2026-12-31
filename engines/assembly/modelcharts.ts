/**
 * Model-chart computations: ROC and precision–recall curves (sklearn roc_curve / precision_recall_curve), the
 * calibration curve (sklearn calibration_curve), silhouette samples, and quantiles (scipy mquantiles).
 */
import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";
import { ERR_UNDEFINED } from "./metrics";

/** Stable merge sort of idx[0..n) by key ascending; returns the buffer holding the result. */
function sortIdxAsc(key: usize, n: i32, idx: usize, tmp: usize): usize {
  let src = idx;
  let dst = tmp;
  for (let w = 1; w < n; w *= 2) {
    for (let lo = 0; lo < n; lo += 2 * w) {
      const mid = min(lo + w, n);
      const hi = min(lo + 2 * w, n);
      let a = lo;
      let b = mid;
      let o = lo;
      while (a < mid && b < hi) {
        const ia = i32Load(src, a);
        const ib = i32Load(src, b);
        if (f64Load(key, ib) < f64Load(key, ia)) {
          i32Store(dst, o++, ib);
          b++;
        } else {
          i32Store(dst, o++, ia);
          a++;
        }
      }
      while (a < mid) i32Store(dst, o++, i32Load(src, a++));
      while (b < hi) i32Store(dst, o++, i32Load(src, b++));
    }
    const t = src;
    src = dst;
    dst = t;
  }
  return src;
}

/**
 * sklearn _binary_clf_curve: scores descending (reversed stable ascending argsort), cumulative
 * true / false positives at each distinct threshold. Writes fps, tps, thr; returns the count m,
 * or an error code (< 0). scratch: 8n bytes.
 */
function binaryClfCurve(y: usize, score: usize, n: i32, scratch: usize, fps: usize, tps: usize, thr: usize): i32 {
  if (n < 1) return ERR_SHAPE;
  for (let i = 0; i < n; i++) if (!isFinite(f64Load(score, i))) return ERR_DOMAIN;
  const idx = scratch;
  const tmp = scratch + usize(n) * 4;
  for (let i = 0; i < n; i++) i32Store(idx, i, i);
  const asc = sortIdxAsc(score, n, idx, tmp);
  let m = 0;
  let tp: f64 = 0;
  for (let r = 0; r < n; r++) {
    const i = i32Load(asc, n - 1 - r);
    if (f64Load(y, i) > 0.5) tp += 1;
    const s = f64Load(score, i);
    const last = r == n - 1;
    if (last || f64Load(score, i32Load(asc, n - 2 - r)) != s) {
      f64Store(tps, m, tp);
      f64Store(fps, m, f64(r + 1) - tp);
      f64Store(thr, m, s);
      m++;
    }
  }
  return m;
}

/**
 * sklearn roc_curve(drop_intermediate=True) and its trapezoidal AUC. Outputs (capacity n + 1):
 * fpr, tpr, thresholds (first = +inf). info: [count, auc]. scratch: 8n + 24n bytes.
 */
export function chartRocCurve(y: usize, score: usize, n: i32, scratch: usize, outFpr: usize, outTpr: usize, outThr: usize, info: usize): i32 {
  const fps = scratch + usize(n) * 8;
  const tps = fps + usize(n) * 8;
  const thr = tps + usize(n) * 8;
  const m = binaryClfCurve(y, score, n, scratch, fps, tps, thr);
  if (m < 0) return m;
  const P = f64Load(tps, m - 1);
  const N = f64Load(fps, m - 1);
  if (P == 0 || N == 0) return ERR_UNDEFINED;
  f64Store(outFpr, 0, 0);
  f64Store(outTpr, 0, 0);
  f64Store(outThr, 0, Infinity);
  let c = 1;
  for (let i = 0; i < m; i++) {
    let keep = true;
    if (m > 2 && i > 0 && i < m - 1) {
      const d2f = f64Load(fps, i + 1) - 2 * f64Load(fps, i) + f64Load(fps, i - 1);
      const d2t = f64Load(tps, i + 1) - 2 * f64Load(tps, i) + f64Load(tps, i - 1);
      keep = d2f != 0 || d2t != 0;
    }
    if (!keep) continue;
    f64Store(outFpr, c, f64Load(fps, i) / N);
    f64Store(outTpr, c, f64Load(tps, i) / P);
    f64Store(outThr, c, f64Load(thr, i));
    c++;
  }
  let auc: f64 = 0;
  for (let i = 1; i < c; i++) auc += ((f64Load(outFpr, i) - f64Load(outFpr, i - 1)) * (f64Load(outTpr, i) + f64Load(outTpr, i - 1))) / 2;
  f64Store(info, 0, f64(c));
  f64Store(info, 1, auc);
  return OK;
}

/**
 * sklearn precision_recall_curve (drop_intermediate=False) and average_precision_score.
 * precision / recall have count + 1 entries (last 1 / 0), thresholds ascending (count), plus F1
 * at each threshold. info: [count, averagePrecision]. scratch: 32n bytes.
 */
export function chartPrCurve(y: usize, score: usize, n: i32, scratch: usize, outP: usize, outR: usize, outThr: usize, outF1: usize, info: usize): i32 {
  const fps = scratch + usize(n) * 8;
  const tps = fps + usize(n) * 8;
  const thr = tps + usize(n) * 8;
  const m = binaryClfCurve(y, score, n, scratch, fps, tps, thr);
  if (m < 0) return m;
  const P = f64Load(tps, m - 1);
  if (P == 0) return ERR_UNDEFINED;
  for (let i = 0; i < m; i++) {
    const tp = f64Load(tps, i);
    const ps = tp + f64Load(fps, i);
    const p = ps != 0 ? tp / ps : 0;
    const r = tp / P;
    const j = m - 1 - i;
    f64Store(outP, j, p);
    f64Store(outR, j, r);
    f64Store(outThr, j, f64Load(thr, i));
    f64Store(outF1, j, p + r > 0 ? (2 * p * r) / (p + r) : 0);
  }
  f64Store(outP, m, 1);
  f64Store(outR, m, 0);
  let ap: f64 = 0;
  for (let i = 0; i < m; i++) ap -= (f64Load(outR, i + 1) - f64Load(outR, i)) * f64Load(outP, i);
  f64Store(info, 0, f64(m));
  f64Store(info, 1, ap);
  return OK;
}

/** numpy _lerp. */
function lerp(a: f64, b: f64, t: f64): f64 {
  const d = b - a;
  return t >= 0.5 ? b - d * (1 - t) : a + d * t;
}

/**
 * sklearn calibration_curve(strategy uniform 0 / quantile 1). Outputs per non-empty bin
 * (capacity nBins): mean predicted probability, fraction of positives, count; edges (nBins + 1).
 * info: [count]. scratch: 8n + 24(nBins + 1) bytes.
 */
export function chartCalibrationCurve(y: usize, prob: usize, n: i32, nBins: i32, strategy: i32, scratch: usize, outPred: usize, outTrue: usize, outCount: usize, outEdges: usize, info: usize): i32 {
  if (n < 1 || nBins < 1) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    const p = f64Load(prob, i);
    if (!(p >= 0 && p <= 1)) return ERR_DOMAIN;
  }
  const step = 1.0 / f64(nBins);
  if (strategy == 1) {
    const idx = scratch;
    const tmp = scratch + usize(n) * 4;
    for (let i = 0; i < n; i++) i32Store(idx, i, i);
    const s = sortIdxAsc(prob, n, idx, tmp);
    for (let b = 0; b <= nBins; b++) {
      const q = b == nBins ? 1.0 : (f64(b) * step * 100) / 100;
      const vi = q * f64(n - 1);
      let lo = i32(Math.floor(vi));
      if (lo > n - 1) lo = n - 1;
      const hi = min(lo + 1, n - 1);
      f64Store(outEdges, b, lerp(f64Load(prob, i32Load(s, lo)), f64Load(prob, i32Load(s, hi)), vi - f64(lo)));
    }
  } else {
    for (let b = 0; b <= nBins; b++) f64Store(outEdges, b, b == nBins ? 1.0 : f64(b) * step);
  }
  const sums = scratch + usize(n) * 8;
  // reuse: sums (nBins+1) f64, trues, totals after it (scratch must hold 8n + 24(nBins+1))
  const trues = sums + usize(nBins + 1) * 8;
  const tot = trues + usize(nBins + 1) * 8;
  for (let b = 0; b <= nBins; b++) {
    f64Store(sums, b, 0);
    f64Store(trues, b, 0);
    f64Store(tot, b, 0);
  }
  for (let i = 0; i < n; i++) {
    const p = f64Load(prob, i);
    let id = 0; // searchsorted(edges[1:-1], p, "left")
    while (id < nBins - 1 && f64Load(outEdges, id + 1) < p) id++;
    f64Store(sums, id, f64Load(sums, id) + p);
    f64Store(trues, id, f64Load(trues, id) + f64Load(y, i));
    f64Store(tot, id, f64Load(tot, id) + 1);
  }
  let c = 0;
  for (let b = 0; b < nBins; b++) {
    const t = f64Load(tot, b);
    if (t == 0) continue;
    f64Store(outPred, c, f64Load(sums, b) / t);
    f64Store(outTrue, c, f64Load(trues, b) / t);
    f64Store(outCount, c, t);
    c++;
  }
  f64Store(info, 0, f64(c));
  return OK;
}

/**
 * sklearn silhouette_samples (euclidean) for labels 0..k−1; label −1 (noise) gets NaN and is
 * left out. Singleton clusters score 0. scratch: 12k bytes.
 */
export function chartSilhouetteSamples(X: usize, labels: usize, n: i32, p: i32, k: i32, scratch: usize, out: usize): i32 {
  if (n < 2 || p < 1 || k < 1) return ERR_SHAPE;
  const sums = scratch;
  const cnt = scratch + usize(k) * 8;
  for (let c = 0; c < k; c++) i32Store(cnt, c, 0);
  let nl = 0;
  for (let i = 0; i < n; i++) {
    const l = i32Load(labels, i);
    if (l >= k || l < -1) return ERR_DOMAIN;
    if (l >= 0) {
      i32Store(cnt, l, i32Load(cnt, l) + 1);
      nl++;
    }
  }
  let used = 0;
  for (let c = 0; c < k; c++) if (i32Load(cnt, c) > 0) used++;
  if (used < 2 || used >= nl) return ERR_UNDEFINED;
  for (let i = 0; i < n; i++) {
    const li = i32Load(labels, i);
    if (li < 0) {
      f64Store(out, i, NaN);
      continue;
    }
    for (let c = 0; c < k; c++) f64Store(sums, c, 0);
    for (let j = 0; j < n; j++) {
      const lj = i32Load(labels, j);
      if (lj < 0 || j == i) continue;
      let d: f64 = 0;
      for (let f = 0; f < p; f++) {
        const t = f64Load(X, i * p + f) - f64Load(X, j * p + f);
        d += t * t;
      }
      f64Store(sums, lj, f64Load(sums, lj) + Math.sqrt(d));
    }
    const ni = i32Load(cnt, li);
    if (ni <= 1) {
      f64Store(out, i, 0);
      continue;
    }
    const a = f64Load(sums, li) / f64(ni - 1);
    let b: f64 = Infinity;
    for (let c = 0; c < k; c++) {
      if (c == li || i32Load(cnt, c) == 0) continue;
      const m = f64Load(sums, c) / f64(i32Load(cnt, c));
      if (m < b) b = m;
    }
    const den = Math.max(a, b);
    f64Store(out, i, den > 0 ? (b - a) / den : 0);
  }
  return OK;
}

/** scipy.stats.mstats.mquantiles of ascending values at probability p (plotting positions alphap, betap). */
export function chartMquantile(sorted: usize, n: i32, p: f64, alphap: f64, betap: f64): f64 {
  if (n < 1 || !(p >= 0 && p <= 1)) return NaN;
  if (n == 1) return f64Load(sorted, 0);
  const m = alphap + p * (1 - alphap - betap);
  const aleph = f64(n) * p + m;
  let kf = Math.floor(Math.min(Math.max(aleph, 1), f64(n - 1)));
  const k = i32(kf);
  const gamma = Math.min(Math.max(aleph - kf, 0), 1);
  return (1 - gamma) * f64Load(sorted, k - 1) + gamma * f64Load(sorted, k);
}
