/**
 * Metric kernels: the report by class and its averages (scikit-learn's precision_recall_fscore_support),
 * Matthews' coefficient of several classes, the best thresholds, the calibration error, weighted averages,
 * contingency tables.
 */
import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";
import { ERR_UNDEFINED } from "./metrics";

@inline
function cm(conf: usize, k: i32, i: i32, j: i32): f64 {
  return f64Load(conf, i * k + j);
}

/**
 * Per-class precision / recall / F1 / support and macro, weighted, micro averages from a k × k
 * confusion matrix (rows true, columns predicted). Undefined ratios take `zeroDivision`
 * (NaN = left out of the averages, as sklearn zero_division=np.nan).
 * out: P[k] R[k] F[k] S[k], macro P R F, weighted P R F, micro P R F (4k + 9).
 */
export function metricClassReport(conf: usize, k: i32, beta: f64, zeroDivision: f64, out: usize): i32 {
  if (k < 2) return ERR_SHAPE;
  const b2 = beta * beta;
  let tpSum: f64 = 0;
  let predSum: f64 = 0;
  let trueSum: f64 = 0;
  for (let c = 0; c < k; c++) {
    const tp = cm(conf, k, c, c);
    let pred: f64 = 0;
    let tru: f64 = 0;
    for (let j = 0; j < k; j++) {
      pred += cm(conf, k, j, c);
      tru += cm(conf, k, c, j);
    }
    const p = pred > 0 ? tp / pred : zeroDivision;
    const r = tru > 0 ? tp / tru : zeroDivision;
    const denom = b2 * tru + pred;
    const f = denom > 0 ? ((1.0 + b2) * tp) / denom : zeroDivision;
    f64Store(out, c, p);
    f64Store(out, k + c, r);
    f64Store(out, 2 * k + c, f);
    f64Store(out, 3 * k + c, tru);
    tpSum += tp;
    predSum += pred;
    trueSum += tru;
  }
  for (let m = 0; m < 3; m++) {
    let s: f64 = 0;
    let cnt: f64 = 0;
    let ws: f64 = 0;
    let wt: f64 = 0;
    for (let c = 0; c < k; c++) {
      const v = f64Load(out, m * k + c);
      if (isNaN(v)) continue;
      const w = f64Load(out, 3 * k + c);
      s += v;
      cnt += 1;
      ws += w * v;
      wt += w;
    }
    f64Store(out, 4 * k + m, cnt > 0 ? s / cnt : NaN);
    f64Store(out, 4 * k + 3 + m, wt > 0 ? ws / wt : cnt > 0 ? 0.0 : NaN);
  }
  const mp = predSum > 0 ? tpSum / predSum : zeroDivision;
  const mr = trueSum > 0 ? tpSum / trueSum : zeroDivision;
  const md = b2 * trueSum + predSum;
  f64Store(out, 4 * k + 6, mp);
  f64Store(out, 4 * k + 7, mr);
  f64Store(out, 4 * k + 8, md > 0 ? ((1.0 + b2) * tpSum) / md : zeroDivision);
  return OK;
}

/** Matthews correlation, multiclass (Gorodkin R_K); 0 when a denominator term is 0 (sklearn). */
export function metricMccMulticlass(conf: usize, k: i32, out: usize): i32 {
  if (k < 2) return ERR_SHAPE;
  let s: f64 = 0;
  let c: f64 = 0;
  let tp: f64 = 0;
  let tt: f64 = 0;
  let pp: f64 = 0;
  for (let a = 0; a < k; a++) {
    let t: f64 = 0;
    let p: f64 = 0;
    for (let b = 0; b < k; b++) {
      t += cm(conf, k, a, b);
      p += cm(conf, k, b, a);
    }
    c += cm(conf, k, a, a);
    s += t;
    tp += t * p;
    tt += t * t;
    pp += p * p;
  }
  const covYtYp = c * s - tp;
  const covYpYp = s * s - pp;
  const covYtYt = s * s - tt;
  const d = covYtYt * covYpYp;
  f64Store(out, 0, d == 0 ? 0.0 : covYtYp / Math.sqrt(d));
  return OK;
}

/**
 * Threshold scan on binary scores (predict positive when score ≥ t): the Youden-optimal and
 * F1-optimal thresholds (the highest threshold on ties). scratch: 2n i32.
 * out: [youdenT, J, tpr, fpr, f1T, f1, precision, recall].
 */
export function metricThresholdScan(y: usize, score: usize, n: i32, scratch: usize, out: usize): i32 {
  if (n < 2) return ERR_SHAPE;
  let P: f64 = 0;
  for (let i = 0; i < n; i++) {
    const s = f64Load(score, i);
    if (!isFinite(s)) return ERR_DOMAIN;
    if (f64Load(y, i) > 0.5) P += 1;
  }
  const N = f64(n) - P;
  if (P == 0 || N == 0) return ERR_UNDEFINED;
  // stable merge sort of indices by score descending
  const idx = scratch;
  const tmp = scratch + usize(n) * 4;
  for (let i = 0; i < n; i++) i32Store(idx, i, i);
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
        if (f64Load(score, ib) > f64Load(score, ia)) {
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
  let tp: f64 = 0;
  let fp: f64 = 0;
  let bestJ: f64 = -Infinity;
  let bestF: f64 = -Infinity;
  for (let r = 0; r < n; r++) {
    const i = i32Load(src, r);
    if (f64Load(y, i) > 0.5) tp += 1;
    else fp += 1;
    const s = f64Load(score, i);
    if (r + 1 < n && f64Load(score, i32Load(src, r + 1)) == s) continue; // whole tie group
    const tpr = tp / P;
    const fpr = fp / N;
    const j = tpr - fpr;
    if (j > bestJ) {
      bestJ = j;
      f64Store(out, 0, s);
      f64Store(out, 1, j);
      f64Store(out, 2, tpr);
      f64Store(out, 3, fpr);
    }
    const f1 = (2.0 * tp) / (2.0 * tp + fp + (P - tp));
    if (f1 > bestF) {
      bestF = f1;
      f64Store(out, 4, s);
      f64Store(out, 5, f1);
      f64Store(out, 6, tp / (tp + fp));
      f64Store(out, 7, tp / P);
    }
  }
  return OK;
}

/** Expected calibration error and maximum calibration error, nBins equal-width bins on [0, 1]. */
/**
 * Bin of a confidence c ∈ [0, 1] among M equal-width bins [b/M, (b+1)/M) (the last one closed), decided on
 * the exact value of c: fl(c·M) can round up onto the edge b when c lies just below b/M (0.3 · 10 = 3 in
 * floating point, but the double 0.3 is below 3/10). Only then is c·M < b tested exactly, with c split in
 * two halves (Veltkamp) so that each product with M (< 2^26) is exact.
 */
export function binIndexExact(c: f64, nBins: i32): i32 {
  const r = c * f64(nBins);
  let b = i32(Math.floor(r));
  if (b >= nBins) return nBins - 1;
  if (b > 0 && f64(b) == r && nBins < 67108864) {
    const t = c * 134217729.0;
    const hi = t - (t - c);
    const lo = c - hi;
    const m = f64(nBins);
    if (hi * m - f64(b) + lo * m < 0) b--;
  }
  return b;
}

export function metricEce(correct: usize, conf: usize, n: i32, nBins: i32, scratch: usize, out: usize): i32 {
  if (n < 1 || nBins < 1) return ERR_SHAPE;
  for (let b = 0; b < 3 * nBins; b++) f64Store(scratch, b, 0.0);
  for (let i = 0; i < n; i++) {
    const c = f64Load(conf, i);
    if (!(c >= 0 && c <= 1)) return ERR_DOMAIN;
    const b = binIndexExact(c, nBins);
    f64Store(scratch, b, f64Load(scratch, b) + 1.0);
    f64Store(scratch, nBins + b, f64Load(scratch, nBins + b) + f64Load(correct, i));
    f64Store(scratch, 2 * nBins + b, f64Load(scratch, 2 * nBins + b) + c);
  }
  let ece: f64 = 0;
  let mce: f64 = 0;
  for (let b = 0; b < nBins; b++) {
    const cnt = f64Load(scratch, b);
    if (cnt == 0) continue;
    const gap = abs(f64Load(scratch, nBins + b) - f64Load(scratch, 2 * nBins + b)) / cnt;
    ece += (cnt / f64(n)) * gap;
    if (gap > mce) mce = gap;
  }
  f64Store(out, 0, ece);
  f64Store(out, 1, mce);
  return OK;
}

/** Σ w·v / Σ w over finite v (NaN entries left out). */
export function metricWeightedAverage(v: usize, w: usize, n: i32, out: usize): i32 {
  let s: f64 = 0;
  let t: f64 = 0;
  for (let i = 0; i < n; i++) {
    const x = f64Load(v, i);
    if (!isFinite(x)) continue;
    const wi = w != 0 ? f64Load(w, i) : 1.0;
    s += wi * x;
    t += wi;
  }
  if (t == 0) return ERR_UNDEFINED;
  f64Store(out, 0, s / t);
  return OK;
}

/** Contingency counts of two label vectors already coded 0..ka−1 and 0..kb−1. out: ka × kb. */
export function metricContingency(a: usize, b: usize, n: i32, ka: i32, kb: i32, out: usize): i32 {
  if (n < 1 || ka < 1 || kb < 1) return ERR_SHAPE;
  for (let t = 0; t < ka * kb; t++) f64Store(out, t, 0.0);
  for (let i = 0; i < n; i++) {
    const x = i32Load(a, i);
    const z = i32Load(b, i);
    if (x < 0 || x >= ka || z < 0 || z >= kb) return ERR_DOMAIN;
    f64Store(out, x * kb + z, f64Load(out, x * kb + z) + 1.0);
  }
  return OK;
}
