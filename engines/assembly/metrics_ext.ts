/**
 * Metric kernels added with the metric registry (engines plan 7.1). References: scikit-learn
 * 1.6 (classification_report / precision_recall_fscore_support, matthews_corrcoef,
 * cohen_kappa_score, top_k_accuracy_score, mean_tweedie_deviance, mean_pinball_loss, d2_*,
 * adjusted_mutual_info_score).
 */
import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";
import { ERR_UNDEFINED } from "./metrics";
import { logGammaLanczos } from "./special";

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

/** Cohen's κ from a confusion matrix; weighting 0 none, 1 linear, 2 quadratic (sklearn). */
export function metricKappa(conf: usize, k: i32, weighting: i32, out: usize): i32 {
  if (k < 2 || weighting < 0 || weighting > 2) return ERR_SHAPE;
  let n: f64 = 0;
  for (let t = 0; t < k * k; t++) n += f64Load(conf, t);
  if (n <= 0) return ERR_UNDEFINED;
  let num: f64 = 0;
  let den: f64 = 0;
  for (let i = 0; i < k; i++) {
    let rs: f64 = 0;
    for (let j = 0; j < k; j++) rs += cm(conf, k, i, j);
    for (let j = 0; j < k; j++) {
      let cs: f64 = 0;
      for (let q = 0; q < k; q++) cs += cm(conf, k, q, j);
      const d = f64(i - j);
      const w = weighting == 0 ? (i == j ? 0.0 : 1.0) : weighting == 1 ? abs(d) : d * d;
      num += w * cm(conf, k, i, j);
      den += (w * rs * cs) / n;
    }
  }
  if (den == 0) return ERR_UNDEFINED;
  f64Store(out, 0, 1.0 - num / den);
  return OK;
}

/**
 * Top-k accuracy (sklearn top_k_accuracy_score, multiclass): the true class ranks among the k
 * largest scores; ties broken as sklearn (stable sort reversed: the larger class index first).
 */
export function metricTopK(y: usize, proba: usize, n: i32, k: i32, topK: i32, out: usize): i32 {
  if (n < 1 || k < 2 || topK < 1) return ERR_SHAPE;
  let hits: f64 = 0;
  for (let i = 0; i < n; i++) {
    const t = i32Load(y, i);
    if (t < 0 || t >= k) return ERR_DOMAIN;
    const st = f64Load(proba, i * k + t);
    let ahead = 0;
    for (let c = 0; c < k; c++) {
      const s = f64Load(proba, i * k + c);
      if (s > st || (s == st && c > t)) ahead++;
    }
    if (ahead < topK) hits += 1;
  }
  f64Store(out, 0, hits / f64(n));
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

/** Mean Tweedie deviance (sklearn mean_tweedie_deviance); power in (0, 1) is invalid. */
export function metricTweedieDeviance(y: usize, p: usize, n: i32, power: f64, out: usize): i32 {
  if (n < 1) return ERR_SHAPE;
  if (power > 0 && power < 1) return ERR_DOMAIN;
  let s: f64 = 0;
  for (let i = 0; i < n; i++) {
    const yi = f64Load(y, i);
    const mu = f64Load(p, i);
    let d: f64;
    if (power < 0) {
      if (!(mu > 0)) return ERR_DOMAIN;
      const ym = yi > 0 ? yi : 0.0;
      d = 2.0 * (Math.pow(ym, 2.0 - power) / ((1.0 - power) * (2.0 - power)) - (yi * Math.pow(mu, 1.0 - power)) / (1.0 - power) + Math.pow(mu, 2.0 - power) / (2.0 - power));
    } else if (power == 0) {
      d = (yi - mu) * (yi - mu);
    } else if (power == 1) {
      if (!(yi >= 0) || !(mu > 0)) return ERR_DOMAIN;
      d = 2.0 * ((yi == 0 ? 0.0 : yi * Math.log(yi / mu)) - yi + mu);
    } else if (power == 2) {
      if (!(yi > 0) || !(mu > 0)) return ERR_DOMAIN;
      d = 2.0 * (Math.log(mu / yi) + yi / mu - 1.0);
    } else {
      if (power < 2 ? !(yi >= 0) : !(yi > 0)) return ERR_DOMAIN;
      if (!(mu > 0)) return ERR_DOMAIN;
      d = 2.0 * (Math.pow(yi, 2.0 - power) / ((1.0 - power) * (2.0 - power)) - (yi * Math.pow(mu, 1.0 - power)) / (1.0 - power) + Math.pow(mu, 2.0 - power) / (2.0 - power));
    }
    s += d;
  }
  f64Store(out, 0, s / f64(n));
  return OK;
}

/** D² Tweedie score: 1 − dev(y, ŷ) / dev(y, ȳ). */
export function metricD2Tweedie(y: usize, p: usize, n: i32, power: f64, scratch: usize, out: usize): i32 {
  if (n < 2) return ERR_SHAPE;
  let mean: f64 = 0;
  for (let i = 0; i < n; i++) mean += f64Load(y, i);
  mean /= f64(n);
  for (let i = 0; i < n; i++) f64Store(scratch, i, mean);
  const t = scratch + usize(n) * 8;
  let rc = metricTweedieDeviance(y, p, n, power, t);
  if (rc != OK) return rc;
  const num = f64Load(t, 0);
  rc = metricTweedieDeviance(y, scratch, n, power, t);
  if (rc != OK) return rc;
  const den = f64Load(t, 0);
  if (den == 0) return ERR_UNDEFINED;
  f64Store(out, 0, 1.0 - num / den);
  return OK;
}

function pinball(y: usize, p: usize, constant: f64, useConst: bool, n: i32, alpha: f64): f64 {
  let s: f64 = 0;
  for (let i = 0; i < n; i++) {
    const diff = f64Load(y, i) - (useConst ? constant : f64Load(p, i));
    s += diff >= 0 ? alpha * diff : -(1.0 - alpha) * diff;
  }
  return s / f64(n);
}

/** Mean pinball loss (sklearn mean_pinball_loss). */
export function metricPinball(y: usize, p: usize, n: i32, alpha: f64, out: usize): i32 {
  if (n < 1) return ERR_SHAPE;
  if (!(alpha >= 0 && alpha <= 1)) return ERR_DOMAIN;
  f64Store(out, 0, pinball(y, p, 0, false, n, alpha));
  return OK;
}

/**
 * D² pinball score (sklearn d2_pinball_score; alpha 0.5 = d2_absolute_error_score): baseline =
 * the alpha-quantile of y (linear interpolation). scratch: n f64.
 */
export function metricD2Pinball(y: usize, p: usize, n: i32, alpha: f64, scratch: usize, out: usize): i32 {
  if (n < 2) return ERR_SHAPE;
  if (!(alpha >= 0 && alpha <= 1)) return ERR_DOMAIN;
  for (let i = 0; i < n; i++) f64Store(scratch, i, f64Load(y, i));
  // insertion sort is enough for report sizes? use shell sort for safety
  let gap = n >> 1;
  while (gap > 0) {
    for (let i = gap; i < n; i++) {
      const v = f64Load(scratch, i);
      let j = i;
      while (j >= gap && f64Load(scratch, j - gap) > v) {
        f64Store(scratch, j, f64Load(scratch, j - gap));
        j -= gap;
      }
      f64Store(scratch, j, v);
    }
    gap >>= 1;
  }
  const h = alpha * f64(n - 1);
  const lo = i32(Math.floor(h));
  const hi = lo + 1 < n ? lo + 1 : lo;
  const q = f64Load(scratch, lo) + (h - f64(lo)) * (f64Load(scratch, hi) - f64Load(scratch, lo));
  const num = pinball(y, p, 0, false, n, alpha);
  const den = pinball(y, p, q, true, n, alpha);
  if (den == 0) f64Store(out, 0, num == 0 ? 1.0 : 0.0);
  else f64Store(out, 0, 1.0 - num / den);
  return OK;
}

/** Weighted absolute percentage error Σ|y − ŷ| / Σ|y|. */
export function metricWape(y: usize, p: usize, n: i32, out: usize): i32 {
  if (n < 1) return ERR_SHAPE;
  let a: f64 = 0;
  let b: f64 = 0;
  for (let i = 0; i < n; i++) {
    a += abs(f64Load(y, i) - f64Load(p, i));
    b += abs(f64Load(y, i));
  }
  if (b == 0) return ERR_UNDEFINED;
  f64Store(out, 0, a / b);
  return OK;
}

/** Prediction-interval coverage (share of y in [lower, upper]) and mean width. */
export function metricIntervalCoverage(y: usize, lo: usize, hi: usize, n: i32, out: usize): i32 {
  if (n < 1) return ERR_SHAPE;
  let c: f64 = 0;
  let w: f64 = 0;
  for (let i = 0; i < n; i++) {
    const a = f64Load(lo, i);
    const b = f64Load(hi, i);
    if (!(b >= a)) return ERR_DOMAIN;
    const v = f64Load(y, i);
    if (v >= a && v <= b) c += 1;
    w += b - a;
  }
  f64Store(out, 0, c / f64(n));
  f64Store(out, 1, w / f64(n));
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

/**
 * Adjusted mutual information (arithmetic normalisation) from a contingency table without
 * empty rows / columns (sklearn adjusted_mutual_info_score; EMI as _expected_mutual_info_fast).
 */
export function metricAmiFromContingency(cont: usize, ka: i32, kb: i32, scratch: usize, out: usize): i32 {
  if (ka < 1 || kb < 1) return ERR_SHAPE;
  if ((ka == 1 && kb == 1)) {
    f64Store(out, 0, 1.0);
    return OK;
  }
  const a = scratch;
  const b = scratch + usize(ka) * 8;
  let N: f64 = 0;
  for (let i = 0; i < ka; i++) f64Store(a, i, 0.0);
  for (let j = 0; j < kb; j++) f64Store(b, j, 0.0);
  for (let i = 0; i < ka; i++) {
    for (let j = 0; j < kb; j++) {
      const v = f64Load(cont, i * kb + j);
      f64Store(a, i, f64Load(a, i) + v);
      f64Store(b, j, f64Load(b, j) + v);
      N += v;
    }
  }
  if (N <= 0) return ERR_UNDEFINED;
  // mutual information and entropies
  let mi: f64 = 0;
  for (let i = 0; i < ka; i++) {
    for (let j = 0; j < kb; j++) {
      const v = f64Load(cont, i * kb + j);
      if (v > 0) mi += (v / N) * (Math.log(v) + Math.log(N) - Math.log(f64Load(a, i)) - Math.log(f64Load(b, j)));
    }
  }
  if (mi < 0) mi = 0;
  let ht: f64 = 0;
  for (let i = 0; i < ka; i++) {
    const v = f64Load(a, i);
    if (v > 0) ht -= (v / N) * (Math.log(v) - Math.log(N));
  }
  let hp: f64 = 0;
  for (let j = 0; j < kb; j++) {
    const v = f64Load(b, j);
    if (v > 0) hp -= (v / N) * (Math.log(v) - Math.log(N));
  }
  // expected mutual information
  const glnN = logGammaLanczos(N + 1.0);
  const logN = Math.log(N);
  let emi: f64 = 0;
  for (let i = 0; i < ka; i++) {
    const ai = f64Load(a, i);
    const glnA = logGammaLanczos(ai + 1.0);
    const glnNa = logGammaLanczos(N - ai + 1.0);
    for (let j = 0; j < kb; j++) {
      const bj = f64Load(b, j);
      const glnB = logGammaLanczos(bj + 1.0);
      const glnNb = logGammaLanczos(N - bj + 1.0);
      let start = ai + bj - N;
      if (start < 1) start = 1;
      const end = (ai < bj ? ai : bj) + 1.0;
      for (let nij = start; nij < end; nij += 1.0) {
        const term1 = nij / N;
        const term2 = logN + Math.log(nij) - Math.log(ai) - Math.log(bj);
        const gln = glnA + glnB + glnNa + glnNb - glnN - logGammaLanczos(nij + 1.0) - logGammaLanczos(ai - nij + 1.0) - logGammaLanczos(bj - nij + 1.0) - logGammaLanczos(N - ai - bj + nij + 1.0);
        emi += term1 * term2 * Math.exp(gln);
      }
    }
  }
  const normalizer = 0.5 * (ht + hp);
  let den = normalizer - emi;
  const eps: f64 = 2.220446049250313e-16;
  if (den < 0) den = den < -eps ? den : -eps;
  else den = den > eps ? den : eps;
  f64Store(out, 0, (mi - emi) / den);
  return OK;
}
