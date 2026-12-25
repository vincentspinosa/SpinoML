/**
 * Model comparison tests (engines plan 7.2): McNemar (statsmodels mcnemar), paired t and
 * Wilcoxon signed-rank (scipy), Nadeau–Bengio corrected resampled t, DeLong test of two
 * correlated ROC AUCs (DeLong et al. 1988, structural components).
 */
import { f64Load, f64Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";
import { ERR_UNDEFINED } from "./metrics";
import { statBetaInc, statChi2Sf, statNormSf, statTSf } from "./stats";

/**
 * McNemar on discordant counts b (A right, B wrong) and c (A wrong, B right).
 * exact≠0: binomial two-sided p = min(1, 2·P(X ≤ min(b, c))), statistic min(b, c);
 * else χ² with continuity correction (|b − c| − 1)² / (b + c). out: [statistic, p].
 */
export function cmpMcnemar(b: f64, c: f64, exact: i32, out: usize): i32 {
  if (!(b >= 0) || !(c >= 0)) return ERR_DOMAIN;
  const n = b + c;
  if (exact != 0) {
    const k = b < c ? b : c;
    let p: f64;
    if (n == 0) p = 1.0;
    else if (k >= n) p = 1.0;
    else p = 2.0 * statBetaInc(n - k, k + 1.0, 0.5); // P(X ≤ k), X ~ Bin(n, ½)
    f64Store(out, 0, k);
    f64Store(out, 1, p > 1.0 ? 1.0 : p);
    return OK;
  }
  if (n == 0) return ERR_UNDEFINED;
  const d = abs(b - c) - 1.0;
  const stat = (d * d) / n;
  f64Store(out, 0, stat);
  f64Store(out, 1, statChi2Sf(stat, 1.0));
  return OK;
}

function meanVar(d: usize, n: i32, out: usize): void {
  let s: f64 = 0;
  for (let i = 0; i < n; i++) s += f64Load(d, i);
  const m = s / f64(n);
  let v: f64 = 0;
  for (let i = 0; i < n; i++) {
    const e = f64Load(d, i) - m;
    v += e * e;
  }
  f64Store(out, 0, m);
  f64Store(out, 1, v / f64(n - 1));
}

/**
 * Paired t-test on differences d (corr = 0) or the Nadeau–Bengio corrected resampled t-test
 * (variance × (1/k + nTest/nTrain), corr = nTest/nTrain). out: [t, p two-sided, df, mean].
 */
export function cmpPairedT(d: usize, n: i32, testTrainRatio: f64, scratch: usize, out: usize): i32 {
  if (n < 2) return ERR_SHAPE;
  if (!(testTrainRatio >= 0)) return ERR_DOMAIN;
  meanVar(d, n, scratch);
  const m = f64Load(scratch, 0);
  const v = f64Load(scratch, 1);
  const factor = testTrainRatio > 0 ? 1.0 / f64(n) + testTrainRatio : 1.0 / f64(n);
  const se = Math.sqrt(v * factor);
  if (se == 0) return ERR_UNDEFINED;
  const t = m / se;
  const df = f64(n - 1);
  f64Store(out, 0, t);
  f64Store(out, 1, 2.0 * statTSf(abs(t), df));
  f64Store(out, 2, df);
  f64Store(out, 3, m);
  return OK;
}

/**
 * Wilcoxon signed-rank (scipy.stats.wilcoxon, zero_method="wilcox", correction=False): zeros
 * dropped; exact null distribution when n ≤ 50 without ties, else normal approximation with
 * the tie correction. scratch: 4n + (n(n+1)/2 + 1) f64. out: [statistic min(W+, W−), p, exact].
 */
export function cmpWilcoxon(d: usize, n: i32, scratch: usize, out: usize): i32 {
  const a = scratch; // |d| of non-zero entries
  const sg = scratch + usize(n) * 8;
  const rk = sg + usize(n) * 8;
  const ord = rk + usize(n) * 8;
  let m = 0;
  for (let i = 0; i < n; i++) {
    const v = f64Load(d, i);
    if (!isFinite(v)) return ERR_DOMAIN;
    if (v == 0) continue;
    f64Store(a, m, abs(v));
    f64Store(sg, m, v > 0 ? 1.0 : -1.0);
    m++;
  }
  if (m < 1) return ERR_UNDEFINED;
  // average ranks of |d| (simple O(m²), comparison counts)
  let ties = false;
  let tieTerm: f64 = 0;
  for (let i = 0; i < m; i++) {
    const v = f64Load(a, i);
    let less: f64 = 0;
    let eq: f64 = 0;
    for (let j = 0; j < m; j++) {
      const w = f64Load(a, j);
      if (w < v) less += 1;
      else if (w == v) eq += 1;
    }
    f64Store(rk, i, less + (eq + 1.0) * 0.5);
    if (eq > 1) {
      ties = true;
      tieTerm += (eq * eq * eq - eq) / eq; // each member adds (t³ − t)/t ⇒ group adds t³ − t
    }
  }
  let rp: f64 = 0;
  let rm: f64 = 0;
  for (let i = 0; i < m; i++) {
    if (f64Load(sg, i) > 0) rp += f64Load(rk, i);
    else rm += f64Load(rk, i);
  }
  const T = rp < rm ? rp : rm;
  const nf = f64(m);
  if (m <= 50 && !ties) {
    // exact distribution of W+ : counts of subsets of {1..m} by sum
    const maxS = (m * (m + 1)) / 2;
    const cnt = ord;
    for (let s = 0; s <= maxS; s++) f64Store(cnt, s, 0.0);
    f64Store(cnt, 0, 1.0);
    for (let k = 1; k <= m; k++) {
      for (let s = maxS; s >= k; s--) f64Store(cnt, s, f64Load(cnt, s) + f64Load(cnt, s - k));
    }
    const total = Math.pow(2.0, nf);
    let cum: f64 = 0;
    const ti = i32(T);
    for (let s = 0; s <= ti; s++) cum += f64Load(cnt, s);
    let p = (2.0 * cum) / total;
    if (p > 1.0) p = 1.0;
    f64Store(out, 0, T);
    f64Store(out, 1, p);
    f64Store(out, 2, 1.0);
    return OK;
  }
  const mn = (nf * (nf + 1.0)) / 4.0;
  let se2 = (nf * (nf + 1.0) * (2.0 * nf + 1.0)) / 24.0 - tieTerm / 48.0;
  if (!(se2 > 0)) return ERR_UNDEFINED;
  const z = (T - mn) / Math.sqrt(se2);
  f64Store(out, 0, T);
  f64Store(out, 1, 2.0 * statNormSf(abs(z)));
  f64Store(out, 2, 0.0);
  return OK;
}

/**
 * DeLong test of two correlated AUCs on the same rows: y01, scores s1, s2.
 * scratch: 2n f64. out: [auc1, auc2, z, p two-sided, se of the difference].
 */
export function cmpDeLong(y: usize, s1: usize, s2: usize, n: i32, scratch: usize, out: usize): i32 {
  let m: f64 = 0;
  for (let i = 0; i < n; i++) if (f64Load(y, i) > 0.5) m += 1;
  const q = f64(n) - m;
  if (m < 2 || q < 2) return ERR_UNDEFINED;
  // V10 (per positive) and V01 (per negative) for both scores, stored per row: two arrays.
  const v1 = scratch;
  const v2 = scratch + usize(n) * 8;
  for (let i = 0; i < n; i++) {
    const pos = f64Load(y, i) > 0.5;
    const a1 = f64Load(s1, i);
    const a2 = f64Load(s2, i);
    let c1: f64 = 0;
    let c2: f64 = 0;
    for (let j = 0; j < n; j++) {
      if ((f64Load(y, j) > 0.5) == pos) continue;
      const b1 = f64Load(s1, j);
      const b2 = f64Load(s2, j);
      if (pos) {
        c1 += a1 > b1 ? 1.0 : a1 == b1 ? 0.5 : 0.0;
        c2 += a2 > b2 ? 1.0 : a2 == b2 ? 0.5 : 0.0;
      } else {
        c1 += b1 > a1 ? 1.0 : b1 == a1 ? 0.5 : 0.0;
        c2 += b2 > a2 ? 1.0 : b2 == a2 ? 0.5 : 0.0;
      }
    }
    f64Store(v1, i, c1 / (pos ? q : m));
    f64Store(v2, i, c2 / (pos ? q : m));
  }
  // AUCs = mean of V10 over positives
  let auc1: f64 = 0;
  let auc2: f64 = 0;
  for (let i = 0; i < n; i++) {
    if (f64Load(y, i) > 0.5) {
      auc1 += f64Load(v1, i);
      auc2 += f64Load(v2, i);
    }
  }
  auc1 /= m;
  auc2 /= m;
  // sample covariances (ddof 1) of the structural components
  let s10_11: f64 = 0, s10_22: f64 = 0, s10_12: f64 = 0;
  let s01_11: f64 = 0, s01_22: f64 = 0, s01_12: f64 = 0;
  for (let i = 0; i < n; i++) {
    const e1 = f64Load(v1, i) - auc1;
    const e2 = f64Load(v2, i) - auc2;
    if (f64Load(y, i) > 0.5) {
      s10_11 += e1 * e1;
      s10_22 += e2 * e2;
      s10_12 += e1 * e2;
    } else {
      s01_11 += e1 * e1;
      s01_22 += e2 * e2;
      s01_12 += e1 * e2;
    }
  }
  const v = (s10_11 + s10_22 - 2.0 * s10_12) / (m - 1.0) / m + (s01_11 + s01_22 - 2.0 * s01_12) / (q - 1.0) / q;
  f64Store(out, 0, auc1);
  f64Store(out, 1, auc2);
  if (!(v > 0)) {
    // Zero variance of the difference (identical or perfectly separating scores): z = Δ / 0 is undefined,
    // not 0 — reporting p = 1 would claim "no difference" even when the AUCs differ.
    f64Store(out, 2, NaN);
    f64Store(out, 3, NaN);
    f64Store(out, 4, 0.0);
    return OK;
  }
  const se = Math.sqrt(v);
  const z = (auc1 - auc2) / se;
  f64Store(out, 2, z);
  f64Store(out, 3, 2.0 * statNormSf(abs(z)));
  f64Store(out, 4, se);
  return OK;
}
