/**
 * Inference and diagnostics for linear models:
 * OLS / WLS (statsmodels OLS/WLS: SE, t, p, CI, F, R², log-likelihood,
 * AIC/BIC, condition number, HC0–HC3), Ridge effective df / GCV / exact
 * leave-one-out errors, binary logistic Wald inference, and helpers
 * (column centring, log-spaced grids).
 */
import { f64Load, f64Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, rowTimes, svdThin } from "./kernels";
import { ERR_UNDEFINED } from "./metrics";
import { statTSf, statTPpf, statFSf, statNormSf } from "./stats";
import { invNormCdf } from "./special";

const LN_2PI: f64 = 1.8378770664093453;

/** Scratch f64 cells for olsInference with n rows and q design columns. */
export function olsInferenceScratchCells(n: i32, q: i32): i32 {
  return 2 * n * q + q + q * q + q * q + 4 * n + 4 * q + 16;
}

/**
 * OLS (w = 0) or WLS (w = weights) on Z = [1 | X] (intercept != 0) or X.
 * out (q = p + intercept), blocks of q: coef, se, t, p, ciLow, ciHigh,
 * seHC0, seHC1, seHC2, seHC3; then 12 scalars: sigma2, r2, adjR2, F, F_p,
 * logLik, aic, bic, condNumber, dfResid, dfModel, n.
 * Rank-deficient designs → ERR_UNDEFINED (inference not identified).
 */
export function olsInference(X: usize, y: usize, w: usize, n: i32, p: i32, intercept: i32, alpha: f64, scratch: usize, out: usize): i32 {
  const q = p + (intercept != 0 ? 1 : 0);
  if (n < 1 || p < 0 || q < 1) return ERR_SHAPE;
  if (n <= q) return ERR_UNDEFINED;
  if (!(alpha > 0) || !(alpha < 1)) return ERR_DOMAIN;
  const Z = scratch;
  const U = Z + usize(n * q) * 8;
  const S = U + usize(n * q) * 8;
  const Vt = S + usize(q) * 8;
  const M = Vt + usize(q * q) * 8;
  const e = M + usize(q * q) * 8;
  const h = e + usize(n) * 8;
  const yw = h + usize(n) * 8;
  const sw = yw + usize(n) * 8;
  const tmp = sw + usize(n) * 8;
  // Whitened design and response.
  let sumLogW: f64 = 0;
  for (let i = 0; i < n; i++) {
    const wi = w != 0 ? f64Load(w, i) : 1.0;
    if (!(wi > 0)) return ERR_DOMAIN;
    const s = Math.sqrt(wi);
    f64Store(sw, i, s);
    sumLogW += Math.log(wi);
    let c = 0;
    if (intercept != 0) f64Store(Z, i * q + c++, s);
    for (let j = 0; j < p; j++) f64Store(Z, i * q + c + j, s * f64Load(X, i * p + j));
    f64Store(yw, i, s * f64Load(y, i));
  }
  const rc = svdThin(Z, n, q, U, S, Vt, 0);
  if (rc != OK) return rc;
  const sMax = f64Load(S, 0);
  const sMin = f64Load(S, q - 1);
  if (!(sMin > 2.220446049250313e-16 * f64(n) * sMax)) return ERR_UNDEFINED;
  // coef = V S⁻¹ Uᵀ yw
  rowTimes(yw, U, n, q, tmp);
  for (let a = 0; a < q; a++) f64Store(tmp, a, f64Load(tmp, a) / f64Load(S, a));
  for (let j = 0; j < q; j++) {
    let b: f64 = 0;
    for (let a = 0; a < q; a++) b += f64Load(Vt, a * q + j) * f64Load(tmp, a);
    f64Store(out, j, b);
  }
  // Residuals (whitened), leverage, sums of squares.
  let rss: f64 = 0;
  let ywMean: f64 = 0;
  let swSum: f64 = 0;
  for (let i = 0; i < n; i++) {
    let fit: f64 = 0;
    for (let j = 0; j < q; j++) fit += f64Load(Z, i * q + j) * f64Load(out, j);
    const r = f64Load(yw, i) - fit;
    f64Store(e, i, r);
    rss += r * r;
    let hi: f64 = 0;
    for (let a = 0; a < q; a++) {
      const u = f64Load(U, i * q + a);
      hi += u * u;
    }
    f64Store(h, i, hi);
    ywMean += f64Load(sw, i) * f64Load(yw, i);
    swSum += f64Load(sw, i) * f64Load(sw, i);
  }
  // Centred TSS (weighted mean) with an intercept, uncentred otherwise (statsmodels).
  let tss: f64 = 0;
  const ybar = ywMean / swSum;
  for (let i = 0; i < n; i++) {
    const d = intercept != 0 ? f64Load(yw, i) - f64Load(sw, i) * ybar : f64Load(yw, i);
    tss += d * d;
  }
  const dfResid = f64(n - q);
  const dfModel = f64(q - (intercept != 0 ? 1 : 0));
  const sigma2 = rss / dfResid;
  const tcrit = statTPpf(1.0 - alpha / 2.0, dfResid);
  // The rows g of G = U S⁻¹ Vᵀ give every variance: σ² Σ (V S⁻¹)² for the classical one, and Σᵢ cᵢ gᵢⱼ² for HC0, HC2 and HC3,
  // which are the diagonals of V S⁻¹ (Uᵀ diag(c) U) S⁻¹ Vᵀ. HC1 is HC0 · n / dfResid.
  for (let a = 0; a < q; a++) for (let j = 0; j < q; j++) f64Store(M, a * q + j, f64Load(Vt, a * q + j) / f64Load(S, a));
  const g = tmp;
  const hc = tmp + usize(q) * 8; // For each coefficient: HC0, HC2, HC3.
  for (let t = 0; t < 3 * q; t++) f64Store(hc, t, 0);
  for (let i = 0; i < n; i++) {
    rowTimes(U + ((usize(i) * usize(q)) << 3), M, q, q, g);
    const r = f64Load(e, i);
    const left = 1.0 - f64Load(h, i);
    const c0 = r * r;
    const c2 = c0 / left;
    const c3 = c2 / left;
    for (let j = 0; j < q; j++) {
      const gj = f64Load(g, j);
      const g2 = gj * gj;
      f64Store(hc, 3 * j, f64Load(hc, 3 * j) + c0 * g2);
      f64Store(hc, 3 * j + 1, f64Load(hc, 3 * j + 1) + c2 * g2);
      f64Store(hc, 3 * j + 2, f64Load(hc, 3 * j + 2) + c3 * g2);
    }
  }
  for (let j = 0; j < q; j++) {
    let v: f64 = 0;
    for (let a = 0; a < q; a++) {
      const va = f64Load(M, a * q + j);
      v += va * va;
    }
    const se = Math.sqrt(sigma2 * v);
    const coef = f64Load(out, j);
    const t = coef / se;
    f64Store(out, q + j, se);
    f64Store(out, 2 * q + j, t);
    f64Store(out, 3 * q + j, 2.0 * statTSf(abs(t), dfResid));
    f64Store(out, 4 * q + j, coef - tcrit * se);
    f64Store(out, 5 * q + j, coef + tcrit * se);
    f64Store(out, 6 * q + j, Math.sqrt(f64Load(hc, 3 * j)));
    f64Store(out, 7 * q + j, Math.sqrt((f64Load(hc, 3 * j) * f64(n)) / dfResid));
    f64Store(out, 8 * q + j, Math.sqrt(f64Load(hc, 3 * j + 1)));
    f64Store(out, 9 * q + j, Math.sqrt(f64Load(hc, 3 * j + 2)));
  }
  const r2 = 1.0 - rss / tss;
  const ess = tss - rss;
  const F = dfModel > 0 ? ess / dfModel / sigma2 : NaN;
  const nf = f64(n);
  const llf = -0.5 * nf * (LN_2PI + Math.log(rss / nf) + 1.0) + 0.5 * sumLogW;
  const kParams = f64(q);
  const o = 10 * q;
  f64Store(out, o, sigma2);
  f64Store(out, o + 1, r2);
  f64Store(out, o + 2, 1.0 - ((nf - (intercept != 0 ? 1.0 : 0.0)) / dfResid) * (1.0 - r2));
  f64Store(out, o + 3, F);
  f64Store(out, o + 4, dfModel > 0 ? statFSf(F, dfModel, dfResid) : NaN);
  f64Store(out, o + 5, llf);
  f64Store(out, o + 6, -2.0 * llf + 2.0 * kParams);
  f64Store(out, o + 7, -2.0 * llf + Math.log(nf) * kParams);
  f64Store(out, o + 8, sMax / sMin);
  f64Store(out, o + 9, dfResid);
  f64Store(out, o + 10, dfModel);
  f64Store(out, o + 11, nf);
  return OK;
}

/** Scratch cells for ridgeDiagnostics. */
export function ridgeDiagnosticsScratchCells(n: i32, p: i32): i32 {
  return 3 * n * p + p + p * p + 3 * n + 2 * p + 16;
}

/**
 * Ridge on (centred when intercept) X for each alpha: out per alpha
 * [effective df, GCV score n·RSS/(n − df)², mean squared exact LOO error]
 * with hat diag h = 1/n·[intercept] + Σⱼ U²ᵢⱼ s²ⱼ/(s²ⱼ + α). Needs n ≥ p.
 */
export function ridgeDiagnostics(X: usize, y: usize, n: i32, p: i32, intercept: i32, alphas: usize, nAlphas: i32, scratch: usize, out: usize): i32 {
  if (n < 2 || p < 1 || n < p || nAlphas < 1) return ERR_SHAPE;
  const Xc = scratch;
  const U = Xc + usize(n * p) * 8;
  const S = U + usize(n * p) * 8;
  const Vt = S + usize(p) * 8;
  const yc = Vt + usize(p * p) * 8;
  const uty = yc + usize(n) * 8;
  let ym: f64 = 0;
  for (let i = 0; i < n; i++) ym += f64Load(y, i);
  ym = intercept != 0 ? ym / f64(n) : 0;
  for (let j = 0; j < p; j++) {
    let m: f64 = 0;
    if (intercept != 0) {
      for (let i = 0; i < n; i++) m += f64Load(X, i * p + j);
      m /= f64(n);
    }
    for (let i = 0; i < n; i++) f64Store(Xc, i * p + j, f64Load(X, i * p + j) - m);
  }
  for (let i = 0; i < n; i++) f64Store(yc, i, f64Load(y, i) - ym);
  const rc = svdThin(Xc, n, p, U, S, Vt, 0);
  if (rc != OK) return rc;
  rowTimes(yc, U, n, p, uty);
  for (let t = 0; t < nAlphas; t++) {
    const al = f64Load(alphas, t);
    if (!(al >= 0)) return ERR_DOMAIN;
    let df: f64 = intercept != 0 ? 1.0 : 0.0;
    for (let a = 0; a < p; a++) {
      const s2 = f64Load(S, a) * f64Load(S, a);
      if (s2 > 0) df += s2 / (s2 + al);
    }
    let rss: f64 = 0;
    let loo: f64 = 0;
    for (let i = 0; i < n; i++) {
      let fit: f64 = 0;
      let hi: f64 = intercept != 0 ? 1.0 / f64(n) : 0.0;
      for (let a = 0; a < p; a++) {
        const s2 = f64Load(S, a) * f64Load(S, a);
        if (!(s2 > 0)) continue;
        const shrink = s2 / (s2 + al);
        const u = f64Load(U, i * p + a);
        fit += u * shrink * f64Load(uty, a);
        hi += u * u * shrink;
      }
      const r = f64Load(yc, i) - fit;
      rss += r * r;
      const l = r / (1.0 - hi);
      loo += l * l;
    }
    f64Store(out, 3 * t, df);
    f64Store(out, 3 * t + 1, (f64(n) * rss) / ((f64(n) - df) * (f64(n) - df)));
    f64Store(out, 3 * t + 2, loo / f64(n));
  }
  return OK;
}

/** Column means of X (m×n) into means; out = X − means (and y − mean(y) when y != 0). */
export function centerColumns(X: usize, m: i32, n: i32, y: usize, means: usize, out: usize, yOut: usize, yMeanOut: usize): i32 {
  if (m < 1 || n < 1) return ERR_SHAPE;
  for (let j = 0; j < n; j++) {
    let s: f64 = 0;
    for (let i = 0; i < m; i++) s += f64Load(X, i * n + j);
    const mu = s / f64(m);
    f64Store(means, j, mu);
    for (let i = 0; i < m; i++) f64Store(out, i * n + j, f64Load(X, i * n + j) - mu);
  }
  if (y != 0) {
    let s: f64 = 0;
    for (let i = 0; i < m; i++) s += f64Load(y, i);
    const mu = s / f64(m);
    f64Store(yMeanOut, 0, mu);
    for (let i = 0; i < m; i++) f64Store(yOut, i, f64Load(y, i) - mu);
  }
  return OK;
}

/** intercept = yMean − Σ xMeanⱼ coefⱼ. */
export function interceptFromMeans(xMeans: usize, coef: usize, n: i32, yMean: f64): f64 {
  let b = yMean;
  for (let j = 0; j < n; j++) b -= f64Load(xMeans, j) * f64Load(coef, j);
  return b;
}

/** out[t] = hi · (lo/hi)^(t/(k−1)), descending (numpy.logspace on log10 bounds). */
export function logGrid(hi: f64, lo: f64, k: i32, out: usize): i32 {
  if (k < 1 || !(hi > 0) || !(lo > 0)) return ERR_DOMAIN;
  if (k == 1) {
    f64Store(out, 0, hi);
    return OK;
  }
  const a = Math.log10(hi);
  const b = Math.log10(lo);
  for (let t = 0; t < k; t++) f64Store(out, t, Math.pow(10.0, a + ((b - a) * f64(t)) / f64(k - 1)));
  return OK;
}

/** α_max = max_j |Σᵢ Xᵢⱼ yᵢ| / (n · l1Ratio) on centred data (sklearn _alpha_grid). */
export function enetAlphaMax(Xc: usize, yc: usize, m: i32, n: i32, l1Ratio: f64): f64 {
  let best: f64 = 0;
  for (let j = 0; j < n; j++) {
    let s: f64 = 0;
    for (let i = 0; i < m; i++) s += f64Load(Xc, i * n + j) * f64Load(yc, i);
    if (abs(s) > best) best = abs(s);
  }
  return best / (f64(m) * l1Ratio);
}

function sigmoid(z: f64): f64 {
  if (z >= 0) return 1.0 / (1.0 + Math.exp(-z));
  const e = Math.exp(z);
  return e / (1.0 + e);
}

/**
 * Wald inference for an unpenalized binary logistic fit (statsmodels Logit):
 * cov = (Zᵀ diag(w·p(1−p)) Z)⁻¹ on Z = [1 | X]. out blocks of q: se, z, p,
 * ciLow, ciHigh (coefficient scale). Order: intercept first when present.
 * scratch: q*q*2 + q.
 */
export function logisticWaldInference(X: usize, w: usize, n: i32, p: i32, coef: usize, b0: f64, intercept: i32, alpha: f64, scratch: usize, out: usize): i32 {
  const q = p + (intercept != 0 ? 1 : 0);
  if (n < 1 || q < 1) return ERR_SHAPE;
  const H = scratch;
  const L = H + usize(q * q) * 8;
  const col = L + usize(q * q) * 8;
  for (let t = 0; t < q * q; t++) f64Store(H, t, 0);
  for (let i = 0; i < n; i++) {
    let eta = b0;
    for (let j = 0; j < p; j++) eta += f64Load(X, i * p + j) * f64Load(coef, j);
    const pr = sigmoid(eta);
    const wi = (w != 0 ? f64Load(w, i) : 1.0) * pr * (1.0 - pr);
    for (let a = 0; a < q; a++) {
      const za = intercept != 0 ? (a == 0 ? 1.0 : f64Load(X, i * p + a - 1)) : f64Load(X, i * p + a);
      for (let b = 0; b <= a; b++) {
        const zb = intercept != 0 ? (b == 0 ? 1.0 : f64Load(X, i * p + b - 1)) : f64Load(X, i * p + b);
        f64Store(H, a * q + b, f64Load(H, a * q + b) + wi * za * zb);
      }
    }
  }
  for (let a = 0; a < q; a++) for (let b = 0; b < a; b++) f64Store(H, b * q + a, f64Load(H, a * q + b));
  // Cholesky H = L Lᵀ, then diag(H⁻¹) column by column.
  for (let i = 0; i < q; i++) {
    for (let j = 0; j <= i; j++) {
      let s = f64Load(H, i * q + j);
      for (let k = 0; k < j; k++) s -= f64Load(L, i * q + k) * f64Load(L, j * q + k);
      if (i == j) {
        if (!(s > 0)) return ERR_UNDEFINED;
        f64Store(L, i * q + i, Math.sqrt(s));
      } else f64Store(L, i * q + j, s / f64Load(L, j * q + j));
    }
  }
  const zc = invNormCdf(1.0 - alpha / 2.0);
  for (let c = 0; c < q; c++) {
    // solve L v = e_c, then ‖v‖² … diag(H⁻¹)_c = Σ_k (L⁻¹)_{k c}²
    for (let i = 0; i < q; i++) {
      let s: f64 = i == c ? 1.0 : 0.0;
      for (let k = 0; k < i; k++) s -= f64Load(L, i * q + k) * f64Load(col, k);
      f64Store(col, i, s / f64Load(L, i * q + i));
    }
    // col holds column c of L⁻¹; var_c needs row c of L⁻¹ⁱ: Σ_k (L⁻¹)_{k,c}² — accumulate below.
    for (let i = 0; i < q; i++) f64Store(H, i * q + c, f64Load(col, i)); // H reused: H[i][c] = (L⁻¹)[i][c]
  }
  for (let c = 0; c < q; c++) {
    let v: f64 = 0;
    for (let k = 0; k < q; k++) {
      const l = f64Load(H, k * q + c);
      v += l * l;
    }
    const se = Math.sqrt(v);
    const beta = intercept != 0 ? (c == 0 ? b0 : f64Load(coef, c - 1)) : f64Load(coef, c);
    const z = beta / se;
    f64Store(out, c, se);
    f64Store(out, q + c, z);
    f64Store(out, 2 * q + c, 2.0 * statNormSf(abs(z)));
    f64Store(out, 3 * q + c, beta - zc * se);
    f64Store(out, 4 * q + c, beta + zc * se);
  }
  return OK;
}
