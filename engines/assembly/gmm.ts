/**
 * Gaussian Mixture Models (A-GM) — EM.
 * Reference: sklearn.mixture.GaussianMixture 1.10.0.
 *
 * Factory: n_components=1, covariance_type=full, tol=1e-3, reg_covar=1e-6,
 * max_iter=100, n_init=1, init_params=kmeans, seed=0.
 *
 * Covariance types: full | tied | diag | spherical.
 * E-step: γ_ik ∝ π_k N(x_i | μ_k, Σ_k)  (log-sum-exp normalized).
 * M-step: π_k = N_k/n; μ_k = Σ_i γ_ik x_i / N_k; Σ from weighted outer products
 *         + reg_covar on diagonal.
 * Converge when |ℓ_new − ℓ_old| < tol (mean log-likelihood).
 * Full/tied: Cholesky for log|Σ| and mahalanobis. No JS numerical fallback.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import {
  OK,
  ERR_SHAPE,
  ERR_DOMAIN,
  ERR_CONVERGENCE,
  cholesky,
} from "./kernels";
import {
  prngSelectStream,
  prngNextF64,
  STREAM_MODEL,
} from "./prng";
import {
  KMEANS_INIT_KMEANS_PP,
  KMEANS_ALG_LLOYD,
  kmeansFit,
} from "./kmeans";

export const COV_FULL: i32 = 0;
export const COV_TIED: i32 = 1;
export const COV_DIAG: i32 = 2;
export const COV_SPHERICAL: i32 = 3;

export const INIT_KMEANS: i32 = 0;
export const INIT_RANDOM: i32 = 1;

const LOG_2PI: f64 = 1.8378770664093453; // log(2π)

function logSumExpRow(row: usize, k: i32): f64 {
  let maxv = f64Load(row, 0);
  for (let j = 1; j < k; j++) {
    const v = f64Load(row, j);
    if (v > maxv) maxv = v;
  }
  let s: f64 = 0;
  for (let j = 0; j < k; j++) s += Math.exp(f64Load(row, j) - maxv);
  return maxv + Math.log(s);
}

function logDetChol(L: usize, d: i32): f64 {
  let s: f64 = 0;
  for (let i = 0; i < d; i++) s += Math.log(f64Load(L, i * d + i));
  return 2.0 * s;
}

function logPdfFull(
  x: usize,
  mean: usize,
  L: usize,
  d: i32,
  scratch: usize,
): f64 {
  // scratch[0:d) = y where L y = (x-μ); mahalanobis = ‖y‖²
  for (let j = 0; j < d; j++) {
    f64Store(scratch, j, f64Load(x, j) - f64Load(mean, j));
  }
  for (let i = 0; i < d; i++) {
    let s = f64Load(scratch, i);
    for (let j = 0; j < i; j++) s -= f64Load(L, i * d + j) * f64Load(scratch, j);
    f64Store(scratch, i, s / f64Load(L, i * d + i));
  }
  let quad: f64 = 0;
  for (let j = 0; j < d; j++) {
    const y = f64Load(scratch, j);
    quad += y * y;
  }
  return -0.5 * (f64(d) * LOG_2PI + logDetChol(L, d) + quad);
}

function logPdfDiag(x: usize, mean: usize, varRow: usize, d: i32): f64 {
  let quad: f64 = 0;
  let logDet: f64 = 0;
  for (let j = 0; j < d; j++) {
    const v = f64Load(varRow, j);
    const diff = f64Load(x, j) - f64Load(mean, j);
    quad += (diff * diff) / v;
    logDet += Math.log(v);
  }
  return -0.5 * (f64(d) * LOG_2PI + logDet + quad);
}

function logPdfSpherical(x: usize, mean: usize, variance: f64, d: i32): f64 {
  let quad: f64 = 0;
  for (let j = 0; j < d; j++) {
    const diff = f64Load(x, j) - f64Load(mean, j);
    quad += diff * diff;
  }
  return -0.5 * (f64(d) * LOG_2PI + f64(d) * Math.log(variance) + quad / variance);
}

function estimateFromResp(
  X: usize,
  n: i32,
  d: i32,
  k: i32,
  covType: i32,
  regCovar: f64,
  resp: usize,
  weights: usize,
  means: usize,
  cov: usize,
  nk: usize,
): i32 {
  for (let c = 0; c < k; c++) {
    let s: f64 = 0;
    for (let i = 0; i < n; i++) s += f64Load(resp, i * k + c);
    if (s <= 0) return ERR_DOMAIN;
    f64Store(nk, c, s);
    f64Store(weights, c, s / f64(n));
    for (let j = 0; j < d; j++) {
      let m: f64 = 0;
      for (let i = 0; i < n; i++) {
        m += f64Load(resp, i * k + c) * f64Load(X, i * d + j);
      }
      f64Store(means, c * d + j, m / s);
    }
  }

  if (covType == COV_SPHERICAL) {
    for (let c = 0; c < k; c++) {
      let q: f64 = 0;
      const s = f64Load(nk, c);
      for (let i = 0; i < n; i++) {
        const r = f64Load(resp, i * k + c);
        for (let j = 0; j < d; j++) {
          const diff = f64Load(X, i * d + j) - f64Load(means, c * d + j);
          q += r * diff * diff;
        }
      }
      f64Store(cov, c, q / (s * f64(d)) + regCovar);
    }
  } else if (covType == COV_DIAG) {
    for (let c = 0; c < k; c++) {
      const s = f64Load(nk, c);
      for (let j = 0; j < d; j++) {
        let q: f64 = 0;
        for (let i = 0; i < n; i++) {
          const diff = f64Load(X, i * d + j) - f64Load(means, c * d + j);
          q += f64Load(resp, i * k + c) * diff * diff;
        }
        f64Store(cov, c * d + j, q / s + regCovar);
      }
    }
  } else if (covType == COV_TIED) {
    for (let a = 0; a < d * d; a++) f64Store(cov, a, 0);
    for (let c = 0; c < k; c++) {
      for (let i = 0; i < n; i++) {
        const r = f64Load(resp, i * k + c);
        for (let a = 0; a < d; a++) {
          const da = f64Load(X, i * d + a) - f64Load(means, c * d + a);
          for (let b = 0; b < d; b++) {
            const db = f64Load(X, i * d + b) - f64Load(means, c * d + b);
            f64Store(cov, a * d + b, f64Load(cov, a * d + b) + r * da * db);
          }
        }
      }
    }
    for (let a = 0; a < d * d; a++) f64Store(cov, a, f64Load(cov, a) / f64(n));
    for (let j = 0; j < d; j++) {
      f64Store(cov, j * d + j, f64Load(cov, j * d + j) + regCovar);
    }
  } else {
    // full
    for (let c = 0; c < k; c++) {
      const base = cov + usize(c * d * d) * 8;
      for (let a = 0; a < d * d; a++) f64Store(base, a, 0);
      const s = f64Load(nk, c);
      for (let i = 0; i < n; i++) {
        const r = f64Load(resp, i * k + c);
        for (let a = 0; a < d; a++) {
          const da = f64Load(X, i * d + a) - f64Load(means, c * d + a);
          for (let b = 0; b < d; b++) {
            const db = f64Load(X, i * d + b) - f64Load(means, c * d + b);
            f64Store(base, a * d + b, f64Load(base, a * d + b) + r * da * db);
          }
        }
      }
      for (let a = 0; a < d * d; a++) f64Store(base, a, f64Load(base, a) / s);
      for (let j = 0; j < d; j++) {
        f64Store(base, j * d + j, f64Load(base, j * d + j) + regCovar);
      }
    }
  }
  return OK;
}

function eStep(
  X: usize,
  n: i32,
  d: i32,
  k: i32,
  covType: i32,
  weights: usize,
  means: usize,
  cov: usize,
  chol: usize,
  resp: usize,
  scratch: usize,
): f64 {
  // Build Cholesky for full/tied
  if (covType == COV_FULL) {
    for (let c = 0; c < k; c++) {
      const A = cov + usize(c * d * d) * 8;
      const L = chol + usize(c * d * d) * 8;
      const rc = cholesky(A, d, L);
      if (rc != OK) return -Infinity;
    }
  } else if (covType == COV_TIED) {
    const rc = cholesky(cov, d, chol);
    if (rc != OK) return -Infinity;
  }

  let ll: f64 = 0;
  for (let i = 0; i < n; i++) {
    const x = X + usize(i * d) * 8;
    const row = resp + usize(i * k) * 8;
    for (let c = 0; c < k; c++) {
      const mean = means + usize(c * d) * 8;
      let logp: f64;
      if (covType == COV_FULL) {
        const L = chol + usize(c * d * d) * 8;
        logp = logPdfFull(x, mean, L, d, scratch);
      } else if (covType == COV_TIED) {
        logp = logPdfFull(x, mean, chol, d, scratch);
      } else if (covType == COV_DIAG) {
        logp = logPdfDiag(x, mean, cov + usize(c * d) * 8, d);
      } else {
        logp = logPdfSpherical(x, mean, f64Load(cov, c), d);
      }
      f64Store(row, c, Math.log(f64Load(weights, c)) + logp);
    }
    const lse = logSumExpRow(row, k);
    ll += lse;
    for (let c = 0; c < k; c++) {
      f64Store(row, c, Math.exp(f64Load(row, c) - lse));
    }
  }
  return ll / f64(n);
}

function initParams(
  X: usize,
  n: i32,
  d: i32,
  k: i32,
  covType: i32,
  regCovar: f64,
  initMethod: i32,
  weights: usize,
  means: usize,
  cov: usize,
  resp: usize,
  nk: usize,
  kmScratch: usize,
): i32 {
  if (initMethod == INIT_KMEANS) {
    const centers = kmScratch;
    const labels = centers + usize(k * d) * 8;
    const inertia = labels + usize(n) * 4;
    const nIter = inertia + 8;
    const scratch = nIter + 8;
    const rc = kmeansFit(
      X,
      n,
      d,
      k,
      KMEANS_INIT_KMEANS_PP,
      1,
      300,
      1e-4,
      KMEANS_ALG_LLOYD,
      scratch,
      centers,
      labels,
      inertia,
      nIter,
    );
    if (rc != OK) return rc;
    for (let c = 0; c < k; c++) {
      for (let j = 0; j < d; j++) {
        f64Store(means, c * d + j, f64Load(centers, c * d + j));
      }
    }
    // Hard responsibilities from labels
    for (let i = 0; i < n; i++) {
      const lab = i32Load(labels, i);
      for (let c = 0; c < k; c++) {
        f64Store(resp, i * k + c, c == lab ? 1.0 : 0.0);
      }
    }
  } else {
    // Random responsibilities then M-step
    for (let i = 0; i < n; i++) {
      let s: f64 = 0;
      for (let c = 0; c < k; c++) {
        const u = prngNextF64() + 1e-8;
        f64Store(resp, i * k + c, u);
        s += u;
      }
      for (let c = 0; c < k; c++) {
        f64Store(resp, i * k + c, f64Load(resp, i * k + c) / s);
      }
    }
  }
  return estimateFromResp(X, n, d, k, covType, regCovar, resp, weights, means, cov, nk);
}

/**
 * Fit GMM.
 * resp: n×k; weights: k; means: k×d;
 * cov: full k·d·d | tied d·d | diag k·d | spherical k
 * chol: same layout as full/tied working Cholesky
 * scratch: ≥ 2d f64
 * kmScratch: for kmeans init (see kmeansFit)
 * outLl, outNIter: scalars
 */
export function gmmFit(
  X: usize,
  n: i32,
  d: i32,
  k: i32,
  covType: i32,
  tol: f64,
  regCovar: f64,
  maxIter: i32,
  nInit: i32,
  initMethod: i32,
  resp: usize,
  weights: usize,
  means: usize,
  cov: usize,
  chol: usize,
  nk: usize,
  scratch: usize,
  kmScratch: usize,
  bestBuf: usize,
  outLl: usize,
  outNIter: usize,
  outConverged: usize,
): i32 {
  if (n < 1 || d < 1 || k < 1) return ERR_SHAPE;
  if (k > n) return ERR_DOMAIN;
  if (covType < 0 || covType > 3) return ERR_DOMAIN;
  if (maxIter < 1 || !(tol >= 0) || !(regCovar >= 0)) return ERR_DOMAIN;
  if (nInit < 1) return ERR_DOMAIN;

  prngSelectStream(STREAM_MODEL);

  let covN = k;
  if (covType == COV_FULL) covN = k * d * d;
  else if (covType == COV_TIED) covN = d * d;
  else if (covType == COV_DIAG) covN = k * d;

  let bestLl: f64 = -Infinity;
  let bestIter: i32 = 0;
  let bestConv: i32 = 0;

  for (let trial = 0; trial < nInit; trial++) {
    const irc = initParams(
      X,
      n,
      d,
      k,
      covType,
      regCovar,
      initMethod,
      weights,
      means,
      cov,
      resp,
      nk,
      kmScratch,
    );
    if (irc != OK) continue;

    let prevLl: f64 = -Infinity;
    let nIter = 0;
    let converged = 0;
    for (let iter = 0; iter < maxIter; iter++) {
      nIter = iter + 1;
      const ll = eStep(
        X,
        n,
        d,
        k,
        covType,
        weights,
        means,
        cov,
        chol,
        resp,
        scratch,
      );
      if (!isFinite(ll)) break;
      const mrc = estimateFromResp(
        X,
        n,
        d,
        k,
        covType,
        regCovar,
        resp,
        weights,
        means,
        cov,
        nk,
      );
      if (mrc != OK) break;
      if (Math.abs(ll - prevLl) < tol) {
        converged = 1;
        prevLl = ll;
        break;
      }
      prevLl = ll;
    }
    const finalLl = eStep(
      X,
      n,
      d,
      k,
      covType,
      weights,
      means,
      cov,
      chol,
      resp,
      scratch,
    );
    if (finalLl > bestLl) {
      bestLl = finalLl;
      bestIter = nIter;
      bestConv = converged;
      const bestW = bestBuf;
      const bestM = bestW + usize(k) * 8;
      const bestC = bestM + usize(k * d) * 8;
      const bestR = bestC + usize(covN) * 8;
      for (let i = 0; i < k; i++) f64Store(bestW, i, f64Load(weights, i));
      for (let i = 0; i < k * d; i++) f64Store(bestM, i, f64Load(means, i));
      for (let i = 0; i < covN; i++) f64Store(bestC, i, f64Load(cov, i));
      for (let i = 0; i < n * k; i++) f64Store(bestR, i, f64Load(resp, i));
    }
  }

  if (!isFinite(bestLl)) return ERR_CONVERGENCE;

  {
    const bestW = bestBuf;
    const bestM = bestW + usize(k) * 8;
    const bestC = bestM + usize(k * d) * 8;
    const bestR = bestC + usize(covN) * 8;
    for (let i = 0; i < k; i++) f64Store(weights, i, f64Load(bestW, i));
    for (let i = 0; i < k * d; i++) f64Store(means, i, f64Load(bestM, i));
    for (let i = 0; i < covN; i++) f64Store(cov, i, f64Load(bestC, i));
    for (let i = 0; i < n * k; i++) f64Store(resp, i, f64Load(bestR, i));
  }

  f64Store(outLl, 0, bestLl);
  f64Store(outNIter, 0, f64(bestIter));
  i32Store(outConverged, 0, bestConv);
  return OK;
}

export function gmmPredict(
  X: usize,
  n: i32,
  d: i32,
  k: i32,
  covType: i32,
  weights: usize,
  means: usize,
  cov: usize,
  chol: usize,
  scratch: usize,
  logProb: usize,
  outLabels: usize,
  outProba: usize,
): i32 {
  if (n < 0 || d < 1 || k < 1) return ERR_SHAPE;

  if (covType == COV_FULL) {
    for (let c = 0; c < k; c++) {
      const rc = cholesky(
        cov + usize(c * d * d) * 8,
        d,
        chol + usize(c * d * d) * 8,
      );
      if (rc != OK) return rc;
    }
  } else if (covType == COV_TIED) {
    const rc = cholesky(cov, d, chol);
    if (rc != OK) return rc;
  }

  for (let i = 0; i < n; i++) {
    const x = X + usize(i * d) * 8;
    const row = logProb + usize(i * k) * 8;
    for (let c = 0; c < k; c++) {
      const mean = means + usize(c * d) * 8;
      let logp: f64;
      if (covType == COV_FULL) {
        logp = logPdfFull(x, mean, chol + usize(c * d * d) * 8, d, scratch);
      } else if (covType == COV_TIED) {
        logp = logPdfFull(x, mean, chol, d, scratch);
      } else if (covType == COV_DIAG) {
        logp = logPdfDiag(x, mean, cov + usize(c * d) * 8, d);
      } else {
        logp = logPdfSpherical(x, mean, f64Load(cov, c), d);
      }
      f64Store(row, c, Math.log(f64Load(weights, c)) + logp);
    }
    const lse = logSumExpRow(row, k);
    let best = 0;
    let bestP = -1.0;
    for (let c = 0; c < k; c++) {
      const p = Math.exp(f64Load(row, c) - lse);
      if (outProba != 0) f64Store(outProba, i * k + c, p);
      if (p > bestP) {
        bestP = p;
        best = c;
      }
    }
    i32Store(outLabels, i, best);
  }
  return OK;
}
