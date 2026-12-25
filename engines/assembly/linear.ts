/**
 * Closed-form Linear Regression and Ridge (A-LR, A-RI, F-20).
 * Reference: scikit-learn 1.10.0 LinearRegression / Ridge (solver=svd).
 * Objective OLS: min ||y − Xw||². Ridge: ||y − Xw||² + α||w||² (intercept unpenalized).
 * Rank cutoff (OLS): σ_i ≤ tol · max(m,n) · σ_max treated as zero. Factory tol = eps
 * (scikit-learn: scipy lstsq cond = max(m,n)·eps).
 * positive=true (NNLS) is not implemented here.
 */

import { f64Load, f64Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, ERR_EMPTY, svdThin } from "./kernels";

export const ERR_RANK: i32 = -21;

/**
 * Weighted mean of a column (or vector). weights may be null (ptr=0) → uniform.
 */
function weightedMean(
  values: usize,
  n: i32,
  stride: i32,
  offset: i32,
  weights: usize,
  outPtr: usize,
): i32 {
  if (n <= 0) return ERR_EMPTY;
  if (weights == 0) {
    let sum: f64 = 0;
    let c: f64 = 0;
    for (let i = 0; i < n; i++) {
      const v = f64Load(values, i * stride + offset);
      const t = sum + v;
      if (abs(sum) >= abs(v)) c += sum - t + v;
      else c += v - t + sum;
      sum = t;
    }
    f64Store(outPtr, 0, (sum + c) / f64(n));
    return OK;
  }
  let wsum: f64 = 0;
  let wc: f64 = 0;
  let sum: f64 = 0;
  let c: f64 = 0;
  for (let i = 0; i < n; i++) {
    const w = f64Load(weights, i);
    if (!(w >= 0) || !isFinite(w)) return ERR_DOMAIN;
    const v = f64Load(values, i * stride + offset) * w;
    const t = sum + v;
    if (abs(sum) >= abs(v)) c += sum - t + v;
    else c += v - t + sum;
    sum = t;
    const tw = wsum + w;
    if (abs(wsum) >= abs(w)) wc += wsum - tw + w;
    else wc += w - tw + wsum;
    wsum = tw;
  }
  wsum += wc;
  if (wsum == 0) return ERR_DOMAIN;
  f64Store(outPtr, 0, (sum + c) / wsum);
  return OK;
}

/**
 * Fit OLS or Ridge via SVD.
 *
 * X: m×n row-major. y: m. sampleWeights: m or 0 for none.
 * fitIntercept: 1/0. alpha: 0 → OLS, >0 → Ridge.
 * tol: OLS singular cutoff factor (factory eps = 2.22e-16). Ridge uses soft filter s/(s²+α).
 *
 * scratch must hold at least:
 *   m*n + m + n + n + m*n + n*n + n  f64
 *   (Xwork, ywork, xMean, coef/tmp, U, Vt, S) — host allocates ≥ (2*m*n + m + 3*n + n*n) * 8
 *
 * Writes: coef[n], intercept (single f64), rank (i32 as f64 in outRank).
 */
export function linearFitSvd(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  sampleWeights: usize,
  fitIntercept: i32,
  alpha: f64,
  tol: f64,
  scratch: usize,
  outCoef: usize,
  outIntercept: usize,
  outRank: usize,
): i32 {
  if (m <= 0 || n <= 0) return ERR_SHAPE;
  if (!(alpha >= 0) || !isFinite(alpha)) return ERR_DOMAIN;
  if (!(tol > 0) || !isFinite(tol)) return ERR_DOMAIN;
  if (sampleWeights != 0) {
    let any = false;
    for (let i = 0; i < m; i++) {
      const w = f64Load(sampleWeights, i);
      if (!(w >= 0) || !isFinite(w)) return ERR_DOMAIN;
      if (w > 0) any = true;
    }
    if (!any) return ERR_DOMAIN;
  }

  // Layout scratch
  const Xwork = scratch;
  const ywork = scratch + usize(m * n) * 8;
  const xMean = ywork + usize(m) * 8;
  const yMeanPtr = xMean + usize(n) * 8;
  const U = yMeanPtr + 8;
  // After centering we need SVD buffers sized for the thin side.
  // Use max(m,n) carefully — svdThin requires first dim >= second.

  let yMean: f64 = 0;
  if (fitIntercept != 0) {
    const rcY = weightedMean(y, m, 1, 0, sampleWeights, yMeanPtr);
    if (rcY != OK) return rcY;
    yMean = f64Load(yMeanPtr, 0);
    for (let j = 0; j < n; j++) {
      const rc = weightedMean(X, m, n, j, sampleWeights, xMean + usize(j) * 8);
      if (rc != OK) return rc;
    }
  } else {
    yMean = 0;
    for (let j = 0; j < n; j++) f64Store(xMean, j, 0);
  }

  // Build weighted centered design into Xwork / ywork
  for (let i = 0; i < m; i++) {
    let sw: f64 = 1;
    if (sampleWeights != 0) sw = sqrt(f64Load(sampleWeights, i));
    f64Store(ywork, i, (f64Load(y, i) - yMean) * sw);
    for (let j = 0; j < n; j++) {
      const xij = f64Load(X, i * n + j) - f64Load(xMean, j);
      f64Store(Xwork, i * n + j, xij * sw);
    }
  }

  // Solve min ||Xw - y|| via SVD (and Ridge damping).
  // Case m >= n: thin SVD of Xwork (m×n).
  // Case m < n: thin SVD of Xwork^T (n×m), minimum-norm / ridge dual form.

  if (m >= n) {
    const Vt = U + usize(m * n) * 8;
    const S = Vt + usize(n * n) * 8;
    // Copy Xwork for SVD (svdThin reads A while writing U/Vt)
    // A is already in Xwork; svdThin uses A in place for reads only.
    const rc = svdThin(Xwork, m, n, U, S, Vt, 64);
    if (rc != OK) return rc;

    const sMax = f64Load(S, 0);
    const cutoff = alpha == 0 ? tol * f64(m > n ? m : n) * sMax : 0.0;
    let rank: i32 = 0;

    // coef = V * diag(d) * (U^T y) with d_i = s_i / (s_i² + alpha) or 1/s for OLS
    // First compute UTy into yMeanPtr reused as n-vector at S+n
    const UTy = S + usize(n) * 8;
    for (let j = 0; j < n; j++) {
      let sum: f64 = 0;
      for (let i = 0; i < m; i++) {
        sum += f64Load(U, i * n + j) * f64Load(ywork, i);
      }
      f64Store(UTy, j, sum);
    }

    for (let j = 0; j < n; j++) f64Store(outCoef, j, 0);

    for (let j = 0; j < n; j++) {
      const s = f64Load(S, j);
      let d: f64;
      if (alpha == 0) {
        if (s <= cutoff) continue;
        d = 1.0 / s;
        rank++;
      } else {
        if (s == 0) continue;
        d = s / (s * s + alpha);
        if (s > 1e-15) rank++;
      }
      const scale = d * f64Load(UTy, j);
      // V column j is Vt row j
      for (let i = 0; i < n; i++) {
        f64Store(
          outCoef,
          i,
          f64Load(outCoef, i) + f64Load(Vt, j * n + i) * scale,
        );
      }
    }
    f64Store(outRank, 0, f64(rank));
  } else {
    // Wide: SVD of X^T (n × m)
    const XT = U; // n*m
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        f64Store(XT, j * m + i, f64Load(Xwork, i * n + j));
      }
    }
    const U2 = XT + usize(n * m) * 8; // n×m thin U of XT? svdThin(XT,n,m) → U n×m, S m, Vt m×m
    const Vt2 = U2 + usize(n * m) * 8;
    const S2 = Vt2 + usize(m * m) * 8;
    const rc = svdThin(XT, n, m, U2, S2, Vt2, 64);
    if (rc != OK) return rc;
    // X = Vt2^T * diag(S) * U2^T  wait: XT = U2 S Vt2 ⇒ X = Vt2^T S U2^T
    // So U_X = Vt2^T (m×m), S same, V_X = U2 (n×m)
    const sMax = f64Load(S2, 0);
    const cutoff = alpha == 0 ? tol * f64(n > m ? n : m) * sMax : 0.0;
    let rank: i32 = 0;

    // UTy where U_X = Vt2^T → (U^T y)_j = row j of Vt2 · y = sum_k Vt2[j,k] y[k]
    const UTy = S2 + usize(m) * 8;
    for (let j = 0; j < m; j++) {
      let sum: f64 = 0;
      for (let k = 0; k < m; k++) {
        sum += f64Load(Vt2, j * m + k) * f64Load(ywork, k);
      }
      f64Store(UTy, j, sum);
    }

    for (let i = 0; i < n; i++) f64Store(outCoef, i, 0);
    for (let j = 0; j < m; j++) {
      const s = f64Load(S2, j);
      let d: f64;
      if (alpha == 0) {
        if (s <= cutoff) continue;
        d = 1.0 / s;
        rank++;
      } else {
        if (s == 0) continue;
        d = s / (s * s + alpha);
        if (s > 1e-15) rank++;
      }
      const scale = d * f64Load(UTy, j);
      // V_X column j = U2 column j
      for (let i = 0; i < n; i++) {
        f64Store(
          outCoef,
          i,
          f64Load(outCoef, i) + f64Load(U2, i * m + j) * scale,
        );
      }
    }
    f64Store(outRank, 0, f64(rank));
  }

  if (fitIntercept != 0) {
    let intercept = yMean;
    for (let j = 0; j < n; j++) {
      intercept -= f64Load(xMean, j) * f64Load(outCoef, j);
    }
    f64Store(outIntercept, 0, intercept);
  } else {
    f64Store(outIntercept, 0, 0);
  }
  return OK;
}

/** Predict: ŷ = X coef + intercept. X m×n, coef n. */
export function linearPredict(
  X: usize,
  coef: usize,
  intercept: f64,
  m: i32,
  n: i32,
  out: usize,
): i32 {
  if (m < 0 || n <= 0) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    let sum: f64 = intercept;
    for (let j = 0; j < n; j++) {
      sum += f64Load(X, i * n + j) * f64Load(coef, j);
    }
    f64Store(out, i, sum);
  }
  return OK;
}


/**
 * f64 cells of scratch `linearFitSvd` needs for an m×n problem (both the tall
 * and the wide branch): 3mn + k² + 4(m + n) + 64 with k = min(m, n).
 * Never m² when m > n (the former host estimate allocated m² cells).
 */
export function linearScratchCells(m: i32, n: i32): i32 {
  const k = m < n ? m : n;
  return 3 * m * n + k * k + 4 * (m + n) + 64;
}
