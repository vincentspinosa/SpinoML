/**
 * Lasso / Elastic Net via coordinate descent + dual-gap stopping (A-LA / A-EN).
 * Reference: sklearn.linear_model Lasso / ElasticNet 1.10.0 (`_cd_fast`).
 *
 * CD minimizes (on centered data when fit_intercept):
 *   (1/2)||y − Xw||² + α_cd ||w||₁ + (β_cd/2)||w||²
 * where α_cd = alpha·l1_ratio·n, β_cd = alpha·(1−l1_ratio)·n
 * (equivalent to sklearn's (1/(2n))||·||² + α ρ ||w||₁ + α(1−ρ)/2 ||w||²).
 *
 * Soft-threshold update:
 *   tmp = Xⱼ·R + wⱼ‖Xⱼ‖²
 *   if positive and tmp < 0: wⱼ ← 0
 *   else: wⱼ ← sign(tmp)·max(|tmp|−α_cd, 0) / (‖Xⱼ‖² + β_cd)
 *
 * selection=cyclic: j = 0..n-1 each sweep.
 * selection=random: n draws with replacement via xoshiro STREAM_MODEL
 *   (sklearn uses rand_r — seed identity deferred).
 *
 * Dual gap (sklearn formulation A): XtA = XᵀR − β_cd w,
 *   dual_norm = max_j XtA_j if positive else ‖XtA‖_∞
 *   scale = min(1, α_cd / dual_norm) when dual_norm > α_cd
 * Stop when gap < tol·‖y‖² (and coeff-change screen).
 *
 * Factory: alpha=1.0, l1_ratio=0.5 (EN), tol=1e-4, max_iter=1000,
 * selection=cyclic, fit_intercept=true, positive=false.
 * No JS numerical fallback.
 */

import { f64Load, f64Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, ERR_CONVERGENCE } from "./kernels";
import {
  STREAM_MODEL,
  prngSelectStream,
  prngNextBounded,
} from "./prng";

export const ENET_SELECTION_CYCLIC: i32 = 0;
export const ENET_SELECTION_RANDOM: i32 = 1;

function softThresh(z: f64, thresh: f64): f64 {
  if (z > thresh) return z - thresh;
  if (z < -thresh) return z + thresh;
  return 0;
}

/**
 * Coordinate descent Elastic Net / Lasso.
 * X,y already centered if fit_intercept (host centers).
 * selection: 0=cyclic, 1=random. positive: 0/1.
 * Host seeds PRNG before random fits. outCoef[n], outGap, outNIter, outTolUsed.
 */
export function enetFitCd(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  alpha: f64,
  l1Ratio: f64,
  tol: f64,
  maxIter: i32,
  selection: i32,
  positive: i32,
  coef: usize,
  residual: usize,
  normCols: usize,
  xtA: usize,
  outGap: usize,
  outNIter: usize,
  outTolUsed: usize,
): i32 {
  if (m < 1 || n < 1) return ERR_SHAPE;
  if (!(alpha >= 0) || !(l1Ratio >= 0) || l1Ratio > 1) return ERR_DOMAIN;
  if (!(tol > 0) || maxIter < 1) return ERR_DOMAIN;
  if (selection != ENET_SELECTION_CYCLIC && selection != ENET_SELECTION_RANDOM) {
    return ERR_DOMAIN;
  }

  if (selection == ENET_SELECTION_RANDOM) {
    prngSelectStream(STREAM_MODEL);
  }

  const l1Reg = alpha * l1Ratio * f64(m);
  const l2Reg = alpha * (1.0 - l1Ratio) * f64(m);

  // Column norms ||Xⱼ||²
  for (let j = 0; j < n; j++) {
    let s: f64 = 0;
    for (let i = 0; i < m; i++) {
      const v = f64Load(X, i * n + j);
      s += v * v;
    }
    f64Store(normCols, j, s);
  }

  // R = y - X w (w starts at coef, typically 0)
  for (let i = 0; i < m; i++) {
    let pred: f64 = 0;
    for (let j = 0; j < n; j++) {
      pred += f64Load(X, i * n + j) * f64Load(coef, j);
    }
    f64Store(residual, i, f64Load(y, i) - pred);
  }

  let yNorm2: f64 = 0;
  for (let i = 0; i < m; i++) {
    const yi = f64Load(y, i);
    yNorm2 += yi * yi;
  }
  const dWTol = tol;
  let tolGap = tol * yNorm2;
  if (tolGap == 0) tolGap = tol;

  let gap: f64 = tolGap + 1.0;
  let nIter = 0;

  for (let iter = 0; iter < maxIter; iter++) {
    nIter = iter + 1;
    let wMax: f64 = 0;
    let dWMax: f64 = 0;

    for (let fIter = 0; fIter < n; fIter++) {
      let j = fIter;
      if (selection == ENET_SELECTION_RANDOM) {
        j = i32(prngNextBounded(u64(n)));
      }

      const norm = f64Load(normCols, j);
      if (norm == 0) continue;

      const wOld = f64Load(coef, j);

      // tmp = Xⱼ·R + w_old·‖Xⱼ‖²  (sklearn; equivalent to residual without j)
      let tmp: f64 = 0;
      for (let i = 0; i < m; i++) {
        tmp += f64Load(X, i * n + j) * f64Load(residual, i);
      }
      tmp += wOld * norm;

      let wNew: f64;
      if (positive != 0 && tmp < 0) {
        wNew = 0;
      } else {
        wNew = softThresh(tmp, l1Reg) / (norm + l2Reg);
      }
      f64Store(coef, j, wNew);

      if (wNew != wOld) {
        const delta = wOld - wNew; // R += (wOld - wNew) Xⱼ
        for (let i = 0; i < m; i++) {
          f64Store(
            residual,
            i,
            f64Load(residual, i) + delta * f64Load(X, i * n + j),
          );
        }
      }

      const dW = abs(wNew - wOld);
      if (dW > dWMax) dWMax = dW;
      const aw = abs(wNew);
      if (aw > wMax) wMax = aw;
    }

    if (wMax == 0 || dWMax / wMax <= dWTol || iter == maxIter - 1) {
      // Dual gap check
      for (let j = 0; j < n; j++) {
        let xtR: f64 = 0;
        for (let i = 0; i < m; i++) {
          xtR += f64Load(X, i * n + j) * f64Load(residual, i);
        }
        f64Store(xtA, j, xtR - l2Reg * f64Load(coef, j));
      }

      let dualNorm: f64;
      if (positive != 0) {
        // One-sided: max_j XtA_j (not ‖·‖_∞)
        dualNorm = f64Load(xtA, 0);
        for (let j = 1; j < n; j++) {
          const a = f64Load(xtA, j);
          if (a > dualNorm) dualNorm = a;
        }
      } else {
        dualNorm = 0;
        for (let j = 0; j < n; j++) {
          const a = abs(f64Load(xtA, j));
          if (a > dualNorm) dualNorm = a;
        }
      }

      let RNorm2: f64 = 0;
      let Ry: f64 = 0;
      for (let i = 0; i < m; i++) {
        const r = f64Load(residual, i);
        RNorm2 += r * r;
        Ry += r * f64Load(y, i);
      }

      let wNorm2: f64 = 0;
      let l1Norm: f64 = 0;
      for (let j = 0; j < n; j++) {
        const w = f64Load(coef, j);
        wNorm2 += w * w;
        l1Norm += abs(w);
      }

      let constS: f64 = 1.0;
      if (dualNorm > l1Reg && l1Reg > 0) {
        constS = l1Reg / dualNorm;
        const ANorm2 = RNorm2 * constS * constS;
        gap = 0.5 * (RNorm2 + ANorm2);
      } else {
        gap = RNorm2;
      }
      gap +=
        l1Reg * l1Norm -
        constS * Ry +
        0.5 * l2Reg * (1.0 + constS * constS) * wNorm2;

      if (gap < tolGap) break;
    }
  }

  f64Store(outGap, 0, gap);
  f64Store(outNIter, 0, f64(nIter));
  f64Store(outTolUsed, 0, tolGap);
  if (gap >= tolGap && nIter >= maxIter) return ERR_CONVERGENCE;
  return OK;
}
