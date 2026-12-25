/**
 * Linear SVC / SVR — LIBLINEAR dual coordinate descent (A-SVC / A-SVR).
 *
 * Locked subset (sklearn 1.10.0 LinearSVC / LinearSVR dual path):
 *   kernel = linear only (RBF / poly / sigmoid / SMO-libsvm deferred)
 *   SVC loss = squared_hinge → L2R_L2LOSS_SVC_DUAL (Hsieh et al., ICML 2008)
 *   SVR loss = epsilon_insensitive → L2R_L1LOSS_SVR_DUAL (Ho & Lin, JMLR 2012)
 *   multi_class = ovr; fit_intercept via synthetic feature (=1), also L2-penalized
 *
 * SVC dual (L2-loss, labels y_i ∈ {±1}):
 *   min_α  ½ αᵀ (Q+D) α − eᵀα   s.t. α_i ≥ 0
 *   Q_ij = y_i y_j x_iᵀ x_j ,  D_ii = 1/(2C),  w = Σ_i α_i y_i x_i
 *   G = y_i wᵀx_i − 1 + D_ii α_i
 *   α_i ← max(α_i − G / Q̄_ii, 0);  w ← w + (Δα) y_i x_i
 *
 * SVR dual (L1 ε-insensitive, β_i ∈ [−C, C]):
 *   G = −y_i + wᵀx_i ;  H = ‖x_i‖²
 *   Gp=G+ε, Gn=G−ε; Newton step on β then clip; w ← w + (Δβ) x_i
 *
 * No JS numerical fallback. PRNG (model stream) shuffles coordinates like LIBLINEAR.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, ERR_CONVERGENCE } from "./kernels";
import { prngNextBounded, prngIsSeeded } from "./prng";

/** loss=hinge (L1-loss SVC dual); not factory-default but supported. */
export const SVC_LOSS_HINGE: i32 = 0;
/** loss=squared_hinge (L2-loss SVC dual) — LinearSVC factory default. */
export const SVC_LOSS_SQUARED_HINGE: i32 = 1;

const INF: f64 = 1.0e30;

@inline
function rowDotW(
  X: usize,
  row: i32,
  n: i32,
  w: usize,
  fitIntercept: i32,
): f64 {
  let s: f64 = 0;
  const base = row * n;
  for (let j = 0; j < n; j++) s += f64Load(X, base + j) * f64Load(w, j);
  if (fitIntercept != 0) s += f64Load(w, n);
  return s;
}

@inline
function rowNormSq(X: usize, row: i32, n: i32, fitIntercept: i32): f64 {
  let s: f64 = 0;
  const base = row * n;
  for (let j = 0; j < n; j++) {
    const v = f64Load(X, base + j);
    s += v * v;
  }
  if (fitIntercept != 0) s += 1.0;
  return s;
}

@inline
function axpyRow(
  X: usize,
  row: i32,
  n: i32,
  scale: f64,
  w: usize,
  fitIntercept: i32,
): void {
  const base = row * n;
  for (let j = 0; j < n; j++) {
    f64Store(w, j, f64Load(w, j) + scale * f64Load(X, base + j));
  }
  if (fitIntercept != 0) {
    f64Store(w, n, f64Load(w, n) + scale);
  }
}

/**
 * Binary linear SVC dual CD.
 * y must be ±1. coef[n]; intercept scalar.
 * scratch: alpha[m] + QD[m] + w[n+1] + index[m] (i32)  — host sizes ≥ that.
 */
export function svcFitBinary(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  C: f64,
  loss: i32,
  fitIntercept: i32,
  tol: f64,
  maxIter: i32,
  coef: usize,
  outIntercept: usize,
  scratch: usize,
  outNIter: usize,
): i32 {
  if (m < 1 || n < 1) return ERR_SHAPE;
  if (!(C > 0) || !(tol > 0) || maxIter < 1) return ERR_DOMAIN;
  if (loss != SVC_LOSS_HINGE && loss != SVC_LOSS_SQUARED_HINGE) return ERR_DOMAIN;
  if (prngIsSeeded() == 0) return ERR_DOMAIN;

  const wDim = fitIntercept != 0 ? n + 1 : n;
  const alpha = scratch;
  const QD = alpha + usize(m) * 8;
  const w = QD + usize(m) * 8;
  const index = w + usize(wDim) * 8;

  const diag: f64 = loss == SVC_LOSS_SQUARED_HINGE ? 0.5 / C : 0.0;
  const upper: f64 = loss == SVC_LOSS_HINGE ? C : INF;

  for (let i = 0; i < m; i++) {
    f64Store(alpha, i, 0);
    f64Store(QD, i, rowNormSq(X, i, n, fitIntercept) + diag);
    i32Store(index, i, i);
  }
  for (let j = 0; j < wDim; j++) f64Store(w, j, 0);

  let activeSize = m;
  let PGmaxOld: f64 = INF;
  let PGminOld: f64 = -INF;
  let nIter = 0;
  let converged = false;

  while (nIter < maxIter) {
    let PGmaxNew: f64 = -INF;
    let PGminNew: f64 = INF;

    // Fisher–Yates partial shuffle of active indices (LIBLINEAR style)
    for (let i = 0; i < activeSize; i++) {
      const j = i + i32(prngNextBounded(u64(activeSize - i)));
      const tmp = i32Load(index, i);
      i32Store(index, i, i32Load(index, j));
      i32Store(index, j, tmp);
    }

    for (let s = 0; s < activeSize; s++) {
      const i = i32Load(index, s);
      const yi = f64Load(y, i);
      const G =
        yi * rowDotW(X, i, n, w, fitIntercept) - 1.0 + diag * f64Load(alpha, i);

      let PG: f64 = 0;
      const ai = f64Load(alpha, i);
      if (ai == 0.0) {
        if (G > PGmaxOld) {
          activeSize--;
          i32Store(index, s, i32Load(index, activeSize));
          i32Store(index, activeSize, i);
          s--;
          continue;
        } else if (G < 0) {
          PG = G;
        }
      } else if (ai >= upper) {
        if (G < PGminOld) {
          activeSize--;
          i32Store(index, s, i32Load(index, activeSize));
          i32Store(index, activeSize, i);
          s--;
          continue;
        } else if (G > 0) {
          PG = G;
        }
      } else {
        PG = G;
      }

      if (PG > PGmaxNew) PGmaxNew = PG;
      if (PG < PGminNew) PGminNew = PG;

      if (Math.abs(PG) > 1.0e-12) {
        const qii = f64Load(QD, i);
        if (qii > 0) {
          const alphaOld = ai;
          let anew = ai - G / qii;
          if (anew < 0) anew = 0;
          if (anew > upper) anew = upper;
          f64Store(alpha, i, anew);
          axpyRow(X, i, n, (anew - alphaOld) * yi, w, fitIntercept);
        }
      }
    }

    nIter++;

    if (PGmaxNew - PGminNew <= tol) {
      if (activeSize == m) {
        converged = true;
        break;
      }
      activeSize = m;
      PGmaxOld = INF;
      PGminOld = -INF;
      continue;
    }

    PGmaxOld = PGmaxNew;
    PGminOld = PGminNew;
    if (PGmaxOld <= 0) PGmaxOld = INF;
    if (PGminOld >= 0) PGminOld = -INF;
  }

  for (let j = 0; j < n; j++) f64Store(coef, j, f64Load(w, j));
  f64Store(outIntercept, 0, fitIntercept != 0 ? f64Load(w, n) : 0);
  f64Store(outNIter, 0, f64(nIter));
  return converged ? OK : ERR_CONVERGENCE;
}

export function svcPredictBinary(
  X: usize,
  m: i32,
  n: i32,
  coef: usize,
  intercept: f64,
  outPred: usize,
  outScore: usize,
): i32 {
  if (m < 0 || n < 1) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    let s = intercept;
    for (let j = 0; j < n; j++) s += f64Load(X, i * n + j) * f64Load(coef, j);
    if (outScore != 0) f64Store(outScore, i, s);
    f64Store(outPred, i, s >= 0 ? 1.0 : 0.0);
  }
  return OK;
}

/**
 * One-vs-rest multiclass SVC.
 * y: class indices 0..nClasses-1.
 * coefOut: nClasses × n; intercepts: nClasses.
 * scratch layout host ≥:
 *   yPm1[m] + coefScratch[n] + alpha[m]+QD[m]+w[n+1]+index[m i32] + interTmp[1] + nIterTmp[1]
 */
export function svcFitOvr(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  nClasses: i32,
  C: f64,
  loss: i32,
  fitIntercept: i32,
  tol: f64,
  maxIter: i32,
  coefOut: usize,
  intercepts: usize,
  scratch: usize,
  outNIter: usize,
): i32 {
  if (nClasses < 2) return ERR_DOMAIN;
  const wDim = fitIntercept != 0 ? n + 1 : n;
  const yPm1 = scratch;
  const coefScratch = yPm1 + usize(m) * 8;
  const fitScratch = coefScratch + usize(n) * 8;
  // fitScratch: alpha[m]+QD[m]+w[wDim]+index[m]
  const afterFit =
    fitScratch + usize(m) * 8 + usize(m) * 8 + usize(wDim) * 8 + usize(m) * 4;
  const interTmp = afterFit;
  const nIterTmp = interTmp + 8;

  let maxNIter: f64 = 0;
  for (let k = 0; k < nClasses; k++) {
    for (let i = 0; i < m; i++) {
      f64Store(yPm1, i, i32(f64Load(y, i)) == k ? 1.0 : -1.0);
    }
    const rc = svcFitBinary(
      X,
      yPm1,
      m,
      n,
      C,
      loss,
      fitIntercept,
      tol,
      maxIter,
      coefScratch,
      interTmp,
      fitScratch,
      nIterTmp,
    );
    if (rc != OK && rc != ERR_CONVERGENCE) return rc;
    const nit = f64Load(nIterTmp, 0);
    if (nit > maxNIter) maxNIter = nit;
    for (let j = 0; j < n; j++) {
      f64Store(coefOut, k * n + j, f64Load(coefScratch, j));
    }
    f64Store(intercepts, k, f64Load(interTmp, 0));
  }
  f64Store(outNIter, 0, maxNIter);
  return OK;
}

export function svcPredictOvr(
  X: usize,
  m: i32,
  n: i32,
  nClasses: i32,
  coef: usize,
  intercepts: usize,
  outPred: usize,
  outScore: usize,
): i32 {
  if (m < 0 || n < 1 || nClasses < 2) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    let best = 0;
    let bestS: f64 = -Infinity;
    for (let k = 0; k < nClasses; k++) {
      let s = f64Load(intercepts, k);
      for (let j = 0; j < n; j++) {
        s += f64Load(X, i * n + j) * f64Load(coef, k * n + j);
      }
      if (outScore != 0) f64Store(outScore, i * nClasses + k, s);
      if (s > bestS) {
        bestS = s;
        best = k;
      }
    }
    f64Store(outPred, i, f64(best));
  }
  return OK;
}

/**
 * Linear SVR — L1-loss ε-insensitive dual CD (Ho & Lin 2012 / LIBLINEAR -s 13).
 * scratch: beta[m] + QD[m] + w[n+1] + index[m i32]
 */
export function svrFit(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  C: f64,
  epsilon: f64,
  fitIntercept: i32,
  tol: f64,
  maxIter: i32,
  coef: usize,
  outIntercept: usize,
  scratch: usize,
  outNIter: usize,
): i32 {
  if (m < 1 || n < 1) return ERR_SHAPE;
  if (!(C > 0) || !(tol > 0) || maxIter < 1 || epsilon < 0) return ERR_DOMAIN;
  if (prngIsSeeded() == 0) return ERR_DOMAIN;

  const wDim = fitIntercept != 0 ? n + 1 : n;
  const beta = scratch;
  const QD = beta + usize(m) * 8;
  const w = QD + usize(m) * 8;
  const index = w + usize(wDim) * 8;

  const lambda: f64 = 0; // L1-loss SVR dual
  const upper = C;
  const p = epsilon;

  for (let i = 0; i < m; i++) {
    f64Store(beta, i, 0);
    f64Store(QD, i, rowNormSq(X, i, n, fitIntercept));
    i32Store(index, i, i);
  }
  for (let j = 0; j < wDim; j++) f64Store(w, j, 0);

  let activeSize = m;
  let GmaxOld: f64 = INF;
  let Gnorm1Init: f64 = -1;
  let nIter = 0;
  let converged = false;

  while (nIter < maxIter) {
    let GmaxNew: f64 = 0;
    let Gnorm1New: f64 = 0;

    for (let i = 0; i < activeSize; i++) {
      const j = i + i32(prngNextBounded(u64(activeSize - i)));
      const tmp = i32Load(index, i);
      i32Store(index, i, i32Load(index, j));
      i32Store(index, j, tmp);
    }

    for (let s = 0; s < activeSize; s++) {
      const i = i32Load(index, s);
      const bi = f64Load(beta, i);
      let G = -f64Load(y, i) + lambda * bi + rowDotW(X, i, n, w, fitIntercept);
      const H = f64Load(QD, i) + lambda;
      const Gp = G + p;
      const Gn = G - p;

      let violation: f64 = 0;
      if (bi == 0.0) {
        if (Gp < 0) violation = -Gp;
        else if (Gn > 0) violation = Gn;
        else if (Gp > GmaxOld && Gn < -GmaxOld) {
          activeSize--;
          i32Store(index, s, i32Load(index, activeSize));
          i32Store(index, activeSize, i);
          s--;
          continue;
        }
      } else if (bi >= upper) {
        if (Gp > 0) violation = Gp;
        else if (Gp < -GmaxOld) {
          activeSize--;
          i32Store(index, s, i32Load(index, activeSize));
          i32Store(index, activeSize, i);
          s--;
          continue;
        }
      } else if (bi <= -upper) {
        if (Gn < 0) violation = -Gn;
        else if (Gn > GmaxOld) {
          activeSize--;
          i32Store(index, s, i32Load(index, activeSize));
          i32Store(index, activeSize, i);
          s--;
          continue;
        }
      } else if (bi > 0) {
        violation = Math.abs(Gp);
      } else {
        violation = Math.abs(Gn);
      }

      if (violation > GmaxNew) GmaxNew = violation;
      Gnorm1New += violation;

      let d: f64;
      if (H <= 0) continue;
      if (Gp < H * bi) d = -Gp / H;
      else if (Gn > H * bi) d = -Gn / H;
      else d = -bi;

      if (Math.abs(d) < 1.0e-12) continue;

      const betaOld = bi;
      let bnew = bi + d;
      if (bnew > upper) bnew = upper;
      if (bnew < -upper) bnew = -upper;
      f64Store(beta, i, bnew);
      d = bnew - betaOld;
      if (d != 0) axpyRow(X, i, n, d, w, fitIntercept);
    }

    if (nIter == 0) Gnorm1Init = Gnorm1New;
    nIter++;

    if (Gnorm1New <= tol * Gnorm1Init) {
      if (activeSize == m) {
        converged = true;
        break;
      }
      activeSize = m;
      GmaxOld = INF;
      continue;
    }
    GmaxOld = GmaxNew;
  }

  for (let j = 0; j < n; j++) f64Store(coef, j, f64Load(w, j));
  f64Store(outIntercept, 0, fitIntercept != 0 ? f64Load(w, n) : 0);
  f64Store(outNIter, 0, f64(nIter));
  return converged ? OK : ERR_CONVERGENCE;
}

export function svrPredict(
  X: usize,
  m: i32,
  n: i32,
  coef: usize,
  intercept: f64,
  outPred: usize,
): i32 {
  if (m < 0 || n < 1) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    let s = intercept;
    for (let j = 0; j < n; j++) s += f64Load(X, i * n + j) * f64Load(coef, j);
    f64Store(outPred, i, s);
  }
  return OK;
}
