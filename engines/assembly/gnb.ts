/**
 * Gaussian Naive Bayes (A-NB).
 * Reference: sklearn.naive_bayes.GaussianNB 1.10.0.
 * Per-class feature means; population variance (ddof=0); then
 *   sigma² ← sigma² + var_smoothing * max_j Var(X[:, j])  (overall, unweighted — sklearn)
 * Factory var_smoothing=1e-9. Priors: empirical frequencies or user (sum to 1).
 * Log joint: log(prior) + Σ log N(x_j | μ_{c,j}, σ²_{c,j})
 */

import { f64Load, f64Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, ERR_EMPTY, stableSoftmax } from "./kernels";

const LOG_2PI: f64 = 1.8378770664093453;
export const ERR_PRIOR: i32 = -22;

/**
 * Fit GNB.
 * y: class ids 0..nClasses-1 (f64).
 * sampleWeights: 0 = uniform, else length m.
 * userPriors: 0 = empirical; else length nClasses (must be ≥0 and sum 1).
 * Writes theta[nClasses*nFeat], var[nClasses*nFeat], classCount[nClasses],
 * priors[nClasses].
 */
export function gnbFit(
  X: usize,
  y: usize,
  m: i32,
  nFeat: i32,
  nClasses: i32,
  sampleWeights: usize,
  userPriors: usize,
  varSmoothing: f64,
  outTheta: usize,
  outVar: usize,
  outClassCount: usize,
  outPriors: usize,
): i32 {
  if (m < 1 || nFeat < 1 || nClasses < 2) return ERR_SHAPE;
  if (!(varSmoothing >= 0) || !isFinite(varSmoothing)) return ERR_DOMAIN;

  for (let c = 0; c < nClasses; c++) {
    f64Store(outClassCount, c, 0);
    for (let j = 0; j < nFeat; j++) {
      f64Store(outTheta, c * nFeat + j, 0);
      f64Store(outVar, c * nFeat + j, 0);
    }
  }

  // Weighted class counts and weighted sums for means
  for (let i = 0; i < m; i++) {
    const lab = i32(f64Load(y, i));
    if (lab < 0 || lab >= nClasses) return ERR_DOMAIN;
    let w: f64 = 1;
    if (sampleWeights != 0) {
      w = f64Load(sampleWeights, i);
      if (!(w >= 0) || !isFinite(w)) return ERR_DOMAIN;
    }
    f64Store(outClassCount, lab, f64Load(outClassCount, lab) + w);
    for (let j = 0; j < nFeat; j++) {
      const idx = lab * nFeat + j;
      f64Store(outTheta, idx, f64Load(outTheta, idx) + w * f64Load(X, i * nFeat + j));
    }
  }

  let totalW: f64 = 0;
  for (let c = 0; c < nClasses; c++) {
    const cw = f64Load(outClassCount, c);
    if (cw == 0) return ERR_EMPTY; // empty class
    totalW += cw;
    for (let j = 0; j < nFeat; j++) {
      const idx = c * nFeat + j;
      f64Store(outTheta, idx, f64Load(outTheta, idx) / cw);
    }
  }
  if (totalW == 0) return ERR_EMPTY;

  // Population variance: Σ w (x−μ)² / Σ w
  for (let i = 0; i < m; i++) {
    const lab = i32(f64Load(y, i));
    let w: f64 = 1;
    if (sampleWeights != 0) w = f64Load(sampleWeights, i);
    for (let j = 0; j < nFeat; j++) {
      const idx = lab * nFeat + j;
      const d = f64Load(X, i * nFeat + j) - f64Load(outTheta, idx);
      f64Store(outVar, idx, f64Load(outVar, idx) + w * d * d);
    }
  }
  for (let c = 0; c < nClasses; c++) {
    const cw = f64Load(outClassCount, c);
    for (let j = 0; j < nFeat; j++) {
      const idx = c * nFeat + j;
      f64Store(outVar, idx, f64Load(outVar, idx) / cw);
    }
  }

  // epsilon = var_smoothing · max_j Var(X[:, j]) over ALL rows (scikit-learn
  // GaussianNB: np.var(X, axis=0).max(), unweighted, population variance).
  let maxVar: f64 = 0;
  for (let j = 0; j < nFeat; j++) {
    let mean: f64 = 0;
    for (let i = 0; i < m; i++) mean += f64Load(X, i * nFeat + j);
    mean /= f64(m);
    let ss: f64 = 0;
    for (let i = 0; i < m; i++) {
      const d = f64Load(X, i * nFeat + j) - mean;
      ss += d * d;
    }
    const v = ss / f64(m);
    if (v > maxVar) maxVar = v;
  }
  const eps = varSmoothing * maxVar;
  for (let c = 0; c < nClasses; c++) {
    for (let j = 0; j < nFeat; j++) {
      const idx = c * nFeat + j;
      f64Store(outVar, idx, f64Load(outVar, idx) + eps);
    }
  }

  // Priors
  if (userPriors != 0) {
    let sum: f64 = 0;
    for (let c = 0; c < nClasses; c++) {
      const pr = f64Load(userPriors, c);
      if (!(pr >= 0) || !isFinite(pr)) return ERR_PRIOR;
      sum += pr;
      f64Store(outPriors, c, pr);
    }
    if (abs(sum - 1.0) > 1e-12) return ERR_PRIOR;
  } else {
    for (let c = 0; c < nClasses; c++) {
      f64Store(outPriors, c, f64Load(outClassCount, c) / totalW);
    }
  }
  return OK;
}

/**
 * Predict log-posterior then softmax probabilities; argmax class.
 * Writes pred[m], probs[m*nClasses].
 * scratch: ≥ nClasses f64 for log-joint per row.
 */
export function gnbPredict(
  X: usize,
  m: i32,
  nFeat: i32,
  nClasses: i32,
  theta: usize,
  variance: usize,
  priors: usize,
  scratch: usize,
  outPred: usize,
  outProbs: usize,
): i32 {
  if (m < 0 || nFeat < 1 || nClasses < 2) return ERR_SHAPE;
  const logJoint = scratch;
  for (let i = 0; i < m; i++) {
    for (let c = 0; c < nClasses; c++) {
      const pr = f64Load(priors, c);
      if (!(pr > 0)) {
        f64Store(logJoint, c, -Infinity);
        continue;
      }
      let lj: f64 = Math.log(pr);
      for (let j = 0; j < nFeat; j++) {
        const mu = f64Load(theta, c * nFeat + j);
        const v = f64Load(variance, c * nFeat + j);
        if (!(v > 0)) return ERR_DOMAIN;
        const x = f64Load(X, i * nFeat + j);
        const d = x - mu;
        lj += -0.5 * LOG_2PI - 0.5 * Math.log(v) - 0.5 * (d * d) / v;
      }
      f64Store(logJoint, c, lj);
    }
    // Softmax over log-joint for probabilities
    const probRow = outProbs + usize(i * nClasses) * 8;
    // Convert log-joint to joint via stable softmax on the log values:
    // softmax(logJoint) = normalized posterior
    const rc = stableSoftmax(logJoint, nClasses, probRow);
    if (rc != OK) return rc;
    let best = 0;
    let bestP = f64Load(probRow, 0);
    for (let c = 1; c < nClasses; c++) {
      const p = f64Load(probRow, c);
      if (p > bestP) {
        bestP = p;
        best = c;
      }
    }
    f64Store(outPred, i, f64(best));
  }
  return OK;
}
