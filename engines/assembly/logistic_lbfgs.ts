/**
 * Logistic Regression — L-BFGS solver + multinomial loss.
 * Reference: sklearn.linear_model.LogisticRegression solver=lbfgs
 * (scipy.optimize.minimize method=L-BFGS-B, unbounded).
 *
 * Objective (unit sample weights), matching LinearModelLoss:
 *   avg_i loss_i(raw) + (1/(2 C n)) ||W||²   (intercept unpenalized)
 *   l2_reg_strength = 1/(C n)
 *
 * Binary: HalfBinomialLoss — softplus(η) − y η, η = x·w + b
 * Multinomial: HalfMultinomialLoss — logsumexp(raw) − raw_y,
 *   raw = X Wᵀ + b  (all K classes; F-order pack for L-BFGS)
 *
 * Stop: max|g| ≤ tol (sklearn gtol). maxls≈50 Wolfe search.
 * The columns can be given centred and scaled (logisticSetUnits): the same problem and optimum, where the
 * solver is not slowed or stopped by the sizes of the numbers.
 * Prediction kernels for binary and one-vs-rest models also live
 * here.
 */

import { f64Load, f64Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, ERR_CONVERGENCE } from "./kernels";
import {
  M_HIST,
  C1,
  C2,
  lbfgsTwoLoop,
  dotVec,
  nrmInf,
  copyVec,
} from "./lbfgs";

// ── Sample weights (sklearn LinearModelLoss with sample_weight) ────────────
// Weighted mean loss Σ wᵢ lossᵢ / Σ wᵢ and L2 strength 1/(C·Σw), as
// sklearn's _logistic_regression_path (sw_sum). w = 0: unit weights.
let gW: usize = 0;
let gWSum: f64 = 0;

export function logisticSetWeights(w: usize, m: i32): i32 {
  gW = w;
  gWSum = 0;
  if (w == 0) return OK;
  for (let i = 0; i < m; i++) {
    const wi = f64Load(w, i);
    if (!(wi >= 0)) {
      gW = 0;
      return ERR_DOMAIN;
    }
    gWSum += wi;
  }
  if (!(gWSum > 0)) {
    gW = 0;
    return ERR_DOMAIN;
  }
  return OK;
}

// ── Units of the columns ──
// A column given as (x − mean)·u has the coefficient w / u: its penalty is that of w, the coefficient in the
// units of the data. 0: every u is 1.
let gUnit: usize = 0;

export function logisticSetUnits(u: usize): void {
  gUnit = u;
}

@inline function unitAt(j: i32): f64 {
  return gUnit != 0 ? f64Load(gUnit, j) : 1.0;
}

@inline function wAt(i: i32): f64 {
  return gW != 0 ? f64Load(gW, i) : 1.0;
}

@inline function normOf(m: i32): f64 {
  return gW != 0 ? gWSum : f64(m);
}

function softplus(z: f64): f64 {
  if (z > 0) return z + Math.log(1.0 + Math.exp(-z));
  return Math.log(1.0 + Math.exp(z));
}

function sigmoid(z: f64): f64 {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1.0 / (1.0 + e);
  }
  const e = Math.exp(z);
  return e / (1.0 + e);
}

/** Binary loss+grad. theta = [w[0..n), b]. */
function binaryLossGrad(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  l2: f64,
  fitIntercept: i32,
  theta: usize,
  outG: usize,
): f64 {
  let loss: f64 = 0;
  const dim = fitIntercept != 0 ? n + 1 : n;
  for (let j = 0; j < dim; j++) f64Store(outG, j, 0);

  for (let i = 0; i < m; i++) {
    let eta: f64 = 0;
    for (let j = 0; j < n; j++) eta += f64Load(X, i * n + j) * f64Load(theta, j);
    if (fitIntercept != 0) eta += f64Load(theta, n);
    const yi = f64Load(y, i);
    const wi = wAt(i);
    loss += wi * (softplus(eta) - yi * eta);
    const p = sigmoid(eta);
    const diff = wi * (p - yi);
    for (let j = 0; j < n; j++) {
      f64Store(outG, j, f64Load(outG, j) + diff * f64Load(X, i * n + j));
    }
    if (fitIntercept != 0) {
      f64Store(outG, n, f64Load(outG, n) + diff);
    }
  }
  const invN = 1.0 / normOf(m);
  loss *= invN;
  for (let j = 0; j < n; j++) {
    const w = f64Load(theta, j) * unitAt(j);
    loss += 0.5 * l2 * w * w;
    f64Store(outG, j, f64Load(outG, j) * invN + l2 * w * unitAt(j));
  }
  if (fitIntercept != 0) {
    f64Store(outG, n, f64Load(outG, n) * invN);
  }
  return loss;
}

/**
 * Multinomial loss+grad.
 * theta F-packed length K*(n+fitInt): for dof j, classes contiguous.
 * y: class ids 0..K-1 as f64.
 * scratchRaw: m*K f64 for raw scores / softmax.
 */
function multinomialLossGrad(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  K: i32,
  l2: f64,
  fitIntercept: i32,
  theta: usize,
  outG: usize,
  scratchRaw: usize,
): f64 {
  const nDof = fitIntercept != 0 ? n + 1 : n;
  const dim = K * nDof;
  for (let j = 0; j < dim; j++) f64Store(outG, j, 0);
  let loss: f64 = 0;

  for (let i = 0; i < m; i++) {
    // raw[k] = sum_j X[i,j] * W[k,j] + b[k]
    // W[k,j] = theta[j*K + k] (F-order)
    let maxR: f64 = -Infinity;
    for (let k = 0; k < K; k++) {
      let s: f64 = 0;
      for (let j = 0; j < n; j++) {
        s += f64Load(X, i * n + j) * f64Load(theta, j * K + k);
      }
      if (fitIntercept != 0) {
        s += f64Load(theta, n * K + k);
      }
      f64Store(scratchRaw, i * K + k, s);
      if (s > maxR) maxR = s;
    }
    let sumE: f64 = 0;
    for (let k = 0; k < K; k++) {
      const e = Math.exp(f64Load(scratchRaw, i * K + k) - maxR);
      f64Store(scratchRaw, i * K + k, e); // store exp for softmax
      sumE += e;
    }
    const yi = i32(f64Load(y, i));
    // logsumexp - raw_y ; raw_y = maxR + log(exp_y) but we overwrote with exp
    // recover: need raw_y. Recompute raw_y from X.
    let rawY: f64 = 0;
    for (let j = 0; j < n; j++) {
      rawY += f64Load(X, i * n + j) * f64Load(theta, j * K + yi);
    }
    if (fitIntercept != 0) rawY += f64Load(theta, n * K + yi);
    const wi = wAt(i);
    loss += wi * (maxR + Math.log(sumE) - rawY);

    // grad_pointwise = softmax - onehot
    for (let k = 0; k < K; k++) {
      let pk = f64Load(scratchRaw, i * K + k) / sumE;
      if (k == yi) pk -= 1.0;
      pk *= wi;
      for (let j = 0; j < n; j++) {
        f64Store(
          outG,
          j * K + k,
          f64Load(outG, j * K + k) + pk * f64Load(X, i * n + j),
        );
      }
      if (fitIntercept != 0) {
        f64Store(outG, n * K + k, f64Load(outG, n * K + k) + pk);
      }
    }
  }

  const invN = 1.0 / normOf(m);
  loss *= invN;
  for (let j = 0; j < dim; j++) f64Store(outG, j, f64Load(outG, j) * invN);

  // L2 on weights only (not intercept columns)
  for (let j = 0; j < n; j++) {
    for (let k = 0; k < K; k++) {
      const w = f64Load(theta, j * K + k) * unitAt(j);
      loss += 0.5 * l2 * w * w;
      f64Store(outG, j * K + k, f64Load(outG, j * K + k) + l2 * w * unitAt(j));
    }
  }
  return loss;
}

function evalLossGrad(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  K: i32,
  l2: f64,
  fitIntercept: i32,
  evalMode: i32,
  theta: usize,
  outG: usize,
  scratchRaw: usize,
): f64 {
  if (evalMode == 0) {
    return binaryLossGrad(X, y, m, n, l2, fitIntercept, theta, outG);
  }
  return multinomialLossGrad(
    X,
    y,
    m,
    n,
    K,
    l2,
    fitIntercept,
    theta,
    outG,
    scratchRaw,
  );
}

/**
 * Strong Wolfe line search (Nocedal–Wright), maxls=50 like scipy L-BFGS-B.
 * evalMode: 0=binary, 1=multinomial.
 */
function wolfeSearch(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  K: i32,
  l2: f64,
  fitIntercept: i32,
  evalMode: i32,
  x: usize,
  p: usize,
  f0: f64,
  g0: usize,
  dim: i32,
  alpha0: f64,
  xNew: usize,
  gNew: usize,
  scratchRaw: usize,
  outAlpha: usize,
  outF: usize,
): i32 {
  const dg0 = dotVec(g0, p, dim);
  if (!(dg0 < 0)) return ERR_DOMAIN;

  let alpha: f64 = alpha0 > 0 ? alpha0 : 1.0;
  let alphaLo: f64 = 0;
  let alphaHi: f64 = Infinity;
  let fLo = f0;
  let bestAlpha: f64 = 0;
  let bestF = f0;
  let haveBest = 0;
  const maxLs: i32 = 50;

  for (let ls = 0; ls < maxLs; ls++) {
    for (let i = 0; i < dim; i++) {
      f64Store(xNew, i, f64Load(x, i) + alpha * f64Load(p, i));
    }
    const fNew = evalLossGrad(
      X,
      y,
      m,
      n,
      K,
      l2,
      fitIntercept,
      evalMode,
      xNew,
      gNew,
      scratchRaw,
    );
    const dgNew = dotVec(gNew, p, dim);

    if (fNew < bestF) {
      bestF = fNew;
      bestAlpha = alpha;
      haveBest = 1;
    }

    if (fNew > f0 + C1 * alpha * dg0 || (ls > 0 && fNew >= fLo)) {
      alphaHi = alpha;
    } else if (abs(dgNew) <= -C2 * dg0) {
      f64Store(outAlpha, 0, alpha);
      f64Store(outF, 0, fNew);
      return OK;
    } else {
      if (dgNew >= 0) {
        alphaHi = alpha;
      } else {
        alphaLo = alpha;
        fLo = fNew;
      }
    }

    if (alphaHi < Infinity) {
      alpha = 0.5 * (alphaLo + alphaHi);
    } else {
      alpha = 2.0 * alpha;
    }
    if (!(alpha > 0) || !isFinite(alpha)) return ERR_DOMAIN;
  }

  // maxls exhausted: take best Armijo-feasible / lowest-f step seen
  if (haveBest != 0 && bestAlpha > 0) alpha = bestAlpha;
  for (let i = 0; i < dim; i++) {
    f64Store(xNew, i, f64Load(x, i) + alpha * f64Load(p, i));
  }
  const f = evalLossGrad(
    X,
    y,
    m,
    n,
    K,
    l2,
    fitIntercept,
    evalMode,
    xNew,
    gNew,
    scratchRaw,
  );
  f64Store(outAlpha, 0, alpha);
  f64Store(outF, 0, f);
  return OK;
}

function runLbfgs(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  K: i32,
  C: f64,
  fitIntercept: i32,
  tol: f64,
  maxIter: i32,
  evalMode: i32,
  theta: usize,
  dim: i32,
  scratch: usize,
  outNIter: usize,
): i32 {
  if (!(C > 0) || !(tol > 0) || maxIter < 1) return ERR_DOMAIN;
  // C = +∞ → no penalty (sklearn penalty=None).
  const l2 = 1.0 / (C * normOf(m));
  // sklearn → scipy L-BFGS-B: ftol = 64 * eps
  const ftol: f64 = 64.0 * 2.220446049250313e-16;

  // scratch: g, p, xNew, gNew, gOld, sHist, yHist, rho, alphaHist, alphaTmp, fTmp, raw
  let o = scratch;
  const g = o;
  o += usize(dim) * 8;
  const p = o;
  o += usize(dim) * 8;
  const xNew = o;
  o += usize(dim) * 8;
  const gNew = o;
  o += usize(dim) * 8;
  const gOld = o;
  o += usize(dim) * 8;
  const sHist = o;
  o += usize(M_HIST * dim) * 8;
  const yHist = o;
  o += usize(M_HIST * dim) * 8;
  const rho = o;
  o += usize(M_HIST) * 8;
  const alphaHist = o;
  o += usize(M_HIST) * 8;
  const alphaTmp = o;
  o += 8;
  const fTmp = o;
  o += 8;
  const scratchRaw = o; // m*K for multinomial

  let f = evalLossGrad(
    X,
    y,
    m,
    n,
    K,
    l2,
    fitIntercept,
    evalMode,
    theta,
    g,
    scratchRaw,
  );

  let histLen = 0;
  let histStart = 0;
  let nIter = 0;

  for (let iter = 0; iter < maxIter; iter++) {
    nIter = iter + 1;
    if (nrmInf(g, dim) <= tol) {
      f64Store(outNIter, 0, f64(nIter));
      return OK;
    }

    lbfgsTwoLoop(g, p, dim, sHist, yHist, rho, alphaHist, histLen, histStart);

    // First iteration: scale step like Nocedal (α₀ = min(1, 1/‖g‖₁))
    let alpha0: f64 = 1.0;
    if (histLen == 0) {
      let g1: f64 = 0;
      for (let i = 0; i < dim; i++) g1 += abs(f64Load(g, i));
      if (g1 > 0) {
        const a = 1.0 / g1;
        if (a < alpha0) alpha0 = a;
      }
    }

    copyVec(g, gOld, dim);
    const fOld = f;
    const rc = wolfeSearch(
      X,
      y,
      m,
      n,
      K,
      l2,
      fitIntercept,
      evalMode,
      theta,
      p,
      f,
      g,
      dim,
      alpha0,
      xNew,
      gNew,
      scratchRaw,
      alphaTmp,
      fTmp,
    );
    if (rc != OK) {
      f64Store(outNIter, 0, f64(nIter));
      return rc;
    }
    f = f64Load(fTmp, 0);

    // s = xNew - x ; y = gNew - gOld
    const slot = histLen < M_HIST ? histLen : histStart;
    const sPtr = sHist + usize(slot * dim) * 8;
    const yPtr = yHist + usize(slot * dim) * 8;
    for (let i = 0; i < dim; i++) {
      f64Store(sPtr, i, f64Load(xNew, i) - f64Load(theta, i));
      f64Store(yPtr, i, f64Load(gNew, i) - f64Load(gOld, i));
    }
    const ys = dotVec(sPtr, yPtr, dim);
    if (ys > 1e-16) {
      f64Store(rho, slot, 1.0 / ys);
      if (histLen < M_HIST) {
        histLen++;
      } else {
        histStart = (histStart + 1) % M_HIST;
      }
    }

    copyVec(xNew, theta, dim);
    copyVec(gNew, g, dim);

    // Relative function reduction (scipy ftol)
    const denom = max(max(abs(fOld), abs(f)), 1.0);
    if ((fOld - f) / denom <= ftol) {
      // The objective no longer resolves progress in float64, but the gradient still does: on an
      // ill-conditioned problem L-BFGS stops here short of the optimum (scipy's L-BFGS-B too). With an L2
      // penalty (a unique optimum) finish with gradient-only Newton steps; the history is free scratch.
      if (l2 > 0 && nrmInf(g, dim) > tol) {
        nIter += newtonPolish(X, y, m, n, K, l2, fitIntercept, evalMode, theta, g, dim, tol, sHist, scratchRaw);
      }
      f64Store(outNIter, 0, f64(nIter));
      return OK;
    }
  }

  f64Store(outNIter, 0, f64(nIter));
  return ERR_CONVERGENCE;
}

/**
 * Binary logistic L-BFGS.
 * coef[n], intercept scalar; scratch ≥ lbfgsWorkspaceBytes(n+1) + 64.
 */
export function logisticFitBinaryLbfgs(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  C: f64,
  fitIntercept: i32,
  tol: f64,
  maxIter: i32,
  coef: usize,
  outIntercept: usize,
  scratch: usize,
  outNIter: usize,
): i32 {
  if (m < 1 || n < 1) return ERR_SHAPE;
  const dim = fitIntercept != 0 ? n + 1 : n;
  const theta = scratch;
  const work = scratch + usize(dim) * 8;
  for (let j = 0; j < dim; j++) f64Store(theta, j, 0);

  const rc = runLbfgs(
    X,
    y,
    m,
    n,
    2,
    C,
    fitIntercept,
    tol,
    maxIter,
    0,
    theta,
    dim,
    work,
    outNIter,
  );
  for (let j = 0; j < n; j++) f64Store(coef, j, f64Load(theta, j));
  if (fitIntercept != 0) f64Store(outIntercept, 0, f64Load(theta, n));
  else f64Store(outIntercept, 0, 0);
  return rc;
}

/**
 * Multinomial logistic L-BFGS.
 * coefOut: K×n row-major; intercepts: K.
 * y: class ids 0..K-1.
 * scratch: theta[K*(n+1)] + L-BFGS work + m*K raw.
 */
export function logisticFitMultinomialLbfgs(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  K: i32,
  C: f64,
  fitIntercept: i32,
  tol: f64,
  maxIter: i32,
  coefOut: usize,
  intercepts: usize,
  scratch: usize,
  outNIter: usize,
): i32 {
  if (m < 1 || n < 1 || K < 2) return ERR_SHAPE;
  const nDof = fitIntercept != 0 ? n + 1 : n;
  const dim = K * nDof;
  const theta = scratch;
  const work = scratch + usize(dim) * 8;
  for (let j = 0; j < dim; j++) f64Store(theta, j, 0);

  const rc = runLbfgs(
    X,
    y,
    m,
    n,
    K,
    C,
    fitIntercept,
    tol,
    maxIter,
    1,
    theta,
    dim,
    work,
    outNIter,
  );

  // Unpack F-order → row-major (K, n) + intercepts[K]
  for (let k = 0; k < K; k++) {
    for (let j = 0; j < n; j++) {
      f64Store(coefOut, k * n + j, f64Load(theta, j * K + k));
    }
    if (fitIntercept != 0) {
      f64Store(intercepts, k, f64Load(theta, n * K + k));
    } else {
      f64Store(intercepts, k, 0);
    }
  }
  return rc;
}

/** Softmax predict for multinomial coef (K×n) + intercepts[K]. */
export function logisticPredictMultinomial(
  X: usize,
  m: i32,
  n: i32,
  K: i32,
  coef: usize,
  intercepts: usize,
  outPred: usize,
  outProba: usize,
): i32 {
  if (m < 0 || n < 1 || K < 2) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    let maxS: f64 = -Infinity;
    let best = 0;
    // compute scores into outProba temporarily
    for (let k = 0; k < K; k++) {
      let s = f64Load(intercepts, k);
      for (let j = 0; j < n; j++) {
        s += f64Load(X, i * n + j) * f64Load(coef, k * n + j);
      }
      f64Store(outProba, i * K + k, s);
      if (s > maxS) {
        maxS = s;
        best = k;
      }
    }
    let sumE: f64 = 0;
    for (let k = 0; k < K; k++) {
      const e = Math.exp(f64Load(outProba, i * K + k) - maxS);
      f64Store(outProba, i * K + k, e);
      sumE += e;
    }
    for (let k = 0; k < K; k++) {
      f64Store(outProba, i * K + k, f64Load(outProba, i * K + k) / sumE);
    }
    f64Store(outPred, i, f64(best));
  }
  return OK;
}


/**
 * Binary prediction: P(y=1) = sigmoid(x·w + b); label 1 iff P > 0.5
 * (sklearn predicts class 1 only when the decision function is > 0).
 */
export function logisticPredictBinary(
  X: usize,
  m: i32,
  n: i32,
  coef: usize,
  intercept: f64,
  outPred: usize,
  outProba: usize,
): i32 {
  if (m < 0 || n < 1) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    let s = intercept;
    for (let j = 0; j < n; j++) s += f64Load(X, i * n + j) * f64Load(coef, j);
    const p = sigmoid(s);
    if (outProba != 0) f64Store(outProba, i, p);
    f64Store(outPred, i, s > 0.0 ? 1.0 : 0.0);
  }
  return OK;
}

/**
 * One-vs-rest prediction ≡ sklearn OneVsRestClassifier:
 * label = argmax_k sigmoid(x·w_k + b_k); probabilities are the per-class
 * sigmoids normalised to sum to 1 per row.
 */
export function logisticPredictOvr(
  X: usize,
  m: i32,
  n: i32,
  nClasses: i32,
  coef: usize,
  intercepts: usize,
  outPred: usize,
  outProba: usize,
): i32 {
  if (m < 0 || n < 1 || nClasses < 2) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    let best = 0;
    let bestP: f64 = -Infinity;
    let sum: f64 = 0;
    for (let k = 0; k < nClasses; k++) {
      let s = f64Load(intercepts, k);
      for (let j = 0; j < n; j++) {
        s += f64Load(X, i * n + j) * f64Load(coef, k * n + j);
      }
      const p = sigmoid(s);
      sum += p;
      if (outProba != 0) f64Store(outProba, i * nClasses + k, p);
      if (p > bestP) {
        bestP = p;
        best = k;
      }
    }
    if (outProba != 0) {
      for (let k = 0; k < nClasses; k++) {
        f64Store(outProba, i * nClasses + k, f64Load(outProba, i * nClasses + k) / sum);
      }
    }
    f64Store(outPred, i, f64(best));
  }
  return OK;
}

/**
 * Newton-CG polish of a smooth convex logistic objective from a point near its optimum, using only
 * gradients: Hessian-vector products by central differences of the gradient, conjugate gradients to a
 * relative residual of 1e-10 (at most 200 iterations), and a step accepted when it lowers max|g| (the
 * objective's float64 resolution is what stopped L-BFGS). At most 20 steps; stops when max|g| ≤ tol or no
 * step improves. Multinomial with intercepts: adding a constant to every intercept leaves the model
 * unchanged (the Hessian's null space), so the CG residual is kept free of that direction and the
 * intercepts keep the sum L-BFGS gave them (zero, as every gradient step preserves it).
 * work: 7·dim f64. Returns the number of Newton steps taken.
 */
/** Subtract the mean of v[from .. from+len) from those entries. */
function centerTail(v: usize, from: i32, len: i32): void {
  let s: f64 = 0;
  for (let i = 0; i < len; i++) s += f64Load(v, from + i);
  const mu = s / f64(len);
  for (let i = 0; i < len; i++) f64Store(v, from + i, f64Load(v, from + i) - mu);
}

function newtonPolish(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  K: i32,
  l2: f64,
  fitIntercept: i32,
  evalMode: i32,
  theta: usize,
  g: usize,
  dim: i32,
  tol: f64,
  work: usize,
  raw: usize,
): i32 {
  const d = work;
  const r = d + usize(dim) * 8;
  const pv = r + usize(dim) * 8;
  const hp = pv + usize(dim) * 8;
  const tp = hp + usize(dim) * 8;
  const g1 = tp + usize(dim) * 8;
  const g2 = g1 + usize(dim) * 8;
  let steps = 0;
  let gn = nrmInf(g, dim);
  // Multinomial intercepts: the last K coordinates (weights come first in both layouts).
  const gauge = evalMode != 0 && fitIntercept != 0 && K > 1;
  const b0 = dim - K;
  let thNorm: f64 = 0;
  for (let i = 0; i < dim; i++) thNorm = max(thNorm, abs(f64Load(theta, i)));
  for (let it = 0; it < 20 && gn > tol; it++) {
    // Solve H d = −g by CG.
    let rr: f64 = 0;
    for (let i = 0; i < dim; i++) {
      f64Store(d, i, 0.0);
      const gi = f64Load(g, i);
      f64Store(r, i, -gi);
      f64Store(pv, i, -gi);
      rr += gi * gi;
    }
    if (gauge) {
      centerTail(r, b0, K);
      centerTail(pv, b0, K);
      rr = 0;
      for (let i = 0; i < dim; i++) rr += f64Load(r, i) * f64Load(r, i);
    }
    const rr0 = rr;
    for (let k = 0; k < 200 && rr > 1e-20 * rr0; k++) {
      let pn: f64 = 0;
      for (let i = 0; i < dim; i++) pn = max(pn, abs(f64Load(pv, i)));
      if (pn == 0) break;
      const eps = 1e-6 * max(1.0, thNorm) / pn;
      for (let i = 0; i < dim; i++) f64Store(tp, i, f64Load(theta, i) + eps * f64Load(pv, i));
      evalLossGrad(X, y, m, n, K, l2, fitIntercept, evalMode, tp, g1, raw);
      for (let i = 0; i < dim; i++) f64Store(tp, i, f64Load(theta, i) - eps * f64Load(pv, i));
      evalLossGrad(X, y, m, n, K, l2, fitIntercept, evalMode, tp, g2, raw);
      let pHp: f64 = 0;
      for (let i = 0; i < dim; i++) {
        const h = (f64Load(g1, i) - f64Load(g2, i)) / (2.0 * eps);
        f64Store(hp, i, h);
        pHp += f64Load(pv, i) * h;
      }
      if (!(pHp > 0)) break;
      const a = rr / pHp;
      for (let i = 0; i < dim; i++) {
        f64Store(d, i, f64Load(d, i) + a * f64Load(pv, i));
        f64Store(r, i, f64Load(r, i) - a * f64Load(hp, i));
      }
      if (gauge) centerTail(r, b0, K);
      let rrNew: f64 = 0;
      for (let i = 0; i < dim; i++) rrNew += f64Load(r, i) * f64Load(r, i);
      const b = rrNew / rr;
      rr = rrNew;
      for (let i = 0; i < dim; i++) f64Store(pv, i, f64Load(r, i) + b * f64Load(pv, i));
    }
    if (gauge) centerTail(d, b0, K);
    // Accept the step (or a halved one) when it lowers max|g|.
    let t: f64 = 1.0;
    let improved = false;
    for (let h = 0; h < 8; h++) {
      for (let i = 0; i < dim; i++) f64Store(tp, i, f64Load(theta, i) + t * f64Load(d, i));
      evalLossGrad(X, y, m, n, K, l2, fitIntercept, evalMode, tp, g1, raw);
      const gNew = nrmInf(g1, dim);
      if (gNew < gn) {
        copyVec(tp, theta, dim);
        copyVec(g1, g, dim);
        gn = gNew;
        improved = true;
        break;
      }
      t *= 0.5;
    }
    if (!improved) break;
    steps++;
  }
  return steps;
}

// ── L1 and L1 + L2 penalties: accelerated proximal gradient ─────────────────

/**
 * FISTA with backtracking and function-value restart on the same objective as
 * sklearn's saga solver for penalty l1 / elasticnet (intercepts unpenalized):
 *   mean weighted loss + (1/(C·Σw))·(l1Ratio‖W‖₁ + (1−l1Ratio)/2‖W‖²).
 * theta layout as the L-BFGS kernels (binary [w, b]; multinomial F-order).
 * Stops when the proximal-gradient mapping max-norm ≤ tol, or after 50 steps that do not lower the objective
 * by more than its float64 resolution (the ftol of L-BFGS).
 * scratch: 6·dim + m·K f64. Returns ERR_CONVERGENCE at maxIter (theta kept).
 */
export function logisticFitProx(
  X: usize,
  y: usize,
  m: i32,
  n: i32,
  K: i32,
  evalMode: i32,
  C: f64,
  l1Ratio: f64,
  fitIntercept: i32,
  tol: f64,
  maxIter: i32,
  theta: usize,
  scratch: usize,
  outNIter: usize,
): i32 {
  if (m < 1 || n < 1) return ERR_SHAPE;
  if (!(C > 0) || !(l1Ratio >= 0) || l1Ratio > 1 || !(tol > 0) || maxIter < 1) return ERR_DOMAIN;
  const kOut = evalMode == 0 ? 1 : K;
  const nDof = fitIntercept != 0 ? n + 1 : n;
  const dim = kOut * nDof;
  const nW = n * kOut; // weight coordinates come first in both layouts
  const norm = normOf(m);
  const l2 = (1.0 - l1Ratio) / (C * norm);
  const lam = l1Ratio / (C * norm);
  const x = scratch;
  const yv = x + usize(dim) * 8;
  const z = yv + usize(dim) * 8;
  const g = z + usize(dim) * 8;
  const gz = g + usize(dim) * 8;
  const xOld = gz + usize(dim) * 8;
  const raw = xOld + usize(dim) * 8;
  for (let j = 0; j < dim; j++) {
    f64Store(x, j, f64Load(theta, j));
    f64Store(yv, j, f64Load(theta, j));
  }
  let L: f64 = 1.0;
  let t: f64 = 1.0;
  let l1x: f64 = 0;
  for (let j = 0; j < nW; j++) l1x += abs(f64Load(x, j)) * unitAt(j / kOut);
  let Fx = evalLossGrad(X, y, m, n, K, l2, fitIntercept, evalMode, x, g, raw) + lam * l1x;
  let it = 0;
  let stuck = 0;
  for (; it < maxIter && stuck < 50; it++) {
    const fy = evalLossGrad(X, y, m, n, K, l2, fitIntercept, evalMode, yv, g, raw);
    let fz: f64 = 0;
    for (let bt = 0; bt < 60; bt++) {
      let quad: f64 = 0;
      let lin: f64 = 0;
      for (let j = 0; j < dim; j++) {
        const v = f64Load(yv, j) - f64Load(g, j) / L;
        let zj = v;
        if (j < nW) {
          const th = (lam * unitAt(j / kOut)) / L;
          zj = v > th ? v - th : v < -th ? v + th : 0.0;
        }
        f64Store(z, j, zj);
        const d = zj - f64Load(yv, j);
        lin += f64Load(g, j) * d;
        quad += d * d;
      }
      fz = evalLossGrad(X, y, m, n, K, l2, fitIntercept, evalMode, z, gz, raw);
      if (fz <= fy + lin + 0.5 * L * quad + 1e-12 * abs(fy)) break;
      L *= 2.0;
    }
    // Gradient mapping at yv.
    let gm: f64 = 0;
    for (let j = 0; j < dim; j++) {
      const d = abs(L * (f64Load(yv, j) - f64Load(z, j)));
      if (d > gm) gm = d;
    }
    let l1z: f64 = 0;
    for (let j = 0; j < nW; j++) l1z += abs(f64Load(z, j)) * unitAt(j / kOut);
    const Fz = fz + lam * l1z;
    for (let j = 0; j < dim; j++) f64Store(xOld, j, f64Load(x, j));
    stuck = Fx - Fz > 64.0 * 2.220446049250313e-16 * max(abs(Fx), 1.0) ? 0 : stuck + 1;
    if (Fz > Fx) {
      // Restart: plain proximal step from x, no momentum.
      t = 1.0;
      for (let j = 0; j < dim; j++) f64Store(yv, j, f64Load(x, j));
      L *= 2.0;
      continue;
    }
    for (let j = 0; j < dim; j++) f64Store(x, j, f64Load(z, j));
    Fx = Fz;
    if (gm <= tol) {
      it++;
      break;
    }
    const tNew = 0.5 * (1.0 + Math.sqrt(1.0 + 4.0 * t * t));
    const mom = (t - 1.0) / tNew;
    for (let j = 0; j < dim; j++) f64Store(yv, j, f64Load(x, j) + mom * (f64Load(x, j) - f64Load(xOld, j)));
    t = tNew;
    L *= 0.9;
  }
  for (let j = 0; j < dim; j++) f64Store(theta, j, f64Load(x, j));
  f64Store(outNIter, 0, f64(it));
  return it >= maxIter ? ERR_CONVERGENCE : OK;
}
