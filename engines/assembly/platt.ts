/**
 * Platt scaling: the sigmoid of the calibrated classifier (libsvm's sigmoid_train / sigmoid_predict).
 * Binary64 throughout.
 */

import { f64Load, f64Store } from "./memory";
import { OK, ERR_SHAPE } from "./kernels";

/**
 * The fit, with a chosen gradient tolerance and iteration cap: the optimum of the smoothed-target log-loss,
 * as sklearn's _sigmoid_calibration, to ~1e-10.
 */
export function sigmoidTrainTol(
  decValues: usize,
  labels: usize,
  l: i32,
  outA: usize,
  outB: usize,
  tScratch: usize,
  eps: f64,
  maxIter: i32,
): i32 {
  if (!(eps > 0) || maxIter < 1) return ERR_SHAPE;
  return sigmoidTrainImpl(decValues, labels, l, outA, outB, tScratch, eps, maxIter);
}

function sigmoidTrainImpl(
  decValues: usize,
  labels: usize,
  l: i32,
  outA: usize,
  outB: usize,
  tScratch: usize,
  epsIn: f64,
  maxIterIn: i32,
): i32 {
  if (l < 1) return ERR_SHAPE;
  let prior1: f64 = 0;
  let prior0: f64 = 0;
  for (let i: i32 = 0; i < l; i++) {
    if (f64Load(labels, i) > 0) prior1 += 1;
    else prior0 += 1;
  }
  const maxIter: i32 = maxIterIn;
  const minStep: f64 = 1e-10;
  const sigma: f64 = 1e-12;
  const eps: f64 = epsIn;
  const hiTarget = (prior1 + 1.0) / (prior1 + 2.0);
  const loTarget = 1.0 / (prior0 + 2.0);

  let A: f64 = 0.0;
  let B: f64 = Math.log((prior0 + 1.0) / (prior1 + 1.0));
  let fval: f64 = 0.0;
  for (let i: i32 = 0; i < l; i++) {
    const t = f64Load(labels, i) > 0 ? hiTarget : loTarget;
    f64Store(tScratch, i, t);
    const fApB = f64Load(decValues, i) * A + B;
    if (fApB >= 0) fval += t * fApB + Math.log(1 + Math.exp(-fApB));
    else fval += (t - 1) * fApB + Math.log(1 + Math.exp(fApB));
  }

  let iter: i32 = 0;
  for (; iter < maxIter; iter++) {
    let h11 = sigma;
    let h22 = sigma;
    let h21: f64 = 0;
    let g1: f64 = 0;
    let g2: f64 = 0;
    for (let i: i32 = 0; i < l; i++) {
      const fApB = f64Load(decValues, i) * A + B;
      let p: f64;
      let q: f64;
      if (fApB >= 0) {
        p = Math.exp(-fApB) / (1.0 + Math.exp(-fApB));
        q = 1.0 / (1.0 + Math.exp(-fApB));
      } else {
        p = 1.0 / (1.0 + Math.exp(fApB));
        q = Math.exp(fApB) / (1.0 + Math.exp(fApB));
      }
      const d2 = p * q;
      const di = f64Load(decValues, i);
      h11 += di * di * d2;
      h22 += d2;
      h21 += di * d2;
      const d1 = f64Load(tScratch, i) - p;
      g1 += di * d1;
      g2 += d1;
    }
    if (Math.abs(g1) < eps && Math.abs(g2) < eps) break;

    const det = h11 * h22 - h21 * h21;
    const dA = -(h22 * g1 - h21 * g2) / det;
    const dB = -(-h21 * g1 + h11 * g2) / det;
    const gd = g1 * dA + g2 * dB;

    let stepsize: f64 = 1;
    let lineOk: i32 = 0;
    while (stepsize >= minStep) {
      const newA = A + stepsize * dA;
      const newB = B + stepsize * dB;
      let newf: f64 = 0;
      for (let i: i32 = 0; i < l; i++) {
        const t = f64Load(tScratch, i);
        const fApB = f64Load(decValues, i) * newA + newB;
        if (fApB >= 0) newf += t * fApB + Math.log1p(Math.exp(-fApB));
        else newf += (t - 1) * fApB + Math.log1p(Math.exp(fApB));
      }
      if (newf < fval + 0.0001 * stepsize * gd) {
        A = newA;
        B = newB;
        fval = newf;
        lineOk = 1;
        break;
      }
      stepsize = stepsize / 2.0;
    }
    if (lineOk == 0) {
      // Near the optimum the objective no longer resolves the Armijo decrease in float64, while the gradient
      // still does: take the full Newton step if it lowers the gradient (quadratic convergence), else stop.
      const nA = A + dA;
      const nB = B + dB;
      let ng1: f64 = 0;
      let ng2: f64 = 0;
      for (let i: i32 = 0; i < l; i++) {
        const di = f64Load(decValues, i);
        const fApB = di * nA + nB;
        const p = fApB >= 0 ? Math.exp(-fApB) / (1.0 + Math.exp(-fApB)) : 1.0 / (1.0 + Math.exp(fApB));
        const d1 = f64Load(tScratch, i) - p;
        ng1 += di * d1;
        ng2 += d1;
      }
      if (max(Math.abs(ng1), Math.abs(ng2)) < max(Math.abs(g1), Math.abs(g2))) {
        A = nA;
        B = nB;
        continue;
      }
      break;
    }
  }

  f64Store(outA, 0, A);
  f64Store(outB, 0, B);
  return OK;
}

/** P(y=+1|f) = 1/(1+exp(A*f+B)). */
export function sigmoidPredict(decisionValue: f64, A: f64, B: f64): f64 {
  const fApB = decisionValue * A + B;
  if (fApB >= 0) return Math.exp(-fApB) / (1.0 + Math.exp(-fApB));
  return 1.0 / (1.0 + Math.exp(fApB));
}
