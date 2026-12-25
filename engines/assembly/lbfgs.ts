/**
 * Limited-memory BFGS (unbounded), Nocedal–Wright style.
 * Used by LogisticRegression solver=lbfgs (sklearn → scipy L-BFGS-B unbounded).
 *
 * Stop: max_i |g_i| ≤ gtol (sklearn gtol=tol).
 * History length m=10 (scipy default).
 * Strong Wolfe line search (c1=1e-4, c2=0.9).
 *
 * No JS numerical fallback.
 */

import { f64Load, f64Store } from "./memory";
import { OK, ERR_DOMAIN, ERR_CONVERGENCE } from "./kernels";

export const LBFGS_OK: i32 = OK;
export const LBFGS_MAX_ITER: i32 = ERR_CONVERGENCE;

const C1: f64 = 1e-4;
const C2: f64 = 0.9;
const M_HIST: i32 = 10;

function dotVec(a: usize, b: usize, n: i32): f64 {
  let s: f64 = 0;
  for (let i = 0; i < n; i++) s += f64Load(a, i) * f64Load(b, i);
  return s;
}

function nrmInf(g: usize, n: i32): f64 {
  let m: f64 = 0;
  for (let i = 0; i < n; i++) {
    const a = abs(f64Load(g, i));
    if (a > m) m = a;
  }
  return m;
}

function copyVec(src: usize, dst: usize, n: i32): void {
  for (let i = 0; i < n; i++) f64Store(dst, i, f64Load(src, i));
}

function axpy(y: usize, a: f64, x: usize, n: i32): void {
  for (let i = 0; i < n; i++) f64Store(y, i, f64Load(y, i) + a * f64Load(x, i));
}

function scaleVec(x: usize, a: f64, n: i32): void {
  for (let i = 0; i < n; i++) f64Store(x, i, a * f64Load(x, i));
}

/**
 * Strong Wolfe line search along direction p.
 * On entry: f0, g0 at x; p search direction.
 * Updates x ← x + α p; returns new f, writes new g via callback buffers.
 *
 * Uses cubic/quadratic zoom (Nocedal & Wright Alg 3.5–3.6).
 * evalLossGrad(x → f,g) is provided by the caller through pre-bound function
 * pointers — here we use a mode-based evaluator passed as function index.
 */

/** Workspace floats after theta[n]: g, p, xNew, gNew, gOld,
 *   sHist[M*n], yHist[M*n], rho[M], alphaHist[M], alphaTmp, fTmp (+pad).
 * Multinomial also needs m*K raw after this block (caller adds).
 */
export function lbfgsWorkspaceBytes(n: i32): i32 {
  return (5 * n + 2 * M_HIST * n + 2 * M_HIST + 16) * 8;
}

/**
 * Generic L-BFGS. Caller supplies:
 *   eval(xPtr, outF, outG) via the logistic-specific wrappers that call this
 *   after setting up a static eval context — see logisticLbfgsEval.
 *
 * For modularity, the evaluate function is inlined by the logistic module;
 * this file only exposes helpers used by logistic_lbfgs.ts.
 */

export function lbfgsTwoLoop(
  g: usize,
  p: usize,
  n: i32,
  sHist: usize,
  yHist: usize,
  rho: usize,
  alphaHist: usize,
  histLen: i32,
  histStart: i32,
): void {
  // p ← −g
  for (let i = 0; i < n; i++) f64Store(p, i, -f64Load(g, i));
  // first loop
  for (let k = 0; k < histLen; k++) {
    const idx = (histStart + histLen - 1 - k) % M_HIST;
    const s = sHist + usize(idx * n) * 8;
    const y = yHist + usize(idx * n) * 8;
    const a = f64Load(rho, idx) * dotVec(s, p, n);
    f64Store(alphaHist, k, a);
    axpy(p, -a, y, n);
  }
  // H0 ← γ I ; γ = sᵀy / yᵀy (latest)
  if (histLen > 0) {
    const idx = (histStart + histLen - 1) % M_HIST;
    const s = sHist + usize(idx * n) * 8;
    const y = yHist + usize(idx * n) * 8;
    const yy = dotVec(y, y, n);
    if (yy > 0) {
      const gamma = dotVec(s, y, n) / yy;
      scaleVec(p, gamma, n);
    }
  }
  // second loop
  for (let k = 0; k < histLen; k++) {
    const idx = (histStart + k) % M_HIST;
    const s = sHist + usize(idx * n) * 8;
    const y = yHist + usize(idx * n) * 8;
    const beta = f64Load(rho, idx) * dotVec(y, p, n);
    const a = f64Load(alphaHist, histLen - 1 - k);
    axpy(p, a - beta, s, n);
  }
}

export {
  M_HIST,
  C1,
  C2,
  dotVec,
  nrmInf,
  copyVec,
  axpy,
  scaleVec,
};
