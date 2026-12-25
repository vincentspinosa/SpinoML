/**
 * libsvm-compatible SMO (A-SVC / A-SVR kernel path).
 *
 * Qfloat exception (owner-approved A-SH): the Gram / Q cache is IEEE-754
 * binary32, matching sklearn 1.10.0 libsvm `typedef float Qfloat`. All other
 * SpinoML scientific paths remain binary64.
 *
 * Reference: Chang & Lin LIBSVM; sklearn 1.10.0 SVC / SVR.
 * No JS numerical fallback.
 */

import {
  f64Load,
  f64Store,
  f32Load,
  f32Store,
  i32Load,
  i32Store,
} from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, ERR_CONVERGENCE } from "./kernels";

export const KERNEL_LINEAR: i32 = 0;
export const KERNEL_POLY: i32 = 1;
export const KERNEL_RBF: i32 = 2;
export const KERNEL_SIGMOID: i32 = 3;

const TAU: f64 = 1e-12;
const INF: f64 = 1e300;
const LOWER: i32 = 0;
const UPPER: i32 = 1;
const FREE: i32 = 2;

@inline
function rowDot(
  X: usize,
  i: i32,
  j: i32,
  n: i32,
): f64 {
  let s: f64 = 0;
  const bi = i * n;
  const bj = j * n;
  for (let k: i32 = 0; k < n; k++) {
    s += f64Load(X, bi + k) * f64Load(X, bj + k);
  }
  return s;
}

@inline
function rowNormSq(X: usize, i: i32, n: i32): f64 {
  let s: f64 = 0;
  const b = i * n;
  for (let k: i32 = 0; k < n; k++) {
    const v = f64Load(X, b + k);
    s += v * v;
  }
  return s;
}

@inline
function powi(base: f64, degree: i32): f64 {
  let tmp: f64 = base;
  let ret: f64 = 1;
  let d = degree;
  if (d < 0) d = -d;
  for (;;) {
    if ((d & 1) != 0) ret *= tmp;
    d = d >> 1;
    if (d == 0) break;
    tmp *= tmp;
  }
  return degree < 0 ? 1.0 / ret : ret;
}

function kernelValue(
  kernelType: i32,
  X: usize,
  i: i32,
  j: i32,
  n: i32,
  gamma: f64,
  degree: i32,
  coef0: f64,
  xSquare: usize,
): f64 {
  if (kernelType == KERNEL_LINEAR) {
    return rowDot(X, i, j, n);
  }
  if (kernelType == KERNEL_POLY) {
    return powi(gamma * rowDot(X, i, j, n) + coef0, degree);
  }
  if (kernelType == KERNEL_RBF) {
    // ‖xᵢ − xⱼ‖² summed from the differences: libsvm's xᵢ² + xⱼ² − 2xᵢ·xⱼ cancels when the features are large.
    let xs: f64 = 0;
    const bi = i * n;
    const bj = j * n;
    for (let t: i32 = 0; t < n; t++) {
      const dt = f64Load(X, bi + t) - f64Load(X, bj + t);
      xs += dt * dt;
    }
    return Math.exp(-gamma * xs);
  }
  // sigmoid
  return Math.tanh(gamma * rowDot(X, i, j, n) + coef0);
}

@inline
function qAt(Q: usize, l: i32, i: i32, j: i32): f32 {
  return f32Load(Q, i * l + j);
}

@inline
function qSet(Q: usize, l: i32, i: i32, j: i32, v: f32): void {
  f32Store(Q, i * l + j, v);
}

function swapF64(buf: usize, i: i32, j: i32): void {
  const t = f64Load(buf, i);
  f64Store(buf, i, f64Load(buf, j));
  f64Store(buf, j, t);
}

function swapI32(buf: usize, i: i32, j: i32): void {
  const t = i32Load(buf, i);
  i32Store(buf, i, i32Load(buf, j));
  i32Store(buf, j, t);
}

function swapRows(X: usize, n: i32, i: i32, j: i32): void {
  if (i == j) return;
  const bi = i * n;
  const bj = j * n;
  for (let k: i32 = 0; k < n; k++) {
    const t = f64Load(X, bi + k);
    f64Store(X, bi + k, f64Load(X, bj + k));
    f64Store(X, bj + k, t);
  }
}

function swapQ(Q: usize, l: i32, i: i32, j: i32): void {
  if (i == j) return;
  // swap rows
  for (let k: i32 = 0; k < l; k++) {
    const a = qAt(Q, l, i, k);
    qSet(Q, l, i, k, qAt(Q, l, j, k));
    qSet(Q, l, j, k, a);
  }
  // swap cols
  for (let k: i32 = 0; k < l; k++) {
    const a = qAt(Q, l, k, i);
    qSet(Q, l, k, i, qAt(Q, l, k, j));
    qSet(Q, l, k, j, a);
  }
}

/**
 * Binary C-SVC SMO (libsvm solve_c_svc + Solver).
 *
 * yLabels: original labels (any two distinct values). Sorted label[0] → +1.
 * outDual[m]: y*alpha in **original** row order (libsvm signed dual).
 * outRho[0], outNIter[0], outLab0[0], outLab1[0].
 *
 * scratch layout (bytes), host sizes ≥:
 *   Xperm[m*n] f64
 *   + yPerm[m] i32 (+1/−1)
 *   + Q[m*m] f32
 *   + QD, alpha, G, Gbar, p, C, xSquare [m each] f64
 *   + status[m] i32, activeSet[m] i32
 *   + origIndex[m] i32  (maps perm position → original row)
 */
/**
 * Kernel C-SVC binary SMO.
 * Cp / Cn: box constraints for dual +1 / −1 after lab0→+1, lab1→−1 mapping
 * (lab0 = sorted smaller label). sampleWeights=0 → unit W; else W[m] f64,
 * C_i = W_i · (Cp if dual +1 else Cn) — libsvm solve_c_svc.
 */
export function kernelSvcFitBinary(
  X: usize,
  yLabels: usize,
  m: i32,
  n: i32,
  kernelType: i32,
  gamma: f64,
  degree: i32,
  coef0: f64,
  Cp: f64,
  Cn: f64,
  sampleWeights: usize,
  eps: f64,
  shrinking: i32,
  maxIter: i32,
  outDual: usize,
  outRho: usize,
  outNIter: usize,
  outLab0: usize,
  outLab1: usize,
  scratch: usize,
): i32 {
  if (m < 2 || n < 1) return ERR_SHAPE;
  if (!(Cp > 0) || !(Cn > 0) || !(eps > 0)) return ERR_DOMAIN;
  if (kernelType < 0 || kernelType > 3) return ERR_DOMAIN;
  if (kernelType == KERNEL_POLY && degree < 1) return ERR_DOMAIN;

  // Find two sorted unique labels
  let lab0 = f64Load(yLabels, 0);
  let lab1 = lab0;
  let foundSecond: i32 = 0;
  for (let i: i32 = 1; i < m; i++) {
    const v = f64Load(yLabels, i);
    if (v != lab0) {
      lab1 = v;
      foundSecond = 1;
      break;
    }
  }
  if (foundSecond == 0) return ERR_DOMAIN;
  if (lab1 < lab0) {
    const t = lab0;
    lab0 = lab1;
    lab1 = t;
  }
  // Ensure only these two labels
  for (let i: i32 = 0; i < m; i++) {
    const v = f64Load(yLabels, i);
    if (v != lab0 && v != lab1) return ERR_DOMAIN;
  }
  f64Store(outLab0, 0, lab0);
  f64Store(outLab1, 0, lab1);

  // Count class 0
  let n0: i32 = 0;
  for (let i: i32 = 0; i < m; i++) {
    if (f64Load(yLabels, i) == lab0) n0++;
  }
  const n1 = m - n0;

  // Scratch pointers
  let p: usize = scratch;
  const Xperm = p;
  p += usize(m * n) * 8;
  const yPerm = p; // i32 ±1
  p += usize(m) * 4;
  const Q = p; // f32 m*m
  p += usize(m * m) * 4;
  const QD = p;
  p += usize(m) * 8;
  const alpha = p;
  p += usize(m) * 8;
  const G = p;
  p += usize(m) * 8;
  const Gbar = p;
  p += usize(m) * 8;
  const pVec = p;
  p += usize(m) * 8;
  const Cbuf = p;
  p += usize(m) * 8;
  const xSquare = p;
  p += usize(m) * 8;
  const status = p; // i32
  p += usize(m) * 4;
  const activeSet = p;
  p += usize(m) * 4;
  const origIndex = p; // i32
  p += usize(m) * 4;

  // Build permutation: all lab0 then lab1
  let w0: i32 = 0;
  let w1: i32 = n0;
  for (let i: i32 = 0; i < m; i++) {
    const dest = f64Load(yLabels, i) == lab0 ? w0++ : w1++;
    i32Store(origIndex, dest, i);
    const src = i * n;
    const dst = dest * n;
    for (let k: i32 = 0; k < n; k++) {
      f64Store(Xperm, dst + k, f64Load(X, src + k));
    }
    i32Store(yPerm, dest, f64Load(yLabels, i) == lab0 ? 1 : -1);
  }

  // xSquare for RBF
  for (let i: i32 = 0; i < m; i++) {
    f64Store(xSquare, i, rowNormSq(Xperm, i, n));
  }

  // Resolve gamma=0 as "use provided"; host computes scale
  if (!(gamma > 0) && kernelType != KERNEL_LINEAR) return ERR_DOMAIN;

  // Fill Qfloat cache and QD
  for (let i: i32 = 0; i < m; i++) {
    const yi = i32Load(yPerm, i);
    const kii = kernelValue(
      kernelType,
      Xperm,
      i,
      i,
      n,
      gamma,
      degree,
      coef0,
      xSquare,
    );
    f64Store(QD, i, kii);
    for (let j: i32 = 0; j < m; j++) {
      const yj = i32Load(yPerm, j);
      const kij = kernelValue(
        kernelType,
        Xperm,
        i,
        j,
        n,
        gamma,
        degree,
        coef0,
        xSquare,
      );
      qSet(Q, m, i, j, f32(f64(yi * yj) * kij));
    }
  }

  // Init solver state — per-sample C_i = W_i · {Cp if yPerm=+1 else Cn}
  for (let i: i32 = 0; i < m; i++) {
    f64Store(alpha, i, 0);
    f64Store(pVec, i, -1);
    const orig = i32Load(origIndex, i);
    const w =
      sampleWeights == 0 ? 1.0 : f64Load(sampleWeights, orig);
    if (!(w >= 0)) return ERR_DOMAIN;
    const cBound = (i32Load(yPerm, i) == 1 ? Cp : Cn) * w;
    if (!(cBound > 0)) return ERR_DOMAIN;
    f64Store(Cbuf, i, cBound);
    f64Store(G, i, -1);
    f64Store(Gbar, i, 0);
    i32Store(status, i, LOWER);
    i32Store(activeSet, i, i);
  }

  let activeSize: i32 = m;
  let unshrink: i32 = 0;
  let iter: i32 = 0;
  let counter: i32 = min(m, 1000) + 1;
  const useShrink = shrinking != 0;
  // libsvm's own cap when max_iter = −1: max(10^7, 100·l) iterations, then a non-converged result (scikit-learn
  // warns). Without it an ill-conditioned problem (e.g. a degree-3 polynomial kernel on unscaled data with a tight
  // tol) loops practically forever.
  const limit = maxIter < 0 ? (m > 21474836 ? 0x7fffffff : max(10000000, 100 * m)) : maxIter;

  let capped = false;
  while (true) {
    if (iter >= limit) {
      // libsvm: on reaching the cap, reconstruct the gradient if shrunk, warn, and keep the current solution
      // (rho and the dual coefficients are computed from it below; the caller reports non-convergence).
      if (activeSize < m) {
          for (let j: i32 = activeSize; j < m; j++) {
            f64Store(G, j, f64Load(Gbar, j) + f64Load(pVec, j));
          }
          let nrFree: i32 = 0;
          for (let j: i32 = 0; j < activeSize; j++) {
            if (i32Load(status, j) == FREE) nrFree++;
          }
          if (nrFree * m > 2 * activeSize * (m - activeSize)) {
            for (let i: i32 = activeSize; i < m; i++) {
              let s = f64Load(G, i);
              for (let j: i32 = 0; j < activeSize; j++) {
                if (i32Load(status, j) == FREE) {
                  s += f64Load(alpha, j) * f64(qAt(Q, m, i, j));
                }
              }
              f64Store(G, i, s);
            }
          } else {
            for (let i: i32 = 0; i < activeSize; i++) {
              if (i32Load(status, i) == FREE) {
                const ai = f64Load(alpha, i);
                for (let j: i32 = activeSize; j < m; j++) {
                  f64Store(G, j, f64Load(G, j) + ai * f64(qAt(Q, m, i, j)));
                }
              }
            }
          }
        }
      activeSize = m;
      capped = true;
      break;
    }
    counter--;
    if (counter == 0) {
      counter = min(m, 1000);
      if (useShrink) {
        // do_shrinking
        let Gmax1: f64 = -INF;
        let Gmax2: f64 = -INF;
        for (let i: i32 = 0; i < activeSize; i++) {
          const yi = i32Load(yPerm, i);
          const Gi = f64Load(G, i);
          if (yi == 1) {
            if (i32Load(status, i) != UPPER && -Gi >= Gmax1) Gmax1 = -Gi;
            if (i32Load(status, i) != LOWER && Gi >= Gmax2) Gmax2 = Gi;
          } else {
            if (i32Load(status, i) != UPPER && -Gi >= Gmax2) Gmax2 = -Gi;
            if (i32Load(status, i) != LOWER && Gi >= Gmax1) Gmax1 = Gi;
          }
        }
        if (unshrink == 0 && Gmax1 + Gmax2 <= eps * 10.0) {
          unshrink = 1;
          // reconstruct_gradient
          if (activeSize < m) {
            for (let j: i32 = activeSize; j < m; j++) {
              f64Store(G, j, f64Load(Gbar, j) + f64Load(pVec, j));
            }
            let nrFree: i32 = 0;
            for (let j: i32 = 0; j < activeSize; j++) {
              if (i32Load(status, j) == FREE) nrFree++;
            }
            if (nrFree * m > 2 * activeSize * (m - activeSize)) {
              for (let i: i32 = activeSize; i < m; i++) {
                let s = f64Load(G, i);
                for (let j: i32 = 0; j < activeSize; j++) {
                  if (i32Load(status, j) == FREE) {
                    s += f64Load(alpha, j) * f64(qAt(Q, m, i, j));
                  }
                }
                f64Store(G, i, s);
              }
            } else {
              for (let i: i32 = 0; i < activeSize; i++) {
                if (i32Load(status, i) == FREE) {
                  const ai = f64Load(alpha, i);
                  for (let j: i32 = activeSize; j < m; j++) {
                    f64Store(
                      G,
                      j,
                      f64Load(G, j) + ai * f64(qAt(Q, m, i, j)),
                    );
                  }
                }
              }
            }
          }
          activeSize = m;
        }
        let i: i32 = 0;
        while (i < activeSize) {
          const shrinkI = beShrunk(status, yPerm, G, i, Gmax1, Gmax2);
          if (shrinkI != 0) {
            activeSize--;
            while (activeSize > i) {
              if (beShrunk(status, yPerm, G, activeSize, Gmax1, Gmax2) == 0) {
                swapAll(
                  Xperm,
                  n,
                  Q,
                  m,
                  yPerm,
                  G,
                  status,
                  alpha,
                  pVec,
                  activeSet,
                  Gbar,
                  Cbuf,
                  QD,
                  xSquare,
                  origIndex,
                  i,
                  activeSize,
                );
                break;
              }
              activeSize--;
            }
          } else {
            i++;
          }
        }
      }
    }

    let Gmax: f64 = -INF;
    let Gmax2: f64 = -INF;
    let GmaxIdx: i32 = -1;
    let GminIdx: i32 = -1;
    let objDiffMin: f64 = INF;
    for (let t: i32 = 0; t < activeSize; t++) {
      if (i32Load(yPerm, t) == 1) {
        if (i32Load(status, t) != UPPER && -f64Load(G, t) >= Gmax) {
          Gmax = -f64Load(G, t);
          GmaxIdx = t;
        }
      } else {
        if (i32Load(status, t) != LOWER && f64Load(G, t) >= Gmax) {
          Gmax = f64Load(G, t);
          GmaxIdx = t;
        }
      }
    }
    if (GmaxIdx != -1) {
      for (let j: i32 = 0; j < activeSize; j++) {
        if (i32Load(yPerm, j) == 1) {
          if (i32Load(status, j) != LOWER) {
            const gradDiff = Gmax + f64Load(G, j);
            if (f64Load(G, j) >= Gmax2) Gmax2 = f64Load(G, j);
            if (gradDiff > 0) {
              let quad =
                f64Load(QD, GmaxIdx) +
                f64Load(QD, j) -
                2.0 *
                  f64(i32Load(yPerm, GmaxIdx)) *
                  f64(qAt(Q, m, GmaxIdx, j));
              let objDiff: f64;
              if (quad > 0) objDiff = -(gradDiff * gradDiff) / quad;
              else objDiff = -(gradDiff * gradDiff) / TAU;
              if (objDiff <= objDiffMin) {
                GminIdx = j;
                objDiffMin = objDiff;
              }
            }
          }
        } else {
          if (i32Load(status, j) != UPPER) {
            const gradDiff = Gmax - f64Load(G, j);
            if (-f64Load(G, j) >= Gmax2) Gmax2 = -f64Load(G, j);
            if (gradDiff > 0) {
              let quad =
                f64Load(QD, GmaxIdx) +
                f64Load(QD, j) +
                2.0 *
                  f64(i32Load(yPerm, GmaxIdx)) *
                  f64(qAt(Q, m, GmaxIdx, j));
              let objDiff: f64;
              if (quad > 0) objDiff = -(gradDiff * gradDiff) / quad;
              else objDiff = -(gradDiff * gradDiff) / TAU;
              if (objDiff <= objDiffMin) {
                GminIdx = j;
                objDiffMin = objDiff;
              }
            }
          }
        }
      }
    }
    if (Gmax + Gmax2 < eps || GminIdx == -1) {
      // reconstruct + retry
      if (activeSize < m) {
        for (let j: i32 = activeSize; j < m; j++) {
          f64Store(G, j, f64Load(Gbar, j) + f64Load(pVec, j));
        }
        let nrFree: i32 = 0;
        for (let j: i32 = 0; j < activeSize; j++) {
          if (i32Load(status, j) == FREE) nrFree++;
        }
        if (nrFree * m > 2 * activeSize * (m - activeSize)) {
          for (let i: i32 = activeSize; i < m; i++) {
            let s = f64Load(G, i);
            for (let j: i32 = 0; j < activeSize; j++) {
              if (i32Load(status, j) == FREE) {
                s += f64Load(alpha, j) * f64(qAt(Q, m, i, j));
              }
            }
            f64Store(G, i, s);
          }
        } else {
          for (let i: i32 = 0; i < activeSize; i++) {
            if (i32Load(status, i) == FREE) {
              const ai = f64Load(alpha, i);
              for (let j: i32 = activeSize; j < m; j++) {
                f64Store(G, j, f64Load(G, j) + ai * f64(qAt(Q, m, i, j)));
              }
            }
          }
        }
      }
      activeSize = m;
      // reselect
      Gmax = -INF;
      Gmax2 = -INF;
      GmaxIdx = -1;
      GminIdx = -1;
      objDiffMin = INF;
      for (let t: i32 = 0; t < activeSize; t++) {
        if (i32Load(yPerm, t) == 1) {
          if (i32Load(status, t) != UPPER && -f64Load(G, t) >= Gmax) {
            Gmax = -f64Load(G, t);
            GmaxIdx = t;
          }
        } else {
          if (i32Load(status, t) != LOWER && f64Load(G, t) >= Gmax) {
            Gmax = f64Load(G, t);
            GmaxIdx = t;
          }
        }
      }
      if (GmaxIdx != -1) {
        for (let j: i32 = 0; j < activeSize; j++) {
          if (i32Load(yPerm, j) == 1) {
            if (i32Load(status, j) != LOWER) {
              const gradDiff = Gmax + f64Load(G, j);
              if (f64Load(G, j) >= Gmax2) Gmax2 = f64Load(G, j);
              if (gradDiff > 0) {
                let quad =
                  f64Load(QD, GmaxIdx) +
                  f64Load(QD, j) -
                  2.0 *
                    f64(i32Load(yPerm, GmaxIdx)) *
                    f64(qAt(Q, m, GmaxIdx, j));
                let objDiff: f64;
                if (quad > 0) objDiff = -(gradDiff * gradDiff) / quad;
                else objDiff = -(gradDiff * gradDiff) / TAU;
                if (objDiff <= objDiffMin) {
                  GminIdx = j;
                  objDiffMin = objDiff;
                }
              }
            }
          } else {
            if (i32Load(status, j) != UPPER) {
              const gradDiff = Gmax - f64Load(G, j);
              if (-f64Load(G, j) >= Gmax2) Gmax2 = -f64Load(G, j);
              if (gradDiff > 0) {
                let quad =
                  f64Load(QD, GmaxIdx) +
                  f64Load(QD, j) +
                  2.0 *
                    f64(i32Load(yPerm, GmaxIdx)) *
                    f64(qAt(Q, m, GmaxIdx, j));
                let objDiff: f64;
                if (quad > 0) objDiff = -(gradDiff * gradDiff) / quad;
                else objDiff = -(gradDiff * gradDiff) / TAU;
                if (objDiff <= objDiffMin) {
                  GminIdx = j;
                  objDiffMin = objDiff;
                }
              }
            }
          }
        }
      }
      if (Gmax + Gmax2 < eps || GminIdx == -1) break;
      counter = 1;
    }

    const i = GmaxIdx;
    const j = GminIdx;
    iter++;

    const Qi_j = f64(qAt(Q, m, i, j));
    const C_i = f64Load(Cbuf, i);
    const C_j = f64Load(Cbuf, j);
    const old_i = f64Load(alpha, i);
    const old_j = f64Load(alpha, j);
    const yi = i32Load(yPerm, i);
    const yj = i32Load(yPerm, j);

    if (yi != yj) {
      let quad = f64Load(QD, i) + f64Load(QD, j) + 2.0 * Qi_j;
      if (quad <= 0) quad = TAU;
      const delta = (-f64Load(G, i) - f64Load(G, j)) / quad;
      const diff = f64Load(alpha, i) - f64Load(alpha, j);
      f64Store(alpha, i, f64Load(alpha, i) + delta);
      f64Store(alpha, j, f64Load(alpha, j) + delta);
      if (diff > 0) {
        if (f64Load(alpha, j) < 0) {
          f64Store(alpha, j, 0);
          f64Store(alpha, i, diff);
        }
      } else {
        if (f64Load(alpha, i) < 0) {
          f64Store(alpha, i, 0);
          f64Store(alpha, j, -diff);
        }
      }
      if (diff > C_i - C_j) {
        if (f64Load(alpha, i) > C_i) {
          f64Store(alpha, i, C_i);
          f64Store(alpha, j, C_i - diff);
        }
      } else {
        if (f64Load(alpha, j) > C_j) {
          f64Store(alpha, j, C_j);
          f64Store(alpha, i, C_j + diff);
        }
      }
    } else {
      let quad = f64Load(QD, i) + f64Load(QD, j) - 2.0 * Qi_j;
      if (quad <= 0) quad = TAU;
      const delta = (f64Load(G, i) - f64Load(G, j)) / quad;
      const sum = f64Load(alpha, i) + f64Load(alpha, j);
      f64Store(alpha, i, f64Load(alpha, i) - delta);
      f64Store(alpha, j, f64Load(alpha, j) + delta);
      if (sum > C_i) {
        if (f64Load(alpha, i) > C_i) {
          f64Store(alpha, i, C_i);
          f64Store(alpha, j, sum - C_i);
        }
      } else {
        if (f64Load(alpha, j) < 0) {
          f64Store(alpha, j, 0);
          f64Store(alpha, i, sum);
        }
      }
      if (sum > C_j) {
        if (f64Load(alpha, j) > C_j) {
          f64Store(alpha, j, C_j);
          f64Store(alpha, i, sum - C_j);
        }
      } else {
        if (f64Load(alpha, i) < 0) {
          f64Store(alpha, i, 0);
          f64Store(alpha, j, sum);
        }
      }
    }

    const dai = f64Load(alpha, i) - old_i;
    const daj = f64Load(alpha, j) - old_j;
    for (let k: i32 = 0; k < activeSize; k++) {
      f64Store(
        G,
        k,
        f64Load(G, k) +
          f64(qAt(Q, m, i, k)) * dai +
          f64(qAt(Q, m, j, k)) * daj,
      );
    }

    const ui = i32Load(status, i) == UPPER ? 1 : 0;
    const uj = i32Load(status, j) == UPPER ? 1 : 0;
    // update status
    if (f64Load(alpha, i) >= C_i) i32Store(status, i, UPPER);
    else if (f64Load(alpha, i) <= 0) i32Store(status, i, LOWER);
    else i32Store(status, i, FREE);
    if (f64Load(alpha, j) >= C_j) i32Store(status, j, UPPER);
    else if (f64Load(alpha, j) <= 0) i32Store(status, j, LOWER);
    else i32Store(status, j, FREE);

    if (ui != (i32Load(status, i) == UPPER ? 1 : 0)) {
      if (ui != 0) {
        for (let k: i32 = 0; k < m; k++) {
          f64Store(Gbar, k, f64Load(Gbar, k) - C_i * f64(qAt(Q, m, i, k)));
        }
      } else {
        for (let k: i32 = 0; k < m; k++) {
          f64Store(Gbar, k, f64Load(Gbar, k) + C_i * f64(qAt(Q, m, i, k)));
        }
      }
    }
    if (uj != (i32Load(status, j) == UPPER ? 1 : 0)) {
      if (uj != 0) {
        for (let k: i32 = 0; k < m; k++) {
          f64Store(Gbar, k, f64Load(Gbar, k) - C_j * f64(qAt(Q, m, j, k)));
        }
      } else {
        for (let k: i32 = 0; k < m; k++) {
          f64Store(Gbar, k, f64Load(Gbar, k) + C_j * f64(qAt(Q, m, j, k)));
        }
      }
    }

  }

  // rho
  let nrFree: i32 = 0;
  let ub: f64 = INF;
  let lb: f64 = -INF;
  let sumFree: f64 = 0;
  for (let i: i32 = 0; i < activeSize; i++) {
    const yG = f64(i32Load(yPerm, i)) * f64Load(G, i);
    const st = i32Load(status, i);
    if (st == UPPER) {
      if (i32Load(yPerm, i) == -1) {
        if (yG < ub) ub = yG;
      } else {
        if (yG > lb) lb = yG;
      }
    } else if (st == LOWER) {
      if (i32Load(yPerm, i) == 1) {
        if (yG < ub) ub = yG;
      } else {
        if (yG > lb) lb = yG;
      }
    } else {
      nrFree++;
      sumFree += yG;
    }
  }
  const rho = nrFree > 0 ? sumFree / f64(nrFree) : (ub + lb) / 2.0;
  f64Store(outRho, 0, rho);
  f64Store(outNIter, 0, f64(iter));

  // dual_orig[origIndex[i]] = alpha[i] * yPerm[i] (both swapped together)
  for (let i: i32 = 0; i < m; i++) f64Store(outDual, i, 0);
  for (let i: i32 = 0; i < m; i++) {
    const orig = i32Load(origIndex, i);
    const signed = f64Load(alpha, i) * f64(i32Load(yPerm, i));
    f64Store(outDual, orig, signed);
  }

  // silence unused n1 (kept for clarity of class counts)
  if (n1 < 0) return ERR_SHAPE;

  return capped ? ERR_CONVERGENCE : OK;
}

function beShrunk(
  status: usize,
  yPerm: usize,
  G: usize,
  i: i32,
  Gmax1: f64,
  Gmax2: f64,
): i32 {
  const st = i32Load(status, i);
  const yi = i32Load(yPerm, i);
  const Gi = f64Load(G, i);
  if (st == UPPER) {
    if (yi == 1) return -Gi > Gmax1 ? 1 : 0;
    return -Gi > Gmax2 ? 1 : 0;
  }
  if (st == LOWER) {
    if (yi == 1) return Gi > Gmax2 ? 1 : 0;
    return Gi > Gmax1 ? 1 : 0;
  }
  return 0;
}

function swapAll(
  Xperm: usize,
  n: i32,
  Q: usize,
  m: i32,
  yPerm: usize,
  G: usize,
  status: usize,
  alpha: usize,
  pVec: usize,
  activeSet: usize,
  Gbar: usize,
  Cbuf: usize,
  QD: usize,
  xSquare: usize,
  origIndex: usize,
  i: i32,
  j: i32,
): void {
  swapRows(Xperm, n, i, j);
  swapQ(Q, m, i, j);
  swapI32(yPerm, i, j);
  swapF64(G, i, j);
  swapI32(status, i, j);
  swapF64(alpha, i, j);
  swapF64(pVec, i, j);
  swapI32(activeSet, i, j);
  swapF64(Gbar, i, j);
  swapF64(Cbuf, i, j);
  swapF64(QD, i, j);
  swapF64(xSquare, i, j);
  swapI32(origIndex, i, j);
}

/**
 * Decision values for kernel SVC (binary64 kernel eval — not Qfloat).
 * dual[m] is y*alpha in training row order; Xtrain[m*n]; returns scores[nQuery].
 * Score is raw libsvm sum — host flips sign for sklearn decision_function.
 */
export function kernelSvcDecision(
  Xquery: usize,
  nQuery: i32,
  Xtrain: usize,
  dual: usize,
  m: i32,
  n: i32,
  kernelType: i32,
  gamma: f64,
  degree: i32,
  coef0: f64,
  rho: f64,
  outScores: usize,
): i32 {
  if (nQuery < 1 || m < 1 || n < 1) return ERR_SHAPE;
  for (let q: i32 = 0; q < nQuery; q++) {
    let s: f64 = 0;
    for (let i: i32 = 0; i < m; i++) {
      const a = f64Load(dual, i);
      if (a == 0) continue;
      // kernel between train i and query q
      let k: f64 = 0;
      if (kernelType == KERNEL_LINEAR) {
        let d: f64 = 0;
        const bi = i * n;
        const bq = q * n;
        for (let t: i32 = 0; t < n; t++) {
          d += f64Load(Xtrain, bi + t) * f64Load(Xquery, bq + t);
        }
        k = d;
      } else if (kernelType == KERNEL_POLY) {
        let d: f64 = 0;
        const bi = i * n;
        const bq = q * n;
        for (let t: i32 = 0; t < n; t++) {
          d += f64Load(Xtrain, bi + t) * f64Load(Xquery, bq + t);
        }
        k = powi(gamma * d + coef0, degree);
      } else if (kernelType == KERNEL_RBF) {
        // ‖xᵢ − x_q‖² from the differences (no x² + y² − 2xy cancellation).
        let d2: f64 = 0;
        const bi = i * n;
        const bq = q * n;
        for (let t: i32 = 0; t < n; t++) {
          const dt = f64Load(Xtrain, bi + t) - f64Load(Xquery, bq + t);
          d2 += dt * dt;
        }
        k = Math.exp(-gamma * d2);
      } else {
        let d: f64 = 0;
        const bi = i * n;
        const bq = q * n;
        for (let t: i32 = 0; t < n; t++) {
          d += f64Load(Xtrain, bi + t) * f64Load(Xquery, bq + t);
        }
        k = Math.tanh(gamma * d + coef0);
      }
      s += a * k;
    }
    f64Store(outScores, q, s - rho);
  }
  return OK;
}

/** Host helper: bytes needed for kernelSvcFitBinary scratch. */
export function kernelSvcScratchBytes(m: i32, n: i32): i32 {
  // Xperm + yPerm + Q + 7*m f64 + 3*m i32
  return (
    m * n * 8 +
    m * 4 +
    m * m * 4 +
    7 * m * 8 +
    3 * m * 4 +
    64
  );
}

/**
 * ε-SVR SMO (libsvm solve_epsilon_svr + Solver + SVR_Q).
 *
 * Expands to 2m dual variables: α⁺ (sign +1, p=ε−y) and α⁻ (sign −1, p=ε+y).
 * Qfloat Gram is (2m)×(2m) with Q_ij = sign_i·sign_j·K(x_{i%m}, x_{j%m}).
 * outDual[m] = α⁺ − α⁻ in training row order (libsvm / sklearn dual_coef sign).
 * Prediction: Σ dual_i K(x_i, x) − rho.
 *
 * scratch: Q[(2m)²] f32 + QD/alpha/G/Gbar/p/C [(2m) each] f64
 *          + xSquare[m] f64 + ySign/status/activeSet/virtOrig [(2m) each] i32
 */
export function kernelSvrFit(
  X: usize,
  yTargets: usize,
  m: i32,
  n: i32,
  kernelType: i32,
  gamma: f64,
  degree: i32,
  coef0: f64,
  C: f64,
  epsilon: f64,
  eps: f64,
  shrinking: i32,
  maxIter: i32,
  outDual: usize,
  outRho: usize,
  outNIter: usize,
  scratch: usize,
): i32 {
  if (m < 1 || n < 1) return ERR_SHAPE;
  if (!(C > 0) || !(eps > 0) || epsilon < 0) return ERR_DOMAIN;
  if (kernelType < 0 || kernelType > 3) return ERR_DOMAIN;
  if (kernelType == KERNEL_POLY && degree < 1) return ERR_DOMAIN;
  if (!(gamma > 0) && kernelType != KERNEL_LINEAR) return ERR_DOMAIN;

  const L: i32 = m * 2;

  let p: usize = scratch;
  const Q = p;
  p += usize(L * L) * 4;
  const QD = p;
  p += usize(L) * 8;
  const alpha = p;
  p += usize(L) * 8;
  const G = p;
  p += usize(L) * 8;
  const Gbar = p;
  p += usize(L) * 8;
  const pVec = p;
  p += usize(L) * 8;
  const Cbuf = p;
  p += usize(L) * 8;
  const xSquare = p;
  p += usize(m) * 8;
  const ySign = p; // i32 ±1
  p += usize(L) * 4;
  const status = p;
  p += usize(L) * 4;
  const activeSet = p;
  p += usize(L) * 4;
  const virtOrig = p; // original virtual index 0..2m-1
  p += usize(L) * 4;

  for (let i: i32 = 0; i < m; i++) {
    f64Store(xSquare, i, rowNormSq(X, i, n));
  }

  // Build SVR_Q and linear term (libsvm solve_epsilon_svr)
  for (let i: i32 = 0; i < L; i++) {
    const ri = i < m ? i : i - m;
    const si: i32 = i < m ? 1 : -1;
    i32Store(ySign, i, si);
    i32Store(virtOrig, i, i);
    i32Store(activeSet, i, i);
    const yi = f64Load(yTargets, ri);
    f64Store(pVec, i, i < m ? epsilon - yi : epsilon + yi);
    f64Store(Cbuf, i, C);
    f64Store(alpha, i, 0);
    f64Store(Gbar, i, 0);
    i32Store(status, i, LOWER);

    const kii = kernelValue(
      kernelType,
      X,
      ri,
      ri,
      n,
      gamma,
      degree,
      coef0,
      xSquare,
    );
    f64Store(QD, i, kii);

    for (let j: i32 = 0; j < L; j++) {
      const rj = j < m ? j : j - m;
      const sj: i32 = j < m ? 1 : -1;
      const kij = kernelValue(
        kernelType,
        X,
        ri,
        rj,
        n,
        gamma,
        degree,
        coef0,
        xSquare,
      );
      qSet(Q, L, i, j, f32(f64(si * sj) * kij));
    }
    f64Store(G, i, f64Load(pVec, i));
  }

  let activeSize: i32 = L;
  let unshrink: i32 = 0;
  let iter: i32 = 0;
  let counter: i32 = min(L, 1000) + 1;
  const useShrink = shrinking != 0;
  // libsvm's cap when max_iter = −1 (see kernelSvcFitBinary).
  const limit = maxIter < 0 ? (L > 21474836 ? 0x7fffffff : max(10000000, 100 * L)) : maxIter;

  let capped = false;
  while (true) {
    if (iter >= limit) {
      // libsvm: on reaching the cap, reconstruct the gradient if shrunk, warn, and keep the current solution
      // (rho and the dual coefficients are computed from it below; the caller reports non-convergence).
      if (activeSize < L) {
          for (let j: i32 = activeSize; j < L; j++) {
            f64Store(G, j, f64Load(Gbar, j) + f64Load(pVec, j));
          }
          let nrFree: i32 = 0;
          for (let j: i32 = 0; j < activeSize; j++) {
            if (i32Load(status, j) == FREE) nrFree++;
          }
          if (nrFree * L > 2 * activeSize * (L - activeSize)) {
            for (let i: i32 = activeSize; i < L; i++) {
              let s = f64Load(G, i);
              for (let j: i32 = 0; j < activeSize; j++) {
                if (i32Load(status, j) == FREE) {
                  s += f64Load(alpha, j) * f64(qAt(Q, L, i, j));
                }
              }
              f64Store(G, i, s);
            }
          } else {
            for (let i: i32 = 0; i < activeSize; i++) {
              if (i32Load(status, i) == FREE) {
                const ai = f64Load(alpha, i);
                for (let j: i32 = activeSize; j < L; j++) {
                  f64Store(G, j, f64Load(G, j) + ai * f64(qAt(Q, L, i, j)));
                }
              }
            }
          }
        }
      activeSize = L;
      capped = true;
      break;
    }
    counter--;
    if (counter == 0) {
      counter = min(L, 1000);
      if (useShrink) {
        let Gmax1: f64 = -INF;
        let Gmax2: f64 = -INF;
        for (let i: i32 = 0; i < activeSize; i++) {
          const yi = i32Load(ySign, i);
          const Gi = f64Load(G, i);
          if (yi == 1) {
            if (i32Load(status, i) != UPPER && -Gi >= Gmax1) Gmax1 = -Gi;
            if (i32Load(status, i) != LOWER && Gi >= Gmax2) Gmax2 = Gi;
          } else {
            if (i32Load(status, i) != UPPER && -Gi >= Gmax2) Gmax2 = -Gi;
            if (i32Load(status, i) != LOWER && Gi >= Gmax1) Gmax1 = Gi;
          }
        }
        if (unshrink == 0 && Gmax1 + Gmax2 <= eps * 10.0) {
          unshrink = 1;
          if (activeSize < L) {
            for (let j: i32 = activeSize; j < L; j++) {
              f64Store(G, j, f64Load(Gbar, j) + f64Load(pVec, j));
            }
            let nrFree: i32 = 0;
            for (let j: i32 = 0; j < activeSize; j++) {
              if (i32Load(status, j) == FREE) nrFree++;
            }
            if (nrFree * L > 2 * activeSize * (L - activeSize)) {
              for (let i: i32 = activeSize; i < L; i++) {
                let s = f64Load(G, i);
                for (let j: i32 = 0; j < activeSize; j++) {
                  if (i32Load(status, j) == FREE) {
                    s += f64Load(alpha, j) * f64(qAt(Q, L, i, j));
                  }
                }
                f64Store(G, i, s);
              }
            } else {
              for (let i: i32 = 0; i < activeSize; i++) {
                if (i32Load(status, i) == FREE) {
                  const ai = f64Load(alpha, i);
                  for (let j: i32 = activeSize; j < L; j++) {
                    f64Store(
                      G,
                      j,
                      f64Load(G, j) + ai * f64(qAt(Q, L, i, j)),
                    );
                  }
                }
              }
            }
          }
          activeSize = L;
        }
        let i: i32 = 0;
        while (i < activeSize) {
          const shrinkI = beShrunk(status, ySign, G, i, Gmax1, Gmax2);
          if (shrinkI != 0) {
            activeSize--;
            while (activeSize > i) {
              if (beShrunk(status, ySign, G, activeSize, Gmax1, Gmax2) == 0) {
                swapSvr(
                  Q,
                  L,
                  ySign,
                  G,
                  status,
                  alpha,
                  pVec,
                  activeSet,
                  Gbar,
                  Cbuf,
                  QD,
                  virtOrig,
                  i,
                  activeSize,
                );
                break;
              }
              activeSize--;
            }
          } else {
            i++;
          }
        }
      }
    }

    let Gmax: f64 = -INF;
    let Gmax2: f64 = -INF;
    let GmaxIdx: i32 = -1;
    let GminIdx: i32 = -1;
    let objDiffMin: f64 = INF;
    for (let t: i32 = 0; t < activeSize; t++) {
      if (i32Load(ySign, t) == 1) {
        if (i32Load(status, t) != UPPER && -f64Load(G, t) >= Gmax) {
          Gmax = -f64Load(G, t);
          GmaxIdx = t;
        }
      } else {
        if (i32Load(status, t) != LOWER && f64Load(G, t) >= Gmax) {
          Gmax = f64Load(G, t);
          GmaxIdx = t;
        }
      }
    }
    if (GmaxIdx != -1) {
      for (let j: i32 = 0; j < activeSize; j++) {
        if (i32Load(ySign, j) == 1) {
          if (i32Load(status, j) != LOWER) {
            const gradDiff = Gmax + f64Load(G, j);
            if (f64Load(G, j) >= Gmax2) Gmax2 = f64Load(G, j);
            if (gradDiff > 0) {
              let quad =
                f64Load(QD, GmaxIdx) +
                f64Load(QD, j) -
                2.0 *
                  f64(i32Load(ySign, GmaxIdx)) *
                  f64(qAt(Q, L, GmaxIdx, j));
              let objDiff: f64;
              if (quad > 0) objDiff = -(gradDiff * gradDiff) / quad;
              else objDiff = -(gradDiff * gradDiff) / TAU;
              if (objDiff <= objDiffMin) {
                GminIdx = j;
                objDiffMin = objDiff;
              }
            }
          }
        } else {
          if (i32Load(status, j) != UPPER) {
            const gradDiff = Gmax - f64Load(G, j);
            if (-f64Load(G, j) >= Gmax2) Gmax2 = -f64Load(G, j);
            if (gradDiff > 0) {
              let quad =
                f64Load(QD, GmaxIdx) +
                f64Load(QD, j) +
                2.0 *
                  f64(i32Load(ySign, GmaxIdx)) *
                  f64(qAt(Q, L, GmaxIdx, j));
              let objDiff: f64;
              if (quad > 0) objDiff = -(gradDiff * gradDiff) / quad;
              else objDiff = -(gradDiff * gradDiff) / TAU;
              if (objDiff <= objDiffMin) {
                GminIdx = j;
                objDiffMin = objDiff;
              }
            }
          }
        }
      }
    }
    if (Gmax + Gmax2 < eps || GminIdx == -1) {
      if (activeSize < L) {
        for (let j: i32 = activeSize; j < L; j++) {
          f64Store(G, j, f64Load(Gbar, j) + f64Load(pVec, j));
        }
        let nrFree: i32 = 0;
        for (let j: i32 = 0; j < activeSize; j++) {
          if (i32Load(status, j) == FREE) nrFree++;
        }
        if (nrFree * L > 2 * activeSize * (L - activeSize)) {
          for (let i: i32 = activeSize; i < L; i++) {
            let s = f64Load(G, i);
            for (let j: i32 = 0; j < activeSize; j++) {
              if (i32Load(status, j) == FREE) {
                s += f64Load(alpha, j) * f64(qAt(Q, L, i, j));
              }
            }
            f64Store(G, i, s);
          }
        } else {
          for (let i: i32 = 0; i < activeSize; i++) {
            if (i32Load(status, i) == FREE) {
              const ai = f64Load(alpha, i);
              for (let j: i32 = activeSize; j < L; j++) {
                f64Store(G, j, f64Load(G, j) + ai * f64(qAt(Q, L, i, j)));
              }
            }
          }
        }
        activeSize = L;
        Gmax = -INF;
        Gmax2 = -INF;
        GmaxIdx = -1;
        GminIdx = -1;
        objDiffMin = INF;
        for (let t: i32 = 0; t < activeSize; t++) {
          if (i32Load(ySign, t) == 1) {
            if (i32Load(status, t) != UPPER && -f64Load(G, t) >= Gmax) {
              Gmax = -f64Load(G, t);
              GmaxIdx = t;
            }
          } else {
            if (i32Load(status, t) != LOWER && f64Load(G, t) >= Gmax) {
              Gmax = f64Load(G, t);
              GmaxIdx = t;
            }
          }
        }
        if (GmaxIdx != -1) {
          for (let j: i32 = 0; j < activeSize; j++) {
            if (i32Load(ySign, j) == 1) {
              if (i32Load(status, j) != LOWER) {
                const gradDiff = Gmax + f64Load(G, j);
                if (f64Load(G, j) >= Gmax2) Gmax2 = f64Load(G, j);
                if (gradDiff > 0) {
                  let quad =
                    f64Load(QD, GmaxIdx) +
                    f64Load(QD, j) -
                    2.0 *
                      f64(i32Load(ySign, GmaxIdx)) *
                      f64(qAt(Q, L, GmaxIdx, j));
                  let objDiff: f64;
                  if (quad > 0) objDiff = -(gradDiff * gradDiff) / quad;
                  else objDiff = -(gradDiff * gradDiff) / TAU;
                  if (objDiff <= objDiffMin) {
                    GminIdx = j;
                    objDiffMin = objDiff;
                  }
                }
              }
            } else {
              if (i32Load(status, j) != UPPER) {
                const gradDiff = Gmax - f64Load(G, j);
                if (-f64Load(G, j) >= Gmax2) Gmax2 = -f64Load(G, j);
                if (gradDiff > 0) {
                  let quad =
                    f64Load(QD, GmaxIdx) +
                    f64Load(QD, j) +
                    2.0 *
                      f64(i32Load(ySign, GmaxIdx)) *
                      f64(qAt(Q, L, GmaxIdx, j));
                  let objDiff: f64;
                  if (quad > 0) objDiff = -(gradDiff * gradDiff) / quad;
                  else objDiff = -(gradDiff * gradDiff) / TAU;
                  if (objDiff <= objDiffMin) {
                    GminIdx = j;
                    objDiffMin = objDiff;
                  }
                }
              }
            }
          }
        }
        if (Gmax + Gmax2 < eps || GminIdx == -1) break;
        counter = 1;
      } else {
        break;
      }
    }

    const i = GmaxIdx;
    const j = GminIdx;
    iter++;

    const Qi_j = f64(qAt(Q, L, i, j));
    const C_i = f64Load(Cbuf, i);
    const C_j = f64Load(Cbuf, j);
    const old_i = f64Load(alpha, i);
    const old_j = f64Load(alpha, j);
    const yi = i32Load(ySign, i);
    const yj = i32Load(ySign, j);

    if (yi != yj) {
      let quad = f64Load(QD, i) + f64Load(QD, j) + 2.0 * Qi_j;
      if (quad <= 0) quad = TAU;
      const delta = (-f64Load(G, i) - f64Load(G, j)) / quad;
      const diff = f64Load(alpha, i) - f64Load(alpha, j);
      f64Store(alpha, i, f64Load(alpha, i) + delta);
      f64Store(alpha, j, f64Load(alpha, j) + delta);
      if (diff > 0) {
        if (f64Load(alpha, j) < 0) {
          f64Store(alpha, j, 0);
          f64Store(alpha, i, diff);
        }
      } else {
        if (f64Load(alpha, i) < 0) {
          f64Store(alpha, i, 0);
          f64Store(alpha, j, -diff);
        }
      }
      if (diff > C_i - C_j) {
        if (f64Load(alpha, i) > C_i) {
          f64Store(alpha, i, C_i);
          f64Store(alpha, j, C_i - diff);
        }
      } else {
        if (f64Load(alpha, j) > C_j) {
          f64Store(alpha, j, C_j);
          f64Store(alpha, i, C_j + diff);
        }
      }
    } else {
      let quad = f64Load(QD, i) + f64Load(QD, j) - 2.0 * Qi_j;
      if (quad <= 0) quad = TAU;
      const delta = (f64Load(G, i) - f64Load(G, j)) / quad;
      const sum = f64Load(alpha, i) + f64Load(alpha, j);
      f64Store(alpha, i, f64Load(alpha, i) - delta);
      f64Store(alpha, j, f64Load(alpha, j) + delta);
      if (sum > C_i) {
        if (f64Load(alpha, i) > C_i) {
          f64Store(alpha, i, C_i);
          f64Store(alpha, j, sum - C_i);
        }
      } else {
        if (f64Load(alpha, j) < 0) {
          f64Store(alpha, j, 0);
          f64Store(alpha, i, sum);
        }
      }
      if (sum > C_j) {
        if (f64Load(alpha, j) > C_j) {
          f64Store(alpha, j, C_j);
          f64Store(alpha, i, sum - C_j);
        }
      } else {
        if (f64Load(alpha, i) < 0) {
          f64Store(alpha, i, 0);
          f64Store(alpha, j, sum);
        }
      }
    }

    const dai = f64Load(alpha, i) - old_i;
    const daj = f64Load(alpha, j) - old_j;
    for (let k: i32 = 0; k < activeSize; k++) {
      f64Store(
        G,
        k,
        f64Load(G, k) +
          f64(qAt(Q, L, i, k)) * dai +
          f64(qAt(Q, L, j, k)) * daj,
      );
    }

    const ui = i32Load(status, i) == UPPER ? 1 : 0;
    const uj = i32Load(status, j) == UPPER ? 1 : 0;
    if (f64Load(alpha, i) >= C_i) i32Store(status, i, UPPER);
    else if (f64Load(alpha, i) <= 0) i32Store(status, i, LOWER);
    else i32Store(status, i, FREE);
    if (f64Load(alpha, j) >= C_j) i32Store(status, j, UPPER);
    else if (f64Load(alpha, j) <= 0) i32Store(status, j, LOWER);
    else i32Store(status, j, FREE);

    if (ui != (i32Load(status, i) == UPPER ? 1 : 0)) {
      if (ui != 0) {
        for (let k: i32 = 0; k < L; k++) {
          f64Store(Gbar, k, f64Load(Gbar, k) - C_i * f64(qAt(Q, L, i, k)));
        }
      } else {
        for (let k: i32 = 0; k < L; k++) {
          f64Store(Gbar, k, f64Load(Gbar, k) + C_i * f64(qAt(Q, L, i, k)));
        }
      }
    }
    if (uj != (i32Load(status, j) == UPPER ? 1 : 0)) {
      if (uj != 0) {
        for (let k: i32 = 0; k < L; k++) {
          f64Store(Gbar, k, f64Load(Gbar, k) - C_j * f64(qAt(Q, L, j, k)));
        }
      } else {
        for (let k: i32 = 0; k < L; k++) {
          f64Store(Gbar, k, f64Load(Gbar, k) + C_j * f64(qAt(Q, L, j, k)));
        }
      }
    }
  }

  // rho (same calculate_rho as libsvm Solver)
  let nrFree: i32 = 0;
  let ub: f64 = INF;
  let lb: f64 = -INF;
  let sumFree: f64 = 0;
  for (let i: i32 = 0; i < activeSize; i++) {
    const yG = f64(i32Load(ySign, i)) * f64Load(G, i);
    const st = i32Load(status, i);
    if (st == UPPER) {
      if (i32Load(ySign, i) == -1) {
        if (yG < ub) ub = yG;
      } else {
        if (yG > lb) lb = yG;
      }
    } else if (st == LOWER) {
      if (i32Load(ySign, i) == 1) {
        if (yG < ub) ub = yG;
      } else {
        if (yG > lb) lb = yG;
      }
    } else {
      nrFree++;
      sumFree += yG;
    }
  }
  const rho = nrFree > 0 ? sumFree / f64(nrFree) : (ub + lb) / 2.0;
  f64Store(outRho, 0, rho);
  f64Store(outNIter, 0, f64(iter));

  // Unpermute α⁺ / α⁻ then dual[i] = α⁺[i] − α⁻[i]
  for (let i: i32 = 0; i < m; i++) f64Store(outDual, i, 0);
  // Temporarily reuse QD as alpha2_orig[0..2m)
  for (let i: i32 = 0; i < L; i++) f64Store(QD, i, 0);
  for (let i: i32 = 0; i < L; i++) {
    const orig = i32Load(virtOrig, i);
    f64Store(QD, orig, f64Load(alpha, i));
  }
  for (let i: i32 = 0; i < m; i++) {
    f64Store(outDual, i, f64Load(QD, i) - f64Load(QD, i + m));
  }

  return capped ? ERR_CONVERGENCE : OK;
}

function swapSvr(
  Q: usize,
  L: i32,
  ySign: usize,
  G: usize,
  status: usize,
  alpha: usize,
  pVec: usize,
  activeSet: usize,
  Gbar: usize,
  Cbuf: usize,
  QD: usize,
  virtOrig: usize,
  i: i32,
  j: i32,
): void {
  swapQ(Q, L, i, j);
  swapI32(ySign, i, j);
  swapF64(G, i, j);
  swapI32(status, i, j);
  swapF64(alpha, i, j);
  swapF64(pVec, i, j);
  swapI32(activeSet, i, j);
  swapF64(Gbar, i, j);
  swapF64(Cbuf, i, j);
  swapF64(QD, i, j);
  swapI32(virtOrig, i, j);
}

/**
 * ε-SVR prediction: Σ dual_i K(x_i, x) − rho (binary64 kernels).
 * Reuses the same kernel evaluation path as SVC decision.
 */
export function kernelSvrPredict(
  Xquery: usize,
  nQuery: i32,
  Xtrain: usize,
  dual: usize,
  m: i32,
  n: i32,
  kernelType: i32,
  gamma: f64,
  degree: i32,
  coef0: f64,
  rho: f64,
  outPred: usize,
): i32 {
  return kernelSvcDecision(
    Xquery,
    nQuery,
    Xtrain,
    dual,
    m,
    n,
    kernelType,
    gamma,
    degree,
    coef0,
    rho,
    outPred,
  );
}

/** Host helper: bytes needed for kernelSvrFit scratch (2m dual vars). */
export function kernelSvrScratchBytes(m: i32, n: i32): i32 {
  const L = m * 2;
  // Q + 6*L f64 + xSquare[m] + 4*L i32
  return L * L * 4 + 6 * L * 8 + m * 8 + 4 * L * 4 + 64;
}


/**
 * gamma = "scale" (scikit-learn SVC/SVR): 1 / (n_features · X.var()), where
 * X.var() is the population variance over ALL entries of X (two-pass, so no
 * cancellation for large means). Returns 1.0 when the variance is 0, as sklearn;
 * NaN for a bad shape.
 */
export function svmGammaScale(X: usize, len: i32, nFeat: i32): f64 {
  if (len < 1 || nFeat < 1) return NaN;
  let mean: f64 = 0;
  for (let i = 0; i < len; i++) mean += f64Load(X, i);
  mean /= f64(len);
  let ss: f64 = 0;
  for (let i = 0; i < len; i++) {
    const d = f64Load(X, i) - mean;
    ss += d * d;
  }
  const v = ss / f64(len);
  if (!(v > 0)) return 1.0;
  return 1.0 / (f64(nFeat) * v);
}
