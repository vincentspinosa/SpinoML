/**
 * Shared binary64 numerical kernels.
 * Shape mismatches reject; kernels own output buffers provided by the caller.
 * Missing/non-finite policy: non-finite input makes the reduction
 * non-finite; empty reductions return an error code.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";

export const OK: i32 = 0;
export const ERR_SHAPE: i32 = -1;
export const ERR_EMPTY: i32 = -2;
export const ERR_DOMAIN: i32 = -3;
export const ERR_CONVERGENCE: i32 = -5;

/** Neumaier compensated summation over `n` f64 values. Empty → ERR_EMPTY. */
export function neumaierSum(ptr: usize, n: i32, outPtr: usize): i32 {
  if (n <= 0) return ERR_EMPTY;
  let sum: f64 = 0;
  let c: f64 = 0;
  for (let i = 0; i < n; i++) {
    const value = f64Load(ptr, i);
    const t = sum + value;
    if (abs(sum) >= abs(value)) {
      c += sum - t + value;
    } else {
      c += value - t + sum;
    }
    sum = t;
  }
  f64Store(outPtr, 0, sum + c);
  return OK;
}

/**
 * Sample variance (ddof = 1) or population variance (ddof = 0).
 * Undefined when n - ddof < 1.
 */
var meanScratch: f64 = 0;

export function variance(ptr: usize, n: i32, ddof: i32, outPtr: usize): i32 {
  if (n - ddof < 1) return ERR_EMPTY;
  // Inline mean to avoid temporary pointer allocation under stub runtime.
  let sumMu: f64 = 0;
  let cMu: f64 = 0;
  for (let i = 0; i < n; i++) {
    const value = f64Load(ptr, i);
    const t = sumMu + value;
    if (abs(sumMu) >= abs(value)) {
      cMu += sumMu - t + value;
    } else {
      cMu += value - t + sumMu;
    }
    sumMu = t;
  }
  meanScratch = (sumMu + cMu) / f64(n);
  const mu = meanScratch;
  let sum: f64 = 0;
  let c: f64 = 0;
  for (let i = 0; i < n; i++) {
    const d = f64Load(ptr, i) - mu;
    const value = d * d;
    const t = sum + value;
    if (abs(sum) >= abs(value)) {
      c += sum - t + value;
    } else {
      c += value - t + sum;
    }
    sum = t;
  }
  f64Store(outPtr, 0, (sum + c) / f64(n - ddof));
  return OK;
}

export function vecSub(a: usize, b: usize, out: usize, n: i32): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    f64Store(out, i, f64Load(a, i) - f64Load(b, i));
  }
  return OK;
}

export function vecDiv(a: usize, b: usize, out: usize, n: i32): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    f64Store(out, i, f64Load(a, i) / f64Load(b, i));
  }
  return OK;
}

/**
 * Hyndman–Fan type 7 quantile for probability p in [0, 1].
 * Values must be finite; missing values are excluded by the host before call.
 * Empty finite set → ERR_EMPTY.
 */
export function quantileType7(sortedPtr: usize, n: i32, p: f64, outPtr: usize): i32 {
  if (n <= 0) return ERR_EMPTY;
  if (p < 0 || p > 1 || !isFinite(p)) return ERR_DOMAIN;
  if (n == 1) {
    f64Store(outPtr, 0, f64Load(sortedPtr, 0));
    return OK;
  }
  const h = 1.0 + f64(n - 1) * p;
  const lo = i32(floor(h)) - 1; // 0-based
  const hi = i32(ceil(h)) - 1;
  const xlo = f64Load(sortedPtr, clampIndex(lo, n));
  const xhi = f64Load(sortedPtr, clampIndex(hi, n));
  const frac = h - floor(h);
  f64Store(outPtr, 0, xlo + frac * (xhi - xlo));
  return OK;
}

/** Between a and b (numpy's _lerp): exactly a when they are equal, where a·(1 − t) + b·t can miss it by one rounding. */
export function between(a: f64, b: f64, t: f64): f64 {
  const d = b - a;
  return t >= 0.5 ? b - d * (1.0 - t) : a + d * t;
}

@inline
function clampIndex(i: i32, n: i32): i32 {
  if (i < 0) return 0;
  if (i >= n) return n - 1;
  return i;
}

/** In-place argsort of f64 values → i32 indices (ascending). */
export function argsort(values: usize, n: i32, indices: usize): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) i32Store(indices, i, i);
  // Heapsort on indices by (value, index) — O(n log n). The index breaks ties, so equal values keep their
  // input order (a stable result, as numpy's kind="stable"): a line ordered by x keeps tied rows in row order.
  for (let start = (n >>> 1) - 1; start >= 0; start--) {
    siftDown(values, indices, start, n);
  }
  for (let end = n - 1; end > 0; end--) {
    const tmp = i32Load(indices, 0);
    i32Store(indices, 0, i32Load(indices, end));
    i32Store(indices, end, tmp);
    siftDown(values, indices, 0, end);
  }
  return OK;
}

/** (value, index) of slot a sorts after that of slot b. */
@inline function sortsAfter(values: usize, a: i32, b: i32): bool {
  const va = f64Load(values, a);
  const vb = f64Load(values, b);
  return va > vb || (va == vb && a > b);
}

function siftDown(values: usize, indices: usize, root: i32, end: i32): void {
  let r = root;
  while (true) {
    let child = (r << 1) + 1;
    if (child >= end) break;
    const right = child + 1;
    if (
      right < end &&
      sortsAfter(values, i32Load(indices, right), i32Load(indices, child))
    ) {
      child = right;
    }
    if (!sortsAfter(values, i32Load(indices, child), i32Load(indices, r))) {
      break;
    }
    const tmp = i32Load(indices, r);
    i32Store(indices, r, i32Load(indices, child));
    i32Store(indices, child, tmp);
    r = child;
  }
}

/** Euclidean distance between two vectors. */
export function euclidean(a: usize, b: usize, dim: i32): f64 {
  let sum: f64 = 0;
  for (let i = 0; i < dim; i++) {
    const d = f64Load(a, i) - f64Load(b, i);
    sum += d * d;
  }
  return sqrt(sum);
}

/**
 * Thin SVD of A (m×n), m >= n: A = U (m×n) · diag(S) (n) · Vᵀ (n×n), S descending.
 *
 * One-sided (Hestenes) Jacobi on the columns of a copy of A: column pairs are
 * rotated until mutually orthogonal (|u_pᵀu_q| ≤ 1e-15·‖u_p‖‖u_q‖), then
 * σ_j = ‖u_j‖ and u_j ← u_j/σ_j. Works on A itself, not AᵀA, so small singular
 * values keep their relative accuracy (a Gram-matrix method squares
 * the condition number). A is read only.
 *
 * Sign convention: the largest-|value| entry of each right singular
 * vector (row of Vᵀ) is made non-negative (first on ties); U follows.
 * Columns with σ_j = 0 get u_j = 0.
 */
export function svdThin(
  a: usize,
  m: i32,
  n: i32,
  uOut: usize,
  sOut: usize,
  vtOut: usize,
  maxSweeps: i32,
): i32 {
  if (m < n || n <= 0 || m <= 0) return ERR_SHAPE;

  // U ← A (working columns), V ← I (stored in vtOut, transposed at the end).
  for (let i = 0; i < m * n; i++) f64Store(uOut, i, f64Load(a, i));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) f64Store(vtOut, i * n + j, i == j ? 1.0 : 0.0);
  }

  const sweeps = maxSweeps > 0 ? maxSweeps : 64;
  let converged = n < 2;
  for (let sweep = 0; sweep < sweeps && !converged; sweep++) {
    let rotations: i32 = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        let alpha: f64 = 0;
        let beta: f64 = 0;
        let gamma: f64 = 0;
        for (let i = 0; i < m; i++) {
          const up = f64Load(uOut, i * n + p);
          const uq = f64Load(uOut, i * n + q);
          alpha += up * up;
          beta += uq * uq;
          gamma += up * uq;
        }
        if (gamma == 0.0 || alpha == 0.0 || beta == 0.0) continue;
        if (abs(gamma) <= 1e-15 * sqrt(alpha * beta)) continue;
        rotations++;
        const zeta = (beta - alpha) / (2.0 * gamma);
        const t =
          (zeta >= 0.0 ? 1.0 : -1.0) / (abs(zeta) + sqrt(1.0 + zeta * zeta));
        const c = 1.0 / sqrt(1.0 + t * t);
        const sn = c * t;
        for (let i = 0; i < m; i++) {
          const up = f64Load(uOut, i * n + p);
          const uq = f64Load(uOut, i * n + q);
          f64Store(uOut, i * n + p, c * up - sn * uq);
          f64Store(uOut, i * n + q, sn * up + c * uq);
        }
        for (let i = 0; i < n; i++) {
          const vp = f64Load(vtOut, i * n + p);
          const vq = f64Load(vtOut, i * n + q);
          f64Store(vtOut, i * n + p, c * vp - sn * vq);
          f64Store(vtOut, i * n + q, sn * vp + c * vq);
        }
      }
    }
    if (rotations == 0) converged = true;
  }
  if (!converged) return ERR_CONVERGENCE;

  // σ_j = ‖u_j‖; normalise U columns.
  for (let j = 0; j < n; j++) {
    let ss: f64 = 0;
    for (let i = 0; i < m; i++) {
      const v = f64Load(uOut, i * n + j);
      ss += v * v;
    }
    const sj = sqrt(ss);
    f64Store(sOut, j, sj);
    for (let i = 0; i < m; i++) {
      f64Store(uOut, i * n + j, sj > 0.0 ? f64Load(uOut, i * n + j) / sj : 0.0);
    }
  }

  // Sort σ descending (selection sort), permuting U and V columns alike.
  for (let i = 0; i < n - 1; i++) {
    let maxIdx = i;
    let maxVal = f64Load(sOut, i);
    for (let j = i + 1; j < n; j++) {
      const v = f64Load(sOut, j);
      if (v > maxVal) {
        maxVal = v;
        maxIdx = j;
      }
    }
    if (maxIdx != i) {
      const tmp = f64Load(sOut, i);
      f64Store(sOut, i, f64Load(sOut, maxIdx));
      f64Store(sOut, maxIdx, tmp);
      for (let r = 0; r < m; r++) {
        const a1 = f64Load(uOut, r * n + i);
        f64Store(uOut, r * n + i, f64Load(uOut, r * n + maxIdx));
        f64Store(uOut, r * n + maxIdx, a1);
      }
      for (let r = 0; r < n; r++) {
        const v1 = f64Load(vtOut, r * n + i);
        f64Store(vtOut, r * n + i, f64Load(vtOut, r * n + maxIdx));
        f64Store(vtOut, r * n + maxIdx, v1);
      }
    }
  }

  // Sign fix on V columns; flip the matching U column too.
  for (let j = 0; j < n; j++) {
    let best = 0;
    let bestAbs: f64 = -1;
    for (let i = 0; i < n; i++) {
      const v = abs(f64Load(vtOut, i * n + j));
      if (v > bestAbs) {
        bestAbs = v;
        best = i;
      }
    }
    if (f64Load(vtOut, best * n + j) < 0) {
      for (let i = 0; i < n; i++) f64Store(vtOut, i * n + j, -f64Load(vtOut, i * n + j));
      for (let i = 0; i < m; i++) f64Store(uOut, i * n + j, -f64Load(uOut, i * n + j));
    }
  }

  // V (in vtOut) → Vᵀ in place.
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const x = f64Load(vtOut, i * n + j);
      f64Store(vtOut, i * n + j, f64Load(vtOut, j * n + i));
      f64Store(vtOut, j * n + i, x);
    }
  }
  return OK;
}
