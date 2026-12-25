/**
 * Shared binary64 numerical kernels (decision register F-21).
 * Shape mismatches reject; kernels own output buffers provided by the caller.
 * Missing/non-finite policy: F-05 / F-19 — non-finite input makes the reduction
 * non-finite; empty reductions return an error code.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";

export const OK: i32 = 0;
export const ERR_SHAPE: i32 = -1;
export const ERR_EMPTY: i32 = -2;
export const ERR_DOMAIN: i32 = -3;
export const ERR_NOT_SPD: i32 = -4;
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

export function mean(ptr: usize, n: i32, outPtr: usize): i32 {
  const rc = neumaierSum(ptr, n, outPtr);
  if (rc != OK) return rc;
  f64Store(outPtr, 0, f64Load(outPtr, 0) / f64(n));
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

export function vecAdd(a: usize, b: usize, out: usize, n: i32): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    f64Store(out, i, f64Load(a, i) + f64Load(b, i));
  }
  return OK;
}

export function vecSub(a: usize, b: usize, out: usize, n: i32): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    f64Store(out, i, f64Load(a, i) - f64Load(b, i));
  }
  return OK;
}

export function vecMul(a: usize, b: usize, out: usize, n: i32): i32 {
  if (n < 0) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    f64Store(out, i, f64Load(a, i) * f64Load(b, i));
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

export function dot(a: usize, b: usize, n: i32, outPtr: usize): i32 {
  if (n <= 0) return ERR_EMPTY;
  let sum: f64 = 0;
  let c: f64 = 0;
  for (let i = 0; i < n; i++) {
    const value = f64Load(a, i) * f64Load(b, i);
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

/** C = A (m×k) · B (k×n), row-major. */
export function matmul(
  a: usize,
  m: i32,
  k: i32,
  b: usize,
  n: i32,
  out: usize,
): i32 {
  if (m <= 0 || k <= 0 || n <= 0) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let sum: f64 = 0;
      let c: f64 = 0;
      for (let t = 0; t < k; t++) {
        const value = f64Load(a, i * k + t) * f64Load(b, t * n + j);
        const s = sum + value;
        if (abs(sum) >= abs(value)) {
          c += sum - s + value;
        } else {
          c += value - s + sum;
        }
        sum = s;
      }
      f64Store(out, i * n + j, sum + c);
    }
  }
  return OK;
}

/** out = transpose(A) for A (m×n) row-major → (n×m). */
export function transpose(a: usize, m: i32, n: i32, out: usize): i32 {
  if (m <= 0 || n <= 0) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      f64Store(out, j * m + i, f64Load(a, i * n + j));
    }
  }
  return OK;
}

export function normL1(ptr: usize, n: i32, outPtr: usize): i32 {
  if (n <= 0) return ERR_EMPTY;
  let sum: f64 = 0;
  let c: f64 = 0;
  for (let i = 0; i < n; i++) {
    const value = abs(f64Load(ptr, i));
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

export function normL2(ptr: usize, n: i32, outPtr: usize): i32 {
  if (n <= 0) return ERR_EMPTY;
  let sum: f64 = 0;
  let c: f64 = 0;
  for (let i = 0; i < n; i++) {
    const x = f64Load(ptr, i);
    const value = x * x;
    const t = sum + value;
    if (abs(sum) >= abs(value)) {
      c += sum - t + value;
    } else {
      c += value - t + sum;
    }
    sum = t;
  }
  f64Store(outPtr, 0, sqrt(sum + c));
  return OK;
}

export function normLinf(ptr: usize, n: i32, outPtr: usize): i32 {
  if (n <= 0) return ERR_EMPTY;
  let m: f64 = 0;
  for (let i = 0; i < n; i++) {
    const v = abs(f64Load(ptr, i));
    if (v > m || isNaN(v)) m = v;
  }
  f64Store(outPtr, 0, m);
  return OK;
}

/** Stable row softmax: subtract row max before exp. Row length `n`. */
export function stableSoftmax(ptr: usize, n: i32, out: usize): i32 {
  if (n <= 0) return ERR_EMPTY;
  let maxv = f64Load(ptr, 0);
  for (let i = 1; i < n; i++) {
    const v = f64Load(ptr, i);
    if (v > maxv) maxv = v;
  }
  let sum: f64 = 0;
  let c: f64 = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(f64Load(ptr, i) - maxv);
    f64Store(out, i, e);
    const t = sum + e;
    if (abs(sum) >= abs(e)) {
      c += sum - t + e;
    } else {
      c += e - t + sum;
    }
    sum = t;
  }
  const denom = sum + c;
  if (denom == 0 || !isFinite(denom)) return ERR_DOMAIN;
  for (let i = 0; i < n; i++) {
    f64Store(out, i, f64Load(out, i) / denom);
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

/**
 * Partial sort: rearrange so indices[0..k) are the k smallest (unordered among
 * themselves) using a quickselect-style partition on indices by values.
 */
export function partitionK(
  values: usize,
  n: i32,
  k: i32,
  indices: usize,
): i32 {
  if (n < 0 || k < 0 || k > n) return ERR_SHAPE;
  for (let i = 0; i < n; i++) i32Store(indices, i, i);
  if (k == 0 || k == n) return OK;
  let left = 0;
  let right = n - 1;
  const target = k - 1;
  while (left < right) {
    const pivotVal = f64Load(values, i32Load(indices, (left + right) >>> 1));
    let i = left;
    let j = right;
    while (i <= j) {
      while (f64Load(values, i32Load(indices, i)) < pivotVal) i++;
      while (f64Load(values, i32Load(indices, j)) > pivotVal) j--;
      if (i <= j) {
        const tmp = i32Load(indices, i);
        i32Store(indices, i, i32Load(indices, j));
        i32Store(indices, j, tmp);
        i++;
        j--;
      }
    }
    if (target <= j) right = j;
    else if (target >= i) left = i;
    else break;
  }
  return OK;
}

/** Pairwise distances. metric: 0=euclidean, 1=manhattan, 2=minkowski, 3=cosine, 4=chebyshev, 5=hamming. */
export function pairwiseDistance(
  a: usize,
  b: usize,
  dim: i32,
  metric: i32,
  p: f64,
  outPtr: usize,
): i32 {
  if (dim <= 0) return ERR_SHAPE;
  if (metric == 0) {
    // Euclidean
    let sum: f64 = 0;
    for (let i = 0; i < dim; i++) {
      const d = f64Load(a, i) - f64Load(b, i);
      sum += d * d;
    }
    f64Store(outPtr, 0, sqrt(sum));
    return OK;
  }
  if (metric == 1) {
    let sum: f64 = 0;
    for (let i = 0; i < dim; i++) sum += abs(f64Load(a, i) - f64Load(b, i));
    f64Store(outPtr, 0, sum);
    return OK;
  }
  if (metric == 2) {
    if (p < 1 || !isFinite(p)) return ERR_DOMAIN;
    let sum: f64 = 0;
    for (let i = 0; i < dim; i++) {
      sum += Math.pow(abs(f64Load(a, i) - f64Load(b, i)), p);
    }
    f64Store(outPtr, 0, Math.pow(sum, 1.0 / p));
    return OK;
  }
  if (metric == 3) {
    let dotv: f64 = 0;
    let na: f64 = 0;
    let nb: f64 = 0;
    for (let i = 0; i < dim; i++) {
      const x = f64Load(a, i);
      const y = f64Load(b, i);
      dotv += x * y;
      na += x * x;
      nb += y * y;
    }
    // sklearn cosine_distances: a zero vector has similarity 0 with every vector (distance 1), and the
    // distance is clipped to [0, 2] (1 − cos can round below 0 for parallel vectors).
    if (na == 0 || nb == 0) {
      f64Store(outPtr, 0, 1.0);
      return OK;
    }
    const cos = dotv / (sqrt(na) * sqrt(nb));
    f64Store(outPtr, 0, min(2.0, max(0.0, 1.0 - cos)));
    return OK;
  }
  if (metric == 4) {
    let m: f64 = 0;
    for (let i = 0; i < dim; i++) {
      const d = abs(f64Load(a, i) - f64Load(b, i));
      if (d > m) m = d;
    }
    f64Store(outPtr, 0, m);
    return OK;
  }
  if (metric == 5) {
    let unequal: i32 = 0;
    for (let i = 0; i < dim; i++) {
      if (f64Load(a, i) != f64Load(b, i)) unequal++;
    }
    f64Store(outPtr, 0, f64(unequal) / f64(dim));
    return OK;
  }
  return ERR_DOMAIN;
}

/**
 * Cholesky factorization of SPD n×n matrix A (row-major) → lower L in `out`
 * such that A = L L^T. Returns ERR_NOT_SPD if a diagonal becomes non-positive.
 */
export function cholesky(a: usize, n: i32, out: usize): i32 {
  if (n <= 0) return ERR_SHAPE;
  for (let i = 0; i < n * n; i++) f64Store(out, i, 0);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum: f64 = f64Load(a, i * n + j);
      for (let k = 0; k < j; k++) {
        sum -= f64Load(out, i * n + k) * f64Load(out, j * n + k);
      }
      if (i == j) {
        if (sum <= 0 || !isFinite(sum)) return ERR_NOT_SPD;
        f64Store(out, i * n + j, sqrt(sum));
      } else {
        const diag = f64Load(out, j * n + j);
        if (diag == 0) return ERR_NOT_SPD;
        f64Store(out, i * n + j, sum / diag);
      }
    }
  }
  return OK;
}

/**
 * Thin SVD of A (m×n), m >= n: A = U (m×n) · diag(S) (n) · Vᵀ (n×n), S descending.
 *
 * One-sided (Hestenes) Jacobi on the columns of a copy of A: column pairs are
 * rotated until mutually orthogonal (|u_pᵀu_q| ≤ 1e-15·‖u_p‖‖u_q‖), then
 * σ_j = ‖u_j‖ and u_j ← u_j/σ_j. Works on A itself, not AᵀA, so small singular
 * values keep their relative accuracy (the former Gram-matrix method squared
 * the condition number). A is read only.
 *
 * Sign convention (F-20): the largest-|value| entry of each right singular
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

  // Sign fix (F-20) on V columns; flip the matching U column too.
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
