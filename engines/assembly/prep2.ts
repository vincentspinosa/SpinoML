/**
 * Preprocessing kernels, engines plan Phase 5 part 2: KNN imputation, LOF,
 * Mahalanobis distance, SMOTE, cyclical encoding, row-wise reductions,
 * row-pair vector operations and stable ranking.
 * All matrices are row-major; masks are u8 (1 = present).
 */
import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, cholesky } from "./kernels";
import { ERR_UNDEFINED } from "./metrics";
import { prngSelectStream, prngNextBounded, prngNextF64 } from "./prng";

function u8Load(ptr: usize, i: i32): u8 {
  return load<u8>(ptr + usize(i));
}
function u8Store(ptr: usize, i: i32, v: u8): void {
  store<u8>(ptr + usize(i), v);
}

// ── KNN imputer (sklearn KNNImputer, metric "nan_euclidean") ───────────────

/**
 * nan_euclidean distance between row a of A and row b of B (p columns):
 * sqrt(p / n_common · Σ_common (a − b)²); no common coordinate → NaN.
 */
function nanEuclid(A: usize, va: usize, a: i32, B: usize, vb: usize, b: i32, p: i32): f64 {
  let s: f64 = 0;
  let c: i32 = 0;
  for (let j = 0; j < p; j++) {
    if (u8Load(va, a * p + j) == 0 || u8Load(vb, b * p + j) == 0) continue;
    const d = f64Load(A, a * p + j) - f64Load(B, b * p + j);
    s += d * d;
    c++;
  }
  if (c == 0) return NaN;
  return sqrt((f64(p) / f64(c)) * s);
}

/**
 * Impute every missing cell of Q (n×p) from the k nearest donors of F (m×p)
 * that have that column present. weights 0 = uniform, 1 = 1/distance (zero
 * distance → only exact matches count). No usable donor → colMean[j].
 * scratch: 2m f64 (distances, donor ids as f64).
 */
export function knnImpute(
  F: usize,
  vf: usize,
  m: i32,
  Q: usize,
  vq: usize,
  n: i32,
  p: i32,
  k: i32,
  weights: i32,
  colMean: usize,
  scratch: usize,
  out: usize,
  outValid: usize,
): i32 {
  if (m < 1 || n < 0 || p < 1 || k < 1) return ERR_SHAPE;
  if (weights != 0 && weights != 1) return ERR_DOMAIN;
  const dist = scratch;
  const ids = scratch + usize(m) * 8;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < p; j++) {
      const idx = i * p + j;
      if (u8Load(vq, idx) != 0) {
        f64Store(out, idx, f64Load(Q, idx));
        u8Store(outValid, idx, 1);
        continue;
      }
      // donors: rows of F with column j present and a defined distance
      let cnt: i32 = 0;
      for (let r = 0; r < m; r++) {
        if (u8Load(vf, r * p + j) == 0) continue;
        const d = nanEuclid(Q, vq, i, F, vf, r, p);
        if (isNaN(d)) continue;
        f64Store(dist, cnt, d);
        f64Store(ids, cnt, f64(r));
        cnt++;
      }
      let value: f64;
      if (cnt == 0) {
        value = f64Load(colMean, j);
      } else {
        const kk = k < cnt ? k : cnt;
        // partial selection sort of the kk smallest (stable: lower donor index first)
        for (let a = 0; a < kk; a++) {
          let best = a;
          for (let b = a + 1; b < cnt; b++) {
            const db = f64Load(dist, b);
            const dbest = f64Load(dist, best);
            if (db < dbest || (db == dbest && f64Load(ids, b) < f64Load(ids, best))) best = b;
          }
          if (best != a) {
            const td = f64Load(dist, a);
            f64Store(dist, a, f64Load(dist, best));
            f64Store(dist, best, td);
            const ti = f64Load(ids, a);
            f64Store(ids, a, f64Load(ids, best));
            f64Store(ids, best, ti);
          }
        }
        let sw: f64 = 0;
        let sv: f64 = 0;
        let anyZero = false;
        if (weights == 1) for (let a = 0; a < kk; a++) if (f64Load(dist, a) == 0.0) anyZero = true;
        for (let a = 0; a < kk; a++) {
          const r = i32(f64Load(ids, a));
          const v = f64Load(F, r * p + j);
          const d = f64Load(dist, a);
          const w: f64 = weights == 0 ? 1.0 : anyZero ? (d == 0.0 ? 1.0 : 0.0) : 1.0 / d;
          sw += w;
          sv += w * v;
        }
        value = sv / sw;
      }
      f64Store(out, idx, value);
      u8Store(outValid, idx, 1);
    }
  }
  return OK;
}

// ── Local Outlier Factor (sklearn LocalOutlierFactor) ─────────────────────

function sqDist(A: usize, a: i32, B: usize, b: i32, p: i32): f64 {
  let s: f64 = 0;
  for (let j = 0; j < p; j++) {
    const d = f64Load(A, a * p + j) - f64Load(B, b * p + j);
    s += d * d;
  }
  return s;
}

/** k nearest rows of F to row q of Q (excluding F-row `self`, −1 = none). ids/dists: k each. */
function kNearest(F: usize, m: i32, Q: usize, q: i32, p: i32, k: i32, self: i32, ids: usize, dists: usize): void {
  let filled: i32 = 0;
  for (let r = 0; r < m; r++) {
    if (r == self) continue;
    const d = sqrt(sqDist(Q, q, F, r, p));
    // insertion into a sorted list of size ≤ k (ties: lower index first)
    if (filled < k) {
      let pos = filled;
      while (pos > 0 && f64Load(dists, pos - 1) > d) {
        f64Store(dists, pos, f64Load(dists, pos - 1));
        i32Store(ids, pos, i32Load(ids, pos - 1));
        pos--;
      }
      f64Store(dists, pos, d);
      i32Store(ids, pos, r);
      filled++;
    } else if (d < f64Load(dists, k - 1)) {
      let pos = k - 1;
      while (pos > 0 && f64Load(dists, pos - 1) > d) {
        f64Store(dists, pos, f64Load(dists, pos - 1));
        i32Store(ids, pos, i32Load(ids, pos - 1));
        pos--;
      }
      f64Store(dists, pos, d);
      i32Store(ids, pos, r);
    }
  }
}

/**
 * Fit LOF on F (m×p, complete rows), k neighbours (self excluded).
 * Writes k-distance, lrd and LOF (= −negative_outlier_factor_) per row.
 * scratch: m·k i32 + m·k f64.
 */
export function lofFit(F: usize, m: i32, p: i32, k: i32, scratch: usize, outKdist: usize, outLrd: usize, outLof: usize): i32 {
  if (m < 2 || p < 1 || k < 1 || k >= m) return ERR_SHAPE;
  const ids = scratch;
  const dists = scratch + usize(m * k) * 4;
  for (let i = 0; i < m; i++) {
    kNearest(F, m, F, i, p, k, i, ids + usize(i * k) * 4, dists + usize(i * k) * 8);
    f64Store(outKdist, i, f64Load(dists, i * k + k - 1));
  }
  for (let i = 0; i < m; i++) {
    let s: f64 = 0;
    for (let a = 0; a < k; a++) {
      const nb = i32Load(ids, i * k + a);
      const d = f64Load(dists, i * k + a);
      const kd = f64Load(outKdist, nb);
      s += d > kd ? d : kd;
    }
    f64Store(outLrd, i, 1.0 / (s / f64(k) + 1e-10));
  }
  for (let i = 0; i < m; i++) {
    let s: f64 = 0;
    for (let a = 0; a < k; a++) s += f64Load(outLrd, i32Load(ids, i * k + a));
    f64Store(outLof, i, s / f64(k) / f64Load(outLrd, i));
  }
  return OK;
}

/** LOF of new rows Q (n×p) against a fitted F (novelty scoring). scratch: k i32 + k f64. */
export function lofScore(
  F: usize,
  m: i32,
  p: i32,
  k: i32,
  kdist: usize,
  lrd: usize,
  Q: usize,
  n: i32,
  scratch: usize,
  out: usize,
): i32 {
  if (m < 2 || p < 1 || k < 1 || k > m || n < 0) return ERR_SHAPE;
  const ids = scratch;
  const dists = scratch + usize(k) * 4;
  for (let i = 0; i < n; i++) {
    kNearest(F, m, Q, i, p, k, -1, ids, dists);
    let s: f64 = 0;
    let sl: f64 = 0;
    for (let a = 0; a < k; a++) {
      const nb = i32Load(ids, a);
      const d = f64Load(dists, a);
      const kd = f64Load(kdist, nb);
      s += d > kd ? d : kd;
      sl += f64Load(lrd, nb);
    }
    const lrdQ = 1.0 / (s / f64(k) + 1e-10);
    f64Store(out, i, sl / f64(k) / lrdQ);
  }
  return OK;
}

// ── Mahalanobis (sklearn EmpiricalCovariance) ─────────────────────────────

/**
 * Mean and precision (inverse of the population covariance) of F (m×p).
 * scratch: 3·p² f64. Singular covariance → ERR_UNDEFINED.
 */
export function mahalanobisFit(F: usize, m: i32, p: i32, scratch: usize, outMean: usize, outPrec: usize): i32 {
  if (m < 2 || p < 1) return ERR_SHAPE;
  for (let j = 0; j < p; j++) {
    let s: f64 = 0;
    for (let i = 0; i < m; i++) s += f64Load(F, i * p + j);
    f64Store(outMean, j, s / f64(m));
  }
  const cov = scratch;
  const L = scratch + usize(p * p) * 8;
  for (let a = 0; a < p; a++) {
    for (let b = a; b < p; b++) {
      let s: f64 = 0;
      const ma = f64Load(outMean, a);
      const mb = f64Load(outMean, b);
      for (let i = 0; i < m; i++) s += (f64Load(F, i * p + a) - ma) * (f64Load(F, i * p + b) - mb);
      f64Store(cov, a * p + b, s / f64(m));
      f64Store(cov, b * p + a, s / f64(m));
    }
  }
  if (cholesky(cov, p, L) != OK) return ERR_UNDEFINED;
  // Precision = (L Lᵀ)⁻¹: solve for each unit vector e_c.
  const y = scratch + usize(2 * p * p) * 8;
  for (let c = 0; c < p; c++) {
    for (let i = 0; i < p; i++) {
      let s: f64 = i == c ? 1.0 : 0.0;
      for (let t = 0; t < i; t++) s -= f64Load(L, i * p + t) * f64Load(y, t);
      f64Store(y, i, s / f64Load(L, i * p + i));
    }
    for (let i = p - 1; i >= 0; i--) {
      let s = f64Load(y, i);
      for (let t = i + 1; t < p; t++) s -= f64Load(L, t * p + i) * f64Load(outPrec, t * p + c);
      f64Store(outPrec, i * p + c, s / f64Load(L, i * p + i));
    }
  }
  return OK;
}

/** Squared Mahalanobis distance of each row of X (n×p); a row with a missing cell → missing. */
export function mahalanobisDist(X: usize, valid: usize, n: i32, p: i32, mean: usize, prec: usize, out: usize, outValid: usize): i32 {
  if (n < 0 || p < 1) return ERR_SHAPE;
  for (let i = 0; i < n; i++) {
    let ok = true;
    for (let j = 0; j < p; j++) if (u8Load(valid, i * p + j) == 0) ok = false;
    if (!ok) {
      f64Store(out, i, 0);
      u8Store(outValid, i, 0);
      continue;
    }
    let s: f64 = 0;
    for (let a = 0; a < p; a++) {
      const da = f64Load(X, i * p + a) - f64Load(mean, a);
      for (let b = 0; b < p; b++) s += da * f64Load(prec, a * p + b) * (f64Load(X, i * p + b) - f64Load(mean, b));
    }
    f64Store(out, i, s);
    u8Store(outValid, i, 1);
  }
  return OK;
}

// ── SMOTE (Chawla et al. 2002; imbalanced-learn sampling scheme) ─────────

/**
 * nNew synthetic rows from minority rows M (m×p, complete): pick a sample i,
 * one of its k nearest minority neighbours nb, gap ~ U[0,1):
 * x = M_i + gap·(M_nb − M_i). Uses the selected PRNG stream (host selects).
 * scratch: m·k i32 + k f64. out: nNew×p; outPairs: 2·nNew i32 (i, nb).
 */
export function smoteGenerate(M: usize, m: i32, p: i32, k: i32, nNew: i32, scratch: usize, out: usize, outPairs: usize): i32 {
  if (m < 2 || p < 1 || k < 1 || nNew < 0) return ERR_SHAPE;
  const kk = k < m - 1 ? k : m - 1;
  const ids = scratch;
  const dists = scratch + usize(m * kk) * 4;
  for (let i = 0; i < m; i++) kNearest(M, m, M, i, p, kk, i, ids + usize(i * kk) * 4, dists);
  for (let s = 0; s < nNew; s++) {
    const i = i32(prngNextBounded(u64(m)));
    const nb = i32Load(ids, i * kk + i32(prngNextBounded(u64(kk))));
    const gap = prngNextF64();
    for (let j = 0; j < p; j++) {
      const a = f64Load(M, i * p + j);
      f64Store(out, s * p + j, a + gap * (f64Load(M, nb * p + j) - a));
    }
    i32Store(outPairs, 2 * s, i);
    i32Store(outPairs, 2 * s + 1, nb);
  }
  return OK;
}

/** Select a PRNG stream for SMOTE (host seeds first). */
export function smoteSelectStream(stream: i32): i32 {
  return prngSelectStream(stream);
}

// ── Cyclical encoding, row reductions, row-pair operations ───────────────

/** sin(2πx/period), cos(2πx/period). Missing stays missing. */
export function cyclicalEncode(values: usize, valid: usize, n: i32, period: f64, outSin: usize, outCos: usize, outValid: usize): i32 {
  if (n < 0) return ERR_SHAPE;
  if (!(period > 0.0) || !isFinite(period)) return ERR_DOMAIN;
  for (let i = 0; i < n; i++) {
    const ok = u8Load(valid, i);
    u8Store(outValid, i, ok);
    const a = (2.0 * Math.PI * f64Load(values, i)) / period;
    f64Store(outSin, i, ok == 0 ? 0.0 : Math.sin(a));
    f64Store(outCos, i, ok == 0 ? 0.0 : Math.cos(a));
  }
  return OK;
}

/**
 * Row-wise reduction over p columns, ignoring missing cells (pandas skipna):
 * 0 sum, 1 mean, 2 std (ddof 1), 3 min, 4 max, 5 count, 6 L1 norm, 7 L2 norm.
 * A row with no present cell → missing (sum/count → 0, like pandas).
 */
export function rowReduce(X: usize, valid: usize, n: i32, p: i32, kind: i32, out: usize, outValid: usize): i32 {
  if (n < 0 || p < 1) return ERR_SHAPE;
  if (kind < 0 || kind > 7) return ERR_DOMAIN;
  for (let i = 0; i < n; i++) {
    let c: i32 = 0;
    let s: f64 = 0;
    let s2: f64 = 0;
    let mn: f64 = Infinity;
    let mx: f64 = -Infinity;
    let l1: f64 = 0;
    // Neumaier-compensated sums (sum, mean, L1): [1e16, 1, −1e16] sums to 1, not 0.
    let cs: f64 = 0;
    let cl: f64 = 0;
    for (let j = 0; j < p; j++) {
      if (u8Load(valid, i * p + j) == 0) continue;
      const v = f64Load(X, i * p + j);
      c++;
      const t = s + v;
      cs += abs(s) >= abs(v) ? s - t + v : v - t + s;
      s = t;
      const a = abs(v);
      const tl = l1 + a;
      cl += l1 >= a ? l1 - tl + a : a - tl + l1;
      l1 = tl;
      if (v < mn) mn = v;
      if (v > mx) mx = v;
    }
    s += cs;
    l1 += cl;
    // L2 in the scale of the largest |value| (a power of two: exact), so the squares cannot overflow.
    const big = max(abs(mn), abs(mx));
    const sc: f64 = c > 0 && big > 0 && isFinite(big) ? Math.pow(2, ceil(Math.log2(big))) : 1.0;
    for (let j = 0; j < p; j++) {
      if (u8Load(valid, i * p + j) == 0) continue;
      const v = f64Load(X, i * p + j) / sc;
      s2 += v * v;
    }
    let y: f64 = 0;
    let ok = c > 0;
    if (kind == 0) {
      y = s;
      ok = true;
    } else if (kind == 1) y = s / f64(c);
    else if (kind == 2) {
      if (c < 2) ok = false;
      else {
        const mu = s / f64(c);
        let ss: f64 = 0;
        for (let j = 0; j < p; j++) {
          if (u8Load(valid, i * p + j) == 0) continue;
          const d = (f64Load(X, i * p + j) - mu) / sc;
          ss += d * d;
        }
        y = sqrt(ss / f64(c - 1)) * sc;
      }
    } else if (kind == 3) y = mn;
    else if (kind == 4) y = mx;
    else if (kind == 5) {
      y = f64(c);
      ok = true;
    } else if (kind == 6) y = l1;
    else y = sqrt(s2) * sc;
    f64Store(out, i, ok ? y : 0.0);
    u8Store(outValid, i, ok ? 1 : 0);
  }
  return OK;
}

/**
 * Row-wise operation between two column groups A, B (n×p each):
 * 0 dot, 1 L1 distance, 2 L2 distance, 3 cosine similarity. Any missing cell → missing.
 * Cosine with a zero vector → missing.
 */
export function rowPairOp(A: usize, va: usize, B: usize, vb: usize, n: i32, p: i32, kind: i32, out: usize, outValid: usize): i32 {
  if (n < 0 || p < 1) return ERR_SHAPE;
  if (kind < 0 || kind > 3) return ERR_DOMAIN;
  for (let i = 0; i < n; i++) {
    let ok = true;
    let dot: f64 = 0;
    let l1: f64 = 0;
    let l2: f64 = 0;
    let na: f64 = 0;
    let nb: f64 = 0;
    for (let j = 0; j < p; j++) {
      if (u8Load(va, i * p + j) == 0 || u8Load(vb, i * p + j) == 0) {
        ok = false;
        break;
      }
      const a = f64Load(A, i * p + j);
      const b = f64Load(B, i * p + j);
      dot += a * b;
      l1 += abs(a - b);
      l2 += (a - b) * (a - b);
      na += a * a;
      nb += b * b;
    }
    let y: f64 = 0;
    if (ok) {
      if (kind == 0) y = dot;
      else if (kind == 1) y = l1;
      else if (kind == 2) y = sqrt(l2);
      else if (na > 0.0 && nb > 0.0) y = dot / (sqrt(na) * sqrt(nb));
      else ok = false;
    }
    f64Store(out, i, ok ? y : 0.0);
    u8Store(outValid, i, ok ? 1 : 0);
  }
  return OK;
}

// ── Stable ranking (pandas Series.rank) ──────────────────────────────────

/**
 * Ranks of present values: method 0 average, 1 min, 2 max, 3 first (order
 * of appearance), 4 dense; pct = 1 divides by the number of ranks
 * (present count, or the number of distinct values for dense). Missing → missing.
 * scratch: 2n f64 + 2n i32.
 */
export function transformRank(values: usize, valid: usize, n: i32, method: i32, pct: i32, scratch: usize, out: usize, outValid: usize): i32 {
  if (n < 0) return ERR_SHAPE;
  if (method < 0 || method > 4) return ERR_DOMAIN;
  const idx = scratch;
  const tmp = scratch + usize(n) * 4;
  let k: i32 = 0;
  for (let i = 0; i < n; i++) {
    u8Store(outValid, i, 0);
    f64Store(out, i, 0);
    if (u8Load(valid, i) != 0 && !isNaN(f64Load(values, i))) {
      i32Store(idx, k, i);
      k++;
    }
  }
  // Stable bottom-up merge sort of idx[0..k) by value.
  let src = idx;
  let dst = tmp;
  for (let w = 1; w < k; w *= 2) {
    for (let lo = 0; lo < k; lo += 2 * w) {
      const mid = lo + w < k ? lo + w : k;
      const hi = lo + 2 * w < k ? lo + 2 * w : k;
      let a = lo;
      let b = mid;
      let o = lo;
      while (a < mid && b < hi) {
        const ia = i32Load(src, a);
        const ib = i32Load(src, b);
        if (f64Load(values, ia) <= f64Load(values, ib)) {
          i32Store(dst, o++, ia);
          a++;
        } else {
          i32Store(dst, o++, ib);
          b++;
        }
      }
      while (a < mid) i32Store(dst, o++, i32Load(src, a++));
      while (b < hi) i32Store(dst, o++, i32Load(src, b++));
    }
    const t = src;
    src = dst;
    dst = t;
  }
  let dense: i32 = 0;
  let i = 0;
  while (i < k) {
    let j = i;
    const v = f64Load(values, i32Load(src, i));
    while (j + 1 < k && f64Load(values, i32Load(src, j + 1)) == v) j++;
    dense++;
    for (let t = i; t <= j; t++) {
      let r: f64;
      if (method == 0) r = 0.5 * f64(i + j) + 1.0;
      else if (method == 1) r = f64(i + 1);
      else if (method == 2) r = f64(j + 1);
      else if (method == 3) r = f64(t + 1);
      else r = f64(dense);
      const row = i32Load(src, t);
      f64Store(out, row, r);
      u8Store(outValid, row, 1);
    }
    i = j + 1;
  }
  if (pct != 0 && k > 0) {
    const denom: f64 = method == 4 ? f64(dense) : f64(k);
    for (let r = 0; r < n; r++) if (u8Load(outValid, r) != 0) f64Store(out, r, f64Load(out, r) / denom);
  }
  return OK;
}

// ── Target encoding (sklearn TargetEncoder, Micci-Barreca 2001) ───────────

/**
 * Encodings of nCats categories from codes (i32, −1 = ignore) and y (n).
 * smooth ≥ 0: (Σy + m·ȳ) / (count + m); smooth < 0: "auto" (empirical Bayes,
 * λ = σ²·n_c / (σ²·n_c + SS_c / n_c), enc = λ·mean_c + (1 − λ)·ȳ), with
 * ȳ, σ² (population) of the given y. Empty category → ȳ.
 * scratch: 3·nCats f64. outEnc: nCats. outMeanVar: [ȳ, σ²].
 */
export function targetEncodeFit(codes: usize, y: usize, n: i32, nCats: i32, smooth: f64, scratch: usize, outEnc: usize, outMeanVar: usize): i32 {
  if (n < 1 || nCats < 0) return ERR_SHAPE;
  let ym: f64 = 0;
  for (let i = 0; i < n; i++) ym += f64Load(y, i);
  ym /= f64(n);
  let yv: f64 = 0;
  for (let i = 0; i < n; i++) {
    const d = f64Load(y, i) - ym;
    yv += d * d;
  }
  yv /= f64(n);
  f64Store(outMeanVar, 0, ym);
  f64Store(outMeanVar, 1, yv);
  const sums = scratch;
  const cnts = scratch + usize(nCats) * 8;
  const ss = scratch + usize(2 * nCats) * 8;
  for (let c = 0; c < nCats; c++) {
    f64Store(sums, c, 0);
    f64Store(cnts, c, 0);
    f64Store(ss, c, 0);
  }
  for (let i = 0; i < n; i++) {
    const c = i32Load(codes, i);
    if (c < 0) continue;
    if (c >= nCats) return ERR_DOMAIN;
    f64Store(sums, c, f64Load(sums, c) + f64Load(y, i));
    f64Store(cnts, c, f64Load(cnts, c) + 1.0);
  }
  if (smooth >= 0.0) {
    for (let c = 0; c < nCats; c++) {
      const cnt = f64Load(cnts, c) + smooth;
      f64Store(outEnc, c, cnt == 0.0 ? ym : (f64Load(sums, c) + smooth * ym) / cnt);
    }
    return OK;
  }
  for (let i = 0; i < n; i++) {
    const c = i32Load(codes, i);
    if (c < 0) continue;
    const d = f64Load(y, i) - f64Load(sums, c) / f64Load(cnts, c);
    f64Store(ss, c, f64Load(ss, c) + d * d);
  }
  for (let c = 0; c < nCats; c++) {
    const nc = f64Load(cnts, c);
    if (nc == 0.0) {
      f64Store(outEnc, c, ym);
      continue;
    }
    const mean = f64Load(sums, c) / nc;
    const lam = (yv * nc) / (yv * nc + f64Load(ss, c) / nc);
    f64Store(outEnc, c, isNaN(lam) ? ym : lam * mean + (1.0 - lam) * ym);
  }
  return OK;
}

// ── Digamma, mutual information (sklearn mutual_info_*), χ² scores ─────────

/** ψ(x) for x > 0: recurrence up to x ≥ 6, then the asymptotic series. */
export function statDigamma(x: f64): f64 {
  if (!(x > 0)) return NaN;
  let r: f64 = 0;
  while (x < 6) {
    r -= 1 / x;
    x += 1;
  }
  const f = 1 / (x * x);
  return (
    r +
    Math.log(x) -
    0.5 / x -
    f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f * (1.0 / 132)))))
  );
}

/** Largest double below x (x > 0); 0 stays 0 (numpy.nextafter(x, 0)). */
function nextDown(x: f64): f64 {
  if (x <= 0) return 0;
  return reinterpret<f64>(reinterpret<u64>(x) - 1);
}

/** Copy of v divided by its population std (std 0 → unchanged), as sklearn scale(with_mean=False). */
function scaleCopy(v: usize, n: i32, out: usize): void {
  let mean: f64 = 0;
  for (let i = 0; i < n; i++) mean += f64Load(v, i);
  mean /= f64(n);
  let ss: f64 = 0;
  for (let i = 0; i < n; i++) {
    const d = f64Load(v, i) - mean;
    ss += d * d;
  }
  let sd = Math.sqrt(ss / f64(n));
  if (sd == 0) sd = 1;
  for (let i = 0; i < n; i++) f64Store(out, i, f64Load(v, i) / sd);
}

/** Insert d into the ascending list best[0..k) (k smallest so far, init +Inf). */
function keepSmallest(best: usize, k: i32, d: f64): void {
  if (d >= f64Load(best, k - 1)) return;
  let j = k - 1;
  while (j > 0 && f64Load(best, j - 1) > d) {
    f64Store(best, j, f64Load(best, j - 1));
    j--;
  }
  f64Store(best, j, d);
}

/**
 * Mutual information of one feature x with y (natural log), as sklearn
 * mutual_info_regression / mutual_info_classif WITHOUT the 1e-10 jitter:
 * mode 0 = continuous x, continuous y (Kraskov KSG, Chebyshev);
 * mode 1 = continuous x, discrete y (Ross 2014); mode 2 = both discrete.
 * Continuous variables are divided by their population std first.
 * scratch: 2n + k f64. Returns NaN when k is too large for the data.
 */
export function mutualInfo(x: usize, y: usize, n: i32, k: i32, mode: i32, scratch: usize): f64 {
  if (n < 2 || k < 1) return NaN;
  const xs = scratch;
  const ys = scratch + usize(n) * 8;
  const best = scratch + usize(2 * n) * 8;
  if (mode == 2) {
    let s: f64 = 0;
    for (let i = 0; i < n; i++) {
      const xi = f64Load(x, i);
      const yi = f64Load(y, i);
      let nx = 0;
      let ny = 0;
      let nxy = 0;
      for (let j = 0; j < n; j++) {
        const ex = f64Load(x, j) == xi;
        const ey = f64Load(y, j) == yi;
        if (ex) nx++;
        if (ey) ny++;
        if (ex && ey) nxy++;
      }
      s += Math.log((f64(n) * f64(nxy)) / (f64(nx) * f64(ny)));
    }
    return s / f64(n);
  }
  scaleCopy(x, n, xs);
  if (mode == 0) {
    if (k >= n) return NaN;
    scaleCopy(y, n, ys);
    let sx: f64 = 0;
    let sy: f64 = 0;
    for (let i = 0; i < n; i++) {
      for (let t = 0; t < k; t++) f64Store(best, t, Infinity);
      const xi = f64Load(xs, i);
      const yi = f64Load(ys, i);
      for (let j = 0; j < n; j++) {
        if (j == i) continue;
        const dx = Math.abs(f64Load(xs, j) - xi);
        const dy = Math.abs(f64Load(ys, j) - yi);
        keepSmallest(best, k, dx > dy ? dx : dy);
      }
      const r = nextDown(f64Load(best, k - 1));
      let nx = 0;
      let ny = 0;
      for (let j = 0; j < n; j++) {
        if (j == i) continue;
        if (Math.abs(f64Load(xs, j) - xi) <= r) nx++;
        if (Math.abs(f64Load(ys, j) - yi) <= r) ny++;
      }
      sx += statDigamma(f64(nx + 1));
      sy += statDigamma(f64(ny + 1));
    }
    const mi = statDigamma(f64(n)) + statDigamma(f64(k)) - sx / f64(n) - sy / f64(n);
    return mi > 0 ? mi : 0;
  }
  // mode 1: per-point radius within its own class; ys holds the radius.
  let used = 0;
  let sk: f64 = 0;
  let sl: f64 = 0;
  for (let i = 0; i < n; i++) {
    const yi = f64Load(y, i);
    let cnt = 0;
    for (let j = 0; j < n; j++) if (f64Load(y, j) == yi) cnt++;
    if (cnt <= 1) {
      f64Store(ys, i, -1);
      continue;
    }
    const kk = k < cnt - 1 ? k : cnt - 1;
    for (let t = 0; t < kk; t++) f64Store(best, t, Infinity);
    const xi = f64Load(xs, i);
    for (let j = 0; j < n; j++) {
      if (j == i || f64Load(y, j) != yi) continue;
      keepSmallest(best, kk, Math.abs(f64Load(xs, j) - xi));
    }
    f64Store(ys, i, nextDown(f64Load(best, kk - 1)));
    used++;
    sk += statDigamma(f64(kk));
    sl += statDigamma(f64(cnt));
  }
  if (used == 0) return NaN;
  let sm: f64 = 0;
  for (let i = 0; i < n; i++) {
    const r = f64Load(ys, i);
    if (r < 0) continue;
    const xi = f64Load(xs, i);
    let m = 0;
    for (let j = 0; j < n; j++) if (f64Load(ys, j) >= 0 && Math.abs(f64Load(xs, j) - xi) <= r) m++;
    sm += statDigamma(f64(m));
  }
  const u = f64(used);
  const mi = statDigamma(u) + sk / u - sl / u - sm / u;
  return mi > 0 ? mi : 0;
}

/**
 * sklearn.feature_selection.chi2 statistics: X (n×p, non-negative), class ids
 * 0..c-1 (i32). out: p statistics (NaN where an expected count is 0).
 * scratch: c·p + p + c f64.
 */
export function chi2Scores(X: usize, n: i32, p: i32, labels: usize, c: i32, scratch: usize, out: usize): i32 {
  if (n < 1 || p < 1 || c < 1) return ERR_SHAPE;
  const obs = scratch;
  const fsum = scratch + usize(c * p) * 8;
  const ccount = fsum + usize(p) * 8;
  for (let t = 0; t < c * p + p + c; t++) f64Store(scratch, t, 0);
  for (let i = 0; i < n; i++) {
    const l = i32Load(labels, i);
    if (l < 0 || l >= c) return ERR_DOMAIN;
    f64Store(ccount, l, f64Load(ccount, l) + 1);
    for (let j = 0; j < p; j++) {
      const v = f64Load(X, i * p + j);
      if (!(v >= 0)) return ERR_DOMAIN;
      f64Store(obs, l * p + j, f64Load(obs, l * p + j) + v);
      f64Store(fsum, j, f64Load(fsum, j) + v);
    }
  }
  for (let j = 0; j < p; j++) {
    let s: f64 = 0;
    for (let l = 0; l < c; l++) {
      const e = (f64Load(ccount, l) / f64(n)) * f64Load(fsum, j);
      const d = f64Load(obs, l * p + j) - e;
      s += (d * d) / e;
    }
    f64Store(out, j, s);
  }
  return OK;
}

// ── Profiling moments, class balance ───────────────────────────────────────

/**
 * Shape statistics of n finite values (pandas conventions):
 * out[0] = skewness G1 (bias-corrected, pandas .skew(); NaN if n < 3 or variance 0),
 * out[1] = excess kurtosis G2 (pandas .kurt(); NaN if n < 4 or variance 0),
 * out[2] = number of exact zeros, out[3] = coefficient of variation std/mean
 * (sample std; NaN if n < 2 or mean 0), out[4] = fraction of zeros.
 */
export function describeMoments(x: usize, n: i32, out: usize): i32 {
  if (n < 1) return ERR_SHAPE;
  let mean: f64 = 0;
  let zeros = 0;
  for (let i = 0; i < n; i++) {
    const v = f64Load(x, i);
    mean += v;
    if (v == 0) zeros++;
  }
  mean /= f64(n);
  let m2: f64 = 0;
  let m3: f64 = 0;
  let m4: f64 = 0;
  for (let i = 0; i < n; i++) {
    const d = f64Load(x, i) - mean;
    const d2 = d * d;
    m2 += d2;
    m3 += d2 * d;
    m4 += d2 * d2;
  }
  const nf = f64(n);
  m2 /= nf;
  m3 /= nf;
  m4 /= nf;
  let g1: f64 = NaN;
  let g2: f64 = NaN;
  if (m2 > 0) {
    if (n >= 3) g1 = (Math.sqrt(nf * (nf - 1)) / (nf - 2)) * (m3 / Math.pow(m2, 1.5));
    if (n >= 4) g2 = ((nf - 1) / ((nf - 2) * (nf - 3))) * ((nf + 1) * (m4 / (m2 * m2) - 3) + 6);
  }
  let cv: f64 = NaN;
  if (n >= 2 && mean != 0) cv = Math.sqrt((m2 * nf) / (nf - 1)) / mean;
  f64Store(out, 0, g1);
  f64Store(out, 1, g2);
  f64Store(out, 2, f64(zeros));
  f64Store(out, 3, cv);
  f64Store(out, 4, f64(zeros) / nf);
  return OK;
}

/**
 * Class balance from k counts: out[0] = Shannon entropy (nats) of the
 * proportions, out[1] = entropy / ln k (1 = perfectly balanced; NaN if k < 2),
 * out[2] = imbalance ratio max / min, out[3] = majority proportion.
 */
export function classBalance(counts: usize, k: i32, out: usize): i32 {
  if (k < 1) return ERR_SHAPE;
  let total: f64 = 0;
  let lo: f64 = Infinity;
  let hi: f64 = 0;
  for (let i = 0; i < k; i++) {
    const c = f64Load(counts, i);
    if (!(c > 0)) return ERR_DOMAIN;
    total += c;
    if (c < lo) lo = c;
    if (c > hi) hi = c;
  }
  let h: f64 = 0;
  for (let i = 0; i < k; i++) {
    const p = f64Load(counts, i) / total;
    h -= p * Math.log(p);
  }
  f64Store(out, 0, h);
  f64Store(out, 1, k >= 2 ? h / Math.log(f64(k)) : NaN);
  f64Store(out, 2, hi / lo);
  f64Store(out, 3, hi / total);
  return OK;
}
