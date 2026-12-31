/**
 * Preprocessing kernels: KNN imputation, SMOTE, cyclical and target encodings, shape statistics and class
 * balance. All matrices are row-major; masks are u8 (1 = present).
 */
import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, } from "./kernels";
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
