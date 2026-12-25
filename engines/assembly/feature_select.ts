/**
 * Feature selection kernels (P-30).
 * Fit statistics use the rows the host provides (training rows only when predictive).
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_EMPTY, ERR_DOMAIN } from "./kernels";

export const FACTORY_VAR_THRESHOLD: f64 = 0.0;
export const FACTORY_CORR_THRESHOLD: f64 = 0.95;
export const FACTORY_SELECT_K: i32 = 10;
export const FACTORY_SELECT_PERCENTILE: f64 = 10.0;
export const FACTORY_RFE_STEP: i32 = 1;

@inline
function u8Load(ptr: usize, index: i32): u8 {
  return load<u8>(ptr + usize(index));
}

@inline
function u8Store(ptr: usize, index: i32, value: u8): void {
  store<u8>(ptr + usize(index), value);
}

/** Population variance (ddof=0) of one column; missing skipped. */
export function featureColVariance(
  values: usize,
  valid: usize,
  n: i32,
  outVar: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  let count = 0;
  let sum: f64 = 0;
  let c: f64 = 0;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) continue;
    const v = f64Load(values, i);
    if (!isFinite(v)) continue;
    count++;
    const t = sum + v;
    if (abs(sum) >= abs(v)) c += sum - t + v;
    else c += v - t + sum;
    sum = t;
  }
  if (count < 1) return ERR_EMPTY;
  const mu = (sum + c) / f64(count);
  let ss: f64 = 0;
  let cs: f64 = 0;
  for (let i = 0; i < n; i++) {
    if (u8Load(valid, i) == 0) continue;
    const v = f64Load(values, i);
    if (!isFinite(v)) continue;
    const d = v - mu;
    const val = d * d;
    const t = ss + val;
    if (abs(ss) >= abs(val)) cs += ss - t + val;
    else cs += val - t + ss;
    ss = t;
  }
  f64Store(outVar, 0, (ss + cs) / f64(count));
  return OK;
}

/**
 * Variance threshold mask: keep=1 if variance > threshold.
 * X row-major nRows×nCols; valid row-major u8.
 */
export function featureVarianceThreshold(
  X: usize,
  valid: usize,
  nRows: i32,
  nCols: i32,
  threshold: f64,
  colScratch: usize,
  validScratch: usize,
  outVar: usize,
  outKeep: usize,
): i32 {
  if (nRows < 0 || nCols < 0) return ERR_SHAPE;
  for (let j = 0; j < nCols; j++) {
    for (let i = 0; i < nRows; i++) {
      f64Store(colScratch, i, f64Load(X, i * nCols + j));
      u8Store(validScratch, i, u8Load(valid, i * nCols + j));
    }
    const rc = featureColVariance(colScratch, validScratch, nRows, outVar);
    if (rc == ERR_EMPTY) {
      u8Store(outKeep, j, 0);
      continue;
    }
    if (rc != OK) return rc;
    u8Store(outKeep, j, f64Load(outVar, 0) > threshold ? 1 : 0);
  }
  return OK;
}

/** Pearson r for two columns (pairwise complete). outR gets r. */
export function featurePearson(
  a: usize,
  aValid: usize,
  b: usize,
  bValid: usize,
  n: i32,
  outR: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  let count = 0;
  let sumA: f64 = 0;
  let sumB: f64 = 0;
  for (let i = 0; i < n; i++) {
    if (u8Load(aValid, i) == 0 || u8Load(bValid, i) == 0) continue;
    const xa = f64Load(a, i);
    const xb = f64Load(b, i);
    if (!isFinite(xa) || !isFinite(xb)) continue;
    count++;
    sumA += xa;
    sumB += xb;
  }
  if (count < 2) return ERR_EMPTY;
  const muA = sumA / f64(count);
  const muB = sumB / f64(count);
  let num: f64 = 0;
  let dA: f64 = 0;
  let dB: f64 = 0;
  for (let i = 0; i < n; i++) {
    if (u8Load(aValid, i) == 0 || u8Load(bValid, i) == 0) continue;
    const xa = f64Load(a, i);
    const xb = f64Load(b, i);
    if (!isFinite(xa) || !isFinite(xb)) continue;
    const da = xa - muA;
    const db = xb - muB;
    num += da * db;
    dA += da * da;
    dB += db * db;
  }
  if (dA == 0.0 || dB == 0.0) {
    f64Store(outR, 0, 0);
    return OK;
  }
  f64Store(outR, 0, num / Math.sqrt(dA * dB));
  return OK;
}

/**
 * Correlation filter: start with all kept; for each pair i<j both kept with
 * |r| ≥ threshold, drop the later column j (P-30).
 */
export function featureCorrFilter(
  X: usize,
  valid: usize,
  nRows: i32,
  nCols: i32,
  threshold: f64,
  colA: usize,
  colB: usize,
  validA: usize,
  validB: usize,
  outR: usize,
  outKeep: usize,
): i32 {
  if (nRows < 0 || nCols < 0) return ERR_SHAPE;
  for (let j = 0; j < nCols; j++) u8Store(outKeep, j, 1);
  for (let i = 0; i < nCols; i++) {
    if (u8Load(outKeep, i) == 0) continue;
    for (let j = i + 1; j < nCols; j++) {
      if (u8Load(outKeep, j) == 0) continue;
      for (let r = 0; r < nRows; r++) {
        f64Store(colA, r, f64Load(X, r * nCols + i));
        f64Store(colB, r, f64Load(X, r * nCols + j));
        u8Store(validA, r, u8Load(valid, r * nCols + i));
        u8Store(validB, r, u8Load(valid, r * nCols + j));
      }
      const rc = featurePearson(colA, validA, colB, validB, nRows, outR);
      if (rc == ERR_EMPTY) continue;
      if (rc != OK) return rc;
      if (abs(f64Load(outR, 0)) >= threshold) {
        u8Store(outKeep, j, 0); // drop later column
      }
    }
  }
  return OK;
}

/**
 * F-regression scores: F = (n-2) r² / (1-r²) for each feature vs y.
 * outScores length nCols; constant/undefined → 0.
 */
export function featureFRegression(
  X: usize,
  validX: usize,
  y: usize,
  validY: usize,
  nRows: i32,
  nCols: i32,
  colScratch: usize,
  validScratch: usize,
  outR: usize,
  outScores: usize,
): i32 {
  if (nRows < 0 || nCols < 0) return ERR_SHAPE;
  for (let j = 0; j < nCols; j++) {
    for (let i = 0; i < nRows; i++) {
      f64Store(colScratch, i, f64Load(X, i * nCols + j));
      const ok =
        u8Load(validX, i * nCols + j) != 0 && u8Load(validY, i) != 0 ? 1 : 0;
      u8Store(validScratch, i, ok as u8);
    }
    // pairwise: also require y finite — fold into validScratch
    for (let i = 0; i < nRows; i++) {
      if (u8Load(validScratch, i) == 0) continue;
      if (!isFinite(f64Load(colScratch, i)) || !isFinite(f64Load(y, i))) {
        u8Store(validScratch, i, 0);
      }
    }
    const rc = featurePearson(colScratch, validScratch, y, validScratch, nRows, outR);
    if (rc != OK) {
      f64Store(outScores, j, 0);
      continue;
    }
    const r = f64Load(outR, 0);
    const r2 = r * r;
    let count = 0;
    for (let i = 0; i < nRows; i++) if (u8Load(validScratch, i) != 0) count++;
    if (count < 3 || r2 >= 1.0) {
      f64Store(outScores, j, r2 >= 1.0 && count >= 3 ? Infinity : 0);
      continue;
    }
    f64Store(outScores, j, (f64(count - 2) * r2) / (1.0 - r2));
  }
  return OK;
}

/**
 * ANOVA F for classification. y must be integer class labels 0…nClasses-1.
 * scratch: nClasses f64 means, counts i32, plus col buffer.
 */
export function featureFClassif(
  X: usize,
  validX: usize,
  y: usize,
  validY: usize,
  nRows: i32,
  nCols: i32,
  nClasses: i32,
  colScratch: usize,
  classSums: usize,
  classCounts: usize,
  outScores: usize,
): i32 {
  if (nRows < 0 || nCols < 0 || nClasses < 2) return ERR_SHAPE;
  for (let j = 0; j < nCols; j++) {
    for (let c = 0; c < nClasses; c++) {
      f64Store(classSums, c, 0);
      i32Store(classCounts, c, 0);
    }
    let n = 0;
    let grand: f64 = 0;
    for (let i = 0; i < nRows; i++) {
      if (u8Load(validX, i * nCols + j) == 0 || u8Load(validY, i) == 0) continue;
      const xv = f64Load(X, i * nCols + j);
      const yi = i32(f64Load(y, i));
      if (!isFinite(xv) || yi < 0 || yi >= nClasses) continue;
      f64Store(colScratch, n, xv);
      // stash class in high memory of colScratch after values — use running
      f64Store(classSums, yi, f64Load(classSums, yi) + xv);
      i32Store(classCounts, yi, i32Load(classCounts, yi) + 1);
      grand += xv;
      n++;
    }
    if (n < nClasses + 1) {
      f64Store(outScores, j, 0);
      continue;
    }
    const mu = grand / f64(n);
    let ssBetween: f64 = 0;
    let ssWithin: f64 = 0;
    let empty = false;
    for (let c = 0; c < nClasses; c++) {
      const nc = i32Load(classCounts, c);
      if (nc == 0) {
        empty = true;
        break;
      }
      const mc = f64Load(classSums, c) / f64(nc);
      const d = mc - mu;
      ssBetween += f64(nc) * d * d;
    }
    if (empty) {
      f64Store(outScores, j, 0);
      continue;
    }
    for (let i = 0; i < nRows; i++) {
      if (u8Load(validX, i * nCols + j) == 0 || u8Load(validY, i) == 0) continue;
      const xv = f64Load(X, i * nCols + j);
      const yi = i32(f64Load(y, i));
      if (!isFinite(xv) || yi < 0 || yi >= nClasses) continue;
      const mc = f64Load(classSums, yi) / f64(i32Load(classCounts, yi));
      const d = xv - mc;
      ssWithin += d * d;
    }
    const dfb = nClasses - 1;
    const dfw = n - nClasses;
    if (dfw < 1 || ssWithin == 0.0) {
      f64Store(outScores, j, ssWithin == 0.0 && ssBetween > 0 ? Infinity : 0);
      continue;
    }
    const msb = ssBetween / f64(dfb);
    const msw = ssWithin / f64(dfw);
    f64Store(outScores, j, msb / msw);
  }
  return OK;
}

/**
 * SelectKBest / percentile from scores: write keep mask.
 * mode 0 = k best; mode 1 = percentile (0–100).
 * Ties: keep lower column index first (stable by scanning descending score).
 */
export function featureSelectFromScores(
  scores: usize,
  nCols: i32,
  mode: i32,
  kOrPercentile: f64,
  outKeep: usize,
  orderScratch: usize,
): i32 {
  if (nCols < 0) return ERR_SHAPE;
  for (let j = 0; j < nCols; j++) u8Store(outKeep, j, 0);
  let k = 0;
  if (mode == 0) {
    k = i32(kOrPercentile);
    if (k > nCols) k = nCols;
    if (k < 0) return ERR_SHAPE;
  } else if (mode == 1) {
    if (kOrPercentile < 0 || kOrPercentile > 100) return ERR_SHAPE;
    k = i32(Math.ceil((kOrPercentile / 100.0) * f64(nCols)));
    if (k > nCols) k = nCols;
  } else return ERR_DOMAIN;
  if (k == 0) return OK;
  // argsort scores descending into orderScratch (i32 indices)
  for (let i = 0; i < nCols; i++) i32Store(orderScratch, i, i);
  for (let a = 0; a < nCols - 1; a++) {
    for (let b = a + 1; b < nCols; b++) {
      const ia = i32Load(orderScratch, a);
      const ib = i32Load(orderScratch, b);
      const sa = f64Load(scores, ia);
      const sb = f64Load(scores, ib);
      if (sb > sa || (sb == sa && ib < ia)) {
        i32Store(orderScratch, a, ib);
        i32Store(orderScratch, b, ia);
      }
    }
  }
  for (let t = 0; t < k; t++) {
    u8Store(outKeep, i32Load(orderScratch, t), 1);
  }
  return OK;
}

/**
 * Discrete–discrete mutual information (nats) for classification labels.
 * xBins: integer bin ids 0…nXBins-1 (host may equal-frequency bin continuous X).
 * y: integer labels 0…nClasses-1. Pairwise complete rows only.
 * contingency scratch: nXBins * nClasses i32 counts.
 */
export function featureMutualInfoDiscrete(
  xBins: usize,
  xValid: usize,
  y: usize,
  yValid: usize,
  n: i32,
  nXBins: i32,
  nClasses: i32,
  contingency: usize,
  outMi: usize,
): i32 {
  if (n < 0 || nXBins < 1 || nClasses < 1) return ERR_SHAPE;
  const cells = nXBins * nClasses;
  for (let c = 0; c < cells; c++) i32Store(contingency, c, 0);
  let N = 0;
  for (let i = 0; i < n; i++) {
    if (u8Load(xValid, i) == 0 || u8Load(yValid, i) == 0) continue;
    const xb = i32(f64Load(xBins, i));
    const yb = i32(f64Load(y, i));
    if (xb < 0 || xb >= nXBins || yb < 0 || yb >= nClasses) continue;
    i32Store(contingency, xb * nClasses + yb, i32Load(contingency, xb * nClasses + yb) + 1);
    N++;
  }
  if (N < 1) return ERR_EMPTY;
  let mi: f64 = 0;
  for (let xb = 0; xb < nXBins; xb++) {
    let nx = 0;
    for (let yb = 0; yb < nClasses; yb++) nx += i32Load(contingency, xb * nClasses + yb);
    if (nx == 0) continue;
    for (let yb = 0; yb < nClasses; yb++) {
      const nxy = i32Load(contingency, xb * nClasses + yb);
      if (nxy == 0) continue;
      let ny = 0;
      for (let xx = 0; xx < nXBins; xx++) ny += i32Load(contingency, xx * nClasses + yb);
      // MI = Σ p(x,y) log( p(x,y) / (p(x)p(y)) )
      const pxy = f64(nxy) / f64(N);
      const px = f64(nx) / f64(N);
      const py = f64(ny) / f64(N);
      mi += pxy * Math.log(pxy / (px * py));
    }
  }
  if (mi < 0) mi = 0; // numeric clamp
  f64Store(outMi, 0, mi);
  return OK;
}

/**
 * One RFE step: among kept features, drop `step` features with smallest |coef|.
 * coef length = nCols (zeros for already dropped). keep in/out u8 mask.
 * Estimator must be supervised with coefficients (linear) — P-30.
 */
export function featureRfeStep(
  coef: usize,
  nCols: i32,
  keep: usize,
  step: i32,
  orderScratch: usize,
): i32 {
  if (nCols < 0 || step < 1) return ERR_SHAPE;
  let nKeep = 0;
  for (let j = 0; j < nCols; j++) if (u8Load(keep, j) != 0) nKeep++;
  if (nKeep == 0) return OK;
  const drop = step < nKeep ? step : nKeep;
  // collect kept indices sorted by |coef| ascending
  let m = 0;
  for (let j = 0; j < nCols; j++) {
    if (u8Load(keep, j) == 0) continue;
    i32Store(orderScratch, m, j);
    m++;
  }
  for (let a = 0; a < m - 1; a++) {
    for (let b = a + 1; b < m; b++) {
      const ia = i32Load(orderScratch, a);
      const ib = i32Load(orderScratch, b);
      const ca = abs(f64Load(coef, ia));
      const cb = abs(f64Load(coef, ib));
      if (cb < ca || (cb == ca && ib < ia)) {
        i32Store(orderScratch, a, ib);
        i32Store(orderScratch, b, ia);
      }
    }
  }
  for (let t = 0; t < drop; t++) {
    u8Store(keep, i32Load(orderScratch, t), 0);
  }
  return OK;
}
