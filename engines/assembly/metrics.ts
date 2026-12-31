/**
 * Classification and regression metrics. Definitions match scikit-learn's.
 * All arithmetic is binary64 in Wasm — no host math fallback.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import {
  OK,
  ERR_SHAPE,
  ERR_EMPTY,
  ERR_DOMAIN,
  neumaierSum,
  quantileType7,
} from "./kernels";

export const ERR_UNDEFINED: i32 = -20;
/** np.finfo(float64).eps — scikit-learn ≥ 1.5 log_loss clipping. */
export const LOG_LOSS_EPS: f64 = 2.220446049250313e-16;

@inline
function u8Load(ptr: usize, index: i32): u8 {
  return load<u8>(ptr + usize(index));
}

/** Neumaier mean of n values; n > 0. */
function neumaierMean(ptr: usize, n: i32, scratchOut: usize): i32 {
  const rc = neumaierSum(ptr, n, scratchOut);
  if (rc != OK) return rc;
  f64Store(scratchOut, 0, f64Load(scratchOut, 0) / f64(n));
  return OK;
}

/**
 * Pack finite paired rows into dense buffers.
 * validY/validP: u8 masks. Returns count of kept pairs; writes y,p into dense*.
 */
function gatherPairs(
  y: usize,
  p: usize,
  validY: usize,
  validP: usize,
  n: i32,
  denseY: usize,
  denseP: usize,
): i32 {
  let k = 0;
  for (let i = 0; i < n; i++) {
    if (u8Load(validY, i) == 0 || u8Load(validP, i) == 0) continue;
    const yi = f64Load(y, i);
    const pi = f64Load(p, i);
    if (!isFinite(yi) || !isFinite(pi)) continue;
    f64Store(denseY, k, yi);
    f64Store(denseP, k, pi);
    k++;
  }
  return k;
}

function writeExcluded(outExcluded: usize, excluded: i32): void {
  if (outExcluded != 0) i32Store(outExcluded, 0, excluded);
}

/** MAE = (1/n) Σ |y − p|. */
export function metricMae(
  y: usize,
  p: usize,
  validY: usize,
  validP: usize,
  n: i32,
  scratch: usize,
  outValue: usize,
  outExcluded: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const denseY = scratch;
  const denseP = scratch + usize(n) * 8;
  const absBuf = scratch + usize(n) * 16;
  const k = gatherPairs(y, p, validY, validP, n, denseY, denseP);
  writeExcluded(outExcluded, n - k);
  if (k == 0) return ERR_UNDEFINED;
  for (let i = 0; i < k; i++) {
    f64Store(absBuf, i, abs(f64Load(denseY, i) - f64Load(denseP, i)));
  }
  const rc = neumaierMean(absBuf, k, outValue);
  return rc == OK ? OK : rc;
}

/** MSE = (1/n) Σ (y − p)². */
export function metricMse(
  y: usize,
  p: usize,
  validY: usize,
  validP: usize,
  n: i32,
  scratch: usize,
  outValue: usize,
  outExcluded: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const denseY = scratch;
  const denseP = scratch + usize(n) * 8;
  const sqBuf = scratch + usize(n) * 16;
  const k = gatherPairs(y, p, validY, validP, n, denseY, denseP);
  writeExcluded(outExcluded, n - k);
  if (k == 0) return ERR_UNDEFINED;
  for (let i = 0; i < k; i++) {
    const d = f64Load(denseY, i) - f64Load(denseP, i);
    f64Store(sqBuf, i, d * d);
  }
  return neumaierMean(sqBuf, k, outValue);
}

/** RMSE = sqrt(MSE). */
export function metricRmse(
  y: usize,
  p: usize,
  validY: usize,
  validP: usize,
  n: i32,
  scratch: usize,
  outValue: usize,
  outExcluded: usize,
): i32 {
  const rc = metricMse(y, p, validY, validP, n, scratch, outValue, outExcluded);
  if (rc != OK) return rc;
  f64Store(outValue, 0, sqrt(f64Load(outValue, 0)));
  return OK;
}

/**
 * R² = 1 − SS_res / SS_tot. Denominator 0 → undefined.
 * scratch: ≥ 3n f64.
 */
export function metricR2(
  y: usize,
  p: usize,
  validY: usize,
  validP: usize,
  n: i32,
  scratch: usize,
  outValue: usize,
  outExcluded: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const denseY = scratch;
  const denseP = scratch + usize(n) * 8;
  const tmp = scratch + usize(n) * 16;
  const k = gatherPairs(y, p, validY, validP, n, denseY, denseP);
  writeExcluded(outExcluded, n - k);
  if (k == 0) return ERR_UNDEFINED;
  const rcMean = neumaierMean(denseY, k, tmp);
  if (rcMean != OK) return rcMean;
  const mu = f64Load(tmp, 0);
  let ssRes: f64 = 0;
  let cRes: f64 = 0;
  let ssTot: f64 = 0;
  let cTot: f64 = 0;
  for (let i = 0; i < k; i++) {
    const yi = f64Load(denseY, i);
    const d = yi - f64Load(denseP, i);
    const v1 = d * d;
    const t1 = ssRes + v1;
    if (abs(ssRes) >= abs(v1)) cRes += ssRes - t1 + v1;
    else cRes += v1 - t1 + ssRes;
    ssRes = t1;
    const e = yi - mu;
    const v2 = e * e;
    const t2 = ssTot + v2;
    if (abs(ssTot) >= abs(v2)) cTot += ssTot - t2 + v2;
    else cTot += v2 - t2 + ssTot;
    ssTot = t2;
  }
  ssRes += cRes;
  ssTot += cTot;
  if (ssTot == 0) return ERR_UNDEFINED;
  f64Store(outValue, 0, 1.0 - ssRes / ssTot);
  return OK;
}

/** MAPE = (100/n) Σ |y−p|/|y|; any y=0 → undefined. */
export function metricMape(
  y: usize,
  p: usize,
  validY: usize,
  validP: usize,
  n: i32,
  scratch: usize,
  outValue: usize,
  outExcluded: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const denseY = scratch;
  const denseP = scratch + usize(n) * 8;
  const buf = scratch + usize(n) * 16;
  const k = gatherPairs(y, p, validY, validP, n, denseY, denseP);
  writeExcluded(outExcluded, n - k);
  if (k == 0) return ERR_UNDEFINED;
  for (let i = 0; i < k; i++) {
    const yi = f64Load(denseY, i);
    if (yi == 0) return ERR_UNDEFINED;
    // sklearn: |y − ŷ| / max(|y|, ε), ε the float64 machine epsilon (the documented formula).
    f64Store(buf, i, abs(yi - f64Load(denseP, i)) / max(abs(yi), 2.220446049250313e-16));
  }
  const rc = neumaierMean(buf, k, outValue);
  if (rc != OK) return rc;
  f64Store(outValue, 0, f64Load(outValue, 0) * 100.0);
  return OK;
}

/** Median absolute error, type-7 median of |y−p|. */
export function metricMedianAe(
  y: usize,
  p: usize,
  validY: usize,
  validP: usize,
  n: i32,
  scratch: usize,
  outValue: usize,
  outExcluded: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const denseY = scratch;
  const denseP = scratch + usize(n) * 8;
  const absBuf = scratch + usize(n) * 16;
  const k = gatherPairs(y, p, validY, validP, n, denseY, denseP);
  writeExcluded(outExcluded, n - k);
  if (k == 0) return ERR_UNDEFINED;
  for (let i = 0; i < k; i++) {
    f64Store(absBuf, i, abs(f64Load(denseY, i) - f64Load(denseP, i)));
  }
  heapSortF64(absBuf, k); // O(n log n)
  return quantileType7(absBuf, k, 0.5, outValue);
}

function siftDownF64(buf: usize, root: i32, end: i32): void {
  let r = root;
  for (;;) {
    let child = 2 * r + 1;
    if (child >= end) return;
    if (child + 1 < end && f64Load(buf, child + 1) > f64Load(buf, child)) child++;
    const vr = f64Load(buf, r);
    const vc = f64Load(buf, child);
    if (vr >= vc) return;
    f64Store(buf, r, vc);
    f64Store(buf, child, vr);
    r = child;
  }
}

/** In-place ascending heapsort of buf[0..n). */
export function heapSortF64(buf: usize, n: i32): void {
  for (let i = (n >> 1) - 1; i >= 0; i--) siftDownF64(buf, i, n);
  for (let end = n - 1; end > 0; end--) {
    const t = f64Load(buf, 0);
    f64Store(buf, 0, f64Load(buf, end));
    f64Store(buf, end, t);
    siftDownF64(buf, 0, end);
  }
}

/** Max error = max |y−p|. */
export function metricMaxError(
  y: usize,
  p: usize,
  validY: usize,
  validP: usize,
  n: i32,
  scratch: usize,
  outValue: usize,
  outExcluded: usize,
): i32 {
  if (n < 0) return ERR_SHAPE;
  const denseY = scratch;
  const denseP = scratch + usize(n) * 8;
  const k = gatherPairs(y, p, validY, validP, n, denseY, denseP);
  writeExcluded(outExcluded, n - k);
  if (k == 0) return ERR_UNDEFINED;
  let m: f64 = 0;
  for (let i = 0; i < k; i++) {
    const d = abs(f64Load(denseY, i) - f64Load(denseP, i));
    if (d > m) m = d;
  }
  f64Store(outValue, 0, m);
  return OK;
}

/** Accuracy = correct / n. */
export function metricAccuracy(y: usize, pred: usize, n: i32, outValue: usize): i32 {
  if (n <= 0) return ERR_EMPTY;
  let correct: f64 = 0;
  for (let i = 0; i < n; i++) {
    if (f64Load(y, i) == f64Load(pred, i)) correct += 1;
  }
  f64Store(outValue, 0, correct / f64(n));
  return OK;
}

/**
 * Binary log loss. probs = P(positive). Clip to [eps, 1−eps].
 * y in {0,1}.
 */
export function metricLogLossBinary(
  y: usize,
  probs: usize,
  n: i32,
  outValue: usize,
): i32 {
  if (n <= 0) return ERR_EMPTY;
  let sum: f64 = 0;
  let c: f64 = 0;
  for (let i = 0; i < n; i++) {
    const yi = f64Load(y, i);
    let pr = f64Load(probs, i);
    if (yi != 0.0 && yi != 1.0) return ERR_DOMAIN;
    if (!isFinite(pr)) return ERR_DOMAIN;
    if (pr < LOG_LOSS_EPS) pr = LOG_LOSS_EPS;
    if (pr > 1.0 - LOG_LOSS_EPS) pr = 1.0 - LOG_LOSS_EPS;
    const v = yi == 1.0 ? -Math.log(pr) : -Math.log(1.0 - pr);
    const t = sum + v;
    if (abs(sum) >= abs(v)) c += sum - t + v;
    else c += v - t + sum;
    sum = t;
  }
  f64Store(outValue, 0, (sum + c) / f64(n));
  return OK;
}

/** Brier = mean (p − y)² for positive-class probability. */
export function metricBrier(
  y: usize,
  probs: usize,
  n: i32,
  outValue: usize,
): i32 {
  if (n <= 0) return ERR_EMPTY;
  let sum: f64 = 0;
  let c: f64 = 0;
  for (let i = 0; i < n; i++) {
    const yi = f64Load(y, i);
    const pr = f64Load(probs, i);
    if (yi != 0.0 && yi != 1.0) return ERR_DOMAIN;
    const d = pr - yi;
    const v = d * d;
    const t = sum + v;
    if (abs(sum) >= abs(v)) c += sum - t + v;
    else c += v - t + sum;
    sum = t;
  }
  f64Store(outValue, 0, (sum + c) / f64(n));
  return OK;
}

/**
 * Binary ROC-AUC, trapezoidal rule (/ sklearn).
 * Requires both classes. scores: higher → more positive.
 * scratch: ≥ 3n f64 + n i32.
 */
export function metricRocAucBinary(
  y: usize,
  scores: usize,
  n: i32,
  scratch: usize,
  outValue: usize,
): i32 {
  if (n < 2) return ERR_UNDEFINED;
  let nPos: i32 = 0;
  let nNeg: i32 = 0;
  for (let i = 0; i < n; i++) {
    const yi = f64Load(y, i);
    if (yi == 1.0) nPos++;
    else if (yi == 0.0) nNeg++;
    else return ERR_DOMAIN;
  }
  if (nPos == 0 || nNeg == 0) return ERR_UNDEFINED;

  // argsort scores descending via indices
  const idx = scratch; // i32[n]
  for (let i = 0; i < n; i++) i32Store(idx, i, i);
  // Heapsort indices by score descending
  const heapN = n;
  for (let start = (heapN >>> 1) - 1; start >= 0; start--) {
    siftDownScore(scores, idx, start, heapN);
  }
  for (let end = heapN - 1; end > 0; end--) {
    const tmp = i32Load(idx, 0);
    i32Store(idx, 0, i32Load(idx, end));
    i32Store(idx, end, tmp);
    siftDownScore(scores, idx, 0, end);
  }
  // After heapsort ascending; reverse for descending
  for (let i = 0; i < n / 2; i++) {
    const a = i32Load(idx, i);
    i32Store(idx, i, i32Load(idx, n - 1 - i));
    i32Store(idx, n - 1 - i, a);
  }

  // Build ROC by descending score; trapz
  let tp: f64 = 0;
  let fp: f64 = 0;
  let prevTpr: f64 = 0;
  let prevFpr: f64 = 0;
  let auc: f64 = 0;
  let i = 0;
  while (i < n) {
    const sc = f64Load(scores, i32Load(idx, i));
    while (i < n && f64Load(scores, i32Load(idx, i)) == sc) {
      if (f64Load(y, i32Load(idx, i)) == 1.0) tp += 1;
      else fp += 1;
      i++;
    }
    const tpr = tp / f64(nPos);
    const fpr = fp / f64(nNeg);
    auc += (fpr - prevFpr) * (tpr + prevTpr) / 2.0;
    prevTpr = tpr;
    prevFpr = fpr;
  }
  f64Store(outValue, 0, auc);
  return OK;
}

function siftDownScore(scores: usize, idx: usize, root: i32, end: i32): void {
  let r = root;
  while (true) {
    let child = (r << 1) + 1;
    if (child >= end) break;
    const right = child + 1;
    if (
      right < end &&
      f64Load(scores, i32Load(idx, right)) > f64Load(scores, i32Load(idx, child))
    ) {
      child = right;
    }
    if (f64Load(scores, i32Load(idx, r)) >= f64Load(scores, i32Load(idx, child))) {
      break;
    }
    const tmp = i32Load(idx, r);
    i32Store(idx, r, i32Load(idx, child));
    i32Store(idx, child, tmp);
    r = child;
  }
}

/**
 * Average precision (sklearn stepwise). Distinct from trapezoidal PR-AUC.
 * AP = Σ (R_n − R_{n−1}) P_n
 */
export function metricAveragePrecisionBinary(
  y: usize,
  scores: usize,
  n: i32,
  scratch: usize,
  outValue: usize,
): i32 {
  if (n < 1) return ERR_UNDEFINED;
  let nPos: i32 = 0;
  for (let i = 0; i < n; i++) {
    const yi = f64Load(y, i);
    if (yi == 1.0) nPos++;
    else if (yi != 0.0) return ERR_DOMAIN;
  }
  if (nPos == 0) return ERR_UNDEFINED;

  const idx = scratch;
  for (let i = 0; i < n; i++) i32Store(idx, i, i);
  for (let start = (n >>> 1) - 1; start >= 0; start--) {
    siftDownScore(scores, idx, start, n);
  }
  for (let end = n - 1; end > 0; end--) {
    const tmp = i32Load(idx, 0);
    i32Store(idx, 0, i32Load(idx, end));
    i32Store(idx, end, tmp);
    siftDownScore(scores, idx, 0, end);
  }
  for (let i = 0; i < n / 2; i++) {
    const a = i32Load(idx, i);
    i32Store(idx, i, i32Load(idx, n - 1 - i));
    i32Store(idx, n - 1 - i, a);
  }

  let tp: f64 = 0;
  let fp: f64 = 0;
  let prevRecall: f64 = 0;
  let ap: f64 = 0;
  let i = 0;
  while (i < n) {
    const sc = f64Load(scores, i32Load(idx, i));
    while (i < n && f64Load(scores, i32Load(idx, i)) == sc) {
      if (f64Load(y, i32Load(idx, i)) == 1.0) tp += 1;
      else fp += 1;
      i++;
    }
    const precision = tp / (tp + fp);
    const recall = tp / f64(nPos);
    ap += (recall - prevRecall) * precision;
    prevRecall = recall;
  }
  f64Store(outValue, 0, ap);
  return OK;
}

/**
 * Multiclass log loss. probs row-major n×nClasses; yClassIds i32 in [0, nClasses).
 * Clip each probability; renormalize row after clip (sklearn).
 */
export function metricLogLossMulticlass(
  yClassIds: usize,
  probs: usize,
  n: i32,
  nClasses: i32,
  outValue: usize,
): i32 {
  if (n <= 0 || nClasses < 2) return ERR_SHAPE;
  let sum: f64 = 0;
  let c: f64 = 0;
  for (let i = 0; i < n; i++) {
    const yi = i32Load(yClassIds, i);
    if (yi < 0 || yi >= nClasses) return ERR_DOMAIN;
    // Clip row
    let rowSum: f64 = 0;
    for (let j = 0; j < nClasses; j++) {
      let pr = f64Load(probs, i * nClasses + j);
      if (pr < LOG_LOSS_EPS) pr = LOG_LOSS_EPS;
      if (pr > 1.0 - LOG_LOSS_EPS) pr = 1.0 - LOG_LOSS_EPS;
      f64Store(probs, i * nClasses + j, pr); // mutate scratch copy — host should pass copy
      rowSum += pr;
    }
    const prTrue = f64Load(probs, i * nClasses + yi) / rowSum;
    const v = -Math.log(prTrue);
    const t = sum + v;
    if (abs(sum) >= abs(v)) c += sum - t + v;
    else c += v - t + sum;
    sum = t;
  }
  f64Store(outValue, 0, (sum + c) / f64(n));
  return OK;
}

/**
 * Multiclass confusion: y and pred as class ids 0..C-1.
 * out: C×C row-major counts as f64 (row = true).
 */
export function metricMulticlassConfusion(
  y: usize,
  pred: usize,
  n: i32,
  nClasses: i32,
  out: usize,
): i32 {
  if (n <= 0 || nClasses < 2) return ERR_SHAPE;
  const cells = nClasses * nClasses;
  for (let i = 0; i < cells; i++) f64Store(out, i, 0);
  for (let i = 0; i < n; i++) {
    const yi = i32(f64Load(y, i));
    const pi = i32(f64Load(pred, i));
    if (yi < 0 || yi >= nClasses || pi < 0 || pi >= nClasses) return ERR_DOMAIN;
    const idx = yi * nClasses + pi;
    f64Store(out, idx, f64Load(out, idx) + 1);
  }
  return OK;
}
