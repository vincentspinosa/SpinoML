/**
 * Gradient Boosting (A-GB) — sequential CART residual trees.
 * Reference: sklearn.ensemble GradientBoosting{Regressor,Classifier} 1.10.0.
 *
 * Factory defaults:
 * - loss: squared_error (reg); log_loss (clf). Also: huber, quantile, absolute_error (reg).
 * - learning_rate=0.1; n_estimators=100; max_depth=3; subsample=1.0; alpha=0.9
 * - warm_start=false; criterion=friedman_mse (split proxy; sklearn 1.10 ignores criterion)
 * - init: SE=ȳ; Huber/AbsoluteError=median; Quantile=α-percentile; binary clf=logit(p̄); multiclass=log p_k − mean log p
 *
 * Stage m: F_m = F_{m−1} + ν · h_m
 * SE: neg_g = y−F; leaf = mean(neg_g)
 * AbsoluteError (sklearn._loss AbsoluteError / CyAbsoluteError):
 *   gradient = 1 if F>y else −1; neg_g = −gradient → +1 if y≥F else −1;
 *   leaf = median(y−F) via fit_intercept_only (np.median; DummyRegressor q=0.5 for init)
 * Huber: δ = weighted inverted_cdf α-quantile of |y−F|; neg_g = clip(y−F,±δ);
 *        leaf = median(r) + mean(sign(r−med)·min(|r−med|,δ)), r=y−F (sklearn fit_intercept_only)
 * Quantile/pinball: neg_g = α if y≥F else α−1; leaf = α-percentile of r (np.percentile linear)
 * Binary log_loss / multiclass: unchanged Newton leaves
 *
 * warm_start: continue from startStage with F / nodes / roots already filled.
 * Deferred: sample_weight; GBM ccp_alpha; early stopping / validation_fraction.
 * PRNG model stream (subsample&lt;1). No JS numerical fallback.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";
import { CART_NODE_STRIDE } from "./cart";
import {
  prngSelectStream,
  prngUseStream,
  prngNextBounded,
  STREAM_MODEL,
} from "./prng";

/** np.finfo(float64).eps — multinomial init clipping (scikit-learn). */
const F64_EPS: f64 = 2.220446049250313e-16;

const EPS: f64 = 1e-12;

/** Regressor loss ids (gbmFitReg). */
export const LOSS_SQUARED_ERROR: i32 = 0;
export const LOSS_HUBER: i32 = 1;
export const LOSS_QUANTILE: i32 = 2;
export const LOSS_ABSOLUTE_ERROR: i32 = 3;

// ── Impurity importances (sklearn GradientBoosting feature_importances_) ─
// Each split adds its decrease in squared error of the stage target,
// Σ_L²/n_L + Σ_R²/n_R − Σ²/n, divided by the tree's root size; the host
// normalizes the totals (mean over trees, then sum to 1, as sklearn).
// ── Options for the next fit / predict (engines plan 6.3) ────────────────
/** Sample weights (n f64), 0 = unit weights. */
let gW: usize = 0;
/** max_features: features examined per split (0 = all), scratch nFeat i32. */
let gMaxFeat: i32 = 0;
let gFeatBuf: usize = 0;
/** min_impurity_decrease on the weighted squared-error decrease / root weight. */
let gMinImp: f64 = 0;
/** Binary exponential loss (AdaBoost): proba = expit(2F). */
let gExp: i32 = 0;

export function gbmSetOptions(weights: usize, maxFeatures: i32, featScratch: usize, minImpurityDecrease: f64, exponential: i32): i32 {
  if (maxFeatures < 0 || !(minImpurityDecrease >= 0)) return ERR_DOMAIN;
  gW = weights;
  gMaxFeat = maxFeatures;
  gFeatBuf = featScratch;
  gMinImp = minImpurityDecrease;
  gExp = exponential;
  return OK;
}

@inline function wOf(i: i32): f64 {
  return gW != 0 ? f64Load(gW, i) : 1.0;
}

function wSum(indices: usize, nIdx: i32): f64 {
  if (gW == 0) return f64(nIdx);
  let s: f64 = 0;
  for (let i = 0; i < nIdx; i++) s += f64Load(gW, i32Load(indices, i));
  return s;
}

/** Σ w·target over indices. */
function wTarget(target: usize, indices: usize, nIdx: i32): f64 {
  let s: f64 = 0;
  for (let i = 0; i < nIdx; i++) {
    const r = i32Load(indices, i);
    s += wOf(r) * f64Load(target, r);
  }
  return s;
}

let gImp: usize = 0;
let gImpN: i32 = 0;
let gRootN: f64 = 1;

export function gbmSetImportanceBuffer(ptr: usize, nFeat: i32): void {
  gImp = ptr;
  gImpN = nFeat;
  if (ptr != 0) for (let j = 0; j < nFeat; j++) f64Store(ptr, j, 0);
}

function nodeFeat(nodes: usize, i: i32): i32 {
  return i32Load(nodes + usize(i * CART_NODE_STRIDE), 0);
}
function nodeLeft(nodes: usize, i: i32): i32 {
  return i32Load(nodes + usize(i * CART_NODE_STRIDE), 1);
}
function nodeRight(nodes: usize, i: i32): i32 {
  return i32Load(nodes + usize(i * CART_NODE_STRIDE), 2);
}
function nodeThr(nodes: usize, i: i32): f64 {
  return f64Load(nodes + usize(i * CART_NODE_STRIDE) + 16, 0);
}
function nodeVal(nodes: usize, i: i32): f64 {
  return f64Load(nodes + usize(i * CART_NODE_STRIDE) + 24, 0);
}
function writeNode(
  nodes: usize,
  i: i32,
  feature: i32,
  left: i32,
  right: i32,
  nSamples: i32,
  thr: f64,
  value: f64,
): void {
  const b = nodes + usize(i * CART_NODE_STRIDE);
  i32Store(b, 0, feature);
  i32Store(b, 1, left);
  i32Store(b, 2, right);
  i32Store(b, 3, nSamples);
  f64Store(b + 16, 0, thr);
  f64Store(b + 24, 0, value);
}

function sortByFeat(
  X: usize,
  nFeat: i32,
  feat: i32,
  indices: usize,
  nIdx: i32,
  tmp: usize,
): void {
  // Stable: insertion sort for small nodes, bottom-up merge sort (same permutation) above.
  if (nIdx <= 32) {
    for (let i = 1; i < nIdx; i++) {
      const key = i32Load(indices, i);
      const keyV = f64Load(X, key * nFeat + feat);
      let j = i - 1;
      while (j >= 0 && f64Load(X, i32Load(indices, j) * nFeat + feat) > keyV) {
        i32Store(indices, j + 1, i32Load(indices, j));
        j--;
      }
      i32Store(indices, j + 1, key);
    }
    return;
  }
  let src = indices;
  let dst = tmp;
  for (let w = 1; w < nIdx; w *= 2) {
    for (let lo = 0; lo < nIdx; lo += 2 * w) {
      const mid = min(lo + w, nIdx);
      const hi = min(lo + 2 * w, nIdx);
      let a = lo;
      let b = mid;
      let o = lo;
      while (a < mid && b < hi) {
        const ia = i32Load(src, a);
        const ib = i32Load(src, b);
        if (f64Load(X, ib * nFeat + feat) < f64Load(X, ia * nFeat + feat)) {
          i32Store(dst, o++, ib);
          b++;
        } else {
          i32Store(dst, o++, ia);
          a++;
        }
      }
      while (a < mid) i32Store(dst, o++, i32Load(src, a++));
      while (b < hi) i32Store(dst, o++, i32Load(src, b++));
    }
    const t = src;
    src = dst;
    dst = t;
  }
  if (src != indices) for (let i = 0; i < nIdx; i++) i32Store(indices, i, i32Load(src, i));
}

function partition(
  X: usize,
  nFeat: i32,
  feat: i32,
  thr: f64,
  indices: usize,
  nIdx: i32,
): i32 {
  let L = 0;
  let R = nIdx - 1;
  while (L <= R) {
    const row = i32Load(indices, L);
    if (f64Load(X, row * nFeat + feat) <= thr) L++;
    else {
      const rowR = i32Load(indices, R);
      i32Store(indices, L, rowR);
      i32Store(indices, R, row);
      R--;
    }
  }
  return L;
}

function sumTarget(target: usize, indices: usize, nIdx: i32): f64 {
  let s: f64 = 0;
  for (let i = 0; i < nIdx; i++) s += f64Load(target, i32Load(indices, i));
  return s;
}


/**
 * Leaf value modes:
 * 0 = mean (squared_error)
 * 1 = binary Newton Σr/Σp(1−p)  (target=r, hess=p buffer)
 * 2 = multiclass Newton ((K−1)/K)·Σr/Σ|r|(1−|r|)
 */
function leafValue(
  mode: i32,
  target: usize,
  hess: usize,
  indices: usize,
  nIdx: i32,
  nClasses: i32,
): f64 {
  if (mode == 0) {
    return wTarget(target, indices, nIdx) / wSum(indices, nIdx);
  }
  if (mode == 1 || mode == 3) {
    // 1: binomial Newton Σw·r / Σw·p(1−p); 3: exponential Σw·r / Σw·h (h = hessian).
    let num: f64 = 0;
    let den: f64 = 0;
    for (let i = 0; i < nIdx; i++) {
      const idx = i32Load(indices, i);
      const w = wOf(idx);
      num += w * f64Load(target, idx);
      const p = f64Load(hess, idx);
      den += w * (mode == 1 ? p * (1.0 - p) : p);
    }
    if (den < EPS) den = EPS;
    return num / den;
  }
  // multiclass
  let num: f64 = 0;
  let den: f64 = 0;
  for (let i = 0; i < nIdx; i++) {
    const idx = i32Load(indices, i);
    const r = f64Load(target, idx);
    const w = wOf(idx);
    num += w * r;
    const ar = r < 0 ? -r : r;
    den += w * ar * (1.0 - ar);
  }
  if (den < EPS) den = EPS;
  const K = f64(nClasses);
  return ((K - 1.0) / K) * (num / den);
}

/**
 * MSE node impurity, Σw·y² / W − (Σw·y / W)² as scikit-learn computes it, but exactly 0 when every target is
 * the same value (that formula leaves a rounding residue of ~ulp(y²), which can exceed EPSILON and let a
 * constant node be split at zero gain; with sign-like or clipped gradients constant nodes are common).
 */
function nodeImpurity(target: usize, indices: usize, nIdx: i32): f64 {
  if (nIdx > 0) {
    const v0 = f64Load(target, i32Load(indices, 0));
    let same = true;
    for (let i = 1; i < nIdx && same; i++) same = f64Load(target, i32Load(indices, i)) == v0;
    if (same) return 0;
  }
  let s: f64 = 0;
  let sq: f64 = 0;
  let w: f64 = 0;
  for (let i = 0; i < nIdx; i++) {
    const r = i32Load(indices, i);
    const wi = wOf(r);
    const v = f64Load(target, r);
    s += wi * v;
    sq += wi * v * v;
    w += wi;
  }
  if (!(w > 0)) return 0;
  const m = s / w;
  return sq / w - m * m;
}

function findBestFriedman(
  X: usize,
  target: usize,
  nFeat: i32,
  indices: usize,
  nIdx: i32,
  minSamplesLeaf: i32,
  sortBuf: usize,
  outFeat: usize,
  outThr: usize,
): f64 {
  let best: f64 = -1;
  let bestFeat: i32 = -1;
  let bestThr: f64 = 0;
  let kFeat = nFeat;
  if (gMaxFeat > 0 && gMaxFeat < nFeat && gFeatBuf != 0) {
    for (let f = 0; f < nFeat; f++) i32Store(gFeatBuf, f, f);
    for (let f = 0; f < gMaxFeat; f++) {
      const j = f + i32(prngNextBounded(u64(nFeat - f)));
      const tmp = i32Load(gFeatBuf, f);
      i32Store(gFeatBuf, f, i32Load(gFeatBuf, j));
      i32Store(gFeatBuf, j, tmp);
    }
    kFeat = gMaxFeat;
  }
  for (let fi = 0; fi < kFeat; fi++) {
    const feat = kFeat < nFeat ? i32Load(gFeatBuf, fi) : fi;
    for (let i = 0; i < nIdx; i++) i32Store(sortBuf, i, i32Load(indices, i));
    // Merge scratch after the node outputs (host allocates sortBuf as 8n + 32 bytes).
    sortByFeat(X, nFeat, feat, sortBuf, nIdx, sortBuf + usize(nIdx) * 4 + 16);
    // Running sums (sklearn FriedmanMSE.update): left grows, right = total − left.
    const sT = wTarget(target, sortBuf, nIdx);
    const nT = wSum(sortBuf, nIdx);
    let sL: f64 = 0;
    let nL: f64 = 0;
    for (let pos = 1; pos <= nIdx - minSamplesLeaf; pos++) {
      const a = i32Load(sortBuf, pos - 1);
      const wa = wOf(a);
      sL += wa * f64Load(target, a);
      nL += wa;
      if (pos < minSamplesLeaf) continue;
      const b = i32Load(sortBuf, pos);
      const va = f64Load(X, a * nFeat + feat);
      const vb = f64Load(X, b * nFeat + feat);
      if (va == vb) continue;
      const nR = nT - nL;
      if (!(nL > 0) || !(nR > 0)) continue;
      const diff = sL / nL - (sT - sL) / nR;
      const imp = (nL * nR / (nL + nR)) * diff * diff;
      // First maximum, as scikit-learn's scan: gains within 1e-12 (relative) are ties and keep the earlier
      // split (gradients such as sign(y − F) take few values, so exactly equal gains are frequent and their
      // floating-point values differ only by rounding).
      if (imp > best + 1e-12 * max(abs(best), 1e-300)) {
        best = imp;
        bestFeat = feat;
        bestThr = 0.5 * (va + vb);
      }
    }
  }
  if (bestFeat < 0) return -1;
  i32Store(outFeat, 0, bestFeat);
  f64Store(outThr, 0, bestThr);
  return best;
}

function buildResidualTree(
  X: usize,
  target: usize,
  hess: usize,
  nFeat: i32,
  indices: usize,
  nIdx: i32,
  depth: i32,
  maxDepth: i32,
  minSamplesSplit: i32,
  minSamplesLeaf: i32,
  leafMode: i32,
  nClasses: i32,
  nodes: usize,
  nodeCursor: i32,
  maxNodes: i32,
  sortBuf: usize,
  outRoot: usize,
): i32 {
  if (nodeCursor >= maxNodes) return -1;
  const my = nodeCursor;
  nodeCursor++;
  const value = leafValue(leafMode, target, hess, indices, nIdx, nClasses);
  if (depth == 0) gRootN = wSum(indices, nIdx);

  if (nIdx < minSamplesSplit || nIdx < 2 * minSamplesLeaf || (maxDepth >= 0 && depth >= maxDepth) || nodeImpurity(target, indices, nIdx) <= 2.220446049250313e-16) {
    // scikit-learn's depth-first builder also stops at zero impurity (constant gradient, frequent with
    // sign-like gradients): splitting such a node would change the leaves' line search.
    writeNode(nodes, my, -1, -1, -1, nIdx, 0, value);
    i32Store(outRoot, 0, my);
    return nodeCursor;
  }

  const thrPtr = sortBuf + usize(nIdx) * 4;
  const featOut = thrPtr + 8;
  const imp = findBestFriedman(
    X,
    target,
    nFeat,
    indices,
    nIdx,
    minSamplesLeaf,
    sortBuf,
    featOut,
    thrPtr,
  );
  if (imp < 0) {
    writeNode(nodes, my, -1, -1, -1, nIdx, 0, value);
    i32Store(outRoot, 0, my);
    return nodeCursor;
  }
  const feat = i32Load(featOut, 0);
  const thr = f64Load(thrPtr, 0);
  const nLeft = partition(X, nFeat, feat, thr, indices, nIdx);
  if (nLeft < minSamplesLeaf || nIdx - nLeft < minSamplesLeaf) {
    writeNode(nodes, my, -1, -1, -1, nIdx, 0, value);
    i32Store(outRoot, 0, my);
    return nodeCursor;
  }

  // Weighted squared-error decrease (N_t·imp_t − N_L·imp_L − N_R·imp_R) / N_root.
  const sL = wTarget(target, indices, nLeft);
  const sR = wTarget(target, indices + usize(nLeft) * 4, nIdx - nLeft);
  const wL = wSum(indices, nLeft);
  const wR = wSum(indices + usize(nLeft) * 4, nIdx - nLeft);
  const sP = sL + sR;
  const decN = ((sL * sL) / wL + (sR * sR) / wR - (sP * sP) / (wL + wR)) / gRootN;
  // sklearn FriedmanMSE.impurity_improvement: wL·wR·(meanL − meanR)² / w_node — the
  // unnormalized weighted squared-error decrease (no division by the root weight).
  if (gMinImp > 0 && decN * gRootN + 2.220446049250313e-16 < gMinImp) {
    writeNode(nodes, my, -1, -1, -1, nIdx, 0, value);
    i32Store(outRoot, 0, my);
    return nodeCursor;
  }
  writeNode(nodes, my, feat, -1, -1, nIdx, thr, value);
  if (gImp != 0 && feat < gImpN) {
    f64Store(gImp, feat, f64Load(gImp, feat) + decN);
  }
  nodeCursor = buildResidualTree(
    X,
    target,
    hess,
    nFeat,
    indices,
    nLeft,
    depth + 1,
    maxDepth,
    minSamplesSplit,
    minSamplesLeaf,
    leafMode,
    nClasses,
    nodes,
    nodeCursor,
    maxNodes,
    sortBuf,
    outRoot,
  );
  if (nodeCursor < 0) return -1;
  const left = i32Load(outRoot, 0);
  nodeCursor = buildResidualTree(
    X,
    target,
    hess,
    nFeat,
    indices + usize(nLeft) * 4,
    nIdx - nLeft,
    depth + 1,
    maxDepth,
    minSamplesSplit,
    minSamplesLeaf,
    leafMode,
    nClasses,
    nodes,
    nodeCursor,
    maxNodes,
    sortBuf,
    outRoot,
  );
  if (nodeCursor < 0) return -1;
  const right = i32Load(outRoot, 0);
  writeNode(nodes, my, feat, left, right, nIdx, thr, value);
  i32Store(outRoot, 0, my);
  return nodeCursor;
}

function traverse(nodes: usize, root: i32, X: usize, row: i32, nFeat: i32): f64 {
  let node = root;
  while (true) {
    const feat = nodeFeat(nodes, node);
    if (feat < 0) return nodeVal(nodes, node);
    if (f64Load(X, row * nFeat + feat) <= nodeThr(nodes, node)) {
      node = nodeLeft(nodes, node);
    } else {
      node = nodeRight(nodes, node);
    }
  }
}

function traverseLeafIdx(
  nodes: usize,
  root: i32,
  X: usize,
  row: i32,
  nFeat: i32,
): i32 {
  let node = root;
  while (true) {
    const feat = nodeFeat(nodes, node);
    if (feat < 0) return node;
    if (f64Load(X, row * nFeat + feat) <= nodeThr(nodes, node)) {
      node = nodeLeft(nodes, node);
    } else {
      node = nodeRight(nodes, node);
    }
  }
}

function setNodeVal(nodes: usize, i: i32, value: f64): void {
  f64Store(nodes + usize(i * CART_NODE_STRIDE) + 24, 0, value);
}

function sortF64InPlace(buf: usize, n: i32): void {
  for (let i = 1; i < n; i++) {
    const key = f64Load(buf, i);
    let j = i - 1;
    while (j >= 0 && f64Load(buf, j) > key) {
      f64Store(buf, j + 1, f64Load(buf, j));
      j--;
    }
    f64Store(buf, j + 1, key);
  }
}

/** NumPy default linear percentile (Hyndman & Fan type 7). q in [0,1]. */
function percentileLinear(sortedBuf: usize, n: i32, q: f64): f64 {
  if (n <= 0) return 0;
  if (n == 1) return f64Load(sortedBuf, 0);
  if (q <= 0) return f64Load(sortedBuf, 0);
  if (q >= 1) return f64Load(sortedBuf, n - 1);
  const idx = q * f64(n - 1);
  const lo = i32(Math.floor(idx));
  const hi = lo + 1;
  if (hi >= n) return f64Load(sortedBuf, n - 1);
  const frac = idx - f64(lo);
  return f64Load(sortedBuf, lo) * (1.0 - frac) + f64Load(sortedBuf, hi) * frac;
}

/**
 * sklearn.utils.stats._weighted_percentile with unit weights, average=False
 * (inverted_cdf). percentileRank in [0, 100].
 */
function percentileInvertedCdfUnit(
  sortedBuf: usize,
  n: i32,
  percentileRank: f64,
): f64 {
  if (n <= 0) return 0;
  let adjusted = (percentileRank / 100.0) * f64(n);
  if (adjusted == 0) {
    // xp.nextafter bump for rank 0
    adjusted = 1e-15;
  }
  // searchsorted right: smallest i with (i+1) >= adjusted → i = ceil(adjusted)-1
  let i = i32(Math.ceil(adjusted)) - 1;
  if (i < 0) i = 0;
  if (i >= n) i = n - 1;
  return f64Load(sortedBuf, i);
}

function huberLeafUpdate(work: usize, nLeaf: i32, delta: f64): f64 {
  if (nLeaf <= 0) return 0;
  sortF64InPlace(work, nLeaf);
  const med = percentileInvertedCdfUnit(work, nLeaf, 50.0);
  let term: f64 = 0;
  for (let i = 0; i < nLeaf; i++) {
    const d = f64Load(work, i) - med;
    const ad = d < 0 ? -d : d;
    const clipped = ad < delta ? ad : delta;
    term += d < 0 ? -clipped : d > 0 ? clipped : 0;
  }
  return med + term / f64(nLeaf);
}

function quantileLeafUpdate(work: usize, nLeaf: i32, alpha: f64): f64 {
  if (nLeaf <= 0) return 0;
  sortF64InPlace(work, nLeaf);
  // The α-quantile that minimizes the pinball loss (inverted CDF); an interpolated quantile does not.
  return percentileInvertedCdfUnit(work, nLeaf, 100.0 * alpha);
}

/**
 * Replace leaf values for Huber / Quantile / AbsoluteError
 * (sklearn _update_terminal_regions else-branch).
 * Only samples in sampleIdx[0..nSub) contribute to the line search.
 */
function updateTerminalRegionsRobust(
  X: usize,
  y: usize,
  F: usize,
  n: i32,
  nFeat: i32,
  nodes: usize,
  root: i32,
  nodeBegin: i32,
  nodeEnd: i32,
  sampleIdx: usize,
  nSub: i32,
  loss: i32,
  delta: f64,
  alpha: f64,
  work: usize,
): void {
  for (let leaf = nodeBegin; leaf < nodeEnd; leaf++) {
    if (nodeFeat(nodes, leaf) >= 0) continue;
    let nLeaf = 0;
    for (let s = 0; s < nSub; s++) {
      const row = i32Load(sampleIdx, s);
      if (traverseLeafIdx(nodes, root, X, row, nFeat) != leaf) continue;
      f64Store(work, nLeaf, f64Load(y, row) - f64Load(F, row));
      nLeaf++;
    }
    if (nLeaf < 1) continue;
    let upd: f64;
    if (loss == LOSS_HUBER) {
      upd = huberLeafUpdate(work, nLeaf, delta);
    } else if (loss == LOSS_ABSOLUTE_ERROR) {
      // AbsoluteError.fit_intercept_only with sample weights (GradientBoosting always passes them):
      // _weighted_percentile(y − F, 50), the inverted-CDF (lower) median.
      sortF64InPlace(work, nLeaf);
      upd = percentileInvertedCdfUnit(work, nLeaf, 50.0);
    } else {
      upd = quantileLeafUpdate(work, nLeaf, alpha);
    }
    setNodeVal(nodes, leaf, upd);
  }
}

function sigmoid(z: f64): f64 {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1.0 / (1.0 + e);
  }
  const e = Math.exp(z);
  return e / (1.0 + e);
}

/**
 * Fit GradientBoostingRegressor (squared_error | huber | quantile | absolute_error).
 * F length n; residual length n; work length n; sampleIdx n; sortBuf n+4.
 * treeRoots: nEstimators; nodes pool; outInit 1 f64; outNodeCount 1 i32.
 * stagedOut optional: n * nEstimators (0 to skip).
 * warm_start: startStage>0 keeps F and nodes[0..nodeCursor); adds stages startStage..nEstimators-1.
 * alpha: Huber/quantile level (sklearn alpha, default 0.9); ignored for SE / absolute_error.
 */
export function gbmFitReg(
  X: usize,
  y: usize,
  n: i32,
  nFeat: i32,
  nEstimators: i32,
  learningRate: f64,
  maxDepth: i32,
  minSamplesSplit: i32,
  minSamplesLeaf: i32,
  subsample: f64,
  loss: i32,
  alpha: f64,
  startStage: i32,
  nodeCursor: i32,
  F: usize,
  residual: usize,
  work: usize,
  sampleIdx: usize,
  sortBuf: usize,
  nodes: usize,
  maxNodes: i32,
  treeRoots: usize,
  tmpRoot: usize,
  stagedOut: usize,
  outInit: usize,
  outNodeCount: usize,
): i32 {
  if (n < 1 || nFeat < 1 || nEstimators < 1) return ERR_SHAPE;
  if (!(learningRate > 0) || !(subsample > 0) || subsample > 1) return ERR_DOMAIN;
  if (loss < LOSS_SQUARED_ERROR || loss > LOSS_ABSOLUTE_ERROR) return ERR_DOMAIN;
  if (
    (loss == LOSS_HUBER || loss == LOSS_QUANTILE) &&
    (!(alpha > 0) || !(alpha < 1))
  ) {
    return ERR_DOMAIN;
  }
  if (startStage < 0 || startStage > nEstimators) return ERR_DOMAIN;
  if (nodeCursor < 0 || nodeCursor > maxNodes) return ERR_DOMAIN;

  // Chunked fits (startStage > 0 without a reseed) continue the model stream.
  if (startStage == 0) prngSelectStream(STREAM_MODEL);
  else prngUseStream(STREAM_MODEL);
  const nSub = subsample >= 1.0 ? n : i32(Math.floor(subsample * f64(n)));
  if (nSub < 1) return ERR_DOMAIN;

  if (gW != 0 && loss != LOSS_SQUARED_ERROR) return ERR_DOMAIN; // weighted percentiles not implemented
  if (startStage == 0) {
    // Cold start init
    for (let i = 0; i < n; i++) f64Store(work, i, f64Load(y, i));
    sortF64InPlace(work, n);
    let init: f64;
    // scikit-learn's initial estimator, fitted WITHOUT sample weights when none are given: DummyRegressor
    // (strategy "quantile", 0.5 for absolute error and Huber, α for quantile) → numpy's linear percentile.
    // (The leaf updates below do receive weights, of ones, and use _weighted_percentile.)
    if (loss == LOSS_ABSOLUTE_ERROR || loss == LOSS_HUBER) {
      init = percentileLinear(work, n, 0.5);
    } else if (loss == LOSS_QUANTILE) {
      init = percentileLinear(work, n, alpha);
    } else {
      let mean: f64 = 0;
      let wt: f64 = 0;
      for (let i = 0; i < n; i++) {
        mean += wOf(i) * f64Load(y, i);
        wt += wOf(i);
      }
      init = mean / wt;
    }
    f64Store(outInit, 0, init);
    for (let i = 0; i < n; i++) f64Store(F, i, init);
    nodeCursor = 0;
  } else {
    // Preserve prior init already stored by host in outInit / F
  }

  let cursor = nodeCursor;
  for (let t = startStage; t < nEstimators; t++) {
    let delta: f64 = 0;
    if (loss == LOSS_HUBER) {
      for (let i = 0; i < n; i++) {
        const e = f64Load(y, i) - f64Load(F, i);
        f64Store(work, i, e < 0 ? -e : e);
      }
      sortF64InPlace(work, n);
      delta = percentileInvertedCdfUnit(work, n, 100.0 * alpha);
    }

    // Negative gradient into residual
    for (let i = 0; i < n; i++) {
      const r = f64Load(y, i) - f64Load(F, i);
      if (loss == LOSS_HUBER) {
        const ar = r < 0 ? -r : r;
        if (ar <= delta) f64Store(residual, i, r);
        else f64Store(residual, i, r < 0 ? -delta : delta);
      } else if (loss == LOSS_QUANTILE) {
        f64Store(residual, i, r >= 0 ? alpha : alpha - 1.0);
      } else if (loss == LOSS_ABSOLUTE_ERROR) {
        // −CyAbsoluteError.gradient: +1 if y≥F else −1 (tie → +1)
        f64Store(residual, i, r >= 0 ? 1.0 : -1.0);
      } else {
        f64Store(residual, i, r);
      }
    }

    if (subsample >= 1.0) {
      for (let i = 0; i < n; i++) i32Store(sampleIdx, i, i);
    } else {
      for (let i = 0; i < n; i++) i32Store(sampleIdx, i, i);
      for (let i = 0; i < nSub; i++) {
        const j = i + i32(prngNextBounded(u64(n - i)));
        const tmp = i32Load(sampleIdx, i);
        i32Store(sampleIdx, i, i32Load(sampleIdx, j));
        i32Store(sampleIdx, j, tmp);
      }
    }

    const begin = cursor;
    const next = buildResidualTree(
      X,
      residual,
      0,
      nFeat,
      sampleIdx,
      nSub,
      0,
      maxDepth,
      minSamplesSplit,
      minSamplesLeaf,
      0,
      0,
      nodes,
      cursor,
      maxNodes,
      sortBuf,
      tmpRoot,
    );
    if (next < 0) return ERR_DOMAIN;
    const root = i32Load(tmpRoot, 0);
    i32Store(treeRoots, t, root);
    cursor = next;

    if (
      loss == LOSS_HUBER ||
      loss == LOSS_QUANTILE ||
      loss == LOSS_ABSOLUTE_ERROR
    ) {
      updateTerminalRegionsRobust(
        X,
        y,
        F,
        n,
        nFeat,
        nodes,
        root,
        begin,
        next,
        sampleIdx,
        nSub,
        loss,
        delta,
        alpha,
        work,
      );
    }

    for (let i = 0; i < n; i++) {
      const h = traverse(nodes, root, X, i, nFeat);
      f64Store(F, i, f64Load(F, i) + learningRate * h);
      if (stagedOut != 0) {
        f64Store(stagedOut, t * n + i, f64Load(F, i));
      }
    }
  }
  i32Store(outNodeCount, 0, cursor);
  return OK;
}

export function gbmPredictReg(
  X: usize,
  m: i32,
  nFeat: i32,
  nEstimators: i32,
  learningRate: f64,
  init: f64,
  nodes: usize,
  treeRoots: usize,
  outPred: usize,
): i32 {
  if (m < 0 || nFeat < 1 || nEstimators < 1) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    let f = init;
    for (let t = 0; t < nEstimators; t++) {
      f += learningRate * traverse(nodes, i32Load(treeRoots, t), X, i, nFeat);
    }
    f64Store(outPred, i, f);
  }
  return OK;
}

/** Staged predictions: out[stage * m + i] after stage (0-based inclusive). */
export function gbmStagedPredictReg(
  X: usize,
  m: i32,
  nFeat: i32,
  nEstimators: i32,
  learningRate: f64,
  init: f64,
  nodes: usize,
  treeRoots: usize,
  outStaged: usize,
): i32 {
  if (m < 0 || nFeat < 1 || nEstimators < 1) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    let f = init;
    for (let t = 0; t < nEstimators; t++) {
      f += learningRate * traverse(nodes, i32Load(treeRoots, t), X, i, nFeat);
      f64Store(outStaged, t * m + i, f);
    }
  }
  return OK;
}

/**
 * Fit GradientBoostingClassifier log_loss.
 * Binary (nClasses=2): one tree/stage. Multiclass: nClasses trees/stage.
 * treeRoots length = nEstimators * (nClasses==2 ? 1 : nClasses)
 * F: n * nClasses (binary uses 1 column stored as n)
 * hess: n (binary p) or unused for multiclass soft buffer in probs n*nClasses
 * warm_start: startStage>0 keeps F / nodes[0..nodeCursor); adds stages from startStage.
 */
export function gbmFitClf(
  X: usize,
  y: usize,
  n: i32,
  nFeat: i32,
  nClasses: i32,
  nEstimators: i32,
  learningRate: f64,
  maxDepth: i32,
  minSamplesSplit: i32,
  minSamplesLeaf: i32,
  subsample: f64,
  startStage: i32,
  nodeCursor: i32,
  F: usize,
  residual: usize,
  hess: usize,
  probs: usize,
  sampleIdx: usize,
  sortBuf: usize,
  nodes: usize,
  maxNodes: i32,
  treeRoots: usize,
  tmpRoot: usize,
  stagedPred: usize,
  outInit: usize,
  outNodeCount: usize,
): i32 {
  if (n < 1 || nFeat < 1 || nEstimators < 1 || nClasses < 2) return ERR_SHAPE;
  if (!(learningRate > 0) || !(subsample > 0) || subsample > 1) return ERR_DOMAIN;
  if (startStage < 0 || startStage > nEstimators) return ERR_DOMAIN;
  if (nodeCursor < 0 || nodeCursor > maxNodes) return ERR_DOMAIN;

  // Chunked fits (startStage > 0 without a reseed) continue the model stream.
  if (startStage == 0) prngSelectStream(STREAM_MODEL);
  else prngUseStream(STREAM_MODEL);
  const binary = nClasses == 2;
  const treesPerStage = binary ? 1 : nClasses;
  const nSub = subsample >= 1.0 ? n : i32(Math.floor(subsample * f64(n)));
  if (nSub < 1) return ERR_DOMAIN;

  if (startStage == 0) {
    if (binary) {
      let pbar: f64 = 0;
      let wt: f64 = 0;
      for (let i = 0; i < n; i++) {
        pbar += wOf(i) * f64Load(y, i);
        wt += wOf(i);
      }
      pbar /= wt;
      if (pbar < F64_EPS) pbar = F64_EPS;
      if (pbar > 1.0 - F64_EPS) pbar = 1.0 - F64_EPS;
      // Logit link (log-loss) or half-logit link (exponential loss).
      const init = (gExp != 0 ? 0.5 : 1.0) * Math.log(pbar / (1.0 - pbar));
      f64Store(outInit, 0, init);
      for (let i = 0; i < n; i++) f64Store(F, i, init);
    } else {
      // scikit-learn HalfMultinomialLoss.fit_intercept_only:
      // p_k = class share (clipped to [eps, 1−eps]); raw_k = log p_k − mean_k log p_k.
      for (let c = 0; c < nClasses; c++) f64Store(outInit, c, 0);
      for (let i = 0; i < n; i++) {
        const lab = i32(f64Load(y, i));
        if (lab < 0 || lab >= nClasses) return ERR_DOMAIN;
        f64Store(outInit, lab, f64Load(outInit, lab) + wOf(i));
      }
      let wTot: f64 = 0;
      for (let i = 0; i < n; i++) wTot += wOf(i);
      let meanLog: f64 = 0;
      for (let c = 0; c < nClasses; c++) {
        let pc = f64Load(outInit, c) / wTot;
        if (pc < F64_EPS) pc = F64_EPS;
        if (pc > 1.0 - F64_EPS) pc = 1.0 - F64_EPS;
        const lp = Math.log(pc);
        f64Store(outInit, c, lp);
        meanLog += lp;
      }
      meanLog /= f64(nClasses);
      for (let c = 0; c < nClasses; c++) f64Store(outInit, c, f64Load(outInit, c) - meanLog);
      for (let i = 0; i < n; i++) {
        for (let c = 0; c < nClasses; c++) f64Store(F, i * nClasses + c, f64Load(outInit, c));
      }
    }
    nodeCursor = 0;
  }

  let cursor = nodeCursor;
  for (let t = startStage; t < nEstimators; t++) {
    if (binary) {
      for (let i = 0; i < n; i++) {
        const fi = f64Load(F, i);
        if (gExp != 0) {
          // −gradient = y·e^{−F} − (1−y)·e^{F}; hessian = y·e^{−F} + (1−y)·e^{F}
          const yi = f64Load(y, i);
          const a = yi * Math.exp(-fi);
          const b = (1.0 - yi) * Math.exp(fi);
          f64Store(residual, i, a - b);
          f64Store(hess, i, a + b);
        } else {
          const p = sigmoid(fi);
          f64Store(hess, i, p);
          f64Store(residual, i, f64Load(y, i) - p);
        }
      }
      if (subsample >= 1.0) {
        for (let i = 0; i < n; i++) i32Store(sampleIdx, i, i);
      } else {
        for (let i = 0; i < n; i++) i32Store(sampleIdx, i, i);
        for (let i = 0; i < nSub; i++) {
          const j = i + i32(prngNextBounded(u64(n - i)));
          const tmp = i32Load(sampleIdx, i);
          i32Store(sampleIdx, i, i32Load(sampleIdx, j));
          i32Store(sampleIdx, j, tmp);
        }
      }
      const next = buildResidualTree(
        X,
        residual,
        hess,
        nFeat,
        sampleIdx,
        nSub,
        0,
        maxDepth,
        minSamplesSplit,
        minSamplesLeaf,
        gExp != 0 ? 3 : 1,
        2,
        nodes,
        cursor,
        maxNodes,
        sortBuf,
        tmpRoot,
      );
      if (next < 0) return ERR_DOMAIN;
      i32Store(treeRoots, t, i32Load(tmpRoot, 0));
      cursor = next;
      for (let i = 0; i < n; i++) {
        const h = traverse(nodes, i32Load(treeRoots, t), X, i, nFeat);
        f64Store(F, i, f64Load(F, i) + learningRate * h);
        if (stagedPred != 0) {
          f64Store(stagedPred, t * n + i, sigmoid(f64Load(F, i)) >= 0.5 ? 1.0 : 0.0);
        }
      }
    } else {
      // Softmax probs
      for (let i = 0; i < n; i++) {
        let maxF = f64Load(F, i * nClasses);
        for (let c = 1; c < nClasses; c++) {
          const v = f64Load(F, i * nClasses + c);
          if (v > maxF) maxF = v;
        }
        let sum: f64 = 0;
        for (let c = 0; c < nClasses; c++) {
          const e = Math.exp(f64Load(F, i * nClasses + c) - maxF);
          f64Store(probs, i * nClasses + c, e);
          sum += e;
        }
        for (let c = 0; c < nClasses; c++) {
          f64Store(probs, i * nClasses + c, f64Load(probs, i * nClasses + c) / sum);
        }
      }
      for (let k = 0; k < nClasses; k++) {
        for (let i = 0; i < n; i++) {
          const yi = i32(f64Load(y, i)) == k ? 1.0 : 0.0;
          f64Store(residual, i, yi - f64Load(probs, i * nClasses + k));
        }
        if (subsample >= 1.0) {
          for (let i = 0; i < n; i++) i32Store(sampleIdx, i, i);
        } else {
          for (let i = 0; i < n; i++) i32Store(sampleIdx, i, i);
          for (let i = 0; i < nSub; i++) {
            const j = i + i32(prngNextBounded(u64(n - i)));
            const tmp = i32Load(sampleIdx, i);
            i32Store(sampleIdx, i, i32Load(sampleIdx, j));
            i32Store(sampleIdx, j, tmp);
          }
        }
        const next = buildResidualTree(
          X,
          residual,
          0,
          nFeat,
          sampleIdx,
          nSub,
          0,
          maxDepth,
          minSamplesSplit,
          minSamplesLeaf,
          2,
          nClasses,
          nodes,
          cursor,
          maxNodes,
          sortBuf,
          tmpRoot,
        );
        if (next < 0) return ERR_DOMAIN;
        i32Store(treeRoots, t * treesPerStage + k, i32Load(tmpRoot, 0));
        cursor = next;
        for (let i = 0; i < n; i++) {
          const h = traverse(
            nodes,
            i32Load(treeRoots, t * treesPerStage + k),
            X,
            i,
            nFeat,
          );
          const idx = i * nClasses + k;
          f64Store(F, idx, f64Load(F, idx) + learningRate * h);
        }
      }
      if (stagedPred != 0) {
        for (let i = 0; i < n; i++) {
          let best = 0;
          let bestV = f64Load(F, i * nClasses);
          for (let c = 1; c < nClasses; c++) {
            const v = f64Load(F, i * nClasses + c);
            if (v > bestV) {
              bestV = v;
              best = c;
            }
          }
          f64Store(stagedPred, t * n + i, f64(best));
        }
      }
    }
  }
  i32Store(outNodeCount, 0, cursor);
  return OK;
}

export function gbmPredictClf(
  X: usize,
  m: i32,
  nFeat: i32,
  nClasses: i32,
  nEstimators: i32,
  learningRate: f64,
  init: usize,
  nodes: usize,
  treeRoots: usize,
  scratch: usize,
  outPred: usize,
  outProba: usize,
): i32 {
  if (m < 0 || nFeat < 1 || nEstimators < 1 || nClasses < 2) return ERR_SHAPE;
  const binary = nClasses == 2;
  const treesPerStage = binary ? 1 : nClasses;

  for (let i = 0; i < m; i++) {
    if (binary) {
      let f = f64Load(init, 0);
      for (let t = 0; t < nEstimators; t++) {
        f += learningRate * traverse(nodes, i32Load(treeRoots, t), X, i, nFeat);
      }
      const p = sigmoid(gExp != 0 ? 2.0 * f : f);
      if (outProba != 0) {
        f64Store(outProba, i * 2, 1.0 - p);
        f64Store(outProba, i * 2 + 1, p);
      }
      f64Store(outPred, i, p >= 0.5 ? 1.0 : 0.0);
    } else {
      for (let c = 0; c < nClasses; c++) {
        let f = f64Load(init, c);
        for (let t = 0; t < nEstimators; t++) {
          f +=
            learningRate *
            traverse(nodes, i32Load(treeRoots, t * treesPerStage + c), X, i, nFeat);
        }
        f64Store(scratch, c, f);
      }
      let maxF = f64Load(scratch, 0);
      for (let c = 1; c < nClasses; c++) {
        const v = f64Load(scratch, c);
        if (v > maxF) maxF = v;
      }
      let sum: f64 = 0;
      for (let c = 0; c < nClasses; c++) {
        const e = Math.exp(f64Load(scratch, c) - maxF);
        f64Store(scratch, c, e);
        sum += e;
      }
      let best = 0;
      let bestP = -1.0;
      for (let c = 0; c < nClasses; c++) {
        const p = f64Load(scratch, c) / sum;
        if (outProba != 0) f64Store(outProba, i * nClasses + c, p);
        if (p > bestP) {
          bestP = p;
          best = c;
        }
      }
      f64Store(outPred, i, f64(best));
    }
  }
  return OK;
}

export function gbmStagedPredictClf(
  X: usize,
  m: i32,
  nFeat: i32,
  nClasses: i32,
  nEstimators: i32,
  learningRate: f64,
  init: usize,
  nodes: usize,
  treeRoots: usize,
  scratch: usize,
  outStaged: usize,
): i32 {
  if (m < 0 || nFeat < 1 || nEstimators < 1 || nClasses < 2) return ERR_SHAPE;
  const binary = nClasses == 2;
  const treesPerStage = binary ? 1 : nClasses;

  for (let i = 0; i < m; i++) {
    if (binary) {
      let f = f64Load(init, 0);
      for (let t = 0; t < nEstimators; t++) {
        f += learningRate * traverse(nodes, i32Load(treeRoots, t), X, i, nFeat);
        f64Store(outStaged, t * m + i, sigmoid(f) >= 0.5 ? 1.0 : 0.0);
      }
    } else {
      for (let c = 0; c < nClasses; c++) f64Store(scratch, c, f64Load(init, c));
      for (let t = 0; t < nEstimators; t++) {
        for (let c = 0; c < nClasses; c++) {
          const h = traverse(
            nodes,
            i32Load(treeRoots, t * treesPerStage + c),
            X,
            i,
            nFeat,
          );
          f64Store(scratch, c, f64Load(scratch, c) + learningRate * h);
        }
        let best = 0;
        let bestV = f64Load(scratch, 0);
        for (let c = 1; c < nClasses; c++) {
          const v = f64Load(scratch, c);
          if (v > bestV) {
            bestV = v;
            best = c;
          }
        }
        f64Store(outStaged, t * m + i, f64(best));
      }
    }
  }
  return OK;
}
