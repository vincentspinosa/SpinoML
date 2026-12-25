/**
 * CART decision trees + Random Forest (A-DT / A-RF).
 * Reference: sklearn.tree DecisionTree{Regressor,Classifier} 1.10.0;
 * sklearn.ensemble RandomForest{Regressor,Classifier} 1.10.0.
 *
 * Criteria: squared_error, absolute_error (MAE), poisson, gini, entropy.
 * Splitters: best (midpoints); random (U[min,max] threshold, SpinoML PRNG).
 * ccp_alpha: sklearn cost-complexity pruning after grow (≤16384 nodes).
 * OOB: bootstrap forests only; R² (reg) / accuracy (clf).
 *
 * Impurity (sklearn._criterion):
 * - MSE: Σw(y−ȳ)²/W; leaf = Σwy/W  (unit w → mean)
 * - MAE: mean(|y − median|); leaf = median (even n → average of two middle)
 * - Poisson: mean(y·log(y/ȳ)) for y>0 (half-deviance without factor 2); leaf = mean
 * - Gini: 1 − Σ (W_k/W)²; Entropy: −Σ p_k log2(p_k) (SpinoML log2; sklearn ln scales only)
 * Decrease (node-local): I_parent − (W_L/W)I_L − (W_R/W)I_R
 *   (sklearn also multiplies N_t/N_total for min_impurity_decrease; factor constant
 *    per node so argmax matches; prove with min_impurity_decrease=0)
 *
 * sample_weight: optional ptr (0 = unit). Proven for MSE / Gini / Entropy.
 * class_weight: host expands into sample_weight (compute_class_weight).
 * Deferred: weighted MAE (Fenwick median); weighted Poisson; weighted CCP
 *   (nodes store integer nSamples, not weighted_n_node_samples).
 * True permanent deferral: sklearn rand_r identity (SpinoML xoshiro).
 * PRNG: model stream. No JS numerical fallback.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";
import {
  prngSelectStream,
  prngUseStream,
  prngNextBounded,
  prngNextF64,
  STREAM_MODEL,
} from "./prng";

export const CRIT_MSE: i32 = 0;
export const CRIT_GINI: i32 = 1;
export const CRIT_ENTROPY: i32 = 2;
export const CRIT_MAE: i32 = 3;
export const CRIT_POISSON: i32 = 4;

export const SPLITTER_BEST: i32 = 0;
export const SPLITTER_RANDOM: i32 = 1;

export const MAXFEAT_ALL: i32 = 0;
export const MAXFEAT_SQRT: i32 = -1;
export const MAXFEAT_LOG2: i32 = -2;

/** sklearn FEATURE_THRESHOLD (float32 trees); used for random constant check. */
const FEATURE_THRESHOLD: f64 = 1e-7;

/** Node: feature, left, right, nSamples, threshold, value = 32 bytes. */
export const CART_NODE_STRIDE: i32 = 32;

function nodeFeat(nodes: usize, i: i32): i32 {
  return i32Load(nodes + usize(i * CART_NODE_STRIDE), 0);
}
function nodeLeft(nodes: usize, i: i32): i32 {
  return i32Load(nodes + usize(i * CART_NODE_STRIDE), 1);
}
function nodeRight(nodes: usize, i: i32): i32 {
  return i32Load(nodes + usize(i * CART_NODE_STRIDE), 2);
}
function nodeN(nodes: usize, i: i32): i32 {
  return i32Load(nodes + usize(i * CART_NODE_STRIDE), 3);
}
function nodeThr(nodes: usize, i: i32): f64 {
  return f64Load(nodes + usize(i * CART_NODE_STRIDE) + 16, 0);
}
function nodeVal(nodes: usize, i: i32): f64 {
  return f64Load(nodes + usize(i * CART_NODE_STRIDE) + 24, 0);
}

function writeCartNode(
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

function resolveMaxFeatures(nFeat: i32, maxFeatMode: i32): i32 {
  if (maxFeatMode == MAXFEAT_SQRT) {
    const v = i32(Math.floor(Math.sqrt(f64(nFeat))));
    return v < 1 ? 1 : v;
  }
  if (maxFeatMode == MAXFEAT_LOG2) {
    if (nFeat <= 1) return 1;
    let v = 0;
    let x = nFeat;
    while (x > 1) {
      x >>= 1;
      v++;
    }
    return v < 1 ? 1 : v;
  }
  if (maxFeatMode <= 0 || maxFeatMode > nFeat) return nFeat;
  return maxFeatMode;
}

/** Sample weight at row; sampleWeights==0 → unit weight. */
function sampleW(sampleWeights: usize, row: i32): f64 {
  return sampleWeights == 0 ? 1.0 : f64Load(sampleWeights, row);
}

/** Σ w over indices[0..nIdx). */
function weightSum(sampleWeights: usize, indices: usize, nIdx: i32): f64 {
  if (sampleWeights == 0) return f64(nIdx);
  let W: f64 = 0;
  for (let i = 0; i < nIdx; i++) W += f64Load(sampleWeights, i32Load(indices, i));
  return W;
}

/**
 * Weighted MSE (sklearn MSECriterion): sq_sum/W − (sum/W)².
 * counts unused; sampleWeights==0 → unit.
 */
function mseImpurity(
  y: usize,
  indices: usize,
  nIdx: i32,
  sampleWeights: usize,
): f64 {
  if (nIdx <= 0) return 0;
  let W: f64 = 0;
  let s: f64 = 0;
  let sq: f64 = 0;
  for (let i = 0; i < nIdx; i++) {
    const row = i32Load(indices, i);
    const w = sampleW(sampleWeights, row);
    const yi = f64Load(y, row);
    W += w;
    s += w * yi;
    sq += w * yi * yi;
  }
  if (!(W > 0)) return 0;
  const mean = s / W;
  return sq / W - mean * mean;
}

/**
 * Weighted Gini (sklearn Gini): 1 − Σ W_k² / W².
 * wCounts: f64[nClasses] scratch.
 */
function giniImpurity(
  y: usize,
  indices: usize,
  nIdx: i32,
  nClasses: i32,
  wCounts: usize,
  sampleWeights: usize,
): f64 {
  for (let c = 0; c < nClasses; c++) f64Store(wCounts, c, 0);
  let W: f64 = 0;
  for (let i = 0; i < nIdx; i++) {
    const row = i32Load(indices, i);
    const w = sampleW(sampleWeights, row);
    const lab = i32(f64Load(y, row));
    f64Store(wCounts, lab, f64Load(wCounts, lab) + w);
    W += w;
  }
  if (!(W > 0)) return 0;
  let g: f64 = 1;
  for (let c = 0; c < nClasses; c++) {
    const p = f64Load(wCounts, c) / W;
    g -= p * p;
  }
  return g;
}

/**
 * Weighted entropy; SpinoML uses log2 (existing unweighted path).
 * sklearn Entropy uses ln — scales impurities only; split argmax identical.
 */
function entropyImpurity(
  y: usize,
  indices: usize,
  nIdx: i32,
  nClasses: i32,
  wCounts: usize,
  sampleWeights: usize,
): f64 {
  for (let c = 0; c < nClasses; c++) f64Store(wCounts, c, 0);
  let W: f64 = 0;
  for (let i = 0; i < nIdx; i++) {
    const row = i32Load(indices, i);
    const w = sampleW(sampleWeights, row);
    const lab = i32(f64Load(y, row));
    f64Store(wCounts, lab, f64Load(wCounts, lab) + w);
    W += w;
  }
  if (!(W > 0)) return 0;
  let e: f64 = 0;
  for (let c = 0; c < nClasses; c++) {
    const wc = f64Load(wCounts, c);
    if (!(wc > 0)) continue;
    const p = wc / W;
    e -= p * Math.log(p) / Math.log(2.0);
  }
  return e;
}

/** Weighted mean leaf (sklearn RegressionCriterion.node_value). */
function leafValueReg(
  y: usize,
  indices: usize,
  nIdx: i32,
  sampleWeights: usize,
): f64 {
  let W: f64 = 0;
  let s: f64 = 0;
  for (let i = 0; i < nIdx; i++) {
    const row = i32Load(indices, i);
    const w = sampleW(sampleWeights, row);
    W += w;
    s += w * f64Load(y, row);
  }
  if (!(W > 0)) return 0;
  return s / W;
}

/** Copy y[indices] into buf[0..nIdx), insertion-sort ascending. */
function sortYIntoBuf(
  y: usize,
  indices: usize,
  nIdx: i32,
  buf: usize,
): void {
  for (let i = 0; i < nIdx; i++) {
    f64Store(buf, i, f64Load(y, i32Load(indices, i)));
  }
  for (let i = 1; i < nIdx; i++) {
    const key = f64Load(buf, i);
    let j = i - 1;
    while (j >= 0 && f64Load(buf, j) > key) {
      f64Store(buf, j + 1, f64Load(buf, j));
      j--;
    }
    f64Store(buf, j + 1, key);
  }
}

/** np.median on sorted buf[0..nIdx). */
function medianSorted(buf: usize, nIdx: i32): f64 {
  if (nIdx <= 0) return 0;
  const mid = nIdx >> 1;
  if ((nIdx & 1) != 0) return f64Load(buf, mid);
  return 0.5 * (f64Load(buf, mid - 1) + f64Load(buf, mid));
}

/**
 * MAE impurity = mean(|y − median|). Uses rightIdx as y-sort scratch (f64 view).
 * rightIdx is sized (n+4)*4 bytes ≥ n*8 when n≥4; host allocates (n+4)*4 which
 * may be tight — we use leftIdx+rightIdx: caller passes yScratch as f64 buffer of n.
 */
function maeImpurity(
  y: usize,
  indices: usize,
  nIdx: i32,
  yScratch: usize,
): f64 {
  if (nIdx <= 0) return 0;
  sortYIntoBuf(y, indices, nIdx, yScratch);
  const med = medianSorted(yScratch, nIdx);
  let s: f64 = 0;
  for (let i = 0; i < nIdx; i++) {
    const d = f64Load(y, i32Load(indices, i)) - med;
    s += d < 0 ? -d : d;
  }
  return s / f64(nIdx);
}

function leafValueMae(
  y: usize,
  indices: usize,
  nIdx: i32,
  yScratch: usize,
): f64 {
  if (nIdx <= 0) return 0;
  sortYIntoBuf(y, indices, nIdx, yScratch);
  return medianSorted(yScratch, nIdx);
}

function isRegressionCriterion(criterion: i32): bool {
  return (
    criterion == CRIT_MSE ||
    criterion == CRIT_MAE ||
    criterion == CRIT_POISSON
  );
}

/**
 * sklearn Poisson node impurity (factor 2 skipped):
 * (1/n) Σ y_i·log(y_i / ȳ) for y_i > 0; ȳ = mean(y). Requires ȳ > 0.
 */
function poissonImpurity(y: usize, indices: usize, nIdx: i32): f64 {
  if (nIdx <= 0) return 0;
  let s: f64 = 0;
  for (let i = 0; i < nIdx; i++) {
    const yi = f64Load(y, i32Load(indices, i));
    if (yi < 0) return Infinity; // invalid — reject split upstream
    s += yi;
  }
  const mean = s / f64(nIdx);
  if (!(mean > 0)) return Infinity;
  let loss: f64 = 0;
  for (let i = 0; i < nIdx; i++) {
    const yi = f64Load(y, i32Load(indices, i));
    if (yi > 0) loss += yi * Math.log(yi / mean);
  }
  return loss / f64(nIdx);
}

function leafValueClf(
  y: usize,
  indices: usize,
  nIdx: i32,
  nClasses: i32,
  wCounts: usize,
  outProbs: usize,
  sampleWeights: usize,
): f64 {
  for (let c = 0; c < nClasses; c++) f64Store(wCounts, c, 0);
  let W: f64 = 0;
  for (let i = 0; i < nIdx; i++) {
    const row = i32Load(indices, i);
    const w = sampleW(sampleWeights, row);
    const lab = i32(f64Load(y, row));
    f64Store(wCounts, lab, f64Load(wCounts, lab) + w);
    W += w;
  }
  if (!(W > 0)) W = 1.0;
  let best = 0;
  let bestC = f64Load(wCounts, 0);
  for (let c = 0; c < nClasses; c++) {
    const wc = f64Load(wCounts, c);
    if (outProbs != 0) f64Store(outProbs, c, wc / W);
    if (wc > bestC) {
      bestC = wc;
      best = c;
    }
  }
  return f64(best);
}

function impurityOf(
  criterion: i32,
  y: usize,
  indices: usize,
  nIdx: i32,
  nClasses: i32,
  wCounts: usize,
  yScratch: usize,
  sampleWeights: usize,
): f64 {
  if (criterion == CRIT_MSE) return mseImpurity(y, indices, nIdx, sampleWeights);
  if (criterion == CRIT_MAE) return maeImpurity(y, indices, nIdx, yScratch);
  if (criterion == CRIT_POISSON) return poissonImpurity(y, indices, nIdx);
  if (criterion == CRIT_ENTROPY) {
    return entropyImpurity(y, indices, nIdx, nClasses, wCounts, sampleWeights);
  }
  return giniImpurity(y, indices, nIdx, nClasses, wCounts, sampleWeights);
}

/** Insertion sort indices by X[:, feat]. */
function sortIndicesByFeat(
  X: usize,
  nFeat: i32,
  feat: i32,
  indices: usize,
  nIdx: i32,
  tmp: usize,
): void {
  // Stable sort of row indices by X[:, feat]. Insertion sort for small nodes; a stable bottom-up
  // merge sort (same permutation) above, so a fully grown tree costs O(n log² n) instead of O(n²).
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

/**
 * Find best split; writes feat, thr, pos (left count) into outBest (3 i32 + 1 f64 layout via pointers).
 * Returns impurity decrease (or −1 if none).
 */
/** Total sample weight at the root of the tree being built (N in N_t/N). */
let gRootWeight: f64 = 1.0;

// ── Options set by the host for the next fit (engines plan 6.3) ──────────
/** Per-node weighted size output (maxNodes f64), 0 = off. */
let gNodeW: usize = 0;
/** min_weight_fraction_leaf (fraction of the root weight) and its absolute value. */
let gMinWLeafFrac: f64 = 0;
let gMinWLeaf: f64 = 0;
/** max_leaf_nodes: > 0 switches to best-first growth. */
let gMaxLeafNodes: i32 = 0;
/** Forest bootstrap size (max_samples), 0 = n. */
let gMaxSamples: i32 = 0;
/** balanced_subsample: per-tree weights scratch (n f64), 0 = off. */
let gTreeW: usize = 0;

/**
 * A strictly better split, as scikit-learn's first-maximum scan: gains within 1e-12 (relative) of the best
 * so far are ties and keep the earlier split. The gain is computed from mean child impurities, so two
 * partitions with exactly equal gains (frequent with counts, medians or symmetric data) can differ by a
 * rounding error and otherwise let the later one win.
 */
/**
 * A decrease within rounding of zero (|dec| ≤ 1e-12 of the parent impurity) is zero: a split whose exact gain
 * is 0 (frequent with medians: Σ|y − median| is a top-half minus bottom-half sum, so different partitions
 * share it exactly) must not be refused because rounding made it −1e-16 (scikit-learn's exact-arithmetic
 * rule: leaf only if improvement + EPSILON < min_impurity_decrease).
 */
function zeroIfRounding(dec: f64, parentImp: f64): f64 {
  return abs(dec) <= 1e-12 * abs(parentImp) ? 0.0 : dec;
}

function betterSplit(dec: f64, best: f64): bool {
  return dec > best + 1e-12 * max(abs(best), 1e-300);
}

export function cartSetOptions(nodeW: usize, minWeightFractionLeaf: f64, maxLeafNodes: i32, maxSamples: i32, balancedSubsampleScratch: usize): i32 {
  if (!(minWeightFractionLeaf >= 0) || minWeightFractionLeaf > 0.5) return ERR_DOMAIN;
  if (maxLeafNodes != 0 && maxLeafNodes < 2) return ERR_DOMAIN;
  if (maxSamples < 0) return ERR_DOMAIN;
  gNodeW = nodeW;
  gMinWLeafFrac = minWeightFractionLeaf;
  gMaxLeafNodes = maxLeafNodes;
  gMaxSamples = maxSamples;
  gTreeW = balancedSubsampleScratch;
  return OK;
}

/**
 * scikit-learn min_impurity_decrease test value:
 * N_t/N · (impurity − N_t_L/N_t · left − N_t_R/N_t · right), plus the
 * EPSILON slack of _tree.pyx (`improvement + EPSILON < min_impurity_decrease`).
 */
function weightedDecrease(Wnode: f64, dec: f64): f64 {
  return (gRootWeight > 0 ? Wnode / gRootWeight : 1.0) * dec + 2.220446049250313e-16;
}

function findBestSplit(
  X: usize,
  y: usize,
  nFeat: i32,
  indices: usize,
  nIdx: i32,
  criterion: i32,
  nClasses: i32,
  minSamplesLeaf: i32,
  minImpurityDecrease: f64,
  maxFeatMode: i32,
  featScratch: usize,
  wCounts: usize,
  leftIdx: usize,
  rightIdx: usize,
  yScratch: usize,
  sampleWeights: usize,
  outFeat: usize,
  outThr: usize,
  outPos: usize,
): f64 {
  const parentImp = impurityOf(
    criterion,
    y,
    indices,
    nIdx,
    nClasses,
    wCounts,
    yScratch,
    sampleWeights,
  );
  const Wnode = weightSum(sampleWeights, indices, nIdx);
  const kFeat = resolveMaxFeatures(nFeat, maxFeatMode);

  // Build feature candidate list
  for (let f = 0; f < nFeat; f++) i32Store(featScratch, f, f);
  // Partial shuffle first kFeat when subsampling
  if (kFeat < nFeat) {
    for (let i = 0; i < kFeat; i++) {
      const j = i + i32(prngNextBounded(u64(nFeat - i)));
      const tmp = i32Load(featScratch, i);
      i32Store(featScratch, i, i32Load(featScratch, j));
      i32Store(featScratch, j, tmp);
    }
  }

  let bestDec: f64 = -1;
  let bestFeat: i32 = -1;
  let bestThr: f64 = 0;
  let bestPos: i32 = 0;

  // O(n) scan per feature for squared error, Gini and entropy (absolute error and Poisson keep
  // the direct recomputation). Node totals: wCounts holds the class weights (clf), yScratch the
  // running left class weights.
  const reg = criterion == CRIT_MSE;
  const fast = reg || criterion == CRIT_GINI || criterion == CRIT_ENTROPY;
  let totW: f64 = 0;
  let totS: f64 = 0;
  let totQ: f64 = 0;
  if (fast) {
    if (!reg) for (let c = 0; c < nClasses; c++) f64Store(wCounts, c, 0);
    for (let i = 0; i < nIdx; i++) {
      const row = i32Load(indices, i);
      const w = sampleW(sampleWeights, row);
      const yi = f64Load(y, row);
      totW += w;
      if (reg) {
        totS += w * yi;
        totQ += w * yi * yi;
      } else {
        const lab = i32(yi);
        f64Store(wCounts, lab, f64Load(wCounts, lab) + w);
      }
    }
  }

  for (let fi = 0; fi < kFeat; fi++) {
    const feat = i32Load(featScratch, fi);
    // Copy indices to work buffer (reuse leftIdx as sort buf)
    for (let i = 0; i < nIdx; i++) i32Store(leftIdx, i, i32Load(indices, i));
    sortIndicesByFeat(X, nFeat, feat, leftIdx, nIdx, rightIdx); // rightIdx is free until the split scan

    if (fast) {
      // Running sums (sklearn's Criterion.update): left grows with each position, right = total − left.
      let wl: f64 = 0;
      let sl: f64 = 0;
      let ql: f64 = 0;
      if (!reg) for (let c = 0; c < nClasses; c++) f64Store(yScratch, c, 0);
      for (let pos = 1; pos <= nIdx - minSamplesLeaf; pos++) {
        const rowA = i32Load(leftIdx, pos - 1);
        const wa = sampleW(sampleWeights, rowA);
        const ya = f64Load(y, rowA);
        wl += wa;
        if (reg) {
          sl += wa * ya;
          ql += wa * ya * ya;
        } else {
          const lab = i32(ya);
          f64Store(yScratch, lab, f64Load(yScratch, lab) + wa);
        }
        if (pos < minSamplesLeaf) continue;
        const va = f64Load(X, rowA * nFeat + feat);
        const vb = f64Load(X, i32Load(leftIdx, pos) * nFeat + feat);
        if (va == vb) continue;
        const wr = totW - wl;
        let impL: f64 = 0;
        let impR: f64 = 0;
        if (reg) {
          if (wl > 0) {
            const m = sl / wl;
            impL = ql / wl - m * m;
          }
          if (wr > 0) {
            const m = (totS - sl) / wr;
            impR = (totQ - ql) / wr - m * m;
          }
        } else if (criterion == CRIT_ENTROPY) {
          for (let c = 0; c < nClasses; c++) {
            const cl = f64Load(yScratch, c);
            const cr = f64Load(wCounts, c) - cl;
            if (wl > 0 && cl > 0) {
              const p = cl / wl;
              impL -= p * Math.log(p) / Math.log(2.0);
            }
            if (wr > 0 && cr > 0) {
              const p = cr / wr;
              impR -= p * Math.log(p) / Math.log(2.0);
            }
          }
        } else {
          impL = wl > 0 ? 1 : 0;
          impR = wr > 0 ? 1 : 0;
          for (let c = 0; c < nClasses; c++) {
            const cl = f64Load(yScratch, c);
            const cr = f64Load(wCounts, c) - cl;
            if (wl > 0) impL -= (cl / wl) * (cl / wl);
            if (wr > 0) impR -= (cr / wr) * (cr / wr);
          }
        }
        const WL = wl;
        const WR = Wnode - WL;
        if (!(Wnode > 0)) continue;
        if (WL < gMinWLeaf || WR < gMinWLeaf) continue;
        const dec = zeroIfRounding(parentImp - (WL / Wnode) * impL - (WR / Wnode) * impR, parentImp);
        if (weightedDecrease(Wnode, dec) < minImpurityDecrease) continue;
        if (betterSplit(dec, bestDec)) {
          bestDec = dec;
          bestFeat = feat;
          bestThr = 0.5 * (va + vb);
          bestPos = pos;
        }
      }
      continue;
    }

    for (let pos = minSamplesLeaf; pos <= nIdx - minSamplesLeaf; pos++) {
      const a = i32Load(leftIdx, pos - 1);
      const b = i32Load(leftIdx, pos);
      const va = f64Load(X, a * nFeat + feat);
      const vb = f64Load(X, b * nFeat + feat);
      if (va == vb) continue;

      for (let i = 0; i < pos; i++) i32Store(rightIdx, i, i32Load(leftIdx, i));
      const rightPtr = leftIdx + usize(pos) * 4;
      const impL = impurityOf(
        criterion,
        y,
        rightIdx,
        pos,
        nClasses,
        wCounts,
        yScratch,
        sampleWeights,
      );
      const impR = impurityOf(
        criterion,
        y,
        rightPtr,
        nIdx - pos,
        nClasses,
        wCounts,
        yScratch,
        sampleWeights,
      );
      const WL = weightSum(sampleWeights, rightIdx, pos);
      const WR = Wnode - WL;
      if (!(Wnode > 0)) continue;
      if (WL < gMinWLeaf || WR < gMinWLeaf) continue;
      const dec = zeroIfRounding(parentImp - (WL / Wnode) * impL - (WR / Wnode) * impR, parentImp);
      if (weightedDecrease(Wnode, dec) < minImpurityDecrease) continue;
      if (betterSplit(dec, bestDec)) {
        bestDec = dec;
        bestFeat = feat;
        bestThr = 0.5 * (va + vb);
        bestPos = pos;
      }
    }
  }

  if (bestFeat < 0) return -1;
  i32Store(outFeat, 0, bestFeat);
  f64Store(outThr, 0, bestThr);
  i32Store(outPos, 0, bestPos);
  return bestDec;
}

/**
 * sklearn RandomSplitter (numeric): draw up to max_features, random thr ∼ U[min,max].
 * Uses SpinoML model PRNG (not sklearn rand_r — sequence identity deferred).
 */
function findRandomSplit(
  X: usize,
  y: usize,
  nFeat: i32,
  indices: usize,
  nIdx: i32,
  criterion: i32,
  nClasses: i32,
  minSamplesLeaf: i32,
  minImpurityDecrease: f64,
  maxFeatMode: i32,
  featScratch: usize,
  wCounts: usize,
  leftIdx: usize,
  rightIdx: usize,
  yScratch: usize,
  sampleWeights: usize,
  outFeat: usize,
  outThr: usize,
): f64 {
  const parentImp = impurityOf(
    criterion,
    y,
    indices,
    nIdx,
    nClasses,
    wCounts,
    yScratch,
    sampleWeights,
  );
  const Wnode = weightSum(sampleWeights, indices, nIdx);
  const kFeat = resolveMaxFeatures(nFeat, maxFeatMode);

  for (let f = 0; f < nFeat; f++) i32Store(featScratch, f, f);
  // Draw without replacement into first kFeat (same Fisher–Yates as best)
  if (kFeat < nFeat) {
    for (let i = 0; i < kFeat; i++) {
      const j = i + i32(prngNextBounded(u64(nFeat - i)));
      const tmp = i32Load(featScratch, i);
      i32Store(featScratch, i, i32Load(featScratch, j));
      i32Store(featScratch, j, tmp);
    }
  }

  let bestDec: f64 = -1;
  let bestFeat: i32 = -1;
  let bestThr: f64 = 0;

  for (let fi = 0; fi < kFeat; fi++) {
    const feat = i32Load(featScratch, fi);
    let vmin = Infinity;
    let vmax = -Infinity;
    for (let i = 0; i < nIdx; i++) {
      const v = f64Load(X, i32Load(indices, i) * nFeat + feat);
      if (v < vmin) vmin = v;
      if (v > vmax) vmax = v;
    }
    if (vmax <= vmin + FEATURE_THRESHOLD) continue;

    let thr = vmin + prngNextF64() * (vmax - vmin);
    if (thr == vmax) thr = vmin;

    // Partition into leftIdx / rightIdx by threshold
    let nLeft = 0;
    let nRight = 0;
    for (let i = 0; i < nIdx; i++) {
      const row = i32Load(indices, i);
      if (f64Load(X, row * nFeat + feat) <= thr) {
        i32Store(leftIdx, nLeft++, row);
      } else {
        i32Store(rightIdx, nRight++, row);
      }
    }
    if (nLeft < minSamplesLeaf || nRight < minSamplesLeaf) continue;

    const impL = impurityOf(
      criterion,
      y,
      leftIdx,
      nLeft,
      nClasses,
      wCounts,
      yScratch,
      sampleWeights,
    );
    const impR = impurityOf(
      criterion,
      y,
      rightIdx,
      nRight,
      nClasses,
      wCounts,
      yScratch,
      sampleWeights,
    );
    const WL = weightSum(sampleWeights, leftIdx, nLeft);
    const WR = weightSum(sampleWeights, rightIdx, nRight);
    if (!(Wnode > 0)) continue;
    if (WL < gMinWLeaf || WR < gMinWLeaf) continue;
    const dec = zeroIfRounding(parentImp - (WL / Wnode) * impL - (WR / Wnode) * impR, parentImp);
    if (weightedDecrease(Wnode, dec) < minImpurityDecrease) continue;
    if (betterSplit(dec, bestDec)) {
      bestDec = dec;
      bestFeat = feat;
      bestThr = thr;
    }
  }

  if (bestFeat < 0) return -1;
  i32Store(outFeat, 0, bestFeat);
  f64Store(outThr, 0, bestThr);
  return bestDec;
}

function partitionByThr(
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
    if (f64Load(X, row * nFeat + feat) <= thr) {
      L++;
    } else {
      const rowR = i32Load(indices, R);
      i32Store(indices, L, rowR);
      i32Store(indices, R, row);
      R--;
    }
  }
  return L;
}

function buildCart(
  X: usize,
  y: usize,
  nFeat: i32,
  indices: usize,
  nIdx: i32,
  depth: i32,
  maxDepth: i32,
  minSamplesSplit: i32,
  minSamplesLeaf: i32,
  minImpurityDecrease: f64,
  criterion: i32,
  nClasses: i32,
  maxFeatMode: i32,
  splitter: i32,
  nodes: usize,
  nodeCursor: i32,
  maxNodes: i32,
  classProbs: usize,
  impurities: usize,
  featScratch: usize,
  wCounts: usize,
  leftIdx: usize,
  rightIdx: usize,
  yScratch: usize,
  sampleWeights: usize,
  outRoot: usize,
): i32 {
  if (nodeCursor >= maxNodes) return -1;
  const my = nodeCursor;
  nodeCursor++;
  if (depth == 0) {
    gRootWeight = weightSum(sampleWeights, indices, nIdx);
    gMinWLeaf = gMinWLeafFrac * gRootWeight;
  }
  const Wmy = gNodeW != 0 || gMinWLeaf > 0 ? weightSum(sampleWeights, indices, nIdx) : 0;
  if (gNodeW != 0) f64Store(gNodeW, my, Wmy);

  const isClf = !isRegressionCriterion(criterion);
  const probsPtr =
    classProbs != 0 ? classProbs + usize(my * nClasses) * 8 : 0;

  const nodeImp = impurityOf(
    criterion,
    y,
    indices,
    nIdx,
    nClasses,
    wCounts,
    yScratch,
    sampleWeights,
  );
  if (impurities != 0) f64Store(impurities, my, nodeImp);

  let value: f64;
  if (isClf) {
    value = leafValueClf(
      y,
      indices,
      nIdx,
      nClasses,
      wCounts,
      probsPtr,
      sampleWeights,
    );
  } else if (criterion == CRIT_MAE) {
    value = leafValueMae(y, indices, nIdx, yScratch);
  } else {
    value = leafValueReg(y, indices, nIdx, sampleWeights);
  }

  const pure = nodeImp <= 0;
  const depthStop = maxDepth >= 0 && depth >= maxDepth;
  const splitStop = nIdx < minSamplesSplit || (gMinWLeaf > 0 && Wmy < 2.0 * gMinWLeaf);

  if (pure || depthStop || splitStop) {
    writeCartNode(nodes, my, -1, -1, -1, nIdx, 0, value);
    i32Store(outRoot, 0, my);
    return nodeCursor;
  }

  // featScratch layout: nFeat i32 features, then thr f64, pos i32, featOut i32
  const thrPtr = featScratch + usize(nFeat) * 4;
  const posPtr = thrPtr + 8;
  const featOut = posPtr + 4;

  let dec: f64;
  if (splitter == SPLITTER_RANDOM) {
    dec = findRandomSplit(
      X,
      y,
      nFeat,
      indices,
      nIdx,
      criterion,
      nClasses,
      minSamplesLeaf,
      minImpurityDecrease,
      maxFeatMode,
      featScratch,
      wCounts,
      leftIdx,
      rightIdx,
      yScratch,
      sampleWeights,
      featOut,
      thrPtr,
    );
  } else {
    dec = findBestSplit(
      X,
      y,
      nFeat,
      indices,
      nIdx,
      criterion,
      nClasses,
      minSamplesLeaf,
      minImpurityDecrease,
      maxFeatMode,
      featScratch,
      wCounts,
      leftIdx,
      rightIdx,
      yScratch,
      sampleWeights,
      featOut,
      thrPtr,
      posPtr,
    );
  }

  if (dec < 0) {
    writeCartNode(nodes, my, -1, -1, -1, nIdx, 0, value);
    i32Store(outRoot, 0, my);
    return nodeCursor;
  }

  const feat = i32Load(featOut, 0);
  const thr = f64Load(thrPtr, 0);
  const nLeft = partitionByThr(X, nFeat, feat, thr, indices, nIdx);
  if (nLeft < minSamplesLeaf || nIdx - nLeft < minSamplesLeaf) {
    writeCartNode(nodes, my, -1, -1, -1, nIdx, 0, value);
    i32Store(outRoot, 0, my);
    return nodeCursor;
  }

  writeCartNode(nodes, my, feat, -1, -1, nIdx, thr, value);

  nodeCursor = buildCart(
    X,
    y,
    nFeat,
    indices,
    nLeft,
    depth + 1,
    maxDepth,
    minSamplesSplit,
    minSamplesLeaf,
    minImpurityDecrease,
    criterion,
    nClasses,
    maxFeatMode,
    splitter,
    nodes,
    nodeCursor,
    maxNodes,
    classProbs,
    impurities,
    featScratch,
    wCounts,
    leftIdx,
    rightIdx,
    yScratch,
    sampleWeights,
    outRoot,
  );
  if (nodeCursor < 0) return -1;
  const leftChild = i32Load(outRoot, 0);

  const rightStart = indices + usize(nLeft) * 4;
  nodeCursor = buildCart(
    X,
    y,
    nFeat,
    rightStart,
    nIdx - nLeft,
    depth + 1,
    maxDepth,
    minSamplesSplit,
    minSamplesLeaf,
    minImpurityDecrease,
    criterion,
    nClasses,
    maxFeatMode,
    splitter,
    nodes,
    nodeCursor,
    maxNodes,
    classProbs,
    impurities,
    featScratch,
    wCounts,
    leftIdx,
    rightIdx,
    yScratch,
    sampleWeights,
    outRoot,
  );
  if (nodeCursor < 0) return -1;
  const rightChild = i32Load(outRoot, 0);

  writeCartNode(nodes, my, feat, leftChild, rightChild, nIdx, thr, value);
  i32Store(outRoot, 0, my);
  return nodeCursor;
}

// ── Best-first growth (sklearn BestFirstTreeBuilder, max_leaf_nodes) ──────

const BF_CAP: i32 = 32768;
const bfStart = new StaticArray<i32>(32768);
const bfN = new StaticArray<i32>(32768);
const bfDepth = new StaticArray<i32>(32768);
const bfNode = new StaticArray<i32>(32768);
const bfFeat = new StaticArray<i32>(32768);
const bfAlive = new StaticArray<i32>(32768);
const bfThr = new StaticArray<f64>(32768);
const bfImp = new StaticArray<f64>(32768);

/**
 * Writes node `my` as a leaf for indices[start, start+nIdx) and evaluates its
 * best split into frontier slot `slot` (bfImp < 0: cannot split). Priority =
 * weighted impurity improvement N_t/N·Δ (sklearn's heap key).
 */
function bfMakeNode(
  slot: i32,
  my: i32,
  X: usize,
  y: usize,
  nFeat: i32,
  indices: usize,
  start: i32,
  nIdx: i32,
  depth: i32,
  maxDepth: i32,
  minSamplesSplit: i32,
  minSamplesLeaf: i32,
  minImpurityDecrease: f64,
  criterion: i32,
  nClasses: i32,
  maxFeatMode: i32,
  splitter: i32,
  nodes: usize,
  classProbs: usize,
  impurities: usize,
  featScratch: usize,
  wCounts: usize,
  leftIdx: usize,
  rightIdx: usize,
  yScratch: usize,
  sampleWeights: usize,
): void {
  const idx = indices + usize(start) * 4;
  const W = weightSum(sampleWeights, idx, nIdx);
  if (gNodeW != 0) f64Store(gNodeW, my, W);
  const isClf = !isRegressionCriterion(criterion);
  const probsPtr = classProbs != 0 ? classProbs + usize(my * nClasses) * 8 : 0;
  const nodeImp = impurityOf(criterion, y, idx, nIdx, nClasses, wCounts, yScratch, sampleWeights);
  if (impurities != 0) f64Store(impurities, my, nodeImp);
  let value: f64;
  if (isClf) value = leafValueClf(y, idx, nIdx, nClasses, wCounts, probsPtr, sampleWeights);
  else if (criterion == CRIT_MAE) value = leafValueMae(y, idx, nIdx, yScratch);
  else value = leafValueReg(y, idx, nIdx, sampleWeights);
  writeCartNode(nodes, my, -1, -1, -1, nIdx, 0, value);
  unchecked(bfStart[slot] = start);
  unchecked(bfN[slot] = nIdx);
  unchecked(bfDepth[slot] = depth);
  unchecked(bfNode[slot] = my);
  unchecked(bfAlive[slot] = 1);
  unchecked(bfImp[slot] = -1);
  const stop = nodeImp <= 0 || (maxDepth >= 0 && depth >= maxDepth) || nIdx < minSamplesSplit || nIdx < 2 * minSamplesLeaf || (gMinWLeaf > 0 && W < 2.0 * gMinWLeaf);
  if (stop) return;
  const thrPtr = featScratch + usize(nFeat) * 4;
  const posPtr = thrPtr + 8;
  const featOut = posPtr + 4;
  const dec =
    splitter == SPLITTER_RANDOM
      ? findRandomSplit(X, y, nFeat, idx, nIdx, criterion, nClasses, minSamplesLeaf, minImpurityDecrease, maxFeatMode, featScratch, wCounts, leftIdx, rightIdx, yScratch, sampleWeights, featOut, thrPtr)
      : findBestSplit(X, y, nFeat, idx, nIdx, criterion, nClasses, minSamplesLeaf, minImpurityDecrease, maxFeatMode, featScratch, wCounts, leftIdx, rightIdx, yScratch, sampleWeights, featOut, thrPtr, posPtr);
  if (dec < 0) return;
  unchecked(bfFeat[slot] = i32Load(featOut, 0));
  unchecked(bfThr[slot] = f64Load(thrPtr, 0));
  unchecked(bfImp[slot] = (gRootWeight > 0 ? W / gRootWeight : 1.0) * dec);
}

function buildCartBestFirst(
  X: usize,
  y: usize,
  nFeat: i32,
  indices: usize,
  nIdx: i32,
  maxDepth: i32,
  minSamplesSplit: i32,
  minSamplesLeaf: i32,
  minImpurityDecrease: f64,
  criterion: i32,
  nClasses: i32,
  maxFeatMode: i32,
  splitter: i32,
  nodes: usize,
  nodeCursor: i32,
  maxNodes: i32,
  classProbs: usize,
  impurities: usize,
  featScratch: usize,
  wCounts: usize,
  leftIdx: usize,
  rightIdx: usize,
  yScratch: usize,
  sampleWeights: usize,
  outRoot: usize,
): i32 {
  if (nodeCursor >= maxNodes) return -1;
  gRootWeight = weightSum(sampleWeights, indices, nIdx);
  gMinWLeaf = gMinWLeafFrac * gRootWeight;
  const root = nodeCursor++;
  let slots = 1;
  bfMakeNode(0, root, X, y, nFeat, indices, 0, nIdx, 0, maxDepth, minSamplesSplit, minSamplesLeaf, minImpurityDecrease, criterion, nClasses, maxFeatMode, splitter, nodes, classProbs, impurities, featScratch, wCounts, leftIdx, rightIdx, yScratch, sampleWeights);
  let leaves = 1;
  while (leaves < gMaxLeafNodes) {
    let best = -1;
    let bestImp: f64 = -1;
    for (let k = 0; k < slots; k++) {
      if (unchecked(bfAlive[k]) == 0) continue;
      const im = unchecked(bfImp[k]);
      if (im >= 0 && im > bestImp) {
        bestImp = im;
        best = k;
      }
    }
    if (best < 0) break;
    unchecked(bfAlive[best] = 0);
    const start = unchecked(bfStart[best]);
    const n = unchecked(bfN[best]);
    const feat = unchecked(bfFeat[best]);
    const thr = unchecked(bfThr[best]);
    const idx = indices + usize(start) * 4;
    const nLeft = partitionByThr(X, nFeat, feat, thr, idx, n);
    if (nLeft < minSamplesLeaf || n - nLeft < minSamplesLeaf) continue;
    if (slots + 2 > BF_CAP || nodeCursor + 2 > maxNodes) return -1;
    const my = unchecked(bfNode[best]);
    const lc = nodeCursor++;
    const rc = nodeCursor++;
    const d = unchecked(bfDepth[best]) + 1;
    bfMakeNode(slots, lc, X, y, nFeat, indices, start, nLeft, d, maxDepth, minSamplesSplit, minSamplesLeaf, minImpurityDecrease, criterion, nClasses, maxFeatMode, splitter, nodes, classProbs, impurities, featScratch, wCounts, leftIdx, rightIdx, yScratch, sampleWeights);
    bfMakeNode(slots + 1, rc, X, y, nFeat, indices, start + nLeft, n - nLeft, d, maxDepth, minSamplesSplit, minSamplesLeaf, minImpurityDecrease, criterion, nClasses, maxFeatMode, splitter, nodes, classProbs, impurities, featScratch, wCounts, leftIdx, rightIdx, yScratch, sampleWeights);
    slots += 2;
    writeCartNode(nodes, my, feat, lc, rc, n, thr, nodeVal(nodes, my));
    leaves++;
  }
  i32Store(outRoot, 0, root);
  return nodeCursor;
}

function traverse(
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
    const thr = nodeThr(nodes, node);
    if (f64Load(X, row * nFeat + feat) <= thr) node = nodeLeft(nodes, node);
    else node = nodeRight(nodes, node);
  }
}

// CCP static scratch — raise with care (Wasm static memory). Was 4096; now 16384.
const CCP_MAX_NODES: i32 = 16384;
const ccpParent = new StaticArray<i32>(16384);
const ccpNLeaves = new StaticArray<i32>(16384);
const ccpCandidate = new StaticArray<i32>(16384);
const ccpLeafMask = new StaticArray<i32>(16384);
const ccpVisited = new StaticArray<i32>(16384);
const ccpRNode = new StaticArray<f64>(16384);
const ccpRBranch = new StaticArray<f64>(16384);
const ccpStack = new StaticArray<i32>(32768);

/**
 * sklearn cost-complexity prune in place (_AlphaPruner).
 * Prunes every subtree with effective_alpha ≤ ccpAlpha.
 * Only nodes reachable from `root` are considered (safe for packed forests).
 */
function applyCcpInPlace(
  nodes: usize,
  impurities: usize,
  nodeCount: i32,
  root: i32,
  ccpAlpha: f64,
): void {
  if (!(ccpAlpha >= 0) || nodeCount < 1 || nodeCount > CCP_MAX_NODES) return;
  if (root < 0 || root >= nodeCount) return;
  const totalW = f64(nodeN(nodes, root));
  if (!(totalW > 0)) return;

  for (let i = 0; i < nodeCount; i++) {
    unchecked(ccpParent[i] = -1);
    unchecked(ccpNLeaves[i] = 0);
    unchecked(ccpCandidate[i] = 0);
    unchecked(ccpLeafMask[i] = 0);
    unchecked(ccpVisited[i] = 0);
    unchecked(ccpRBranch[i] = 0);
    unchecked(ccpRNode[i] = 0);
  }

  let sp: i32 = 0;
  unchecked(ccpStack[sp++] = root);
  unchecked(ccpStack[sp++] = -1);
  while (sp > 0) {
    const par = unchecked(ccpStack[--sp]);
    const idx = unchecked(ccpStack[--sp]);
    if (idx < 0 || idx >= nodeCount) continue;
    unchecked(ccpVisited[idx] = 1);
    unchecked(ccpParent[idx] = par);
    unchecked(
      ccpRNode[idx] =
        (f64(nodeN(nodes, idx)) * f64Load(impurities, idx)) / totalW,
    );
    if (nodeFeat(nodes, idx) < 0) {
      unchecked(ccpLeafMask[idx] = 1);
    } else {
      unchecked(ccpStack[sp++] = nodeLeft(nodes, idx));
      unchecked(ccpStack[sp++] = idx);
      unchecked(ccpStack[sp++] = nodeRight(nodes, idx));
      unchecked(ccpStack[sp++] = idx);
    }
  }

  for (let leaf = 0; leaf < nodeCount; leaf++) {
    if (unchecked(ccpVisited[leaf]) == 0) continue;
    if (unchecked(ccpLeafMask[leaf]) == 0) continue;
    unchecked(ccpRBranch[leaf] = unchecked(ccpRNode[leaf]));
    let cur = leaf;
    const addR = unchecked(ccpRNode[leaf]);
    while (cur != root) {
      const p = unchecked(ccpParent[cur]);
      if (p < 0) break;
      unchecked(ccpRBranch[p] = unchecked(ccpRBranch[p]) + addR);
      unchecked(ccpNLeaves[p] = unchecked(ccpNLeaves[p]) + 1);
      cur = p;
    }
  }

  for (let i = 0; i < nodeCount; i++) {
    if (unchecked(ccpVisited[i]) == 0) continue;
    unchecked(ccpCandidate[i] = unchecked(ccpLeafMask[i]) == 0 ? 1 : 0);
  }

  while (unchecked(ccpCandidate[root]) != 0) {
    let effectiveAlpha = Infinity;
    let pruneIdx = -1;
    for (let i = 0; i < nodeCount; i++) {
      if (unchecked(ccpCandidate[i]) == 0) continue;
      const nl = unchecked(ccpNLeaves[i]);
      if (nl <= 1) continue;
      const alpha =
        (unchecked(ccpRNode[i]) - unchecked(ccpRBranch[i])) / f64(nl - 1);
      if (alpha < effectiveAlpha) {
        effectiveAlpha = alpha;
        pruneIdx = i;
      }
    }
    if (pruneIdx < 0) break;
    if (ccpAlpha < effectiveAlpha) break;

    const leftC = nodeLeft(nodes, pruneIdx);
    const rightC = nodeRight(nodes, pruneIdx);
    const nPrunedLeaves = unchecked(ccpNLeaves[pruneIdx]) - 1;
    const rDiff =
      unchecked(ccpRNode[pruneIdx]) - unchecked(ccpRBranch[pruneIdx]);

    unchecked(ccpLeafMask[pruneIdx] = 1);
    unchecked(ccpCandidate[pruneIdx] = 0);
    writeCartNode(
      nodes,
      pruneIdx,
      -1,
      -1,
      -1,
      nodeN(nodes, pruneIdx),
      0,
      nodeVal(nodes, pruneIdx),
    );
    unchecked(ccpNLeaves[pruneIdx] = 0);
    unchecked(ccpRBranch[pruneIdx] = unchecked(ccpRNode[pruneIdx]));

    // Descendants of pruneIdx are no longer candidates
    sp = 0;
    unchecked(ccpStack[sp++] = leftC);
    unchecked(ccpStack[sp++] = rightC);
    while (sp > 0) {
      const d = unchecked(ccpStack[--sp]);
      if (d < 0 || d >= nodeCount) continue;
      unchecked(ccpCandidate[d] = 0);
      unchecked(ccpLeafMask[d] = 0);
      if (nodeFeat(nodes, d) >= 0) {
        unchecked(ccpStack[sp++] = nodeLeft(nodes, d));
        unchecked(ccpStack[sp++] = nodeRight(nodes, d));
      }
    }

    let nodeIdx = unchecked(ccpParent[pruneIdx]);
    while (nodeIdx >= 0) {
      unchecked(ccpNLeaves[nodeIdx] = unchecked(ccpNLeaves[nodeIdx]) - nPrunedLeaves);
      unchecked(ccpRBranch[nodeIdx] = unchecked(ccpRBranch[nodeIdx]) + rDiff);
      nodeIdx = unchecked(ccpParent[nodeIdx]);
    }
  }
}

/**
 * Fit one CART tree.
 * impurities: maxNodes f64 (node impurity for CCP); may be 0 to skip.
 * yScratch: n f64 work buffer for MAE median sorts.
 * sampleWeights: n f64 (0 = unit weights). Weighted MAE/Poisson/CCP refused.
 * wCounts: nClasses f64 scratch (class weight sums).
 */
export function cartFit(
  X: usize,
  y: usize,
  n: i32,
  nFeat: i32,
  criterion: i32,
  nClasses: i32,
  maxDepth: i32,
  minSamplesSplit: i32,
  minSamplesLeaf: i32,
  minImpurityDecrease: f64,
  maxFeatMode: i32,
  bootstrap: i32,
  splitter: i32,
  ccpAlpha: f64,
  sampleIdx: usize,
  nodes: usize,
  maxNodes: i32,
  classProbs: usize,
  impurities: usize,
  featScratch: usize,
  wCounts: usize,
  leftIdx: usize,
  rightIdx: usize,
  yScratch: usize,
  sampleWeights: usize,
  outRoot: usize,
  outNodeCount: usize,
): i32 {
  if (n < 1 || nFeat < 1) return ERR_SHAPE;
  if (criterion < 0 || criterion > CRIT_POISSON) return ERR_DOMAIN;
  if (!isRegressionCriterion(criterion) && nClasses < 2) return ERR_DOMAIN;
  if (minSamplesSplit < 2 || minSamplesLeaf < 1) return ERR_DOMAIN;
  if (splitter != SPLITTER_BEST && splitter != SPLITTER_RANDOM) return ERR_DOMAIN;
  // Weighted MAE / Poisson / CCP not proven — refuse rather than approximate.
  if (sampleWeights != 0) {
    if (criterion == CRIT_MAE || criterion == CRIT_POISSON) return ERR_DOMAIN;
    if (ccpAlpha > 0) return ERR_DOMAIN;
  }

  prngSelectStream(STREAM_MODEL);

  if (bootstrap != 0) {
    for (let i = 0; i < n; i++) {
      i32Store(sampleIdx, i, i32(prngNextBounded(u64(n))));
    }
  } else {
    for (let i = 0; i < n; i++) i32Store(sampleIdx, i, i);
  }

  if (classProbs != 0) {
    const total = maxNodes * nClasses;
    for (let i = 0; i < total; i++) f64Store(classProbs, i, 0);
  }

  const next = gMaxLeafNodes > 0
    ? buildCartBestFirst(X, y, nFeat, sampleIdx, n, maxDepth, minSamplesSplit, minSamplesLeaf, minImpurityDecrease, criterion, nClasses, maxFeatMode, splitter, nodes, 0, maxNodes, classProbs, impurities, featScratch, wCounts, leftIdx, rightIdx, yScratch, sampleWeights, outRoot)
    : buildCart(
    X,
    y,
    nFeat,
    sampleIdx,
    n,
    0,
    maxDepth,
    minSamplesSplit,
    minSamplesLeaf,
    minImpurityDecrease,
    criterion,
    nClasses,
    maxFeatMode,
    splitter,
    nodes,
    0,
    maxNodes,
    classProbs,
    impurities,
    featScratch,
    wCounts,
    leftIdx,
    rightIdx,
    yScratch,
    sampleWeights,
    outRoot,
  );
  if (next < 0) return ERR_DOMAIN;
  i32Store(outNodeCount, 0, next);

  if (ccpAlpha > 0 && impurities != 0) {
    applyCcpInPlace(nodes, impurities, next, i32Load(outRoot, 0), ccpAlpha);
  }
  return OK;
}

export function cartPredict(
  X: usize,
  m: i32,
  nFeat: i32,
  nodes: usize,
  root: i32,
  outPred: usize,
): i32 {
  if (m < 0 || nFeat < 1) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    const leaf = traverse(nodes, root, X, i, nFeat);
    f64Store(outPred, i, nodeVal(nodes, leaf));
  }
  return OK;
}

/**
 * Fit Random Forest.
 * oobFlag≠0 with bootstrap: writes oobPred[n] and outOobScore[0] (R² or accuracy).
 * oobSeen: n i32 scratch; oobCount: n i32; oobSum: n f64 (reg) or n*nClasses (clf).
 */
const bsCount = new StaticArray<f64>(4096);

// Chunked forest fit (progress / cancel between chunks): trees [gFcStart, gFcEnd) appended at
// node cursor gFcCursor; OOB sums initialised on the first chunk, the score on the last.
let gFcStart: i32 = 0;
let gFcEnd: i32 = 0;
let gFcCursor: i32 = 0;

/** Next forestFit builds trees [start, end) from node cursor `cursor`; end = 0 resets (all trees). */
export function forestSetChunk(start: i32, end: i32, cursor: i32): i32 {
  if (start < 0 || end < 0 || (end > 0 && end <= start) || cursor < 0) return ERR_DOMAIN;
  gFcStart = start;
  gFcEnd = end;
  gFcCursor = cursor;
  return OK;
}

export function forestFit(
  X: usize,
  y: usize,
  n: i32,
  nFeat: i32,
  nEstimators: i32,
  criterion: i32,
  nClasses: i32,
  maxDepth: i32,
  minSamplesSplit: i32,
  minSamplesLeaf: i32,
  minImpurityDecrease: f64,
  maxFeatMode: i32,
  bootstrap: i32,
  splitter: i32,
  ccpAlpha: f64,
  oobFlag: i32,
  sampleIdx: usize,
  nodes: usize,
  maxNodes: i32,
  classProbs: usize,
  impurities: usize,
  featScratch: usize,
  wCounts: usize,
  leftIdx: usize,
  rightIdx: usize,
  yScratch: usize,
  sampleWeights: usize,
  treeRoots: usize,
  tmpRoot: usize,
  oobSeen: usize,
  oobCount: usize,
  oobSum: usize,
  oobPred: usize,
  outOobScore: usize,
  outNodeCount: usize,
): i32 {
  if (nEstimators < 1) return ERR_DOMAIN;
  if (criterion < 0 || criterion > CRIT_POISSON) return ERR_DOMAIN;
  if (splitter != SPLITTER_BEST && splitter != SPLITTER_RANDOM) return ERR_DOMAIN;
  if (oobFlag != 0 && bootstrap == 0) return ERR_DOMAIN;
  if (gTreeW != 0 && nClasses > 4096) return ERR_DOMAIN;
  if (sampleWeights != 0) {
    if (criterion == CRIT_MAE || criterion == CRIT_POISSON) return ERR_DOMAIN;
    if (ccpAlpha > 0) return ERR_DOMAIN;
  }

  const isClf = !isRegressionCriterion(criterion);
  const tStart = gFcEnd > 0 ? gFcStart : 0;
  if (tStart == 0) prngSelectStream(STREAM_MODEL);
  else prngUseStream(STREAM_MODEL); // next chunk: continue the stream
  const tEnd = gFcEnd > 0 ? (gFcEnd < nEstimators ? gFcEnd : nEstimators) : nEstimators;
  if (tStart >= tEnd) return ERR_DOMAIN;

  if (oobFlag != 0 && tStart == 0) {
    for (let i = 0; i < n; i++) {
      i32Store(oobCount, i, 0);
      if (isClf) {
        for (let c = 0; c < nClasses; c++) f64Store(oobSum, i * nClasses + c, 0);
      } else {
        f64Store(oobSum, i, 0);
      }
    }
  }

  if (gTreeW != 0 && (!isClf || ccpAlpha > 0 || criterion == CRIT_MAE || criterion == CRIT_POISSON)) return ERR_DOMAIN;
  const nDraw = bootstrap != 0 && gMaxSamples > 0 ? (gMaxSamples < n ? gMaxSamples : n) : n;
  let cursor = tStart > 0 ? gFcCursor : 0;
  for (let t = tStart; t < tEnd; t++) {
    if (bootstrap != 0) {
      for (let i = 0; i < n; i++) i32Store(oobSeen, i, 0);
      for (let i = 0; i < nDraw; i++) {
        const s = i32(prngNextBounded(u64(n)));
        i32Store(sampleIdx, i, s);
        i32Store(oobSeen, s, 1);
      }
    } else {
      for (let i = 0; i < n; i++) i32Store(sampleIdx, i, i);
    }
    // balanced_subsample: weights n_draw / (K · count of the class in this bootstrap).
    let treeW = sampleWeights;
    if (gTreeW != 0) {
      for (let c = 0; c < nClasses; c++) unchecked(bsCount[c] = 0);
      for (let i = 0; i < nDraw; i++) {
        const c = i32(f64Load(y, i32Load(sampleIdx, i)));
        unchecked(bsCount[c] = bsCount[c] + 1.0);
      }
      for (let i = 0; i < n; i++) {
        const c = i32(f64Load(y, i));
        const cnt = unchecked(bsCount[c]);
        const f = cnt > 0 ? f64(nDraw) / (f64(nClasses) * cnt) : 0.0;
        f64Store(gTreeW, i, (sampleWeights != 0 ? f64Load(sampleWeights, i) : 1.0) * f);
      }
      treeW = gTreeW;
    }

    const remain = maxNodes - cursor;
    if (remain < 1) return ERR_DOMAIN;

    const next = gMaxLeafNodes > 0
      ? buildCartBestFirst(X, y, nFeat, sampleIdx, nDraw, maxDepth, minSamplesSplit, minSamplesLeaf, minImpurityDecrease, criterion, nClasses, maxFeatMode, splitter, nodes, cursor, maxNodes, classProbs, impurities, featScratch, wCounts, leftIdx, rightIdx, yScratch, treeW, tmpRoot)
      : buildCart(
      X,
      y,
      nFeat,
      sampleIdx,
      nDraw,
      0,
      maxDepth,
      minSamplesSplit,
      minSamplesLeaf,
      minImpurityDecrease,
      criterion,
      nClasses,
      maxFeatMode,
      splitter,
      nodes,
      cursor,
      maxNodes,
      classProbs,
      impurities,
      featScratch,
      wCounts,
      leftIdx,
      rightIdx,
      yScratch,
      treeW,
      tmpRoot,
    );
    if (next < 0) return ERR_DOMAIN;
    const treeRoot = i32Load(tmpRoot, 0);
    i32Store(treeRoots, t, treeRoot);

    if (ccpAlpha > 0 && impurities != 0) {
      applyCcpInPlace(nodes, impurities, next, treeRoot, ccpAlpha);
    }

    if (oobFlag != 0) {
      for (let i = 0; i < n; i++) {
        if (i32Load(oobSeen, i) != 0) continue;
        const leaf = traverse(nodes, treeRoot, X, i, nFeat);
        if (isClf) {
          const base = classProbs + usize(leaf * nClasses) * 8;
          for (let c = 0; c < nClasses; c++) {
            f64Store(
              oobSum,
              i * nClasses + c,
              f64Load(oobSum, i * nClasses + c) + f64Load(base, c),
            );
          }
        } else {
          f64Store(oobSum, i, f64Load(oobSum, i) + nodeVal(nodes, leaf));
        }
        i32Store(oobCount, i, i32Load(oobCount, i) + 1);
      }
    }
    cursor = next;
  }
  i32Store(outNodeCount, 0, cursor);

  if (oobFlag != 0 && tEnd == nEstimators) {
    if (isClf) {
      let correct: i32 = 0;
      let used: i32 = 0;
      for (let i = 0; i < n; i++) {
        const cnt = i32Load(oobCount, i);
        if (cnt < 1) continue;
        used++;
        let best = 0;
        let bestP = -1.0;
        for (let c = 0; c < nClasses; c++) {
          const p = f64Load(oobSum, i * nClasses + c) / f64(cnt);
          if (p > bestP) {
            bestP = p;
            best = c;
          }
        }
        f64Store(oobPred, i, f64(best));
        if (i32(f64Load(y, i)) == best) correct++;
      }
      f64Store(outOobScore, 0, used > 0 ? f64(correct) / f64(used) : 0);
    } else {
      let sumY: f64 = 0;
      let used: i32 = 0;
      for (let i = 0; i < n; i++) {
        if (i32Load(oobCount, i) < 1) continue;
        used++;
        sumY += f64Load(y, i);
      }
      const meanY = used > 0 ? sumY / f64(used) : 0;
      let ssRes: f64 = 0;
      let ssTot: f64 = 0;
      for (let i = 0; i < n; i++) {
        const cnt = i32Load(oobCount, i);
        if (cnt < 1) {
          f64Store(oobPred, i, NaN);
          continue;
        }
        const pred = f64Load(oobSum, i) / f64(cnt);
        f64Store(oobPred, i, pred);
        const yi = f64Load(y, i);
        const e = yi - pred;
        ssRes += e * e;
        const d = yi - meanY;
        ssTot += d * d;
      }
      f64Store(
        outOobScore,
        0,
        ssTot > 0 ? 1.0 - ssRes / ssTot : 0,
      );
    }
  }
  return OK;
}

export function forestPredictReg(
  X: usize,
  m: i32,
  nFeat: i32,
  nEstimators: i32,
  nodes: usize,
  treeRoots: usize,
  outPred: usize,
): i32 {
  if (m < 0 || nFeat < 1 || nEstimators < 1) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    let s: f64 = 0;
    for (let t = 0; t < nEstimators; t++) {
      const leaf = traverse(nodes, i32Load(treeRoots, t), X, i, nFeat);
      s += nodeVal(nodes, leaf);
    }
    f64Store(outPred, i, s / f64(nEstimators));
  }
  return OK;
}

export function forestPredictClf(
  X: usize,
  m: i32,
  nFeat: i32,
  nEstimators: i32,
  nClasses: i32,
  nodes: usize,
  treeRoots: usize,
  classProbs: usize,
  scratch: usize,
  outPred: usize,
  outProba: usize,
): i32 {
  if (m < 0 || nFeat < 1 || nEstimators < 1 || nClasses < 2) return ERR_SHAPE;
  for (let i = 0; i < m; i++) {
    for (let c = 0; c < nClasses; c++) f64Store(scratch, c, 0);
    for (let t = 0; t < nEstimators; t++) {
      const leaf = traverse(nodes, i32Load(treeRoots, t), X, i, nFeat);
      const base = classProbs + usize(leaf * nClasses) * 8;
      for (let c = 0; c < nClasses; c++) {
        f64Store(scratch, c, f64Load(scratch, c) + f64Load(base, c));
      }
    }
    let best = 0;
    let bestP = -1.0;
    for (let c = 0; c < nClasses; c++) {
      const p = f64Load(scratch, c) / f64(nEstimators);
      if (outProba != 0) f64Store(outProba, i * nClasses + c, p);
      if (p > bestP) {
        bestP = p;
        best = c;
      }
    }
    f64Store(outPred, i, f64(best));
  }
  return OK;
}

// ── Cost-complexity pruning path (sklearn cost_complexity_pruning_path) ──

function nodeWeightOf(nodes: usize, nodeW: usize, i: i32): f64 {
  return nodeW != 0 ? f64Load(nodeW, i) : f64(nodeN(nodes, i));
}

/**
 * Weakest-link pruning sequence of the tree at `root`: outAlphas[0] = 0 with the
 * full tree's total leaf impurity, then one entry per pruning step (the
 * effective α and the total leaf impurity after pruning). Node weights: nodeW
 * (f64 per node) or the node sample counts when nodeW = 0. R(t) = W_t·imp_t / W_root.
 * scratch: nodeCount·(3 i32 + 2 f64) + 2·nodeCount i32 (stack). Returns the length.
 */
export function cartPruningPath(nodes: usize, impurities: usize, nodeW: usize, nodeCount: i32, root: i32, scratch: usize, outAlphas: usize, outImp: usize): i32 {
  if (nodeCount < 1 || root < 0 || root >= nodeCount) return ERR_SHAPE;
  const leafMask = scratch; // i32
  const nLeaves = leafMask + usize(nodeCount) * 4; // i32
  const order = nLeaves + usize(nodeCount) * 4; // i32 post-order
  const rBranch = (order + usize(nodeCount) * 4 + 7) & ~(<usize>7); // f64
  const rNode = rBranch + usize(nodeCount) * 8; // f64
  const stack = rNode + usize(nodeCount) * 8; // 2n i32
  const wRoot = nodeWeightOf(nodes, nodeW, root);
  if (!(wRoot > 0)) return ERR_DOMAIN;
  for (let i = 0; i < nodeCount; i++) {
    i32Store(leafMask, i, nodeFeat(nodes, i) < 0 ? 1 : 0);
    f64Store(rNode, i, (nodeWeightOf(nodes, nodeW, i) * f64Load(impurities, i)) / wRoot);
  }
  let len = 0;
  let alpha: f64 = 0;
  for (let iter = 0; iter <= nodeCount; iter++) {
    // Post-order of the current tree.
    let nOrd = 0;
    let sp = 0;
    i32Store(stack, sp++, root);
    while (sp > 0) {
      const v = i32Load(stack, --sp);
      i32Store(order, nOrd++, v);
      if (i32Load(leafMask, v) == 0) {
        i32Store(stack, sp++, nodeLeft(nodes, v));
        i32Store(stack, sp++, nodeRight(nodes, v));
      }
    }
    // Reverse pre-order = children before parents.
    let bestG: f64 = Infinity;
    let bestNode = -1;
    for (let k = nOrd - 1; k >= 0; k--) {
      const v = i32Load(order, k);
      if (i32Load(leafMask, v) != 0) {
        i32Store(nLeaves, v, 1);
        f64Store(rBranch, v, f64Load(rNode, v));
      } else {
        const l = nodeLeft(nodes, v);
        const r = nodeRight(nodes, v);
        i32Store(nLeaves, v, i32Load(nLeaves, l) + i32Load(nLeaves, r));
        f64Store(rBranch, v, f64Load(rBranch, l) + f64Load(rBranch, r));
        const g = (f64Load(rNode, v) - f64Load(rBranch, v)) / f64(i32Load(nLeaves, v) - 1);
        if (g < bestG) {
          bestG = g;
          bestNode = v;
        }
      }
    }
    f64Store(outAlphas, len, alpha);
    f64Store(outImp, len, f64Load(rBranch, root));
    len++;
    if (bestNode < 0) break;
    alpha = bestG > 0 ? bestG : 0;
    i32Store(leafMask, bestNode, 1);
  }
  return len;
}
