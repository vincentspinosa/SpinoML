/**
 * K-Nearest Neighbors (A-KN).
 * Reference: sklearn.neighbors KNeighborsRegressor / Classifier 1.10.0.
 * Factory: n_neighbors=5, weights=uniform|distance, metric=minkowski p=2,
 * algorithm=brute|kd_tree|ball_tree|auto, leaf_size=30.
 *
 * Search: brute, kd_tree, ball_tree (sklearn binary-tree build/query).
 * auto → sklearn routing (kd_tree for euclidean when n_features≤15, etc.).
 *
 * Classification ties: among equal weighted votes, choose the smallest class id.
 * Neighbor ties at equal distance: final sort by (dist, index) like brute;
 * sklearn tree heap first-found on equal rdist deferred.
 *
 * Deferred: ball_tree metrics beyond euclidean/manhattan/chebyshev/minkowski;
 * haversine / mahalanobis / callable; sparse trees.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, pairwiseDistance } from "./kernels";
import {
  KNN_TREE_KD,
  KNN_TREE_BALL,
  knnTreeQueryOne,
  knnTreeScratchBytes,
  knnTreeNNodes,
} from "./knn_trees";

export const KNN_WEIGHT_UNIFORM: i32 = 0;
export const KNN_WEIGHT_DISTANCE: i32 = 1;

export const KNN_ALG_BRUTE: i32 = 0;
export const KNN_ALG_KD: i32 = 1;
export const KNN_ALG_BALL: i32 = 2;
export const KNN_ALG_AUTO: i32 = 3;

export { knnTreeNNodes, knnTreeScratchBytes };

/** Resolve algorithm=auto like sklearn NeighborsBase._fit (effective euclidean/minkowski). */
export function knnResolveAlgorithm(
  algorithm: i32,
  nTrain: i32,
  nFeat: i32,
  k: i32,
  metric: i32,
  p: f64,
): i32 {
  if (algorithm != KNN_ALG_AUTO) return algorithm;
  if (nFeat > 15 || (k >= nTrain / 2 && nTrain >= 2)) return KNN_ALG_BRUTE;
  if (metric == 2 && p < 1) return KNN_ALG_BRUTE;
  // effective euclidean / manhattan / chebyshev / minkowski → kd_tree
  if (metric == 0 || metric == 1 || metric == 4 || metric == 2) {
    return KNN_ALG_KD;
  }
  if (metric == 3 || metric == 5) return KNN_ALG_BRUTE;
  return KNN_ALG_BALL;
}

/**
 * Find k nearest training rows for one query.
 * scratch: for brute — nTrain f64 + nTrain i32 + 1 f64;
 *          for trees — knnTreeScratchBytes(...) after out buffers owned by caller.
 * When useTreeScratch≠0, `scratch` is the tree scratch region only.
 */
export function knnBruteQuery(
  Xtrain: usize,
  nTrain: i32,
  nFeat: i32,
  query: usize,
  k: i32,
  metric: i32,
  p: f64,
  scratch: usize,
  outIdx: usize,
  outDist: usize,
): i32 {
  if (nTrain < 1 || nFeat < 1 || k < 1) return ERR_SHAPE;
  if (k > nTrain) return ERR_DOMAIN;
  const distAll = scratch;
  const idxAll = scratch + usize(nTrain) * 8;
  const tmp = idxAll + usize(nTrain) * 4;

  for (let i = 0; i < nTrain; i++) {
    const row = Xtrain + usize(i * nFeat) * 8;
    const rc = pairwiseDistance(row, query, nFeat, metric, p, tmp);
    if (rc != OK) return rc;
    f64Store(distAll, i, f64Load(tmp, 0));
    i32Store(idxAll, i, i);
  }

  for (let a = 0; a < k; a++) {
    let best = a;
    for (let b = a + 1; b < nTrain; b++) {
      const db = f64Load(distAll, b);
      const dBest = f64Load(distAll, best);
      if (
        db < dBest ||
        (db == dBest && i32Load(idxAll, b) < i32Load(idxAll, best))
      ) {
        best = b;
      }
    }
    if (best != a) {
      const td = f64Load(distAll, a);
      f64Store(distAll, a, f64Load(distAll, best));
      f64Store(distAll, best, td);
      const ti = i32Load(idxAll, a);
      i32Store(idxAll, a, i32Load(idxAll, best));
      i32Store(idxAll, best, ti);
    }
  }
  for (let a = 0; a < k - 1; a++) {
    for (let b = a + 1; b < k; b++) {
      const db = f64Load(distAll, b);
      const da = f64Load(distAll, a);
      if (
        db < da ||
        (db == da && i32Load(idxAll, b) < i32Load(idxAll, a))
      ) {
        f64Store(distAll, a, db);
        f64Store(distAll, b, da);
        const ti = i32Load(idxAll, a);
        i32Store(idxAll, a, i32Load(idxAll, b));
        i32Store(idxAll, b, ti);
      }
    }
  }
  for (let i = 0; i < k; i++) {
    i32Store(outIdx, i, i32Load(idxAll, i));
    f64Store(outDist, i, f64Load(distAll, i));
  }
  return OK;
}

export function knnQuery(
  Xtrain: usize,
  nTrain: i32,
  nFeat: i32,
  query: usize,
  k: i32,
  metric: i32,
  p: f64,
  algorithm: i32,
  leafSize: i32,
  scratch: usize,
  outIdx: usize,
  outDist: usize,
): i32 {
  const alg = knnResolveAlgorithm(algorithm, nTrain, nFeat, k, metric, p);
  if (alg == KNN_ALG_BRUTE) {
    return knnBruteQuery(
      Xtrain,
      nTrain,
      nFeat,
      query,
      k,
      metric,
      p,
      scratch,
      outIdx,
      outDist,
    );
  }
  if (alg == KNN_ALG_KD || alg == KNN_ALG_BALL) {
    return knnTreeQueryOne(
      Xtrain,
      nTrain,
      nFeat,
      query,
      k,
      alg,
      metric,
      p,
      leafSize,
      scratch,
      outIdx,
      outDist,
    );
  }
  return ERR_DOMAIN;
}

function neighborWeight(dist: f64, weightMode: i32): f64 {
  if (weightMode == KNN_WEIGHT_UNIFORM) return 1.0;
  if (dist == 0) return Infinity;
  return 1.0 / dist;
}

export function knnRegress(
  Xtrain: usize,
  yTrain: usize,
  nTrain: i32,
  nFeat: i32,
  Xquery: usize,
  mQuery: i32,
  k: i32,
  weightMode: i32,
  metric: i32,
  p: f64,
  algorithm: i32,
  leafSize: i32,
  scratch: usize,
  outY: usize,
): i32 {
  if (mQuery < 0) return ERR_SHAPE;
  const outIdx = scratch;
  const outDist = scratch + usize(k) * 4;
  const qScratch = outDist + usize(k) * 8;
  for (let q = 0; q < mQuery; q++) {
    const query = Xquery + usize(q * nFeat) * 8;
    const rc = knnQuery(
      Xtrain,
      nTrain,
      nFeat,
      query,
      k,
      metric,
      p,
      algorithm,
      leafSize,
      qScratch,
      outIdx,
      outDist,
    );
    if (rc != OK) return rc;
    let num: f64 = 0;
    let den: f64 = 0;
    let anyInf = false;
    for (let i = 0; i < k; i++) {
      const w = neighborWeight(f64Load(outDist, i), weightMode);
      if (!isFinite(w)) {
        anyInf = true;
        break;
      }
      num += w * f64Load(yTrain, i32Load(outIdx, i));
      den += w;
    }
    if (anyInf) {
      let s: f64 = 0;
      let c: f64 = 0;
      for (let i = 0; i < k; i++) {
        if (f64Load(outDist, i) == 0) {
          s += f64Load(yTrain, i32Load(outIdx, i));
          c += 1;
        }
      }
      f64Store(outY, q, c > 0 ? s / c : 0);
    } else {
      if (den == 0) return ERR_DOMAIN;
      f64Store(outY, q, num / den);
    }
  }
  return OK;
}

export function knnClassify(
  Xtrain: usize,
  yTrain: usize,
  nTrain: i32,
  nFeat: i32,
  Xquery: usize,
  mQuery: i32,
  k: i32,
  nClasses: i32,
  weightMode: i32,
  metric: i32,
  p: f64,
  algorithm: i32,
  leafSize: i32,
  scratch: usize,
  outPred: usize,
  outProbs: usize,
  outTie: usize,
): i32 {
  if (mQuery < 0 || nClasses < 2) return ERR_SHAPE;
  const outIdx = scratch;
  const outDist = scratch + usize(k) * 4;
  const classW = outDist + usize(k) * 8;
  const qScratch = classW + usize(nClasses) * 8;

  for (let q = 0; q < mQuery; q++) {
    const query = Xquery + usize(q * nFeat) * 8;
    const rc = knnQuery(
      Xtrain,
      nTrain,
      nFeat,
      query,
      k,
      metric,
      p,
      algorithm,
      leafSize,
      qScratch,
      outIdx,
      outDist,
    );
    if (rc != OK) return rc;

    for (let c = 0; c < nClasses; c++) f64Store(classW, c, 0);

    let anyInf = false;
    for (let i = 0; i < k; i++) {
      if (f64Load(outDist, i) == 0 && weightMode == KNN_WEIGHT_DISTANCE) {
        anyInf = true;
        break;
      }
    }
    if (anyInf) {
      for (let i = 0; i < k; i++) {
        if (f64Load(outDist, i) == 0) {
          const lab = i32(f64Load(yTrain, i32Load(outIdx, i)));
          if (lab < 0 || lab >= nClasses) return ERR_DOMAIN;
          f64Store(classW, lab, f64Load(classW, lab) + 1);
        }
      }
    } else {
      for (let i = 0; i < k; i++) {
        const lab = i32(f64Load(yTrain, i32Load(outIdx, i)));
        if (lab < 0 || lab >= nClasses) return ERR_DOMAIN;
        const w = neighborWeight(f64Load(outDist, i), weightMode);
        f64Store(classW, lab, f64Load(classW, lab) + w);
      }
    }

    let wsum: f64 = 0;
    for (let c = 0; c < nClasses; c++) wsum += f64Load(classW, c);
    if (wsum == 0) return ERR_DOMAIN;

    let best = 0;
    let bestW = f64Load(classW, 0);
    let tie = 0;
    for (let c = 1; c < nClasses; c++) {
      const w = f64Load(classW, c);
      if (w > bestW) {
        bestW = w;
        best = c;
        tie = 0;
      } else if (w == bestW) {
        tie = 1;
        if (c < best) best = c;
      }
    }
    f64Store(outPred, q, f64(best));
    if (outTie != 0) i32Store(outTie, q, tie);
    for (let c = 0; c < nClasses; c++) {
      f64Store(outProbs, q * nClasses + c, f64Load(classW, c) / wsum);
    }
  }
  return OK;
}
