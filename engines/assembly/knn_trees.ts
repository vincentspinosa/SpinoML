/**
 * BallTree / KDTree for KNN (sklearn.neighbors 1.10.0 binary tree).
 * Build: widest-dimension median partition (stable index ties).
 * Query: depth-first pruned search; k-heap on reduced distances.
 * Final neighbors sorted by (distance, index) for identity with brute when
 * distances are unique (sklearn heap tie-break deferred).
 *
 * Tree kinds: 1=kd_tree, 2=ball_tree.
 * Metrics: euclidean (0) and minkowski p≥1 (2). Manhattan/chebyshev via minkowski.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";

export const KNN_TREE_KD: i32 = 1;
export const KNN_TREE_BALL: i32 = 2;

/** n_levels = 1 + floor(log2(max(1, (n-1)/leaf))); n_nodes = 2^n_levels - 1 */
export function knnTreeNNodes(nSamples: i32, leafSize: i32): i32 {
  if (nSamples < 1) return 0;
  let ls = leafSize;
  if (ls < 1) ls = 1;
  const denom = (nSamples - 1) / ls;
  let nLevels: i32 = 1;
  if (denom > 0) {
    // floor(log2(denom))
    let v = denom;
    let lg: i32 = 0;
    while (v > 1) {
      v = v >> 1;
      lg++;
    }
    nLevels = 1 + lg;
  }
  let nNodes: i32 = 1;
  for (let i = 0; i < nLevels; i++) nNodes *= 2;
  return nNodes - 1;
}

function rdistPair(
  a: usize,
  b: usize,
  nFeat: i32,
  metric: i32,
  p: f64,
): f64 {
  if (metric == 0 || (metric == 2 && p == 2.0)) {
    let s: f64 = 0;
    for (let j = 0; j < nFeat; j++) {
      const d = f64Load(a, j) - f64Load(b, j);
      s += d * d;
    }
    return s;
  }
  if (metric == 1 || (metric == 2 && p == 1.0)) {
    let s: f64 = 0;
    for (let j = 0; j < nFeat; j++) s += abs(f64Load(a, j) - f64Load(b, j));
    return s;
  }
  if (metric == 4 || (metric == 2 && !isFinite(p))) {
    let m: f64 = 0;
    for (let j = 0; j < nFeat; j++) {
      const d = abs(f64Load(a, j) - f64Load(b, j));
      if (d > m) m = d;
    }
    return m;
  }
  // minkowski p
  let s: f64 = 0;
  for (let j = 0; j < nFeat; j++) {
    s += Math.pow(abs(f64Load(a, j) - f64Load(b, j)), p);
  }
  return s;
}

function rdistToDist(rd: f64, metric: i32, p: f64): f64 {
  if (metric == 0 || (metric == 2 && p == 2.0)) return Math.sqrt(rd);
  if (metric == 1 || (metric == 2 && p == 1.0)) return rd;
  if (metric == 4) return rd;
  return Math.pow(rd, 1.0 / p);
}

function distToRdist(d: f64, metric: i32, p: f64): f64 {
  if (metric == 0 || (metric == 2 && p == 2.0)) return d * d;
  if (metric == 1 || (metric == 2 && p == 1.0)) return d;
  if (metric == 4) return d;
  return Math.pow(d, p);
}

function findSplitDim(
  X: usize,
  idx: usize,
  start: i32,
  end: i32,
  nFeat: i32,
): i32 {
  let jMax = 0;
  let maxSpread: f64 = -1;
  const nPoints = end - start;
  for (let j = 0; j < nFeat; j++) {
    let lo = f64Load(X, i32Load(idx, start) * nFeat + j);
    let hi = lo;
    for (let t = 1; t < nPoints; t++) {
      const v = f64Load(X, i32Load(idx, start + t) * nFeat + j);
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    const spread = hi - lo;
    if (spread > maxSpread) {
      maxSpread = spread;
      jMax = j;
    }
  }
  return jMax;
}

/**
 * In-place nth_element on idx[start, end) by (X[i,dim], i), pivot at start+nMid.
 * Matches sklearn IndexComparator + std::nth_element pivot property.
 */
function partitionNth(
  X: usize,
  idx: usize,
  start: i32,
  end: i32,
  nMid: i32,
  nFeat: i32,
  dim: i32,
): void {
  let left = start;
  let right = end - 1;
  const target = start + nMid;
  while (left < right) {
    // pivot = idx[target]
    const pivotIdx = i32Load(idx, target);
    const pivotVal = f64Load(X, pivotIdx * nFeat + dim);
    let i = left;
    let j = right;
    while (i <= j) {
      while (true) {
        const ii = i32Load(idx, i);
        const vi = f64Load(X, ii * nFeat + dim);
        if (vi < pivotVal || (vi == pivotVal && ii < pivotIdx)) i++;
        else break;
      }
      while (true) {
        const jj = i32Load(idx, j);
        const vj = f64Load(X, jj * nFeat + dim);
        if (vj > pivotVal || (vj == pivotVal && jj > pivotIdx)) j--;
        else break;
      }
      if (i <= j) {
        const tmp = i32Load(idx, i);
        i32Store(idx, i, i32Load(idx, j));
        i32Store(idx, j, tmp);
        i++;
        j--;
      }
    }
    if (target <= j) right = j;
    else if (target >= i) left = i;
    else break;
  }
}

function initKdNode(
  X: usize,
  idx: usize,
  start: i32,
  end: i32,
  nFeat: i32,
  metric: i32,
  p: f64,
  lower: usize,
  upper: usize,
  nodeI: i32,
  radiusOut: usize,
): void {
  for (let j = 0; j < nFeat; j++) {
    f64Store(lower, nodeI * nFeat + j, Infinity);
    f64Store(upper, nodeI * nFeat + j, -Infinity);
  }
  for (let t = start; t < end; t++) {
    const row = i32Load(idx, t);
    for (let j = 0; j < nFeat; j++) {
      const v = f64Load(X, row * nFeat + j);
      const lo = f64Load(lower, nodeI * nFeat + j);
      const hi = f64Load(upper, nodeI * nFeat + j);
      if (v < lo) f64Store(lower, nodeI * nFeat + j, v);
      if (v > hi) f64Store(upper, nodeI * nFeat + j, v);
    }
  }
  let rad: f64 = 0;
  if (metric == 4) {
    for (let j = 0; j < nFeat; j++) {
      const half =
        0.5 *
        (f64Load(upper, nodeI * nFeat + j) - f64Load(lower, nodeI * nFeat + j));
      if (half > rad) rad = half;
    }
  } else {
    const pp =
      metric == 0 || (metric == 2 && p == 2.0)
        ? 2.0
        : metric == 1 || (metric == 2 && p == 1.0)
          ? 1.0
          : p;
    for (let j = 0; j < nFeat; j++) {
      const half =
        0.5 *
        abs(
          f64Load(upper, nodeI * nFeat + j) - f64Load(lower, nodeI * nFeat + j),
        );
      rad += Math.pow(half, pp);
    }
    rad = Math.pow(rad, 1.0 / pp);
  }
  f64Store(radiusOut, nodeI, rad);
}

function initBallNode(
  X: usize,
  idx: usize,
  start: i32,
  end: i32,
  nFeat: i32,
  metric: i32,
  p: f64,
  centroid: usize,
  nodeI: i32,
  radiusOut: usize,
): void {
  const nPoints = end - start;
  for (let j = 0; j < nFeat; j++) f64Store(centroid, nodeI * nFeat + j, 0);
  for (let t = start; t < end; t++) {
    const row = i32Load(idx, t);
    for (let j = 0; j < nFeat; j++) {
      f64Store(
        centroid,
        nodeI * nFeat + j,
        f64Load(centroid, nodeI * nFeat + j) + f64Load(X, row * nFeat + j),
      );
    }
  }
  for (let j = 0; j < nFeat; j++) {
    f64Store(
      centroid,
      nodeI * nFeat + j,
      f64Load(centroid, nodeI * nFeat + j) / f64(nPoints),
    );
  }
  const cPtr = centroid + usize(nodeI * nFeat) * 8;
  let maxRd: f64 = 0;
  for (let t = start; t < end; t++) {
    const row = i32Load(idx, t);
    const rd = rdistPair(cPtr, X + usize(row * nFeat) * 8, nFeat, metric, p);
    if (rd > maxRd) maxRd = rd;
  }
  f64Store(radiusOut, nodeI, rdistToDist(maxRd, metric, p));
}

function recursiveBuild(
  X: usize,
  idx: usize,
  nFeat: i32,
  treeKind: i32,
  metric: i32,
  p: f64,
  leafSize: i32,
  nNodes: i32,
  nodeStart: usize,
  nodeEnd: usize,
  nodeLeaf: usize,
  nodeRadius: usize,
  bounds: usize, // KD: lower then upper packed as 2*nNodes*nFeat; Ball: centroids nNodes*nFeat
  iNode: i32,
  start: i32,
  end: i32,
): void {
  i32Store(nodeStart, iNode, start);
  i32Store(nodeEnd, iNode, end);
  if (treeKind == KNN_TREE_KD) {
    const lower = bounds;
    const upper = bounds + usize(nNodes * nFeat) * 8;
    initKdNode(
      X,
      idx,
      start,
      end,
      nFeat,
      metric,
      p,
      lower,
      upper,
      iNode,
      nodeRadius,
    );
  } else {
    initBallNode(
      X,
      idx,
      start,
      end,
      nFeat,
      metric,
      p,
      bounds,
      iNode,
      nodeRadius,
    );
  }

  if (2 * iNode + 1 >= nNodes) {
    i32Store(nodeLeaf, iNode, 1);
    return;
  }
  if (end - start < 2) {
    i32Store(nodeLeaf, iNode, 1);
    return;
  }
  i32Store(nodeLeaf, iNode, 0);
  const nPoints = end - start;
  const nMid = nPoints / 2;
  const dim = findSplitDim(X, idx, start, end, nFeat);
  partitionNth(X, idx, start, end, nMid, nFeat, dim);
  recursiveBuild(
    X,
    idx,
    nFeat,
    treeKind,
    metric,
    p,
    leafSize,
    nNodes,
    nodeStart,
    nodeEnd,
    nodeLeaf,
    nodeRadius,
    bounds,
    2 * iNode + 1,
    start,
    start + nMid,
  );
  recursiveBuild(
    X,
    idx,
    nFeat,
    treeKind,
    metric,
    p,
    leafSize,
    nNodes,
    nodeStart,
    nodeEnd,
    nodeLeaf,
    nodeRadius,
    bounds,
    2 * iNode + 2,
    start + nMid,
    end,
  );
}

function minRdistKd(
  pt: usize,
  lower: usize,
  upper: usize,
  nodeI: i32,
  nFeat: i32,
  metric: i32,
  p: f64,
): f64 {
  let rdist: f64 = 0;
  const pp =
    metric == 0 || (metric == 2 && p == 2.0)
      ? 2.0
      : metric == 1 || (metric == 2 && p == 1.0)
        ? 1.0
        : metric == 4
          ? Infinity
          : p;
  if (metric == 4 || !isFinite(pp)) {
    for (let j = 0; j < nFeat; j++) {
      const dLo = f64Load(lower, nodeI * nFeat + j) - f64Load(pt, j);
      const dHi = f64Load(pt, j) - f64Load(upper, nodeI * nFeat + j);
      const d = (dLo + abs(dLo)) + (dHi + abs(dHi));
      const half = 0.5 * d;
      if (half > rdist) rdist = half;
    }
    return rdist;
  }
  for (let j = 0; j < nFeat; j++) {
    const dLo = f64Load(lower, nodeI * nFeat + j) - f64Load(pt, j);
    const dHi = f64Load(pt, j) - f64Load(upper, nodeI * nFeat + j);
    const d = (dLo + abs(dLo)) + (dHi + abs(dHi));
    rdist += Math.pow(0.5 * d, pp);
  }
  return rdist;
}

function minRdistBall(
  pt: usize,
  centroid: usize,
  nodeI: i32,
  nFeat: i32,
  radius: f64,
  metric: i32,
  p: f64,
): f64 {
  const cPtr = centroid + usize(nodeI * nFeat) * 8;
  const distPt = rdistToDist(rdistPair(pt, cPtr, nFeat, metric, p), metric, p);
  const minD = distPt - radius > 0 ? distPt - radius : 0;
  return distToRdist(minD, metric, p);
}

/** Max-heap push on reduced distances (sklearn heap_push: reject if val >= root). */
function heapPush(
  heapDist: usize,
  heapIdx: usize,
  k: i32,
  val: f64,
  valIdx: i32,
): void {
  if (val >= f64Load(heapDist, 0)) return;
  f64Store(heapDist, 0, val);
  i32Store(heapIdx, 0, valIdx);
  let cur = 0;
  while (true) {
    const left = 2 * cur + 1;
    const right = left + 1;
    if (left >= k) break;
    let swap = left;
    if (right < k && f64Load(heapDist, right) > f64Load(heapDist, left)) {
      swap = right;
    }
    if (f64Load(heapDist, cur) >= f64Load(heapDist, swap)) break;
    const td = f64Load(heapDist, cur);
    f64Store(heapDist, cur, f64Load(heapDist, swap));
    f64Store(heapDist, swap, td);
    const ti = i32Load(heapIdx, cur);
    i32Store(heapIdx, cur, i32Load(heapIdx, swap));
    i32Store(heapIdx, swap, ti);
    cur = swap;
  }
}

function queryDepthFirst(
  X: usize,
  idx: usize,
  nFeat: i32,
  treeKind: i32,
  metric: i32,
  p: f64,
  nNodes: i32,
  nodeStart: usize,
  nodeEnd: usize,
  nodeLeaf: usize,
  nodeRadius: usize,
  bounds: usize,
  pt: usize,
  iNode: i32,
  reducedLB: f64,
  heapDist: usize,
  heapIdx: usize,
  k: i32,
): void {
  if (reducedLB > f64Load(heapDist, 0)) return;
  if (i32Load(nodeLeaf, iNode) != 0) {
    const a = i32Load(nodeStart, iNode);
    const b = i32Load(nodeEnd, iNode);
    for (let t = a; t < b; t++) {
      const row = i32Load(idx, t);
      const rd = rdistPair(pt, X + usize(row * nFeat) * 8, nFeat, metric, p);
      heapPush(heapDist, heapIdx, k, rd, row);
    }
    return;
  }
  const i1 = 2 * iNode + 1;
  const i2 = i1 + 1;
  let lb1: f64;
  let lb2: f64;
  if (treeKind == KNN_TREE_KD) {
    const lower = bounds;
    const upper = bounds + usize(nNodes * nFeat) * 8;
    lb1 = minRdistKd(pt, lower, upper, i1, nFeat, metric, p);
    lb2 = minRdistKd(pt, lower, upper, i2, nFeat, metric, p);
  } else {
    lb1 = minRdistBall(
      pt,
      bounds,
      i1,
      nFeat,
      f64Load(nodeRadius, i1),
      metric,
      p,
    );
    lb2 = minRdistBall(
      pt,
      bounds,
      i2,
      nFeat,
      f64Load(nodeRadius, i2),
      metric,
      p,
    );
  }
  if (lb1 <= lb2) {
    queryDepthFirst(
      X,
      idx,
      nFeat,
      treeKind,
      metric,
      p,
      nNodes,
      nodeStart,
      nodeEnd,
      nodeLeaf,
      nodeRadius,
      bounds,
      pt,
      i1,
      lb1,
      heapDist,
      heapIdx,
      k,
    );
    queryDepthFirst(
      X,
      idx,
      nFeat,
      treeKind,
      metric,
      p,
      nNodes,
      nodeStart,
      nodeEnd,
      nodeLeaf,
      nodeRadius,
      bounds,
      pt,
      i2,
      lb2,
      heapDist,
      heapIdx,
      k,
    );
  } else {
    queryDepthFirst(
      X,
      idx,
      nFeat,
      treeKind,
      metric,
      p,
      nNodes,
      nodeStart,
      nodeEnd,
      nodeLeaf,
      nodeRadius,
      bounds,
      pt,
      i2,
      lb2,
      heapDist,
      heapIdx,
      k,
    );
    queryDepthFirst(
      X,
      idx,
      nFeat,
      treeKind,
      metric,
      p,
      nNodes,
      nodeStart,
      nodeEnd,
      nodeLeaf,
      nodeRadius,
      bounds,
      pt,
      i1,
      lb1,
      heapDist,
      heapIdx,
      k,
    );
  }
}

/**
 * Tree k-NN query for one point.
 * scratch layout (bytes after outIdx/outDist owned by caller):
 *   see knnTreeQueryScratchExtra — host packs into `treeScratch`.
 */
export function knnTreeQueryOne(
  X: usize,
  nTrain: i32,
  nFeat: i32,
  query: usize,
  k: i32,
  treeKind: i32,
  metric: i32,
  p: f64,
  leafSize: i32,
  treeScratch: usize,
  outIdx: usize,
  outDist: usize,
): i32 {
  if (nTrain < 1 || nFeat < 1 || k < 1) return ERR_SHAPE;
  if (k > nTrain) return ERR_DOMAIN;
  if (treeKind != KNN_TREE_KD && treeKind != KNN_TREE_BALL) return ERR_DOMAIN;
  if (metric == 2 && !(p >= 1)) return ERR_DOMAIN;
  // Trees require proper metrics (sklearn); no cosine/hamming here.
  if (metric == 3 || metric == 5) return ERR_DOMAIN;

  let ls = leafSize;
  if (ls < 1) ls = 30;
  const nNodes = knnTreeNNodes(nTrain, ls);

  // Layout in treeScratch:
  // idx[nTrain i32]
  // nodeStart[nNodes i32], nodeEnd[nNodes i32], nodeLeaf[nNodes i32]
  // nodeRadius[nNodes f64]
  // bounds: KD 2*nNodes*nFeat f64; Ball nNodes*nFeat f64
  // heapDist[k f64], heapIdx[k i32]
  let o: usize = treeScratch;
  const idxArr = o;
  o += usize(nTrain) * 4;
  const nodeStart = o;
  o += usize(nNodes) * 4;
  const nodeEnd = o;
  o += usize(nNodes) * 4;
  const nodeLeaf = o;
  o += usize(nNodes) * 4;
  // align to 8
  if ((o & 7) != 0) o += 4;
  const nodeRadius = o;
  o += usize(nNodes) * 8;
  const bounds = o;
  const boundFloats =
    treeKind == KNN_TREE_KD ? 2 * nNodes * nFeat : nNodes * nFeat;
  o += usize(boundFloats) * 8;
  const heapDist = o;
  o += usize(k) * 8;
  const heapIdx = o;

  for (let i = 0; i < nTrain; i++) i32Store(idxArr, i, i);
  recursiveBuild(
    X,
    idxArr,
    nFeat,
    treeKind,
    metric,
    p,
    ls,
    nNodes,
    nodeStart,
    nodeEnd,
    nodeLeaf,
    nodeRadius,
    bounds,
    0,
    0,
    nTrain,
  );

  for (let i = 0; i < k; i++) {
    f64Store(heapDist, i, Infinity);
    i32Store(heapIdx, i, -1);
  }

  const rootLB =
    treeKind == KNN_TREE_KD
      ? minRdistKd(
          query,
          bounds,
          bounds + usize(nNodes * nFeat) * 8,
          0,
          nFeat,
          metric,
          p,
        )
      : minRdistBall(
          query,
          bounds,
          0,
          nFeat,
          f64Load(nodeRadius, 0),
          metric,
          p,
        );

  queryDepthFirst(
    X,
    idxArr,
    nFeat,
    treeKind,
    metric,
    p,
    nNodes,
    nodeStart,
    nodeEnd,
    nodeLeaf,
    nodeRadius,
    bounds,
    query,
    0,
    rootLB,
    heapDist,
    heapIdx,
    k,
  );

  // Convert rdist → dist and selection-sort by (dist, index)
  for (let i = 0; i < k; i++) {
    const rd = f64Load(heapDist, i);
    f64Store(outDist, i, rdistToDist(rd, metric, p));
    i32Store(outIdx, i, i32Load(heapIdx, i));
  }
  for (let a = 0; a < k - 1; a++) {
    for (let b = a + 1; b < k; b++) {
      const db = f64Load(outDist, b);
      const da = f64Load(outDist, a);
      const ib = i32Load(outIdx, b);
      const ia = i32Load(outIdx, a);
      if (db < da || (db == da && ib < ia)) {
        f64Store(outDist, a, db);
        f64Store(outDist, b, da);
        i32Store(outIdx, a, ib);
        i32Store(outIdx, b, ia);
      }
    }
  }
  return OK;
}

/** Extra scratch bytes for one tree query (beyond outIdx/outDist). */
export function knnTreeScratchBytes(
  nTrain: i32,
  nFeat: i32,
  k: i32,
  leafSize: i32,
  treeKind: i32,
): i32 {
  const nNodes = knnTreeNNodes(nTrain, leafSize < 1 ? 30 : leafSize);
  const boundFloats =
    treeKind == KNN_TREE_KD ? 2 * nNodes * nFeat : nNodes * nFeat;
  // idx + 3*node i32 arrays + align + radius + bounds + heap
  return (
    nTrain * 4 +
    nNodes * 4 * 3 +
    8 +
    nNodes * 8 +
    boundFloats * 8 +
    k * 8 +
    k * 4 +
    64
  );
}
