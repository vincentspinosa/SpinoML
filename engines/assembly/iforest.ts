/**
 * Isolation Forest (A-IF).
 * Reference: sklearn.ensemble.IsolationForest 1.10.0;
 * Liu et al. Isolation Forest (2008).
 *
 * Factory: n_estimators=100, max_samples=auto (=min(256,n)), max_features=1.0
 * (ExtraTree uses 1 random feature per split), contamination=auto → offset=-0.5,
 * bootstrap=False, seed=0 (model PRNG stream).
 *
 * Anomaly score (paper): s = 2^(−E(h(x))/c(ψ)).
 * sklearn score_samples = −s (higher = more normal).
 * decision_function = score_samples − offset_; predict −1 if decision < 0 else +1.
 *
 * Average path length c(n):
 *   n≤1 → 0; n==2 → 1;
 *   else 2(ln(n−1)+γ) − 2(n−1)/n   (γ = Euler–Mascheroni).
 *
 * Tree max_depth = ceil(log2(max_samples)). Leaf path adds c(leaf_size).
 * No JS numerical fallback.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";
import {
  prngSelectStream,
  prngNextF64,
  prngNextBounded,
  STREAM_MODEL,
} from "./prng";

const EULER_GAMMA: f64 = 0.5772156649015328606;

/** Average unsuccessful BST path length c(n). */
let gRangeLo: f64 = 0;
let gRangeHi: f64 = 0;

/** Min / max of feature f over the node's rows (into gRangeLo / gRangeHi). */
function featureRange(X: usize, nFeat: i32, f: i32, indices: usize, nIdx: i32): i32 {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < nIdx; i++) {
    const v = f64Load(X, i32Load(indices, i) * nFeat + f);
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  gRangeLo = lo;
  gRangeHi = hi;
  return 0;
}

export function averagePathLength(n: i32): f64 {
  if (n <= 1) return 0;
  if (n == 2) return 1;
  const nf = f64(n);
  return 2.0 * (Math.log(nf - 1.0) + EULER_GAMMA) - 2.0 * (nf - 1.0) / nf;
}

// Node layout (bytes): feature i32, left i32, right i32, nSamples i32, threshold f64 = 24
const NODE_STRIDE: i32 = 24;

function nodeFeature(nodes: usize, idx: i32): i32 {
  return i32Load(nodes + usize(idx * NODE_STRIDE), 0);
}
function nodeLeft(nodes: usize, idx: i32): i32 {
  return i32Load(nodes + usize(idx * NODE_STRIDE), 1);
}
function nodeRight(nodes: usize, idx: i32): i32 {
  return i32Load(nodes + usize(idx * NODE_STRIDE), 2);
}
function nodeNSamples(nodes: usize, idx: i32): i32 {
  return i32Load(nodes + usize(idx * NODE_STRIDE), 3);
}
function nodeThreshold(nodes: usize, idx: i32): f64 {
  return f64Load(nodes + usize(idx * NODE_STRIDE) + 16, 0);
}

function writeNode(
  nodes: usize,
  idx: i32,
  feature: i32,
  left: i32,
  right: i32,
  nSamples: i32,
  threshold: f64,
): void {
  const base = nodes + usize(idx * NODE_STRIDE);
  i32Store(base, 0, feature);
  i32Store(base, 1, left);
  i32Store(base, 2, right);
  i32Store(base, 3, nSamples);
  f64Store(base + 16, 0, threshold);
}

function ceilLog2(n: i32): i32 {
  if (n <= 1) return 0;
  let v = n - 1;
  let c = 0;
  while (v > 0) {
    v >>= 1;
    c++;
  }
  return c;
}

/**
 * Build one isolation tree into `nodes` starting at `nodeCursor`.
 * indices: i32 sample ids (length nIdx), mutated as workspace.
 * Returns new node cursor; root index written to outRoot[0].
 */
function buildTree(
  X: usize,
  nFeat: i32,
  indices: usize,
  nIdx: i32,
  depth: i32,
  maxDepth: i32,
  nodes: usize,
  nodeCursor: i32,
  maxNodes: i32,
  outRoot: usize,
): i32 {
  if (nodeCursor >= maxNodes) return -1;
  const my = nodeCursor;
  nodeCursor++;

  if (nIdx <= 1 || depth >= maxDepth) {
    writeNode(nodes, my, -1, -1, -1, nIdx, 0);
    i32Store(outRoot, 0, my);
    return nodeCursor;
  }

  // One random feature among those NOT constant in the node (sklearn's random splitter with max_features=1:
  // constant features are skipped and do not count, so the choice is uniform over the non-constant features
  // of the tree's subset; a leaf only when every candidate is constant). Rejection sampling: uniform draws
  // among all candidates until a non-constant one (the accepted draw is uniform over the non-constant ones);
  // after 8 constant draws, an exact scan decides.
  const nCand = gIfK > 0 ? gIfK : nFeat;
  let feat: i32 = -1;
  let lo = Infinity;
  let hi = -Infinity;
  for (let attempt = 0; attempt < 8 && feat < 0; attempt++) {
    const f = gIfK > 0 ? i32Load(gIfFeat, i32(prngNextBounded(u64(gIfK)))) : i32(prngNextBounded(u64(nFeat)));
    featureRange(X, nFeat, f, indices, nIdx);
    if (gRangeHi > gRangeLo) {
      feat = f;
      lo = gRangeLo;
      hi = gRangeHi;
    }
  }
  if (feat < 0) {
    let nonConst = 0;
    for (let c = 0; c < nCand; c++) {
      const f = gIfK > 0 ? i32Load(gIfFeat, c) : c;
      featureRange(X, nFeat, f, indices, nIdx);
      if (gRangeHi > gRangeLo) nonConst++;
    }
    if (nonConst > 0) {
      let pick = i32(prngNextBounded(u64(nonConst)));
      for (let c = 0; c < nCand && feat < 0; c++) {
        const f = gIfK > 0 ? i32Load(gIfFeat, c) : c;
        featureRange(X, nFeat, f, indices, nIdx);
        if (gRangeHi > gRangeLo) {
          if (pick == 0) {
            feat = f;
            lo = gRangeLo;
            hi = gRangeHi;
          }
          pick--;
        }
      }
    }
  }
  if (feat < 0) {
    writeNode(nodes, my, -1, -1, -1, nIdx, 0);
    i32Store(outRoot, 0, my);
    return nodeCursor;
  }

  const thr = lo + prngNextF64() * (hi - lo);

  // Partition indices in-place: left (< thr), right (>= thr)
  let L = 0;
  let R = nIdx - 1;
  while (L <= R) {
    const rowL = i32Load(indices, L);
    if (f64Load(X, rowL * nFeat + feat) < thr) {
      L++;
    } else {
      const rowR = i32Load(indices, R);
      i32Store(indices, L, rowR);
      i32Store(indices, R, rowL);
      R--;
    }
  }
  const nLeft = L;
  const nRight = nIdx - nLeft;
  if (nLeft == 0 || nRight == 0) {
    writeNode(nodes, my, -1, -1, -1, nIdx, 0);
    i32Store(outRoot, 0, my);
    return nodeCursor;
  }

  // Build children on index partitions [0,nLeft) and [nLeft,nIdx)
  const rightStart = indices + usize(nLeft) * 4;
  writeNode(nodes, my, feat, -1, -1, nIdx, thr);

  nodeCursor = buildTree(
    X,
    nFeat,
    indices,
    nLeft,
    depth + 1,
    maxDepth,
    nodes,
    nodeCursor,
    maxNodes,
    outRoot,
  );
  if (nodeCursor < 0) return -1;
  const leftIdx = i32Load(outRoot, 0);

  nodeCursor = buildTree(
    X,
    nFeat,
    rightStart,
    nRight,
    depth + 1,
    maxDepth,
    nodes,
    nodeCursor,
    maxNodes,
    outRoot,
  );
  if (nodeCursor < 0) return -1;
  const rightIdx = i32Load(outRoot, 0);

  writeNode(nodes, my, feat, leftIdx, rightIdx, nIdx, thr);
  i32Store(outRoot, 0, my);
  return nodeCursor;
}

function pathLengthOne(
  nodes: usize,
  root: i32,
  X: usize,
  row: i32,
  nFeat: i32,
): f64 {
  let node = root;
  let depth: i32 = 0;
  while (true) {
    const feat = nodeFeature(nodes, node);
    if (feat < 0) {
      return f64(depth) + averagePathLength(nodeNSamples(nodes, node));
    }
    const thr = nodeThreshold(nodes, node);
    const v = f64Load(X, row * nFeat + feat);
    if (v < thr) node = nodeLeft(nodes, node);
    else node = nodeRight(nodes, node);
    depth++;
  }
}

/**
 * Fit Isolation Forest.
 *
 * maxSamplesArg: 0 → auto min(256, n); else absolute count (clamped to n).
 * contamination: <0 → auto (offset=-0.5); else in (0,0.5] quantile on training scores.
 * bootstrap: 0 without replacement, 1 with.
 *
 * sampleBuf: n i32 workspace (and per-tree draw).
 * nodes: preallocated node pool (recommend ≥ nEstimators * 2 * maxSamples nodes).
 * treeRoots: nEstimators i32.
 * outScores: n f64 sklearn score_samples on training (higher=normal).
 * outOffset: 1 f64.
 * outMaxSamples: 1 i32.
 * outNodeCount: 1 i32 total nodes used.
 */
// ── max_features: features drawn (without replacement) once per tree ──────
let gIfK: i32 = 0;
let gIfFeat: usize = 0;
let gIfWant: i32 = 0;

/** k features per tree (0 = all). buf: nFeat i32 scratch owned by the host. */
export function iforestSetMaxFeatures(k: i32, buf: usize): void {
  gIfWant = k;
  gIfFeat = buf;
  gIfK = 0;
}

export function iforestFit(
  X: usize,
  n: i32,
  nFeat: i32,
  nEstimators: i32,
  maxSamplesArg: i32,
  contamination: f64,
  bootstrap: i32,
  sampleBuf: usize,
  nodes: usize,
  maxNodes: i32,
  treeRoots: usize,
  tmpRoot: usize,
  outScores: usize,
  outOffset: usize,
  outMaxSamples: usize,
  outNodeCount: usize,
): i32 {
  if (n < 1 || nFeat < 1) return ERR_SHAPE;
  if (nEstimators < 1 || maxNodes < 1) return ERR_DOMAIN;
  if (contamination >= 0 && (!(contamination > 0) || contamination > 0.5)) {
    return ERR_DOMAIN;
  }

  prngSelectStream(STREAM_MODEL);

  let maxSamples = maxSamplesArg;
  if (maxSamples <= 0) {
    maxSamples = n < 256 ? n : 256;
  }
  if (maxSamples > n) maxSamples = n;
  if (maxSamples < 1) return ERR_DOMAIN;
  i32Store(outMaxSamples, 0, maxSamples);

  const maxDepth = ceilLog2(maxSamples);
  const cMax = averagePathLength(maxSamples);

  let cursor = 0;
  for (let t = 0; t < nEstimators; t++) {
    // Draw subsample into sampleBuf[0..maxSamples)
    if (bootstrap != 0) {
      for (let i = 0; i < maxSamples; i++) {
        i32Store(sampleBuf, i, i32(prngNextBounded(u64(n))));
      }
    } else {
      for (let i = 0; i < n; i++) i32Store(sampleBuf, i, i);
      // Partial Fisher–Yates for first maxSamples
      for (let i = 0; i < maxSamples; i++) {
        const j = i + i32(prngNextBounded(u64(n - i)));
        const tmp = i32Load(sampleBuf, i);
        i32Store(sampleBuf, i, i32Load(sampleBuf, j));
        i32Store(sampleBuf, j, tmp);
      }
    }

    gIfK = 0;
    if (gIfWant > 0 && gIfWant < nFeat && gIfFeat != 0) {
      for (let f = 0; f < nFeat; f++) i32Store(gIfFeat, f, f);
      for (let f = 0; f < gIfWant; f++) {
        const j = f + i32(prngNextBounded(u64(nFeat - f)));
        const tmp = i32Load(gIfFeat, f);
        i32Store(gIfFeat, f, i32Load(gIfFeat, j));
        i32Store(gIfFeat, j, tmp);
      }
      gIfK = gIfWant;
    }
    const next = buildTree(
      X,
      nFeat,
      sampleBuf,
      maxSamples,
      0,
      maxDepth,
      nodes,
      cursor,
      maxNodes,
      tmpRoot,
    );
    if (next < 0) return ERR_DOMAIN;
    i32Store(treeRoots, t, i32Load(tmpRoot, 0));
    cursor = next;
  }
  i32Store(outNodeCount, 0, cursor);

  // Training score_samples (sklearn: higher = more normal)
  for (let i = 0; i < n; i++) {
    let depthSum: f64 = 0;
    for (let t = 0; t < nEstimators; t++) {
      depthSum += pathLengthOne(nodes, i32Load(treeRoots, t), X, i, nFeat);
    }
    const avgDepth = depthSum / f64(nEstimators);
    const anomaly = Math.pow(2.0, -avgDepth / cMax);
    f64Store(outScores, i, -anomaly);
  }

  let offset: f64 = -0.5;
  if (contamination >= 0) {
    // percentile of score_samples at 100*contamination
    // copy scores to sampleBuf reinterpreted as f64 scratch — use nodes tail unsafe.
    // Sort scores via simple insertion on a f64 view over sampleBuf (need n*8 bytes).
    // Host must size sampleBuf ≥ max(n*4, n*8) — we document ≥ n*8.
    for (let i = 0; i < n; i++) {
      f64Store(sampleBuf, i, f64Load(outScores, i));
    }
    // ascending sort
    for (let i = 1; i < n; i++) {
      const key = f64Load(sampleBuf, i);
      let j = i - 1;
      while (j >= 0 && f64Load(sampleBuf, j) > key) {
        f64Store(sampleBuf, j + 1, f64Load(sampleBuf, j));
        j--;
      }
      f64Store(sampleBuf, j + 1, key);
    }
    // numpy percentile linear (type 7-ish): index = contamination * (n-1)
    const pos = contamination * f64(n - 1);
    const lo = i32(Math.floor(pos));
    const hi = lo + 1 < n ? lo + 1 : lo;
    const frac = pos - f64(lo);
    offset =
      f64Load(sampleBuf, lo) * (1.0 - frac) + f64Load(sampleBuf, hi) * frac;
  }
  f64Store(outOffset, 0, offset);
  return OK;
}

/**
 * score_samples / decision / predict for new rows.
 * outScores: m f64 (sklearn score_samples).
 * outDecision: m f64 (score − offset).
 * outPred: m i32 (+1 inlier / −1 outlier).
 */
export function iforestScore(
  X: usize,
  m: i32,
  nFeat: i32,
  nEstimators: i32,
  maxSamples: i32,
  offset: f64,
  nodes: usize,
  treeRoots: usize,
  outScores: usize,
  outDecision: usize,
  outPred: usize,
): i32 {
  if (m < 0 || nFeat < 1 || nEstimators < 1 || maxSamples < 1) return ERR_SHAPE;
  const cMax = averagePathLength(maxSamples);
  for (let i = 0; i < m; i++) {
    let depthSum: f64 = 0;
    for (let t = 0; t < nEstimators; t++) {
      depthSum += pathLengthOne(nodes, i32Load(treeRoots, t), X, i, nFeat);
    }
    const avgDepth = depthSum / f64(nEstimators);
    const anomaly = Math.pow(2.0, -avgDepth / cMax);
    const score = -anomaly;
    f64Store(outScores, i, score);
    const dec = score - offset;
    f64Store(outDecision, i, dec);
    i32Store(outPred, i, dec < 0 ? -1 : 1);
  }
  return OK;
}
