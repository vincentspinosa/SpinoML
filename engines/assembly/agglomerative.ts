/**
 * Agglomerative clustering (A-AG).
 * Reference: sklearn.cluster.AgglomerativeClustering 1.10.0.
 *
 * Factory: n_clusters=2, linkage=ward, metric=euclidean, connectivity=none|kneighbors.
 * Linkages: ward (Euclidean / squared), complete, average, single.
 *
 * Connectivity (structured clustering — sklearn `linkage_tree` / `ward_tree`):
 * - Host mask (n×n i32) or Wasm k-NN graph (include_self=false, then A←A∨Aᵀ)
 * - Symmetrize; if >1 connected component, bridge each component pair via closest
 *   sample pair (sklearn `_fix_connected_components`, mode=connectivity)
 * - Only connectivity edges carry distances; on merge, neighbor dicts combine with
 *   max (complete), size-weighted average (average), or min (single); ward uses
 *   moment inertia on the live adjacency (not full Lance–Williams)
 * - Adjacency unions on merge
 *
 * Unconstrained (`useConnectivity=0`): full n×n Lance–Williams (prior A-AG).
 *
 * Deferred: precomputed affinity; callable connectivity; non-Euclidean metrics.
 * No JS numerical fallback.
 *
 * linkage: 0=ward, 1=complete, 2=average, 3=single
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";

export const LINKAGE_WARD: i32 = 0;
export const LINKAGE_COMPLETE: i32 = 1;
export const LINKAGE_AVERAGE: i32 = 2;
export const LINKAGE_SINGLE: i32 = 3;

function sqEuclidRow(X: usize, nFeat: i32, a: i32, b: i32): f64 {
  let sum: f64 = 0;
  for (let j = 0; j < nFeat; j++) {
    const d = f64Load(X, a * nFeat + j) - f64Load(X, b * nFeat + j);
    sum += d * d;
  }
  return sum;
}

/** Symmetrize connectivity (OR); clear diagonal. */
function symmetrizeConnectivity(conn: usize, n: i32): void {
  for (let i = 0; i < n; i++) {
    i32Store(conn, i * n + i, 0);
    for (let j = i + 1; j < n; j++) {
      const a = i32Load(conn, i * n + j);
      const b = i32Load(conn, j * n + i);
      const v = a != 0 || b != 0 ? 1 : 0;
      i32Store(conn, i * n + j, v);
      i32Store(conn, j * n + i, v);
    }
  }
}

/**
 * Connected components via DFS. Writes labels into `comp` (n i32).
 * Returns number of components.
 */
function labelComponents(conn: usize, n: i32, comp: usize, stack: usize): i32 {
  for (let i = 0; i < n; i++) i32Store(comp, i, -1);
  let nComp = 0;
  for (let s = 0; s < n; s++) {
    if (i32Load(comp, s) >= 0) continue;
    let sp = 0;
    i32Store(stack, sp++, s);
    i32Store(comp, s, nComp);
    while (sp > 0) {
      const u = i32Load(stack, --sp);
      for (let v = 0; v < n; v++) {
        if (i32Load(conn, u * n + v) == 0) continue;
        if (i32Load(comp, v) >= 0) continue;
        i32Store(comp, v, nComp);
        i32Store(stack, sp++, v);
      }
    }
    nComp++;
  }
  return nComp;
}

/**
 * sklearn `_fix_connected_components` mode=connectivity:
 * for every component pair (i,j), add edge between closest sample pair.
 */
function fixConnectedComponents(
  X: usize,
  n: i32,
  nFeat: i32,
  conn: usize,
  comp: usize,
  stack: usize,
): void {
  const nComp = labelComponents(conn, n, comp, stack);
  if (nComp <= 1) return;

  for (let ci = 0; ci < nComp; ci++) {
    for (let cj = 0; cj < ci; cj++) {
      let bestA = -1;
      let bestB = -1;
      let bestD = Infinity;
      for (let a = 0; a < n; a++) {
        if (i32Load(comp, a) != ci) continue;
        for (let b = 0; b < n; b++) {
          if (i32Load(comp, b) != cj) continue;
          const d = sqEuclidRow(X, nFeat, a, b);
          if (d < bestD) {
            bestD = d;
            bestA = a;
            bestB = b;
          }
        }
      }
      if (bestA >= 0 && bestB >= 0) {
        i32Store(conn, bestA * n + bestB, 1);
        i32Store(conn, bestB * n + bestA, 1);
      }
    }
  }
}

/**
 * Build Euclidean k-NN connectivity (sklearn kneighbors_graph include_self=False),
 * then symmetrize A←A∨Aᵀ. Ties broken by smaller index.
 */
export function agglomerativeKNeighborsConnectivity(
  X: usize,
  n: i32,
  nFeat: i32,
  nNeighbors: i32,
  conn: usize,
  distScratch: usize,
  idxScratch: usize,
): i32 {
  if (n < 1 || nFeat < 1) return ERR_SHAPE;
  if (nNeighbors < 1 || nNeighbors >= n) return ERR_DOMAIN;

  for (let i = 0; i < n * n; i++) i32Store(conn, i, 0);

  for (let i = 0; i < n; i++) {
    let nCand = 0;
    for (let j = 0; j < n; j++) {
      if (j == i) continue;
      f64Store(distScratch, nCand, sqEuclidRow(X, nFeat, i, j));
      i32Store(idxScratch, nCand, j);
      nCand++;
    }
    // Insertion sort by (dist, index)
    for (let a = 1; a < nCand; a++) {
      const keyD = f64Load(distScratch, a);
      const keyJ = i32Load(idxScratch, a);
      let b = a - 1;
      while (
        b >= 0 &&
        (f64Load(distScratch, b) > keyD ||
          (f64Load(distScratch, b) == keyD && i32Load(idxScratch, b) > keyJ))
      ) {
        f64Store(distScratch, b + 1, f64Load(distScratch, b));
        i32Store(idxScratch, b + 1, i32Load(idxScratch, b));
        b--;
      }
      f64Store(distScratch, b + 1, keyD);
      i32Store(idxScratch, b + 1, keyJ);
    }
    for (let k = 0; k < nNeighbors; k++) {
      const j = i32Load(idxScratch, k);
      i32Store(conn, i * n + j, 1);
    }
  }
  symmetrizeConnectivity(conn, n);
  return OK;
}

/** Ward inertia between two active clusters using moment sums. */
function wardInertia(
  moments: usize,
  size: usize,
  nFeat: i32,
  a: i32,
  b: i32,
): f64 {
  const na = f64(i32Load(size, a));
  const nb = f64(i32Load(size, b));
  let pa: f64 = 0;
  for (let j = 0; j < nFeat; j++) {
    const da =
      f64Load(moments, a * nFeat + j) / na -
      f64Load(moments, b * nFeat + j) / nb;
    pa += da * da;
  }
  return pa * ((na * nb) / (na + nb));
}

/**
 * Fit agglomerative clustering.
 * dist: n×n working matrix (host-allocated, overwritten).
 * size / parent / active: n i32.
 * connectivity: n×n i32 adjacency when useConnectivity≠0 (mutated: symmetrized,
 * completed, then used as live cluster adjacency). 0 if unused.
 * compScratch / stackScratch: n i32 each when useConnectivity≠0 (else 0).
 * moments: n×nFeat f64 feature sums when useConnectivity≠0 and linkage=ward
 * (else 0).
 */
// ── Distance for non-Ward linkages (sklearn metric): 0 euclidean, 1 manhattan, 2 cosine ─
let gAggMetric: i32 = 0;

export function agglomerativeSetMetric(m: i32): i32 {
  if (m < 0 || m > 2) return ERR_DOMAIN;
  gAggMetric = m;
  return OK;
}

function pairDist(X: usize, nFeat: i32, i: i32, j: i32): f64 {
  if (gAggMetric == 0) return Math.sqrt(sqEuclidRow(X, nFeat, i, j));
  if (gAggMetric == 1) {
    let s: f64 = 0;
    for (let k = 0; k < nFeat; k++) s += abs(f64Load(X, i * nFeat + k) - f64Load(X, j * nFeat + k));
    return s;
  }
  let dotv: f64 = 0;
  let na: f64 = 0;
  let nb: f64 = 0;
  for (let k = 0; k < nFeat; k++) {
    const a = f64Load(X, i * nFeat + k);
    const b = f64Load(X, j * nFeat + k);
    dotv += a * b;
    na += a * a;
    nb += b * b;
  }
  if (na == 0 || nb == 0) return 1.0;
  return 1.0 - dotv / (Math.sqrt(na) * Math.sqrt(nb));
}

/**
 * Cophenetic correlation (scipy cophenet): Pearson correlation between the
 * pairwise distances (metric 0/1/2 as above) and the merge heights at which
 * each pair joins. children: (n−1)×2 sklearn ids (leaf < n, merge k = n+k),
 * heights: n−1. scratch: 4n i32 (member lists) + n(n−1)/2 f64.
 */
export function cophenetCorrelation(X: usize, n: i32, nFeat: i32, metric: i32, children: usize, heights: usize, scratch: usize, out: usize): i32 {
  if (n < 3) return ERR_SHAPE;
  if (metric < 0 || metric > 2) return ERR_DOMAIN;
  const head = scratch; // 2n i32: first leaf of node
  const tail = head + usize(2 * n) * 4; // 2n i32: last leaf (append)
  const nxt = tail + usize(2 * n) * 4; // n i32: next leaf in list
  const coph = nxt + usize(n) * 4; // condensed f64
  const coph8 = (coph + 7) & ~(<usize>7);
  for (let i = 0; i < n; i++) {
    i32Store(head, i, i);
    i32Store(tail, i, i);
    i32Store(nxt, i, -1);
  }
  for (let k = 0; k < n - 1; k++) {
    const a = i32Load(children, 2 * k);
    const b = i32Load(children, 2 * k + 1);
    if (a < 0 || b < 0 || a >= n + k || b >= n + k) return ERR_SHAPE;
    const h = f64Load(heights, k);
    for (let i = i32Load(head, a); i >= 0; i = i32Load(nxt, i)) {
      for (let j = i32Load(head, b); j >= 0; j = i32Load(nxt, j)) {
        const lo = i < j ? i : j;
        const hi = i < j ? j : i;
        f64Store(coph8, lo * n - (lo * (lo + 1)) / 2 + (hi - lo - 1), h);
      }
    }
    // Concatenate lists into node n+k.
    i32Store(nxt, i32Load(tail, a), i32Load(head, b));
    i32Store(head, n + k, i32Load(head, a));
    i32Store(tail, n + k, i32Load(tail, b));
  }
  const saved = gAggMetric;
  gAggMetric = metric;
  let sx: f64 = 0;
  let sy: f64 = 0;
  let sxx: f64 = 0;
  let syy: f64 = 0;
  let sxy: f64 = 0;
  let cnt: f64 = 0;
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const d = pairDist(X, nFeat, i, j);
      const c = f64Load(coph8, i * n - (i * (i + 1)) / 2 + (j - i - 1));
      sx += d;
      sy += c;
      sxx += d * d;
      syy += c * c;
      sxy += d * c;
      cnt += 1;
    }
  }
  gAggMetric = saved;
  const cov = sxy - (sx * sy) / cnt;
  const vx = sxx - (sx * sx) / cnt;
  const vy = syy - (sy * sy) / cnt;
  if (!(vx > 0) || !(vy > 0)) return ERR_DOMAIN;
  f64Store(out, 0, cov / Math.sqrt(vx * vy));
  return OK;
}

export function agglomerativeFit(
  X: usize,
  n: i32,
  nFeat: i32,
  nClusters: i32,
  linkage: i32,
  useThreshold: i32,
  distanceThreshold: f64,
  useConnectivity: i32,
  connectivity: usize,
  compScratch: usize,
  stackScratch: usize,
  moments: usize,
  dist: usize,
  size: usize,
  parent: usize,
  active: usize,
  outLabels: usize,
  outChildren: usize,
  outDistances: usize,
): i32 {
  if (n < 1 || nFeat < 1) return ERR_SHAPE;
  if (linkage < 0 || linkage > 3) return ERR_DOMAIN;
  if (linkage == LINKAGE_WARD && gAggMetric != 0) return ERR_DOMAIN;
  if (useThreshold == 0) {
    if (nClusters < 1 || nClusters > n) return ERR_DOMAIN;
  } else {
    if (!(distanceThreshold >= 0)) return ERR_DOMAIN;
  }
  if (useConnectivity != 0) {
    if (connectivity == 0 || compScratch == 0 || stackScratch == 0) {
      return ERR_DOMAIN;
    }
    if (linkage == LINKAGE_WARD && moments == 0) return ERR_DOMAIN;
    symmetrizeConnectivity(connectivity, n);
    fixConnectedComponents(X, n, nFeat, connectivity, compScratch, stackScratch);
  }

  for (let i = 0; i < n; i++) {
    i32Store(size, i, 1);
    i32Store(parent, i, i);
    i32Store(active, i, 1);
  }

  if (useConnectivity != 0) {
    // Structured path: distances only on connectivity edges (sklearn).
    if (linkage == LINKAGE_WARD) {
      for (let i = 0; i < n; i++) {
        for (let j = 0; j < nFeat; j++) {
          f64Store(moments, i * nFeat + j, f64Load(X, i * nFeat + j));
        }
      }
    } else {
      for (let i = 0; i < n; i++) {
        f64Store(dist, i * n + i, 0);
        for (let j = i + 1; j < n; j++) {
          if (i32Load(connectivity, i * n + j) == 0) {
            f64Store(dist, i * n + j, Infinity);
            f64Store(dist, j * n + i, Infinity);
          } else {
            const d = pairDist(X, nFeat, i, j);
            f64Store(dist, i * n + j, d);
            f64Store(dist, j * n + i, d);
          }
        }
      }
    }
  } else {
    // Unconstrained Lance–Williams on full matrix.
    for (let i = 0; i < n; i++) {
      f64Store(dist, i * n + i, 0);
      for (let j = i + 1; j < n; j++) {
        let d: f64;
        if (linkage == LINKAGE_WARD) {
          d = sqEuclidRow(X, nFeat, i, j); // squared
        } else {
          d = pairDist(X, nFeat, i, j);
        }
        f64Store(dist, i * n + j, d);
        f64Store(dist, j * n + i, d);
      }
    }
  }

  let nActive = n;
  let mergeIdx = 0;
  const target = useThreshold != 0 ? 1 : nClusters;

  while (nActive > target) {
    let bestI = -1;
    let bestJ = -1;
    let bestD: f64 = Infinity;

    if (useConnectivity != 0 && linkage == LINKAGE_WARD) {
      for (let i = 0; i < n; i++) {
        if (i32Load(active, i) == 0) continue;
        for (let j = i + 1; j < n; j++) {
          if (i32Load(active, j) == 0) continue;
          if (i32Load(connectivity, i * n + j) == 0) continue;
          const d = wardInertia(moments, size, nFeat, i, j);
          if (d < bestD) {
            bestD = d;
            bestI = i;
            bestJ = j;
          }
        }
      }
    } else {
      for (let i = 0; i < n; i++) {
        if (i32Load(active, i) == 0) continue;
        for (let j = i + 1; j < n; j++) {
          if (i32Load(active, j) == 0) continue;
          if (useConnectivity != 0 && i32Load(connectivity, i * n + j) == 0) {
            continue;
          }
          const d = f64Load(dist, i * n + j);
          if (d < bestD) {
            bestD = d;
            bestI = i;
            bestJ = j;
          }
        }
      }
    }
    if (bestI < 0) return ERR_DOMAIN;

    // Ward threshold / reported distances:
    // - unconstrained LW stores squared Euclidean → sqrt(bestD)
    // - structured stores ward inertia → sklearn return_distance uses sqrt(2*I)
    let reported: f64 = bestD;
    if (linkage == LINKAGE_WARD) {
      reported =
        useConnectivity != 0 ? Math.sqrt(2.0 * bestD) : Math.sqrt(bestD);
    }
    if (useThreshold != 0 && reported > distanceThreshold) break;

    if (outChildren != 0) {
      i32Store(outChildren, mergeIdx * 2, bestI);
      i32Store(outChildren, mergeIdx * 2 + 1, bestJ);
    }
    if (outDistances != 0) {
      f64Store(outDistances, mergeIdx, reported);
    }
    mergeIdx++;

    const ni = i32Load(size, bestI);
    const nj = i32Load(size, bestJ);

    if (useConnectivity != 0) {
      if (linkage == LINKAGE_WARD) {
        // Union adjacency; moments accumulate; inertia recomputed on demand.
        for (let k = 0; k < n; k++) {
          if (k == bestI || k == bestJ) continue;
          if (i32Load(active, k) == 0) continue;
          if (i32Load(connectivity, bestJ * n + k) != 0) {
            i32Store(connectivity, bestI * n + k, 1);
            i32Store(connectivity, k * n + bestI, 1);
          }
        }
        for (let j = 0; j < nFeat; j++) {
          f64Store(
            moments,
            bestI * nFeat + j,
            f64Load(moments, bestI * nFeat + j) +
              f64Load(moments, bestJ * nFeat + j),
          );
        }
      } else {
        // Edge-dict merge (sklearn max_merge / average_merge / min).
        for (let k = 0; k < n; k++) {
          if (k == bestI || k == bestJ) continue;
          if (i32Load(active, k) == 0) continue;
          const hasI = i32Load(connectivity, bestI * n + k) != 0;
          const hasJ = i32Load(connectivity, bestJ * n + k) != 0;
          if (!hasI && !hasJ) continue;
          const dik = hasI ? f64Load(dist, bestI * n + k) : 0;
          const djk = hasJ ? f64Load(dist, bestJ * n + k) : 0;
          let dnew: f64;
          if (linkage == LINKAGE_SINGLE) {
            if (hasI && hasJ) dnew = dik < djk ? dik : djk;
            else if (hasI) dnew = dik;
            else dnew = djk;
          } else if (linkage == LINKAGE_COMPLETE) {
            if (hasI && hasJ) dnew = dik > djk ? dik : djk;
            else if (hasI) dnew = dik;
            else dnew = djk;
          } else {
            // average
            if (hasI && hasJ) {
              dnew = (f64(ni) * dik + f64(nj) * djk) / f64(ni + nj);
            } else if (hasI) dnew = dik;
            else dnew = djk;
          }
          f64Store(dist, bestI * n + k, dnew);
          f64Store(dist, k * n + bestI, dnew);
          i32Store(connectivity, bestI * n + k, 1);
          i32Store(connectivity, k * n + bestI, 1);
        }
      }
      for (let k = 0; k < n; k++) {
        i32Store(connectivity, bestJ * n + k, 0);
        i32Store(connectivity, k * n + bestJ, 0);
      }
    } else {
      // Full Lance–Williams update for all active k.
      for (let k = 0; k < n; k++) {
        if (k == bestI || k == bestJ) continue;
        if (i32Load(active, k) == 0) continue;
        const dik = f64Load(dist, bestI * n + k);
        const djk = f64Load(dist, bestJ * n + k);
        const dij = bestD;
        let dnew: f64;
        if (linkage == LINKAGE_SINGLE) {
          dnew = dik < djk ? dik : djk;
        } else if (linkage == LINKAGE_COMPLETE) {
          dnew = dik > djk ? dik : djk;
        } else if (linkage == LINKAGE_AVERAGE) {
          dnew = (f64(ni) * dik + f64(nj) * djk) / f64(ni + nj);
        } else {
          const nk = i32Load(size, k);
          dnew =
            (f64(ni + nk) * dik + f64(nj + nk) * djk - f64(nk) * dij) /
            f64(ni + nj + nk);
          if (dnew < 0) dnew = 0;
        }
        f64Store(dist, bestI * n + k, dnew);
        f64Store(dist, k * n + bestI, dnew);
      }
    }

    i32Store(size, bestI, ni + nj);
    i32Store(active, bestJ, 0);
    i32Store(parent, bestJ, bestI);
    nActive--;
  }

  for (let i = 0; i < n; i++) {
    let p = i;
    while (i32Load(parent, p) != p) p = i32Load(parent, p);
    let x = i;
    while (i32Load(parent, x) != x) {
      const next = i32Load(parent, x);
      i32Store(parent, x, p);
      x = next;
    }
  }

  const remap = active;
  for (let i = 0; i < n; i++) i32Store(remap, i, -1);
  let nextLab = 0;
  for (let i = 0; i < n; i++) {
    const r = i32Load(parent, i);
    if (i32Load(remap, r) < 0) {
      i32Store(remap, r, nextLab);
      nextLab++;
    }
    i32Store(outLabels, i, i32Load(remap, r));
  }
  return OK;
}
