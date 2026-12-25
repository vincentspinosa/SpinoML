/**
 * DBSCAN clustering (A-DB).
 * Reference: sklearn.cluster.DBSCAN 1.10.0.
 * Factory: eps=0.5, min_samples=5, metric=euclidean, algorithm=brute
 * (ball_tree/kd_tree/auto deferred — brute only this slice).
 *
 * Labels: −1 noise; 0..C−1 clusters in discovery order (sample index order,
 * core-point BFS expansion — matches sklearn `_dbscan_inner`).
 * Neighbor count includes the point itself (radius neighborhood).
 */

import { f64Load, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, pairwiseDistance } from "./kernels";

export const DBSCAN_METRIC_EUCLIDEAN: i32 = 0;
export const DBSCAN_METRIC_MANHATTAN: i32 = 1;
export const DBSCAN_METRIC_MINKOWSKI: i32 = 2;

/**
 * Fit DBSCAN.
 * neigh: n×n i32 adjacency (1 if dist≤eps, else 0); diagonal set to 1.
 * counts: n i32 neighbor counts (incl. self).
 * isCore: n i32.
 * stack: n i32 BFS scratch.
 * outLabels: n i32 (−1 noise).
 * outCoreSampleMask: n i32 (1 if core).
 */
export function dbscanFit(
  X: usize,
  n: i32,
  nFeat: i32,
  eps: f64,
  minSamples: i32,
  metric: i32,
  p: f64,
  neigh: usize,
  counts: usize,
  isCore: usize,
  stack: usize,
  distTmp: usize,
  outLabels: usize,
  outCoreSampleMask: usize,
): i32 {
  if (n < 1 || nFeat < 1) return ERR_SHAPE;
  if (!(eps >= 0) || minSamples < 1) return ERR_DOMAIN;
  if (metric < 0 || metric > 2) return ERR_DOMAIN;

  // Build neighborhood graph
  for (let i = 0; i < n; i++) {
    i32Store(neigh, i * n + i, 1);
    let cnt: i32 = 1;
    for (let j = i + 1; j < n; j++) {
      const a = X + usize(i * nFeat) * 8;
      const b = X + usize(j * nFeat) * 8;
      const rc = pairwiseDistance(a, b, nFeat, metric, p, distTmp);
      if (rc != OK) return rc;
      const d = f64Load(distTmp, 0);
      const inside: i32 = d <= eps ? 1 : 0;
      i32Store(neigh, i * n + j, inside);
      i32Store(neigh, j * n + i, inside);
      if (inside != 0) {
        cnt++;
        // j's count filled in its own pass; accumulate via second loop below
      }
    }
    i32Store(counts, i, 0); // reset; fill properly next
  }
  for (let i = 0; i < n; i++) {
    let cnt: i32 = 0;
    for (let j = 0; j < n; j++) {
      if (i32Load(neigh, i * n + j) != 0) cnt++;
    }
    i32Store(counts, i, cnt);
    const core: i32 = cnt >= minSamples ? 1 : 0;
    i32Store(isCore, i, core);
    i32Store(outCoreSampleMask, i, core);
    i32Store(outLabels, i, -1);
  }

  let labelNum: i32 = 0;
  for (let i = 0; i < n; i++) {
    if (i32Load(outLabels, i) != -1) continue;
    if (i32Load(isCore, i) == 0) continue;

    i32Store(outLabels, i, labelNum);
    let top: i32 = 0;
    i32Store(stack, top, i);
    top++;

    while (top > 0) {
      top--;
      const j = i32Load(stack, top);
      for (let nb = 0; nb < n; nb++) {
        if (i32Load(neigh, j * n + nb) == 0) continue;
        if (i32Load(outLabels, nb) != -1) continue;
        i32Store(outLabels, nb, labelNum);
        if (i32Load(isCore, nb) != 0) {
          i32Store(stack, top, nb);
          top++;
        }
      }
    }
    labelNum++;
  }
  return OK;
}
