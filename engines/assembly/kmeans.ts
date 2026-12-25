/**
 * K-Means clustering — Lloyd (A-KM).
 * Reference: sklearn.cluster.KMeans (_kmeans_single_lloyd).
 *
 * Factory: n_clusters=8, init=k-means++, n_init=auto, max_iter=300, tol=1e-4
 * (× mean feature population variance), algorithm=lloyd, seed 0.
 *
 * Elkan was removed (Audit 5, M-D4): it is an exact acceleration of Lloyd and
 * produced identical clusterings.
 *
 * Deferred: sample_weight; sklearn RandomState identity for init.
 * PRNG stream: model (id 2). Host seeds before fit. No JS numerical fallback.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN } from "./kernels";
import {
  prngUseStream,
  prngNextF64,
  prngNextBounded,
  STREAM_MODEL,
} from "./prng";

export const KMEANS_INIT_KMEANS_PP: i32 = 0;
export const KMEANS_INIT_RANDOM: i32 = 1;
export const KMEANS_INIT_GIVEN: i32 = 2;

export const KMEANS_ALG_LLOYD: i32 = 0;

function sqEuclid(a: usize, b: usize, dim: i32): f64 {
  let sum: f64 = 0;
  for (let j = 0; j < dim; j++) {
    const d = f64Load(a, j) - f64Load(b, j);
    sum += d * d;
  }
  return sum;
}

function meanFeatureVariance(X: usize, m: i32, n: i32): f64 {
  let meanVar: f64 = 0;
  for (let j = 0; j < n; j++) {
    let s: f64 = 0;
    for (let i = 0; i < m; i++) s += f64Load(X, i * n + j);
    const mu = s / f64(m);
    let v: f64 = 0;
    for (let i = 0; i < m; i++) {
      const d = f64Load(X, i * n + j) - mu;
      v += d * d;
    }
    meanVar += v / f64(m);
  }
  return meanVar / f64(n);
}

function initRandomCenters(
  X: usize,
  m: i32,
  n: i32,
  k: i32,
  centers: usize,
  idxBuf: usize,
): i32 {
  for (let c = 0; c < k; c++) {
    let idx: i32 = 0;
    let ok = false;
    for (let attempt = 0; attempt < m * 8 && !ok; attempt++) {
      idx = i32(prngNextBounded(u64(m)));
      ok = true;
      for (let p = 0; p < c; p++) {
        if (i32Load(idxBuf, p) == idx) {
          ok = false;
          break;
        }
      }
    }
    if (!ok) return ERR_DOMAIN;
    i32Store(idxBuf, c, idx);
    for (let j = 0; j < n; j++) {
      f64Store(centers, c * n + j, f64Load(X, idx * n + j));
    }
  }
  return OK;
}

function initKMeansPlusPlus(
  X: usize,
  m: i32,
  n: i32,
  k: i32,
  centers: usize,
  distScratch: usize,
): i32 {
  const first = i32(prngNextBounded(u64(m)));
  for (let j = 0; j < n; j++) {
    f64Store(centers, j, f64Load(X, first * n + j));
  }
  for (let i = 0; i < m; i++) {
    f64Store(distScratch, i, sqEuclid(X + usize(i * n) * 8, centers, n));
  }
  for (let c = 1; c < k; c++) {
    let sum: f64 = 0;
    for (let i = 0; i < m; i++) sum += f64Load(distScratch, i);
    let chosen = m - 1;
    if (sum == 0) {
      for (let i = 0; i < m; i++) {
        let taken = false;
        for (let p = 0; p < c; p++) {
          if (
            sqEuclid(X + usize(i * n) * 8, centers + usize(p * n) * 8, n) == 0
          ) {
            taken = true;
            break;
          }
        }
        if (!taken) {
          chosen = i;
          break;
        }
      }
    } else {
      const r = prngNextF64() * sum;
      let acc: f64 = 0;
      for (let i = 0; i < m; i++) {
        acc += f64Load(distScratch, i);
        if (acc >= r) {
          chosen = i;
          break;
        }
      }
    }
    for (let j = 0; j < n; j++) {
      f64Store(centers, c * n + j, f64Load(X, chosen * n + j));
    }
    const newC = centers + usize(c * n) * 8;
    for (let i = 0; i < m; i++) {
      const d = sqEuclid(X + usize(i * n) * 8, newC, n);
      if (d < f64Load(distScratch, i)) f64Store(distScratch, i, d);
    }
  }
  return OK;
}

function assignLabels(
  X: usize,
  m: i32,
  n: i32,
  k: i32,
  centers: usize,
  labels: usize,
): f64 {
  let inertia: f64 = 0;
  for (let i = 0; i < m; i++) {
    let best = 0;
    let bestD = sqEuclid(X + usize(i * n) * 8, centers, n);
    for (let c = 1; c < k; c++) {
      const d = sqEuclid(X + usize(i * n) * 8, centers + usize(c * n) * 8, n);
      if (d < bestD) {
        bestD = d;
        best = c;
      }
    }
    i32Store(labels, i, best);
    inertia += bestD;
  }
  return inertia;
}

function updateCenters(
  X: usize,
  m: i32,
  n: i32,
  k: i32,
  labels: usize,
  centers: usize,
  counts: usize,
): void {
  for (let c = 0; c < k; c++) {
    i32Store(counts, c, 0);
    for (let j = 0; j < n; j++) f64Store(centers, c * n + j, 0);
  }
  for (let i = 0; i < m; i++) {
    const lab = i32Load(labels, i);
    i32Store(counts, lab, i32Load(counts, lab) + 1);
    for (let j = 0; j < n; j++) {
      const idx = lab * n + j;
      f64Store(centers, idx, f64Load(centers, idx) + f64Load(X, i * n + j));
    }
  }
  for (let c = 0; c < k; c++) {
    const cnt = i32Load(counts, c);
    if (cnt > 0) {
      for (let j = 0; j < n; j++) {
        const idx = c * n + j;
        f64Store(centers, idx, f64Load(centers, idx) / f64(cnt));
      }
    }
  }
}

function relocateEmpty(
  X: usize,
  m: i32,
  n: i32,
  k: i32,
  centers: usize,
  labels: usize,
  counts: usize,
): void {
  for (let c = 0; c < k; c++) {
    if (i32Load(counts, c) > 0) continue;
    let far = 0;
    let farD: f64 = -1;
    for (let i = 0; i < m; i++) {
      const lab = i32Load(labels, i);
      const d = sqEuclid(
        X + usize(i * n) * 8,
        centers + usize(lab * n) * 8,
        n,
      );
      if (d > farD) {
        farD = d;
        far = i;
      }
    }
    for (let j = 0; j < n; j++) {
      f64Store(centers, c * n + j, f64Load(X, far * n + j));
    }
    i32Store(counts, c, 1);
  }
}

function kmeansLloydOnce(
  X: usize,
  m: i32,
  n: i32,
  k: i32,
  initMethod: i32,
  maxIter: i32,
  tolScaled: f64,
  scratch: usize,
  centers: usize,
  labels: usize,
  outNIter: usize,
): f64 {
  const distScratch = scratch;
  const counts = distScratch + usize(m) * 8;
  const oldCenters = counts + usize(k) * 4;
  const idxBuf = oldCenters + usize(k * n) * 8;

  if (initMethod == KMEANS_INIT_KMEANS_PP) {
    initKMeansPlusPlus(X, m, n, k, centers, distScratch);
  } else if (initMethod == KMEANS_INIT_RANDOM) {
    const rc = initRandomCenters(X, m, n, k, centers, idxBuf);
    if (rc != OK) return Infinity;
  }
  // INIT_GIVEN: centers already filled by host

  let nIter = 0;
  let inertia: f64 = 0;
  for (let iter = 0; iter < maxIter; iter++) {
    nIter = iter + 1;
    for (let c = 0; c < k * n; c++) {
      f64Store(oldCenters, c, f64Load(centers, c));
    }
    inertia = assignLabels(X, m, n, k, centers, labels);
    updateCenters(X, m, n, k, labels, centers, counts);
    relocateEmpty(X, m, n, k, centers, labels, counts);

    let shift: f64 = 0;
    for (let c = 0; c < k * n; c++) {
      const d = f64Load(centers, c) - f64Load(oldCenters, c);
      shift += d * d;
    }
    if (shift <= tolScaled) break;
  }
  inertia = assignLabels(X, m, n, k, centers, labels);
  f64Store(outNIter, 0, f64(nIter));
  return inertia;
}

/**
 * Fit K-Means (Lloyd).
 * algorithm: 0=lloyd (only accepted value; kept in the signature for ABI stability).
 * scratch bytes — host allocates generously; see kmeans-api.
 */
export function kmeansFit(
  X: usize,
  m: i32,
  n: i32,
  k: i32,
  initMethod: i32,
  nInit: i32,
  maxIter: i32,
  tol: f64,
  algorithm: i32,
  scratch: usize,
  outCenters: usize,
  outLabels: usize,
  outInertia: usize,
  outNIter: usize,
): i32 {
  if (m < 1 || n < 1 || k < 1) return ERR_SHAPE;
  if (k > m) return ERR_DOMAIN;
  if (maxIter < 1 || !(tol >= 0)) return ERR_DOMAIN;
  if (algorithm != KMEANS_ALG_LLOYD) return ERR_DOMAIN;
  if (
    initMethod != KMEANS_INIT_KMEANS_PP &&
    initMethod != KMEANS_INIT_RANDOM &&
    initMethod != KMEANS_INIT_GIVEN
  ) {
    return ERR_DOMAIN;
  }

  // Continue the model stream (it starts afresh after seeding): a caller fitting k-means several times —
  // a Gaussian mixture's k-means initialisation, once per nInit trial — gets different starts each time
  // (restarting the stream here gave every trial the same start, so nInit had no effect).
  prngUseStream(STREAM_MODEL);

  let runs = nInit;
  if (runs <= 0) {
    runs = initMethod == KMEANS_INIT_KMEANS_PP || initMethod == KMEANS_INIT_GIVEN
      ? 1
      : 10;
  }

  const tolScaled = tol * meanFeatureVariance(X, m, n);

  const trialC = scratch;
  const trialL = trialC + usize(k * n) * 8;
  const onceScratch = trialL + usize(m) * 4;
  // nIterTmp after onceScratch — leave enough room; host sizes scratch
  const nIterTmp =
    onceScratch +
    usize(m + k * n + k * k + m * k + 8 * k + 8) * 8 +
    usize(m + 2 * k) * 4;

  // For INIT_GIVEN, seed trialC from outCenters (host prefilled)
  if (initMethod == KMEANS_INIT_GIVEN) {
    for (let i = 0; i < k * n; i++) {
      f64Store(trialC, i, f64Load(outCenters, i));
    }
  }

  let bestInertia: f64 = Infinity;
  let bestIter: f64 = 0;
  for (let r = 0; r < runs; r++) {
    if (initMethod == KMEANS_INIT_GIVEN && r > 0) break;
    if (initMethod == KMEANS_INIT_GIVEN) {
      for (let i = 0; i < k * n; i++) {
        f64Store(trialC, i, f64Load(outCenters, i));
      }
    }
    const inertia = kmeansLloydOnce(
      X,
      m,
      n,
      k,
      initMethod,
      maxIter,
      tolScaled,
      onceScratch,
      trialC,
      trialL,
      nIterTmp,
    );
    if (inertia < bestInertia) {
      bestInertia = inertia;
      bestIter = f64Load(nIterTmp, 0);
      for (let i = 0; i < k * n; i++) {
        f64Store(outCenters, i, f64Load(trialC, i));
      }
      for (let i = 0; i < m; i++) {
        i32Store(outLabels, i, i32Load(trialL, i));
      }
    }
  }
  f64Store(outInertia, 0, bestInertia);
  f64Store(outNIter, 0, bestIter);
  return OK;
}

export function kmeansPredict(
  X: usize,
  m: i32,
  n: i32,
  k: i32,
  centers: usize,
  outLabels: usize,
): i32 {
  if (m < 0 || n < 1 || k < 1) return ERR_SHAPE;
  assignLabels(X, m, n, k, centers, outLabels);
  return OK;
}
