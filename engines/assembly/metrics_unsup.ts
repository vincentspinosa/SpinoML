/**
 * Unsupervised / clustering / PCA / anomaly metric kernels (MET-06…MET-08).
 * Definitions follow the decision register / scikit-learn 1.10.0.
 * All arithmetic is binary64 in Wasm — no host math fallback.
 */

import { f64Load, f64Store, i32Load, i32Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, ERR_EMPTY, pairwiseDistance } from "./kernels";
import { ERR_UNDEFINED } from "./metrics";

@inline
function i32At(ptr: usize, index: i32): i32 {
  return i32Load(ptr + usize(index) * 4, 0);
}

@inline
function setI32(ptr: usize, index: i32, v: i32): void {
  i32Store(ptr + usize(index) * 4, 0, v);
}

@inline
function rowPtr(X: usize, i: i32, nFeat: i32): usize {
  return X + usize(i) * usize(nFeat) * 8;
}

/** Euclidean distance between rows i and j. Scratch: 1 f64. */
function euclid(
  X: usize,
  i: i32,
  j: i32,
  nFeat: i32,
  distTmp: usize,
): f64 {
  pairwiseDistance(rowPtr(X, i, nFeat), rowPtr(X, j, nFeat), nFeat, 0, 2.0, distTmp);
  return f64Load(distTmp, 0);
}

/**
 * Remap labels (excluding noiseLabel) to 0…k−1 dense ids.
 * writes map: original→dense into remapped[i]; returns k (cluster count).
 * scratchI32 must hold ≥ n + unique room; we use a simple O(n²) unique gather.
 */
function remapClusters(
  labels: usize,
  n: i32,
  noiseLabel: i32,
  remapped: usize,
  uniqueScratch: usize,
): i32 {
  let k = 0;
  for (let i = 0; i < n; i++) {
    const lab = i32At(labels, i);
    if (lab == noiseLabel) {
      setI32(remapped, i, -1);
      continue;
    }
    let found = -1;
    for (let u = 0; u < k; u++) {
      if (i32At(uniqueScratch, u) == lab) {
        found = u;
        break;
      }
    }
    if (found < 0) {
      setI32(uniqueScratch, k, lab);
      found = k;
      k++;
    }
    setI32(remapped, i, found);
  }
  return k;
}

/**
 * Silhouette (MET-06): mean (b−a)/max(a,b) Euclidean; noise excluded.
 * Undefined for <2 clusters among non-noise or empty usable set.
 * outExcluded = noise count.
 * scratch: n i32 remapped + n i32 unique + 1 f64 dist + n f64 scores (optional unused)
 */
export function metricSilhouette(
  X: usize,
  labels: usize,
  n: i32,
  nFeat: i32,
  noiseLabel: i32,
  scratch: usize,
  outValue: usize,
  outExcluded: usize,
): i32 {
  if (n < 2 || nFeat < 1) return ERR_SHAPE;
  const remapped = scratch;
  const uniqueScratch = scratch + usize(n) * 4;
  const distTmp = scratch + usize(n) * 8;
  const k = remapClusters(labels, n, noiseLabel, remapped, uniqueScratch);
  if (k < 2) return ERR_UNDEFINED;
  // Defined for 2 ≤ clusters ≤ (clustered points) − 1 (Rousseeuw 1987; sklearn silhouette_score).
  let clustered = 0;
  for (let i = 0; i < n; i++) if (i32At(remapped, i) >= 0) clustered++;
  if (k > clustered - 1) return ERR_UNDEFINED;

  let noiseCount = 0;
  let sumS: f64 = 0;
  let used = 0;

  for (let i = 0; i < n; i++) {
    const ci = i32At(remapped, i);
    if (ci < 0) {
      noiseCount++;
      continue;
    }
    // a: mean distance to same cluster (exclude self)
    let sumA: f64 = 0;
    let nA = 0;
    for (let j = 0; j < n; j++) {
      if (j == i) continue;
      if (i32At(remapped, j) != ci) continue;
      sumA += euclid(X, i, j, nFeat, distTmp);
      nA++;
    }
    // A point alone in its cluster has s = 0 by definition (Rousseeuw 1987; sklearn), not 1.
    if (nA == 0) {
      used++;
      continue;
    }
    const a = sumA / f64(nA);

    // b: min mean distance to other clusters
    let b: f64 = Infinity;
    for (let c = 0; c < k; c++) {
      if (c == ci) continue;
      let sumB: f64 = 0;
      let nB = 0;
      for (let j = 0; j < n; j++) {
        if (i32At(remapped, j) != c) continue;
        sumB += euclid(X, i, j, nFeat, distTmp);
        nB++;
      }
      if (nB > 0) {
        const meanB = sumB / f64(nB);
        if (meanB < b) b = meanB;
      }
    }
    if (!isFinite(b)) {
      // singleton cluster with no other clusters populated — skip
      continue;
    }
    const denom = a > b ? a : b;
    const s = denom > 0 ? (b - a) / denom : 0.0;
    sumS += s;
    used++;
  }

  i32Store(outExcluded, 0, noiseCount);
  if (used == 0) return ERR_UNDEFINED;
  f64Store(outValue, 0, sumS / f64(used));
  return OK;
}

/**
 * Calinski-Harabasz variance ratio (MET-06). Undefined for one cluster.
 * scratch: remapped + unique + k*nFeat centers + k sizes + dist
 */
export function metricCalinskiHarabasz(
  X: usize,
  labels: usize,
  n: i32,
  nFeat: i32,
  noiseLabel: i32,
  scratch: usize,
  outValue: usize,
  outExcluded: usize,
): i32 {
  if (n < 2 || nFeat < 1) return ERR_SHAPE;
  const remapped = scratch;
  const uniqueScratch = scratch + usize(n) * 4;
  const k = remapClusters(labels, n, noiseLabel, remapped, uniqueScratch);
  let noiseCount = 0;
  for (let i = 0; i < n; i++) if (i32At(remapped, i) < 0) noiseCount++;
  i32Store(outExcluded, 0, noiseCount);
  const nEff = n - noiseCount;
  if (k < 2 || nEff <= k) return ERR_UNDEFINED;

  const centers = scratch + usize(n) * 8;
  const sizes = centers + usize(k * nFeat) * 8;
  // zero centers + sizes
  for (let c = 0; c < k; c++) {
    setI32(sizes, c, 0);
    for (let d = 0; d < nFeat; d++) f64Store(centers + usize(c * nFeat) * 8, d, 0);
  }
  for (let i = 0; i < n; i++) {
    const c = i32At(remapped, i);
    if (c < 0) continue;
    setI32(sizes, c, i32At(sizes, c) + 1);
    const row = rowPtr(X, i, nFeat);
    const cen = centers + usize(c * nFeat) * 8;
    for (let d = 0; d < nFeat; d++) {
      f64Store(cen, d, f64Load(cen, d) + f64Load(row, d));
    }
  }
  // global mean + finalize centers
  const globalMean = sizes + usize(k) * 4;
  for (let d = 0; d < nFeat; d++) f64Store(globalMean, d, 0);
  for (let c = 0; c < k; c++) {
    const sz = i32At(sizes, c);
    if (sz == 0) return ERR_DOMAIN;
    const cen = centers + usize(c * nFeat) * 8;
    for (let d = 0; d < nFeat; d++) {
      const v = f64Load(cen, d) / f64(sz);
      f64Store(cen, d, v);
      f64Store(globalMean, d, f64Load(globalMean, d) + v * f64(sz));
    }
  }
  for (let d = 0; d < nFeat; d++) {
    f64Store(globalMean, d, f64Load(globalMean, d) / f64(nEff));
  }

  let between: f64 = 0;
  for (let c = 0; c < k; c++) {
    const sz = f64(i32At(sizes, c));
    const cen = centers + usize(c * nFeat) * 8;
    let dist2: f64 = 0;
    for (let d = 0; d < nFeat; d++) {
      const diff = f64Load(cen, d) - f64Load(globalMean, d);
      dist2 += diff * diff;
    }
    between += sz * dist2;
  }

  let within: f64 = 0;
  for (let i = 0; i < n; i++) {
    const c = i32At(remapped, i);
    if (c < 0) continue;
    const row = rowPtr(X, i, nFeat);
    const cen = centers + usize(c * nFeat) * 8;
    let dist2: f64 = 0;
    for (let d = 0; d < nFeat; d++) {
      const diff = f64Load(row, d) - f64Load(cen, d);
      dist2 += diff * diff;
    }
    within += dist2;
  }

  if (!(within > 0)) return ERR_UNDEFINED;
  const ch =
    (between / f64(k - 1)) / (within / f64(nEff - k));
  f64Store(outValue, 0, ch);
  return OK;
}

/**
 * Davies-Bouldin (MET-06). Undefined for one cluster.
 * Cluster scatter = mean Euclidean distance to centroid.
 */
export function metricDaviesBouldin(
  X: usize,
  labels: usize,
  n: i32,
  nFeat: i32,
  noiseLabel: i32,
  scratch: usize,
  outValue: usize,
  outExcluded: usize,
): i32 {
  if (n < 2 || nFeat < 1) return ERR_SHAPE;
  const remapped = scratch;
  const uniqueScratch = scratch + usize(n) * 4;
  const k = remapClusters(labels, n, noiseLabel, remapped, uniqueScratch);
  let noiseCount = 0;
  for (let i = 0; i < n; i++) if (i32At(remapped, i) < 0) noiseCount++;
  i32Store(outExcluded, 0, noiseCount);
  // Defined for 2 ≤ clusters ≤ (clustered points) − 1 (sklearn davies_bouldin_score).
  if (k < 2 || k > n - noiseCount - 1) return ERR_UNDEFINED;

  const centers = scratch + usize(n) * 8;
  const sizes = centers + usize(k * nFeat) * 8;
  const scatters = sizes + usize(k) * 4;
  const distTmp = scatters + usize(k) * 8;

  for (let c = 0; c < k; c++) {
    setI32(sizes, c, 0);
    f64Store(scatters, c, 0);
    for (let d = 0; d < nFeat; d++) f64Store(centers + usize(c * nFeat) * 8, d, 0);
  }
  for (let i = 0; i < n; i++) {
    const c = i32At(remapped, i);
    if (c < 0) continue;
    setI32(sizes, c, i32At(sizes, c) + 1);
    const row = rowPtr(X, i, nFeat);
    const cen = centers + usize(c * nFeat) * 8;
    for (let d = 0; d < nFeat; d++) {
      f64Store(cen, d, f64Load(cen, d) + f64Load(row, d));
    }
  }
  for (let c = 0; c < k; c++) {
    const sz = i32At(sizes, c);
    if (sz == 0) return ERR_DOMAIN;
    const cen = centers + usize(c * nFeat) * 8;
    for (let d = 0; d < nFeat; d++) f64Store(cen, d, f64Load(cen, d) / f64(sz));
  }
  for (let i = 0; i < n; i++) {
    const c = i32At(remapped, i);
    if (c < 0) continue;
    pairwiseDistance(
      rowPtr(X, i, nFeat),
      centers + usize(c * nFeat) * 8,
      nFeat,
      0,
      2.0,
      distTmp,
    );
    f64Store(scatters, c, f64Load(scatters, c) + f64Load(distTmp, 0));
  }
  for (let c = 0; c < k; c++) {
    f64Store(scatters, c, f64Load(scatters, c) / f64(i32At(sizes, c)));
  }

  let sumR: f64 = 0;
  for (let i = 0; i < k; i++) {
    let maxR: f64 = -Infinity;
    for (let j = 0; j < k; j++) {
      if (i == j) continue;
      pairwiseDistance(
        centers + usize(i * nFeat) * 8,
        centers + usize(j * nFeat) * 8,
        nFeat,
        0,
        2.0,
        distTmp,
      );
      const dij = f64Load(distTmp, 0);
      if (!(dij > 0)) continue;
      const r = (f64Load(scatters, i) + f64Load(scatters, j)) / dij;
      if (r > maxR) maxR = r;
    }
    if (!isFinite(maxR)) return ERR_UNDEFINED;
    sumR += maxR;
  }
  f64Store(outValue, 0, sumR / f64(k));
  return OK;
}

/**
 * Build contingency for external metrics.
 * labelsTrue/labelsPred: i32, n samples. No noise handling (caller filters).
 * Writes nij into contig (nClassesTrue * nClassesPred), row/col sums.
 * Returns via outNT/outNP class counts.
 */
function buildContingency(
  labelsTrue: usize,
  labelsPred: usize,
  n: i32,
  contig: usize,
  rowSum: usize,
  colSum: usize,
  uniqT: usize,
  uniqP: usize,
  outNT: usize,
  outNP: usize,
): i32 {
  let nT = 0;
  let nP = 0;
  // First pass: unique true
  for (let i = 0; i < n; i++) {
    const lab = i32At(labelsTrue, i);
    let found = -1;
    for (let u = 0; u < nT; u++) {
      if (i32At(uniqT, u) == lab) {
        found = u;
        break;
      }
    }
    if (found < 0) {
      setI32(uniqT, nT, lab);
      nT++;
    }
  }
  for (let i = 0; i < n; i++) {
    const lab = i32At(labelsPred, i);
    let found = -1;
    for (let u = 0; u < nP; u++) {
      if (i32At(uniqP, u) == lab) {
        found = u;
        break;
      }
    }
    if (found < 0) {
      setI32(uniqP, nP, lab);
      nP++;
    }
  }
  if (nT < 1 || nP < 1) return ERR_EMPTY;
  for (let i = 0; i < nT * nP; i++) setI32(contig, i, 0);
  for (let i = 0; i < nT; i++) setI32(rowSum, i, 0);
  for (let j = 0; j < nP; j++) setI32(colSum, j, 0);

  for (let i = 0; i < n; i++) {
    const lt = i32At(labelsTrue, i);
    const lp = i32At(labelsPred, i);
    let ti = -1;
    let pi = -1;
    for (let u = 0; u < nT; u++) if (i32At(uniqT, u) == lt) ti = u;
    for (let u = 0; u < nP; u++) if (i32At(uniqP, u) == lp) pi = u;
    const idx = ti * nP + pi;
    setI32(contig, idx, i32At(contig, idx) + 1);
    setI32(rowSum, ti, i32At(rowSum, ti) + 1);
    setI32(colSum, pi, i32At(colSum, pi) + 1);
  }
  i32Store(outNT, 0, nT);
  i32Store(outNP, 0, nP);
  return OK;
}

function comb2(x: f64): f64 {
  return x * (x - 1.0) / 2.0;
}

/** Adjusted Rand Index (MET-06 external). */
export function metricAdjustedRand(
  labelsTrue: usize,
  labelsPred: usize,
  n: i32,
  scratch: usize,
  outValue: usize,
): i32 {
  if (n < 2) return ERR_SHAPE;
  const uniqT = scratch;
  const uniqP = scratch + usize(n) * 4;
  const contig = uniqP + usize(n) * 4;
  const rowSum = contig + usize(n * n) * 4;
  const colSum = rowSum + usize(n) * 4;
  const outNT = colSum + usize(n) * 4;
  const outNP = outNT + 4;
  const rc = buildContingency(
    labelsTrue,
    labelsPred,
    n,
    contig,
    rowSum,
    colSum,
    uniqT,
    uniqP,
    outNT,
    outNP,
  );
  if (rc != OK) return rc;
  const nT = i32Load(outNT, 0);
  const nP = i32Load(outNP, 0);

  let sumNij2: f64 = 0;
  for (let i = 0; i < nT * nP; i++) sumNij2 += comb2(f64(i32At(contig, i)));
  let sumAi2: f64 = 0;
  for (let i = 0; i < nT; i++) sumAi2 += comb2(f64(i32At(rowSum, i)));
  let sumBj2: f64 = 0;
  for (let j = 0; j < nP; j++) sumBj2 += comb2(f64(i32At(colSum, j)));
  const nn2 = comb2(f64(n));
  if (nn2 == 0) return ERR_UNDEFINED;
  const expected = (sumAi2 * sumBj2) / nn2;
  const maxIndex = 0.5 * (sumAi2 + sumBj2);
  const denom = maxIndex - expected;
  if (denom == 0) {
    f64Store(outValue, 0, 1.0);
    return OK;
  }
  f64Store(outValue, 0, (sumNij2 - expected) / denom);
  return OK;
}

function entropyFromCounts(counts: usize, k: i32, n: f64): f64 {
  let h: f64 = 0;
  for (let i = 0; i < k; i++) {
    const c = f64(i32At(counts, i));
    if (c > 0) {
      const p = c / n;
      h -= p * Math.log(p);
    }
  }
  return h;
}

function mutualInfoFromContig(
  contig: usize,
  rowSum: usize,
  colSum: usize,
  nT: i32,
  nP: i32,
  n: f64,
): f64 {
  let mi: f64 = 0;
  for (let i = 0; i < nT; i++) {
    for (let j = 0; j < nP; j++) {
      const nij = f64(i32At(contig, i * nP + j));
      if (nij <= 0) continue;
      const ai = f64(i32At(rowSum, i));
      const bj = f64(i32At(colSum, j));
      mi += (nij / n) * Math.log((nij * n) / (ai * bj));
    }
  }
  return mi;
}

/** NMI with arithmetic average of entropies (MET-06). */
export function metricNmiArithmetic(
  labelsTrue: usize,
  labelsPred: usize,
  n: i32,
  scratch: usize,
  outValue: usize,
): i32 {
  if (n < 1) return ERR_SHAPE;
  const uniqT = scratch;
  const uniqP = scratch + usize(n) * 4;
  const contig = uniqP + usize(n) * 4;
  const rowSum = contig + usize(n * n) * 4;
  const colSum = rowSum + usize(n) * 4;
  const outNT = colSum + usize(n) * 4;
  const outNP = outNT + 4;
  const rc = buildContingency(
    labelsTrue,
    labelsPred,
    n,
    contig,
    rowSum,
    colSum,
    uniqT,
    uniqP,
    outNT,
    outNP,
  );
  if (rc != OK) return rc;
  const nT = i32Load(outNT, 0);
  const nP = i32Load(outNP, 0);
  const nf = f64(n);
  const mi = mutualInfoFromContig(contig, rowSum, colSum, nT, nP, nf);
  const ht = entropyFromCounts(rowSum, nT, nf);
  const hp = entropyFromCounts(colSum, nP, nf);
  const denom = 0.5 * (ht + hp);
  if (denom == 0) {
    f64Store(outValue, 0, 1.0);
    return OK;
  }
  f64Store(outValue, 0, mi / denom);
  return OK;
}

/** Homogeneity / completeness / V-measure β=1 (MET-06). mode: 0=hom, 1=comp, 2=v. */
export function metricHomogeneityCompletenessV(
  labelsTrue: usize,
  labelsPred: usize,
  n: i32,
  mode: i32,
  scratch: usize,
  outValue: usize,
): i32 {
  if (n < 1) return ERR_SHAPE;
  const uniqT = scratch;
  const uniqP = scratch + usize(n) * 4;
  const contig = uniqP + usize(n) * 4;
  const rowSum = contig + usize(n * n) * 4;
  const colSum = rowSum + usize(n) * 4;
  const outNT = colSum + usize(n) * 4;
  const outNP = outNT + 4;
  const rc = buildContingency(
    labelsTrue,
    labelsPred,
    n,
    contig,
    rowSum,
    colSum,
    uniqT,
    uniqP,
    outNT,
    outNP,
  );
  if (rc != OK) return rc;
  const nT = i32Load(outNT, 0);
  const nP = i32Load(outNP, 0);
  const nf = f64(n);
  const mi = mutualInfoFromContig(contig, rowSum, colSum, nT, nP, nf);
  const ht = entropyFromCounts(rowSum, nT, nf);
  const hp = entropyFromCounts(colSum, nP, nf);
  const h = ht == 0 ? 1.0 : mi / ht;
  const c = hp == 0 ? 1.0 : mi / hp;
  if (mode == 0) {
    f64Store(outValue, 0, h);
    return OK;
  }
  if (mode == 1) {
    f64Store(outValue, 0, c);
    return OK;
  }
  // V-measure beta=1
  if (h + c == 0) {
    f64Store(outValue, 0, 0.0);
    return OK;
  }
  f64Store(outValue, 0, 2.0 * h * c / (h + c));
  return OK;
}

/** Fowlkes-Mallows index (MET-06). */
export function metricFowlkesMallows(
  labelsTrue: usize,
  labelsPred: usize,
  n: i32,
  scratch: usize,
  outValue: usize,
): i32 {
  if (n < 2) return ERR_SHAPE;
  const uniqT = scratch;
  const uniqP = scratch + usize(n) * 4;
  const contig = uniqP + usize(n) * 4;
  const rowSum = contig + usize(n * n) * 4;
  const colSum = rowSum + usize(n) * 4;
  const outNT = colSum + usize(n) * 4;
  const outNP = outNT + 4;
  const rc = buildContingency(
    labelsTrue,
    labelsPred,
    n,
    contig,
    rowSum,
    colSum,
    uniqT,
    uniqP,
    outNT,
    outNP,
  );
  if (rc != OK) return rc;
  const nT = i32Load(outNT, 0);
  const nP = i32Load(outNP, 0);
  let tk: f64 = 0;
  for (let i = 0; i < nT * nP; i++) tk += comb2(f64(i32At(contig, i)));
  let pk: f64 = 0;
  for (let i = 0; i < nT; i++) pk += comb2(f64(i32At(rowSum, i)));
  let qk: f64 = 0;
  for (let j = 0; j < nP; j++) qk += comb2(f64(i32At(colSum, j)));
  if (pk <= 0 || qk <= 0) {
    f64Store(outValue, 0, 0.0);
    return OK;
  }
  f64Store(outValue, 0, Math.sqrt((tk / pk) * (tk / qk)));
  return OK;
}

/**
 * PCA reconstruction MSE (MET-07): mean squared error over all entries
 * between original centered? — register: MSE between original centered row
 * and its inverse transform. Host should pass centered original and reconstructed.
 * This kernel is entrywise MSE over n*nFeat finite values.
 */
export function metricReconstructionMse(
  original: usize,
  reconstructed: usize,
  n: i32,
  nFeat: i32,
  outValue: usize,
): i32 {
  if (n < 1 || nFeat < 1) return ERR_SHAPE;
  const m = n * nFeat;
  let sum: f64 = 0;
  let c = 0;
  for (let i = 0; i < m; i++) {
    const a = f64Load(original, i);
    const b = f64Load(reconstructed, i);
    if (!isFinite(a) || !isFinite(b)) continue;
    const d = a - b;
    sum += d * d;
    c++;
  }
  if (c == 0) return ERR_EMPTY;
  f64Store(outValue, 0, sum / f64(c));
  return OK;
}

/**
 * Cumulative sum of explained variance ratios (MET-07).
 * ratios: k f64; outCum: k f64 cumulative.
 */
export function metricCumulativeExplainedVariance(
  ratios: usize,
  k: i32,
  outCum: usize,
): i32 {
  if (k < 1) return ERR_SHAPE;
  let run: f64 = 0;
  for (let i = 0; i < k; i++) {
    run += f64Load(ratios, i);
    f64Store(outCum, i, run);
  }
  return OK;
}

/**
 * Trustworthiness (MET-07 optional neighborhood diagnostic). Factory k=5.
 * X: original n×d, Y: embedding n×kEmb.
 * scratch must be large: n*n distances orig + emb + index buffers.
 */
export function metricTrustworthiness(
  X: usize,
  Y: usize,
  n: i32,
  nFeat: i32,
  nEmb: i32,
  nNeighbors: i32,
  scratch: usize,
  outValue: usize,
): i32 {
  if (n < 2 || nFeat < 1 || nEmb < 1) return ERR_SHAPE;
  if (nNeighbors < 1 || nNeighbors >= n) return ERR_DOMAIN;
  const distTmp = scratch;
  // For each i, find k neighbors in Y and rank in X — O(n²) distances
  const n2 = n * n;
  const distX = scratch + 8;
  const distY = distX + usize(n2) * 8;

  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      if (i == j) {
        f64Store(distX, i * n + j, 0);
        f64Store(distY, i * n + j, 0);
        continue;
      }
      pairwiseDistance(rowPtr(X, i, nFeat), rowPtr(X, j, nFeat), nFeat, 0, 2.0, distTmp);
      f64Store(distX, i * n + j, f64Load(distTmp, 0));
      pairwiseDistance(rowPtr(Y, i, nEmb), rowPtr(Y, j, nEmb), nEmb, 0, 2.0, distTmp);
      f64Store(distY, i * n + j, f64Load(distTmp, 0));
    }
  }

  // Rank helpers via counting how many are closer
  let sum = 0.0;
  for (let i = 0; i < n; i++) {
    // neighbors in embedding: k smallest distY[i,*]
    for (let j = 0; j < n; j++) {
      if (j == i) continue;
      // is j among k-NN of i in Y?
      let closerY = 0;
      const dyj = f64Load(distY, i * n + j);
      for (let t = 0; t < n; t++) {
        if (t == i || t == j) continue;
        if (f64Load(distY, i * n + t) < dyj) closerY++;
      }
      if (closerY >= nNeighbors) continue; // not in k-NN_Y
      // rank of j in X neighborhood of i (0-based among others)
      let closerX = 0;
      const dxj = f64Load(distX, i * n + j);
      for (let t = 0; t < n; t++) {
        if (t == i || t == j) continue;
        if (f64Load(distX, i * n + t) < dxj) closerX++;
      }
      const rank = closerX; // 0 = nearest
      if (rank >= nNeighbors) {
        sum += f64(rank - nNeighbors + 1);
      }
    }
  }
  const denom = f64(n) * f64(nNeighbors) * f64(2 * n - 3 * nNeighbors - 1);
  if (denom <= 0) return ERR_DOMAIN;
  f64Store(outValue, 0, 1.0 - (2.0 / denom) * sum);
  return OK;
}
