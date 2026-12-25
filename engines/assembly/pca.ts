/**
 * PCA via thin Jacobi SVD (A-PCA, F-17, F-20).
 * Reference: sklearn.decomposition.PCA 1.10.0, svd_solver=full.
 * Center only (no scaling). Explained variance uses sample divisor n−1.
 * Signs: svd_flip(u_based_decision=False) as scikit-learn PCA — the largest-|value|
 * entry of each component is positive (F-20).
 *
 * nComponentsMode:
 *   0 = keep k = min(m, n) (factory null)
 *   1 = keep integer k from nComponentsInt (clamped to [1, min(m,n)])
 *   2 = keep enough components for cumulative explained variance ≥ frac
 *   3 = Minka MLE (`n_components='mle'`); requires n_samples ≥ n_features
 *
 * Deferred: randomized / arpack solvers; sparse PCA.
 */

import { f64Load, f64Store } from "./memory";
import { OK, ERR_SHAPE, ERR_DOMAIN, svdThin } from "./kernels";
import { logGammaLanczos } from "./special";

const PI: f64 = 3.14159265358979323846;
const LOG_2PI: f64 = 1.8378770664093453; // log(2π)
const LOG_2: f64 = 0.6931471805599453;
const EPS_MINKA: f64 = 1e-15;

/**
 * sklearn `_assess_dimension`: log-likelihood of rank `rank` given spectrum.
 * spectrum length = n_features; rank in [1, n_features − 1].
 */
function assessDimension(
  spectrum: usize,
  nFeatures: i32,
  rank: i32,
  nSamples: i32,
): f64 {
  if (rank < 1 || rank >= nFeatures) return -Infinity;
  if (f64Load(spectrum, rank - 1) < EPS_MINKA) return -Infinity;

  let pu: f64 = -f64(rank) * LOG_2;
  for (let i = 1; i <= rank; i++) {
    const arg = f64(nFeatures - i + 1) / 2.0;
    pu += logGammaLanczos(arg) - Math.log(PI) * arg;
  }

  let pl: f64 = 0;
  for (let i = 0; i < rank; i++) pl += Math.log(f64Load(spectrum, i));
  pl = -pl * f64(nSamples) / 2.0;

  let tail: f64 = 0;
  for (let j = rank; j < nFeatures; j++) tail += f64Load(spectrum, j);
  let v = tail / f64(nFeatures - rank);
  if (v < EPS_MINKA) v = EPS_MINKA;
  const pv = -Math.log(v) * f64(nSamples) * f64(nFeatures - rank) / 2.0;

  const m = f64(nFeatures) * f64(rank) - (f64(rank) * f64(rank + 1)) / 2.0;
  const pp = LOG_2PI * (m + f64(rank)) / 2.0;

  let pa: f64 = 0;
  const logN = Math.log(f64(nSamples));
  for (let i = 0; i < rank; i++) {
    const si = f64Load(spectrum, i);
    for (let j = i + 1; j < nFeatures; j++) {
      const sj = j < rank ? f64Load(spectrum, j) : v;
      const sjObs = f64Load(spectrum, j);
      // (spectrum[i]−spectrum[j]) * (1/spectrum_[j] − 1/spectrum_[i])
      // spectrum_ truncates tail to v; spectrum[j] for j>=rank uses original in first factor
      const first = si - sjObs;
      const second = 1.0 / sj - 1.0 / si;
      pa += Math.log(first * second) + logN;
    }
  }

  return pu + pl + pv + pp - pa / 2.0 - f64(rank) * logN / 2.0;
}

/**
 * sklearn `_infer_dimension`: argmax rank log-likelihood in [1, n_features−1].
 * Returns 0 when n_features < 2 or all ranks are −∞ (sklearn argmax of −∞ → 0).
 */
function inferDimension(spectrum: usize, nFeatures: i32, nSamples: i32): i32 {
  if (nFeatures < 2) return 0;
  let bestRank = 0;
  let bestLl: f64 = -Infinity;
  for (let rank = 1; rank < nFeatures; rank++) {
    const ll = assessDimension(spectrum, nFeatures, rank, nSamples);
    if (ll > bestLl) {
      bestLl = ll;
      bestRank = rank;
    }
  }
  return bestRank;
}

/**
 * Fit PCA.
 * X: m×n row-major. scratch ≥ (2*m*n + n*n + n + m + …) f64 as documented by host.
 * Writes:
 *   outMean[n]
 *   outComponents[kMax*n] — rows are components (V^T), kMax = min(m,n)
 *   outExplainedVar[kMax]
 *   outExplainedVarRatio[kMax]
 *   outSingular[kMax]
 *   outNComponents (f64 scalar) — selected k
 *   outNoiseVariance (f64) — average of discarded eigenvalues (sklearn)
 */
export function pcaFit(
  X: usize,
  m: i32,
  n: i32,
  nComponentsMode: i32,
  nComponentsInt: i32,
  varianceFrac: f64,
  scratch: usize,
  outMean: usize,
  outComponents: usize,
  outExplainedVar: usize,
  outExplainedVarRatio: usize,
  outSingular: usize,
  outNComponents: usize,
  outNoiseVariance: usize,
): i32 {
  if (m < 1 || n < 1) return ERR_SHAPE;
  const kMax = m < n ? m : n;
  if (m == 1) {
    // Single sample: all variance undefined / zero components usefully
    for (let j = 0; j < n; j++) f64Store(outMean, j, f64Load(X, j));
    f64Store(outNComponents, 0, 0);
    f64Store(outNoiseVariance, 0, 0);
    return OK;
  }

  // Column means
  for (let j = 0; j < n; j++) {
    let sum: f64 = 0;
    let c: f64 = 0;
    for (let i = 0; i < m; i++) {
      const v = f64Load(X, i * n + j);
      const t = sum + v;
      if (abs(sum) >= abs(v)) c += sum - t + v;
      else c += v - t + sum;
      sum = t;
    }
    f64Store(outMean, j, (sum + c) / f64(m));
  }

  const Xc = scratch;
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      f64Store(Xc, i * n + j, f64Load(X, i * n + j) - f64Load(outMean, j));
    }
  }

  // Singular values and V via thin SVD of centered X (or X^T if wide)
  const U = Xc + usize(m * n) * 8;
  let singularOk = false;

  if (m >= n) {
    const Vt = U + usize(m * n) * 8;
    const S = Vt + usize(n * n) * 8;
    const rc = svdThin(Xc, m, n, U, S, Vt, 64);
    if (rc != OK) return rc;
    for (let j = 0; j < n; j++) {
      f64Store(outSingular, j, f64Load(S, j));
      // components row j = Vt row j
      for (let i = 0; i < n; i++) {
        f64Store(outComponents, j * n + i, f64Load(Vt, j * n + i));
      }
    }
    singularOk = true;
  } else {
    // Wide: SVD of Xc^T (n×m)
    const XT = U;
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        f64Store(XT, j * m + i, f64Load(Xc, i * n + j));
      }
    }
    const U2 = XT + usize(n * m) * 8;
    const Vt2 = U2 + usize(n * m) * 8;
    const S2 = Vt2 + usize(m * m) * 8;
    const rc = svdThin(XT, n, m, U2, S2, Vt2, 64);
    if (rc != OK) return rc;
    // X = Vt2^T S U2^T ⇒ components = U2^T (m rows of length n)? 
    // V_X = U2 (n×m), so component j is column j of U2 → store as row
    for (let j = 0; j < m; j++) {
      f64Store(outSingular, j, f64Load(S2, j));
      for (let i = 0; i < n; i++) {
        f64Store(outComponents, j * n + i, f64Load(U2, i * m + j));
      }
    }
    singularOk = true;
  }
  if (!singularOk) return ERR_DOMAIN;

  // svd_flip(u_based_decision=False), scikit-learn PCA ≥ 1.5: in each component
  // the entry of largest |value| (first one on ties, np.argmax) is positive.
  for (let j = 0; j < kMax; j++) {
    let arg = 0;
    let best: f64 = -1;
    for (let i = 0; i < n; i++) {
      const a = abs(f64Load(outComponents, j * n + i));
      if (a > best) {
        best = a;
        arg = i;
      }
    }
    if (f64Load(outComponents, j * n + arg) < 0) {
      for (let i = 0; i < n; i++) {
        f64Store(outComponents, j * n + i, -f64Load(outComponents, j * n + i));
      }
    }
  }

  // Explained variance = s² / (m − 1)
  let totalVar: f64 = 0;
  for (let j = 0; j < kMax; j++) {
    const s = f64Load(outSingular, j);
    const ev = (s * s) / f64(m - 1);
    f64Store(outExplainedVar, j, ev);
    totalVar += ev;
  }
  if (totalVar == 0) {
    for (let j = 0; j < kMax; j++) f64Store(outExplainedVarRatio, j, 0);
  } else {
    for (let j = 0; j < kMax; j++) {
      f64Store(outExplainedVarRatio, j, f64Load(outExplainedVar, j) / totalVar);
    }
  }

  let k = kMax;
  if (nComponentsMode == 1) {
    // sklearn allows n_components=0 → empty components / transform (m, 0)
    if (nComponentsInt < 0) return ERR_DOMAIN;
    k = nComponentsInt < kMax ? nComponentsInt : kMax;
  } else if (nComponentsMode == 2) {
    if (!(varianceFrac > 0 && varianceFrac < 1)) return ERR_DOMAIN;
    let cum: f64 = 0;
    k = 1;
    for (let j = 0; j < kMax; j++) {
      cum += f64Load(outExplainedVarRatio, j);
      k = j + 1;
      if (cum >= varianceFrac) break;
    }
  } else if (nComponentsMode == 3) {
    // sklearn: n_components='mle' only if n_samples >= n_features
    if (m < n) return ERR_DOMAIN;
    // spectrum = explained variance of length n_features (= kMax when m >= n)
    k = inferDimension(outExplainedVar, n, m);
  } else if (nComponentsMode == 0) {
    k = kMax;
  } else {
    return ERR_DOMAIN;
  }

  f64Store(outNComponents, 0, f64(k));

  // Noise variance: mean of discarded explained variances (sklearn)
  if (k < kMax) {
    let sum: f64 = 0;
    for (let j = k; j < kMax; j++) sum += f64Load(outExplainedVar, j);
    f64Store(outNoiseVariance, 0, sum / f64(kMax - k));
  } else {
    f64Store(outNoiseVariance, 0, 0);
  }
  return OK;
}

/** Transform: (X − mean) · components^T → m×k. components are k×n. */
export function pcaTransform(
  X: usize,
  mean: usize,
  components: usize,
  m: i32,
  n: i32,
  k: i32,
  whiten: i32,
  explainedVar: usize,
  out: usize,
): i32 {
  // k=0: empty transform (m×0) — sklearn MLE / n_components=0
  if (m < 0 || n < 1 || k < 0) return ERR_SHAPE;
  if (k == 0) return OK;
  for (let i = 0; i < m; i++) {
    for (let c = 0; c < k; c++) {
      let sum: f64 = 0;
      for (let j = 0; j < n; j++) {
        sum +=
          (f64Load(X, i * n + j) - f64Load(mean, j)) *
          f64Load(components, c * n + j);
      }
      if (whiten != 0) {
        const ev = f64Load(explainedVar, c);
        if (!(ev > 0)) return ERR_DOMAIN;
        sum /= sqrt(ev);
      }
      f64Store(out, i * k + c, sum);
    }
  }
  return OK;
}

/** Inverse transform: X ≈ outMean + scores · components. scores m×k. */
export function pcaInverseTransform(
  scores: usize,
  mean: usize,
  components: usize,
  m: i32,
  n: i32,
  k: i32,
  whiten: i32,
  explainedVar: usize,
  out: usize,
): i32 {
  // k=0: reconstruct as repeated mean (sklearn inverse_transform rejects
  // empty X; we still allow mean-only reconstruction for native round-trip).
  if (m < 0 || n < 1 || k < 0) return ERR_SHAPE;
  if (k == 0) {
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        f64Store(out, i * n + j, f64Load(mean, j));
      }
    }
    return OK;
  }
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) {
      let sum: f64 = f64Load(mean, j);
      for (let c = 0; c < k; c++) {
        let sc = f64Load(scores, i * k + c);
        if (whiten != 0) {
          const ev = f64Load(explainedVar, c);
          if (!(ev > 0)) return ERR_DOMAIN;
          sc *= sqrt(ev);
        }
        sum += sc * f64Load(components, c * n + j);
      }
      f64Store(out, i * n + j, sum);
    }
  }
  return OK;
}
