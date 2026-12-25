/**
 * Host wrappers for Wasm PCA (A-PCA). No JS numerical fallback.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, writeF64 } from "./memory";

export class PcaError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm PCA ${label} failed with code ${code}`);
    this.name = "PcaError";
  }
}

export const FACTORY_PCA = {
  nComponents: null as number | null,
  whiten: false,
  svdSolver: "full" as const,
} as const;

export type PcaComponentsSpec =
  | { mode: "all" }
  | { mode: "integer"; k: number }
  | { mode: "variance_fraction"; fraction: number }
  | { mode: "mle" };

export interface PcaFitResult {
  mean: number[];
  components: number[]; // k * nFeatures row-major
  explainedVariance: number[];
  explainedVarianceRatio: number[];
  singularValues: number[];
  nComponents: number;
  nFeatures: number;
  noiseVariance: number;
}

/**
 * Tall: Xc + U (2mn) + Vᵀ (n²) + S. Wide: Xc + Xᵀ + U (3mn) + Vᵀ (m²) + S.
 * So 3mn + min(m,n)² + m + n (+ slack) — never m² for tall data.
 */
function scratchBytes(m: number, n: number): number {
  const k = Math.min(m, n);
  return (3 * m * n + k * k + n + m + 64) * 8;
}

export function fitPca(
  exports: EngineExports,
  X: number[],
  nFeatures: number,
  components: PcaComponentsSpec = { mode: "all" },
): PcaFitResult {
  const m = X.length / nFeatures;
  if (!Number.isInteger(m) || m < 1) throw new Error("X shape invalid");
  const kMax = Math.min(m, nFeatures);
  // Values far from 1 (|x| above 1e100 or below 1e-100): the decomposition runs on X / 2^e, an exact
  // power-of-two scaling (no rounding), so that sums of squares neither overflow nor underflow; the
  // results are scaled back (components and ratios do not depend on the scale).
  let big = 0;
  for (const v of X) if (Number.isFinite(v) && Math.abs(v) > big) big = Math.abs(v);
  const e = big > 1e100 || (big > 0 && big < 1e-100) ? Math.round(Math.log2(big)) : 0;
  const scale = 2 ** e;
  const Xs = e === 0 ? X : X.map((v) => v / scale);
  const xPtr = alloc(exports, X.length * 8);
  writeF64(exports, xPtr, Xs);
  let mode = 0;
  let nInt = 0;
  let frac = 0;
  if (components.mode === "integer") {
    mode = 1;
    nInt = components.k;
  } else if (components.mode === "variance_fraction") {
    mode = 2;
    frac = components.fraction;
  } else if (components.mode === "mle") {
    mode = 3;
    if (m < nFeatures) {
      throw new Error("n_components='mle' requires n_samples >= n_features");
    }
  }
  const scratch = alloc(exports, scratchBytes(m, nFeatures));
  const mean = alloc(exports, nFeatures * 8);
  const comps = alloc(exports, kMax * nFeatures * 8);
  const ev = alloc(exports, kMax * 8);
  const ratio = alloc(exports, kMax * 8);
  const sing = alloc(exports, kMax * 8);
  const nComp = alloc(exports, 8);
  const noise = alloc(exports, 8);
  const rc = exports.pcaFit(
    xPtr,
    m,
    nFeatures,
    mode,
    nInt,
    frac,
    scratch,
    mean,
    comps,
    ev,
    ratio,
    sing,
    nComp,
    noise,
  );
  if (rc !== 0) throw new PcaError(rc, "fit");
  const k = readF64(exports, nComp, 1)[0]!;
  return {
    mean: Array.from(readF64(exports, mean, nFeatures), (v) => v * scale),
    components: Array.from(readF64(exports, comps, k * nFeatures)),
    explainedVariance: Array.from(readF64(exports, ev, k), (v) => v * scale * scale),
    explainedVarianceRatio: Array.from(readF64(exports, ratio, k)),
    singularValues: Array.from(readF64(exports, sing, k), (v) => v * scale),
    nComponents: k,
    nFeatures,
    noiseVariance: readF64(exports, noise, 1)[0]! * scale * scale,
  };
}

export function transformPca(
  exports: EngineExports,
  X: number[],
  fit: PcaFitResult,
  whiten = false,
): number[] {
  const m = X.length / fit.nFeatures;
  if (!Number.isInteger(m)) throw new Error("X shape");
  const k = fit.nComponents;
  // k=0 → empty (m×0) scores; flat length 0 (sklearn shape (m, 0))
  if (k === 0) {
    const xPtr = alloc(exports, Math.max(X.length, 1) * 8);
    const mean = alloc(exports, fit.nFeatures * 8);
    writeF64(exports, xPtr, X);
    writeF64(exports, mean, fit.mean);
    const rc = exports.pcaTransform(
      xPtr,
      mean,
      0,
      m,
      fit.nFeatures,
      0,
      0,
      0,
      0,
    );
    if (rc !== 0) throw new PcaError(rc, "transform");
    return [];
  }
  const xPtr = alloc(exports, X.length * 8);
  const mean = alloc(exports, fit.nFeatures * 8);
  const comps = alloc(exports, k * fit.nFeatures * 8);
  const ev = alloc(exports, k * 8);
  const out = alloc(exports, m * k * 8);
  writeF64(exports, xPtr, X);
  writeF64(exports, mean, fit.mean);
  writeF64(exports, comps, fit.components);
  writeF64(exports, ev, fit.explainedVariance);
  const rc = exports.pcaTransform(
    xPtr,
    mean,
    comps,
    m,
    fit.nFeatures,
    k,
    whiten ? 1 : 0,
    ev,
    out,
  );
  if (rc !== 0) throw new PcaError(rc, "transform");
  return Array.from(readF64(exports, out, m * k));
}

export function inverseTransformPca(
  exports: EngineExports,
  scores: number[],
  fit: PcaFitResult,
  whiten = false,
): number[] {
  const k = fit.nComponents;
  // sklearn check_array rejects (m, 0) on inverse_transform — refuse likewise.
  if (k === 0) {
    throw new Error(
      "PCA inverse_transform with n_components=0 refused (sklearn rejects empty feature axis)",
    );
  }
  const m = scores.length / k;
  if (!Number.isInteger(m)) throw new Error("scores shape");
  const sPtr = alloc(exports, scores.length * 8);
  const mean = alloc(exports, fit.nFeatures * 8);
  const comps = alloc(exports, k * fit.nFeatures * 8);
  const ev = alloc(exports, k * 8);
  const out = alloc(exports, m * fit.nFeatures * 8);
  writeF64(exports, sPtr, scores);
  writeF64(exports, mean, fit.mean);
  writeF64(exports, comps, fit.components);
  writeF64(exports, ev, fit.explainedVariance);
  const rc = exports.pcaInverseTransform(
    sPtr,
    mean,
    comps,
    m,
    fit.nFeatures,
    k,
    whiten ? 1 : 0,
    ev,
    out,
  );
  if (rc !== 0) throw new PcaError(rc, "inverse_transform");
  return Array.from(readF64(exports, out, m * fit.nFeatures));
}
