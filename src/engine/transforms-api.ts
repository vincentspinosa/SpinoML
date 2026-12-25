/**
 * Host wrappers for P-28 learned transforms. No JS numerical fallback.
 * Fit λ / quantiles / edges on caller-supplied rows (train-only when predictive).
 */

import type { EngineExports } from "./types";
import { alloc, readF64, readI32, writeF64 } from "./memory";

export class TransformError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm transform ${label} failed with code ${code}`);
    this.name = "TransformError";
  }
}

export const FACTORY_TRANSFORM = {
  boxCoxLo: -2,
  boxCoxHi: 2,
  nQuantiles: 1000,
  nBins: 5,
} as const;

function packValid(exports: EngineExports, valid: boolean[]): number {
  const ptr = alloc(exports, valid.length);
  const view = new Uint8Array(exports.memory.buffer, ptr, valid.length);
  for (let i = 0; i < valid.length; i++) view[i] = valid[i] ? 1 : 0;
  return ptr;
}

function readValid(exports: EngineExports, ptr: number, n: number): boolean[] {
  const view = new Uint8Array(exports.memory.buffer, ptr, n);
  return Array.from(view, (v) => v !== 0);
}

function requireOk(code: number, label: string): void {
  if (code === -3 && (label === "fitBoxCox" || label === "fitYeoJohnson")) {
    // ERR_DOMAIN: invalid input (Box-Cox needs x > 0) or the λ search reached
    // the safety bound |λ| = 50 without an interior optimum.
    throw new TransformError(
      code,
      `${label} (needs valid input, x > 0 for Box-Cox; or λ search hit the bound |λ| = 50)`,
    );
  }
  if (code !== 0) throw new TransformError(code, label);
}

export function gatherRows(
  values: number[],
  valid: boolean[],
  rowIndices: number[],
): { values: number[]; valid: boolean[] } {
  return {
    values: rowIndices.map((i) => values[i]!),
    valid: rowIndices.map((i) => valid[i]!),
  };
}

export function fitBoxCoxLambda(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
): number {
  const n = values.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, Math.max(n, 1) * 8);
  const work = alloc(exports, Math.max(n, 1) * 8);
  const out = alloc(exports, 8);
  requireOk(
    exports.fitBoxCoxLambda(vPtr, mask, n, scratch, work, out),
    "fitBoxCox",
  );
  return readF64(exports, out, 1)[0]!;
}

export function transformBoxCox(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  lambda: number,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const out = alloc(exports, Math.max(n, 1) * 8);
  const outV = alloc(exports, Math.max(n, 1));
  requireOk(
    exports.transformBoxCox(vPtr, mask, n, lambda, out, outV),
    "transformBoxCox",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outV, n),
  };
}

/** Fit λ on fitRowIndices (or all), transform full column. */
export function fitTransformBoxCox(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  options: { fitRowIndices?: number[]; lambda?: number } = {},
): { lambda: number; values: number[]; valid: boolean[] } {
  const idx =
    options.fitRowIndices ??
    Array.from({ length: values.length }, (_, i) => i);
  const train = gatherRows(values, valid, idx);
  const lambda =
    options.lambda ?? fitBoxCoxLambda(exports, train.values, train.valid);
  const out = transformBoxCox(exports, values, valid, lambda);
  return { lambda, ...out };
}

export function fitYeoJohnsonLambda(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
): number {
  const n = values.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, Math.max(n, 1) * 8);
  const work = alloc(exports, Math.max(n, 1) * 8);
  const out = alloc(exports, 8);
  requireOk(
    exports.fitYeoJohnsonLambda(vPtr, mask, n, scratch, work, out),
    "fitYeoJohnson",
  );
  return readF64(exports, out, 1)[0]!;
}

export function transformYeoJohnson(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  lambda: number,
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const out = alloc(exports, Math.max(n, 1) * 8);
  const outV = alloc(exports, Math.max(n, 1));
  requireOk(
    exports.transformYeoJohnson(vPtr, mask, n, lambda, out, outV),
    "transformYeoJohnson",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outV, n),
  };
}

export function fitTransformYeoJohnson(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  options: { fitRowIndices?: number[]; lambda?: number } = {},
): { lambda: number; values: number[]; valid: boolean[] } {
  const idx =
    options.fitRowIndices ??
    Array.from({ length: values.length }, (_, i) => i);
  const train = gatherRows(values, valid, idx);
  const lambda =
    options.lambda ?? fitYeoJohnsonLambda(exports, train.values, train.valid);
  const out = transformYeoJohnson(exports, values, valid, lambda);
  return { lambda, ...out };
}

export function fitQuantileTransform(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  nQuantiles: number = FACTORY_TRANSFORM.nQuantiles,
): number[] {
  const n = values.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, Math.max(n, 1) * 8);
  const qs = alloc(exports, nQuantiles * 8);
  requireOk(
    exports.fitQuantileTransform(vPtr, mask, n, nQuantiles, scratch, qs),
    "fitQuantile",
  );
  return Array.from(readF64(exports, qs, nQuantiles));
}

export function transformQuantile(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  quantiles: number[],
  output: "uniform" | "normal" = "uniform",
): { values: number[]; valid: boolean[] } {
  const n = values.length;
  const nq = quantiles.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const qPtr = alloc(exports, nq * 8);
  writeF64(exports, qPtr, quantiles);
  const out = alloc(exports, Math.max(n, 1) * 8);
  const outV = alloc(exports, Math.max(n, 1));
  requireOk(
    exports.transformQuantile(
      vPtr,
      mask,
      n,
      qPtr,
      nq,
      output === "normal" ? 1 : 0,
      out,
      outV,
    ),
    "transformQuantile",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outV, n),
  };
}

export function fitTransformQuantile(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  options: {
    fitRowIndices?: number[];
    nQuantiles?: number;
    output?: "uniform" | "normal";
  } = {},
): { quantiles: number[]; values: number[]; valid: boolean[] } {
  const idx =
    options.fitRowIndices ??
    Array.from({ length: values.length }, (_, i) => i);
  const train = gatherRows(values, valid, idx);
  const quantiles = fitQuantileTransform(
    exports,
    train.values,
    train.valid,
    options.nQuantiles ?? FACTORY_TRANSFORM.nQuantiles,
  );
  const out = transformQuantile(
    exports,
    values,
    valid,
    quantiles,
    options.output ?? "uniform",
  );
  return { quantiles, ...out };
}

export type BinStrategy = "quantile" | "uniform" | "explicit";

export function fitBinEdges(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  options: {
    nBins?: number;
    strategy?: Exclude<BinStrategy, "explicit">;
  } = {},
): number[] {
  const nBins = options.nBins ?? FACTORY_TRANSFORM.nBins;
  const strategy = options.strategy ?? "quantile";
  const n = values.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const scratch = alloc(exports, Math.max(n, 1) * 8);
  const edges = alloc(exports, (Math.max(nBins, 1) + 1) * 8);
  const nEdgesPtr = alloc(exports, 4);
  requireOk(
    exports.fitBinEdges(
      vPtr,
      mask,
      n,
      nBins,
      strategy === "uniform" ? 1 : 0,
      scratch,
      edges,
      nEdgesPtr,
    ),
    "fitBinEdges",
  );
  // Effective edges: duplicates (tied quantiles) removed, constant → [−∞, ∞].
  const nEdges = readI32(exports, nEdgesPtr, 1)[0]!;
  return Array.from(readF64(exports, edges, nEdges));
}

export function transformBin(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  edges: number[],
): { values: number[]; valid: boolean[] } {
  const nBins = edges.length - 1;
  if (nBins < 1) throw new Error("edges length must be nBins+1");
  const n = values.length;
  const vPtr = alloc(exports, Math.max(n, 1) * 8);
  writeF64(exports, vPtr, values);
  const mask = packValid(exports, valid);
  const ePtr = alloc(exports, edges.length * 8);
  writeF64(exports, ePtr, edges);
  const out = alloc(exports, Math.max(n, 1) * 8);
  const outV = alloc(exports, Math.max(n, 1));
  requireOk(
    exports.transformBin(vPtr, mask, n, ePtr, nBins, out, outV),
    "transformBin",
  );
  return {
    values: Array.from(readF64(exports, out, n)),
    valid: readValid(exports, outV, n),
  };
}

export function fitTransformBin(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  options: {
    fitRowIndices?: number[];
    nBins?: number;
    strategy?: BinStrategy;
    edges?: number[];
  } = {},
): {
  edges: number[];
  values: number[];
  valid: boolean[];
  /** Bins actually used after duplicate (tied) edges were removed. */
  nBinsEffective: number;
  /** true when fewer bins than requested remain (sklearn warns in this case). */
  binsReduced: boolean;
} {
  const idx =
    options.fitRowIndices ??
    Array.from({ length: values.length }, (_, i) => i);
  let edges: number[];
  if (options.strategy === "explicit" || options.edges) {
    if (!options.edges || options.edges.length < 2) {
      throw new Error("explicit binning requires edges");
    }
    edges = options.edges;
  } else {
    const train = gatherRows(values, valid, idx);
    const fitOpts: {
      nBins?: number;
      strategy?: "quantile" | "uniform";
    } = {
      strategy: options.strategy === "uniform" ? "uniform" : "quantile",
    };
    if (options.nBins !== undefined) fitOpts.nBins = options.nBins;
    edges = fitBinEdges(exports, train.values, train.valid, fitOpts);
  }
  const out = transformBin(exports, values, valid, edges);
  const nBinsEffective = edges.length - 1;
  const requested =
    options.strategy === "explicit" || options.edges
      ? nBinsEffective
      : (options.nBins ?? FACTORY_TRANSFORM.nBins);
  return { edges, ...out, nBinsEffective, binsReduced: nBinsEffective < requested };
}
