/**
 * Host wrappers for learned transforms (Yeo-Johnson, binning). λ and the edges are fitted on the rows given by
 * the caller (the training rows). No JS numerical fallback.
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
  // ERR_DOMAIN: the λ search reached the safety bound |λ| = 50 without an interior optimum.
  if (code === -3 && label === "fitYeoJohnson") throw new TransformError(code, `${label} (the λ search hit the bound |λ| = 50)`);
  if (code !== 0) throw new TransformError(code, label);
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
