/**
 * Host wrappers for Wasm density kernels (histogram).
 * No JS numerical fallback.
 */
import type { EngineExports } from "./types";
import { alloc, readF64, readI32, writeF64 } from "./memory";

function requireOk(rc: number, label: string): void {
  if (rc !== 0) throw new Error(`Wasm density ${label} failed with code ${rc}`);
}

function put(exports: EngineExports, values: number[]): number {
  const ptr = alloc(exports, Math.max(1, values.length) * 8);
  if (values.length) writeF64(exports, ptr, values);
  return ptr;
}

/** numpy.histogram(values, bins=nBins) edges and counts. */
export function histogramUniform(
  exports: EngineExports,
  values: number[],
  nBins: number,
): { edges: number[]; counts: number[] } {
  const v = put(exports, values);
  const edges = alloc(exports, (nBins + 1) * 8);
  const counts = alloc(exports, nBins * 4);
  requireOk(exports.densityHistogram(v, values.length, nBins, edges, counts), "histogram");
  return {
    edges: Array.from(readF64(exports, edges, nBins + 1)),
    counts: Array.from(readI32(exports, counts, nBins)),
  };
}
