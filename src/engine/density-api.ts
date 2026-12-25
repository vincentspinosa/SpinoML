/**
 * Host wrappers for Wasm density kernels (chart KDE, bandwidth, histogram).
 * No JS numerical fallback.
 */
import type { EngineExports } from "./types";
import { alloc, readF64, readI32, writeF64 } from "./memory";

export type BandwidthRule = "scott" | "silverman";

function requireOk(rc: number, label: string): void {
  if (rc !== 0) throw new Error(`Wasm density ${label} failed with code ${rc}`);
}

function put(exports: EngineExports, values: number[]): number {
  const ptr = alloc(exports, Math.max(1, values.length) * 8);
  if (values.length) writeF64(exports, ptr, values);
  return ptr;
}

/** Scott: 1.06·σ·n^(−1/5); Silverman: 0.9·min(σ, IQR/1.34)·n^(−1/5). */
export function kdeBandwidth(
  exports: EngineExports,
  values: number[],
  rule: BandwidthRule = "scott",
): number {
  const n = values.length;
  const v = put(exports, values);
  const scratch = alloc(exports, (n + 1) * 8);
  const out = alloc(exports, 8);
  requireOk(
    exports.densityBandwidth(v, n, rule === "scott" ? 0 : 1, scratch, out),
    "bandwidth",
  );
  return readF64(exports, out, 1)[0]!;
}

export function gaussianKde(
  exports: EngineExports,
  values: number[],
  grid: number[],
  h: number,
): number[] {
  const v = put(exports, values);
  const g = put(exports, grid);
  const out = alloc(exports, Math.max(1, grid.length) * 8);
  requireOk(exports.densityGaussianKde(v, values.length, g, grid.length, h, out), "kde");
  return Array.from(readF64(exports, out, grid.length));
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
