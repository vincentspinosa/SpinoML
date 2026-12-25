/**
 * Host wrappers for F-48 search PRNG sampling (STREAM_SEARCH).
 * No JS numerical fallback — draws and log/uniform maps live in Wasm.
 */

import type { EngineExports } from "./types";
import { alloc, readF64, readI32 } from "./memory";

export class SearchSampleError extends Error {
  constructor(
    readonly code: number,
    label: string,
  ) {
    super(`Wasm search sample ${label} failed with code ${code}`);
    this.name = "SearchSampleError";
  }
}

export function sampleUniform(
  exports: EngineExports,
  low: number,
  high: number,
): number {
  const out = alloc(exports, 8);
  const rc = exports.searchSampleUniform(low, high, out);
  if (rc !== 0) throw new SearchSampleError(rc, "uniform");
  return readF64(exports, out, 1)[0]!;
}

export function sampleLogUniform(
  exports: EngineExports,
  low: number,
  high: number,
): number {
  const out = alloc(exports, 8);
  const rc = exports.searchSampleLogUniform(low, high, out);
  if (rc !== 0) throw new SearchSampleError(rc, "log_uniform");
  return readF64(exports, out, 1)[0]!;
}

export function sampleListIndex(exports: EngineExports, n: number): number {
  const out = alloc(exports, 4);
  const rc = exports.searchSampleListIndex(n, out);
  if (rc !== 0) throw new SearchSampleError(rc, "list_index");
  return readI32(exports, out, 1)[0]!;
}

export function factorySearchIterations(exports: EngineExports): number {
  return exports.searchFactoryIterations();
}
