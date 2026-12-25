/**
 * Deterministic shuffle using the Wasm xoshiro256** named streams (F-13).
 * Never uses Math.random.
 */

import type { EngineExports, StreamName } from "../../engine/types";
import { seedPrng, selectStream } from "../../engine/api";
import { alloc, writeI32, readI32 } from "../../engine/memory";

export function fisherYatesIndices(
  exports: EngineExports,
  n: number,
  seed: bigint,
  stream: StreamName,
): number[] {
  if (n < 0) throw new Error("n must be non-negative");
  seedPrng(exports, seed);
  selectStream(exports, stream);
  const ptr = alloc(exports, Math.max(n, 1) * 4);
  if (n === 0) return [];
  writeI32(
    exports,
    ptr,
    Int32Array.from({ length: n }, (_, i) => i),
  );
  const rc = exports.fisherYatesShuffleI32(ptr, n);
  if (rc !== 0) {
    throw new Error(`fisherYatesShuffleI32 failed with code ${rc}`);
  }
  return Array.from(readI32(exports, ptr, n));
}
