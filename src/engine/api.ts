import type { EngineExports, StreamName } from "./types";
import { STREAM } from "./types";
import { alloc, readF64, writeF64 } from "./memory";

function requireOk(code: number, label: string): void {
  if (code !== 0) {
    throw new Error(`Wasm kernel ${label} failed with code ${code}`);
  }
}

export function seedPrng(exports: EngineExports, seed: bigint): void {
  if (seed < 0n) {
    throw new Error("PRNG seed must be an unsigned 64-bit integer.");
  }
  exports.prngSeed(seed);
}

export function selectStream(exports: EngineExports, name: StreamName): void {
  const id = STREAM[name];
  const rc = exports.prngSelectStream(id);
  if (rc !== 0) {
    throw new Error(`prngSelectStream(${name}) failed with code ${rc}`);
  }
}

export function nextF64(exports: EngineExports): number {
  return exports.prngNextF64();
}

export function neumaierSum(exports: EngineExports, values: number[]): number {
  const ptr = alloc(exports, values.length * 8);
  const out = alloc(exports, 8);
  writeF64(exports, ptr, values);
  requireOk(exports.neumaierSum(ptr, values.length, out), "neumaierSum");
  return readF64(exports, out, 1)[0]!;
}

export function variance(
  exports: EngineExports,
  values: number[],
  ddof: 0 | 1,
): number {
  const ptr = alloc(exports, values.length * 8);
  const out = alloc(exports, 8);
  writeF64(exports, ptr, values);
  requireOk(exports.variance(ptr, values.length, ddof, out), "variance");
  return readF64(exports, out, 1)[0]!;
}

export function quantileType7(
  exports: EngineExports,
  sortedFinite: number[],
  p: number,
): number {
  const ptr = alloc(exports, sortedFinite.length * 8);
  const out = alloc(exports, 8);
  writeF64(exports, ptr, sortedFinite);
  requireOk(
    exports.quantileType7(ptr, sortedFinite.length, p, out),
    "quantileType7",
  );
  return readF64(exports, out, 1)[0]!;
}

export function svdThin(
  exports: EngineExports,
  a: number[],
  m: number,
  n: number,
): { u: number[]; s: number[]; vt: number[] } {
  const aPtr = alloc(exports, m * n * 8);
  const uPtr = alloc(exports, m * n * 8);
  const sPtr = alloc(exports, n * 8);
  const vtPtr = alloc(exports, n * n * 8);
  writeF64(exports, aPtr, a);
  requireOk(exports.svdThin(aPtr, m, n, uPtr, sPtr, vtPtr, 64), "svdThin");
  return {
    u: Array.from(readF64(exports, uPtr, m * n)),
    s: Array.from(readF64(exports, sPtr, n)),
    vt: Array.from(readF64(exports, vtPtr, n * n)),
  };
}
