import type { EngineExports, StreamName } from "./types";
import { STREAM } from "./types";
import { alloc, readF64, writeF64, writeI32, readI32 } from "./memory";

function requireOk(code: number, label: string): void {
  if (code !== 0) {
    throw new Error(`Wasm kernel ${label} failed with code ${code}`);
  }
}

export function seedPrng(exports: EngineExports, seed: bigint): void {
  if (seed < 0n) {
    throw new Error("PRNG seed must be an unsigned 64-bit integer (F-14).");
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

export function nextU64(exports: EngineExports): bigint {
  return BigInt.asUintN(64, BigInt(exports.prngNextU64() as bigint | number));
}

export function neumaierSum(exports: EngineExports, values: number[]): number {
  const ptr = alloc(exports, values.length * 8);
  const out = alloc(exports, 8);
  writeF64(exports, ptr, values);
  requireOk(exports.neumaierSum(ptr, values.length, out), "neumaierSum");
  return readF64(exports, out, 1)[0]!;
}

export function mean(exports: EngineExports, values: number[]): number {
  const ptr = alloc(exports, values.length * 8);
  const out = alloc(exports, 8);
  writeF64(exports, ptr, values);
  requireOk(exports.mean(ptr, values.length, out), "mean");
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

export function matmul(
  exports: EngineExports,
  a: number[],
  m: number,
  k: number,
  b: number[],
  n: number,
): number[] {
  const aPtr = alloc(exports, m * k * 8);
  const bPtr = alloc(exports, k * n * 8);
  const outPtr = alloc(exports, m * n * 8);
  writeF64(exports, aPtr, a);
  writeF64(exports, bPtr, b);
  requireOk(exports.matmul(aPtr, m, k, bPtr, n, outPtr), "matmul");
  return Array.from(readF64(exports, outPtr, m * n));
}

export function cholesky(
  exports: EngineExports,
  a: number[],
  n: number,
): number[] {
  const aPtr = alloc(exports, n * n * 8);
  const outPtr = alloc(exports, n * n * 8);
  writeF64(exports, aPtr, a);
  requireOk(exports.cholesky(aPtr, n, outPtr), "cholesky");
  return Array.from(readF64(exports, outPtr, n * n));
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

export function stableSoftmax(
  exports: EngineExports,
  values: number[],
): number[] {
  const ptr = alloc(exports, values.length * 8);
  const out = alloc(exports, values.length * 8);
  writeF64(exports, ptr, values);
  requireOk(exports.stableSoftmax(ptr, values.length, out), "stableSoftmax");
  return Array.from(readF64(exports, out, values.length));
}

export function pairwiseDistance(
  exports: EngineExports,
  a: number[],
  b: number[],
  metric:
    | "euclidean"
    | "manhattan"
    | "minkowski"
    | "cosine"
    | "chebyshev"
    | "hamming",
  p = 2,
): number {
  if (a.length !== b.length) {
    throw new Error("pairwiseDistance shape mismatch");
  }
  const metricId = {
    euclidean: 0,
    manhattan: 1,
    minkowski: 2,
    cosine: 3,
    chebyshev: 4,
    hamming: 5,
  }[metric];
  const aPtr = alloc(exports, a.length * 8);
  const bPtr = alloc(exports, b.length * 8);
  const out = alloc(exports, 8);
  writeF64(exports, aPtr, a);
  writeF64(exports, bPtr, b);
  requireOk(
    exports.pairwiseDistance(aPtr, bPtr, a.length, metricId, p, out),
    "pairwiseDistance",
  );
  return readF64(exports, out, 1)[0]!;
}

export function fisherYates(
  exports: EngineExports,
  n: number,
): number[] {
  const ptr = alloc(exports, n * 4);
  const idx = Int32Array.from({ length: n }, (_, i) => i);
  writeI32(exports, ptr, idx);
  requireOk(exports.fisherYatesShuffleI32(ptr, n), "fisherYates");
  return Array.from(readI32(exports, ptr, n));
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
