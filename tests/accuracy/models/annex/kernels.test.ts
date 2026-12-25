import { describe, expect, it, beforeAll } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);
const wasmPath = path.join(repoRoot, "build/spinoml-engine.wasm");

interface EngineExports {
  memory: WebAssembly.Memory;
  allocBytes(n: number): number;
  prngSeed(seed: bigint): void;
  prngSelectStream(id: number): number;
  prngNextF64(): number;
  neumaierSum(ptr: number, n: number, out: number): number;
  quantileType7(ptr: number, n: number, p: number, out: number): number;
  stableSoftmax(ptr: number, n: number, out: number): number;
  matmul(
    a: number,
    m: number,
    k: number,
    b: number,
    n: number,
    out: number,
  ): number;
  cholesky(a: number, n: number, out: number): number;
}

async function loadEngine(): Promise<EngineExports> {
  if (!fs.existsSync(wasmPath)) {
    throw new Error("Run npm run asbuild before scientific tests");
  }
  const { instance } = await WebAssembly.instantiate(fs.readFileSync(wasmPath), {
    env: {
      abort(): void {
        throw new Error("abort");
      },
    },
  });
  return instance.exports as unknown as EngineExports;
}

function allocF64(exports: EngineExports, values: number[]): number {
  const ptr = exports.allocBytes(values.length * 8);
  new Float64Array(exports.memory.buffer, ptr, values.length).set(values);
  return ptr;
}

function readF64(exports: EngineExports, ptr: number, n = 1): number[] {
  return Array.from(new Float64Array(exports.memory.buffer, ptr, n));
}

describe("Wasm scientific kernels", () => {
  let exports: EngineExports;

  beforeAll(async () => {
    exports = await loadEngine();
  });

  it("PRNG is deterministic for seed 0 / split", () => {
    exports.prngSeed(0n);
    exports.prngSelectStream(0);
    const a = [
      exports.prngNextF64(),
      exports.prngNextF64(),
      exports.prngNextF64(),
    ];
    exports.prngSeed(0n);
    exports.prngSelectStream(0);
    const b = [
      exports.prngNextF64(),
      exports.prngNextF64(),
      exports.prngNextF64(),
    ];
    expect(b).toEqual(a);
  });

  it("named substreams diverge", () => {
    exports.prngSeed(0n);
    exports.prngSelectStream(0);
    const split0 = exports.prngNextF64();
    exports.prngSeed(0n);
    exports.prngSelectStream(1);
    const sample0 = exports.prngNextF64();
    expect(sample0).not.toBe(split0);
  });

  it("Neumaier sum recovers the unit discarded by naive summation", () => {
    const ptr = allocF64(exports, [1e16, 1, -1e16]);
    const out = exports.allocBytes(8);
    expect(exports.neumaierSum(ptr, 3, out)).toBe(0);
    expect(readF64(exports, out)[0]).toBe(1);
  });

  it("Hyndman-Fan type 7 median of 1..4 is 2.5", () => {
    const ptr = allocF64(exports, [1, 2, 3, 4]);
    const out = exports.allocBytes(8);
    expect(exports.quantileType7(ptr, 4, 0.5, out)).toBe(0);
    expect(readF64(exports, out)[0]).toBe(2.5);
  });

  it("stable softmax of equal logits is uniform", () => {
    const ptr = allocF64(exports, [1000, 1000, 1000]);
    const out = exports.allocBytes(24);
    expect(exports.stableSoftmax(ptr, 3, out)).toBe(0);
    for (const v of readF64(exports, out, 3)) {
      expect(Math.abs(v - 1 / 3)).toBeLessThan(1e-12);
    }
  });

  it("matmul matches the closed-form 2x2 product", () => {
    const a = allocF64(exports, [1, 2, 3, 4]);
    const b = allocF64(exports, [5, 6, 7, 8]);
    const out = exports.allocBytes(32);
    expect(exports.matmul(a, 2, 2, b, 2, out)).toBe(0);
    expect(readF64(exports, out, 4)).toEqual([19, 22, 43, 50]);
  });

  it("cholesky of [[4,2],[2,3]]", () => {
    const a = allocF64(exports, [4, 2, 2, 3]);
    const out = exports.allocBytes(32);
    expect(exports.cholesky(a, 2, out)).toBe(0);
    const L = readF64(exports, out, 4);
    expect(L[0]).toBeCloseTo(2, 12);
    expect(L[1]).toBeCloseTo(0, 12);
    expect(L[2]).toBeCloseTo(1, 12);
    expect(L[3]).toBeCloseTo(Math.SQRT2, 12);
  });
});
