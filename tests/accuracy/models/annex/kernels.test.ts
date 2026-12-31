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

describe("sums, quantiles and random streams of the engine", () => {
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
});
