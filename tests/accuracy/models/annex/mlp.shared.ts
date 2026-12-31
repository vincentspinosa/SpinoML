/** Wasm memory helpers for the MLP annex suites. */
import type { EngineExports } from "../../../../src/engine/types";
import { alloc, readF64, writeF64, writeI32 } from "../../../../src/engine/memory";

export const f64 = (ex: EngineExports, v: number[]) => {
  const p = alloc(ex, Math.max(v.length, 1) * 8);
  writeF64(ex, p, v);
  return p;
};
export const i32 = (ex: EngineExports, v: number[]) => {
  const p = alloc(ex, Math.max(v.length, 1) * 4);
  writeI32(ex, p, v);
  return p;
};
export { alloc, readF64 };
