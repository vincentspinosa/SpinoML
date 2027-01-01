import { needRoom } from "../core/room";
import type { EngineExports } from "./types";

/** Grow Wasm memory if needed and return a pointer to `byteLength` zeroed bytes. */
export function alloc(exports: EngineExports, byteLength: number): number {
  if (!(byteLength > 0)) throw new Error('There is nothing to compute on: the data, or a part of the split, has no row. Give more rows, or learn from all of them with protocol: { kind: "none" }.');
  // Wasm takes and returns i32. An address above 2 GiB arrives negative: >>> 0 restores it. A size above 4 GiB would be taken for a small one.
  const ptr = byteLength < 2 ** 31 ? exports.allocBytes(byteLength) >>> 0 : 0;
  if (!ptr) {
    throw new Error(
      "Wasm linear memory allocation failed (growth refused). Reduce dataset size or free memory.",
    );
  }
  return ptr;
}

export function writeF64(
  exports: EngineExports,
  ptr: number,
  values: ArrayLike<number>,
): void {
  const view = new Float64Array(exports.memory.buffer, ptr, values.length);
  view.set(values);
}

export function readF64(
  exports: EngineExports,
  ptr: number,
  length: number,
): Float64Array {
  needRoom(8 * length); // It becomes a list.
  return new Float64Array(exports.memory.buffer, ptr, length).slice();
}

export function writeI32(
  exports: EngineExports,
  ptr: number,
  values: ArrayLike<number>,
): void {
  const view = new Int32Array(exports.memory.buffer, ptr, values.length);
  view.set(values);
}

export function readI32(
  exports: EngineExports,
  ptr: number,
  length: number,
): Int32Array {
  needRoom(8 * length);
  return new Int32Array(exports.memory.buffer, ptr, length).slice();
}

/**
 * Arena scope of one job: every Wasm buffer allocated while `fn` runs is freed
 * when the outermost concurrent job ends. Results must be copied into JS arrays (all wrappers do).
 * Overlapping jobs (two runs awaiting at once) share one scope, freed when the last one ends.
 */
const scopes = new WeakMap<EngineExports, { depth: number; mark: number; alone: boolean }>();
/** `alone`: nothing else uses this engine meanwhile (a worker thread runs one job at a time), see `freeAfterStep`. */
export async function withArenaScope<T>(exports: EngineExports, fn: () => Promise<T>, alone = false): Promise<T> {
  let s = scopes.get(exports);
  if (!s || s.depth === 0) {
    s = { depth: 0, mark: exports.heapMark() >>> 0, alone };
    scopes.set(exports, s);
  }
  s.depth++;
  try {
    return await fn();
  } finally {
    s.depth--;
    if (s.depth === 0) exports.heapReset(s.mark);
  }
}

/** Free the Wasm buffers that `fn` allocated. `fn` is synchronous, so nothing else allocates meanwhile, and returns JS values. */
export function freeAfter<T>(exports: EngineExports, fn: () => T): T {
  const mark = exports.heapMark() >>> 0;
  try {
    return fn();
  } finally {
    exports.heapReset(mark);
  }
}

/**
 * One step of a long job (a fold, a candidate of a search): its buffers are freed at its end, so that
 * the memory in use is that of one step and not of all. Only in a job that has the engine for itself:
 * elsewhere, another run may have allocated buffers meanwhile, and the end of the job frees everything.
 */
export async function freeAfterStep<T>(exports: EngineExports, fn: () => Promise<T>): Promise<T> {
  if (!scopes.get(exports)?.alone) return fn();
  const mark = exports.heapMark() >>> 0;
  try {
    return await fn();
  } finally {
    exports.heapReset(mark);
  }
}

/**
 * Write a packed tree-node array (CART / boosting: 4 f64 per node, isolation forest: 3) back into
 * Wasm memory. Each node's first f64 packs two i32 (feature, left child); a leaf stores (−1, −1),
 * whose bit pattern is a NaN. JavaScript may canonicalize NaN payloads (copies, JSON turns NaN
 * into null), which would turn a leaf into a node with a garbage child index. Any NaN / null /
 * missing first word is therefore written back as the leaf pair (−1, −1): internal nodes always
 * have a non-negative left child, so their first word is never NaN.
 */
export function writeTreeNodes(exports: EngineExports, ptr: number, nodes: ArrayLike<number | null>, strideF64: 3 | 4): void {
  const n = nodes.length;
  const f = new Float64Array(exports.memory.buffer, ptr, n);
  for (let k = 0; k < n; k++) {
    const v = nodes[k];
    f[k] = typeof v === "number" ? v : NaN;
  }
  const iv = new Int32Array(exports.memory.buffer, ptr, n * 2);
  for (let k = 0; k < n; k += strideF64) {
    const v = nodes[k];
    if (typeof v !== "number" || Number.isNaN(v)) {
      iv[2 * k] = -1;
      iv[2 * k + 1] = -1;
    }
  }
}
