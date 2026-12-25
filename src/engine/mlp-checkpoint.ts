/**
 * MLP pause / resume (engines plan F-50, MVP D10). A training checkpoint holds, for one run:
 *  - the long fits that finished (fold models, kept with the PRNG state after them: replayed, not retrained);
 *  - the fit in progress at its last chunk boundary: weights, optimizer buffers (m, v, s, gradient),
 *    best-validation weights, batch-norm statistics, row order, loop state (early stopping, plateau,
 *    learning rate, one-cycle step), the whole PRNG (every named stream), the Adam step and the loss
 *    history.
 * Continuing from it gives the same model as an uninterrupted run (same data, settings and seed).
 */
import type { ResumeSession } from "../core/progress";
import { alloc } from "./memory";
import type { EngineExports } from "./types";

/** Full state of a chunked MLP fit at a chunk boundary. */
export interface MlpChunkState {
  kind: "mlp-chunk";
  version: 1;
  /** Shape, data and settings this state belongs to (checked on resume). */
  signature: string;
  /** Epochs finished. */
  epoch: number;
  epochs: number;
  adamT: number;
  params: Float64Array;
  grad: Float64Array;
  m: Float64Array;
  v: Float64Array;
  s: Float64Array;
  best: Float64Array | null;
  bn: Float64Array | null;
  /** Row order (shuffled in place epoch after epoch). */
  indices: Int32Array;
  /** Loss per finished epoch. */
  history: Float64Array;
  /** Kernel loop state (mlpGetResume). */
  loop: Float64Array;
  /** Whole PRNG (prngSaveAll). */
  prng: Uint8Array;
}

export interface FinishedFit {
  index: number;
  result: unknown;
  prng: Uint8Array;
}

export const CHECKPOINT_FORMAT = "spinoml-training-checkpoint";

export interface TrainingCheckpoint {
  format: typeof CHECKPOINT_FORMAT;
  version: 1;
  /** Long fits that finished in this run (replayed on resume). */
  finished: FinishedFit[];
  /** The fit in progress at its last chunk boundary. */
  partial: { index: number; state: MlpChunkState } | null;
  /** Set by the host: what this training is (algorithm, settings, data, validation) — checked on resume. */
  key?: string;
  /** Set by the host: shown in the resume dialog and the file name. */
  label?: string;
  createdAt?: string;
}

/** Copy of the whole PRNG (every named stream). */
export function savePrng(ex: EngineExports): Uint8Array {
  const n = ex.prngSnapshotWords() * 8;
  const p = alloc(ex, n);
  ex.prngSaveAll(p);
  return new Uint8Array(ex.memory.buffer, p, n).slice();
}

export function loadPrng(ex: EngineExports, bytes: Uint8Array): void {
  const n = ex.prngSnapshotWords() * 8;
  if (bytes.length !== n) throw new Error("The checkpoint's random-number state does not fit this engine version.");
  const p = alloc(ex, n);
  new Uint8Array(ex.memory.buffer, p, n).set(bytes);
  if (ex.prngLoadAll(p) !== 0) throw new Error("The checkpoint's random-number state is invalid.");
}

/** FNV-1a over the bytes of the values (training data identity for the signature). */
export function hashNumbers(values: ArrayLike<number>): string {
  const f = new Float64Array(1);
  const u = new Uint32Array(f.buffer);
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < values.length; i++) {
    f[0] = values[i]!;
    h1 = Math.imul(h1 ^ u[0]!, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ u[1]!, 0x811c9dc5) >>> 0;
  }
  return `${values.length}:${h1.toString(16)}${h2.toString(16)}`;
}

/** Resume session over a checkpoint; `emit` receives a new checkpoint at each chunk boundary and finished fit. */
export function createResumeSession(from: TrainingCheckpoint | null, emit: (cp: TrainingCheckpoint) => void, every = 0): ResumeSession {
  let next = 0;
  const finished = new Map<number, FinishedFit>((from?.finished ?? []).map((f) => [f.index, f]));
  const partial = from?.partial ?? null;
  const snapshot = (p: TrainingCheckpoint["partial"]): TrainingCheckpoint => ({ format: CHECKPOINT_FORMAT, version: 1, finished: [...finished.values()], partial: p });
  return {
    every,
    begin: () => next++,
    finished: (i) => finished.get(i),
    partial: (i) => (partial && partial.index === i ? partial.state : undefined),
    onChunk: (i, state) => emit(snapshot({ index: i, state: state as MlpChunkState })),
    onFinished: (i, r) => {
      const rec = r as { result: unknown; prng: Uint8Array };
      finished.set(i, { index: i, result: rec.result, prng: rec.prng });
      emit(snapshot(null));
    },
  };
}

/** Epochs done / total of the fit in progress (null when none). */
export function checkpointProgress(cp: TrainingCheckpoint): { fit: number; epoch: number; epochs: number; finishedFits: number } | null {
  return cp.partial ? { fit: cp.partial.index, epoch: cp.partial.state.epoch, epochs: cp.partial.state.epochs, finishedFits: cp.finished.length } : null;
}

function b64(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
function unb64(s: string): Uint8Array {
  const bin = atob(s);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
const bytesOf = (a: ArrayBufferView) => new Uint8Array(a.buffer, a.byteOffset, a.byteLength);

/** JSON text of a checkpoint: typed arrays as little-endian base64, non-finite numbers kept. */
export function serializeCheckpoint(cp: TrainingCheckpoint): string {
  return JSON.stringify(cp, (_k, v: unknown) => {
    if (typeof v === "number" && !Number.isFinite(v)) return { $n: String(v) };
    // Typed arrays by tag, not instanceof: a checkpoint cloned from a worker may come from another realm.
    if (ArrayBuffer.isView(v)) {
      const tag = Object.prototype.toString.call(v);
      const t = tag === "[object Float64Array]" ? "f64" : tag === "[object Int32Array]" ? "i32" : tag === "[object Uint8Array]" ? "u8" : null;
      if (!t) throw new Error(`Unexpected ${tag} in a checkpoint.`);
      return { $t: t, b: b64(bytesOf(v)) };
    }
    return v;
  });
}

export function parseCheckpoint(text: string): TrainingCheckpoint {
  let cp: TrainingCheckpoint;
  try {
    cp = JSON.parse(text, (_k, v: unknown) => {
      if (v && typeof v === "object" && !Array.isArray(v)) {
        const o = v as { $n?: string; $t?: string; b?: string };
        if (typeof o.$n === "string" && Object.keys(o).length === 1) return Number(o.$n);
        if (typeof o.$t === "string" && typeof o.b === "string" && Object.keys(o).length === 2) {
          const u = unb64(o.b);
          if (o.$t === "u8") return u;
          const buf = u.buffer.slice(u.byteOffset, u.byteOffset + u.byteLength);
          return o.$t === "f64" ? new Float64Array(buf) : new Int32Array(buf);
        }
      }
      return v;
    }) as TrainingCheckpoint;
  } catch {
    throw new Error("This file is not a SpinoML training checkpoint (not JSON).");
  }
  if (!cp || cp.format !== CHECKPOINT_FORMAT) throw new Error("This file is not a SpinoML training checkpoint.");
  if (cp.version !== 1) throw new Error(`Checkpoint version ${String(cp.version)} is not supported.`);
  return cp;
}
