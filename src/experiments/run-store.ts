/**
 * Serializable experiment store (engines plan 7.3, R-G3): frozen snapshots of evaluation runs
 * (runExperiment results), saved as JSON with the project. Snapshots never change; delete is
 * allowed. The model state and fitted pipeline are kept only on request (they belong in model
 * files). Replaces the session-based snapshots (experiments/store.ts) when the UI plan moves.
 */
import type { ExperimentResult } from "../evaluation/protocol";

export const RUN_STORE_FORMAT = "spinoml-experiments/1" as const;

export type StoredRun = Omit<ExperimentResult, "final"> & {
  final: Omit<ExperimentResult["final"], "state" | "fittedPipeline" | "trainOutput"> & {
    state: Record<string, unknown> | null;
    fittedPipeline: ExperimentResult["final"]["fittedPipeline"];
  };
};

export interface RunSnapshot {
  readonly id: string;
  readonly createdOrder: number;
  readonly createdAtIso: string;
  readonly name: string;
  readonly notes: string;
  readonly run: Readonly<StoredRun>;
}

export interface RunStore {
  format: typeof RUN_STORE_FORMAT;
  nextOrder: number;
  snapshots: RunSnapshot[];
}

export function createRunStore(): RunStore {
  return { format: RUN_STORE_FORMAT, nextOrder: 1, snapshots: [] };
}

function deepFreeze<T>(v: T): T {
  if (v && typeof v === "object" && !Object.isFrozen(v)) {
    Object.freeze(v);
    for (const k of Object.keys(v as object)) deepFreeze((v as Record<string, unknown>)[k]);
  }
  return v;
}

/** JSON-safe copy (bigint → string). */
function plain<T>(v: T): T {
  return JSON.parse(JSON.stringify(v, (_k, x) => (typeof x === "bigint" ? x.toString() : x))) as T;
}

export function addRun(store: RunStore, result: ExperimentResult, options: { name?: string; notes?: string; keepModel?: boolean } = {}): RunSnapshot {
  const order = store.nextOrder++;
  const { state, fittedPipeline, trainOutput: _t, ...finalRest } = result.final;
  void _t;
  const run: StoredRun = plain({ ...result, final: { ...finalRest, state: options.keepModel ? state : null, fittedPipeline: options.keepModel ? fittedPipeline : null } });
  const snap: RunSnapshot = deepFreeze({
    id: `run_${String(order).padStart(4, "0")}`,
    createdOrder: order,
    createdAtIso: new Date().toISOString(),
    name: options.name ?? `${result.algorithmId} #${order}`,
    notes: options.notes ?? "",
    run,
  });
  store.snapshots = [...store.snapshots, snap];
  return snap;
}

export function removeRun(store: RunStore, id: string): boolean {
  const n = store.snapshots.length;
  store.snapshots = store.snapshots.filter((s) => s.id !== id);
  return store.snapshots.length < n;
}

export function getRun(store: RunStore, id: string): RunSnapshot | undefined {
  return store.snapshots.find((s) => s.id === id);
}

export function serializeRunStore(store: RunStore): string {
  return JSON.stringify(store);
}

export function parseRunStore(text: string): RunStore {
  const v = JSON.parse(text) as Partial<RunStore>;
  if (v.format !== RUN_STORE_FORMAT) throw new Error(`Not a SpinoML experiment store (format "${String(v.format)}").`);
  if (!Array.isArray(v.snapshots) || typeof v.nextOrder !== "number") throw new Error("Experiment store: missing snapshots.");
  const ids = new Set<string>();
  for (const s of v.snapshots) {
    if (!s || typeof s.id !== "string" || !s.run || typeof s.run.algorithmId !== "string") throw new Error("Experiment store: malformed snapshot.");
    if (ids.has(s.id)) throw new Error(`Experiment store: duplicate id ${s.id}.`);
    ids.add(s.id);
  }
  const maxOrder = Math.max(0, ...v.snapshots.map((s) => s.createdOrder));
  return { format: RUN_STORE_FORMAT, nextOrder: Math.max(v.nextOrder, maxOrder + 1), snapshots: v.snapshots.map((s) => deepFreeze(s)) };
}
