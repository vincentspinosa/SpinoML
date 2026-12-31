/**
 * Running a script: the checks, the several inputs compiled into one job (`compileMulti`), the job's
 * payload, the run in this thread when no worker runs it, and the run's parts.
 */
import type { CanonicalDataset } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import type { RoleMap } from "../dataset/roles";
import type { Pipeline } from "../pipeline/spec";
import { compileMulti } from "../pipeline/multi";
import { type RunResult } from "../pipeline/executor";
import { createDataset } from "../dataset/canonical";
import type { OutputConfig } from "./script-output";

/** One input of a script (letter A, B, C…). */
export interface ScriptSlot {
  letter: string;
  id: string;
  name: string;
  /** The dataset still needs fixing (`fixData`): no script runs on it. */
  needsFixing: boolean;
  dataset: CanonicalDataset;
  roles: RoleMap;
}

/** What the "pipeline.run" job receives. */
export interface ScriptRunPayload {
  input: CanonicalDataset;
  roles: RoleMap;
  pipeline: Pipeline;
  others: Record<string, CanonicalDataset>;
  keep: boolean;
  untilStep?: number;
  /** The datasets' names by id ("": the input). */
  names?: Record<string, string>;
  /** Their column roles by id. */
  otherRoles?: Record<string, RoleMap>;
}

export interface PreparedScriptRun {
  /** The input the run's output belongs to (A, or the table that survives the combining steps). */
  survivor: ScriptSlot;
  pipeline: Pipeline;
  others: Record<string, CanonicalDataset>;
  untilStep: number | undefined;
  /** Keep every step's output (a step's dataset is asked for, or the script is short). */
  keep: boolean;
  payload: ScriptRunPayload;
}

/**
 * The run of `pipeline` (the script with the split of its output in place) on `slots`
 * (slot 0 = A). Several slots: the other tables' steps run now (needs `ex`), the survivor's in the job.
 * `others`: other datasets that the combining steps may name; `untilStep`: the last step to run.
 */
export async function prepareScriptRun(
  ex: EngineExports | null,
  args: { slots: readonly ScriptSlot[]; pipeline: Pipeline; others: Record<string, CanonicalDataset>; untilStep?: number },
): Promise<PreparedScriptRun> {
  const { slots } = args;
  if (!slots.length) throw new Error("No dataset to run the script on.");
  for (const sl of slots) if (sl.needsFixing) throw new Error(`“${sl.name}” needs fixing first (fixData).`);
  let survivor = slots[0]!;
  let pipeline = args.pipeline;
  let others = Object.fromEntries(Object.entries(args.others).filter(([id]) => id !== survivor.id));
  let untilStep = args.untilStep;
  let names: Record<string, string> = {};
  let otherRoles: Record<string, RoleMap> = {};
  if (slots.length > 1) {
    if (!ex) throw new Error("The computation engine is not running.");
    const c = await compileMulti(ex, pipeline, Object.fromEntries(slots.map((sl) => [sl.letter, { id: sl.id, name: sl.name, dataset: sl.dataset, roles: sl.roles }])), new Map(Object.entries(args.others)));
    survivor = slots.find((sl) => sl.letter === c.survivor)!;
    pipeline = c.pipeline;
    names = { ...Object.fromEntries(c.names), "": survivor.name };
    otherRoles = Object.fromEntries(c.roles);
    others = Object.fromEntries([...c.datasets].filter(([id]) => id !== survivor.id));
    if (untilStep !== undefined) untilStep = c.mainIndex.filter((k) => k <= untilStep!).length - 1;
  }
  const keep = pipeline.steps.some((s) => s.enabled && s.keepOutput) || pipeline.steps.length <= 30;
  const payload: ScriptRunPayload = { input: survivor.dataset, roles: survivor.roles, pipeline, others, keep, names, otherRoles, ...(untilStep !== undefined && untilStep >= 0 ? { untilStep } : {}) };
  return { survivor, pipeline, others, untilStep, keep, payload };
}

/** Name of a partition in the mode of the output ("test" of a train–validation split is "validation"). */
export function partitionLabel(name: string, c: OutputConfig | null): string {
  if (c?.mode === "train_val" && name === "test") return "validation";
  return name;
}

/** Rows of `ds` whose row id is in `ids`, as a dataset with id `id`. */
export async function subsetRows(ds: CanonicalDataset, ids: readonly string[], id: string): Promise<CanonicalDataset> {
  const keep = new Set(ids);
  const idx: number[] = [];
  ds.rowIds.forEach((r, i) => keep.has(r) && idx.push(i));
  const columns = ds.columns.map((c) => ({ ...c, valid: idx.map((i) => c.valid[i]!), values: idx.map((i) => (c.values as unknown[])[i]) as typeof c.values }));
  return createDataset({ id, columns, rowCount: idx.length, rowIds: idx.map((i) => ds.rowIds[i]!), parentFingerprint: ds.fingerprint });
}

/** The datasets of the steps marked with `keepOutput` (index in the script as it ran). */
export function stepOutputsOf(ran: Pipeline, result: RunResult): Array<{ index: number; opId: string; dataset: CanonicalDataset }> {
  return ran.steps.flatMap((st, i) => {
    const out = result.stepOutputs[i];
    return st.enabled && st.keepOutput && out ? [{ index: i, opId: st.opId, dataset: out }] : [];
  });
}

/** Steps whose result depends on the order of the rows. */
export { READS_NEIGHBOURS as ORDER_OPS } from "../pipeline/fitted";
