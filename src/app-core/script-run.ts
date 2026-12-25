/**
 * Running a preprocessing script (MVP plan 4.3, §2.9 several inputs), shared by the website and the
 * Node.js SDK: the checks, the several inputs compiled into one job (`compileMulti`), the job's
 * payload, the run in this thread when no worker runs it, and the run's parts. Pure: no UI.
 */
import type { CanonicalDataset } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import type { RoleMap } from "../workspace/roles";
import type { Pipeline } from "../pipeline/spec";
import { compileMulti } from "../pipeline/multi";
import { runPipeline, type RunResult } from "../pipeline/executor";
import { createDataset } from "../dataset/canonical";
import type { OutputConfig } from "./script-output";

/** One input of a script (letter A, B, C…). */
export interface ScriptSlot {
  letter: string;
  id: string;
  name: string;
  /** The dataset still needs fixing (Data › Fix Dataset): no script runs on it. */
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
}

export interface PreparedScriptRun {
  /** The input the run's output belongs to (A, or the table that survives the combining steps). */
  survivor: ScriptSlot;
  pipeline: Pipeline;
  others: Record<string, CanonicalDataset>;
  untilStep: number | undefined;
  /** Keep every step's output (a step's dataset is downloaded, or the script is short). */
  keep: boolean;
  payload: ScriptRunPayload;
}

/**
 * The run of `pipeline` (the script with the download section's split in place) on `slots`
 * (slot 0 = A). Several slots: the other tables' steps run now (needs `ex`), the survivor's in the job.
 * `others`: the session's other datasets (combining steps may name them); `untilStep`: "Run up to here".
 */
export async function prepareScriptRun(
  ex: EngineExports | null,
  args: { slots: readonly ScriptSlot[]; pipeline: Pipeline; others: Record<string, CanonicalDataset>; untilStep?: number },
): Promise<PreparedScriptRun> {
  const { slots } = args;
  if (!slots.length) throw new Error("No dataset to run the script on.");
  for (const sl of slots) if (sl.needsFixing) throw new Error(`“${sl.name}” needs fixing first (Data › Fix Dataset).`);
  let survivor = slots[0]!;
  let pipeline = args.pipeline;
  let others = Object.fromEntries(Object.entries(args.others).filter(([id]) => id !== survivor.id));
  let untilStep = args.untilStep;
  if (slots.length > 1) {
    if (!ex) throw new Error("The computation engine is not running.");
    const c = await compileMulti(ex, pipeline, Object.fromEntries(slots.map((sl) => [sl.letter, { id: sl.id, dataset: sl.dataset, roles: sl.roles }])), new Map(Object.entries(args.others)));
    survivor = slots.find((sl) => sl.letter === c.survivor)!;
    pipeline = c.pipeline;
    others = Object.fromEntries([...c.datasets].filter(([id]) => id !== survivor.id));
    if (untilStep !== undefined) untilStep = c.mainIndex.filter((k) => k <= untilStep!).length - 1;
  }
  const keep = pipeline.steps.some((s) => s.enabled && s.downloadAfter) || pipeline.steps.length <= 30;
  const payload: ScriptRunPayload = { input: survivor.dataset, roles: survivor.roles, pipeline, others, keep, ...(untilStep !== undefined && untilStep >= 0 ? { untilStep } : {}) };
  return { survivor, pipeline, others, untilStep, keep, payload };
}

/** The job's work in this thread (when no worker runs it). */
export function runScriptPayload(ex: EngineExports, payload: ScriptRunPayload, onProgress?: (p: { stepIndex: number; total: number; label: string }) => void): Promise<RunResult> {
  return runPipeline(ex, payload.input, payload.roles, payload.pipeline, {
    datasets: new Map(Object.entries(payload.others)),
    keepStepOutputs: payload.keep,
    ...(payload.untilStep !== undefined ? { untilStep: payload.untilStep } : {}),
    ...(onProgress ? { onProgress: (p: { stepIndex: number; total: number; label: string }) => onProgress({ stepIndex: p.stepIndex, total: p.total, label: p.label }) } : {}),
  });
}

/** Display name of a partition in the download section's mode ("test" of a train–validation split is "validation"). */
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

/** The rows of `ds` that are in `keep`, in `ds`'s order (for files: no new fingerprint). */
export function rowsIn(ds: CanonicalDataset, keep: ReadonlySet<string>): CanonicalDataset {
  const idx: number[] = [];
  ds.rowIds.forEach((id, i) => keep.has(id) && idx.push(i));
  return { ...ds, rowIds: idx.map((i) => ds.rowIds[i]!), columns: ds.columns.map((c) => ({ ...c, valid: idx.map((i) => c.valid[i]!), values: idx.map((i) => (c.values as unknown[])[i]) as typeof c.values })) };
}

/** The datasets of the steps marked "Also offer this step's dataset for download" (index in the script as it ran). */
export function stepOutputsOf(ran: Pipeline, result: RunResult): Array<{ index: number; opId: string; dataset: CanonicalDataset }> {
  return ran.steps.flatMap((st, i) => {
    const out = result.stepOutputs[i];
    return st.enabled && st.downloadAfter && out ? [{ index: i, opId: st.opId, dataset: out }] : [];
  });
}

/** Steps whose result depends on the order of the rows. */
export const ORDER_OPS: ReadonlySet<string> = new Set(["fill_forward", "fill_backward", "interpolate_linear", "lag", "diff", "rolling", "cumulative", "ewm_mean", "row_number_in_group", "keep_rows_position"]);
