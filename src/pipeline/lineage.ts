/**
 * Preprocessing lineage: how a dataset version was made from the data as imported.
 *
 * Every run of a script returns its fitted script (the means, medians, categories, bounds… its steps learned,
 * on the training part when the script splits). The dataset versions and parts of the run keep it, chained
 * run after run, so that:
 * - a model trained on such a dataset keeps it in its model file (no second run of the script);
 * - a prediction replays it on new data as imported, and does not replay it on data that is already
 *   preprocessed (the same run's test part, a processed file read again).
 */
import type { CanonicalDataset } from "../dataset/types";
import { trainedColumn } from "./conform";
import type { FittedPipeline, FittedStep } from "./fitted";
import { hashNumbers } from "../engine/mlp-checkpoint";
import type { NewTable } from "./executor";
import { getOperation, hasOperation, makesTable } from "./registry";

/** The preprocessing chain of a dataset version (absent: not preprocessed by this program). */
export type VersionPrep =
  /** Made from the data as imported by these fitted steps (all runs, in order). */
  | { kind: "fitted"; fitted: FittedPipeline; key: string }
  /** Preprocessed, but the chain cannot be replayed on new data (the reason says why). `learned`: its steps that learned values, and the run where they did. */
  | { kind: "unknown"; reason: string; learned?: { ops: string[]; run: string } };

/** A preparation that cannot be replayed, after the operations of `run` (the fingerprint of its output): other data that went through the same steps in another run have other values. */
function lostPrep(reason: string, before: { ops: string[]; run: string } | undefined, ran: readonly string[], run: string | undefined): VersionPrep {
  const ops = ran.filter((o) => hasOperation(o) && getOperation(o).kind === "fitted");
  const learned = run && ops.length ? { ops: [...new Set([...(before?.ops ?? []), ...ops])], run } : before;
  return { kind: "unknown", reason, ...(learned ? { learned } : {}) };
}

const json = (v: unknown) => JSON.stringify(v, (_k, x: unknown) => (typeof x === "bigint" ? x.toString() : x));

/** Identity of a fitted chain: its steps and their learned states. */
export function fittedKey(f: FittedPipeline): string {
  const text = json({ inputSchema: f.inputSchema.map((c) => [c.name, c.type]), steps: f.steps });
  return hashNumbers(Array.from(text, (ch) => ch.charCodeAt(0)));
}

/** `next` (learned on the output of `prev`) after `prev`: one chain from the data as imported. */
export function chainFitted(prev: FittedPipeline | null, next: FittedPipeline): FittedPipeline {
  if (!prev) return next;
  return {
    ...next,
    sourceFingerprint: prev.sourceFingerprint,
    explorationFit: prev.explorationFit || next.explorationFit,
    inputSchema: prev.inputSchema,
    // The later run knows more (the target is chosen when training).
    inputRoles: { ...prev.inputRoles, ...next.inputRoles },
    steps: [...prev.steps, ...next.steps],
  };
}

/** Steps that choose or order the rows, or leave columns out: the values stay what they were. */
const SAME_VALUES: ReadonlySet<string> = new Set(["drop_columns", "keep_columns", "filter_rows", "sample_rows", "sort_rows", "drop_duplicates", "drop_rows_missing", "outliers_remove_rows"]);

const isSplit = (opId: string) => hasOperation(opId) && getOperation(opId).kind === "split";
/** Steps that make another table: joined columns, rows of several datasets, or one row for each group. */
const newTable = (opId: string) => hasOperation(opId) && makesTable(getOperation(opId));
const changesValues = (opId: string) => !SAME_VALUES.has(opId) && !newTable(opId) && !isSplit(opId);

/** The steps of a chain that changed values. */
const changing = (f: FittedPipeline) => f.steps.map((s, i) => ({ s, i })).filter(({ s }) => !SAME_VALUES.has(s.opId));
const list = (ops: readonly string[]) => [...new Set(ops)].join(", ");

/**
 * The lineage of what a run of a script gives, from the lineage of its inputs and the operations that ran.
 *
 * A table made by a join, by stacking datasets or by grouping rows is a new one: new rows have its columns. Made of data
 * as imported, it is as imported: the steps after it are the preparation. Made of data already prepared, its
 * preparation cannot be replayed. (One exception: the parts of one split, stacked again, keep their preparation.)
 */
export function prepAfterRun(prev: VersionPrep | undefined, run: { fitted?: FittedPipeline | null; table?: NewTable }, opts: { others?: ReadonlyArray<VersionPrep | undefined>; ran?: readonly string[]; run?: string } = {}): VersionPrep | undefined {
  let start = prev;
  let fitted = run.fitted ?? null;
  const ran = opts.ran ?? fitted?.steps.map((s) => s.opId) ?? [];
  const at = ran.map(newTable).lastIndexOf(true);
  if (at >= 0 && fitted && run.table) {
    const inputs = [prev, ...(opts.others ?? [])];
    const before = ran.slice(0, at).filter(changesValues);
    const parts = !before.length && prev?.kind === "fitted" && ran.filter(newTable).every((o) => o === "concat_rows") && inputs.every((p) => p?.kind === "fitted" && p.key === prev.key);
    if (!parts) {
      const lost = inputs.find((p) => p?.kind === "unknown");
      if (lost?.kind === "unknown") return lostPrep(lost.reason, lost.learned, ran, opts.run);
      const ops = [...inputs.flatMap((p) => (p?.kind === "fitted" ? changing(p.fitted).map(({ s }) => s.opId) : [])), ...before];
      if (ops.length) return lostPrep(`other steps (${list(ops)}) prepared the data before ${ran[at] === "group_by" ? "its rows were grouped" : "several datasets were put together"}`, undefined, [...ops, ...ran], opts.run);
      start = undefined;
    }
    fitted = { ...fitted, sourceFingerprint: run.table.fingerprint, inputSchema: run.table.inputSchema, inputRoles: run.table.inputRoles, steps: fitted.steps.slice(run.table.after) };
  }
  if (start?.kind === "unknown") return lostPrep(start.reason, start.learned, ran, opts.run);
  if (!fitted || !fitted.steps.length) return start;
  const chain = chainFitted(start?.kind === "fitted" ? start.fitted : null, fitted);
  return { kind: "fitted", fitted: chain, key: fittedKey(chain) };
}

/**
 * Should a model's preprocessing be replayed on this data?
 * - "apply": the data is as imported (it has columns that exist only before the preprocessing), or it went through the
 *   first steps only (`from`: the first step to replay);
 * - "skip": it is already preprocessed (the same chain made it, or it has only preprocessed columns);
 * - "ask": SpinoML cannot tell (for example scaling keeps the column names): the caller says;
 * - "refuse": it went through other steps, or through the same ones with values learned from other rows.
 */
export type PrepMode = "apply" | "skip" | "ask" | "refuse";

/** The operations that changed values in a chain. */
export const changedBy = (f: FittedPipeline): string[] => [...new Set(changing(f).map(({ s }) => s.opId))];

export interface PrepDecision {
  mode: PrepMode;
  /** Why. */
  why: "same_run" | "first_steps" | "training_data" | "raw_columns" | "processed_columns" | "other_run" | "other_values" | "looks_prepared" | "cannot_tell";
  /** The columns that decided (raw-only or processed-only names); "other_values": the operations. */
  columns: string[];
  /** "apply": the first step to replay (0: all of them). */
  from: number;
}

const stepKey = (s: FittedStep) => json([s.opId, s.opVersion, s.params, s.columnNames, s.state, s.trainingOnly]);

export function decidePrep(fitted: FittedPipeline, data: { prep: VersionPrep | undefined; columns: readonly string[]; fingerprint?: string }): PrepDecision {
  const decided = (mode: PrepMode, why: PrepDecision["why"], columns: string[] = [], from = 0): PrepDecision => ({ mode, why, columns, from });
  if (data.prep?.kind === "fitted" && data.prep.key === fittedKey(fitted)) return decided("skip", "same_run");
  // The very data that the preparation started from.
  if (data.fingerprint && data.fingerprint === fitted.sourceFingerprint) return decided("apply", "training_data");
  // Rows chosen, columns left out: the values are the same before and after.
  if (!changing(fitted).length && !(data.prep?.kind === "fitted" && changing(data.prep.fitted).length)) return decided("apply", "raw_columns");
  // What was done to the data in this program is known: the same steps, with the same learned values, or not.
  const done = data.prep?.kind === "fitted" ? changing(data.prep.fitted) : [];
  if (done.length) {
    const own = changing(fitted);
    const same = done.findIndex(({ s }, k) => !own[k] || stepKey(s) !== stepKey(own[k]!.s));
    if (same >= 0) return decided("refuse", "other_values", [...new Set(done.slice(same).map(({ s }) => s.opId))]);
    return done.length === own.length ? decided("skip", "same_run") : decided("apply", "first_steps", [], own[done.length - 1]!.i + 1);
  }
  const have = new Set(data.columns);
  const notTarget = (n: string) => fitted.inputRoles[n] !== "target";
  const before = new Set(fitted.inputSchema.map((c) => c.name).filter(notTarget));
  const after = new Set(fitted.outputColumns.map((c) => c.name).filter(notTarget));
  // Columns the preprocessing removes (an ID column, a column one-hot encoded…) and columns it makes.
  const rawOnly = [...before].filter((n) => !after.has(n) && have.has(n));
  const processedOnly = [...after].filter((n) => !before.has(n) && have.has(n));
  const unknown = data.prep?.kind === "unknown";
  if (rawOnly.length && !processedOnly.length) return decided("apply", "raw_columns", rawOnly);
  if (processedOnly.length && !rawOnly.length) return decided("skip", unknown ? "other_run" : "processed_columns", processedOnly);
  // The steps make columns (past values, indicators…), and the data has none of them.
  if (!processedOnly.length && [...after].some((n) => !before.has(n))) return decided("apply", "raw_columns");
  return decided("ask", unknown ? "other_run" : "cannot_tell");
}

/** The rest of a preparation, for data that went through its first steps: the steps from `from`, on the columns that these data have. */
export function restOf(fitted: FittedPipeline, from: number, ds: CanonicalDataset): FittedPipeline {
  const has = new Set(ds.columns.map((c) => c.meta.name));
  // The target can be absent from new rows: the steps still know its name.
  const target = fitted.inputSchema.filter((c) => fitted.inputRoles[c.name] === "target" && !has.has(c.name));
  return { ...fitted, steps: fitted.steps.slice(from), inputSchema: [...ds.columns.map(trainedColumn), ...target] };
}
