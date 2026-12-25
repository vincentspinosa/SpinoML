/**
 * Preprocessing lineage: how a dataset version was made from the data as imported.
 *
 * Every Preprocessing run returns its fitted script (the means, medians, categories, bounds… its
 * steps learned, on the training part when the script splits). The dataset versions and parts the
 * run saves keep it, chained run after run, so that:
 * - a model trained on such a dataset keeps it in its model file (no second run of the script);
 * - Predict replays it on new data as imported, and does not replay it on data that is already
 *   preprocessed (the same run's test part, a processed file imported again).
 */
import type { FittedPipeline } from "./fitted";
import { hashNumbers } from "../engine/mlp-checkpoint";
import { isCombining } from "./multi";

/** The preprocessing chain of a dataset version (absent: not preprocessed in this session). */
export type VersionPrep =
  /** Made from the data as imported by these fitted steps (all runs, in order). */
  | { kind: "fitted"; fitted: FittedPipeline; key: string }
  /** Preprocessed, but the chain cannot be replayed on new data (the reason says why). */
  | { kind: "unknown"; reason: string };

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
    // Roles of the imported columns first; the columns the first runs made keep the later runs' roles.
    inputRoles: { ...next.inputRoles, ...prev.inputRoles },
    steps: [...prev.steps, ...next.steps],
  };
}

/** The lineage of what a Preprocessing run saves, from the lineage of its input version. */
export function prepAfterRun(prev: VersionPrep | undefined, fitted: FittedPipeline | null | undefined, opts: { multiInput: boolean }): VersionPrep | undefined {
  if (opts.multiInput || fitted?.steps.some((s) => isCombining(s.opId))) {
    return { kind: "unknown", reason: "it was made by a script that combines several datasets" };
  }
  if (prev?.kind === "unknown") return prev;
  if (!fitted || !fitted.steps.length) return prev;
  const chain = chainFitted(prev?.kind === "fitted" ? prev.fitted : null, fitted);
  return { kind: "fitted", fitted: chain, key: fittedKey(chain) };
}

/**
 * Should Predict replay a model's preprocessing on this data?
 * - "apply": the data is as imported (it has columns that exist only before the preprocessing);
 * - "skip": it is already preprocessed (the same chain made it, or it has only preprocessed columns);
 * - "ask": SpinoML cannot tell (for example scaling keeps the column names): the user says.
 */
export type PrepMode = "apply" | "skip" | "ask";

export interface PrepDecision {
  mode: PrepMode;
  /** Why, in words (shown on Predict). */
  why: "same_run" | "raw_columns" | "processed_columns" | "other_run" | "cannot_tell";
  /** The columns that decided (raw-only or processed-only names). */
  columns: string[];
}

export function decidePrep(fitted: FittedPipeline, data: { prep: VersionPrep | undefined; columns: readonly string[] }): PrepDecision {
  if (data.prep?.kind === "fitted" && data.prep.key === fittedKey(fitted)) return { mode: "skip", why: "same_run", columns: [] };
  const have = new Set(data.columns);
  const notTarget = (n: string) => fitted.inputRoles[n] !== "target";
  const before = new Set(fitted.inputSchema.map((c) => c.name).filter(notTarget));
  const after = new Set(fitted.outputColumns.map((c) => c.name).filter(notTarget));
  // Columns the preprocessing removes (an ID column, a column one-hot encoded…) and columns it makes.
  const rawOnly = [...before].filter((n) => !after.has(n) && have.has(n));
  const processedOnly = [...after].filter((n) => !before.has(n) && have.has(n));
  const otherRun = data.prep !== undefined;
  if (rawOnly.length && !processedOnly.length) return { mode: "apply", why: "raw_columns", columns: rawOnly };
  if (processedOnly.length && !rawOnly.length) return { mode: "skip", why: otherRun ? "other_run" : "processed_columns", columns: processedOnly };
  return { mode: "ask", why: otherRun ? "other_run" : "cannot_tell", columns: [] };
}
