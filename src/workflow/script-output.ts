/**
 * The output of a script: the full dataset or a split.
 * - Mode: full dataset / train–test / train–validation / train–validation–test, with two or three
 *   linked percentages that always sum to 100, "Stratify by" (target by default) and the seed.
 * - The split is placed at the earliest valid position: after every step that must
 *   see the whole dataset and before the first step that learns from the data, so those steps
 *   learn from the training part only. A row-mixing step (`beforeSplitOnly`) after a learning step
 *   is a conflict, reported with the move that fixes it.
 */
import { getOperation, hasOperation } from "../pipeline/registry";
import { makeStep } from "../pipeline/serialize";
import type { Pipeline, PipelineStep } from "../pipeline/spec";

export type OutputMode = "full" | "train_test" | "train_val" | "train_val_test";

export interface OutputConfig {
  mode: OutputMode;
  /** Percentages, in part order (train, validation / test, test); they sum to 100. */
  parts: number[];
  stratify: boolean;
  /** Column id; null = the target. */
  stratifyColumn: string | null;
  seed: string;
  /**
   * The datasets of the steps marked with `keepOutput`: split into the same parts as the final
   * dataset ("same", the default when absent), or whole ("full").
   * Same thing in "full" mode.
   */
  intermediate?: "same" | "full";
}

export const DEFAULT_OUTPUT: OutputConfig = { mode: "full", parts: [100], stratify: false, stratifyColumn: null, seed: "0" };

export const SPLIT_STEP_ID = "output_split";

const DEFAULT_PARTS: Record<OutputMode, number[]> = { full: [100], train_test: [80, 20], train_val: [80, 20], train_val_test: [70, 15, 15] };

export function withMode(c: OutputConfig, mode: OutputMode): OutputConfig {
  return { ...c, mode, parts: [...DEFAULT_PARTS[mode]] };
}

export function outputProblems(c: OutputConfig): string[] {
  const out: string[] = [];
  if (c.parts.reduce((a, b) => a + b, 0) !== 100) out.push("The parts must sum to 100 %.");
  if (c.parts.some((p) => p < 1)) out.push("Every part needs at least 1 %.");
  if (!/^\d+$/.test(c.seed.trim())) out.push("The seed must be a whole number.");
  return out;
}

/** The split step that the output stands for (null for the full dataset). */
export function splitStepOf(c: OutputConfig, targetId: string | null): PipelineStep | null {
  if (c.mode === "full") return null;
  const strat = !c.stratify ? { stratify: "none" } : c.stratifyColumn && c.stratifyColumn !== targetId ? { stratify: "column", stratifyColumn: c.stratifyColumn } : { stratify: "target" };
  const common = { ...strat, shuffle: true, seed: c.seed.trim() || "0" };
  const step =
    c.mode === "train_val_test"
      ? makeStep("split_train_val_test", [], { ...common, validation: c.parts[1]! / 100, test: c.parts[2]! / 100 }, { id: SPLIT_STEP_ID })
      : makeStep("split_train_test", [], { ...common, test: c.parts[1]! / 100 }, { id: SPLIT_STEP_ID });
  return step;
}

export interface SplitConflict {
  /** Index of the row-mixing step that comes after a learning step. */
  stepIndex: number;
  message: string;
}

export interface Placement {
  pipeline: Pipeline;
  /** Index in the script before which the split goes (null: no split). */
  splitAt: number | null;
  conflicts: SplitConflict[];
  /** The script already has its own split step. */
  ownSplit: boolean;
}

export function placeSplit(script: Pipeline, c: OutputConfig, targetId: string | null): Placement {
  const steps = script.steps;
  const ownSplit = steps.some((s) => s.enabled && hasOperation(s.opId) && getOperation(s.opId).kind === "split");
  const split = splitStepOf(c, targetId);
  if (!split || ownSplit) return { pipeline: script, splitAt: null, conflicts: [], ownSplit };
  const isLearning = (s: PipelineStep) => s.enabled && hasOperation(s.opId) && getOperation(s.opId).kind === "fitted";
  const firstFit = steps.findIndex(isLearning);
  const at = firstFit < 0 ? steps.length : firstFit;
  const conflicts: SplitConflict[] = [];
  steps.forEach((s, i) => {
    if (i <= at || !s.enabled || !hasOperation(s.opId)) return;
    const op = getOperation(s.opId);
    if (op.beforeSplitOnly) {
      conflicts.push({ stepIndex: i, message: `Step ${i + 1} (“${op.label}”) mixes rows, so it must run on the whole dataset, before the split; but step ${at + 1} learns from the data and must run after the split.` });
    }
  });
  return { pipeline: { ...script, steps: [...steps.slice(0, at), split, ...steps.slice(at)] }, splitAt: at, conflicts, ownSplit };
}
