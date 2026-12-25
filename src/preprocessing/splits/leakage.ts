/**
 * Leakage-safe learned preprocessing (F-52).
 * Predictive mode: fit only on training (or fold-train) row indices.
 * Exploration mode: fit on the full table is allowed with a warning flag.
 * Cross-validation must call fit per fold train indices — never once before the loop.
 */

import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import * as pre from "../../engine/preprocess-api";
import type { FitMode } from "./types";

const EXACT_INT_MAX = 9007199254740992;

export class LeakageBlockedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "LeakageBlockedError";
  }
}

export interface FitContext {
  mode: FitMode;
  /** Row indices allowed for fitting. Required in predictive mode. */
  fitRowIndices?: number[];
  /** Labels of partitions included in the fit (for diagnostics). */
  fitPartitionLabels?: string[];
}

export interface FittedParams {
  kind:
    | "standard"
    | "minmax"
    | "robust"
    | "maxabs"
    | "decimal"
    | "pareto"
    | "impute_mean"
    | "impute_median"
    | "column_norm";
  params: number[];
  constant: boolean;
  columnId: string;
  fitRowCount: number;
  mode: FitMode;
  /** Present when exploration fit used the full table. */
  explorationWarning?: string;
}

function requireFitIndices(ctx: FitContext, nRows: number): number[] {
  if (ctx.mode === "exploration") {
    if (ctx.fitRowIndices && ctx.fitRowIndices.length > 0) {
      return ctx.fitRowIndices;
    }
    return Array.from({ length: nRows }, (_, i) => i);
  }
  if (!ctx.fitRowIndices || ctx.fitRowIndices.length === 0) {
    throw new LeakageBlockedError(
      "Predictive fit requires explicit training row indices (F-52)",
    );
  }
  for (const i of ctx.fitRowIndices) {
    if (!Number.isInteger(i) || i < 0 || i >= nRows) {
      throw new Error(`Fit row index out of range: ${i}`);
    }
  }
  const labels = ctx.fitPartitionLabels ?? [];
  for (const lab of labels) {
    if (lab === "validation" || lab === "test") {
      throw new LeakageBlockedError(
        `Fitting learned preprocessing on ${lab} rows is blocked in predictive mode (F-52)`,
      );
    }
  }
  return ctx.fitRowIndices;
}

function extractColumn(col: ColumnData): { values: number[]; valid: boolean[] } {
  const values: number[] = [];
  const valid = [...col.valid];
  for (let i = 0; i < col.values.length; i++) {
    if (!col.valid[i]) {
      values.push(0);
      continue;
    }
    if (col.meta.storedType === "Float") {
      values.push(col.values[i] as number);
    } else if (col.meta.storedType === "Integer") {
      const v = col.values[i] as bigint;
      if (v < -BigInt(EXACT_INT_MAX) || v > BigInt(EXACT_INT_MAX)) {
        throw new Error(
          `Integer column ${col.meta.name} exceeds exact binary64 range (F-03)`,
        );
      }
      values.push(Number(v));
    } else if (col.meta.storedType === "Boolean") {
      values.push(col.values[i] ? 1 : 0);
    } else {
      throw new Error(
        `Column ${col.meta.name} type ${col.meta.storedType} is not numeric`,
      );
    }
  }
  return { values, valid };
}

function subset(
  values: number[],
  valid: boolean[],
  indices: number[],
): { values: number[]; valid: boolean[] } {
  return {
    values: indices.map((i) => values[i]!),
    valid: indices.map((i) => valid[i]!),
  };
}

function findCol(ds: CanonicalDataset, columnId: string): ColumnData {
  const col =
    ds.columns.find((c) => c.meta.id === columnId) ??
    ds.columns.find((c) => c.meta.name === columnId);
  if (!col) throw new Error(`Unknown column ${columnId}`);
  return col;
}

function explorationNote(ctx: FitContext): string | undefined {
  if (ctx.mode !== "exploration") return undefined;
  return "Exploration fit used the selected rows; fitted state must not be reused for evaluation (F-52)";
}

export function fitStandardLeakSafe(
  exports: EngineExports,
  ds: CanonicalDataset,
  columnId: string,
  ctx: FitContext,
): FittedParams {
  const col = findCol(ds, columnId);
  const { values, valid } = extractColumn(col);
  const idx = requireFitIndices(ctx, values.length);
  const sub = subset(values, valid, idx);
  const fit = pre.fitStandard(exports, sub.values, sub.valid);
  const note = explorationNote(ctx);
  const base: FittedParams = {
    kind: "standard",
    params: fit.params,
    constant: fit.constant,
    columnId: col.meta.id,
    fitRowCount: idx.length,
    mode: ctx.mode,
  };
  if (note) base.explorationWarning = note;
  return base;
}

export function fitMinMaxLeakSafe(
  exports: EngineExports,
  ds: CanonicalDataset,
  columnId: string,
  ctx: FitContext,
): FittedParams {
  const col = findCol(ds, columnId);
  const { values, valid } = extractColumn(col);
  const idx = requireFitIndices(ctx, values.length);
  const sub = subset(values, valid, idx);
  const fit = pre.fitMinMax(exports, sub.values, sub.valid);
  const note = explorationNote(ctx);
  const base: FittedParams = {
    kind: "minmax",
    params: fit.params,
    constant: fit.constant,
    columnId: col.meta.id,
    fitRowCount: idx.length,
    mode: ctx.mode,
  };
  if (note) base.explorationWarning = note;
  return base;
}

export function fitImputeLeakSafe(
  exports: EngineExports,
  ds: CanonicalDataset,
  columnId: string,
  kind: "mean" | "median",
  ctx: FitContext,
): FittedParams {
  const col = findCol(ds, columnId);
  const { values, valid } = extractColumn(col);
  const idx = requireFitIndices(ctx, values.length);
  const sub = subset(values, valid, idx);
  const fill = pre.fitImputeStat(exports, sub.values, sub.valid, kind);
  const note = explorationNote(ctx);
  const base: FittedParams = {
    kind: kind === "mean" ? "impute_mean" : "impute_median",
    params: [fill],
    constant: false,
    columnId: col.meta.id,
    fitRowCount: idx.length,
    mode: ctx.mode,
  };
  if (note) base.explorationWarning = note;
  return base;
}

/** Transform any partition using previously fitted params (fit must already be leakage-safe). */
export function transformWithFitted(
  exports: EngineExports,
  ds: CanonicalDataset,
  fitted: FittedParams,
  options: { range?: "[0,1]" | "[-1,1]" } = {},
): { values: number[]; valid: boolean[]; indicator?: boolean[] } {
  const col = findCol(ds, fitted.columnId);
  const { values, valid } = extractColumn(col);
  switch (fitted.kind) {
    case "standard":
    case "pareto":
      return pre.transformCenterScale(
        exports,
        values,
        valid,
        fitted.params[0]!,
        fitted.params[1]!,
      );
    case "minmax": {
      const [lo, hi] = options.range === "[-1,1]" ? [-1, 1] : [0, 1];
      return pre.transformMinMax(
        exports,
        values,
        valid,
        fitted.params[0]!,
        fitted.params[1]!,
        lo,
        hi,
      );
    }
    case "robust":
      return pre.transformCenterScale(
        exports,
        values,
        valid,
        fitted.params[0]!,
        fitted.params[1]!,
      );
    case "decimal":
      return pre.transformDivPow10(exports, values, valid, fitted.params[0]!); // params[0] = exponent j
    case "maxabs":
    case "column_norm":
      return pre.transformDivide(exports, values, valid, fitted.params[0]!);
    case "impute_mean":
    case "impute_median":
      return pre.transformImpute(exports, values, valid, fitted.params[0]!);
    default: {
      const _exhaustive: never = fitted.kind;
      throw new Error(`Unknown fitted kind: ${_exhaustive}`);
    }
  }
}

/**
 * Per-fold CV helper: fit on fold.trainIndices only, then transform the full column.
 * Call once per fold — never fit once outside the loop (F-47/F-52).
 */
export function fitTransformFoldStandard(
  exports: EngineExports,
  ds: CanonicalDataset,
  columnId: string,
  trainIndices: number[],
): { fitted: FittedParams; transformed: { values: number[]; valid: boolean[] } } {
  const fitted = fitStandardLeakSafe(exports, ds, columnId, {
    mode: "predictive",
    fitRowIndices: trainIndices,
    fitPartitionLabels: ["train"],
  });
  const transformed = transformWithFitted(exports, ds, fitted);
  return { fitted, transformed };
}

/** Assert a predictive pipeline never lists validation/test as fit sources. */
export function assertPredictiveFitPartitions(labels: string[]): void {
  for (const lab of labels) {
    if (lab === "validation" || lab === "test") {
      throw new LeakageBlockedError(
        `Fitting learned preprocessing on ${lab} rows is blocked in predictive mode (F-52)`,
      );
    }
  }
}

/**
 * Rows a fitted pipeline step may learn from (engines plan 5.3) — the single
 * enforcement point used by the pipeline executor.
 * - After a split: only rows of the fit partition ("train"); `fitOn: "all"`
 *   is refused (F-52).
 * - Without a split: all rows, flagged `exploration` (the fitted state saw
 *   every row, so results on this data are not an evaluation).
 */
export function resolveStepFitRows(args: {
  rowIds: readonly string[];
  partitions: { fitPartition: string; rowIds: Record<string, readonly string[]> } | null;
  fitOn: "train" | "all";
  stepLabel: string;
}): { fitRows: number[]; exploration: boolean } {
  if (!args.partitions) {
    return { fitRows: args.rowIds.map((_, i) => i), exploration: true };
  }
  if (args.fitOn === "all") {
    throw new LeakageBlockedError(
      `Step "${args.stepLabel}" fits on all rows after a split: validation/test rows would leak into the fitted state (F-52). Use fitOn "train".`,
    );
  }
  assertPredictiveFitPartitions([args.partitions.fitPartition]);
  const train = new Set(args.partitions.rowIds[args.partitions.fitPartition] ?? []);
  const fitRows: number[] = [];
  args.rowIds.forEach((id, i) => {
    if (train.has(id)) fitRows.push(i);
  });
  if (fitRows.length === 0) {
    throw new LeakageBlockedError(`Step "${args.stepLabel}": no training rows left to fit on.`);
  }
  return { fitRows, exploration: false };
}
