/**
 * Imputation catalogue (P-13): mean, median, mode, constant + missing indicators.
 * Fit statistics use caller-supplied train rows when predictive (F-52).
 * Mean/median fill values are computed in Wasm; mode is discrete frequency
 * (deterministic string/category identity — not a continuous numerical kernel).
 */

import type { EngineExports } from "../../engine/types";
import * as pre from "../../engine/preprocess-api";
import {
  FACTORY_IMPUTE_CONSTANT_NUMERIC,
  FACTORY_IMPUTE_CONSTANT_CATEGORICAL,
} from "../import/defaults";

export {
  FACTORY_IMPUTE_CONSTANT_NUMERIC,
  FACTORY_IMPUTE_CONSTANT_CATEGORICAL,
};

export class ImputeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ImputeError";
  }
}

export type ImputeKind = "mean" | "median" | "mode" | "constant";

function gatherTrain<T>(
  values: T[],
  valid: boolean[],
  fitRowIndices?: number[],
): { values: T[]; valid: boolean[] } {
  if (!fitRowIndices) return { values, valid };
  return {
    values: fitRowIndices.map((i) => values[i]!),
    valid: fitRowIndices.map((i) => valid[i]!),
  };
}

function presentCount(valid: boolean[]): number {
  let n = 0;
  for (const v of valid) if (v) n++;
  return n;
}

/**
 * Mode among present values. Ties: first in `categoryOrder` (F-08) if provided,
 * else lexicographic string order (P-13).
 */
export function fitModeString(
  values: string[],
  valid: boolean[],
  categoryOrder?: string[],
): string {
  const counts = new Map<string, number>();
  for (let i = 0; i < values.length; i++) {
    if (!valid[i]) continue;
    const v = values[i]!;
    counts.set(v, (counts.get(v) ?? 0) + 1);
  }
  if (counts.size === 0) {
    throw new ImputeError(
      "All-missing column cannot use mode imputation — choose constant or drop (P-13)",
    );
  }
  let bestCount = -1;
  for (const c of counts.values()) if (c > bestCount) bestCount = c;
  const tied = [...counts.entries()]
    .filter(([, c]) => c === bestCount)
    .map(([v]) => v);
  if (tied.length === 1) return tied[0]!;
  if (categoryOrder && categoryOrder.length > 0) {
    for (const cat of categoryOrder) {
      if (tied.includes(cat)) return cat;
    }
  }
  tied.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  return tied[0]!;
}

/** Numeric mode: exact binary64 identity; ties by string order of the number. */
export function fitModeNumeric(
  values: number[],
  valid: boolean[],
): number {
  const counts = new Map<number, number>();
  for (let i = 0; i < values.length; i++) {
    if (!valid[i]) continue;
    const v = values[i]!;
    if (!Number.isFinite(v) && v !== Infinity && v !== -Infinity) continue;
    counts.set(v, (counts.get(v) ?? 0) + 1);
  }
  if (counts.size === 0) {
    throw new ImputeError(
      "All-missing column cannot use mode imputation — choose constant or drop (P-13)",
    );
  }
  let bestCount = -1;
  for (const c of counts.values()) if (c > bestCount) bestCount = c;
  const tied = [...counts.entries()]
    .filter(([, c]) => c === bestCount)
    .map(([v]) => v);
  if (tied.length === 1) return tied[0]!;
  tied.sort((a, b) => {
    const sa = String(a);
    const sb = String(b);
    return sa < sb ? -1 : sa > sb ? 1 : 0;
  });
  return tied[0]!;
}

export function fitImputeNumeric(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  kind: ImputeKind,
  options: { constant?: number; fitRowIndices?: number[] } = {},
): number {
  const train = gatherTrain(values, valid, options.fitRowIndices);
  if (kind === "constant") {
    return options.constant ?? FACTORY_IMPUTE_CONSTANT_NUMERIC;
  }
  if (presentCount(train.valid) === 0) {
    throw new ImputeError(
      `All-missing column cannot use ${kind} imputation — choose constant or drop (P-13)`,
    );
  }
  if (kind === "mean" || kind === "median") {
    return pre.fitImputeStat(exports, train.values, train.valid, kind);
  }
  return fitModeNumeric(train.values, train.valid);
}

export function fitImputeCategorical(
  values: string[],
  valid: boolean[],
  kind: "mode" | "constant",
  options: {
    constant?: string;
    categoryOrder?: string[];
    fitRowIndices?: number[];
  } = {},
): string {
  const train = gatherTrain(values, valid, options.fitRowIndices);
  if (kind === "constant") {
    return options.constant ?? FACTORY_IMPUTE_CONSTANT_CATEGORICAL;
  }
  return fitModeString(train.values, train.valid, options.categoryOrder);
}

export function transformImputeNumeric(
  exports: EngineExports,
  values: number[],
  valid: boolean[],
  fill: number,
): { values: number[]; valid: boolean[]; indicator: boolean[] } {
  return pre.transformImpute(exports, values, valid, fill);
}

/** Categorical/text constant or mode fill + indicator (1 = originally missing). */
export function transformImputeString(
  values: string[],
  valid: boolean[],
  fill: string,
): { values: string[]; valid: boolean[]; indicator: boolean[] } {
  const outV: string[] = [];
  const outValid: boolean[] = [];
  const indicator: boolean[] = [];
  for (let i = 0; i < values.length; i++) {
    if (!valid[i]) {
      outV.push(fill);
      outValid.push(true);
      indicator.push(true);
    } else {
      outV.push(values[i]!);
      outValid.push(true);
      indicator.push(false);
    }
  }
  return { values: outV, valid: outValid, indicator };
}

/** Indicator column name per P-13. */
export function missingIndicatorName(columnName: string): string {
  return `${columnName}_missing`;
}
