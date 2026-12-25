/**
 * `dataset.profile` (SDK Implementation §11, §18.5): the No-Code Profile view's computations on
 * the dataset's current version — summary (numeric then categorical columns), most frequent
 * values, the target's class balance, Pearson correlations, missing values and co-missingness —
 * computed once per version (cached by fingerprint and target).
 */
import { computeMissingBars, computeProfileTable, topLevelsText } from "../../../../src/charts/compute";
import { profileDataset } from "../../../../src/profiling/profile";
import { computeCorrelationMatrix } from "../../../../src/profiling/correlation";
import { classBalanceProfile, coMissingness } from "../../../../src/profiling/extended";
import type { CorrMethod } from "../../../../src/profiling/types";
import { classBalanceEligible, profileCsv, profileDocument } from "../../../../src/app-core/profile";
import { OptionError } from "../internal/errors";
import { engineNow } from "../runtime/engine";
import { outputPaths, writeAtomic } from "../runtime/fs";
import { requireImported, snakeDeep, type Dataset, type DatasetState } from "./dataset";

export interface ProfileSummaryRow {
  column: string;
  kind: "numeric" | "categorical";
  count: number;
  missing: number;
  mean: number | null;
  std_sample: number | null;
  min: number | null;
  q1: number | null;
  median: number | null;
  q3: number | null;
  max: number | null;
  skewness: number | null;
  /** Categorical columns: the first 8 levels, `category:count(pp.p%)` joined by "; " (the Profile view's text). */
  most_frequent: string | null;
  kurtosis: number | null;
  unique_count: number;
  mode: number | string | null;
  mode_count: number;
  cv: number | null;
  zero_count: number | null;
  zero_fraction: number | null;
}

export interface CorrelationResult {
  method: CorrMethod;
  columns: string[];
  matrix: Array<Array<number | null>>;
  p_values: Array<Array<number | null>>;
  pairwise_counts: number[][];
  undefined_reasons: Array<Array<string | null>>;
}

export interface DatasetProfile {
  summary: ProfileSummaryRow[];
  /** Categorical and text columns: every level, most frequent first (the Profile view's order). */
  frequencies: Array<{ column: string; count: number; missing: number; levels: Array<{ category: string; count: number; proportion: number }> }>;
  /** The target's class balance (Categorical, Boolean or Integer target), else null. */
  target_frequencies: Record<string, unknown> | null;
  correlations: CorrelationResult;
  /** Missing cells over every column. */
  missing_values: number;
  missing_by_column: Record<string, number>;
  co_missingness: Record<string, unknown>;
  /** The version described (the data as loaded or last changed). */
  version: number;
  fingerprint: string;
}

const cache = new WeakMap<object, { key: string; value: DatasetProfile }>();

function targetColumn(s: DatasetState) {
  return s.ds.columns.find((c) => s.roles[c.meta.id] === "target") ?? null;
}

export function correlationsOf(s: DatasetState, method: CorrMethod): CorrelationResult {
  const m = computeCorrelationMatrix(engineNow(), s.ds, { method });
  const n = m.columnNames.length;
  const grid = <T>(v: T) => Array.from({ length: n }, () => Array.from({ length: n }, () => v));
  const out: CorrelationResult = { method, columns: [...m.columnNames], matrix: grid<number | null>(null), p_values: grid<number | null>(null), pairwise_counts: grid(0), undefined_reasons: grid<string | null>(null) };
  for (const c of m.cells) {
    out.matrix[c.i]![c.j] = c.value;
    out.p_values[c.i]![c.j] = c.pValue;
    out.pairwise_counts[c.i]![c.j] = c.pairwiseCount;
    out.undefined_reasons[c.i]![c.j] = c.undefinedReason;
  }
  return out;
}

export function profileOf(d: Dataset): DatasetProfile {
  const s = requireImported(d, "profile");
  const target = targetColumn(s);
  const key = `${s.ds.fingerprint}|${target?.meta.id ?? ""}`;
  const hit = cache.get(s.ds);
  if (hit && hit.key === key) return hit.value;
  const ex = engineNow();
  const { numeric, categorical } = profileDataset(ex, s.ds);
  const nil = { mean: null, std_sample: null, min: null, q1: null, median: null, q3: null, max: null, skewness: null };
  const summary: ProfileSummaryRow[] = [
    ...numeric.map((p) => ({
      column: p.columnName, kind: "numeric" as const, count: p.count, missing: p.missingCount, mean: p.mean, std_sample: p.sampleStd, min: p.min, q1: p.q1, median: p.q2, q3: p.q3, max: p.max, skewness: p.skewness,
      most_frequent: null, kurtosis: p.kurtosis, unique_count: p.uniqueCount, mode: p.mode, mode_count: p.modeCount, cv: p.cv, zero_count: p.zeroCount, zero_fraction: p.zeroFraction,
    })),
    ...categorical.map((p) => ({
      column: p.columnName, kind: "categorical" as const, count: p.count, missing: p.missingCount, ...nil,
      most_frequent: topLevelsText(p.levels), kurtosis: null, unique_count: p.uniqueCount, mode: p.mode, mode_count: p.modeCount, cv: null, zero_count: null, zero_fraction: null,
    })),
  ];
  const bars = computeMissingBars(s.ds);
  const value: DatasetProfile = {
    summary,
    frequencies: categorical.map((p) => ({ column: p.columnName, count: p.count, missing: p.missingCount, levels: p.levels.map((l) => ({ ...l })) })),
    target_frequencies: target && classBalanceEligible(target) ? (snakeDeep(classBalanceProfile(ex, target)) as Record<string, unknown>) : null,
    correlations: correlationsOf(s, "pearson"),
    missing_values: bars.missingCounts.reduce((a, b) => a + b, 0),
    missing_by_column: Object.fromEntries(bars.columns.map((c, i) => [c, bars.missingCounts[i]!])),
    co_missingness: snakeDeep(coMissingness(ex, s.ds)) as Record<string, unknown>,
    version: s.ds.version,
    fingerprint: s.ds.fingerprint,
  };
  cache.set(s.ds, { key, value });
  return value;
}

/** The profile as the No-Code Profile view downloads it: `.csv` (summary) or `.json` (`spinoml-profile`). */
export async function saveProfile(d: Dataset, file: string): Promise<string> {
  const s = requireImported(d, "saveProfile");
  const ext = typeof file === "string" ? file.toLowerCase().match(/\.(csv|json)$/)?.[1] : undefined;
  if (!ext) throw new OptionError('saveProfile: the file name must end with ".csv" or ".json".', { path: String(file) });
  const ex = engineNow();
  const table = computeProfileTable(ex, s.ds);
  const [target] = await outputPaths(file, null, { inputs: s.path ? [s.path] : [] });
  if (ext === "csv") await writeAtomic(target!, profileCsv(table));
  else {
    const t = targetColumn(s);
    const balance = t && classBalanceEligible(t) ? classBalanceProfile(ex, t) : null;
    await writeAtomic(target!, JSON.stringify(profileDocument(s.name, s.ds, table, balance, coMissingness(ex, s.ds)), null, 2));
  }
  return target!;
}

export function checkCorrMethod(method: unknown): CorrMethod {
  if (method !== "pearson" && method !== "spearman" && method !== "kendall") throw new OptionError(`correlations: the method is "pearson", "spearman" or "kendall" (got ${JSON.stringify(method)}).`, { method });
  return method;
}
