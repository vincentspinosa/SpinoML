/**
 * `dataset.profile`: the computations of the profile on
 * the dataset's current version — summary (numeric then categorical columns), most frequent
 * values, the target's class balance, Pearson correlations, missing values and co-missingness —
 * computed once per version (cached by fingerprint and target).
 */
import { checkRoom } from "../runtime/memory";
import { freeAfter } from "../../../src/engine/memory";
import { computeMissingBars } from "../../../src/charts/compute";
import { computeProfileTable, topLevelsText } from "../../../src/profiling/table";
import { profileDataset } from "../../../src/profiling/profile";
import { computeCorrelationMatrix } from "../../../src/profiling/correlation";
import { classBalanceProfile, coMissingness } from "../../../src/profiling/extended";
import type { CorrMethod } from "../../../src/profiling/types";
import { classBalanceEligible, profileCsv, profileDocument } from "../../../src/workflow/profile";
import { OptionError } from "../internal/errors";
import { engineNow } from "../runtime/engine";
import { outputPaths, writeAtomic } from "../runtime/fs";
import { JSON_FORMAT_VERSION } from "../internal/json";
import { requireImported, type Dataset, type DatasetState } from "./dataset";

export interface ProfileSummaryRow {
  column: string;
  kind: "numeric" | "categorical";
  count: number;
  missing: number;
  mean: number | null;
  stdSample: number | null;
  min: number | null;
  q1: number | null;
  median: number | null;
  q3: number | null;
  max: number | null;
  skewness: number | null;
  /** Categorical columns: the first 8 levels, `category:count(pp.p%)` joined by "; ". */
  mostFrequent: string | null;
  kurtosis: number | null;
  uniqueCount: number;
  mode: number | string | null;
  modeCount: number;
  cv: number | null;
  zeroCount: number | null;
  zeroFraction: number | null;
}

export interface CorrelationResult {
  method: CorrMethod;
  columns: string[];
  matrix: Array<Array<number | null>>;
  pValues: Array<Array<number | null>>;
  pairwiseCounts: number[][];
  undefinedReasons: Array<Array<string | null>>;
}

export interface DatasetProfile {
  formatVersion: string;
  summary: ProfileSummaryRow[];
  /** Categorical and text columns: every level, most frequent first. */
  frequencies: Array<{ column: string; count: number; missing: number; levels: Array<{ category: string; count: number; proportion: number }> }>;
  /** The target's class balance (Categorical, Boolean or Integer target), else null. */
  targetFrequencies: Record<string, unknown> | null;
  correlations: CorrelationResult;
  /** Missing cells over every column. */
  missingValues: number;
  missingByColumn: Record<string, number>;
  coMissingness: Record<string, unknown>;
  /** The version described (the data as loaded or last changed). */
  version: number;
  fingerprint: string;
}

const cache = new WeakMap<object, { key: string; value: DatasetProfile }>();

function targetColumn(s: DatasetState) {
  return s.ds.columns.find((c) => s.roles[c.meta.id] === "target") ?? null;
}

export function correlationsOf(s: DatasetState, method: CorrMethod): CorrelationResult {
  const m = freeAfter(engineNow(), () => computeCorrelationMatrix(engineNow(), s.ds, { method }));
  const n = m.columnNames.length;
  const grid = <T>(v: T) => Array.from({ length: n }, () => Array.from({ length: n }, () => v));
  const out: CorrelationResult = { method, columns: [...m.columnNames], matrix: grid<number | null>(null), pValues: grid<number | null>(null), pairwiseCounts: grid(0), undefinedReasons: grid<string | null>(null) };
  for (const c of m.cells) {
    out.matrix[c.i]![c.j] = c.value;
    out.pValues[c.i]![c.j] = c.pValue;
    out.pairwiseCounts[c.i]![c.j] = c.pairwiseCount;
    out.undefinedReasons[c.i]![c.j] = c.undefinedReason;
  }
  return out;
}

export function profileOf(d: Dataset): DatasetProfile {
  const s = requireImported(d, "profile");
  const target = targetColumn(s);
  const key = `${s.ds.fingerprint}|${target?.meta.id ?? ""}`;
  const hit = cache.get(s.ds);
  if (hit && hit.key === key) return hit.value;
  checkRoom(s.name, "profile", s.ds.rowIds.length * s.ds.columns.length);
  const ex = engineNow();
  const { numeric, categorical } = freeAfter(ex, () => profileDataset(ex, s.ds));
  const nil = { mean: null, stdSample: null, min: null, q1: null, median: null, q3: null, max: null, skewness: null };
  const summary: ProfileSummaryRow[] = [
    ...numeric.map((p) => ({
      column: p.columnName, kind: "numeric" as const, count: p.count, missing: p.missingCount, mean: p.mean, stdSample: p.sampleStd, min: p.min, q1: p.q1, median: p.q2, q3: p.q3, max: p.max, skewness: p.skewness,
      mostFrequent: null, kurtosis: p.kurtosis, uniqueCount: p.uniqueCount, mode: p.mode, modeCount: p.modeCount, cv: p.cv, zeroCount: p.zeroCount, zeroFraction: p.zeroFraction,
    })),
    ...categorical.map((p) => ({
      column: p.columnName, kind: "categorical" as const, count: p.count, missing: p.missingCount, ...nil,
      mostFrequent: topLevelsText(p.levels), kurtosis: null, uniqueCount: p.uniqueCount, mode: p.mode, modeCount: p.modeCount, cv: null, zeroCount: null, zeroFraction: null,
    })),
  ];
  const bars = computeMissingBars(s.ds);
  const value: DatasetProfile = {
    formatVersion: JSON_FORMAT_VERSION,
    summary,
    frequencies: categorical.map((p) => ({ column: p.columnName, count: p.count, missing: p.missingCount, levels: p.levels.map((l) => ({ ...l })).sort((a, b) => b.count - a.count) })),
    targetFrequencies: target && classBalanceEligible(target) ? (structuredClone(freeAfter(ex, () => classBalanceProfile(ex, target))) as unknown as Record<string, unknown>) : null,
    correlations: correlationsOf(s, "pearson"),
    missingValues: bars.missingCounts.reduce((a, b) => a + b, 0),
    missingByColumn: Object.fromEntries(bars.columns.map((c, i) => [c, bars.missingCounts[i]!])),
    coMissingness: structuredClone(freeAfter(ex, () => coMissingness(ex, s.ds))) as unknown as Record<string, unknown>,
    version: s.ds.version,
    fingerprint: s.ds.fingerprint,
  };
  cache.set(s.ds, { key, value });
  return value;
}

/** The profile, in a file: `.csv` (summary) or `.json` (`spinoml-profile`). */
export async function saveProfile(dataset: Dataset, file: string): Promise<string> {
  const s = requireImported(dataset, "saveProfile");
  const ext = typeof file === "string" ? file.toLowerCase().match(/\.(csv|json)$/)?.[1] : undefined;
  if (!ext) throw new OptionError('saveProfile: the file name must end with ".csv" or ".json".', { path: String(file) });
  const text = exportProfile(dataset, ext as "csv" | "json");
  const [target] = await outputPaths(file, null, { inputs: s.path ? [s.path] : [] });
  await writeAtomic(target!, text);
  return target!;
}

/** The profile file's text: what `saveProfile` writes, as CSV or JSON. */
export function exportProfile(dataset: Dataset, format: "csv" | "json"): string {
  const s = requireImported(dataset, "exportProfile");
  if (format !== "csv" && format !== "json") throw new OptionError('exportProfile: the format is "csv" or "json".', { option: "format" });
  const ex = engineNow();
  const table = freeAfter(ex, () => computeProfileTable(ex, s.ds));
  if (format === "csv") return profileCsv(table);
  const t = targetColumn(s);
  const balance = t && classBalanceEligible(t) ? freeAfter(ex, () => classBalanceProfile(ex, t)) : null;
  return JSON.stringify(profileDocument(s.name, s.ds, table, balance, freeAfter(ex, () => coMissingness(ex, s.ds))), null, 2);
}

export function checkCorrMethod(method: unknown): CorrMethod {
  if (method !== "pearson" && method !== "spearman" && method !== "kendall") throw new OptionError(`correlations: the method is "pearson", "spearman" or "kendall" (got ${JSON.stringify(method)}).`, { method });
  return method;
}
