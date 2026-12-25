/**
 * Pre-run cost estimate (engines plan 9.2, P-G10): time and engine memory of an algorithm or
 * operation on a dataset, from the measured capacity table (validation/capacity.json, generated
 * by the capacity benchmark), plus the dataset's own memory (settings/defaults estimateMemoryBytes).
 * Time and memory are modelled as a·n^b on the rows (fitted on the benchmark points, log-log
 * least squares) and as proportional to the number of numeric columns relative to the benchmark.
 */
import type { CanonicalDataset } from "../dataset/types";
import { estimateMemoryBytes } from "../settings/defaults";
import { CAPACITY } from "./capacity-data";

export interface CapacityPoint {
  rows: number;
  ms: number;
  /** Wasm linear memory after the job (it never shrinks: the job's peak). */
  engineBytes: number;
}
export interface CapacityEntry {
  label: string;
  points: CapacityPoint[];
  /** Smallest size that failed or exceeded the time budget, with the reason. */
  stoppedAt: { rows: number; reason: string } | null;
  /** ln ms = timeLogA + timeExponent · ln rows (null with fewer than two points). */
  fit: { timeLogA: number; timeExponent: number; memLogA: number; memExponent: number } | null;
}
export interface CapacityData {
  generatedAt: string | null;
  environment: string | null;
  benchFeatures: number;
  algorithm: Record<string, CapacityEntry>;
  operation: Record<string, CapacityEntry>;
}

/** Practical limit of one browser tab's Wasm memory (32-bit Wasm allows 4 GiB; browsers often stop earlier). */
export const ENGINE_MEMORY_LIMIT = 2 * 1024 ** 3;
export const SLOW_SECONDS = 30;

export interface CostEstimate {
  rows: number;
  numericColumns: number;
  seconds: number | null;
  engineBytes: number | null;
  datasetBytes: number;
  basis: "measured" | "extrapolated" | "unknown";
  measuredUpTo: number | null;
  warnings: string[];
}

const fmtBytes = (b: number) => (b >= 1024 ** 3 ? `${(b / 1024 ** 3).toFixed(1)} GiB` : `${Math.round(b / 1024 ** 2)} MiB`);
const fmtTime = (s: number) => (s >= 120 ? `${Math.round(s / 60)} min` : `${Math.max(1, Math.round(s))} s`);

export function estimateCost(area: "algorithm" | "operation", id: string, ds: CanonicalDataset, workspaceBytes = 0, data: CapacityData = CAPACITY): CostEstimate {
  const mem = estimateMemoryBytes(ds, workspaceBytes);
  const n = mem.rowCount;
  const p = Math.max(1, mem.numericColumnCount);
  const e = data[area][id];
  const out: CostEstimate = { rows: n, numericColumns: mem.numericColumnCount, seconds: null, engineBytes: null, datasetBytes: mem.bytes, basis: "unknown", measuredUpTo: null, warnings: [] };
  if (!e || !e.fit || n < 1) {
    out.warnings.push("No capacity measurement for this step: time and memory are not estimated.");
    return out;
  }
  const scale = Math.max(1, p / data.benchFeatures);
  const maxRows = Math.max(...e.points.map((q) => q.rows));
  out.measuredUpTo = maxRows;
  out.basis = n <= maxRows ? "measured" : "extrapolated";
  out.seconds = (Math.exp(e.fit.timeLogA + e.fit.timeExponent * Math.log(n)) * scale) / 1000;
  out.engineBytes = Math.exp(e.fit.memLogA + e.fit.memExponent * Math.log(n)) * scale;
  if (out.seconds > SLOW_SECONDS) out.warnings.push(`Expected to take about ${fmtTime(out.seconds)}.`);
  if (out.engineBytes + out.datasetBytes > ENGINE_MEMORY_LIMIT) out.warnings.push(`May need about ${fmtBytes(out.engineBytes + out.datasetBytes)}, more than a browser tab usually allows (${fmtBytes(ENGINE_MEMORY_LIMIT)}).`);
  if (e.stoppedAt && n >= e.stoppedAt.rows) out.warnings.push(`In the benchmark this step stopped at ${e.stoppedAt.rows.toLocaleString("en")} rows (${e.stoppedAt.reason}).`);
  if (n > 4 * maxRows) out.warnings.push(`Extrapolated far beyond the measured sizes (up to ${maxRows.toLocaleString("en")} rows): treat as a rough guide.`);
  return out;
}
