/**
 * Standings of models on one metric (`compareModels`).
 *
 * - "higher is better" metrics: the highest value is first; "lower is better": the lowest.
 * - Share flagged as outliers has no better value (it depends on how many anomalies the data really holds):
 *   it cannot rank models.
 * Equal values share a rank (1, 1, 3…); a model without a value for the metric comes last, unranked.
 */
import type { MetricValue } from "../metrics/evaluate";

/** Metrics with no better value: they cannot rank. */
export const UNRANKABLE = new Set(["outlier_share"]);

export function canRank(m: Pick<MetricValue, "id" | "direction">): boolean {
  if (UNRANKABLE.has(m.id)) return false;
  return m.direction !== "none";
}

/** Distance to the best value: smaller is better (null: no usable value). */
export function badness(m: Pick<MetricValue, "id" | "direction">, v: number | null | undefined): number | null {
  if (v === null || v === undefined || !Number.isFinite(v)) return null;
  if (m.direction === "higher") return -v;
  if (m.direction === "lower") return v;
  return null;
}

/** Rank (1-based, ties shared) of each value; null for a missing value. */
export function ranks(m: Pick<MetricValue, "id" | "direction">, values: ReadonlyArray<number | null | undefined>): Array<number | null> {
  const keys = values.map((v) => badness(m, v));
  return keys.map((k) => (k === null ? null : 1 + keys.filter((o) => o !== null && o < k).length));
}

/** Indexes in standing order: ranked first (best first, ties in their original order), then the rest. */
export function standingOrder(m: Pick<MetricValue, "id" | "direction">, values: ReadonlyArray<number | null | undefined>): number[] {
  const r = ranks(m, values);
  return values.map((_v, i) => i).sort((a, b) => (r[a] ?? Infinity) - (r[b] ?? Infinity) || a - b);
}

/** 1st, 2nd, 3rd, 4th… */
export function ordinal(n: number): string {
  const s = n % 100 >= 11 && n % 100 <= 13 ? "th" : (["th", "st", "nd", "rd"][n % 10] ?? "th");
  return `${n}${s}`;
}
