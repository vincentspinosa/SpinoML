/**
 * What in a dataset gets in the way of a training: missing values, columns that are not numbers, columns
 * on very different scales, a class with few rows (`Model.preflight`). Statistics come from Wasm.
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import { cellText } from "../dataset/datetime-text";
import type { EngineExports } from "../engine/types";
import { apiSampleStd } from "../preprocessing/ops/agg-wasm";

export interface DataIssue {
  id: "missing" | "non_numeric" | "unscaled" | "imbalance";
  text: string;
}

export interface IssueContext {
  /** Feature columns chosen for training (all columns when not known). */
  features?: string[] | null;
  target?: string | null;
  /** The chosen algorithm is sensitive to feature scales (distances, gradients). */
  scaleSensitive?: boolean;
}

/** Imbalance: the smallest class has less than this share of the largest. */
export const IMBALANCE_RATIO = 0.2;
/** Unscaled: the largest feature spread is more than this many times the smallest. */
export const SCALE_RATIO = 10;

const numeric = (c: ColumnData) => c.meta.storedType === "Integer" || c.meta.storedType === "Float";

export function dataIssues(ds: CanonicalDataset, ex: EngineExports | null, ctx: IssueContext, tr: (key: string, vars?: Record<string, string | number>) => string): DataIssue[] {
  const issues: DataIssue[] = [];
  const target = ctx.target ?? null;
  const cols = ds.columns.filter((c) => c.meta.id !== target && c.meta.name !== target && (!ctx.features || ctx.features.includes(c.meta.id) || ctx.features.includes(c.meta.name)));
  let cells = 0;
  let colsWithMissing = 0;
  for (const c of ds.columns) {
    let m = 0;
    for (const v of c.valid) if (!v) m++;
    if (m) {
      cells += m;
      colsWithMissing++;
    }
  }
  if (cells) issues.push({ id: "missing", text: tr("data.missing", { cells, cols: colsWithMissing }) });
  const nonNum = cols.filter((c) => !numeric(c) && c.meta.storedType !== "Boolean");
  if (nonNum.length) issues.push({ id: "non_numeric", text: tr("data.nonNumeric", { n: nonNum.length, names: nonNum.slice(0, 3).map((c) => c.meta.name).join(", ") + (nonNum.length > 3 ? "…" : "") }) });
  if (ctx.scaleSensitive && ex) {
    const spreads: Array<{ name: string; sd: number }> = [];
    for (const c of cols.filter(numeric)) {
      const vals: number[] = [];
      for (let r = 0; r < c.valid.length; r++) if (c.valid[r]) vals.push(Number(c.values[r] as number | bigint));
      if (vals.length >= 2) {
        const sd = apiSampleStd(ex, vals.filter(Number.isFinite));
        if (sd > 0) spreads.push({ name: c.meta.name, sd });
      }
    }
    if (spreads.length >= 2) {
      let lo = spreads[0]!;
      let hi = spreads[0]!;
      for (const s of spreads) {
        if (s.sd < lo.sd) lo = s;
        if (s.sd > hi.sd) hi = s;
      }
      if (hi.sd / lo.sd > SCALE_RATIO) issues.push({ id: "unscaled", text: tr("data.unscaled", { big: hi.name, small: lo.name, ratio: Math.round(hi.sd / lo.sd) }) });
    }
  }
  const tcol = target ? (ds.columns.find((c) => c.meta.id === target) ?? ds.columns.find((c) => c.meta.name === target)) : undefined;
  if (tcol && tcol.meta.storedType !== "Float") {
    const counts = new Map<string, number>();
    for (let r = 0; r < tcol.valid.length; r++) if (tcol.valid[r]) {
      const k = cellText(tcol.values[r]!);
      counts.set(k, (counts.get(k) ?? 0) + 1);
    }
    if (counts.size >= 2 && counts.size <= 50) {
      const sorted = [...counts.entries()].sort((a, b) => a[1] - b[1]);
      const [minK, minN] = sorted[0]!;
      const [maxK, maxN] = sorted[sorted.length - 1]!;
      if (minN / maxN < IMBALANCE_RATIO) issues.push({ id: "imbalance", text: tr("data.imbalance", { minority: minK, minN, majority: maxK, maxN }) });
    }
  }
  return issues;
}
