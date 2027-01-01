/** The table of a profile: a line for each column, numeric or categorical. */
import type { CanonicalDataset } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { compareCodePoints } from "../preprocessing/ops/helpers";
import { profileDataset } from "./profile";

export interface ProfileTable {
  numericRows: Array<{ column: string; count: number; missing: number; mean: number | null; sampleStd: number | null; min: number | null; q1: number | null; q2: number | null; q3: number | null; max: number | null; skewness: number | null }>;
  categoricalRows: Array<{ column: string; count: number; missing: number; topLevels: string }>;
}

export function computeProfileTable(exports: EngineExports, ds: CanonicalDataset): ProfileTable {
  const { numeric, categorical } = profileDataset(exports, ds);
  return {
    numericRows: numeric.map((p) => ({ column: p.columnName, count: p.count, missing: p.missingCount, mean: p.mean, sampleStd: p.sampleStd, min: p.min, q1: p.q1, q2: p.q2, q3: p.q3, max: p.max, skewness: p.skewness })),
    categoricalRows: categorical.map((p) => ({ column: p.columnName, count: p.count, missing: p.missingCount, topLevels: topLevelsText(p.levels) })),
  };
}

/** The 8 most frequent categories (equal ones: in the order of the texts), `category:count(pp.p%)`, joined by "; ". */
export function topLevelsText(levels: ReadonlyArray<{ category: string; count: number; proportion: number }>): string {
  return [...levels]
    .sort((a, b) => b.count - a.count || compareCodePoints(a.category, b.category))
    .slice(0, 8)
    .map((l) => `${l.category}:${l.count}(${(l.proportion * 100).toFixed(1)}%)`)
    .join("; ");
}
