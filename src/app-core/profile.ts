/**
 * Profile view exports and rules (src/ui/pages/data/ProfileView.tsx), shared with the Node.js SDK:
 * the profile CSV, the `spinoml-profile` JSON document, and which target columns get a class
 * balance. Pure: no UI, no browser API.
 */
import type { computeProfileTable } from "../charts/compute";
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { ClassBalanceReport, CoMissingness } from "../profiling/extended";

export type ProfileTable = ReturnType<typeof computeProfileTable>;

const q = (s: string) => (/[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);

export function profileCsv(p: ProfileTable): string {
  const lines = ["column,kind,count,missing,mean,sample_std,min,q1,median,q3,max,skewness,top_levels"];
  for (const r of p.numericRows) lines.push([q(r.column), "numeric", r.count, r.missing, r.mean ?? "", r.sampleStd ?? "", r.min ?? "", r.q1 ?? "", r.q2 ?? "", r.q3 ?? "", r.max ?? "", r.skewness ?? "", ""].join(","));
  for (const r of p.categoricalRows) lines.push([q(r.column), "categorical", r.count, r.missing, "", "", "", "", "", "", "", "", q(r.topLevels)].join(","));
  return lines.join("\n") + "\n";
}

/** The target column's type allows a class balance (Categorical, Boolean or Integer). */
export function classBalanceEligible(col: ColumnData): boolean {
  return col.meta.storedType === "Categorical" || col.meta.storedType === "Boolean" || col.meta.storedType === "Integer";
}

/** The `spinoml-profile` JSON document (the Profile view's JSON download). */
export function profileDocument(datasetName: string, ds: CanonicalDataset, summary: ProfileTable | null, classBalance: ClassBalanceReport | null, coMissingness: CoMissingness | null) {
  return { format: "spinoml-profile", dataset: datasetName, version: ds.version, fingerprint: ds.fingerprint, summary, classBalance, coMissingness };
}
