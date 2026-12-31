/**
 * The files of a profile: its CSV, its `spinoml-profile` JSON document, and which target columns get a
 * class balance.
 */
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { ClassBalanceReport, CoMissingness } from "../profiling/extended";
import type { ProfileTable } from "../profiling/table";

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

/** The `spinoml-profile` JSON document. */
export function profileDocument(datasetName: string, ds: CanonicalDataset, summary: ProfileTable, classBalance: ClassBalanceReport | null, coMissingness: CoMissingness) {
  return { format: "spinoml-profile", dataset: datasetName, version: ds.version, fingerprint: ds.fingerprint, summary, classBalance, coMissingness };
}
