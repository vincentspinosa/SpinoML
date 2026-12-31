/** Corpus files as SpinoML datasets (numeric columns as Float with missing values, text as Categorical). */
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { loadCorpus } from "./corpus";

export async function corpusDataset(name: string, columns?: string[]): Promise<CanonicalDataset> {
  const t = loadCorpus(name);
  const cols = columns ?? t.header;
  const data: ColumnData[] = cols.map((c) => {
    const num = t.numeric(c);
    const isNumeric = t.text(c).every((s, i) => s === "" || Number.isFinite(num[i]!) || s === "inf" || s === "-inf");
    if (isNumeric) return { meta: { id: c, name: c, storedType: "Float", identifierLike: false }, values: num.map((v) => v ?? 0), valid: num.map((v) => v !== null) };
    const s = t.text(c);
    return { meta: { id: c, name: c, storedType: "Categorical", identifierLike: false, categories: [...new Set(s.filter((x) => x !== ""))] }, values: s, valid: s.map((x) => x !== "") };
  });
  return createDataset({ id: name, rowCount: t.cells.length, columns: data });
}

/** A small seeded generator for fuzzing inputs (the same draws on every machine). */
export function seeded(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s + 0.5) / 4294967296;
  };
}
