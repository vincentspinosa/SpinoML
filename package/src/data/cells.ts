/** A dataset at a glance: `describeDataset`. */
import { OptionError } from "../internal/errors";
import { Dataset, stateOf } from "./dataset";
import type { DatasetLoadOptions } from "./load-options";
import { cellValue, type CellValue } from "./values";

async function loadPath(file: string, options?: DatasetLoadOptions): Promise<Dataset> {
  if (typeof file !== "string" || !file) throw new OptionError("Give a Dataset or the path of a CSV file.", {});
  return Dataset.load(file, options);
}

const asDataset = async (data: string | Dataset, options?: DatasetLoadOptions) => (data instanceof Dataset ? data : loadPath(data, options));

/** What `describeDataset` gives. */
export interface DatasetDescription {
  /** Data rows (the header, skipped rows, comments and the footer excluded). */
  rows: number;
  cols: number;
  /** Each column: its type and role, its missing cells, its different values, and the first ones. */
  columns: Array<{ name: string; type: string; role: string; missing: number; unique: number; examples: CellValue[] }>;
  /** What to check (`dataset.warnings`). */
  warnings: string[];
  /** Why the file must be repaired with `fixData` first (null: it needn't). Its columns are then texts. */
  needsFixing: string[] | null;
}

/** A dataset at a glance, as plain JSON: its size, and for each column its type, role, missing cells and first values. */
export async function describeDataset(data: string | Dataset, options?: DatasetLoadOptions): Promise<DatasetDescription> {
  const d = await asDataset(data, options);
  const s = stateOf(d);
  const raw = s.needsFixing?.raw;
  return {
    rows: raw ? raw.rows.length : s.ds.rowIds.length,
    cols: raw ? raw.rows.reduce((w, r) => Math.max(w, r.length), raw.columns.length) : s.ds.columns.length,
    columns: s.ds.columns.map((c) => {
      const seen = new Set<CellValue>();
      let missing = 0;
      c.valid.forEach((ok, i) => (ok ? seen.add(cellValue(c, i)) : missing++));
      return { name: c.meta.name, type: c.meta.storedType, role: s.roles[c.meta.id] ?? "feature", missing, unique: seen.size, examples: [...seen].slice(0, 3) };
    }),
    warnings: d.warnings,
    needsFixing: s.needsFixing ? [...s.needsFixing.reasons] : null,
  };
}
