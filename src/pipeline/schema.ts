/** Column schema used to validate pipelines without data (schemaEffect). */
import type { CanonicalDataset, StoredColumnType } from "../dataset/types";

export interface ColumnSchema {
  id: string;
  name: string;
  type: StoredColumnType;
  categories?: string[];
  /** 0 … 100; known when the schema was taken from data (selector stat rules). */
  missingPct?: number;
  /** Distinct non-missing values; known when taken from data. */
  cardinality?: number;
}

export interface DatasetSchema {
  columns: ColumnSchema[];
  rowCount?: number;
  /** Other columns can exist, known only once an earlier step has run (join, one_hot…): later steps name them, and the run finds them. */
  open?: boolean;
}

export const NUMERIC_TYPES: readonly StoredColumnType[] = ["Integer", "Float", "Boolean"];
export const CATEGORICAL_TYPES: readonly StoredColumnType[] = ["Categorical", "Text", "Boolean"];
export const TEXT_TYPES: readonly StoredColumnType[] = ["Text", "Categorical"];
export const TEMPORAL_TYPES: readonly StoredColumnType[] = ["Date", "Datetime"];

export function isNumericType(t: StoredColumnType): boolean {
  return NUMERIC_TYPES.includes(t);
}

export function schemaOf(ds: CanonicalDataset, withStats = true): DatasetSchema {
  const n = ds.rowIds.length;
  return {
    rowCount: n,
    columns: ds.columns.map((c) => {
      const out: ColumnSchema = { id: c.meta.id, name: c.meta.name, type: c.meta.storedType };
      if (c.meta.categories) out.categories = [...c.meta.categories];
      if (withStats) {
        let miss = 0;
        const seen = new Set<string>();
        for (let i = 0; i < n; i++) {
          if (!c.valid[i]) miss++;
          else {
            const v = c.values[i];
            seen.add(typeof v === "object" && v !== null ? JSON.stringify(v) : String(v));
          }
        }
        out.missingPct = n ? (100 * miss) / n : 0;
        out.cardinality = seen.size;
      }
      return out;
    }),
  };
}
