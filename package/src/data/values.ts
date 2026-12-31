/**
 * A stored cell as the package returns it: Integer as a number (as text beyond ±2^53: a number would round it, and JSON has nothing for a bigint),
 * Float as a number, Boolean, Categorical and Text as text, Date as "YYYY-MM-DD", Datetime as
 * ISO 8601 text (with its offset when known), and a missing cell as null.
 */
import type { ColumnData, DatetimeValue } from "../../../src/dataset/types";
import { datetimeText } from "../../../src/dataset/datetime-text";

export type CellValue = number | string | boolean | null;

export function cellValue(col: ColumnData, i: number): CellValue {
  if (!col.valid[i]) return null;
  const v = col.values[i];
  switch (col.meta.storedType) {
    case "Integer": {
      const b = v as bigint;
      return b >= BigInt(Number.MIN_SAFE_INTEGER) && b <= BigInt(Number.MAX_SAFE_INTEGER) ? Number(b) : String(b);
    }
    case "Datetime":
      return datetimeText(v as DatetimeValue);
    default:
      return v as number | string | boolean;
  }
}

/** The cell as text (printing): numbers in their shortest exact form. */
export function cellText(col: ColumnData, i: number): string | null {
  const v = cellValue(col, i);
  return v === null ? null : String(v);
}
