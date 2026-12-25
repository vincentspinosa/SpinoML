/**
 * Between the raw table of Fix Dataset and the session's datasets (Plan MVP Improvement §2.8).
 * - A file that could not be typed is kept as a dataset of Text columns (rectangular: short rows
 *   padded with missing values, extra fields joined into the last column), with its raw table.
 * - A typed dataset can be fixed too: its cells are written back as strings first.
 */
import { createDataset } from "../../dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { RawTable } from "./steps";

export async function textDataset(raw: RawTable, id: string): Promise<CanonicalDataset> {
  const n = raw.columns.length;
  const columns: ColumnData[] = raw.columns.map((name, c) => {
    const values: string[] = [];
    const valid: boolean[] = [];
    for (const r of raw.rows) {
      const v = c === n - 1 && r.length > n ? r.slice(c).join(",") : (r[c] ?? "");
      values.push(v);
      valid.push(v.trim() !== "");
    }
    return { meta: { id: `c${String(c + 1).padStart(4, "0")}`, name: name || `column_${c + 1}`, storedType: "Text", identifierLike: false }, values, valid } as ColumnData;
  });
  return createDataset({ id, columns, rowCount: raw.rows.length });
}

function cellText(col: ColumnData, i: number): string {
  if (!col.valid[i]) return "";
  const v = (col.values as unknown[])[i];
  if (typeof v === "bigint" || typeof v === "number") return String(v);
  if (typeof v === "boolean") return v ? "true" : "false";
  if (v && typeof v === "object" && "epochMs" in v) return new Date((v as { epochMs: number }).epochMs).toISOString();
  return String(v ?? "");
}

export function rawOf(ds: CanonicalDataset): RawTable {
  return {
    columns: ds.columns.map((c) => c.meta.name),
    rows: ds.rowIds.map((_, i) => ds.columns.map((c) => cellText(c, i))),
  };
}

/**
 * The file's fields exactly as written, row by row (ragged rows kept whole), with the separator and
 * layout the scan resolved: what Fix Dataset starts from when the importer refused the file.
 */
export function parseRawText(
  text: string,
  o: { separator: string; quoteChar: string; headerPresent: boolean; skipRows: number; skipFooterRows: number; commentPrefix: string | null; trim: boolean },
): RawTable {
  const records: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  let i = 0;
  const q = o.quoteChar || '"';
  const endField = () => {
    row.push(o.trim ? field.trim() : field);
    field = "";
  };
  const endRow = () => {
    endField();
    records.push(row);
    row = [];
  };
  while (i < text.length) {
    const ch = text[i]!;
    if (quoted) {
      if (ch === q && text[i + 1] === q) {
        field += q;
        i += 2;
        continue;
      }
      if (ch === q) quoted = false;
      else field += ch;
      i++;
      continue;
    }
    if (ch === q && field.trim() === "") {
      quoted = true;
      field = "";
    } else if (text.startsWith(o.separator, i)) {
      endField();
      i += o.separator.length;
      continue;
    } else if (ch === "\r" || ch === "\n") {
      endRow();
      if (ch === "\r" && text[i + 1] === "\n") i++;
    } else field += ch;
    i++;
  }
  if (field !== "" || row.length) endRow();
  let lines = records.slice(o.skipRows).filter((r) => !(r.length === 1 && r[0] === ""));
  if (o.commentPrefix) lines = lines.filter((r) => !(r[0] ?? "").startsWith(o.commentPrefix!));
  if (/^sep=/i.test(lines[0]?.[0] ?? "") && lines[0]!.length <= 2) lines = lines.slice(1);
  const header = o.headerPresent ? (lines.shift() ?? []) : [];
  if (o.skipFooterRows > 0) lines = lines.slice(0, Math.max(0, lines.length - o.skipFooterRows));
  const width = Math.max(header.length, ...lines.map((r) => r.length), 0);
  const columns = o.headerPresent ? header : Array.from({ length: width }, (_, k) => `column_${k + 1}`);
  return { columns, rows: lines };
}
