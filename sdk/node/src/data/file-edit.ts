/**
 * One cell of a CSV file changed in place (SDK Implementation §10): the file is read with the
 * layout its scan resolved (the same reading as `parseRawText`, which this mirrors, keeping where
 * each field starts and ends), only the target field's text is replaced, and the text is written
 * back in the file's own encoding (byte-order mark kept). Every other byte — other cells exactly
 * as written (their quotes too), line endings, skipped lines, comments, the footer — is unchanged.
 */
import { EncodingError, OptionError } from "../internal/errors";
import type { ImportEncoding } from "../../../../src/preprocessing/import/encoding";

export interface RawLayout {
  separator: string;
  quoteChar: string;
  headerPresent: boolean;
  skipRows: number;
  skipFooterRows: number;
  commentPrefix: string | null;
  trim: boolean;
}

interface Span {
  start: number;
  end: number;
}

/** `parseRawText`'s records, with each field's span in the text. */
export function rawRecords(text: string, o: RawLayout): { columns: string[]; rows: string[][]; spans: Span[][] } {
  const records: Array<{ cells: string[]; spans: Span[] }> = [];
  let row: string[] = [];
  let spans: Span[] = [];
  let field = "";
  let fieldStart = 0;
  let quoted = false;
  let i = 0;
  const q = o.quoteChar || '"';
  const endField = (at: number) => {
    row.push(o.trim ? field.trim() : field);
    spans.push({ start: fieldStart, end: at });
    field = "";
  };
  const endRow = (at: number) => {
    endField(at);
    records.push({ cells: row, spans });
    row = [];
    spans = [];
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
      endField(i);
      i += o.separator.length;
      fieldStart = i;
      continue;
    } else if (ch === "\r" || ch === "\n") {
      endRow(i);
      if (ch === "\r" && text[i + 1] === "\n") i++;
      fieldStart = i + 1;
    } else field += ch;
    i++;
  }
  if (field !== "" || row.length) endRow(text.length);
  let lines = records.slice(o.skipRows).filter((r) => !(r.cells.length === 1 && r.cells[0] === ""));
  if (o.commentPrefix) lines = lines.filter((r) => !(r.cells[0] ?? "").startsWith(o.commentPrefix!));
  if (/^sep=/i.test(lines[0]?.cells[0] ?? "") && lines[0]!.cells.length <= 2) lines = lines.slice(1);
  const header = o.headerPresent ? (lines.shift() ?? { cells: [], spans: [] }) : { cells: [], spans: [] };
  if (o.skipFooterRows > 0) lines = lines.slice(0, Math.max(0, lines.length - o.skipFooterRows));
  const width = Math.max(header.cells.length, ...lines.map((r) => r.cells.length), 0);
  const columns = o.headerPresent ? header.cells : Array.from({ length: width }, (_, k) => `column_${k + 1}`);
  return { columns, rows: lines.map((r) => r.cells), spans: lines.map((r) => r.spans) };
}

/** The field's text as written: quoted when the reading needs it (separator, quote, line break, edge spaces). */
export function fieldText(value: string, o: RawLayout): string {
  const q = o.quoteChar || '"';
  const needs = value.includes(o.separator) || value.includes(q) || /[\r\n]/.test(value) || (value !== value.trim() && !o.trim) || (value.trim() === "" && value !== "" && !o.trim);
  return needs ? `${q}${value.split(q).join(q + q)}${q}` : value;
}

/** Replace one field (data row `row`, column `col`); a row shorter than `col` gets the missing separators. */
export function replaceField(text: string, o: RawLayout, row: number, col: number, value: string): string {
  const r = rawRecords(text, o);
  const spans = r.spans[row];
  if (!spans) throw new OptionError(`setCell: row ${row} is not in the file.`, { row });
  if (col === 0 && o.commentPrefix && value.startsWith(o.commentPrefix)) throw new OptionError(`setCell: a first-column value starting with the comment prefix "${o.commentPrefix}" would turn the row into a comment.`, { value });
  if (r.columns.length === 1 && spans.length === 1 && value === "") throw new OptionError("setCell: an empty value in a one-column file would make the row a blank line, which the reading skips.", { value });
  const written = fieldText(value, o);
  if (col < spans.length) {
    const s = spans[col]!;
    return text.slice(0, s.start) + written + text.slice(s.end);
  }
  const last = spans[spans.length - 1]!;
  return text.slice(0, last.end) + o.separator.repeat(col - spans.length + 1) + written + text.slice(last.end);
}

// ── Encoding back to the file's encoding.
const single = new Map<string, Map<string, number>>();
function singleByteTable(label: "windows-1252" | "iso-8859-1"): Map<string, number> {
  let t = single.get(label);
  if (!t) {
    // The reverse of the decoder the import used (TextDecoder), so a byte read is written back as it was.
    const dec = new TextDecoder(label);
    t = new Map();
    for (let b = 0; b < 256; b++) {
      const ch = dec.decode(new Uint8Array([b]));
      if (ch !== "\uFFFD" && !t.has(ch)) t.set(ch, b);
    }
    single.set(label, t);
  }
  return t;
}

export function encodeText(text: string, encoding: ImportEncoding, bom: boolean): Uint8Array {
  if (encoding === "utf-8" || encoding === "utf-8-bom") {
    const body = new TextEncoder().encode(text);
    if (!bom) return body;
    const out = new Uint8Array(body.length + 3);
    out.set([0xef, 0xbb, 0xbf]);
    out.set(body, 3);
    return out;
  }
  if (encoding === "utf-16le" || encoding === "utf-16be") {
    const le = encoding === "utf-16le";
    const head = bom ? 2 : 0;
    const out = new Uint8Array(head + text.length * 2);
    if (bom) out.set(le ? [0xff, 0xfe] : [0xfe, 0xff]);
    for (let i = 0; i < text.length; i++) {
      const u = text.charCodeAt(i);
      out[head + 2 * i] = le ? u & 0xff : u >> 8;
      out[head + 2 * i + 1] = le ? u >> 8 : u & 0xff;
    }
    return out;
  }
  const table = singleByteTable(encoding);
  const out = new Uint8Array(text.length);
  let k = 0;
  for (const ch of text) {
    const b = table.get(ch);
    if (b === undefined) throw new EncodingError(`setCell: "${ch}" (U+${ch.codePointAt(0)!.toString(16).toUpperCase().padStart(4, "0")}) cannot be written in ${encoding}, the file's encoding. The file was not changed.`, { character: ch, encoding });
    out[k++] = b;
  }
  return out.subarray(0, k);
}
