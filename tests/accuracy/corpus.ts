/**
 * The reference corpus on the JavaScript side (Proving scientific accuracy §2). Every load
 * verifies the file's SHA-256 against tests/accuracy/corpus/manifest.json, so a test can never run
 * on a silently changed input. Python references read the same files (see reference/common.py).
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const CORPUS_DIR = path.join(path.dirname(fileURLToPath(import.meta.url)), "corpus");

export interface CorpusEntry {
  file: string;
  sha256: string;
  rows: number;
  columns: string[];
  task: string;
  target?: string;
  description: string;
}
export interface CorpusManifest {
  format: "spinoml-accuracy-corpus";
  version: number;
  files: Record<string, CorpusEntry>;
}

export function corpusManifest(): CorpusManifest {
  return JSON.parse(fs.readFileSync(path.join(CORPUS_DIR, "manifest.json"), "utf8")) as CorpusManifest;
}

/** RFC 4180 rows (quotes, doubled quotes, separators and line breaks inside quotes). */
export function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i]!;
    if (quoted) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else quoted = false;
      } else field += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === ",") {
      row.push(field);
      field = "";
    } else if (ch === "\n") {
      row.push(field);
      rows.push(row);
      row = [];
      field = "";
    } else field += ch;
  }
  if (field !== "" || row.length) {
    row.push(field);
    rows.push(row);
  }
  return rows;
}

export interface CorpusTable {
  name: string;
  entry: CorpusEntry;
  header: string[];
  /** Raw text cells (row-major). */
  cells: string[][];
  /** A column as numbers (empty → null; "inf" / "-inf" → ±Infinity; "true"/"false" → 1/0). */
  numeric(col: string): Array<number | null>;
  text(col: string): string[];
  /** Feature matrix (all columns but the target), row-major, missing → NaN. */
  matrix(columns?: string[]): number[][];
}

const toNum = (s: string): number | null => (s === "" ? null : s === "inf" ? Infinity : s === "-inf" ? -Infinity : s === "true" ? 1 : s === "false" ? 0 : Number(s));

export function loadCorpus(name: string): CorpusTable {
  const entry = corpusManifest().files[name];
  if (!entry) throw new Error(`No corpus file "${name}" (see tests/accuracy/corpus/manifest.json).`);
  const bytes = fs.readFileSync(path.join(CORPUS_DIR, entry.file));
  const hash = crypto.createHash("sha256").update(bytes).digest("hex");
  if (hash !== entry.sha256) throw new Error(`Corpus file ${entry.file} changed: sha256 ${hash} ≠ manifest ${entry.sha256}. Regenerate with generate.py and review the change.`);
  const [header, ...cells] = parseCsv(bytes.toString("utf8"));
  const at = (col: string) => {
    const i = header!.indexOf(col);
    if (i < 0) throw new Error(`${name}: no column "${col}"`);
    return i;
  };
  return {
    name,
    entry,
    header: header!,
    cells,
    numeric: (col) => cells.map((r) => toNum(r[at(col)]!)),
    text: (col) => cells.map((r) => r[at(col)]!),
    matrix: (columns) => {
      const cols = (columns ?? header!.filter((h) => h !== entry.target)).map(at);
      return cells.map((r) => cols.map((i) => toNum(r[i]!) ?? NaN));
    },
  };
}

export function corpusPath(name: string): string {
  const entry = corpusManifest().files[name];
  if (!entry) throw new Error(`No corpus file "${name}".`);
  return path.join(CORPUS_DIR, entry.file);
}
