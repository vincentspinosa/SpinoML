/**
 * Printing in a terminal: a dataset's rows as an aligned
 * table, and its profile. `formatDataset` / `formatProfile` return the text; `printDataset` /
 * `printProfile` write it (to process.stdout by default). A dataset that needs fixing prints its
 * fields as raw text.
 */
import { ColumnNotFoundError, OptionError } from "../internal/errors";
import { closest, unknownNames } from "../internal/options";
import { stateOf, type Dataset } from "./dataset";
import { cellText } from "./values";
import { profileOf } from "./profile";

export interface PrintDatasetOptions {
  /** Rows printed (default 20). */
  rows?: number;
  /** First row (0-based data row; negative counts from the end; default 0). */
  start?: number;
  /** Print every `step`-th row (default 1). */
  step?: number;
  /** Only these columns (names or 0-based indexes); null: every column. */
  include?: Array<string | number> | null;
  /** Every column but these; null: none. */
  exclude?: Array<string | number> | null;
  /** Longer values end with "…" (default 24). */
  maxColWidth?: number;
  /** Line width: wider tables wrap into column groups (default: the terminal's width, else 120). */
  width?: number;
  /** A row with each column's type under the header (default true). */
  showTypes?: boolean;
  /** Printed for a missing value (default "·"). */
  na?: string;
  output?: { write(text: string): unknown };
}

export interface PrintProfileOptions {
  sections?: Array<"summary" | "frequencies" | "missing">;
  width?: number;
  output?: { write(text: string): unknown };
}

const DATASET_KEYS = ["rows", "start", "step", "include", "exclude", "maxColWidth", "width", "showTypes", "na", "output"];
const PROFILE_KEYS = ["sections", "width", "output"];

function checkKeys(where: string, o: object, keys: readonly string[]): void {
  const bad = Object.keys(o).filter((k) => !keys.includes(k));
  if (bad.length) throw new OptionError(`${where}: unknown option${bad.length > 1 ? "s" : ""} ${unknownNames(bad, keys)}. Known options: ${keys.join(", ")}.`, { unknown: bad });
}
const int = (where: string, k: string, v: unknown, min: number) => {
  if (typeof v !== "number" || !Number.isInteger(v) || v < min) throw new OptionError(`${where}: "${k}" must be an integer ≥ ${min}.`, { option: k });
  return v;
};
const defaultWidth = () => (process.stdout.isTTY && process.stdout.columns ? process.stdout.columns : 120);
/** Visible length (code points). */
const len = (s: string) => [...s].length;
const pad = (s: string, w: number, right = false) => (right ? " ".repeat(Math.max(0, w - len(s))) + s : s + " ".repeat(Math.max(0, w - len(s))));
const cut = (s: string, w: number) => (len(s) <= w ? s : [...s].slice(0, Math.max(1, w - 1)).join("") + "…");
const oneLine = (s: string) => s.replace(/\r\n|\r|\n/g, "⏎").replace(/\t/g, "⇥");

/** Column groups that fit in `width` (each group starts with the fixed columns). */
function groups(widths: number[], fixed: number, width: number, gap: number): number[][] {
  const out: number[][] = [];
  let cur: number[] = [];
  let used = fixed;
  widths.forEach((w, i) => {
    if (cur.length && used + gap + w > width) {
      out.push(cur);
      cur = [];
      used = fixed;
    }
    cur.push(i);
    used += gap + w;
  });
  if (cur.length) out.push(cur);
  return out;
}

export function formatDataset(dataset: Dataset, options: PrintDatasetOptions = {}): string {
  const W = "printDataset";
  if (!options || typeof options !== "object") throw new OptionError(`${W}: options must be an object.`, {});
  checkKeys(W, options, DATASET_KEYS);
  const s = stateOf(dataset);
  const n = s.ds.rowIds.length;
  const names = s.ds.columns.map((c) => c.meta.name);
  const count = options.rows === undefined ? 20 : int(W, "rows", options.rows, 0);
  const step = options.step === undefined ? 1 : int(W, "step", options.step, 1);
  const maxW = options.maxColWidth === undefined ? 24 : int(W, "maxColWidth", options.maxColWidth, 2);
  const width = options.width === undefined ? defaultWidth() : int(W, "width", options.width, 20);
  const showTypes = options.showTypes === undefined ? true : options.showTypes;
  if (typeof showTypes !== "boolean") throw new OptionError(`${W}: "showTypes" must be true or false.`, { option: "showTypes" });
  const na = options.na === undefined ? "·" : options.na;
  if (typeof na !== "string") throw new OptionError(`${W}: "na" must be a text.`, { option: "na" });
  let start = 0;
  if (options.start !== undefined) {
    const v = options.start;
    if (typeof v !== "number" || !Number.isInteger(v)) throw new OptionError(`${W}: "start" must be an integer.`, { option: "start" });
    if (v < -n || v >= n) throw new OptionError(`${W}: "start" ${v} is outside the dataset (${n} rows: ${n ? `${-n} to ${n - 1}` : "none"}).`, { option: "start", nRows: n });
    start = v < 0 ? n + v : v;
  }
  const inc = options.include ?? null;
  const exc = options.exclude ?? null;
  if (inc !== null && exc !== null) throw new OptionError(`${W}: give "include" or "exclude", not both.`, { options: ["include", "exclude"] });
  const resolve = (list: unknown, k: string): number[] => {
    if (!Array.isArray(list)) throw new OptionError(`${W}: "${k}" must be a list of column names or indexes, or null.`, { option: k });
    return list.map((c) => {
      if (typeof c === "number") {
        if (!Number.isInteger(c) || c < 0 || c >= names.length) throw new ColumnNotFoundError(`${W}: column index ${c} is outside the dataset (0 to ${names.length - 1}).`, { column: c });
        return c;
      }
      const i = names.indexOf(String(c));
      if (i < 0) {
        const sug = closest(String(c), names);
        throw new ColumnNotFoundError(`${W}: no column "${String(c)}"${sug.length ? ` (did you mean ${sug.map((x) => `"${x}"`).join(" or ")}?)` : ""}.`, { column: String(c), suggestions: sug });
      }
      return i;
    });
  };
  let cols = names.map((_, i) => i);
  if (inc !== null) cols = [...new Set(resolve(inc, "include"))];
  if (exc !== null) {
    const drop = new Set(resolve(exc, "exclude"));
    cols = cols.filter((i) => !drop.has(i));
  }
  const rows: number[] = [];
  for (let i = start; i < n && rows.length < count; i += step) rows.push(i);

  const raw = !!s.needsFixing;
  const cell = (c: number, r: number) => {
    const col = s.ds.columns[c]!;
    if (raw) return oneLine(String(col.values[r] ?? ""));
    const t = cellText(col, r);
    return t === null ? na : oneLine(t);
  };
  const header = cols.map((c) => oneLine(names[c]!));
  const types = cols.map((c) => (raw ? "raw text" : s.ds.columns[c]!.meta.storedType));
  const body = rows.map((r) => cols.map((c) => cell(c, r)));
  const numericCol = cols.map((c) => !raw && ["Integer", "Float"].includes(s.ds.columns[c]!.meta.storedType));
  const widths = cols.map((_, k) => Math.min(maxW, body.reduce((w, b) => Math.max(w, len(b[k]!)), Math.max(len(header[k]!), showTypes ? len(types[k]!) : 0))));
  const idxW = Math.max(1, len(String(rows.reduce((a, b) => Math.max(a, b), 0))));
  const gap = 2;
  const lines: string[] = [];
  const title = `${s.name}: ${n} row${n === 1 ? "" : "s"} × ${names.length} column${names.length === 1 ? "" : "s"}${raw ? " (needs fixing: the fields as written)" : ""}`;
  lines.push(title);
  if (!cols.length) {
    lines.push("(no column selected)");
    return lines.join("\n");
  }
  const parts = groups(widths, idxW, width, gap);
  parts.forEach((g, gi) => {
    if (gi > 0) lines.push("");
    const line = (first: string, cells: string[], right: boolean[]) => [pad(first, idxW, true), ...g.map((k, j) => pad(cut(cells[j]!, widths[k]!), widths[k]!, right[j]))].join(" ".repeat(gap)).trimEnd();
    lines.push(line("#", g.map((k) => header[k]!), g.map(() => false)));
    if (showTypes) lines.push(line("", g.map((k) => types[k]!), g.map(() => false)));
    lines.push([("─").repeat(idxW), ...g.map((k) => "─".repeat(widths[k]!))].join(" ".repeat(gap)));
    rows.forEach((r, ri) => lines.push(line(String(r), g.map((k) => body[ri]![k]!), g.map((k) => numericCol[k]!))));
  });
  if (rows.length < n) {
    const last = rows[rows.length - 1];
    lines.push(rows.length ? `(${rows.length > 1 ? `rows ${rows[0]}–${last}` : `row ${rows[0]}`}${step > 1 ? `, every ${step}` : ""}: ${rows.length} of ${n} shown)` : `(0 of ${n} rows shown)`);
  }
  return lines.join("\n");
}

export function printDataset(dataset: Dataset, options: PrintDatasetOptions = {}): void {
  const text = formatDataset(dataset, options);
  (options.output ?? process.stdout).write(`${text}\n`);
}

/** The numbers of the profile: integers as they are, others with 4 significant digits. */
function num(v: number | null | undefined): string {
  if (v === null || v === undefined) return "—";
  if (!Number.isFinite(v)) return String(v);
  return Number.isInteger(v) ? String(v) : v.toPrecision(4);
}

function table(head: string[], rows: string[][], right: boolean[], width: number): string[] {
  const widths = head.map((h, k) => Math.max(len(h), ...rows.map((r) => len(r[k]!))));
  // The last column (free text) is cut to the line width.
  const fixed = widths.slice(0, -1).reduce((a, w) => a + w + 3, 0);
  widths[widths.length - 1] = Math.max(len(head[head.length - 1]!), Math.min(widths[widths.length - 1]!, width - fixed));
  const line = (cells: string[], hdr: boolean) => cells.map((c, k) => pad(cut(c, widths[k]!), widths[k]!, !hdr && right[k]!)).join(" | ").trimEnd();
  return [line(head, true), widths.map((w) => "─".repeat(w)).join("─┼─"), ...rows.map((r) => line(r, false))];
}

export function formatProfile(dataset: Dataset, options: PrintProfileOptions = {}): string {
  const W = "printProfile";
  if (!options || typeof options !== "object") throw new OptionError(`${W}: options must be an object.`, {});
  checkKeys(W, options, PROFILE_KEYS);
  const width = options.width === undefined ? defaultWidth() : int(W, "width", options.width, 20);
  const all = ["summary", "frequencies", "missing"] as const;
  const sections = options.sections ?? [...all];
  if (!Array.isArray(sections) || !sections.length || sections.some((x) => !all.includes(x))) throw new OptionError(`${W}: "sections" is a list of "summary", "frequencies", "missing".`, { option: "sections" });
  const p = profileOf(dataset);
  const s = stateOf(dataset);
  const out: string[] = [`${s.name}: profile of version ${p.version} (${s.ds.rowIds.length} rows × ${s.ds.columns.length} columns)`];
  if (sections.includes("summary")) {
    const rows = p.summary.filter((r) => r.kind === "numeric").map((r) => [r.column, String(r.count), String(r.missing), num(r.mean), num(r.stdSample), num(r.min), num(r.q1), num(r.median), num(r.q3), num(r.max), num(r.skewness)]);
    out.push("", rows.length ? table(["Column", "Count", "Missing", "Mean", "Std (sample)", "Min", "Q1", "Median", "Q3", "Max", "Skewness"], rows, [false, ...Array(10).fill(true)], width).join("\n") : "No numeric column.");
  }
  if (sections.includes("frequencies")) {
    const rows = p.summary.filter((r) => r.kind === "categorical").map((r) => [r.column, String(r.count), String(r.missing), r.mostFrequent ?? ""]);
    out.push("", "Most frequent values", rows.length ? table(["Column", "Count", "Missing", "Most frequent values"], rows, [false, true, true, false], width).join("\n") : "No categorical or text column.");
  }
  if (sections.includes("missing")) out.push("", `Missing values: ${p.missingValues}${p.missingValues ? ` (${Object.entries(p.missingByColumn).filter(([, n]) => n).map(([c, n]) => `${c}: ${n}`).join(", ")})` : ""}`);
  return out.join("\n");
}

export function printProfile(dataset: Dataset, options: PrintProfileOptions = {}): void {
  const text = formatProfile(dataset, options);
  (options.output ?? process.stdout).write(`${text}\n`);
}
