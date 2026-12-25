/**
 * `fixData` (SDK Implementation §9, Step 6): No-Code's Fix Dataset. The problems `proposeFixes`
 * finds in the table become Fix steps (each with the proposal's values, unless an option replaces
 * them), the steps run on the raw table, and the table is imported again (`runFixCore`: comma
 * separated, "." decimals, the types the steps decided). No-Code applies every proposal it shows
 * with "Add all"; the SDK does the same, except dropping empty rows and columns, which is off by
 * default. `steps` replays a list of steps (or a Fix script file) exactly instead.
 */
import { readSpinomlFile } from "../internal/files";
import path from "node:path";
import { fixScriptFile, fixSourceOf, runFixCore } from "../../../../src/app-core/fix";
import { rawOf } from "../../../../src/preprocessing/fix/raw-dataset";
import { FIX_OPS, proposeFixes, tableToCsv, type FixNote, type FixStep, type RawTable } from "../../../../src/preprocessing/fix/steps";
import { IMPORT_ENCODINGS } from "../../../../src/preprocessing/import/encoding";
import { DATE_FORMATS, type DateFormatId } from "../../../../src/preprocessing/import/dates";
import { readArtifact, type FixScriptFile } from "../../../../src/registry/formats";
import { defaultName } from "../../../../src/registry/names";
import { createDataset } from "../../../../src/dataset/canonical";
import { reconcileRoles } from "../../../../src/workspace/roles";
import { FileError, FixFailedError, OptionError, UnsupportedFormatError } from "../internal/errors";
import { closest } from "../internal/options";
import { outputPaths, readBytes, writeAtomic } from "../runtime/fs";
import { Dataset, handleOf, setState, stateOf, type DatasetState } from "./dataset";

export interface FixOptions {
  /** Rows with more or fewer fields than the header: "pad" (missing values added), "drop", "join" (extra fields joined into the last column), or false (left as they are). Default: the proposal ("join" when long rows exist, else "pad"). */
  ragged?: "pad" | "drop" | "join" | false;
  /** Empty or duplicate column names renamed (default true). */
  rename_headers?: boolean;
  /**
   * Drop fully empty rows and columns (default false).
   *
   * Missing values can be handled through the normal DataScript preprocessing workflow, which provides proper missing-value handling methods. Users should enable dropping empty rows/columns only when they are certain they do not want to use a mathematical imputation or other preprocessing method for those values.
   */
  drop_empty?: boolean;
  /** Cells spelled as missing ("NA", "null", "?"…) become empty: true (the spellings found), false, or the list of spellings. Default true. */
  unify_missing?: boolean | string[];
  /**
   * Columns of dates written in several formats become ISO dates: true (each column's most frequent format), false, or { column: format }.
   * A cell that reads as several dates (03/04/2024) and has no decision is kept as written, with a note, and is therefore missing in the
   * fixed dataset; give its date in `date_decisions`.
   */
  unify_dates?: boolean | Record<string, DateFormatId>;
  /** Decisions for ambiguous dates: { column: { row: "YYYY-MM-DD" } }, rows as 0-based data rows. */
  date_decisions?: Record<string, Record<string, string>>;
  /** Columns of true / false written in several ways become booleans: true, false, or { column: { true_tokens, false_tokens } }. Default true. */
  unify_booleans?: boolean | Record<string, { true_tokens: string[]; false_tokens: string[] }>;
  /** Columns of numbers written with separators, currency, percent or spaces become plain numbers: true, false, or { column: { decimal, thousands } }. Default true. */
  numbers?: boolean | Record<string, { decimal: "." | ","; thousands: string | null }>;
  /** Decode the file's bytes again with this encoding first (No-Code never does it on its own: default false). */
  redecode?: (typeof IMPORT_ENCODINGS)[number] | false;
  /** Replay these steps (or the steps of a `spinoml-fix-script` file) exactly; the problems found are then not used. */
  steps?: FixStep[] | string;
  /** A Dataset input: "same" (default, as No-Code) makes a new version of the same handle; "new" returns a new handle and leaves the input as it was. */
  into?: "same" | "new";
}

export interface FixReport {
  ok: true;
  /** What proposeFixes found (id and text, as No-Code shows them). */
  problems_found: Array<{ id: string; text: string }>;
  /** The steps that ran (Fix script steps, No-Code's format). */
  steps_applied: FixStep[];
  /** Cells a step could not handle (rows as 0-based data rows). */
  notes: Array<{ step: number; column: string | null; row: number | null; value: string; message: string }>;
  /** The written path, or null. */
  output_file: string | null;
  dataset: Dataset;
  /** A Fix script No-Code can open (Data › Fix Dataset). */
  fix_script: FixScriptFile;
  /** Write `fix_script` as JSON. */
  saveFixScript(file: string): Promise<string>;
}

const KEYS = ["ragged", "rename_headers", "drop_empty", "unify_missing", "unify_dates", "date_decisions", "unify_booleans", "numbers", "redecode", "steps", "into"];
const W = "fixData";
const bad = (msg: string, option: string) => new OptionError(`${W}: ${msg}`, { option });
const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const strList = (v: unknown, k: string): string[] => {
  if (!Array.isArray(v) || v.some((x) => typeof x !== "string")) throw bad(`"${k}" must be a list of texts.`, k);
  return [...(v as string[])];
};

function checkOptions(options: unknown): FixOptions {
  if (options === undefined || options === null) return {};
  if (!isObj(options)) throw new OptionError(`${W}: options must be an object.`, {});
  const unknown = Object.keys(options).filter((k) => !KEYS.includes(k));
  if (unknown.length) throw new OptionError(`${W}: unknown option${unknown.length > 1 ? "s" : ""} ${unknown.map((k) => { const c = closest(k, KEYS); return `"${k}"${c.length ? ` (did you mean "${c[0]}"?)` : ""}`; }).join(", ")}. Known options: ${KEYS.join(", ")}.`, { unknown });
  const o = options as FixOptions;
  if (o.steps !== undefined) {
    const others = Object.keys(o).filter((k) => k !== "steps" && k !== "into" && (o as Record<string, unknown>)[k] !== undefined);
    if (others.length) throw bad(`"steps" replays a script exactly: it cannot be combined with ${others.map((k) => `"${k}"`).join(", ")}.`, "steps");
  }
  if (o.ragged !== undefined && ![false, "pad", "drop", "join"].includes(o.ragged as never)) throw bad('"ragged" is "pad", "drop", "join" or false.', "ragged");
  for (const k of ["rename_headers", "drop_empty"] as const) if (o[k] !== undefined && typeof o[k] !== "boolean") throw bad(`"${k}" must be true or false.`, k);
  if (o.unify_missing !== undefined && typeof o.unify_missing !== "boolean") strList(o.unify_missing, "unify_missing");
  if (o.unify_dates !== undefined && typeof o.unify_dates !== "boolean") {
    if (!isObj(o.unify_dates)) throw bad('"unify_dates" is true, false or { column: format }.', "unify_dates");
    for (const [c, f] of Object.entries(o.unify_dates)) if (!DATE_FORMATS.includes(f as DateFormatId)) throw bad(`"unify_dates.${c}" must be one of ${DATE_FORMATS.join(", ")}.`, "unify_dates");
  }
  if (o.date_decisions !== undefined) {
    if (!isObj(o.date_decisions)) throw bad('"date_decisions" is { column: { row: "YYYY-MM-DD" } }.', "date_decisions");
    for (const [c, d] of Object.entries(o.date_decisions)) {
      if (!isObj(d)) throw bad(`"date_decisions.${c}" is { row: "YYYY-MM-DD" }.`, "date_decisions");
      for (const [r, v] of Object.entries(d)) if (!/^\d+$/.test(r) || typeof v !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(v)) throw bad(`"date_decisions.${c}.${r}": rows are 0-based integers and dates "YYYY-MM-DD".`, "date_decisions");
    }
  }
  if (o.unify_booleans !== undefined && typeof o.unify_booleans !== "boolean") {
    if (!isObj(o.unify_booleans)) throw bad('"unify_booleans" is true, false or { column: { true_tokens, false_tokens } }.', "unify_booleans");
    for (const [c, t] of Object.entries(o.unify_booleans)) {
      if (!isObj(t) || Object.keys(t).some((k) => k !== "true_tokens" && k !== "false_tokens")) throw bad(`"unify_booleans.${c}" is { true_tokens, false_tokens }.`, "unify_booleans");
      strList(t.true_tokens, `unify_booleans.${c}.true_tokens`);
      strList(t.false_tokens, `unify_booleans.${c}.false_tokens`);
    }
  }
  if (o.numbers !== undefined && typeof o.numbers !== "boolean") {
    if (!isObj(o.numbers)) throw bad('"numbers" is true, false or { column: { decimal, thousands } }.', "numbers");
    for (const [c, n] of Object.entries(o.numbers)) {
      if (!isObj(n) || Object.keys(n).some((k) => k !== "decimal" && k !== "thousands") || (n.decimal !== "." && n.decimal !== ",") || (n.thousands !== null && typeof n.thousands !== "string")) throw bad(`"numbers.${c}" is { decimal: "." | ",", thousands: text or null }.`, "numbers");
    }
  }
  if (o.redecode !== undefined && o.redecode !== false && !IMPORT_ENCODINGS.includes(o.redecode as never)) throw bad(`"redecode" is false or one of ${IMPORT_ENCODINGS.join(", ")}.`, "redecode");
  if (o.into !== undefined && o.into !== "same" && o.into !== "new") throw bad('"into" is "same" or "new".', "into");
  return o;
}

/** The Fix steps for these problems and options (the order is the proposals' order, as "Add all"). */
export function stepsFor(table: RawTable, o: FixOptions): FixStep[] {
  const proposals = proposeFixes(table);
  const steps: FixStep[] = [];
  if (o.redecode) steps.push({ op: "redecode", encoding: o.redecode });
  const used = { dates: new Set<string>(), booleans: new Set<string>(), numbers: new Set<string>() };
  for (const p of proposals) {
    const s = structuredClone(p.step);
    switch (s.op) {
      case "ragged":
        if (o.ragged === false) continue;
        if (o.ragged) s.mode = o.ragged;
        break;
      case "renameHeaders":
        if (o.rename_headers === false) continue;
        break;
      case "dropEmpty":
        if (o.drop_empty !== true) continue;
        break;
      case "unifyMissing":
        if (o.unify_missing === false) continue;
        if (Array.isArray(o.unify_missing)) s.tokens = [...o.unify_missing];
        break;
      case "unifyDates": {
        if (o.unify_dates === false) continue;
        if (isObj(o.unify_dates) && o.unify_dates[s.column]) s.format = o.unify_dates[s.column]!;
        const d = o.date_decisions?.[s.column];
        if (d) s.decisions = Object.fromEntries(Object.entries(d).map(([r, v]) => [String(Number(r) + 1), v]));
        used.dates.add(s.column);
        break;
      }
      case "unifyBooleans": {
        if (o.unify_booleans === false) continue;
        const t = isObj(o.unify_booleans) ? o.unify_booleans[s.column] : undefined;
        if (t) {
          s.trueTokens = [...t.true_tokens];
          s.falseTokens = [...t.false_tokens];
        }
        used.booleans.add(s.column);
        break;
      }
      case "normalizeNumbers":
      case "toNumber": {
        if (o.numbers === false) continue;
        const n = isObj(o.numbers) ? o.numbers[s.column] : undefined;
        if (n) {
          s.decimal = n.decimal;
          s.thousands = n.thousands;
        }
        used.numbers.add(s.column);
        break;
      }
      default:
        break;
    }
    steps.push(s);
  }
  // A per-column value must name a column the problem was found in.
  const unmatched = (opt: string, given: unknown, seen: Set<string>) => {
    if (!isObj(given)) return;
    const extra = Object.keys(given).filter((c) => !seen.has(c));
    if (extra.length) throw bad(`"${opt}" names ${extra.map((c) => `"${c}"`).join(", ")}, where no such problem was found (use "steps" to add a step yourself).`, opt);
  };
  unmatched("unify_dates", o.unify_dates, used.dates);
  unmatched("date_decisions", o.date_decisions, used.dates);
  unmatched("unify_booleans", o.unify_booleans, used.booleans);
  unmatched("numbers", o.numbers, used.numbers);
  return steps;
}

async function stepsFromOption(v: FixStep[] | string): Promise<FixStep[]> {
  let steps: unknown;
  if (typeof v === "string") {
    const { text } = await readSpinomlFile(v, ["spinoml-fix-script"], W);
    let found;
    try {
      found = readArtifact(text, ["fixScript"]);
    } catch (err) {
      throw new UnsupportedFormatError(`${W}: ${path.basename(v)} is not a Fix script: ${(err as Error).message}`, { path: v });
    }
    steps = (found.items[0]!.value as FixScriptFile).steps;
  } else steps = v;
  if (!Array.isArray(steps)) throw bad('"steps" must be a list of Fix steps or the path of a Fix script file.', "steps");
  steps.forEach((s, i) => {
    if (!isObj(s) || !FIX_OPS.includes(s.op as never)) throw bad(`"steps[${i}]" is not a Fix step (op: ${FIX_OPS.join(", ")}).`, "steps");
  });
  return structuredClone(steps as FixStep[]);
}

/** The table Fix Dataset repairs: the fields as written when the data needs fixing, else the dataset as text. */
function tableOf(s: DatasetState): RawTable {
  return s.needsFixing ? s.needsFixing.raw : rawOf(s.ds);
}

/** Fix a dataset (a Dataset, or the path of a CSV file). */
export async function fixData(data: string | Dataset, output_file: string | null = null, options?: FixOptions): Promise<FixReport> {
  const o = checkOptions(options);
  if (output_file !== null && (typeof output_file !== "string" || !output_file)) throw new FileError(`${W}: output_file is a path or null.`, { path: String(output_file) });
  const input = data instanceof Dataset ? data : typeof data === "string" && data ? await Dataset.load(data) : null;
  if (!input) throw new OptionError(`${W}: give a Dataset or the path of a CSV file.`, {});
  const s = stateOf(input);
  const table = tableOf(s);
  const problems = proposeFixes(table).map((p) => ({ id: p.id, text: p.text }));
  const steps = o.steps !== undefined ? await stepsFromOption(o.steps) : stepsFor(table, o);
  const scriptName = defaultName("fixScript", { dataset: s.name }, []);
  const notesOf = (notes: FixNote[]) => notes.map((n) => ({ step: n.step, column: n.column, row: n.row === null ? null : n.row - 1, value: n.value, message: n.message }));
  let run;
  try {
    run = await runFixCore(table, steps, fixSourceOf(s.bytes ?? undefined), s.ds.id);
  } catch (err) {
    throw new FixFailedError(`${W}: a step could not run: ${(err as Error).message} Nothing was written.`, { reasons: [(err as Error).message], notes: [], steps_applied: steps, problems_found: problems });
  }
  const { result, imported } = run;
  if (!imported.ok) {
    throw new FixFailedError(`${W}: after the fixes, “${s.name}” still cannot be imported: ${imported.errors.join(" ")} Nothing was written.`, { reasons: imported.errors, notes: notesOf(result.notes), steps_applied: steps, problems_found: problems });
  }
  // The output file: the table as No-Code imports it again.
  let written: string | null = null;
  if (output_file !== null) {
    const [target] = await outputPaths(output_file, null, { inputs: s.path ? [s.path] : [], ...(s.fileName ? { stem: s.fileName } : {}) });
    await writeAtomic(target!, tableToCsv(result.table));
    written = target!;
  }
  // No-Code's version numbering: the next version, or version 1 when the data needed fixing.
  const version = s.needsFixing ? 1 : Math.max(...s.history.map((h) => h.version)) + 1;
  let ds = imported.commit.dataset;
  if (ds.version !== version) ds = await createDataset({ id: s.ds.id, columns: ds.columns, rowCount: ds.rowIds.length, rowIds: ds.rowIds, version });
  const next: DatasetState = {
    ...s,
    ds,
    roles: reconcileRoles(s.roles, ds),
    needsFixing: null,
    scanResult: null,
    resolved: null,
    prep: undefined,
    explorationFit: false,
    history: [...s.history, { version: ds.version, fingerprint: ds.fingerprint, made_by: scriptName }],
  };
  let out: Dataset;
  if ((o.into ?? "same") === "same" && data instanceof Dataset) {
    setState(input, next);
    out = input;
  } else out = handleOf({ ...next, parent: data instanceof Dataset ? input : null });
  const fix_script = fixScriptFile(scriptName, s.name, steps);
  return {
    ok: true,
    problems_found: problems,
    steps_applied: steps,
    notes: notesOf(result.notes),
    output_file: written,
    dataset: out,
    fix_script,
    async saveFixScript(file: string): Promise<string> {
      const [target] = await outputPaths(file, null, { default_ext: ".json", inputs: s.path ? [s.path] : [] });
      await writeAtomic(target!, JSON.stringify(fix_script, null, 2));
      return target!;
    },
  };
}
