/**
 * `fixData`: the errors that `proposeFixes` finds in the table become Fix steps (each with its default
 * repair, unless an option replaces it or `ignore` names the error), the steps run on the raw table, and
 * the table is imported again (`runFixCore`: comma separated, "." decimals, the types the steps decided).
 * `steps` replays a list of steps (or a Fix script file) exactly instead.
 */
import { checkRoom } from "../runtime/memory";
import { readSpinomlFile } from "../internal/files";
import path from "node:path";
import { fixScriptFile, runFixCore } from "../../../src/workflow/fix";
import { rawTableOfScan } from "../../../src/workflow/import";
import { rawOf } from "../../../src/preprocessing/fix/raw-dataset";
import { dateReadings, FALSE_WORDS, FIX_OPS, FIXABLE_ERRORS, numberMarks, otherUnits, plainNumber, proposeFixes, splitUnit, tableToCsv, TRUE_WORDS, usualDecimal, type FixableError, type FixNote, type FixProposal, type FixStep, type RawTable } from "../../../src/preprocessing/fix/steps";
import { DATE_FORMATS, type DateFormatId } from "../../../src/preprocessing/import/dates";
import { readArtifact, type FixScriptFile } from "../../../src/registry/formats";
import { createDataset } from "../../../src/dataset/canonical";
import { changedBy } from "../../../src/pipeline/lineage";
import { reconcileRoles } from "../../../src/dataset/roles";
import { FileError, FixFailedError, OptionError, UnsupportedFormatError } from "../internal/errors";
import { unknownNames } from "../internal/options";
import { outputPaths, writeAtomic } from "../runtime/fs";
import { Dataset, handleOf, setState, stateOf, type DatasetState, type Repair } from "./dataset";

/** The marks of the numbers of a column. */
export interface NumberMarks {
  decimal: "." | ",";
  /** Omitted: the one found. */
  thousands?: string | null;
}

/** The words of a column of true and false. */
export interface BooleanWords {
  trueTokens: string[];
  falseTokens: string[];
}

/** One unit, several units (each in columns of its own), or what each unit is worth. */
export type UnitChoice = string | string[] | Record<string, number>;

export interface FixOptions {
  /** The errors to leave as they are. */
  ignore?: FixableError[];
  /** Lines above the column names: how many to remove. Default: those found. */
  title?: number;
  /** Rows with more or fewer fields than the names: "pad" (missing values added), "drop", or "join" (extra fields joined into the last column). Default: "join" when some rows are too long, else "pad". */
  rows?: "pad" | "drop" | "join";
  /** The words that mean "missing". Default: those found ("NA", "null", "?"…). */
  missing?: string[];
  /** The marks of the numbers, for the whole table or by column. Default: those found in each column. */
  numbers?: NumberMarks | Record<string, NumberMarks>;
  /** The units written beside the numbers, for the whole table or by column. Default: a column with several units stays a text. */
  units?: UnitChoice | Record<string, UnitChoice>;
  /** The format of the dates, for the whole table or by column. Default: found in the column, then in the other columns of dates; else the month is the number beside the year. */
  dates?: DateFormatId | Record<string, DateFormatId>;
  /** The words of true and false, for the whole table or by column. Default: true, yes, y, t, 1, oui, vrai and false, no, n, f, 0, non, faux. */
  booleans?: BooleanWords | Record<string, BooleanWords>;
  /** Replay these steps (or the steps of a `spinoml-fix-script` file) exactly; the errors found are then not used. */
  steps?: FixStep[] | string;
  /** A Dataset input: "same" (default) makes a new version of the same handle; "new" returns a new handle and leaves the input as it was. */
  into?: "same" | "new";
}

export interface FixProblem {
  error: FixableError;
  /** null: an error of the whole table. */
  column: string | null;
  /** What was found, and what to give when the default isn't right. */
  text: string;
  /** false: left as it was, because `ignore` names it or because only you can decide (the text says how). */
  fixed: boolean;
  /** true: the file doesn't say enough, so the repair is a guess that you should check. */
  toCheck: boolean;
}

export interface FixReport {
  ok: true;
  /** The errors found, in the order of the repairs. */
  problemsFound: FixProblem[];
  /** The steps that ran (Fix script steps). */
  stepsApplied: FixStep[];
  /** What was removed, renamed or lost, and the cells a step could not read (rows as 0-based data rows). */
  notes: Array<{ step: number; column: string | null; row: number | null; value: string; message: string }>;
  /** The written path, or null. */
  outputFile: string | null;
  dataset: Dataset;
  /** The Fix script, which `steps` reads. */
  fixScript: FixScriptFile;
  /** Write `fixScript` as JSON. */
  saveFixScript(file: string): Promise<string>;
}

const KEYS = ["ignore", "title", "rows", "missing", "numbers", "units", "dates", "booleans", "steps", "into"];
const W = "fixData";
const bad = (msg: string, option: string) => new OptionError(`${W}: ${msg}`, { option });
const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isTexts = (v: unknown): v is string[] => Array.isArray(v) && v.length > 0 && v.every((x) => typeof x === "string");

/** A value for the whole table, or one for each column. */
interface Choice<T> {
  all?: T;
  columns: Record<string, T>;
}

function choiceOf<T>(v: unknown, option: string, whole: (v: unknown) => boolean, check: (v: unknown, where: string) => T, shape: string): Choice<T> {
  if (v === undefined) return { columns: {} };
  if (whole(v)) return { all: check(v, option), columns: {} };
  if (!isObj(v)) throw bad(`"${option}" is ${shape}, or { column: ${shape} }.`, option);
  return { columns: Object.fromEntries(Object.entries(v).map(([c, x]) => [c, check(x, `${option}.${c}`)])) };
}

const MARKS = '{ decimal: "." or ",", thousands: text or null }';
const WORDS = "{ trueTokens, falseTokens }";
const UNITS = '"kg", ["kg", "cm"] or { kg: 1, lb: 0.4536 }';

const readMarks = (v: unknown, where: string): NumberMarks => {
  if (!isObj(v) || Object.keys(v).some((k) => k !== "decimal" && k !== "thousands") || (v.decimal !== "." && v.decimal !== ",") || (v.thousands !== undefined && v.thousands !== null && typeof v.thousands !== "string")) throw bad(`"${where}" is ${MARKS}.`, "numbers");
  if (v.thousands === v.decimal) throw bad(`"${where}": the same mark can't be the decimal mark and the thousands separator.`, "numbers");
  return v as unknown as NumberMarks;
};

const readWords = (v: unknown, where: string): BooleanWords => {
  if (!isObj(v) || Object.keys(v).some((k) => k !== "trueTokens" && k !== "falseTokens") || !isTexts(v.trueTokens) || !isTexts(v.falseTokens)) throw bad(`"${where}" is ${WORDS}, two lists of texts.`, "booleans");
  const no = new Set(v.falseTokens.map((x) => x.trim().toLowerCase()));
  const both = v.trueTokens.find((x) => no.has(x.trim().toLowerCase()));
  if (both !== undefined) throw bad(`"${where}": "${both}" is in both lists.`, "booleans");
  return v as unknown as BooleanWords;
};

const readFormat = (v: unknown, where: string): DateFormatId => {
  if (!DATE_FORMATS.includes(v as DateFormatId)) throw bad(`"${where}" must be one of ${DATE_FORMATS.join(", ")}.`, "dates");
  return v as DateFormatId;
};

/** The units of a column: with what each is worth, or only their names. */
interface Units {
  names: string[];
  worth: Record<string, number> | null;
}

const isWorths = (v: unknown): v is Record<string, number> => isObj(v) && Object.keys(v).length > 0 && Object.values(v).every((x) => typeof x === "number");

const readUnits = (v: unknown, where: string): Units => {
  if (isWorths(v)) {
    const wrong = Object.keys(v).find((u) => !(Number.isFinite(v[u]) && v[u] !== 0));
    if (wrong !== undefined) throw bad(`"${where}": what "${wrong}" is worth must be a number other than 0.`, "units");
    if (!Object.values(v).includes(1)) throw bad(`"${where}": one unit must be worth 1, the unit of the result. For example { kg: 1, lb: 0.4536 } gives kilograms.`, "units");
    return { names: Object.keys(v), worth: v };
  }
  const names = typeof v === "string" ? [v] : v;
  if (!isTexts(names) || names.some((u) => !u.trim())) throw bad(`"${where}" is ${UNITS}.`, "units");
  return { names: names.map((u) => u.trim()), worth: null };
};

interface Checked {
  ignore: ReadonlySet<FixableError>;
  title?: number;
  rows?: "pad" | "drop" | "join";
  missing?: string[];
  asWritten?: boolean;
  numbers: Choice<NumberMarks>;
  units: Choice<Units>;
  dates: Choice<DateFormatId>;
  booleans: Choice<BooleanWords>;
  steps?: FixStep[] | string;
  into: "same" | "new";
}

function checkOptions(options: unknown): Checked {
  if (options !== undefined && options !== null && !isObj(options)) throw new OptionError(`${W}: options must be an object.`, {});
  const o = (options ?? {}) as FixOptions;
  const given = Object.keys(o).filter((k) => (o as Record<string, unknown>)[k] !== undefined);
  const unknown = Object.keys(o).filter((k) => !KEYS.includes(k));
  if (unknown.length) {
    const names = unknown.includes("names") ? ' The names of the columns are always made unique: to leave them, give ignore: ["names"].' : "";
    throw new OptionError(`${W}: unknown option${unknown.length > 1 ? "s" : ""} ${unknownNames(unknown, KEYS)}.${names} Known options: ${KEYS.join(", ")}.`, { unknown });
  }
  if (o.steps !== undefined) {
    const others = given.filter((k) => k !== "steps" && k !== "into");
    if (others.length) throw bad(`"steps" replays a script exactly: it cannot be combined with ${others.map((k) => `"${k}"`).join(", ")}.`, "steps");
  }
  if (o.ignore !== undefined) {
    if (!Array.isArray(o.ignore)) throw bad(`"ignore" is a list of errors: ${FIXABLE_ERRORS.join(", ")}.`, "ignore");
    const wrong = o.ignore.filter((x) => !FIXABLE_ERRORS.includes(x)).map(String);
    if (wrong.length) throw bad(`"ignore" names an unknown error: ${unknownNames(wrong, FIXABLE_ERRORS)}. The errors are ${FIXABLE_ERRORS.join(", ")}.`, "ignore");
    const both = o.ignore.find((x) => given.includes(x));
    if (both) throw bad(`"${both}" is both in "ignore" and given: keep one of them.`, "ignore");
  }
  if (o.title !== undefined && (!Number.isInteger(o.title) || o.title < 1)) throw bad('"title" is the number of lines above the names (1 or more). To leave them, give ignore: ["title"].', "title");
  if (o.rows !== undefined && !["pad", "drop", "join"].includes(o.rows)) throw bad('"rows" is "pad", "drop" or "join". To leave the rows as they are, give ignore: ["rows"].', "rows");
  if (o.missing !== undefined && !isTexts(o.missing)) throw bad('"missing" is a list of texts. To leave the words as they are, give ignore: ["missing"].', "missing");
  if (o.into !== undefined && o.into !== "same" && o.into !== "new") throw bad('"into" is "same" or "new".', "into");
  return {
    ignore: new Set(o.ignore),
    ...(o.title !== undefined ? { title: o.title } : {}),
    ...(o.rows ? { rows: o.rows } : {}),
    ...(o.missing ? { missing: o.missing } : {}),
    numbers: choiceOf(o.numbers, "numbers", (v) => isObj(v) && ["decimal", "thousands"].some((k) => k in v && !isObj(v[k])), readMarks, MARKS),
    units: choiceOf(o.units, "units", (v) => typeof v === "string" || Array.isArray(v) || isWorths(v), readUnits, UNITS),
    dates: choiceOf(o.dates, "dates", (v) => typeof v === "string", readFormat, "a format"),
    booleans: choiceOf(o.booleans, "booleans", (v) => isObj(v) && ["trueTokens", "falseTokens"].some((k) => k in v && !isObj(v[k])), readWords, WORDS),
    ...(o.steps !== undefined ? { steps: o.steps } : {}),
    into: o.into ?? "same",
  };
}

const key = (x: string) => x.trim().toLowerCase();
const isNumberCell = (v: string) => /^[+-]?[\d.,]+$/.test(v.trim());

/** The errors found, and the Fix steps for them with these options, in the order of the repairs. */
function planOf(raw: RawTable, o: Checked): { found: FixProposal[]; steps: FixStep[]; table: RawTable } {
  const { found, table } = proposeFixes(raw, o);
  const steps = found.flatMap((p) => (p.step && p.column === null && !o.ignore.has(p.error) ? [p.step] : []));
  const title = found.find((p) => p.error === "title" && !p.step);
  for (const option of ["numbers", "units", "dates", "booleans"] as const) {
    const wrong = Object.keys(o[option].columns).filter((c) => !table.columns.includes(c));
    if (wrong.length) throw bad(`"${option}" names a column that does not exist: ${unknownNames(wrong, table.columns)}.${title ? ` ${title.text} ${title.advice}` : ""}`, option);
  }
  const missing = new Set([...(o.missing ?? []), ...found.flatMap((p) => (p.step?.op === "unifyMissing" ? p.step.tokens : []))].map((x) => x.trim()));
  const cellsOf = (c: number) => table.rows.map((r) => (r[c] ?? "").trim()).filter((v) => v !== "" && !missing.has(v));
  const usual = o.asWritten ? usualDecimal(table.columns.map((_, c) => cellsOf(c))) : ".";
  table.columns.forEach((column, c) => {
    if (table.columns.indexOf(column) !== c) return;
    const cells = cellsOf(c);
    const mine = found.filter((p) => p.column === column && p.step && !o.ignore.has(p.error)).map((p) => p.step!);
    steps.push(...mine.filter((s) => s.op === "unifyMissing"));
    const nothing = (option: string, what: string) => bad(`"${option}" names "${column}", which holds no ${what}.`, option);
    const repairs = [unitStep(), numberStep(), dateStep(), booleanStep()].filter((s): s is FixStep => s !== null);
    // One repair for a column: the first one that the options ask, else the one found.
    if (repairs.length) steps.push(repairs[0]!);

    function marksOf(core: readonly string[]): { decimal: "." | ","; thousands: string | null } {
      const auto = numberMarks(core, usual);
      const given = o.numbers.columns[column] ?? o.numbers.all;
      if (!given) return auto;
      return { decimal: given.decimal, thousands: given.thousands !== undefined ? given.thousands : auto.thousands !== given.decimal ? auto.thousands : given.decimal === "," ? "." : "," };
    }
    function unitStep(): FixStep | null {
      const named = o.units.columns[column];
      const units = named ?? o.units.all;
      if (!units) return null;
      const read = cells.map((v) => splitUnit(v, units.names));
      const used = [...new Set(read.flatMap((x) => (x && x.unit ? [x.unit] : [])))];
      const others = otherUnits(cells, units.names);
      if (!used.length) {
        if (named) throw nothing("units", `number in ${units.names.filter(Boolean).join(" or ")}`);
        return null;
      }
      // A text such as "size 3 kg" among others is not a column of numbers.
      if (!named && read.filter(Boolean).length + (others.length ? cells.length : 0) < 0.8 * cells.length) return null;
      const all = [...new Set([...used, ...others])];
      if (others.length || (!units.worth && used.length > 1)) {
        const example = `{ ${JSON.stringify(column)}: { ${all.map((u, i) => `${JSON.stringify(u)}: ${i ? "…" : 1}`).join(", ")} } }`;
        throw bad(`“${column}” holds numbers in ${all.join(", ")}. Say what each unit is worth: units: ${example}.`, "units");
      }
      const { decimal, thousands } = marksOf(read.flatMap((x) => (x ? [x.core] : [])));
      return { op: "convertUnits", column, units: units.worth ?? { [used[0]!]: 1 }, decimal, thousands };
    }
    function numberStep(): FixStep | null {
      const s = mine.find((x) => x.op === "normalizeNumbers" || x.op === "toNumber");
      const named = o.numbers.columns[column];
      if (named && !cells.some((v) => /\d/.test(v))) throw nothing("numbers", "number");
      const mixed = found.find((p) => p.error === "units" && p.column === column);
      if (mixed) {
        if (named) throw bad(`"numbers" names “${column}”, which holds several units. ${mixed.advice}`, "numbers");
        return null;
      }
      if (!named && !o.numbers.all) return s ?? null;
      const { decimal, thousands } = marksOf(cells);
      const read = cells.filter((v) => plainNumber(v, decimal, thousands) !== null).length;
      const asked = named || (cells.some((v) => /\d[.,' \u00a0\u202f]\d/.test(v)) && read >= 0.8 * cells.length);
      return asked ? { op: read === cells.length ? "normalizeNumbers" : "toNumber", column, decimal, thousands } : (s ?? null);
    }
    function dateStep(): FixStep | null {
      const s = mine.find((x) => x.op === "unifyDates");
      const named = o.dates.columns[column];
      if (named && !cells.some((v) => dateReadings(v).size > 0)) throw nothing("dates", "date");
      const format = named ?? (s && o.dates.all);
      return format ? { op: "unifyDates", column, format } : (s ?? null);
    }
    function booleanStep(): FixStep | null {
      const s = mine.find((x) => x.op === "unifyBooleans");
      const named = o.booleans.columns[column];
      if (named) {
        const words = new Set([...named.trueTokens, ...named.falseTokens].map(key));
        if (!cells.some((v) => words.has(key(v)))) throw nothing("booleans", "word of these lists");
        return { op: "unifyBooleans", column, trueTokens: [...named.trueTokens], falseTokens: [...named.falseTokens] };
      }
      const all = o.booleans.all;
      if (!all) return s ?? null;
      // For the whole table, these words are added to the usual ones.
      const [yes, no] = [new Set(all.trueTokens.map(key)), new Set(all.falseTokens.map(key))];
      const trueTokens = [...yes, ...TRUE_WORDS.filter((x) => !yes.has(x) && !no.has(x))];
      const falseTokens = [...no, ...FALSE_WORDS.filter((x) => !yes.has(x) && !no.has(x))];
      const words = new Set([...trueTokens, ...falseTokens]);
      const asked = cells.length > 0 && cells.every((v) => words.has(key(v))) && cells.some((v) => (yes.has(key(v)) || no.has(key(v))) && !isNumberCell(v));
      return s || asked ? { op: "unifyBooleans", column, trueTokens, falseTokens } : null;
    }
  });
  return { found, steps, table };
}

/** Each error found, with what was done about it. */
function problemsOf(found: readonly FixProposal[], steps: readonly FixStep[], o: Checked): FixProblem[] {
  return found.map((p) => {
    const same = (s: FixStep) => (p.error === "missing") === (s.op === "unifyMissing");
    const fixed = p.column === null ? steps.some((s) => s.op === p.step?.op) : steps.some((s) => "column" in s && s.column === p.column && same(s));
    // The advice is about the default: not about a value that the caller gave.
    const choice = p.error === "dates" || p.error === "units" || p.error === "numbers" ? o[p.error] : null;
    const decided = !!choice && fixed && (choice.all !== undefined || p.column! in choice.columns);
    const advice = !!p.advice && !decided && o.steps === undefined && !o.ignore.has(p.error);
    return { error: p.error, column: p.column, text: advice ? `${p.text} ${p.advice}` : p.text, fixed, toCheck: advice && fixed };
  });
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

/** The options of `Dataset.load` that say how the file is laid out, not how its cells are read. */
const LAYOUT = ["name", "encoding", "separator", "quoteChar", "header", "skipRows", "skipFooterRows", "commentPrefix", "trim", "raggedPolicy", "roles", "target", "idColumn"];

/** The table to repair: the cells as written in the file when nothing was decided about them, else the dataset as text. */
function tableOf(s: DatasetState): { table: RawTable; asWritten: boolean } {
  if (s.needsFixing) return { table: s.needsFixing.raw, asWritten: true };
  const asWritten = !!s.source && s.source.of === s.ds && !!s.scanResult && Object.keys(s.options ?? {}).every((k) => LAYOUT.includes(k));
  return { table: asWritten ? rawTableOfScan(s.source!.bytes, s.mapped.settings, s.scanResult!) : rawOf(s.ds), asWritten };
}

/** An option names a column whose cells were already read as something else: what it says would do nothing. */
function refuseTyped(s: DatasetState, o: Checked): void {
  for (const option of ["numbers", "units", "booleans"] as const) {
    for (const name of Object.keys(o[option].columns)) {
      const type = s.ds.columns.find((c) => c.meta.name === name)?.meta.storedType;
      if (type && type !== "Text" && type !== "Categorical") throw bad(`"${option}" names "${name}", already read as ${type}. Give fixData the path of the file, or a dataset loaded without options.`, option);
    }
  }
}

/** How the file was written before these steps. The models keep it: a new file written like it is read the same way. */
function repairOf(steps: readonly FixStep[], before?: Repair): Repair {
  const out: Repair = before ? structuredClone(before) : { missingTokens: [], columnMissingTokens: {}, columnDateFormats: {}, columnBooleanTokens: {}, numbers: null };
  const marks: Array<NonNullable<Repair["numbers"]>> = [];
  for (const s of steps) {
    if (s.op === "unifyMissing" && s.column === null) out.missingTokens.push(...s.tokens);
    else if (s.op === "unifyMissing") out.columnMissingTokens[s.column!] = [...(Object.hasOwn(out.columnMissingTokens, s.column!) ? out.columnMissingTokens[s.column!]! : []), ...s.tokens];
    else if (s.op === "unifyDates") out.columnDateFormats[s.column] = s.format;
    else if (s.op === "unifyBooleans") out.columnBooleanTokens[s.column] = { trueTokens: s.trueTokens, falseTokens: s.falseTokens };
    else if (s.op === "normalizeNumbers" || s.op === "toNumber" || s.op === "convertUnits") marks.push({ decimal: s.decimal, thousands: s.thousands });
  }
  // Those of the whole file, when its columns agree (a column of small numbers shows no thousands).
  const [decimals, thousands] = [new Set(marks.map((m) => m.decimal)), new Set(marks.flatMap((m) => m.thousands ?? []))];
  if (decimals.size === 1 && thousands.size < 2 && (decimals.has(",") || thousands.size)) out.numbers = { decimal: marks[0]!.decimal, thousands: [...thousands][0] ?? null };
  return out;
}

/** Fix a dataset (a Dataset, or the path of a CSV file). */
export async function fixData(data: string | Dataset, outputFile: string | null = null, options?: FixOptions): Promise<FixReport> {
  const o = checkOptions(options);
  if (outputFile !== null && (typeof outputFile !== "string" || !outputFile)) throw new FileError(`${W}: outputFile is a path or null.`, { path: String(outputFile) });
  const input = data instanceof Dataset ? data : typeof data === "string" && data ? await Dataset.load(data) : null;
  if (!input) throw new OptionError(`${W}: give a Dataset or the path of a CSV file.`, {});
  const s = stateOf(input);
  checkRoom(s.name, "fixData", s.ds.rowIds.length * s.ds.columns.length);
  const { table, asWritten } = tableOf(s);
  if (!asWritten) refuseTyped(s, o);
  const plan = planOf(table, { ...o, asWritten });
  const steps = o.steps !== undefined ? await stepsFromOption(o.steps) : plan.steps;
  const problems = problemsOf(plan.found, steps, o);
  // A column left as it is stays a text: the reader would read it on its own.
  const left = Object.fromEntries(plan.found.flatMap((p) => (p.column !== null && p.error !== "missing" && o.ignore.has(p.error) ? [[p.column, { type: "Text" as const }]] : [])));
  const scriptName = `Fix — ${s.name}`;
  const notesOf = (notes: FixNote[]) => notes.map((n) => ({ step: n.step, column: n.column, row: n.row === null ? null : n.row - 1, value: n.value, message: n.message }));
  let run;
  try {
    run = await runFixCore(table, steps, s.ds.id, { ...s.mapped.overrides, ...left });
  } catch (err) {
    throw new FixFailedError(`${W}: a step could not run: ${(err as Error).message} Nothing was written.`, { reasons: [(err as Error).message], notes: [], stepsApplied: steps, problemsFound: problems });
  }
  const { result, imported } = run;
  if (!imported.ok) {
    throw new FixFailedError(`${W}: after the fixes, “${s.name}” still cannot be imported: ${[...problems.filter((p) => !p.fixed).map((p) => p.text), ...imported.errors].join(" ")} Nothing was written.`, { reasons: imported.errors, notes: notesOf(result.notes), stepsApplied: steps, problemsFound: problems });
  }
  // The output file: the table as `Dataset.load` reads it again.
  let written: string | null = null;
  if (outputFile !== null) {
    const [target] = await outputPaths(outputFile, null, { inputs: s.path ? [s.path] : [], ...(s.fileName ? { stem: s.fileName } : {}) });
    await writeAtomic(target!, tableToCsv(result.table));
    written = target!;
  }
  // The numbers of the versions: the next version, or version 1 when the data needed fixing.
  const version = s.needsFixing ? 1 : Math.max(...s.history.map((h) => h.version)) + 1;
  let ds = imported.commit.dataset;
  if (ds.version !== version) ds = await createDataset({ id: s.ds.id, columns: ds.columns, rowCount: ds.rowIds.length, rowIds: ds.rowIds, version });
  const next: DatasetState = {
    ...s,
    ds,
    roles: reconcileRoles(s.roles, ds),
    needsFixing: null,
    // What to check now, in the fixed data: the warnings of the file as it was are settled.
    scan: { ...(s.scan ?? {}), warnings: imported.commit.warnings },
    scanResult: null,
    resolved: null,
    // Steps that ran before cannot be done again on new data once the cells were repaired after them.
    prep: s.prep?.kind === "fitted" ? { kind: "unknown", reason: `fixData repaired the data after other steps (${changedBy(s.prep.fitted).join(", ")})`, learned: { ops: changedBy(s.prep.fitted), run: s.prep.key } } : s.prep,
    repair: repairOf(steps, s.repair),
    history: [...s.history, { version: ds.version, fingerprint: ds.fingerprint, madeBy: scriptName }],
  };
  let out: Dataset;
  if (o.into === "same" && data instanceof Dataset) {
    setState(input, next);
    out = input;
  } else out = handleOf({ ...next, ownReading: false, parent: data instanceof Dataset ? input : null });
  const fixScript = fixScriptFile(scriptName, s.name, steps);
  return {
    ok: true,
    problemsFound: problems,
    stepsApplied: steps,
    notes: notesOf(result.notes),
    outputFile: written,
    dataset: out,
    fixScript,
    async saveFixScript(file: string): Promise<string> {
      const [target] = await outputPaths(file, null, { defaultExt: ".json", inputs: s.path ? [s.path] : [] });
      await writeAtomic(target!, JSON.stringify(fixScript, null, 2));
      return target!;
    },
  };
}
