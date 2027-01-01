/**
 * DataScript and Data.run: the preprocessing scripts.
 * - A script is the engine's Pipeline, its output (`output`: full dataset or a split)
 *   and the names of the columns it uses. It is bound to the datasets it runs on by column name,
 *   step by step (`rebindColumns` on what each step receives), so a script made on one file runs on
 *   another with the same columns.
 * - In a run, the split of the output goes where the learning steps need it
 *   (`placeSplit`); then the checks (`validateMulti`, the row order), several inputs compiled
 *   (`prepareScriptRun`), then the "pipeline.run" job on a worker thread. The output is
 *   the next version of the input; split parts and the datasets of the steps marked with `keepOutput`
 *   are datasets too. Each carries its preprocessing chain (`prepAfterRun`).
 */
import { checkRoom } from "../runtime/memory";
import { unpackRun, type PackedRun } from "../../../src/workers/dataset-pack";
import { columnsAfter } from "../../../src/pipeline/conform";
import type { EngineExports } from "../../../src/engine/types";
import { withArenaScope } from "../../../src/engine/memory";
import { checkSignal, throwIfAborted } from "../internal/abort";
import { readSpinomlFile, readSpinomlValue } from "../internal/files";
import path from "node:path";
import { outputBlock, outputFromFile, rebindColumns, scriptFileFromParts, type ScriptFile, type ScriptOutputBlock } from "../../../src/workflow/script-file";
import { outputProblems, placeSplit, type OutputConfig, type OutputMode, type Placement } from "../../../src/workflow/script-output";
import { ORDER_OPS, partitionLabel, prepareScriptRun, stepOutputsOf, subsetRows, type ScriptSlot } from "../../../src/workflow/script-run";
import { createDataset } from "../../../src/dataset/canonical";
import { datasetToCsv, DEFAULT_CSV_EXPORT } from "../../../src/dataset/csv-export";
import type { CanonicalDataset } from "../../../src/dataset/types";
import { checkMessages } from "../../../src/pipeline/checks";
import type { RunResult } from "../../../src/pipeline/executor";
import { prepAfterRun, type VersionPrep } from "../../../src/pipeline/lineage";
import { contextAt, LETTERS, validateMulti, type InputTable } from "../../../src/pipeline/multi";
import { getOperation, hasOperation, listOperations } from "../../../src/pipeline/registry";
import { schemaOf } from "../../../src/pipeline/schema";
import { makeStep, newScript, parseScript } from "../../../src/pipeline/serialize";
import type { Pipeline, PipelineStep } from "../../../src/pipeline/spec";
import "../../../src/pipeline/ops";
import { MemoryLimitError, CancelledError, DatasetNeedsFixingError, FileError, OptionError, OutputCollisionError, ScriptFormatError, ScriptInputError, ScriptValidationError, SplitError, UnsupportedFormatError, isCancellation } from "../internal/errors";
import { shownAs } from "../internal/shown";
import { closest, unknownNames, validateOptions } from "../internal/options";
import { engineNow, loadEngine } from "../runtime/engine";
import { outputPaths, writeAllAtomic, writeAtomic } from "../runtime/fs";
import { workerPool } from "../runtime/spinoml";
import { Dataset, handleOf, requireImported, stateOf, type DatasetState } from "./dataset";
import { selectorOf, selectorView, type ColumnSelectorInput } from "./selector";

/** The parts of a split run. */
export interface SplitDatasets {
  train: Dataset;
  validation?: Dataset;
  test?: Dataset;
  /** Datasets of the steps marked `keepOutput` (split like the final one, unless `output.intermediate` is "full"). */
  stepOutputs?: StepOutput[];
}

export interface StepOutput {
  /** Index of the step in the script as it ran (the split of the output counts). */
  stepIndex: number;
  opId: string;
  dataset: Dataset | Omit<SplitDatasets, "stepOutputs">;
}

export interface ScriptOutput {
  mode: OutputMode;
  /** Percent of the rows in each part (default per mode: 80/20, or 70/15/15). */
  percentages?: number[];
  /** Stratify the split by this column (null: by the target; false: no stratification). */
  stratifyBy?: string | null | false;
  seed?: string | number;
  /** The steps' datasets (`keepOutput`): split like the final dataset ("same", default) or whole ("full"). */
  intermediate?: "same" | "full";
}

export interface StepView {
  index: number;
  opId: string;
  label: string;
  columns: Record<string, unknown>;
  params: Record<string, unknown>;
  fitOn: "train" | "all";
  enabled: boolean;
  keepOutput: boolean;
  inputs: string[];
  note: string | null;
}

export interface ValidationReport {
  ok: boolean;
  steps: Array<{ index: number; opId: string; errors: string[]; warnings: string[] }>;
  /** Several inputs: what blocks the run (datasets not combined, unknown letters). */
  inputErrors: string[];
  /** Column names the script uses that the data does not have. */
  unmatchedColumns: string[];
  /** The problems of the output (percentages, split placement). */
  outputErrors: string[];
}

export interface RunOptions {
  /** Run up to this step (0-based, inclusive). */
  untilStep?: number;
  /** Order-dependent steps (lag, rolling…) use the rows in file order (default true). false refuses them. */
  confirmRowOrder?: boolean;
  /** Stops the run, which then throws CancelledError. */
  signal?: AbortSignal;
}

interface ScriptState {
  pipeline: Pipeline;
  output: ScriptOutputBlock;
  /** Column id (or name) → name: how the steps' columns are found in the data. */
  names: Record<string, string>;
}

const FULL: ScriptOutputBlock = { mode: "full", percentages: [100], stratifyBy: false, seed: "0" };
const DEFAULT_PERCENT: Record<OutputMode, number[]> = { full: [100], train_test: [80, 20], train_val: [80, 20], train_val_test: [70, 15, 15] };
const MODES: readonly OutputMode[] = ["full", "train_test", "train_val", "train_val_test"];

function scriptError(err: unknown, where: string): Error {
  const m = (err as Error)?.message ?? String(err);
  if (m.startsWith("unsupported script version")) return new UnsupportedFormatError(`${where}: ${m}`, {});
  return new ScriptFormatError(`${where}: ${m}`, {});
}

export class DataScript {
  #s: ScriptState;

  /** An empty script. */
  constructor(name = "Script") {
    if (typeof name !== "string" || !name) throw new OptionError("DataScript: the name is a non-empty text.", {});
    this.#s = { pipeline: newScript(name), output: { ...FULL }, names: {} };
  }

  /** A script file. */
  static async load(file: string): Promise<DataScript> {
    if (typeof file !== "string" || !file) throw new FileError("DataScript.load: give the path of a script file.", { path: String(file) });
    const { text } = await readSpinomlFile(file, ["spinoml-script"], "DataScript.load");
    return DataScript.#read(text, `DataScript.load(${path.basename(file)})`);
  }

  /** A script from memory: its JSON object (`toJSON`), the JSON text, or the file's bytes. */
  static async fromJSON(value: unknown): Promise<DataScript> {
    const { text } = await readSpinomlValue(value, ["spinoml-script"], "DataScript.fromJSON");
    return DataScript.#read(text, "DataScript.fromJSON");
  }

  static #read(text: string, where: string): DataScript {
    let obj: unknown;
    try {
      obj = JSON.parse(text);
    } catch {
      throw new ScriptFormatError(`${where}: this is not JSON: it is not a SpinoML script.`, {});
    }
    if (!obj || typeof obj !== "object" || Array.isArray(obj)) throw new ScriptFormatError(`${where}: a script is a JSON object.`, {});
    let parsed: Pipeline;
    try {
      parsed = parseScript(text);
    } catch (err) {
      throw scriptError(err, where);
    }
    const raw = obj as ScriptFile;
    const d = new DataScript(parsed.name || "Script");
    // The output's split is not a step of the script.
    const pipeline: Pipeline = { format: parsed.format, formatVersion: parsed.formatVersion, id: parsed.id, name: parsed.name, steps: parsed.steps.filter((st) => st.id !== "output_split") };
    const names = { ...(raw.columnNames ?? {}) };
    // The output: kept with the column NAME it stratifies by.
    const cfg = outputFromFile(raw, (n) => n);
    d.#s = { pipeline, output: outputBlock(cfg, (id) => id), names };
    return d;
  }

  get name(): string {
    return this.#s.pipeline.name;
  }

  /** Add a step: `opId` and its options (columns, fitOn, keepOutput, inputs, note, and the operation's parameters). */
  add(opId: string, options: { columns?: ColumnSelectorInput | "union" | "intersection"; inputs?: string[]; fitOn?: "train" | "all"; keepOutput?: boolean; note?: string; enabled?: boolean; [param: string]: unknown } = {}): DataScript {
    this.#s.pipeline.steps.push(buildStep(opId, options, null, this.#s.names, "DataScript.add"));
    return this;
  }

  get steps(): ReadonlyArray<StepView> {
    const s = this.#s;
    const nameOf = (id: string) => s.names[id] ?? id;
    return s.pipeline.steps.map((st, i) => {
      const op = hasOperation(st.opId) ? getOperation(st.opId) : null;
      const params = { ...st.params };
      if (op) for (const spec of op.params) {
        const v = params[spec.name];
        if (spec.type === "column" && typeof v === "string") params[spec.name] = nameOf(v);
        if (spec.type === "columns" && Array.isArray(v)) params[spec.name] = v.map((x) => (typeof x === "string" ? nameOf(x) : x));
      }
      return { index: i, opId: st.opId, label: op?.label ?? st.opId, columns: selectorView(st.columns, nameOf), params, fitOn: st.fitOn, enabled: st.enabled, keepOutput: st.keepOutput, inputs: [...(st.inputs ?? ["A"])], note: st.note ?? null };
    });
  }

  remove(index: number): DataScript {
    this.#step(index, "remove");
    this.#s.pipeline.steps.splice(index, 1);
    return this;
  }

  move(index: number, by: -1 | 1): DataScript {
    this.#step(index, "move");
    if (by !== -1 && by !== 1) throw new OptionError("DataScript.move: by is -1 (up) or 1 (down).", { by });
    const to = index + by;
    if (to < 0 || to >= this.#s.pipeline.steps.length) throw new OptionError(`DataScript.move: step ${index} cannot move ${by < 0 ? "up" : "down"}.`, { index });
    const steps = this.#s.pipeline.steps;
    [steps[index], steps[to]] = [steps[to]!, steps[index]!];
    return this;
  }

  #step(index: number, where: string): void {
    if (!Number.isInteger(index) || index < 0 || index >= this.#s.pipeline.steps.length) throw new OptionError(`DataScript.${where}: no step ${index} (the script has ${this.#s.pipeline.steps.length}).`, { index });
  }

  /** What the script gives: the whole dataset, or a split. */
  get output(): ScriptOutput {
    const o = this.#s.output;
    return { mode: o.mode, percentages: [...o.percentages], stratifyBy: o.stratifyBy, seed: o.seed, intermediate: o.intermediate ?? "same" };
  }

  set output(v: ScriptOutput) {
    if (!v || typeof v !== "object") throw new OptionError("DataScript.output: { mode, percentages?, stratifyBy?, seed?, intermediate? }.", {});
    const bad = Object.keys(v).filter((k) => !["mode", "percentages", "stratifyBy", "seed", "intermediate"].includes(k));
    if (bad.length) throw new OptionError(`DataScript.output: unknown key${bad.length > 1 ? "s" : ""} ${bad.map((k) => `"${k}"`).join(", ")}.`, {});
    if (!MODES.includes(v.mode)) throw new OptionError(`DataScript.output: "mode" is one of ${MODES.join(", ")}.`, {});
    const percentages = v.percentages ?? DEFAULT_PERCENT[v.mode];
    if (!Array.isArray(percentages) || percentages.length !== DEFAULT_PERCENT[v.mode].length || percentages.some((p) => typeof p !== "number" || !Number.isFinite(p))) throw new SplitError(`DataScript.output: "${v.mode}" has ${DEFAULT_PERCENT[v.mode].length} percentage(s).`, {});
    const problems = outputProblems({ mode: v.mode, parts: percentages, stratify: false, stratifyColumn: null, seed: "0" });
    if (problems.length) throw new SplitError(`DataScript.output: ${problems.join(" ")}`, { problems });
    const strat = v.stratifyBy === undefined ? false : v.stratifyBy;
    if (strat !== null && strat !== false && (typeof strat !== "string" || !strat)) throw new OptionError('DataScript.output: "stratifyBy" is a column name, null (the target) or false.', {});
    const seed = String(v.seed ?? "0");
    if (!/^\d+$/.test(seed)) throw new OptionError('DataScript.output: "seed" is a whole number (0 or more), or a text of digits.', {});
    if (v.intermediate !== undefined && v.intermediate !== "same" && v.intermediate !== "full") throw new OptionError('DataScript.output: "intermediate" is "same" or "full".', {});
    this.#s.output = { mode: v.mode, percentages: [...percentages], stratifyBy: strat, seed, ...(v.intermediate === "full" ? { intermediate: "full" as const } : {}) };
  }

  /** Check the script on these data, without running it. */
  validate(data: Dataset | Dataset[]): ValidationReport {
    return bind(this.#s, Array.isArray(data) ? data : [data], "validate").report;
  }

  /** Run the script; `outputFile` (null: nothing written) is a path, a base name for split parts. */
  run(data: Dataset | Dataset[] | string | string[], outputFile: string | string[] | null = null, options: RunOptions = {}): Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>> {
    return runData(this.#s, data, outputFile, options);
  }

  /** The script file. */
  async save(file: string): Promise<string> {
    const [target] = await outputPaths(file, null, { defaultExt: ".json" });
    await writeAtomic(target!, `${JSON.stringify(this.toJSON(), null, 2)}`);
    return target!;
  }

  /** The script file's JSON object. */
  toJSON(): ScriptFile {
    const s = this.#s;
    const cfg = outputFromFile({ ...s.pipeline, output: s.output }, (n) => n);
    const used = new Set(s.pipeline.steps.flatMap((st) => [...st.columns.explicit, ...columnParams(st)]));
    const names = Object.fromEntries(Object.entries(s.names).filter(([id]) => used.has(id)));
    return scriptFileFromParts(s.pipeline, cfg, names, (id) => id);
  }

  /** @internal */
  static stateOf(d: DataScript): ScriptState {
    return d.#s;
  }
}

shownAs(DataScript, (script) => `DataScript “${script.name}”: ${script.steps.map((step) => step.opId).join(", ") || "no step"}`);

function columnParams(st: PipelineStep): string[] {
  if (!hasOperation(st.opId)) return [];
  return getOperation(st.opId).params.flatMap((spec) => {
    const v = st.params[spec.name];
    if (spec.type === "column" && typeof v === "string") return [v];
    if (spec.type === "columns" && Array.isArray(v)) return v.filter((x): x is string => typeof x === "string");
    return [];
  });
}

/** The usual way to write an option, in the form a script keeps. */
function shorthand(opId: string, name: string, v: unknown): unknown {
  if (opId === "sort_rows" && name === "descending" && typeof v === "boolean") return v ? ["*"] : [];
  if (opId === "recode" && name === "mapping" && v && typeof v === "object" && !Array.isArray(v)) return Object.entries(v).map(([from, to]) => (from.includes("=>") || from.startsWith("[") ? JSON.stringify([from, String(to)]) : `${from}=>${String(to)}`));
  return v;
}

/** One step from the options (column NAMES; `names` gets them so they bind by name). */
export function buildStep(opId: string, options: Record<string, unknown>, columnNames: readonly string[] | null, names: Record<string, string>, where: string): PipelineStep {
  if (typeof opId !== "string" || !hasOperation(opId)) {
    const c = typeof opId === "string" ? closest(opId, listOperations().map((o) => o.id)) : [];
    throw new OptionError(`${where}: unknown operation ${JSON.stringify(opId)}${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}.`, { opId });
  }
  if (!options || typeof options !== "object" || Array.isArray(options)) throw new OptionError(`${where}: options must be an object.`, {});
  const op = getOperation(opId);
  const { columns: asked, inputs, fitOn, keepOutput, note, enabled, ...params } = options;
  // concat_rows chooses no columns: its "columns" is a setting ("union" or "intersection").
  const isSetting = op.columns === null && op.params.some((p) => p.name === "columns");
  const columns = isSetting ? undefined : asked;
  if (isSetting && asked !== undefined) params.columns = asked;
  if (inputs !== undefined && (!Array.isArray(inputs) || !inputs.length || inputs.some((l) => typeof l !== "string" || !LETTERS.includes(l)))) throw new OptionError(`${where}: "inputs" is a list of letters ("A", "B"…).`, { option: "inputs" });
  if (fitOn !== undefined && fitOn !== "train" && fitOn !== "all") throw new OptionError(`${where}: "fitOn" is "train" or "all".`, { option: "fitOn" });
  for (const [k, v] of [["keepOutput", keepOutput], ["enabled", enabled]] as const) if (v !== undefined && typeof v !== "boolean") throw new OptionError(`${where}: "${k}" must be true or false.`, { option: k });
  if (note !== undefined && typeof note !== "string") throw new OptionError(`${where}: "note" is a text.`, { option: "note" });
  if (columns !== undefined && op.columns === null) throw new OptionError(`${where}: ${opId} takes no "columns".`, { option: "columns" });
  const selector = selectorOf(columns, columnNames, `${where} (${opId})`);
  // Column parameters: names (or indexes) → names; dataset parameters are the script's inputs.
  const given: Record<string, unknown> = {};
  for (const [k, value] of Object.entries(params)) {
    const v = shorthand(opId, k, value);
    const spec = op.params.find((p) => p.name === k);
    if (spec && (spec.type === "dataset" || spec.type === "datasets")) throw new OptionError(`${where}: "${k}" is a dataset: in a script it is an input (inputs: ["A", "B"]); a function call takes the Dataset itself.`, { option: k });
    if (spec?.type === "column" && v !== undefined && v !== null) given[k] = selectorOf([v as string | number], columnNames, where).explicit[0];
    else if (spec?.type === "columns" && Array.isArray(v)) given[k] = selectorOf(v, columnNames, where).explicit;
    else given[k] = v;
  }
  const engine = validateOptions(op.params.filter((p) => p.type !== "dataset" && p.type !== "datasets"), given, `${where} (${opId})`, ["columns", "inputs", "fitOn", "keepOutput", "note", "enabled"]);
  const step = makeStep(opId, selector, engine, { ...(fitOn ? { fitOn: fitOn as "train" | "all" } : {}), ...(keepOutput !== undefined ? { keepOutput: keepOutput as boolean } : {}), ...(enabled !== undefined ? { enabled: enabled as boolean } : {}), ...(note ? { note: note as string } : {}) });
  for (const n of [...selector.explicit, ...columnParams(step)]) names[n] = n;
  return inputs ? { ...step, inputs: [...(inputs as string[])] } : step;
}

// ── Binding a script to its data ─────────────────────────────────────────

interface Bound {
  report: ValidationReport;
  placement: Placement;
  cfg: OutputConfig;
  slots: ScriptSlot[];
  inputs: Dataset[];
}

/** The letters a script uses (A, then B, C… as its steps name them). */
export function lettersOf(p: Pipeline): string[] {
  const used = new Set(["A", ...p.steps.flatMap((s) => s.inputs ?? [])]);
  const top = Math.max(...[...used].map((l) => LETTERS.indexOf(l)));
  return LETTERS.slice(0, top + 1);
}

function bind(s: ScriptState, inputs: Dataset[], where: string): Bound {
  if (!inputs.length) throw new ScriptInputError(`${where}: no dataset given.`, {});
  for (const d of inputs) if (!(d instanceof Dataset)) throw new ScriptInputError(`${where}: give Dataset handles or file paths.`, {});
  const states = inputs.map((d) => stateOf(d));
  const nf = states.find((x) => x.needsFixing);
  if (nf) throw new DatasetNeedsFixingError(`“${nf.name}” needs fixing first (fixData): no script runs on it.`, { dataset: nf.name, reasons: nf.needsFixing!.reasons });
  const letters = LETTERS.slice(0, inputs.length);
  const tables: Record<string, InputTable> = Object.fromEntries(states.map((x, i) => [letters[i]!, { schema: schemaOf(x.ds), roles: x.roles }]));
  // Bind step by step on what each step receives, so a step may name a column an earlier step made.
  const unmatched = new Set<string>();
  const bound: Pipeline = { ...s.pipeline, steps: [...s.pipeline.steps] };
  for (let k = 0; k < bound.steps.length; k++) {
    const ctx = contextAt(bound, k, tables);
    const r = rebindColumns({ ...bound, steps: [bound.steps[k]!] }, s.names, ctx.schema.columns.map((c) => ({ id: c.id, name: c.name })), ctx.schema.open);
    bound.steps[k] = r.script.steps[0]!;
    if (bound.steps[k]!.enabled) for (const u of r.unmatched) unmatched.add(u);
  }
  const a = states[0]!;
  const idOf = (name: string) => a.ds.columns.find((c) => c.meta.name === name)?.meta.id;
  const outputErrors: string[] = [];
  if (s.output.stratifyBy && !idOf(s.output.stratifyBy)) outputErrors.push(`The split is stratified by “${s.output.stratifyBy}”, which is not a column of “${a.name}”.`);
  const cfg = outputFromFile({ ...bound, output: s.output }, idOf);
  outputErrors.push(...outputProblems(cfg));
  const target = a.ds.columns.find((c) => a.roles[c.meta.id] === "target")?.meta.id ?? null;
  const placement = placeSplit(bound, cfg, target);
  outputErrors.push(...placement.conflicts.map((c) => c.message));
  const v = validateMulti(placement.pipeline, tables, (l) => states[letters.indexOf(l)]?.name ?? l);
  const userIndex = (k: number) => (placement.splitAt !== null && k > placement.splitAt ? k - 1 : k);
  const report: ValidationReport = {
    ok: v.ok && !unmatched.size && !outputErrors.length,
    steps: v.steps.filter((st) => st.stepId !== "output_split").map((st) => ({ index: userIndex(placement.pipeline.steps.findIndex((x) => x.id === st.stepId)), opId: st.opId, errors: [...st.errors], warnings: [...st.warnings] })),
    inputErrors: [...v.inputErrors],
    unmatchedColumns: [...unmatched],
    outputErrors,
  };
  // Each input under its own id (two files with the same name would otherwise be one dataset to the run).
  const ids = new Set<string>();
  const slots: ScriptSlot[] = states.map((x, i) => {
    let id = x.ds.id;
    for (let k = 2; ids.has(id); k++) id = `${x.ds.id}-${k}`;
    ids.add(id);
    return { letter: letters[i]!, id, name: x.name, needsFixing: false, dataset: x.ds, roles: x.roles };
  });
  return { report, placement, cfg, slots, inputs };
}

/**
 * The script as `ExperimentInput.pipeline` for a training on `d` (Model.train's `script`): one
 * input, the whole dataset as output (the training protocol makes the splits), bound to `d`'s
 * columns by name and checked as a run is.
 */
export function pipelineForTraining(sc: DataScript, d: Dataset, where: string): Pipeline {
  const s = DataScript.stateOf(sc);
  const letters = lettersOf(s.pipeline);
  if (letters.length > 1) throw new OptionError(`${where}: "script" uses ${letters.length} datasets (${letters.join(", ")}); a training script uses one (run Data.run first, then train on its output).`, { option: "script" });
  if (s.output.mode !== "full") throw new OptionError(`${where}: "script" gives a split (${s.output.mode}); a training script keeps the whole dataset (its output mode is "full"), since the training protocol makes the splits.`, { option: "script" });
  const b = bind(s, [d], where);
  refuse(b, where);
  return b.placement.pipeline;
}

function refuse(b: Bound, where: string): void {
  const r = b.report;
  if (r.ok) return;
  if (r.inputErrors.length) throw new ScriptInputError(`${where}: ${r.inputErrors.join(" ")}`, { inputErrors: r.inputErrors });
  if (r.outputErrors.length) throw new SplitError(`${where}: ${r.outputErrors.join(" ")}`, { outputErrors: r.outputErrors });
  const steps = r.steps.filter((s) => s.errors.length).map((s) => `step ${s.index + 1} (${s.opId}): ${s.errors.join(" ")}`);
  const names = b.inputs.flatMap((d) => d.columns.map((c) => c.name));
  const near = (c: string) => {
    const close = closest(c, names);
    return close.length ? ` (did you mean ${close.map((x) => `“${x}”`).join(" or ")}?)` : "";
  };
  const cols = r.unmatchedColumns.length ? `The data has no column${r.unmatchedColumns.length > 1 ? "s" : ""} ${r.unmatchedColumns.map((c) => `“${c}”${near(c)}`).join(", ")}. ` : "";
  throw new ScriptValidationError(`${where}: ${cols}${steps.join(" ")}`.trim(), { steps: r.steps.filter((s) => s.errors.length), unmatchedColumns: r.unmatchedColumns });
}

// ── Running ───────────────────────────────────────────────────────────────

async function asDatasets(data: unknown, where: string): Promise<Dataset[] | Dataset> {
  const one = async (x: unknown): Promise<Dataset> => {
    if (x instanceof Dataset) return x;
    if (typeof x === "string" && x) return Dataset.load(x);
    throw new ScriptInputError(`${where}: the data is a Dataset, a file path, or a list of them.`, {});
  };
  if (Array.isArray(data)) {
    if (!data.length) throw new ScriptInputError(`${where}: the list of datasets is empty.`, {});
    const out: Dataset[] = [];
    for (const x of data) out.push(await one(x));
    return out;
  }
  return one(data);
}

const prepOf = (s: DatasetState): VersionPrep | undefined => s.prep;

/** A derived dataset's handle. */
export function derived(parent: DatasetState, parentHandle: Dataset | null, ds: CanonicalDataset, name: string, madeBy: string, roles: DatasetState["roles"], prep: VersionPrep | undefined, explorationFit: boolean, history?: DatasetState["history"], notes: string[] = []): Dataset {
  return handleOf({
    ...parent,
    runWarnings: [...new Set([...(parent.runWarnings ?? []), ...notes])],
    ds,
    roles: Object.fromEntries(Object.entries(roles).filter(([k]) => ds.columns.some((c) => c.meta.id === k))),
    name,
    needsFixing: null,
    scanResult: null,
    resolved: null,
    scan: parent.scan,
    history: history ?? [{ version: ds.version, fingerprint: ds.fingerprint, madeBy: madeBy }],
    parent: parentHandle,
    prep,
    explorationFit,
    loadedAt: new Date().toISOString(),
  });
}

function stemOf(s: DatasetState): string {
  return s.name.replace(/\.[^.]+$/, "");
}

/** The checks and the run itself, on a worker thread. */
async function runBound(s: ScriptState, b: Bound, opts: RunOptions, where: string) {
  refuse(b, where);
  if (opts.confirmRowOrder === false) {
    const order = b.placement.pipeline.steps.filter((st) => st.enabled && ORDER_OPS.has(st.opId)).map((st) => st.opId);
    if (order.length) throw new ScriptValidationError(`${where}: ${[...new Set(order)].join(", ")} depend${order.length === 1 ? "s" : ""} on the order of the rows, and confirmRowOrder is false. Sort the rows first, or confirm their order.`, { orderOps: order });
  }
  let untilStep: number | undefined;
  if (opts.untilStep !== undefined) {
    const n = s.pipeline.steps.length;
    if (!Number.isInteger(opts.untilStep) || opts.untilStep < 0 || opts.untilStep >= n) throw new OptionError(`${where}: "untilStep" is a step index (0 to ${n - 1}).`, { option: "untilStep" });
    const at = b.placement.splitAt;
    untilStep = at !== null && opts.untilStep >= at ? opts.untilStep + 1 : opts.untilStep;
  }
  const multi = b.slots.length > 1;
  if (multi) await loadEngine();
  const prepare = (ex: EngineExports | null) => prepareScriptRun(ex, { slots: b.slots, pipeline: b.placement.pipeline, others: {}, ...(untilStep !== undefined ? { untilStep } : {}) });
  const prepared = multi ? await withArenaScope(engineNow(), async () => prepare(engineNow())) : await prepare(null);
  let result: RunResult;
  try {
    const { payload } = prepared;
    result = unpackRun(await workerPool().submit<PackedRun>("pipeline.run", payload, opts.signal ? { signal: opts.signal } : {}).promise, [payload.input, ...Object.values(payload.others)]);
  } catch (err) {
    if (err instanceof CancelledError || err instanceof MemoryLimitError || isCancellation(err)) throw err;
    throw new ScriptValidationError(`${where}: ${(err as Error).message}`, {});
  }
  return { prepared, result, untilStep };
}

/** One run of a bound script: the datasets, and the files to write. */
async function execute(s: ScriptState, b: Bound, opts: RunOptions, where: string): Promise<{ result: Dataset | SplitDatasets; files: Array<{ part: string | null; ds: CanonicalDataset }> }> {
  const { prepared, result, untilStep } = await runBound(s, b, opts, where);
  const multi = b.slots.length > 1;
  const ran = prepared.pipeline;
  const inputHandle = b.inputs[b.slots.indexOf(prepared.survivor)]!;
  const input = stateOf(inputHandle);
  const others = b.inputs.filter((d) => d !== inputHandle).map(stateOf);
  const { roles } = result;
  const written = b.placement.pipeline.steps;
  /** The lineage after the first `n` steps of the script (of which `fitted` ran on this table). */
  const prepAt = (n: number, fitted = result.fitted.steps.length, ds = result.output) => prepAfterRun(prepOf(input), { fitted: { ...result.fitted, steps: result.fitted.steps.slice(0, fitted), outputColumns: columnsAfter(ds, [...result.fitted.inputSchema, ...(result.table?.inputSchema ?? [])]) }, ...(result.table && result.table.after <= fitted ? { table: result.table } : {}) }, { others: others.map(prepOf), ran: written.slice(0, n).filter((st) => st.enabled).map((st) => st.opId), run: result.output.fingerprint });
  const prep = prepAt(untilStep === undefined ? written.length : untilStep + 1);
  const exploration = !!result.record.explorationFit || [input, ...others].some((x) => x.explorationFit);
  // What the steps say, and what a split must not have: the same rows in two parts, features made from the target.
  const notes = [...result.record.steps.flatMap((st) => st.warnings.map((w) => `${st.opId}: ${w}`)), ...checkMessages(result.record.checks.filter((c) => c.id.startsWith("contamination") || c.id === "leak_lineage"))];
  // The output: the next version of the input.
  const top = Math.max(...input.history.map((h) => h.version));
  let out = result.output;
  if (out.id !== input.ds.id || out.version !== top + 1) out = await createDataset({ id: input.ds.id, columns: out.columns, rowCount: out.rowIds.length, rowIds: out.rowIds, version: top + 1, parentFingerprint: input.ds.fingerprint, ...(out.rowProvenance ? { rowProvenance: out.rowProvenance } : {}) });
  const madeBy = `script “${s.pipeline.name}”`;
  const files: Array<{ part: string | null; ds: CanonicalDataset }> = [];
  const p = result.partitions;
  const labels = p ? p.names.map((nm) => partitionLabel(nm, b.cfg)) : [];
  let main: Dataset | SplitDatasets;
  if (p && labels.length) {
    checkRoom(input.name, "split", result.output.rowIds.length * result.output.columns.length);
    const parts: Record<string, Dataset> = {};
    for (let k = 0; k < p.names.length; k++) {
      const label = labels[k]!;
      // The parts are rows of the run's output itself (not of the saved version).
      const ds = await subsetRows(result.output, p.rowIds[p.names[k]!] ?? [], `${input.ds.id}-${label}`);
      parts[label] = derived(input, inputHandle, ds, `${input.name} — ${label}`, madeBy, roles, prep, exploration, undefined, notes);
      files.push({ part: label, ds });
    }
    main = parts as unknown as SplitDatasets;
  } else {
    main = derived(input, inputHandle, out, input.name, madeBy, roles, prep, exploration, [...input.history, { version: out.version, fingerprint: out.fingerprint, madeBy: madeBy }], notes);
    files.push({ part: null, ds: out });
  }
  // Datasets of the steps marked with `keepOutput` (the names of their files: step<k>_<op>[_<part>]).
  const splitSteps = !!p && labels.length > 0 && (b.cfg.intermediate ?? "same") === "same";
  const stepOutputs: StepOutput[] = [];
  for (const so of stepOutputsOf(ran, result)) {
    const k = so.index + 1;
    const stepPrep = prepAt(written.findIndex((st) => st.id === ran.steps[so.index]!.id) + 1, ran.steps.slice(0, k).filter((st) => st.enabled && getOperation(st.opId).kind !== "split").length, so.dataset);
    if (splitSteps) {
      const parts: Record<string, Dataset> = {};
      for (let j = 0; j < p!.names.length; j++) {
        const label = labels[j]!;
        const ds = await subsetRows(so.dataset, p!.rowIds[p!.names[j]!] ?? [], `${input.ds.id}-step${k}-${label}`);
        parts[label] = derived(input, inputHandle, ds, `${input.name} — step ${k} ${so.opId} — ${label}`, madeBy, roles, stepPrep, exploration);
        files.push({ part: `step${k}_${so.opId}_${label}`, ds });
      }
      stepOutputs.push({ stepIndex: so.index, opId: so.opId, dataset: parts as unknown as Omit<SplitDatasets, "stepOutputs"> });
    } else {
      const ds = await createDataset({ id: `${input.ds.id}-step${k}`, columns: so.dataset.columns, rowCount: so.dataset.rowIds.length, rowIds: so.dataset.rowIds, parentFingerprint: input.ds.fingerprint });
      stepOutputs.push({ stepIndex: so.index, opId: so.opId, dataset: derived(input, inputHandle, ds, `${input.name} — step ${k} ${so.opId}`, madeBy, roles, stepPrep, exploration) });
      files.push({ part: `step${k}_${so.opId}`, ds });
    }
  }
  if (stepOutputs.length) {
    if (main instanceof Dataset) Object.defineProperty(main, "stepOutputs", { value: stepOutputs, enumerable: false, writable: false });
    else main.stepOutputs = stepOutputs;
  }
  return { result: main, files };
}

/** Write a run's files: `<base>` (full), `<stem>_<part><ext>` (parts, step outputs), all or none. */
async function writeRun(base: string, files: Array<{ part: string | null; ds: CanonicalDataset }>, inputs: Dataset[], stem: string | undefined): Promise<void> {
  const inputsPaths = inputs.map((d) => stateOf(d).path).filter((x): x is string => !!x);
  const mainFile = files.find((f) => f.part === null);
  const named = files.filter((f) => f.part !== null);
  const opts = { inputs: inputsPaths, ...(stem ? { stem } : {}) };
  const paths = [...(mainFile ? await outputPaths(base, null, opts) : []), ...(named.length ? await outputPaths(base, named.map((f) => f.part!), opts) : [])];
  const ordered = [...(mainFile ? [mainFile] : []), ...named];
  if (new Set(paths).size !== paths.length) throw new OptionError(`Two outputs would be the same file under ${base}.`, {});
  await writeAllAtomic(ordered.map((f, i) => ({ path: paths[i]!, data: datasetToCsv(f.ds, DEFAULT_CSV_EXPORT) })));
}

const RUN_KEYS: readonly string[] = ["untilStep", "confirmRowOrder", "signal"];

async function runData(s: ScriptState, data: unknown, outputFile: unknown, options: RunOptions): Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>> {
  const where = "Data.run";
  if (!options || typeof options !== "object") throw new OptionError(`${where}: options must be an object.`, {});
  const bad = Object.keys(options).filter((k) => !RUN_KEYS.includes(k));
  if (bad.length) throw new OptionError(`${where}: unknown option${bad.length > 1 ? "s" : ""} ${unknownNames(bad, RUN_KEYS)} (options: ${RUN_KEYS.join(", ")}).`, {});
  if (options.confirmRowOrder !== undefined && typeof options.confirmRowOrder !== "boolean") throw new OptionError(`${where}: "confirmRowOrder" must be true or false.`, {});
  throwIfAborted(checkSignal(options.signal, where));
  if (outputFile !== null && outputFile !== undefined && typeof outputFile !== "string" && !(Array.isArray(outputFile) && outputFile.every((x) => typeof x === "string"))) throw new FileError(`${where}: outputFile is a path, a list of paths, or null.`, { path: String(outputFile) });
  const datasets = await asDatasets(data, where);
  const letters = lettersOf(s.pipeline);
  const list = Array.isArray(datasets) ? datasets : [datasets];
  for (const d of list) requireImported(d, "a script run");
  // Several inputs (A, B…): one run.
  if (letters.length > 1) {
    if (!Array.isArray(datasets) || datasets.length !== letters.length) throw new ScriptInputError(`${where}: the script uses ${letters.length} datasets (${letters.join(", ")}): give a list of ${letters.length} datasets, in that order.`, { letters });
    if (Array.isArray(outputFile)) throw new ScriptInputError(`${where}: a script that combines datasets makes one output: outputFile is one path.`, {});
    const b = bind(s, datasets, where);
    const { result, files } = await execute(s, b, options, where);
    if (typeof outputFile === "string") await writeRun(outputFile, files, datasets, undefined);
    return result;
  }
  // One input: one run; a list: the script runs on each dataset, one after the other.
  if (!Array.isArray(datasets)) {
    if (Array.isArray(outputFile)) throw new ScriptInputError(`${where}: one dataset: outputFile is one path (or null).`, {});
    const b = bind(s, [datasets], where);
    const { result, files } = await execute(s, b, options, where);
    if (typeof outputFile === "string") await writeRun(outputFile, files, [datasets], undefined);
    return result;
  }
  let targets: Array<string | null>;
  if (outputFile === null || outputFile === undefined) targets = datasets.map(() => null);
  else if (Array.isArray(outputFile)) {
    if (outputFile.length !== datasets.length) throw new ScriptInputError(`${where}: ${datasets.length} datasets but ${outputFile.length} output files.`, {});
    targets = outputFile;
  } else {
    const st = await import("node:fs/promises").then((fs) => fs.stat(outputFile).then((x) => x.isDirectory(), () => false));
    if (!/[\\/]$/.test(outputFile) && !st) throw new ScriptInputError(`${where}: the script runs on each of the ${datasets.length} datasets: outputFile is a folder (ending with "/"), a list of paths, or null.`, {});
    targets = datasets.map(() => outputFile);
  }
  // Two inputs with the same name (jan/sales.csv, feb/sales.csv) would write the same file: nothing runs.
  const nameOf = (d: Dataset) => stateOf(d).fileName ?? `${stemOf(stateOf(d))}.csv`;
  const wanted = targets.map((t, i) => (t ? path.resolve(typeof outputFile === "string" || /[\\/]$/.test(t) ? path.join(t, nameOf(datasets[i]!)) : t) : null));
  const sameFile = (x: string) => (process.platform === "win32" || process.platform === "darwin" ? x.toLowerCase() : x);
  wanted.forEach((w, i) => {
    const first = w ? wanted.findIndex((x) => x && sameFile(x) === sameFile(w)) : i;
    if (first !== i) throw new OutputCollisionError(`${where}: datasets ${first} and ${i} would both be written to ${w}. Give one output file for each: [${datasets.map((_, k) => `"out${k + 1}.csv"`).join(", ")}].`, { paths: [w] });
  });
  const results: Array<Dataset | SplitDatasets> = [];
  const pending: Array<() => Promise<void>> = [];
  for (let i = 0; i < datasets.length; i++) {
    const d = datasets[i]!;
    const b = bind(s, [d], `${where} (dataset ${i}: ${stateOf(d).name})`);
    const { result, files } = await execute(s, b, options, where);
    results.push(result);
    const t = targets[i];
    if (t) pending.push(() => writeRun(t, files, datasets, nameOf(d)));
  }
  // A folder named with a trailing "/" is made when missing (after every run succeeded, before any write).
  if (typeof outputFile === "string" && /[\\/]$/.test(outputFile) && pending.length) await import("node:fs/promises").then((fs) => fs.mkdir(outputFile, { recursive: true }));
  for (const w of pending) await w();
  return results;
}

/** `Data.run(script, data, outputFile = null)`: the script (a DataScript, a file path or its object) on the data. */
export const Data = {
  async run(script: DataScript | string | object, data: Dataset | string | Array<Dataset | string>, outputFile: string | string[] | null = null): Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>> {
    if (arguments.length > 3) throw new OptionError("Data.run takes three arguments: (script, data, outputFile). Use DataScript.run for run options.", {});
    const sc = script instanceof DataScript ? script : typeof script === "string" ? await DataScript.load(script) : await DataScript.fromJSON(script);
    return runData(DataScript.stateOf(sc), data, outputFile, {});
  },
};

