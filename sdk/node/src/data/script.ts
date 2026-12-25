/**
 * DataScript and Data.run (SDK Implementation §8, §18.4, Step 7): No-Code's Preprocessing scripts.
 * - A script is the engine's Pipeline, its download section (`output`: full dataset or a split)
 *   and the names of the columns it uses. It is bound to the datasets it runs on by column name,
 *   step by step (`rebindColumns` on what each step receives), so a script made on one file runs on
 *   another with the same columns, as No-Code binds a script file it opens.
 * - A run is No-Code's: the download section's split placed where the learning steps need it
 *   (`placeSplit`), the checks (`validateMulti`, the row order), several inputs compiled
 *   (`prepareScriptRun`), then the website's "pipeline.run" job on a worker thread. The output is
 *   the next version of the input; split parts and the datasets of steps marked "download after"
 *   are datasets too. Each carries its preprocessing chain (`prepAfterRun`), as in No-Code.
 */
import { readSpinomlFile } from "../internal/files";
import path from "node:path";
import { outputBlock, outputFromFile, rebindColumns, scriptFileFromParts, type ScriptFile, type ScriptOutputBlock } from "../../../../src/app-core/script-file";
import { outputProblems, partNames, placeSplit, type OutputConfig, type OutputMode, type Placement } from "../../../../src/app-core/script-output";
import { ORDER_OPS, partitionLabel, prepareScriptRun, stepOutputsOf, subsetRows, type ScriptSlot } from "../../../../src/app-core/script-run";
import { createDataset } from "../../../../src/dataset/canonical";
import { datasetToCsv, DEFAULT_CSV_EXPORT } from "../../../../src/dataset/csv-export";
import type { CanonicalDataset } from "../../../../src/dataset/types";
import type { RunResult } from "../../../../src/pipeline/executor";
import { prepAfterRun, type VersionPrep } from "../../../../src/pipeline/lineage";
import { contextAt, LETTERS, validateMulti, type InputTable } from "../../../../src/pipeline/multi";
import { getOperation, hasOperation, listOperations } from "../../../../src/pipeline/registry";
import { schemaOf } from "../../../../src/pipeline/schema";
import { makeStep, newScript, parseScript } from "../../../../src/pipeline/serialize";
import type { Pipeline, PipelineStep } from "../../../../src/pipeline/spec";
import "../../../../src/pipeline/ops";
import { CancelledError, DatasetNeedsFixingError, FileError, OptionError, ScriptFormatError, ScriptInputError, ScriptValidationError, SplitError, UnsupportedFormatError, isCancellation } from "../internal/errors";
import { operationNames, toSdkKeys } from "../internal/names";
import { closest, validateOptions } from "../internal/options";
import { engineNow, loadEngine } from "../runtime/engine";
import { outputPaths, readBytes, writeAllAtomic, writeAtomic } from "../runtime/fs";
import { workerPool } from "../runtime/spinoml";
import { Dataset, handleOf, requireImported, stateOf, type DatasetState } from "./dataset";
import { selectorOf, selectorView, type ColumnSelectorInput } from "./selector";

/** The parts of a split run (No-Code's part names). */
export interface SplitDatasets {
  train: Dataset;
  validation?: Dataset;
  test?: Dataset;
  /** Datasets of the steps marked `download_after` (split like the final one, unless `output.intermediate` is "full"). */
  step_outputs?: StepOutput[];
}

export interface StepOutput {
  /** Index of the step in the script as it ran (the download section's split counts). */
  step_index: number;
  op_id: string;
  dataset: Dataset | Omit<SplitDatasets, "step_outputs">;
}

export interface ScriptOutput {
  mode: OutputMode;
  /** Percent of the rows in each part (default per mode: 80/20, or 70/15/15). */
  percentages?: number[];
  /** Stratify the split by this column (null: by the target; false: no stratification). */
  stratify_by?: string | null | false;
  seed?: string;
  /** The steps' datasets (`download_after`): split like the final dataset ("same", default) or whole ("full"). */
  intermediate?: "same" | "full";
}

export interface StepView {
  index: number;
  op_id: string;
  label: string;
  columns: Record<string, unknown>;
  params: Record<string, unknown>;
  fit_on: "train" | "all";
  enabled: boolean;
  download_after: boolean;
  inputs: string[];
  note: string | null;
}

export interface ValidationReport {
  ok: boolean;
  steps: Array<{ index: number; op_id: string; errors: string[]; warnings: string[] }>;
  /** Several inputs: what blocks the run (datasets not combined, unknown letters). */
  input_errors: string[];
  /** Column names the script uses that the data does not have. */
  unmatched_columns: string[];
  /** The download section's problems (percentages, split placement). */
  output_errors: string[];
}

export interface RunOptions {
  /** Run up to this step (0-based, inclusive). */
  until_step?: number;
  /** Order-dependent steps (lag, rolling…) use the rows in file order (default true). false refuses them, as No-Code before "The rows are in the right order" is ticked. */
  confirm_row_order?: boolean;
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
  if (/Unsupported script schema/.test(m)) return new UnsupportedFormatError(`${where}: ${m} This SDK reads scripts of schema 2.x (and the legacy 1.0 pipelines).`, {});
  return new ScriptFormatError(`${where}: ${m}`, {});
}

export class DataScript {
  #s: ScriptState;

  /** An empty script. */
  constructor(name = "Script") {
    if (typeof name !== "string" || !name) throw new OptionError("DataScript: the name is a non-empty text.", {});
    this.#s = { pipeline: newScript(name), output: { ...FULL }, names: {} };
  }

  /** A script file (No-Code's Download Script, a saved script, or a legacy 1.0 pipeline). */
  static async load(file: string): Promise<DataScript> {
    if (typeof file !== "string" || !file) throw new FileError("DataScript.load: give the path of a script file.", { path: String(file) });
    const { text } = await readSpinomlFile(file, ["spinoml-script"], "DataScript.load");
    let raw: unknown;
    try {
      raw = JSON.parse(text);
    } catch {
      throw new ScriptFormatError(`DataScript.load: ${path.basename(file)} is not JSON: it is not a SpinoML script.`, { path: file });
    }
    return DataScript.fromObject(raw, `DataScript.load(${path.basename(file)})`);
  }

  /** A script from its JSON object. */
  static fromObject(obj: unknown, where = "DataScript.fromObject"): DataScript {
    if (!obj || typeof obj !== "object" || Array.isArray(obj)) throw new ScriptFormatError(`${where}: a script is a JSON object.`, {});
    let parsed: Pipeline;
    try {
      parsed = parseScript(JSON.stringify(obj));
    } catch (err) {
      throw scriptError(err, where);
    }
    const raw = obj as ScriptFile;
    const d = new DataScript(parsed.name || "Script");
    // The download section's split is not a step of the script (No-Code's loadScriptText).
    const pipeline: Pipeline = { kind: parsed.kind, schemaVersion: parsed.schemaVersion, id: parsed.id, name: parsed.name, steps: parsed.steps.filter((st) => st.id !== "output_split") };
    const names = { ...(raw.columnNames ?? {}) };
    // Legacy (1.0) pipelines name their columns ("name:<column>").
    for (const st of pipeline.steps) for (const id of st.columns.explicit) if (!(id in names) && id.startsWith("name:")) names[id] = id.slice(5);
    // The download block: kept with the column NAME it stratifies by.
    const cfg = outputFromFile(raw, (n) => n);
    d.#s = { pipeline, output: outputBlock(cfg, (id) => id), names };
    return d;
  }

  get name(): string {
    return this.#s.pipeline.name;
  }

  /** Add a step: `op_id` and its options (columns, fit_on, download_after, inputs, note, and the operation's parameters in snake_case). */
  add(op_id: string, options: { columns?: ColumnSelectorInput; inputs?: string[]; fit_on?: "train" | "all"; download_after?: boolean; note?: string; enabled?: boolean; [param: string]: unknown } = {}): DataScript {
    this.#s.pipeline.steps.push(buildStep(op_id, options, null, this.#s.names, "DataScript.add"));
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
      return { index: i, op_id: st.opId, label: op?.label ?? st.opId, columns: selectorView(st.columns, nameOf), params: toSdkKeys(params, operationNames(st.opId)), fit_on: st.fitOn, enabled: st.enabled, download_after: st.downloadAfter, inputs: [...(st.inputs ?? ["A"])], note: st.note ?? null };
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

  /** The download section. */
  get output(): ScriptOutput {
    const o = this.#s.output;
    return { mode: o.mode, percentages: [...o.percentages], stratify_by: o.stratifyBy, seed: o.seed, intermediate: o.intermediate ?? "same" };
  }

  set output(v: ScriptOutput) {
    if (!v || typeof v !== "object") throw new OptionError("DataScript.output: { mode, percentages?, stratify_by?, seed?, intermediate? }.", {});
    const bad = Object.keys(v).filter((k) => !["mode", "percentages", "stratify_by", "seed", "intermediate"].includes(k));
    if (bad.length) throw new OptionError(`DataScript.output: unknown key${bad.length > 1 ? "s" : ""} ${bad.map((k) => `"${k}"`).join(", ")}.`, {});
    if (!MODES.includes(v.mode)) throw new OptionError(`DataScript.output: "mode" is one of ${MODES.join(", ")}.`, {});
    const percentages = v.percentages ?? DEFAULT_PERCENT[v.mode];
    if (!Array.isArray(percentages) || percentages.length !== DEFAULT_PERCENT[v.mode].length || percentages.some((p) => typeof p !== "number" || !Number.isFinite(p))) throw new SplitError(`DataScript.output: "${v.mode}" has ${DEFAULT_PERCENT[v.mode].length} percentage(s).`, {});
    const problems = outputProblems({ mode: v.mode, parts: percentages, stratify: false, stratifyColumn: null, seed: "0" });
    if (problems.length) throw new SplitError(`DataScript.output: ${problems.join(" ")}`, { problems });
    const strat = v.stratify_by === undefined ? false : v.stratify_by;
    if (strat !== null && strat !== false && (typeof strat !== "string" || !strat)) throw new OptionError('DataScript.output: "stratify_by" is a column name, null (the target) or false.', {});
    const seed = v.seed ?? "0";
    if (typeof seed !== "string" || !/^\d+$/.test(seed)) throw new OptionError('DataScript.output: "seed" is a text of digits.', {});
    if (v.intermediate !== undefined && v.intermediate !== "same" && v.intermediate !== "full") throw new OptionError('DataScript.output: "intermediate" is "same" or "full".', {});
    this.#s.output = { mode: v.mode, percentages: [...percentages], stratifyBy: strat, seed, ...(v.intermediate === "full" ? { intermediate: "full" as const } : {}) };
  }

  /** Check the script on these data (No-Code's checks), without running it. */
  validate(data: Dataset | Dataset[]): ValidationReport {
    return bind(this.#s, Array.isArray(data) ? data : [data], "validate").report;
  }

  /** Run the script; `output_file` (null: nothing written) is a path, a base name for split parts. */
  run(data: Dataset | Dataset[] | string | string[], output_file: string | string[] | null = null, options: RunOptions = {}): Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>> {
    return runData(this.#s, data, output_file, options);
  }

  /** The script file, as No-Code's Download Script writes it. */
  async save(file: string): Promise<string> {
    const [target] = await outputPaths(file, null, { default_ext: ".json" });
    await writeAtomic(target!, `${JSON.stringify(this.toObject(), null, 2)}`);
    return target!;
  }

  /** The script file's JSON object. */
  toObject(): ScriptFile {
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

function columnParams(st: PipelineStep): string[] {
  if (!hasOperation(st.opId)) return [];
  return getOperation(st.opId).params.flatMap((spec) => {
    const v = st.params[spec.name];
    if (spec.type === "column" && typeof v === "string") return [v];
    if (spec.type === "columns" && Array.isArray(v)) return v.filter((x): x is string => typeof x === "string");
    return [];
  });
}

/** One step from the SDK's options (column NAMES; `names` gets them so they bind by name). */
export function buildStep(op_id: string, options: Record<string, unknown>, columnNames: readonly string[] | null, names: Record<string, string>, where: string): PipelineStep {
  if (typeof op_id !== "string" || !hasOperation(op_id)) {
    const c = typeof op_id === "string" ? closest(op_id, listOperations().map((o) => o.id)) : [];
    throw new OptionError(`${where}: unknown operation ${JSON.stringify(op_id)}${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}.`, { op_id });
  }
  if (!options || typeof options !== "object" || Array.isArray(options)) throw new OptionError(`${where}: options must be an object.`, {});
  const op = getOperation(op_id);
  const { columns, inputs, fit_on, download_after, note, enabled, ...params } = options;
  if (inputs !== undefined && (!Array.isArray(inputs) || !inputs.length || inputs.some((l) => typeof l !== "string" || !LETTERS.includes(l)))) throw new OptionError(`${where}: "inputs" is a list of letters ("A", "B"…).`, { option: "inputs" });
  if (fit_on !== undefined && fit_on !== "train" && fit_on !== "all") throw new OptionError(`${where}: "fit_on" is "train" or "all".`, { option: "fit_on" });
  for (const [k, v] of [["download_after", download_after], ["enabled", enabled]] as const) if (v !== undefined && typeof v !== "boolean") throw new OptionError(`${where}: "${k}" must be true or false.`, { option: k });
  if (note !== undefined && typeof note !== "string") throw new OptionError(`${where}: "note" is a text.`, { option: "note" });
  if (columns !== undefined && op.columns === null) throw new OptionError(`${where}: ${op_id} takes no "columns".`, { option: "columns" });
  const selector = selectorOf(columns, columnNames, `${where} (${op_id})`);
  // Column parameters: names (or indexes) → names; dataset parameters are the script's inputs.
  const map = operationNames(op_id);
  const given: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(params)) {
    const spec = op.params.find((p) => p.name === map.toEngine[k]);
    if (spec && (spec.type === "dataset" || spec.type === "datasets")) throw new OptionError(`${where}: "${k}" is a dataset: in a script it is an input (inputs: ["A", "B"]); a function call takes the Dataset itself.`, { option: k });
    if (spec?.type === "column" && v !== undefined && v !== null) given[k] = selectorOf([v as string | number], columnNames, where).explicit[0];
    else if (spec?.type === "columns" && Array.isArray(v)) given[k] = selectorOf(v, columnNames, where).explicit;
    else given[k] = v;
  }
  const engine = validateOptions(op.params.filter((p) => p.type !== "dataset" && p.type !== "datasets"), given, `${where} (${op_id})`, map);
  const step = makeStep(op_id, selector, engine, { ...(fit_on ? { fitOn: fit_on as "train" | "all" } : {}), ...(download_after !== undefined ? { downloadAfter: download_after as boolean } : {}), ...(enabled !== undefined ? { enabled: enabled as boolean } : {}), ...(note ? { note: note as string } : {}) });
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
    const r = rebindColumns({ ...bound, steps: [bound.steps[k]!] }, s.names, ctx.schema.columns.map((c) => ({ id: c.id, name: c.name })));
    bound.steps[k] = r.script.steps[0]!;
    if (bound.steps[k]!.enabled) for (const u of r.unmatched) unmatched.add(u);
  }
  const a = states[0]!;
  const idOf = (name: string) => a.ds.columns.find((c) => c.meta.name === name)?.meta.id;
  const output_errors: string[] = [];
  if (s.output.stratifyBy && !idOf(s.output.stratifyBy)) output_errors.push(`The split is stratified by “${s.output.stratifyBy}”, which is not a column of “${a.name}”.`);
  const cfg = outputFromFile({ ...bound, output: s.output }, idOf);
  output_errors.push(...outputProblems(cfg));
  const target = a.ds.columns.find((c) => a.roles[c.meta.id] === "target")?.meta.id ?? null;
  const placement = placeSplit(bound, cfg, target);
  output_errors.push(...placement.conflicts.map((c) => c.message));
  const v = validateMulti(placement.pipeline, tables, (l) => states[letters.indexOf(l)]?.name ?? l);
  const userIndex = (k: number) => (placement.splitAt !== null && k > placement.splitAt ? k - 1 : k);
  const report: ValidationReport = {
    ok: v.ok && !unmatched.size && !output_errors.length,
    steps: v.steps.filter((st) => st.stepId !== "output_split").map((st) => ({ index: userIndex(placement.pipeline.steps.findIndex((x) => x.id === st.stepId)), op_id: st.opId, errors: [...st.errors], warnings: [...st.warnings] })),
    input_errors: [...v.inputErrors],
    unmatched_columns: [...unmatched],
    output_errors,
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
  if (s.output.mode !== "full") throw new OptionError(`${where}: "script" downloads a split (${s.output.mode}); a training script keeps the whole dataset (its output mode is "full"), since the training protocol makes the splits.`, { option: "script" });
  const b = bind(s, [d], where);
  refuse(b, where);
  return b.placement.pipeline;
}

function refuse(b: Bound, where: string): void {
  const r = b.report;
  if (r.ok) return;
  if (r.input_errors.length) throw new ScriptInputError(`${where}: ${r.input_errors.join(" ")}`, { input_errors: r.input_errors });
  if (r.output_errors.length) throw new SplitError(`${where}: ${r.output_errors.join(" ")}`, { output_errors: r.output_errors });
  const steps = r.steps.filter((s) => s.errors.length).map((s) => `step ${s.index} (${s.op_id}): ${s.errors.join(" ")}`);
  const cols = r.unmatched_columns.length ? `The data has no column${r.unmatched_columns.length > 1 ? "s" : ""} ${r.unmatched_columns.map((c) => `“${c}”`).join(", ")}. ` : "";
  throw new ScriptValidationError(`${where}: ${cols}${steps.join(" ")}`.trim(), { steps: r.steps.filter((s) => s.errors.length), unmatched_columns: r.unmatched_columns });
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
function derived(parent: DatasetState, parentHandle: Dataset, ds: CanonicalDataset, name: string, madeBy: string, roles: DatasetState["roles"], prep: VersionPrep | undefined, explorationFit: boolean, history?: DatasetState["history"]): Dataset {
  return handleOf({
    ...parent,
    ds,
    roles: Object.fromEntries(Object.entries(roles).filter(([k]) => ds.columns.some((c) => c.meta.id === k))),
    name,
    needsFixing: null,
    scanResult: null,
    resolved: null,
    scan: parent.scan,
    history: history ?? [{ version: ds.version, fingerprint: ds.fingerprint, made_by: madeBy }],
    parent: parentHandle,
    prep,
    explorationFit,
    loadedAt: new Date().toISOString(),
  });
}

function stemOf(s: DatasetState): string {
  return s.name.replace(/\.[^.]+$/, "");
}

/** One run of a bound script: the datasets, and the files to write. */
async function execute(s: ScriptState, b: Bound, opts: RunOptions, where: string): Promise<{ result: Dataset | SplitDatasets; files: Array<{ part: string | null; ds: CanonicalDataset }> }> {
  refuse(b, where);
  if (opts.confirm_row_order === false) {
    const order = b.placement.pipeline.steps.filter((st) => st.enabled && ORDER_OPS.has(st.opId)).map((st) => st.opId);
    if (order.length) throw new ScriptValidationError(`${where}: ${[...new Set(order)].join(", ")} depend${order.length === 1 ? "s" : ""} on the order of the rows, and confirm_row_order is false. Sort the rows first, or confirm their order.`, { order_ops: order });
  }
  let untilStep: number | undefined;
  if (opts.until_step !== undefined) {
    const n = s.pipeline.steps.length;
    if (!Number.isInteger(opts.until_step) || opts.until_step < 0 || opts.until_step >= n) throw new OptionError(`${where}: "until_step" is a step index (0 to ${n - 1}).`, { option: "until_step" });
    const at = b.placement.splitAt;
    untilStep = at !== null && opts.until_step >= at ? opts.until_step + 1 : opts.until_step;
  }
  const multi = b.slots.length > 1;
  if (multi) await loadEngine();
  const prepared = await prepareScriptRun(multi ? engineNow() : null, { slots: b.slots, pipeline: b.placement.pipeline, others: {}, ...(untilStep !== undefined ? { untilStep } : {}) });
  let result: RunResult;
  try {
    result = await workerPool().submit<RunResult>("pipeline.run", prepared.payload).promise;
  } catch (err) {
    if (err instanceof CancelledError || isCancellation(err)) throw err;
    throw new ScriptValidationError(`${where}: ${(err as Error).message}`, {});
  }
  const ran = prepared.pipeline;
  const inputHandle = b.inputs[b.slots.indexOf(prepared.survivor)]!;
  const input = stateOf(inputHandle);
  const prep = prepAfterRun(prepOf(input), result.fitted, { multiInput: multi });
  const exploration = !!result.record.explorationFit;
  // The output: the next version of the input (No-Code's saveOutput).
  const top = Math.max(...input.history.map((h) => h.version));
  let out = result.output;
  if (out.id !== input.ds.id || out.version !== top + 1) out = await createDataset({ id: input.ds.id, columns: out.columns, rowCount: out.rowIds.length, rowIds: out.rowIds, version: top + 1, parentFingerprint: input.ds.fingerprint, ...(out.rowProvenance ? { rowProvenance: out.rowProvenance } : {}) });
  const madeBy = `script “${s.pipeline.name}”`;
  const files: Array<{ part: string | null; ds: CanonicalDataset }> = [];
  const p = result.partitions;
  const labels = p ? p.names.map((nm) => partitionLabel(nm, b.cfg)) : [];
  let main: Dataset | SplitDatasets;
  if (p && labels.length) {
    const parts: Record<string, Dataset> = {};
    for (let k = 0; k < p.names.length; k++) {
      const label = labels[k]!;
      // No-Code's savePartitions: the parts are rows of the run's output itself (not of the saved version).
      const ds = await subsetRows(result.output, p.rowIds[p.names[k]!] ?? [], `${input.ds.id}-${label}`);
      parts[label] = derived(input, inputHandle, ds, `${input.name} — ${label}`, madeBy, result.roles, prep, exploration);
      files.push({ part: label, ds });
    }
    main = parts as unknown as SplitDatasets;
  } else {
    main = derived(input, inputHandle, out, input.name, madeBy, result.roles, prep, exploration, [...input.history, { version: out.version, fingerprint: out.fingerprint, made_by: madeBy }]);
    files.push({ part: null, ds: out });
  }
  // Datasets of the steps marked "download after" (No-Code's download names: step<k>_<op>[_<part>]).
  const splitSteps = !!p && labels.length > 0 && (b.cfg.intermediate ?? "same") === "same";
  const stepOutputs: StepOutput[] = [];
  const stepPrep: VersionPrep = { kind: "unknown", reason: "it is the dataset of a step inside a script (the script's preprocessing goes further)" };
  for (const so of stepOutputsOf(ran, result)) {
    const k = so.index + 1;
    if (splitSteps) {
      const parts: Record<string, Dataset> = {};
      for (let j = 0; j < p!.names.length; j++) {
        const label = labels[j]!;
        const ds = await subsetRows(so.dataset, p!.rowIds[p!.names[j]!] ?? [], `${input.ds.id}-step${k}-${label}`);
        parts[label] = derived(input, inputHandle, ds, `${input.name} — step ${k} ${so.opId} — ${label}`, madeBy, result.roles, stepPrep, exploration);
        files.push({ part: `step${k}_${so.opId}_${label}`, ds });
      }
      stepOutputs.push({ step_index: so.index, op_id: so.opId, dataset: parts as unknown as Omit<SplitDatasets, "step_outputs"> });
    } else {
      const ds = await createDataset({ id: `${input.ds.id}-step${k}`, columns: so.dataset.columns, rowCount: so.dataset.rowIds.length, rowIds: so.dataset.rowIds, parentFingerprint: input.ds.fingerprint });
      stepOutputs.push({ step_index: so.index, op_id: so.opId, dataset: derived(input, inputHandle, ds, `${input.name} — step ${k} ${so.opId}`, madeBy, result.roles, stepPrep, exploration) });
      files.push({ part: `step${k}_${so.opId}`, ds });
    }
  }
  if (stepOutputs.length) {
    if (main instanceof Dataset) Object.defineProperty(main, "step_outputs", { value: stepOutputs, enumerable: false, writable: false });
    else main.step_outputs = stepOutputs;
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

async function runData(s: ScriptState, data: unknown, output_file: unknown, options: RunOptions): Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>> {
  const where = "Data.run";
  if (!options || typeof options !== "object") throw new OptionError(`${where}: options must be an object.`, {});
  const bad = Object.keys(options).filter((k) => k !== "until_step" && k !== "confirm_row_order");
  if (bad.length) throw new OptionError(`${where}: unknown option${bad.length > 1 ? "s" : ""} ${bad.map((k) => `"${k}"`).join(", ")} (options: until_step, confirm_row_order).`, {});
  if (options.confirm_row_order !== undefined && typeof options.confirm_row_order !== "boolean") throw new OptionError(`${where}: "confirm_row_order" must be true or false.`, {});
  if (output_file !== null && output_file !== undefined && typeof output_file !== "string" && !(Array.isArray(output_file) && output_file.every((x) => typeof x === "string"))) throw new FileError(`${where}: output_file is a path, a list of paths, or null.`, { path: String(output_file) });
  const datasets = await asDatasets(data, where);
  const letters = lettersOf(s.pipeline);
  const list = Array.isArray(datasets) ? datasets : [datasets];
  for (const d of list) requireImported(d, "a script run");
  // Several inputs (A, B…): one run.
  if (letters.length > 1) {
    if (!Array.isArray(datasets) || datasets.length !== letters.length) throw new ScriptInputError(`${where}: the script uses ${letters.length} datasets (${letters.join(", ")}): give a list of ${letters.length} datasets, in that order.`, { letters });
    if (Array.isArray(output_file)) throw new ScriptInputError(`${where}: a script that combines datasets makes one output: output_file is one path.`, {});
    const b = bind(s, datasets, where);
    const { result, files } = await execute(s, b, options, where);
    if (typeof output_file === "string") await writeRun(output_file, files, datasets, undefined);
    return result;
  }
  // One input: one run; a list: the script runs on each dataset, one after the other.
  if (!Array.isArray(datasets)) {
    if (Array.isArray(output_file)) throw new ScriptInputError(`${where}: one dataset: output_file is one path (or null).`, {});
    const b = bind(s, [datasets], where);
    const { result, files } = await execute(s, b, options, where);
    if (typeof output_file === "string") await writeRun(output_file, files, [datasets], undefined);
    return result;
  }
  let targets: Array<string | null>;
  if (output_file === null || output_file === undefined) targets = datasets.map(() => null);
  else if (Array.isArray(output_file)) {
    if (output_file.length !== datasets.length) throw new ScriptInputError(`${where}: ${datasets.length} datasets but ${output_file.length} output files.`, {});
    targets = output_file;
  } else {
    const st = await import("node:fs/promises").then((fs) => fs.stat(output_file).then((x) => x.isDirectory(), () => false));
    if (!/[\\/]$/.test(output_file) && !st) throw new ScriptInputError(`${where}: the script runs on each of the ${datasets.length} datasets: output_file is a folder (ending with "/"), a list of paths, or null.`, {});
    targets = datasets.map(() => output_file);
  }
  const results: Array<Dataset | SplitDatasets> = [];
  const pending: Array<() => Promise<void>> = [];
  for (let i = 0; i < datasets.length; i++) {
    const d = datasets[i]!;
    const b = bind(s, [d], `${where} (dataset ${i}: ${stateOf(d).name})`);
    const { result, files } = await execute(s, b, options, where);
    results.push(result);
    const t = targets[i];
    if (t) pending.push(() => writeRun(t, files, datasets, stateOf(d).fileName ?? `${stemOf(stateOf(d))}.csv`));
  }
  // A folder named with a trailing "/" is made when missing (after every run succeeded, before any write).
  if (typeof output_file === "string" && /[\\/]$/.test(output_file) && pending.length) await import("node:fs/promises").then((fs) => fs.mkdir(output_file, { recursive: true }));
  for (const w of pending) await w();
  return results;
}

/** `Data.run(script, data, output_file = null)` (D5): the script (a DataScript, a file path or its object) on the data. */
export const Data = {
  async run(script: DataScript | string | object, data: Dataset | string | Array<Dataset | string>, output_file: string | string[] | null = null): Promise<Dataset | SplitDatasets | Array<Dataset | SplitDatasets>> {
    if (arguments.length > 3) throw new OptionError("Data.run takes three arguments: (script, data, output_file). Use DataScript.run for run options.", {});
    const sc = script instanceof DataScript ? script : typeof script === "string" ? await DataScript.load(script) : DataScript.fromObject(script);
    return runData(DataScript.stateOf(sc), data, output_file, {});
  },
};

export { partNames };
