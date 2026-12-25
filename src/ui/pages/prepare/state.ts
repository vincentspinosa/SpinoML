/**
 * Script builder state (UI plan U7, MVP plan 4.3). Built only on the pipeline registry,
 * `validatePipeline` and `runPipeline`: no per-operation UI code.
 * - The script, its undo / redo history, the selected step and the recently used operations.
 * - The input: a dataset version pinned when the first step is added (so a run never feeds on
 *   its own output); "start a new script from this version" (Datasets page) changes it.
 * - Live validation of every step, with the schema each step receives and produces.
 * - The run: one background job for the whole script (per-step progress, Cancel); the output
 *   becomes a new version of the input dataset (a restart point).
 * The draft is kept in the session database when local storage is allowed (survives reloads).
 */
import { computed, effect, signal } from "@preact/signals";
import { getOperation, hasOperation } from "../../../pipeline/registry";
import { makeStep, newScript, parseScript, serializeScript } from "../../../pipeline/serialize";
import { type PipelineValidation } from "../../../pipeline/validate";
import { LETTERS, compileMulti, contextAt, duplicateTarget, isCombining, validateMulti, type InputTable } from "../../../pipeline/multi";
import { runPipeline, type RunResult } from "../../../pipeline/executor";
import { schemaOf, type DatasetSchema } from "../../../pipeline/schema";
import type { Pipeline, PipelineStep } from "../../../pipeline/spec";
import type { RoleMap } from "../../../workspace/roles";
import { commitVersion, replaceRoles, setRole, type DatasetEntry } from "../../../workspace/workspace";
import { createDataset } from "../../../dataset/canonical";
import { addDerivedDataset, removeDataset } from "../../../workspace/workspace";
import { addRecord, sessionRecords, saveAuto, saveExplicit, type SessionRecord, type NewRecord } from "../../../registry/store";
import { contentHash } from "../../../registry/canonical";
import { activeDataset } from "../../../workspace/workspace";
import { prepAfterRun, type VersionPrep } from "../../../pipeline/lineage";
import { ORDER_OPS, partitionLabel, prepareScriptRun, runScriptPayload, subsetRows } from "../../../app-core/script-run";
import { columnRefs, outputBlock, outputFromFile, rebindColumns, scriptFileFromParts, type ScriptFile, type ScriptOutputBlock } from "../../../app-core/script-file";
import { DEFAULT_OUTPUT, outputProblems, partNames, placeSplit, withMode, type OutputConfig, type Placement } from "./output";
import { recordUse, SCRIPT_DEFAULT_KEY } from "../../../remembered/store";
import type { CanonicalDataset } from "../../../dataset/types";
import { workspace, defaultDatasetId, adoptWorkspace, pendingComposition, type CompositionKind } from "../../store/workspace";
import { wasmExports } from "../../store";
import { submit, EngineUnavailableError, type Job } from "../../jobs";
import "../../../pipeline/ops";

const HISTORY_MAX = 50;

export const script = signal<Pipeline>(newScript("Script 1"));
export const undoStack = signal<Pipeline[]>([]);
export const redoStack = signal<Pipeline[]>([]);
export const selectedStepId = signal<string | null>(null);
export const recentOps = signal<string[]>([]);
/** Dataset version the script runs on (null: the active dataset's active version). */
export const inputRef = signal<{ id: string; version: number } | null>(null);

// ── Input ────────────────────────────────────────────────────────────────

export interface ScriptInput {
  entry: DatasetEntry;
  dataset: CanonicalDataset;
  roles: RoleMap;
  pinned: boolean;
}

export const scriptInput = computed<ScriptInput | null>(() => {
  const ws = workspace.value;
  const pin = inputRef.value;
  if (pin) {
    const e = ws.datasets.get(pin.id);
    const v = e?.versions.find((x) => x.version === pin.version);
    if (e && v) return { entry: e, dataset: v.dataset, roles: e.roles, pinned: true };
  }
  const id = defaultDatasetId(ws);
  const e = id ? ws.datasets.get(id) : undefined;
  if (!e) return null;
  const v = e.versions.find((x) => x.version === e.activeVersion) ?? e.versions[e.versions.length - 1]!;
  return { entry: e, dataset: v.dataset, roles: e.roles, pinned: false };
});

/** Run the script on another dataset version. */
export function setInput(id: string, version: number): void {
  inputRef.value = { id, version };
}

const inputSchema = computed<DatasetSchema | null>(() => {
  const i = scriptInput.value;
  return i ? schemaOf(i.dataset) : null;
});

// ── Datasets used (Plan MVP Improvement §2.9) ─────────────────────────────

/** The datasets after A (the script input): B, C… with the dataset version each one reads. */
export const extraInputs = signal<Array<{ letter: string; id: string; version: number }>>([]);
/** The dataset a new one-dataset step works on (the last one chosen). */
export const defaultLetter = signal("A");

export interface InputSlot {
  letter: string;
  entry: DatasetEntry;
  dataset: CanonicalDataset;
  roles: RoleMap;
}

export const scriptInputs = computed<InputSlot[]>(() => {
  const a = scriptInput.value;
  if (!a) return [];
  const ws = workspace.value;
  const out: InputSlot[] = [{ letter: "A", entry: a.entry, dataset: a.dataset, roles: a.roles }];
  for (const r of extraInputs.value) {
    const e = ws.datasets.get(r.id);
    const v = e?.versions.find((x) => x.version === r.version) ?? e?.versions.find((x) => x.version === e.activeVersion);
    if (e && v) out.push({ letter: r.letter, entry: e, dataset: v.dataset, roles: e.roles });
  }
  return out;
});

export const inputLetters = computed(() => scriptInputs.value.map((s) => s.letter));

/** "B (sales.csv)" — how messages name a dataset of the script. */
export function letterName(l: string): string {
  const s = scriptInputs.value.find((x) => x.letter === l);
  return s ? `${l} (${s.entry.name})` : l;
}

const inputTables = computed<Record<string, InputTable>>(() => Object.fromEntries(scriptInputs.value.map((s) => [s.letter, { schema: schemaOf(s.dataset), roles: s.roles }])));

/** Add a dataset to the script: the first one not used yet (Add dataset is always shown). */
export function addDataset(id?: string): string | null {
  const ws = workspace.value;
  const used = new Set(scriptInputs.value.map((s) => s.entry.id));
  const pick = id ?? ws.order.find((x) => !used.has(x) && !ws.datasets.get(x)?.needsFixing) ?? ws.order.find((x) => !used.has(x));
  const e = pick ? ws.datasets.get(pick) : undefined;
  if (!e) return null;
  pinInputIfNeeded();
  const taken = new Set(inputLetters.value);
  const letter = LETTERS.find((l) => !taken.has(l))!;
  extraInputs.value = [...extraInputs.value, { letter, id: e.id, version: e.activeVersion }];
  return letter;
}

export function setExtraInput(letter: string, id: string, version: number): void {
  extraInputs.value = extraInputs.value.map((r) => (r.letter === letter ? { letter, id, version } : r));
}

/** Remove a dataset from the script (its steps then show what they miss). */
export function removeExtraInput(letter: string): void {
  extraInputs.value = extraInputs.value.filter((r) => r.letter !== letter);
  if (defaultLetter.value === letter) defaultLetter.value = "A";
}

// ── Download section (where the split goes) ──────────────────────────────

/** The download section; its seed is the split's own input (default 0). */
export const outputConfig = signal<OutputConfig>({ ...DEFAULT_OUTPUT });

export const targetId = computed<string | null>(() => {
  const i = scriptInput.value;
  if (!i) return null;
  return i.dataset.columns.find((c) => i.roles[c.meta.id] === "target")?.meta.id ?? null;
});

export const placement = computed<Placement>(() => placeSplit(script.value, outputConfig.value, targetId.value));

export function setOutput(c: OutputConfig): void {
  outputConfig.value = c;
}

// ── Validation ───────────────────────────────────────────────────────────

/** Validation of the script as it will run (with the split of the download section in place). */
export const validation = computed<(PipelineValidation & { inputErrors: string[]; survivor: string }) | null>(() => {
  const s = inputSchema.value;
  const i = scriptInput.value;
  if (!s || !i) return null;
  const v = validateMulti(placement.value.pipeline, inputTables.value, letterName);
  const blocked = placement.value.conflicts.length > 0 || outputProblems(outputConfig.value).length > 0;
  return blocked ? { ...v, ok: false } : v;
});

export interface StepContext {
  /** Schema and roles the step receives. */
  schema: DatasetSchema;
  roles: RoleMap;
  /** A split step comes before this one. */
  afterSplit: boolean;
}

/** What each step receives (prefix validation; schema level, no data). */
export const stepContexts = computed<StepContext[]>(() => {
  const s = inputSchema.value;
  const i = scriptInput.value;
  if (!s || !i) return [];
  const steps = script.value.steps;
  const out: StepContext[] = [];
  const at = placement.value.splitAt;
  let afterSplit = false;
  for (let k = 0; k <= steps.length; k++) {
    if (at !== null && k >= at) afterSplit = true;
    out.push({ ...contextAt(script.value, k, inputTables.value), afterSplit });
    const st = steps[k];
    if (st?.enabled && hasOperation(st.opId) && getOperation(st.opId).kind === "split") afterSplit = true;
  }
  return out;
});

export interface SchemaChange {
  added: string[];
  removed: string[];
  retyped: Array<{ name: string; from: string; to: string }>;
}

export function schemaChange(before: DatasetSchema, after: DatasetSchema): SchemaChange {
  const b = new Map(before.columns.map((c) => [c.id, c]));
  const a = new Map(after.columns.map((c) => [c.id, c]));
  const added = after.columns.filter((c) => !b.has(c.id)).map((c) => c.name);
  const removed = before.columns.filter((c) => !a.has(c.id)).map((c) => c.name);
  const retyped = after.columns.filter((c) => b.has(c.id) && b.get(c.id)!.type !== c.type).map((c) => ({ name: c.name, from: b.get(c.id)!.type, to: c.type }));
  return { added, removed, retyped };
}

// ── Editing (every change goes through `edit`, which feeds undo) ─────────

function edit(fn: (p: Pipeline) => Pipeline): void {
  const prev = script.value;
  const next = fn(prev);
  if (next === prev) return;
  undoStack.value = [...undoStack.value, prev].slice(-HISTORY_MAX);
  redoStack.value = [];
  script.value = next;
}

function pinInputIfNeeded(): void {
  if (inputRef.value) return;
  const i = scriptInput.value;
  if (i) inputRef.value = { id: i.entry.id, version: i.dataset.version };
}

/**
 * Position (1-based) of the first column Import flagged as a likely ID, in the data a step at
 * `at` receives [D6] — the pre-filled index of "Delete ID column". null when none is flagged.
 */
export function flaggedIdIndex(at: number): number | null {
  const input = scriptInput.value;
  const ctx = stepContexts.value[Math.min(at, stepContexts.value.length - 1)];
  if (!input || !ctx) return null;
  const flagged = new Set(input.dataset.columns.filter((c) => c.meta.identifierLike).map((c) => c.meta.id));
  const k = ctx.schema.columns.findIndex((c) => flagged.has(c.id));
  return k >= 0 ? k + 1 : null;
}

/** Inputs of a new step: the default dataset; a combining step also takes the next one. None with one dataset. */
function stepDefaultInputs(opId: string): { inputs?: string[] } {
  const letters = inputLetters.value;
  if (letters.length < 2) return {};
  if (getOperation(opId).kind === "split") return {};
  const first = letters.includes(defaultLetter.value) ? defaultLetter.value : "A";
  if (!isCombining(opId)) return { inputs: [first] };
  return { inputs: [first, letters.find((l) => l !== first)!] };
}

/** The datasets a step uses; a one-dataset step's choice becomes the default for the next ones. */
export function setStepInputs(id: string, inputs: string[]): void {
  const s = script.value.steps.find((x) => x.id === id);
  if (!s) return;
  updateStep(id, { inputs });
  if (!isCombining(s.opId) && inputs[0]) defaultLetter.value = inputs[0];
}

/** Steps shown expanded (the last added one; the others collapse to name + datasets). */
export const expandedSteps = signal<ReadonlySet<string>>(new Set());

export function toggleStep(id: string): void {
  const next = new Set(expandedSteps.value);
  if (next.has(id)) next.delete(id);
  else next.add(id);
  expandedSteps.value = next;
  selectedStepId.value = id;
}

export function addStep(opId: string, init: { params?: Record<string, unknown>; columns?: string[]; at?: number; select?: boolean; inputs?: string[] } = {}): string {
  pinInputIfNeeded();
  if (opId === "drop_column_by_index" && init.params?.index === undefined) {
    const where = init.at ?? (selectedStepId.value ? script.value.steps.findIndex((s) => s.id === selectedStepId.value) + 1 : script.value.steps.length);
    // The flagged ID column's position, else an actual 1 (never an empty placeholder).
    init = { ...init, params: { ...(init.params ?? {}), index: flaggedIdIndex(where) ?? 1 } };
  }
  const step: PipelineStep = { ...makeStep(opId, init.columns ?? [], { ...(init.params ?? {}) }), ...(init.inputs ? { inputs: init.inputs } : stepDefaultInputs(opId)) };
  const at = init.at ?? (selectedStepId.value ? script.value.steps.findIndex((s) => s.id === selectedStepId.value) + 1 : script.value.steps.length);
  edit((p) => ({ ...p, steps: [...p.steps.slice(0, at), step, ...p.steps.slice(at)] }));
  if (init.select !== false) {
    selectedStepId.value = step.id;
    expandedSteps.value = new Set([step.id]);
  }
  recentOps.value = [opId, ...recentOps.value.filter((x) => x !== opId)].slice(0, 6);
  return step.id;
}

export function updateStep(id: string, patch: Partial<PipelineStep>): void {
  edit((p) => ({ ...p, steps: p.steps.map((s) => (s.id === id ? { ...s, ...patch } : s)) }));
}

export function moveStep(from: number, to: number): void {
  const n = script.value.steps.length;
  if (from === to || from < 0 || to < 0 || from >= n || to >= n) return;
  edit((p) => {
    const steps = [...p.steps];
    const [s] = steps.splice(from, 1);
    steps.splice(to, 0, s!);
    return { ...p, steps };
  });
}

/** Duplicate step (§2.9): the same step right after, on the next dataset the chain does not cover yet. */
export function duplicateStep(id: string): void {
  const i = script.value.steps.findIndex((s) => s.id === id);
  if (i < 0) return;
  const src = script.value.steps[i]!;
  const target = duplicateTarget(script.value, i, inputLetters.value);
  const copy: PipelineStep = { ...makeStep(src.opId, src.columns, {}), params: { ...src.params }, fitOn: src.fitOn, enabled: src.enabled, downloadAfter: false, ...(target ? { inputs: [target] } : src.inputs ? { inputs: [...src.inputs] } : {}) };
  expandedSteps.value = new Set([copy.id]);
  edit((p) => ({ ...p, steps: [...p.steps.slice(0, i + 1), copy, ...p.steps.slice(i + 1)] }));
  selectedStepId.value = copy.id;
}

export function removeStep(id: string): void {
  const i = script.value.steps.findIndex((s) => s.id === id);
  if (i < 0) return;
  edit((p) => ({ ...p, steps: p.steps.filter((s) => s.id !== id) }));
  if (selectedStepId.value === id) selectedStepId.value = script.value.steps[Math.min(i, script.value.steps.length - 1)]?.id ?? null;
}

export function renameScript(name: string): void {
  const n = name.trim();
  if (n) edit((p) => ({ ...p, name: n }));
}

export function undo(): void {
  const u = undoStack.value;
  if (!u.length) return;
  redoStack.value = [...redoStack.value, script.value];
  script.value = u[u.length - 1]!;
  undoStack.value = u.slice(0, -1);
}

export function redo(): void {
  const r = redoStack.value;
  if (!r.length) return;
  undoStack.value = [...undoStack.value, script.value];
  script.value = r[r.length - 1]!;
  redoStack.value = r.slice(0, -1);
}

// ── Default script (remembered values, Plan MVP Improvement §2.3) ───────────────

/** A script as default values: its steps, without their ids (ids differ, the steps may not). */
export function scriptDefaultValues(p: Pipeline): Record<string, unknown> {
  const plain = JSON.parse(serializeScript(p)) as Pipeline;
  return { steps: plain.steps.map(({ id: _id, ...rest }) => rest) };
}

/** The software's default script: no step. */
export const SOFTWARE_SCRIPT_DEFAULT: Record<string, unknown> = { steps: [] };

/** Put default values into the Script Builder (Reset to default…): new step ids; the current script stays in the undo history. */
export function applyScriptDefault(values: Record<string, unknown>): void {
  const raw = Array.isArray(values.steps) ? (values.steps as Array<Record<string, unknown>>) : [];
  const parsed = parseScript(JSON.stringify({ ...newScript("default"), steps: raw.map((s, i) => ({ ...s, id: `step_default_${i}` })) }));
  edit((p) => ({ ...p, steps: parsed.steps.map((st) => ({ ...st, id: makeStep(st.opId, st.columns).id })) }));
  selectedStepId.value = null;
}

/** A new, empty script (the current one stays in the undo history). */
export function newEmptyScript(): void {
  edit(() => newScript(`Script ${new Date().toLocaleString()}`));
  inputRef.value = null;
  selectedStepId.value = null;
}

// ── Run ──────────────────────────────────────────────────────────────────

export interface RunState {
  status: "running" | "done" | "failed" | "cancelled";
  job: Job<RunResult> | null;
  progress: { stepIndex: number; total: number; label: string } | null;
  result: RunResult | null;
  /** Version of the input dataset the output was saved as. */
  savedVersion: number | null;
  error: string | null;
  /** Script as it ran, with the download section's split in place (the result belongs to it). */
  ran: Pipeline | null;
  /** Index of the inserted split in `ran` (null: none). */
  splitAt: number | null;
  /** Datasets made from the partitions (train / validation / test). */
  partitionIds: Array<{ name: string; id: string }>;
  output: OutputConfig | null;
  /** Dataset the script ran on (details compare each step with its input). */
  inputDataset: CanonicalDataset | null;
}

export const runState = signal<RunState | null>(null);

function othersOf(inputId: string): Record<string, CanonicalDataset> {
  const out: Record<string, CanonicalDataset> = {};
  for (const [id, e] of workspace.value.datasets) {
    if (id === inputId) continue;
    const v = e.versions.find((x) => x.version === e.activeVersion);
    if (v) out[id] = v.dataset;
  }
  return out;
}

/** The preprocessing chain of what a run saves: the input version's chain, then this run's fitted steps. */
function runPrep(input: ScriptInput, result: RunResult, multiInput: boolean): VersionPrep | undefined {
  const prev = input.entry.versions.find((v) => v.version === input.dataset.version)?.prep;
  return prepAfterRun(prev, result.fitted, { multiInput });
}

/** Save the run's output as the next version of the input dataset; it becomes active. */
async function saveOutput(input: ScriptInput, result: RunResult, ran: Pipeline, prep: VersionPrep | undefined): Promise<number> {
  let ws = workspace.value;
  const e = ws.datasets.get(input.entry.id)!;
  let out = result.output;
  const top = Math.max(...e.versions.map((v) => v.version));
  // Versions are numbered one after another (the engine counts one per changing step).
  if (out.id !== e.id || out.version !== top + 1) {
    out = await createDataset({ id: e.id, columns: out.columns, rowCount: out.rowIds.length, rowIds: out.rowIds, version: top + 1, parentFingerprint: input.dataset.fingerprint, ...(out.rowProvenance ? { rowProvenance: out.rowProvenance } : {}) });
  }
  const last = ran.steps.reduce((k, s, i) => (s.enabled ? i : k), -1);
  ws = commitVersion(ws, e.id, out, { note: `Script “${ran.name}” on version ${input.dataset.version} (${ran.steps.filter((s) => s.enabled).length} step(s))`, scriptId: ran.id, stepIndex: last, ...(prep ? { prep } : {}) });
  const ids = new Set(out.columns.map((c) => c.meta.id));
  const roles = Object.fromEntries(Object.entries(result.roles).filter(([k]) => ids.has(k)));
  ws = replaceRoles(ws, e.id, roles);
  adoptWorkspace(ws);
  return out.version;
}

/** "Run up to here": user step index → index in the script as it runs (the split may be inserted before it). */
export function runIndexOf(userIndex: number): number {
  const at = placement.value.splitAt;
  return at !== null && userIndex >= at ? userIndex + 1 : userIndex;
}

export async function runScript(opts: { untilStep?: number } = {}): Promise<void> {
  let input = scriptInput.value;
  const v = validation.value;
  if (!input || !v) throw new Error("No dataset to run the script on.");
  if (input.entry.needsFixing) throw new Error(`“${input.entry.name}” needs fixing first (Data › Fix Dataset).`);
  if (!v.ok) throw new Error("Fix the errors shown on the steps first.");
  if (runBlockers.value.includes("order")) throw new Error("Confirm the row order first (on the order-dependent step).");
  const place = placement.value;
  const slots = scriptInputs.value;
  // Several datasets (§2.9): the other tables' steps run here, the surviving table's as the job.
  const prepared = await prepareScriptRun(slots.length > 1 ? wasmExports() : null, {
    slots: slots.map((sl) => ({ letter: sl.letter, id: sl.entry.id, name: sl.entry.name, needsFixing: !!sl.entry.needsFixing, dataset: sl.dataset, roles: sl.roles })),
    pipeline: place.pipeline,
    others: othersOf(""),
    ...(opts.untilStep !== undefined ? { untilStep: opts.untilStep } : {}),
  });
  if (slots.length > 1) {
    const target = slots.find((sl) => sl.entry.id === prepared.survivor.id)!;
    input = { entry: target.entry, dataset: target.dataset, roles: target.roles, pinned: true };
  }
  const ran = prepared.pipeline;
  const payload = prepared.payload;
  const state: RunState = { status: "running", job: null, progress: null, result: null, savedVersion: null, error: null, ran, splitAt: place.splitAt, partitionIds: [], output: outputConfig.value, inputDataset: input.dataset };
  runState.value = state;
  const set = (patch: Partial<RunState>) => (runState.value = { ...runState.value!, ...patch });
  try {
    let result: RunResult | null = null;
    if (typeof Worker !== "undefined") {
      try {
        const job = submit<RunResult>("pipeline.run", payload, { label: `Script “${ran.name}”`, origin: "/prepare" });
        set({ job });
        const stop = job.progress.subscribe((p) => p && p.done !== undefined && set({ progress: { stepIndex: p.done, total: p.total ?? ran.steps.length, label: p.label ?? "" } }));
        try {
          result = await job.result;
        } finally {
          stop();
        }
      } catch (err) {
        if (!(err instanceof EngineUnavailableError)) throw err;
      }
    }
    if (!result) {
      const ex = wasmExports();
      if (!ex) throw new Error("The computation engine is not running.");
      result = await runScriptPayload(ex, payload, (p) => set({ progress: { stepIndex: p.stepIndex, total: p.total, label: p.label } }));
    }
    const prep = runPrep(input, result, slots.length > 1);
    const savedVersion = await saveOutput(input, result, ran, prep);
    const partitionIds = result.partitions ? await savePartitions(input.entry.id, result, script.value.id, outputConfig.value, prep) : [];
    await autoSaveOnRun();
    const ws = workspace.value;
    const inputsUsed = slots.length > 1 ? slots.map((sl) => sl.entry) : [input.entry];
    const created = partitionIds.length ? partitionIds.map((p) => ws.datasets.get(p.id)).filter((e): e is DatasetEntry => !!e) : ws.datasets.has(input.entry.id) ? [ws.datasets.get(input.entry.id)!] : [];
    await recordScriptRun(
      inputsUsed.map((e) => ({ entry: e, dataset: e.id === input.entry.id ? input.dataset : (slots.find((sl) => sl.entry.id === e.id)?.dataset ?? input.dataset) })),
      created.map((e) => ({ entry: e, dataset: activeDataset(ws, e.id) })),
    );
    // The script run becomes the script the page starts from next time (remembered values).
    recordUse(SCRIPT_DEFAULT_KEY, scriptDefaultValues(script.value));
    set({ status: "done", result, savedVersion, job: null, partitionIds });
  } catch (err) {
    const cancelled = (err as Error).name === "JobCancelledError" || (err as Error).name === "PipelineCancelledError";
    set({ status: cancelled ? "cancelled" : "failed", error: cancelled ? null : (err as Error).message, job: null });
  }
}

export function cancelRun(): void {
  runState.value?.job?.cancel();
}

// ── Partitions → datasets (D8) ───────────────────────────────────────────

export { partitionLabel, subsetRows } from "../../../app-core/script-run";

async function savePartitions(parentId: string, result: RunResult, scriptId: string, cfg: OutputConfig, prep: VersionPrep | undefined): Promise<Array<{ name: string; id: string }>> {
  const p = result.partitions!;
  let ws = workspace.value;
  const parent = ws.datasets.get(parentId)!;
  // A new run replaces the partitions the same script made from the same dataset.
  for (const [id, e] of ws.datasets) {
    if (e.origin === "partition" && e.lineage.parentId === parentId && e.lineage.scriptId === scriptId) ws = removeDataset(ws, id, { force: true });
  }
  const out: Array<{ name: string; id: string }> = [];
  for (const name of p.names) {
    const label = partitionLabel(name, cfg);
    let id = `${parentId}-${label}`;
    for (let k = 2; ws.datasets.has(id); k++) id = `${parentId}-${label}-${k}`;
    const ds = await subsetRows(result.output, p.rowIds[name] ?? [], id);
    ws = addDerivedDataset(ws, { name: `${parent.name} — ${label}`, dataset: ds, parentId, origin: "partition", partition: label, scriptId, stepIndex: null, ...(prep ? { prep } : {}) }).workspace;
    out.push({ name: label, id });
  }
  workspace.value = ws;
  return out;
}

// ── Script files, saved scripts, fork ────────────────────────────────────

export { columnRefs, outputBlock, outputFromFile, rebindColumns, scriptFileFromParts, type ScriptFile, type ScriptOutputBlock } from "../../../app-core/script-file";

export function scriptFileText(p: Pipeline = script.value, c: OutputConfig = outputConfig.value): string {
  const names: Record<string, string> = {};
  const input = scriptInput.value;
  for (const id of columnRefs(p)) {
    const col = input?.dataset.columns.find((x) => x.meta.id === id) ?? stepContexts.value.flatMap((k) => k.schema.columns).find((x) => x.id === id);
    if (col) names[id] = "meta" in col ? col.meta.name : col.name;
  }
  const nameOf = (id: string) => names[id] ?? input?.dataset.columns.find((x) => x.meta.id === id)?.meta.name;
  const file = scriptFileFromParts(p, c, names, nameOf);
  return JSON.stringify(file, null, 2);
}

/** Open a script file (uploaded or saved): its steps are checked against the current input at once. */
export function loadScriptText(text: string): { unmatched: string[] } {
  const raw = JSON.parse(text) as ScriptFile;
  const parsed = parseScript(text);
  const input = scriptInput.value;
  const cols = input ? input.dataset.columns.map((c) => ({ id: c.meta.id, name: c.meta.name })) : [];
  const { script: bound, unmatched } = raw.columnNames ? rebindColumns(parsed, raw.columnNames, cols) : { script: parsed, unmatched: [] };
  const clean: Pipeline = { kind: bound.kind, schemaVersion: bound.schemaVersion, id: bound.id, name: bound.name, steps: bound.steps.filter((st) => st.id !== "output_split") };
  pinInputIfNeeded();
  edit(() => clean);
  outputConfig.value = outputFromFile(raw, (name) => input?.dataset.columns.find((c) => c.meta.name === name)?.meta.id);
  selectedStepId.value = clean.steps[0]?.id ?? null;
  return { unmatched };
}

/** Session key of the script builder's saves (the dedup of D13 is per page and type). */
const SAVE_KEY = "prepare/script";

/** The current script as a session element: the script file (2.1.0, with its download block). */
function scriptRecord(): Omit<NewRecord, "how"> {
  const i = scriptInput.value;
  const c = outputConfig.value;
  return {
    type: "script",
    source: { page: "prepare", datasetName: i?.entry.name ?? null, datasetFingerprint: i?.dataset.fingerprint ?? null },
    title: script.value.name,
    facts: [
      { label: "Steps", value: String(script.value.steps.length) },
      { label: "Download", value: c.mode === "full" ? "full dataset" : `${partNames(c.mode).join(" / ")} ${c.parts.join(" / ")} %` },
    ],
    slots: { script: JSON.parse(scriptFileText()) as unknown },
  };
}

/**
 * Save Script [D13]: keeps this version in the session. Saving again without a change records nothing
 * (null).
 */
export async function saveScript(): Promise<SessionRecord | null> {
  return saveExplicit(SAVE_KEY, scriptRecord());
}

/** The last run did not save a copy because this script was saved unchanged before (D13): say so. */
export const runSaveSkipped = signal(false);

/** A run saves the script to the session, unless it equals the last explicit save. Never fails the run. */
async function autoSaveOnRun(): Promise<void> {
  try {
    const r = await saveAuto(SAVE_KEY, scriptRecord());
    runSaveSkipped.value = r.skippedSameAs !== null;
  } catch {
    runSaveSkipped.value = false;
  }
}

/**
 * The Data main element (§2.1): the input dataset(s), the script and the dataset(s) created, each
 * stored once (datasets by content). Never fails the run.
 */
async function recordScriptRun(inputs: Array<{ entry: DatasetEntry; dataset: CanonicalDataset }>, outputs: Array<{ entry: DatasetEntry; dataset: CanonicalDataset }>): Promise<void> {
  try {
    const stored = async (e: DatasetEntry, d: CanonicalDataset, origin: "import" | "script" | "fix", title = e.name) =>
      (
        await addRecord({
          type: "dataset",
          source: { page: origin === "script" ? "prepare" : "import", datasetName: e.name, datasetFingerprint: d.fingerprint },
          title,
          origin,
          facts: [
            { label: "Rows", value: String(d.rowIds.length) },
            { label: "Columns", value: String(d.columns.length) },
          ],
          slots: { dataset: d },
          how: "auto",
          reuseIdentical: true,
        })
      ).id;
    const originOf = (e: DatasetEntry) => (e.fixedBy ? "fix" : e.origin === "import" ? "import" : "script") as "import" | "script" | "fix";
    const inIds: string[] = [];
    for (const x of inputs) inIds.push(await stored(x.entry, x.dataset, originOf(x.entry)));
    const outIds: string[] = [];
    for (const x of outputs) outIds.push(await stored(x.entry, x.dataset, "script", x.entry.origin === "partition" ? x.entry.name : `${x.entry.name} — full`));
    const s = scriptRecord();
    const hash = await contentHash(s.slots);
    const scriptRec = sessionRecords.value.find((r) => r.type === "script" && r.contentHash === hash);
    const names = (xs: typeof inputs) => xs.map((x) => x.entry.name);
    await addRecord({
      type: "scriptRun",
      source: s.source,
      title: `${script.value.name} on ${names(inputs).join(" + ")}`,
      facts: [
        { label: "Script", value: script.value.name },
        { label: "Input", value: names(inputs).join(", ") },
        { label: "Created", value: names(outputs).join(", ") || "—" },
      ],
      slots: { summary: { script: script.value.name, inputs: names(inputs), outputs: names(outputs) } },
      refs: { inputs: inIds, ...(scriptRec ? { script: [scriptRec.id] } : {}), outputs: outIds },
      how: "auto",
    });
  } catch {
    // The session registry is a convenience (quota…): the run itself succeeded.
  }
}

/** "Fork from this step": a new script with the steps up to this one (the current script stays in the undo history). */
export function forkAt(index: number): void {
  const p = script.value;
  const steps = p.steps.slice(0, index + 1).map((st) => ({ ...st, id: makeStep(st.opId, st.columns).id }));
  edit(() => ({ ...newScript(`${p.name} (fork)`), steps }));
  selectedStepId.value = steps[steps.length - 1]?.id ?? null;
}

export { partNames };

// ── Row order (audit 4.4.4) ──────────────────────────────────────────────

export { ORDER_OPS };

/** Datasets whose row order the user confirmed (asked the first time an order-dependent step is used). */
export const orderConfirmed = signal<ReadonlySet<string>>(new Set());

export function confirmOrder(datasetId: string): void {
  orderConfirmed.value = new Set([...orderConfirmed.value, datasetId]);
}

/** Set the order (time) column of the input dataset, in the workspace roles. */
export function setOrderColumn(columnId: string): void {
  const i = scriptInput.value;
  if (!i) return;
  workspace.value = setRole(workspace.value, i.entry.id, columnId, "time").workspace;
}

/** Reasons the run is held back that the engine validation does not cover. */
export const runBlockers = computed<string[]>(() => {
  const i = scriptInput.value;
  if (!i) return [];
  const out: string[] = [];
  const usesOrder = script.value.steps.some((s) => s.enabled && ORDER_OPS.has(s.opId));
  if (usesOrder && !orderConfirmed.value.has(i.entry.id)) out.push("order");
  return out;
});

// ── Multi-dataset steps started from the Datasets page (audit 4.2.12) ───────

const COMPOSITION_OPS: Record<CompositionKind, string> = { concat: "concat_rows", join: "join", cross_columns: "concat_columns", row_selection: "filter_rows" };

/**
 * Open the step the Datasets page asked for, its extra input datasets filled in (no re-import of
 * a partner file). A script made for another dataset is kept in the undo history and a new one starts.
 */
export function takePendingComposition(): string | null {
  const p = pendingComposition.value;
  if (!p || !p.inputs.length) return null;
  pendingComposition.value = null;
  const [main, ...others] = p.inputs as [string, ...string[]];
  const e = workspace.value.datasets.get(main);
  if (!e) return null;
  const cur = scriptInput.value;
  if (script.value.steps.length && cur && cur.entry.id !== main) newEmptyScript();
  inputRef.value = { id: main, version: e.activeVersion };
  const opId = COMPOSITION_OPS[p.kind];
  const params: Record<string, unknown> = p.kind === "concat" ? { others } : p.kind === "join" || p.kind === "cross_columns" ? (others[0] ? { other: others[0] } : {}) : {};
  // The partner datasets become datasets of the script (B, C…), the step uses them (§2.9).
  extraInputs.value = [];
  const letters = others.map((id) => addDataset(id)).filter((l): l is string => !!l);
  const inputs = isCombining(opId) && letters.length ? ["A", ...(p.kind === "concat" ? letters : letters.slice(0, 1))] : undefined;
  return addStep(opId, { params, at: script.value.steps.length, ...(inputs ? { inputs } : {}) });
}

// ── Work in progress (Plan MVP Improvement §2.5) ────────────────────────────
interface PrepareSnapshot {
  script: Pipeline;
  inputRef: { id: string; version: number } | null;
  selectedStepId: string | null;
  outputConfig: OutputConfig;
  extraInputs?: Array<{ letter: string; id: string; version: number }>;
}
