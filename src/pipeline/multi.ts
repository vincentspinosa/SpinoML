/**
 * Multi-dataset scripts (Plan MVP Improvement §2.9). A script has named inputs A, B, C… (the order
 * they were added); each step works on its first input (`step.inputs[0]`, A when absent) and a
 * combining step (join, append rows, side by side…) takes its other inputs from `step.inputs[1…]`,
 * which it consumes. Exactly one table may remain live before the first split and at the end.
 *
 * Execution: the steps of every table but the last live one (the survivor) run first, step by step
 * (all of them come before the split, by the rule above); the survivor's steps then run as one
 * ordinary pipeline, its combining steps reading the other tables as they were when consumed.
 */
import type { CanonicalDataset } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import type { RoleMap } from "../workspace/roles";
import { getOperation, hasOperation } from "./registry";
import type { DatasetSchema } from "./schema";
import type { Pipeline, PipelineStep } from "./spec";
import { validatePipeline, type PipelineValidation, type StepValidation } from "./validate";
import { runPipeline } from "./executor";

export const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");

/** The parameter a combining operation takes its other dataset(s) from, or null. */
export function extraSlot(opId: string): { param: string; many: boolean } | null {
  if (!hasOperation(opId)) return null;
  const p = getOperation(opId).params.find((x) => x.type === "dataset" || x.type === "datasets");
  return p ? { param: p.name, many: p.type === "datasets" } : null;
}

export const isCombining = (opId: string) => extraSlot(opId) !== null;
const isSplit = (s: PipelineStep) => hasOperation(s.opId) && getOperation(s.opId).kind === "split";

/** The table a step writes to: its first input (a split acts on the one live table). */
export function letterOf(step: PipelineStep, survivor = "A"): string {
  return isSplit(step) ? survivor : (step.inputs?.[0] ?? "A");
}

/** The other inputs a combining step consumes (only when it names them; else its parameter decides). */
export function consumedBy(step: PipelineStep): string[] {
  return isCombining(step.opId) && (step.inputs?.length ?? 0) > 1 ? step.inputs!.slice(1) : [];
}

export interface InputAnalysis {
  /** Tables live at the end (one when the script is valid). */
  live: string[];
  /** The table that remains (the last live one, A when nothing is valid). */
  survivor: string;
  /** Messages that block Run. */
  errors: string[];
  /** Step index → messages. */
  stepErrors: Map<number, string[]>;
}

/** Inputs, consumption and the one-table rule (before the first split, and at the end). */
export function analyzeInputs(p: Pipeline, letters: readonly string[], names: (l: string) => string = (l) => l): InputAnalysis {
  const live = new Set(letters);
  const errors: string[] = [];
  const stepErrors = new Map<number, string[]>();
  const note = (i: number, m: string) => stepErrors.set(i, [...(stepErrors.get(i) ?? []), m]);
  const hint = (rest: string[]) => `${rest.map(names).join(", ")} ${rest.length > 1 ? "are" : "is"} not combined with the other data: add a join, append rows or side-by-side step.`;
  let splitChecked = false;
  p.steps.forEach((s, i) => {
    if (!s.enabled) return;
    if (isSplit(s)) {
      if (!splitChecked && live.size > 1) errors.push(`Before the split, ${hint([...live].slice(1))}`);
      splitChecked = true;
      return;
    }
    const ins = s.inputs?.length ? s.inputs : ["A"];
    for (const l of ins) {
      if (!letters.includes(l)) note(i, `Dataset ${l} is not among the datasets used.`);
      else if (!live.has(l)) note(i, `Dataset ${names(l)} was already combined into another one by an earlier step.`);
    }
    if (new Set(ins).size !== ins.length) note(i, "A dataset is chosen twice.");
    for (const l of consumedBy(s)) live.delete(l);
  });
  const rest = [...live];
  if (rest.length > 1 && !splitChecked) errors.push(`At the end, ${hint(rest.slice(1))}`);
  if (stepErrors.size) errors.push("Some steps use datasets that are not available (see the steps).");
  return { live: rest, survivor: rest[rest.length - 1] ?? "A", errors, stepErrors };
}

export interface InputTable {
  schema: DatasetSchema;
  roles: RoleMap;
}

/** Validation of a multi-dataset script: each table's steps against that table's schema. */
export function validateMulti(p: Pipeline, tables: Record<string, InputTable>, names?: (l: string) => string): PipelineValidation & { inputErrors: string[]; survivor: string } {
  const letters = Object.keys(tables);
  const a = analyzeInputs(p, letters, names);
  if (letters.length <= 1) {
    const t = tables.A ?? Object.values(tables)[0]!;
    const v = validatePipeline(p, t.schema, t.roles);
    return { ...v, inputErrors: [], survivor: "A" };
  }
  const per = new Map<string, PipelineValidation>();
  for (const l of letters) {
    const sub = { ...p, steps: p.steps.filter((s) => letterOf(s, a.survivor) === l) };
    per.set(l, validatePipeline(sub, tables[l]!.schema, tables[l]!.roles));
  }
  const steps: StepValidation[] = p.steps.map((s, i) => {
    const v = per.get(letterOf(s, a.survivor))?.steps.find((x) => x.stepId === s.id) ?? { stepId: s.id, opId: s.opId, errors: [], warnings: [], resolvedColumns: [] };
    const extra = a.stepErrors.get(i) ?? [];
    return extra.length ? { ...v, errors: [...v.errors, ...extra] } : v;
  });
  const fin = per.get(a.survivor) ?? [...per.values()][0]!;
  const ok = [...per.values()].every((v) => v.ok) && !a.errors.length && steps.every((s) => !s.errors.length);
  return { ok, steps, finalSchema: fin.finalSchema, finalRoles: fin.finalRoles, inputErrors: a.errors, survivor: a.survivor };
}

/** The schema and roles a step at `index` receives (index = steps.length: the survivor's end). */
export function contextAt(p: Pipeline, index: number, tables: Record<string, InputTable>): { schema: DatasetSchema; roles: RoleMap } {
  const letters = Object.keys(tables);
  const survivor = letters.length > 1 ? analyzeInputs(p, letters).survivor : "A";
  const l = index < p.steps.length ? letterOf(p.steps[index]!, survivor) : survivor;
  const t = tables[l] ?? tables.A ?? Object.values(tables)[0]!;
  const prefix = p.steps.slice(0, index).filter((s) => letterOf(s, survivor) === l);
  if (!prefix.length) return { schema: t.schema, roles: t.roles };
  const v = validatePipeline({ ...p, steps: prefix }, t.schema, t.roles);
  return { schema: v.finalSchema, roles: v.finalRoles };
}

/** Duplicate step (§2.9): shown when 2+ datasets and the chain of identical steps around it does not cover them all. */
export function duplicateTarget(p: Pipeline, index: number, letters: readonly string[]): string | null {
  if (letters.length < 2) return null;
  const s = p.steps[index];
  if (!s || isCombining(s.opId) || isSplit(s)) return null;
  const same = (x: PipelineStep | undefined) => !!x && x.opId === s.opId && JSON.stringify(x.params) === JSON.stringify(s.params) && JSON.stringify(x.columns) === JSON.stringify(s.columns);
  let lo = index;
  while (same(p.steps[lo - 1])) lo--;
  let hi = index;
  while (same(p.steps[hi + 1])) hi++;
  const covered = new Set(p.steps.slice(lo, hi + 1).map((x) => x.inputs?.[0] ?? "A"));
  const own = letters.indexOf(s.inputs?.[0] ?? "A");
  for (let k = 1; k <= letters.length; k++) {
    const l = letters[(own + k) % letters.length]!;
    if (!covered.has(l)) return l;
  }
  return null;
}

export interface MultiTable {
  id: string;
  dataset: CanonicalDataset;
  roles: RoleMap;
}

/**
 * Run the steps of the non-surviving tables, and return the survivor's pipeline with its combining
 * parameters pointing at the tables as they were consumed (ids: the dataset's own when it was not
 * changed, so a fitted pipeline still finds it in the workspace; else "<id>~<letter>").
 */
export async function compileMulti(
  ex: EngineExports,
  p: Pipeline,
  tables: Record<string, MultiTable>,
  workspaceDatasets: ReadonlyMap<string, CanonicalDataset>,
  seed?: bigint,
): Promise<{ survivor: string; pipeline: Pipeline; datasets: Map<string, CanonicalDataset>; mainIndex: number[] }> {
  const letters = Object.keys(tables);
  const a = analyzeInputs(p, letters);
  if (a.errors.length) throw new Error(a.errors[0]);
  const state = new Map(letters.map((l) => [l, { ...tables[l]! }]));
  const datasets = new Map(workspaceDatasets);
  for (const l of letters) datasets.set(state.get(l)!.id, state.get(l)!.dataset);
  const fill = (s: PipelineStep): PipelineStep => {
    const slot = extraSlot(s.opId);
    const others = consumedBy(s);
    if (!slot || !others.length) return s;
    const ids = others.map((l) => state.get(l)!.id);
    return { ...s, params: { ...s.params, [slot.param]: slot.many ? ids : ids[0] } };
  };
  const main: PipelineStep[] = [];
  const mainIndex: number[] = [];
  for (let i = 0; i < p.steps.length; i++) {
    const s = p.steps[i]!;
    const l = letterOf(s, a.survivor);
    if (l === a.survivor) {
      main.push(fill(s));
      mainIndex.push(i);
      continue;
    }
    if (!s.enabled) continue;
    const cur = state.get(l)!;
    const r = await runPipeline(ex, cur.dataset, cur.roles, { ...p, steps: [fill(s)] }, { datasets, keepStepOutputs: false, ...(seed !== undefined ? { seed } : {}) });
    const id = cur.id.includes("~") ? cur.id : `${cur.id}~${l}`;
    const next = { id, dataset: r.output, roles: r.roles };
    state.set(l, next);
    datasets.set(id, r.output);
  }
  return { survivor: a.survivor, pipeline: { ...p, steps: main }, datasets, mainIndex };
}
