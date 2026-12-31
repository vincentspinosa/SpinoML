/**
 * Pipeline executor. Runs a script on a dataset version:
 * - a split step defines partitions for every following step;
 * - fitted steps learn only on training rows (enforced in splits/leakage.ts);
 * - every step output is a dataset version (`keepOutput`);
 * - the run returns a RunRecord and a FittedPipeline for new data.
 */
import { CancelledError } from "../core/progress";
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { resolveParams, serializeParams, seedOf, type ParamValues } from "../core/params";
import { columnsAfter, trainedColumn } from "./conform";
import { resolveStepFitRows } from "../preprocessing/splits/leakage";
import { reconcileRoles, type Role, type RoleMap } from "../dataset/roles";
import { getOperation, makesTable } from "./registry";
import { schemaOf } from "./schema";
import { isEmptySelector, resolveSelector } from "./selector";
import type { OpContext, OperationSpec, Partitions, Pipeline, PipelineStep } from "./spec";
import { contaminationCheck, leakageWarnings, outOfOrder, timeOf, type CheckFinding } from "./checks";
import type { FittedPipeline, FittedStep } from "./fitted";
import { FITTED_SCHEMA_VERSION, READS_NEIGHBOURS } from "./fitted";
import { columnOf } from "./ops/util";

export class PipelineRunError extends Error {
  constructor(
    message: string,
    readonly stepIndex: number,
    readonly stepId: string,
  ) {
    super(message);
    this.name = "PipelineRunError";
  }
}

export class PipelineCancelledError extends CancelledError {
  constructor(readonly stepIndex: number) {
    super(`Pipeline cancelled before step ${stepIndex + 1}`);
    this.name = "PipelineCancelledError";
  }
}

export interface StepRecord {
  stepId: string;
  opId: string;
  opVersion: number;
  enabled: boolean;
  /** Columns the selector resolved to on this run (shown when they change between runs). */
  resolvedColumns: Array<{ id: string; name: string }>;
  /** Columns a rule matched but role protection excluded (target / id / exclude). */
  protectedByRole: string[];
  params: Record<string, unknown>;
  fitOn: "train" | "all" | null;
  fitRowCount: number | null;
  fittedState: unknown;
  rowsBefore: number;
  rowsAfter: number;
  columnsAdded: string[];
  columnsRemoved: string[];
  outputFingerprint: string;
  outputVersion: number;
  warnings: string[];
  diagnostics: Record<string, unknown>;
  ms: number;
}

export interface RunRecord {
  pipeline: Pipeline;
  inputId: string;
  inputVersion: number;
  inputFingerprint: string;
  outputFingerprint: string;
  seed: string;
  /** True when a fitted step learned without a preceding split (exploration only). */
  explorationFit: boolean;
  partitions: Partitions | null;
  steps: StepRecord[];
  checks: CheckFinding[];
  startedAt: string;
  ms: number;
}

export interface RunResult {
  output: CanonicalDataset;
  roles: RoleMap;
  partitions: Partitions | null;
  record: RunRecord;
  fitted: FittedPipeline;
  /** Output after each step (index = step index; disabled steps repeat the previous). */
  stepOutputs: CanonicalDataset[];
  /** Column id → source column ids (transitive lineage inside this run). */
  lineage: Record<string, string[]>;
  /** The table made by the last step that joins, stacks or groups rows (absent: no such step). New rows have its columns, not those of the input. */
  table?: NewTable;
}

export interface NewTable {
  /** The fitted steps up to and including the one that made it. */
  after: number;
  fingerprint: string;
  inputSchema: FittedPipeline["inputSchema"];
  inputRoles: Record<string, Role>;
}

export interface RunOptions {
  seed?: bigint;
  onProgress?: (p: { stepIndex: number; total: number; stepId: string; label: string }) => void;
  isCancelled?: () => boolean;
  /** Keep every step output (default true). */
  keepStepOutputs?: boolean;
  /** Stop after this step index (inclusive). */
  untilStep?: number;
  /** The other datasets by id (combine operations). */
  datasets?: ReadonlyMap<string, CanonicalDataset>;
  /** Their names by id ("": the input). */
  names?: ReadonlyMap<string, string>;
  /** Their column roles by id. */
  datasetRoles?: ReadonlyMap<string, RoleMap>;
  /**
   * Partitions set by the caller (evaluation folds): every step behaves as if
   * a split step had produced them; the script itself may then contain no split.
   */
  partitions?: Partitions;
  /** The column that orders the rows, when it does not have the role "time" (its id). */
  timeColumn?: string | null;
}

function filterPartitions(p: Partitions, rowIds: readonly string[]): Partitions {
  const alive = new Set(rowIds);
  const out: Record<string, string[]> = {};
  for (const [k, ids] of Object.entries(p.rowIds)) out[k] = ids.filter((id) => alive.has(id));
  return { ...p, rowIds: out };
}

/** The parameters that are columns, by name: new data is matched by name, its ids are its own. */
function byColumnName(op: OperationSpec, params: ParamValues, ds: CanonicalDataset): ParamValues {
  const names = new Map(ds.columns.map((c) => [c.meta.id, c.meta.name]));
  const name = (x: unknown) => names.get(x as string) ?? x;
  const out: ParamValues = { ...params };
  for (const p of op.params) {
    if (p.type === "column") out[p.name] = name(out[p.name]) as ParamValues[string];
    else if (p.type === "columns" && Array.isArray(out[p.name])) out[p.name] = (out[p.name] as unknown[]).map(name) as ParamValues[string];
  }
  return out;
}

/** A step that names a column made by an earlier step (known only now): the name becomes the column's id. */
function bindNames(op: OperationSpec, step: PipelineStep, ds: CanonicalDataset): PipelineStep {
  const ids = new Set(ds.columns.map((c) => c.meta.id));
  const byName = new Map(ds.columns.map((c) => [c.meta.name, c.meta.id]));
  const id = (x: unknown) => (typeof x === "string" && !ids.has(x) ? byName.get(x) ?? x : x);
  const params = { ...step.params };
  for (const p of op.params) {
    if (p.type === "column") params[p.name] = id(params[p.name]);
    else if (p.type === "columns" && Array.isArray(params[p.name])) params[p.name] = (params[p.name] as unknown[]).map(id);
  }
  return { ...step, params, columns: { ...step.columns, explicit: step.columns.explicit.map((x) => id(x) as string) } };
}

/** Resolve a step's columns on `ds`, checking the operation's column requirement. */
export function resolveStepColumns(
  op: OperationSpec,
  step: PipelineStep,
  ds: CanonicalDataset,
  roles: RoleMap,
): { cols: ColumnData[]; protectedByRole: string[] } {
  if (!op.columns) return { cols: [], protectedByRole: [] };
  if (op.columns.noneIsAll && isEmptySelector(step.columns)) return { cols: ds.columns, protectedByRole: [] };
  const sel = resolveSelector(step.columns, schemaOf(ds), roles, true);
  if (sel.unknownExplicit.length) {
    throw new Error(`Columns not found: ${sel.unknownExplicit.join(", ")}. The columns at this step: ${ds.columns.map((c) => c.meta.name).join(", ")}.`);
  }
  const byId = new Map(ds.columns.map((c) => [c.meta.id, c]));
  const cols = sel.columns.map((c) => byId.get(c.id)!);
  if (cols.length < op.columns.min) {
    throw new Error(`"${op.label}" needs at least ${op.columns.min} column(s); the selection gives ${cols.length}.`);
  }
  if (op.columns.max !== undefined && cols.length > op.columns.max) {
    throw new Error(`"${op.label}" accepts at most ${op.columns.max} column(s); the selection gives ${cols.length}.`);
  }
  if (op.columns.types) {
    const bad = cols.filter((c) => !op.columns!.types!.includes(c.meta.storedType));
    if (bad.length) {
      throw new Error(`"${op.label}" does not accept ${bad.map((c) => `"${c.meta.name}" (${c.meta.storedType})`).join(", ")}.`);
    }
  }
  return { cols, protectedByRole: sel.protectedByRole };
}

export async function runPipeline(
  exports: EngineExports,
  input: CanonicalDataset,
  inputRoles: RoleMap,
  pipeline: Pipeline,
  opts: RunOptions = {},
): Promise<RunResult> {
  const t0 = performance.now();
  const startedAt = new Date().toISOString();
  const seed = opts.seed ?? 0n;
  const keep = opts.keepStepOutputs ?? true;
  let ds = input;
  let roles: RoleMap = reconcileRoles(inputRoles, input);
  let partitions: Partitions | null = opts.partitions ? filterPartitions(opts.partitions, input.rowIds) : null;
  let explorationFit = false;
  const steps: StepRecord[] = [];
  const stepOutputs: CanonicalDataset[] = [];
  const fittedSteps: FittedStep[] = [];
  const checks: CheckFinding[] = [];
  const lineage: Record<string, string[]> = {};
  for (const c of input.columns) lineage[c.meta.id] = [c.meta.id];
  // Made from the target's past only (its lag): no leakage.
  const past = new Set<string>();
  const last = opts.untilStep ?? pipeline.steps.length - 1;
  let table: NewTable | undefined;
  const rolesByName = (d: CanonicalDataset, r: RoleMap) => Object.fromEntries(d.columns.map((c) => [c.meta.name, (r[c.meta.id] ?? "feature") as Role]));

  for (let i = 0; i <= last && i < pipeline.steps.length; i++) {
    const step = pipeline.steps[i]!;
    if (opts.isCancelled?.()) throw new PipelineCancelledError(i);
    const op = getOperation(step.opId);
    opts.onProgress?.({ stepIndex: i, total: pipeline.steps.length, stepId: step.id, label: op.label });
    const ts = performance.now();
    const before = ds;
    if (!step.enabled) {
      steps.push(skipped(step, op, ds));
      if (keep) stepOutputs.push(ds);
      continue;
    }
    try {
      if (step.opVersion !== op.version) {
        throw new Error(`Script step was written for "${op.id}" v${step.opVersion}; this build has v${op.version}.`);
      }
      const bound = bindNames(op, step, ds);
      const params = resolveParams(op.params, bound.params);
      const { cols, protectedByRole } = resolveStepColumns(op, bound, ds, roles);
      let fitRows: number[] = ds.rowIds.map((_, k) => k);
      let fitRowCount: number | null = null;
      // Fitted steps learn on, and training-only steps (resampling) act on, the fit partition.
      if (op.kind === "fitted" || op.trainingOnly) {
        const r = resolveStepFitRows({ rowIds: ds.rowIds, partitions, fitOn: step.fitOn, stepLabel: op.label });
        fitRows = r.fitRows;
        fitRowCount = fitRows.length;
        if (r.exploration) explorationFit = true;
      }
      const ctx: OpContext = {
        exports,
        roles,
        seed: params.seed !== undefined ? seedOf(params.seed) : seed,
        fitRows,
        hasSplit: partitions !== null,
        partitions,
        datasets: opts.datasets ?? new Map(),
        ...(opts.names ? { names: opts.names } : {}),
        ...(opts.datasetRoles ? { otherRoles: opts.datasetRoles } : {}),
      };
      if (op.beforeSplitOnly && partitions) {
        throw new Error(opts.partitions ? `"${op.label}" mixes the rows, and a training needs them as they are: run it on the data first (Data.run), then train on the result.` : `"${op.label}" mixes rows: place it before the split.`);
      }
      let state: unknown = null;
      let warnings: string[] = [];
      let diagnostics: Record<string, unknown> = {};
      if (op.kind === "split") {
        if (partitions) throw new Error(opts.partitions ? "The evaluation protocol defines the split: remove the split step from the script." : "A script can contain only one split step.");
        partitions = await op.split!(ds, cols, params, ctx);
        diagnostics = {
          partitions: Object.fromEntries(Object.entries(partitions.rowIds).map(([k, v]) => [k, v.length])),
        };
        checks.push(...contaminationCheck(ds, roles, partitions));
      } else {
        if (op.kind === "fitted") state = op.fit!(ds, cols, params, ctx);
        const time = READS_NEIGHBOURS.has(op.id) ? timeOf(ds, roles, opts.timeColumn) : null;
        const group = params.groupBy ? (columnOf(ds, params.groupBy) ?? null) : null;
        const res = await op.apply(ds, cols, params, state, ctx);
        if (time && outOfOrder(time, group)) {
          const message = `"${op.label}" (${op.id}) reads the rows next to each row, and the rows are not in the order of "${time.meta.name}"${group ? ` inside each "${group.meta.name}"` : ""}: add sort_rows before it.`;
          res.warnings = [...(res.warnings ?? []), message];
          checks.push({ id: "row_order", severity: "warning", message, columns: [time.meta.id] });
        }
        if (res.dataset.id !== ds.id) throw new Error("Operation changed the dataset id.");
        ds = res.dataset;
        warnings = res.warnings ?? [];
        diagnostics = res.diagnostics ?? {};
        const prevIds = new Set(before.columns.map((c) => c.meta.id));
        const newRoles: Record<string, Role> = { ...reconcileRoles(roles, ds) };
        for (const [id, r] of Object.entries(res.roles ?? {})) if (id in newRoles) newRoles[id] = r;
        roles = newRoles;
        for (const c of ds.columns) {
          if (prevIds.has(c.meta.id)) continue;
          const src = res.derivedFrom?.[c.meta.id] ?? cols.map((x) => x.meta.id);
          lineage[c.meta.id] = [...new Set(src.flatMap((s) => lineage[s] ?? [s]))];
          if ((op.id === "lag" && Number(params.periods) > 0) || (op.id === "rolling" && params.closed === "left") || (src.length && src.every((s) => past.has(s)))) past.add(c.meta.id);
        }
        if (partitions) {
          partitions = filterPartitions(partitions, ds.rowIds);
          // Rows created by the step (resampling) belong to the training partition. A row that was there before and is in
          // no part (the future of a time series) stays out.
          const known = new Set(before.rowIds);
          const added = ds.rowIds.filter((id) => !known.has(id));
          if (added.length) {
            partitions = {
              ...partitions,
              rowIds: { ...partitions.rowIds, [partitions.fitPartition]: [...(partitions.rowIds[partitions.fitPartition] ?? []), ...added] },
            };
          }
        }
        fittedSteps.push({
          stepId: step.id,
          opId: op.id,
          opVersion: op.version,
          params: serializeParams(byColumnName(op, params, before)),
          columnNames: cols.map((c) => c.meta.name),
          state,
          trainingOnly: !!op.trainingOnly,
        });
        if (makesTable(op)) table = { after: fittedSteps.length, fingerprint: ds.fingerprint, inputSchema: ds.columns.map(trainedColumn), inputRoles: rolesByName(ds, roles) };
      }
      const prevIds = new Set(before.columns.map((c) => c.meta.id));
      const nextIds = new Set(ds.columns.map((c) => c.meta.id));
      steps.push({
        stepId: step.id,
        opId: op.id,
        opVersion: op.version,
        enabled: true,
        resolvedColumns: cols.map((c) => ({ id: c.meta.id, name: c.meta.name })),
        protectedByRole,
        params: serializeParams(params),
        fitOn: op.kind === "fitted" ? step.fitOn : null,
        fitRowCount,
        fittedState: state,
        rowsBefore: before.rowIds.length,
        rowsAfter: ds.rowIds.length,
        columnsAdded: [...nextIds].filter((id) => !prevIds.has(id)),
        columnsRemoved: [...prevIds].filter((id) => !nextIds.has(id)),
        outputFingerprint: ds.fingerprint,
        outputVersion: ds.version,
        warnings,
        diagnostics,
        ms: performance.now() - ts,
      });
      if (keep) stepOutputs.push(ds);
    } catch (e) {
      if (e instanceof PipelineCancelledError) throw e;
      const msg = e instanceof Error ? e.message : String(e);
      throw new PipelineRunError(`Step ${i + 1} (${op.label}): ${msg}`, i, step.id);
    }
  }

  checks.push(...leakageWarnings(exports, ds, roles, lineage, partitions, past));
  const record: RunRecord = {
    pipeline: JSON.parse(JSON.stringify(pipeline, (_k, v) => (typeof v === "bigint" ? v.toString() : v))) as Pipeline,
    inputId: input.id,
    inputVersion: input.version,
    inputFingerprint: input.fingerprint,
    outputFingerprint: ds.fingerprint,
    seed: seed.toString(),
    explorationFit,
    partitions,
    steps,
    checks,
    startedAt,
    ms: performance.now() - t0,
  };
  const fitted: FittedPipeline = {
    kind: "spinoml-fitted-pipeline",
    schemaVersion: FITTED_SCHEMA_VERSION,
    sourceFingerprint: input.fingerprint,
    explorationFit,
    inputSchema: input.columns.map(trainedColumn),
    inputRoles: rolesByName(input, reconcileRoles(inputRoles, input)),
    outputColumns: columnsAfter(ds, [...input.columns.map((c) => ({ name: c.meta.name })), ...(table?.inputSchema ?? [])]),
    steps: fittedSteps,
  };
  return { output: ds, roles, partitions, record, fitted, stepOutputs, lineage, ...(table ? { table } : {}) };
}

function skipped(step: PipelineStep, op: OperationSpec, ds: CanonicalDataset): StepRecord {
  return {
    stepId: step.id,
    opId: op.id,
    opVersion: op.version,
    enabled: false,
    resolvedColumns: [],
    protectedByRole: [],
    params: serializeParams(step.params),
    fitOn: null,
    fitRowCount: null,
    fittedState: null,
    rowsBefore: ds.rowIds.length,
    rowsAfter: ds.rowIds.length,
    columnsAdded: [],
    columnsRemoved: [],
    outputFingerprint: ds.fingerprint,
    outputVersion: ds.version,
    warnings: [],
    diagnostics: {},
    ms: 0,
  };
}
