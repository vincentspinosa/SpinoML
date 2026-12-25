/**
 * Pipeline executor (engines plan 5.3). Runs a script on a dataset version:
 * - a split step defines partitions for every following step;
 * - fitted steps learn only on training rows (enforced in splits/leakage.ts);
 * - every step output is a dataset version (restart points, download-after);
 * - the run returns a RunRecord and a FittedPipeline for new data.
 */
import { CancelledError } from "../core/progress";
import type { CanonicalDataset, ColumnData } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { resolveParams, serializeParams, seedOf } from "../core/params";
import { resolveStepFitRows } from "../preprocessing/splits/leakage";
import { reconcileRoles, type Role, type RoleMap } from "../workspace/roles";
import { getOperation } from "./registry";
import { schemaOf } from "./schema";
import { resolveSelector } from "./selector";
import type { OpContext, OperationSpec, Partitions, Pipeline, PipelineStep } from "./spec";
import { contaminationCheck, leakageWarnings, type CheckFinding } from "./checks";
import type { FittedPipeline, FittedStep } from "./fitted";
import { FITTED_SCHEMA_VERSION } from "./fitted";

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
}

export interface RunOptions {
  seed?: bigint;
  onProgress?: (p: { stepIndex: number; total: number; stepId: string; label: string }) => void;
  isCancelled?: () => boolean;
  /** Keep every step output (default true). */
  keepStepOutputs?: boolean;
  /** Stop after this step index (inclusive): "run up to here". */
  untilStep?: number;
  /** Other workspace datasets by id (combine operations). */
  datasets?: ReadonlyMap<string, CanonicalDataset>;
  /**
   * Partitions set by the caller (evaluation folds): every step behaves as if
   * a split step had produced them; the script itself may then contain no split.
   */
  partitions?: Partitions;
}

function filterPartitions(p: Partitions, rowIds: readonly string[]): Partitions {
  const alive = new Set(rowIds);
  const out: Record<string, string[]> = {};
  for (const [k, ids] of Object.entries(p.rowIds)) out[k] = ids.filter((id) => alive.has(id));
  return { ...p, rowIds: out };
}

/** Resolve a step's columns on `ds`, checking the operation's column requirement. */
export function resolveStepColumns(
  op: OperationSpec,
  step: PipelineStep,
  ds: CanonicalDataset,
  roles: RoleMap,
): { cols: ColumnData[]; protectedByRole: string[] } {
  if (!op.columns) return { cols: [], protectedByRole: [] };
  const sel = resolveSelector(step.columns, schemaOf(ds), roles);
  if (sel.unknownExplicit.length) {
    throw new Error(`Columns not found: ${sel.unknownExplicit.join(", ")}`);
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
  const last = opts.untilStep ?? pipeline.steps.length - 1;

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
      const params = resolveParams(op.params, step.params);
      const { cols, protectedByRole } = resolveStepColumns(op, step, ds, roles);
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
      };
      if (op.beforeSplitOnly && partitions) {
        throw new Error(`"${op.label}" mixes rows: place it before the split.`);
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
        const res = await op.apply(ds, cols, params, state, ctx);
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
        }
        if (partitions) {
          partitions = filterPartitions(partitions, ds.rowIds);
          // Rows created by the step (resampling) belong to the training partition.
          const known = new Set(Object.values(partitions.rowIds).flat());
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
          params: serializeParams(params),
          columnNames: cols.map((c) => c.meta.name),
          state,
          trainingOnly: !!op.trainingOnly,
        });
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

  checks.push(...leakageWarnings(exports, ds, roles, lineage, partitions));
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
    inputSchema: input.columns.map((c) => ({
      name: c.meta.name,
      type: c.meta.storedType,
      ...(c.meta.categories ? { categories: [...c.meta.categories] } : {}),
    })),
    inputRoles: Object.fromEntries(input.columns.map((c) => [c.meta.name, (reconcileRoles(inputRoles, input)[c.meta.id] ?? "feature") as Role])),
    outputColumns: ds.columns.map((c) => ({ name: c.meta.name, type: c.meta.storedType })),
    steps: fittedSteps,
  };
  return { output: ds, roles, partitions, record, fitted, stepOutputs, lineage };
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

/** Column choices that differ from a previous run (⇄ UI safeguard). */
export function selectionChanges(prev: RunRecord, next: RunRecord): Array<{ stepId: string; added: string[]; removed: string[] }> {
  const out: Array<{ stepId: string; added: string[]; removed: string[] }> = [];
  for (const s of next.steps) {
    const p = prev.steps.find((x) => x.stepId === s.stepId);
    if (!p) continue;
    const a = new Set(p.resolvedColumns.map((c) => c.name));
    const b = new Set(s.resolvedColumns.map((c) => c.name));
    const added = [...b].filter((n) => !a.has(n));
    const removed = [...a].filter((n) => !b.has(n));
    if (added.length || removed.length) out.push({ stepId: s.stepId, added, removed });
  }
  return out;
}
