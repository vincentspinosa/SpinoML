/**
 * Chart registry: one spec per chart kind with its purpose, inputs, an options schema, the computation (the
 * values are the source of truth) and the ECharts mapping. The Documentation describes the options from it;
 * reports pick the charts of a model family from it.
 */
import { freeAfter, withArenaScope } from "../engine/memory";
import { isNumericType } from "../pipeline/schema";
import type { EChartsOption } from "echarts";
import type { CanonicalDataset } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import type { ParamSpec, ParamValues } from "../core/params";
import { CHART_OPTIONS } from "../core/help";
import { resolveParams } from "../core/params";
import { applyLargeDataPolicy } from "./policy";
import type { ExperimentConfig, ExperimentInput, ExperimentResult } from "../evaluation/protocol";

export type ChartPurpose = "data" | "model" | "report";

export interface ChartContext {
  exports: EngineExports;
  dataset?: CanonicalDataset;
  /** Evaluation run (model charts). */
  run?: ExperimentResult | null;
  /** What the run was made from, for charts that refit the model (learning curve, partial dependence, elbow). */
  experiment?: { input: ExperimentInput; config: ExperimentConfig } | null;
}

export interface ChartInputs {
  /** Columns the chart takes, in order (x, y, …), when it takes any. */
  columns?: { min: number; max: number; numeric: boolean };
  /** An optional categorical column splitting the chart into groups. */
  groupBy?: boolean;
  needs: Array<"dataset" | "run" | "experiment">;
}

export interface ChartRequest {
  columns?: string[];
  groupBy?: string | null;
  options?: ParamValues;
}

export interface ChartSpec<D = unknown> {
  kind: string;
  label: string;
  purpose: ChartPurpose;
  doc: string;
  inputs: ChartInputs;
  options: ParamSpec[];
  /** Refit charts return a promise: draw them with computeChartAsync. */
  compute(ctx: ChartContext, req: Required<Pick<ChartRequest, "columns">> & { groupBy: string | null; options: ParamValues }): D | Promise<D>;
  /** True when compute refits models (slow, asynchronous). */
  refits?: boolean;
  toEcharts(data: D, options: ParamValues): EChartsOption;
  /** What the picture leaves out. */
  warnings?(data: D): string[];
}

const registry = new Map<string, ChartSpec>();

export function registerChart<D>(spec: ChartSpec<D>): void {
  if (registry.has(spec.kind)) throw new Error(`Chart already registered: ${spec.kind}`);
  const help = (name: string) => CHART_OPTIONS[`${spec.kind}.${name}`] ?? CHART_OPTIONS[name];
  spec.options = spec.options.map((o) => (help(o.name) ? { ...o, doc: help(o.name)! } : o));
  registry.set(spec.kind, spec as unknown as ChartSpec);
}

export function getChart(kind: string): ChartSpec {
  const s = registry.get(kind);
  if (!s) throw new Error(`Unknown chart "${kind}".`);
  return s;
}

export function listCharts(purpose?: ChartPurpose): ChartSpec[] {
  return [...registry.values()].filter((s) => !purpose || s.purpose === purpose);
}

function validateRequest(spec: ChartSpec, ctx: ChartContext, req: ChartRequest): { columns: string[]; groupBy: string | null; options: ParamValues } {
  const columns = req.columns ?? [];
  const c = spec.inputs.columns;
  if (c && (columns.length < c.min || columns.length > c.max)) throw new Error(`${spec.label} needs ${c.min === c.max ? c.min : `${c.min}–${c.max}`} column(s), got ${columns.length}${columns.length < c.min ? `: give { columns: [${Array.from({ length: c.min }, (_, i) => `"column ${i + 1}"`).join(", ")}] }` : ""}.`);
  if (c?.numeric && ctx.dataset) {
    // (An empty column has no type of its own: it draws nothing.)
    const texts = columns.flatMap((x) => ctx.dataset!.columns.find((k) => k.meta.name === x) ?? ctx.dataset!.columns.find((k) => k.meta.id === x) ?? []).filter((k) => !isNumericType(k.meta.storedType) && k.valid.some(Boolean));
    if (texts.length) throw new Error(`${spec.label} draws numbers: ${texts.map((k) => `“${k.meta.name}” is ${k.meta.storedType}`).join(", ")}.${c.max === 1 && ["Categorical", "Text"].includes(texts[0]!.meta.storedType) ? ' To count its values, use "categorical_bars".' : ""}`);
  }
  if (!c && columns.length) throw new Error(`${spec.label} takes no column selection.`);
  for (const n of spec.inputs.needs) {
    if (n === "dataset" && !ctx.dataset) throw new Error(`${spec.label} needs a dataset.`);
    if (n === "run" && !ctx.run) throw new Error(`${spec.label} needs an evaluation run.`);
    if (n === "experiment" && !ctx.experiment) throw new Error(`${spec.label} refits the model: it needs the run's dataset, roles and settings.`);
  }
  return { columns, groupBy: spec.inputs.groupBy ? (req.groupBy ?? null) : null, options: resolveParams(spec.options, req.options ?? {}) };
}

/** Validate the request against the spec, compute the chart data and its ECharts option. */
export function computeChart(kind: string, ctx: ChartContext, req: ChartRequest = {}): { kind: string; data: unknown; option: EChartsOption } {
  const spec = getChart(kind);
  const { columns, groupBy, options } = validateRequest(spec, ctx, req);
  const data = freeAfter(ctx.exports, () => spec.compute(ctx, { columns, groupBy, options }));
  if (data instanceof Promise) throw new Error(`${spec.label} refits the model: draw it with computeChartAsync.`);
  return { kind, data, option: applyLargeDataPolicy(spec.toEcharts(data, options)) };
}

/** computeChart for any chart, including the ones that refit models. */
export async function computeChartAsync(kind: string, ctx: ChartContext, req: ChartRequest = {}): Promise<{ kind: string; data: unknown; option: EChartsOption }> {
  const spec = getChart(kind);
  if (!spec.refits) return computeChart(kind, ctx, req);
  const { columns, options, groupBy } = validateRequest(spec, ctx, req);
  const data = await withArenaScope(ctx.exports, async () => spec.compute(ctx, { columns, groupBy, options }));
  return { kind, data, option: applyLargeDataPolicy(spec.toEcharts(data, options)) };
}
