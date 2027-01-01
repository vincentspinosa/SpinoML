/**
 * The files of a chart: its document (what it is: kind, columns, options, source), its values as CSV and
 * its SVG (ECharts' server-side renderer). PNG and PDF need a rasterizer (package/src/charts/chart.ts).
 */
import type { EChartsOption } from "echarts";
import { chartToSvg, DEFAULT_EXPORT } from "../charts/export";
import { makeChartDocument, type ChartDocument, type ChartExportSettings } from "../charts/document";
import { listCharts, type ChartContext, type ChartSpec } from "../charts/registry";
import { NEEDS_FITTED_MODEL, NEEDS_TRAINING } from "../charts/outputs-run";
import type { ModelOutputsFile } from "../registry/formats";
import type { ParamValues } from "../core/params";

/** The chart document of a chart (its kind, columns, grouping, options, title and export settings). */
export function documentFor(
  kind: string,
  req: { columns?: string[]; groupBy?: string | null; options?: ParamValues; title?: string | null; export?: ChartExportSettings },
  ctx: ChartContext | null,
): ChartDocument {
  return makeChartDocument(kind, { columns: req.columns ?? [], groupBy: req.groupBy ?? null, options: req.options ?? {} }, ctx ?? undefined, {
    ...(req.title ? { title: req.title } : {}),
    ...(req.export ? { export: req.export } : {}),
  });
}

function q(v: unknown): string {
  const s = v === null || v === undefined ? "" : typeof v === "object" ? JSON.stringify(v) : String(v);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

/** Values drawn by the chart, one row per data point (series, index, then the point's values). */
export function optionCsv(option: EChartsOption): string {
  type Axis = { type?: string; data?: unknown[] };
  type Series = { name?: string; type?: string; data?: unknown[]; xAxisIndex?: number; yAxisIndex?: number };
  const list = <T>(v: unknown): T[] => (v === undefined || v === null ? [] : Array.isArray(v) ? v : [v]) as T[];
  const series = list<Series>((option as { series?: unknown }).series);
  const axes = { x: list<Axis>((option as { xAxis?: unknown }).xAxis), y: list<Axis>((option as { yAxis?: unknown }).yAxis) };
  // The names on an axis ("Paris", "Lyon") go beside the values.
  const named = (["x", "y"] as const).filter((a) => axes[a].some((ax) => ax.type === "category" && ax.data?.length));
  const rows = series.flatMap((s, k) =>
    (s.data ?? []).map((d, i) => {
      const point = Array.isArray(d) ? d : d && typeof d === "object" && Array.isArray((d as { value?: unknown }).value) ? (d as { value: unknown[] }).value : null;
      const values = point ?? [d && typeof d === "object" && "value" in (d as object) ? (d as { value: unknown }).value : d];
      const names = named.map((a) => {
        const axis = axes[a][(a === "x" ? s.xAxisIndex : s.yAxisIndex) ?? 0];
        if (axis?.type !== "category") return "";
        // A box has five values for its own category; a point gives its place on each axis.
        const at = point && s.type !== "boxplot" ? point[a === "x" ? 0 : 1] : i;
        const name = typeof at === "number" ? axis.data?.[at] : at;
        return name && typeof name === "object" ? String((name as { value?: unknown }).value ?? "") : String(name ?? "");
      });
      return { head: [s.name ?? `series ${k + 1}`, s.type ?? "", i, ...names], values };
    }),
  );
  const width = rows.reduce((w, r) => Math.max(w, r.values.length), 1);
  const header = ["series", "type", "index", ...named.map((a) => (named.length > 1 ? `${a}_name` : "name")), ...Array.from({ length: width }, (_, i) => `v${i + 1}`)];
  const pad = (v: unknown[]) => [...v, ...Array.from({ length: width - v.length }, () => "")];
  return [header, ...rows.map((r) => [...r.head, ...pad(r.values)].map(q))].map((r) => r.join(",")).join("\n") + "\n";
}

export const settingsOf = (doc: ChartDocument): ChartExportSettings => ({ ...DEFAULT_EXPORT, ...(doc.export ?? {}) });

/** The SVG of a chart document and its drawn option, with the document embedded. */
export function svgFromDocument(option: EChartsOption, doc: ChartDocument): string {
  return chartToSvg(option, settingsOf(doc), doc);
}

// ── What a source can draw ────────────

/** Where a chart is drawn from: a dataset, a training of this program, or model outputs (a file). */
export type ChartSourceType = "dataset" | "run" | "outputs";

/** Charts that compare predictions with the true values. */
export const NEEDS_TRUTH: ReadonlySet<string> = new Set(["pred_vs_actual", "residuals_vs_fitted", "confusion", "roc", "pr", "reliability", "threshold"]);

/** Chart kinds a source can draw (dataset: data charts; model: model and refit charts; outputs: what outputs hold). */
export function kindsForSource(type: ChartSourceType): ChartSpec[] {
  if (type === "dataset") return listCharts().filter((s) => s.inputs.needs.every((x) => x === "dataset"));
  if (type === "outputs") return listCharts().filter((s) => s.inputs.needs.includes("run") && !s.inputs.needs.includes("experiment") && !s.refits && !NEEDS_TRAINING.has(s.kind));
  return listCharts().filter((s) => s.inputs.needs.includes("run") || s.inputs.needs.includes("experiment"));
}

/** Why outputs cannot draw this kind (the fitted model or the true values are missing), or null. */
export function outputsBlockCore(kind: string, outputs: ModelOutputsFile, model: unknown | null): string | null {
  if (!model && NEEDS_FITTED_MODEL.has(kind)) return "This chart reads the fitted model, not only its outputs: import the training's model too.";
  if (NEEDS_TRUTH.has(kind) && !outputs.sets.some((s) => s.yTrue.length > 0)) return "This chart compares predictions with the true values, and these outputs have none (the predicted data has no target column).";
  return null;
}
