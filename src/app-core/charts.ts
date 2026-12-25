/**
 * Chart files (UI plan U11.4, MVP M5.3 / D15), shared by the website and the Node.js SDK: the chart
 * document (what a chart is: kind, columns, options, source), the values as CSV, the SVG (ECharts'
 * server-side SVG renderer, no browser needed). PNG and PDF need a rasterizer (browser canvas, or an
 * optional package in Node).
 */
import type { EChartsOption } from "echarts";
import { chartToSvg, DEFAULT_EXPORT } from "../charts/export";
import { makeChartDocument, type ChartDocument, type ChartExportSettings } from "../charts/document";
import { getChart, listCharts, type ChartContext, type ChartSpec } from "../charts/registry";
import { NEEDS_FITTED_MODEL, NEEDS_SESSION_TRAINING } from "../charts/outputs-run";
import type { ModelOutputsFile } from "../registry/formats";
import type { ParamValues } from "../core/params";

/** The chart document of a chart (its kind, columns, grouping, options, facet, title and export settings). */
export function documentFor(
  kind: string,
  req: { columns?: string[]; groupBy?: string | null; options?: ParamValues; facetBy?: string | null; title?: string | null; export?: ChartExportSettings },
  ctx: ChartContext | null,
): ChartDocument {
  return makeChartDocument(kind, { columns: req.columns ?? [], groupBy: req.groupBy ?? null, options: req.options ?? {} }, ctx ?? undefined, {
    ...(req.facetBy ? { facet: { by: req.facetBy } } : {}),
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
  const series = ([] as unknown[]).concat((option as { series?: unknown }).series ?? []) as Array<{ name?: string; type?: string; data?: unknown[] }>;
  const width = Math.max(1, ...series.flatMap((s) => (s.data ?? []).map((d) => (Array.isArray(d) ? d.length : d && typeof d === "object" && Array.isArray((d as { value?: unknown }).value) ? ((d as { value: unknown[] }).value.length) : 1))));
  const lines = [["series", "type", "index", ...Array.from({ length: width }, (_, i) => `v${i + 1}`)].join(",")];
  series.forEach((s, k) => {
    (s.data ?? []).forEach((d, i) => {
      const vals = Array.isArray(d) ? d : d && typeof d === "object" && "value" in (d as object) ? ([] as unknown[]).concat((d as { value: unknown }).value) : [d];
      lines.push([q(s.name ?? `series ${k + 1}`), q(s.type ?? ""), i, ...vals.map(q)].join(","));
    });
  });
  return lines.join("\n") + "\n";
}

export const settingsOf = (doc: ChartDocument): ChartExportSettings => ({ ...DEFAULT_EXPORT, ...(doc.export ?? {}) });

/** The SVG of a chart document and its drawn option, with the document embedded (also used off-screen). */
export function svgFromDocument(option: EChartsOption, doc: ChartDocument): string {
  return chartToSvg(option, settingsOf(doc), doc);
}

// ── What a source can draw (Visualize Data), shared with the Node.js SDK ────────────

/** Where a chart is drawn from: a dataset, a model trained in this session, or model outputs (a file). */
export type ChartSourceType = "dataset" | "run" | "outputs";

/** Charts that compare predictions with the true values. */
export const NEEDS_TRUTH: ReadonlySet<string> = new Set(["pred_vs_actual", "residuals_vs_fitted", "residual_qq", "residual_hist", "scale_location", "residuals_vs_leverage", "confusion", "roc", "pr", "reliability", "threshold"]);

/** Chart kinds a source can draw (dataset: data charts; model: model and refit charts; outputs: what outputs hold). */
export function kindsForSource(type: ChartSourceType): ChartSpec[] {
  if (type === "dataset") return listCharts().filter((s) => s.inputs.needs.every((x) => x === "dataset"));
  if (type === "outputs") return listCharts().filter((s) => s.inputs.needs.includes("run") && !s.inputs.needs.includes("experiment") && !s.refits && !NEEDS_SESSION_TRAINING.has(s.kind));
  return listCharts().filter((s) => s.inputs.needs.includes("run") || s.inputs.needs.includes("experiment"));
}

/** Facets split a dataset: not for charts drawn from a model run, nor for charts that refit the model. */
export function canFacetKind(kind: string, type: ChartSourceType): boolean {
  const spec = getChart(kind);
  return type === "dataset" && !spec.refits && spec.inputs.needs.includes("dataset") && !spec.inputs.needs.includes("run");
}

/** Why outputs cannot draw this kind (the fitted model or the true values are missing), or null. */
export function outputsBlockCore(kind: string, outputs: ModelOutputsFile, model: unknown | null): string | null {
  if (!model && NEEDS_FITTED_MODEL.has(kind)) return "This chart reads the fitted model, not only its outputs: import the training's model too.";
  if (NEEDS_TRUTH.has(kind) && !outputs.sets.some((s) => s.yTrue.length > 0)) return "This chart compares predictions with the true values, and these outputs have none (the predicted data has no target column).";
  return null;
}
