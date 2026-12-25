/**
 * Chart documents (engines plan 8.4): a chart as plain, versioned JSON (kind, columns, options,
 * facets, comparison, annotations, export settings, provenance) that can be saved with a session,
 * put in a report, embedded in an exported SVG and re-drawn later to the same picture.
 */
import type { EChartsOption } from "echarts";
import type { ParamValues } from "../core/params";
import { resolveParams } from "../core/params";
import { APP_VERSION } from "../engine/types";
import { applyAnnotations, validateAnnotations, type ChartAnnotation } from "./annotations";
import { composePanels, facetChart } from "./facets";
import { applyLargeDataPolicy } from "./policy";
import { computeChartAsync, getChart, type ChartContext } from "./registry";

export const CHART_DOCUMENT_FORMAT = "spinoml-chart";
export const CHART_DOCUMENT_VERSION = 1;

export interface ChartDocument {
  format: typeof CHART_DOCUMENT_FORMAT;
  version: number;
  kind: string;
  columns: string[];
  groupBy: string | null;
  options: ParamValues;
  facet?: { by: string; columns?: number; sharedAxes?: boolean; maxPanels?: number } | null;
  annotations?: ChartAnnotation[];
  title?: string | null;
  export?: ChartExportSettings | null;
  /** Where the chart was drawn from (checked, not required, when re-drawing). */
  source?: { appVersion: string; datasetFingerprint?: string | null; runAlgorithm?: string | null; runSeed?: string | null } | null;
}
export interface ChartExportSettings {
  format: "svg" | "png";
  /** Width in millimetres (journal columns: 85 single, 114 one-and-a-half, 174 double). */
  widthMm: number;
  heightMm: number;
  fontSize: number;
  /** PNG pixels per CSS pixel. */
  scale: number;
}

/** A new document with resolved options and provenance from the context. */
export function makeChartDocument(kind: string, req: { columns?: string[]; groupBy?: string | null; options?: ParamValues }, ctx?: Pick<ChartContext, "dataset" | "run">, extra: Partial<Pick<ChartDocument, "facet" | "annotations" | "title" | "export">> = {}): ChartDocument {
  const spec = getChart(kind);
  return {
    format: CHART_DOCUMENT_FORMAT,
    version: CHART_DOCUMENT_VERSION,
    kind,
    columns: [...(req.columns ?? [])],
    groupBy: spec.inputs.groupBy ? (req.groupBy ?? null) : null,
    options: plain(resolveParams(spec.options, req.options ?? {})) as ParamValues,
    ...extra,
    source: { appVersion: APP_VERSION, datasetFingerprint: ctx?.dataset?.fingerprint ?? null, runAlgorithm: ctx?.run?.algorithmId ?? null, runSeed: ctx?.run ? String(ctx.run.protocol.seed) : null },
  };
}

/** bigint → decimal string (seeds), recursively; keys sorted for a stable text. */
function plain(v: unknown): unknown {
  if (typeof v === "bigint") return v.toString();
  if (Array.isArray(v)) return v.map(plain);
  if (v && typeof v === "object") return Object.fromEntries(Object.keys(v as object).sort().filter((k) => (v as Record<string, unknown>)[k] !== undefined).map((k) => [k, plain((v as Record<string, unknown>)[k])]));
  return v;
}

/** Stable JSON text (sorted keys, seeds as strings). */
export function serializeChartDocument(doc: ChartDocument): string {
  const errors = validateChartDocument(doc);
  if (errors.length) throw new Error(errors.join(" "));
  return JSON.stringify(plain(doc), null, 2);
}

export function validateChartDocument(doc: unknown): string[] {
  const errors: string[] = [];
  if (!doc || typeof doc !== "object") return ["Not a chart document."];
  const d = doc as Partial<ChartDocument>;
  if (d.format !== CHART_DOCUMENT_FORMAT) errors.push(`format must be "${CHART_DOCUMENT_FORMAT}".`);
  if (typeof d.version !== "number" || d.version > CHART_DOCUMENT_VERSION || d.version < 1) errors.push(`Unsupported chart document version ${String(d.version)} (this SpinoML reads ≤ ${CHART_DOCUMENT_VERSION}).`);
  let spec: ReturnType<typeof getChart> | null = null;
  try {
    spec = getChart(String(d.kind));
  } catch (e) {
    errors.push(e instanceof Error ? e.message : String(e));
  }
  if (!Array.isArray(d.columns) || !d.columns.every((c) => typeof c === "string")) errors.push("columns must be a list of column names.");
  if (d.groupBy !== null && d.groupBy !== undefined && typeof d.groupBy !== "string") errors.push("groupBy must be a column name or null.");
  if (spec) {
    try {
      resolveParams(spec.options, (d.options ?? {}) as ParamValues);
    } catch (e) {
      errors.push(e instanceof Error ? e.message : String(e));
    }
  }
  if (d.facet) {
    if (typeof d.facet.by !== "string") errors.push("facet.by must be a column name.");
    if (d.facet.columns !== undefined && !(Number.isInteger(d.facet.columns) && d.facet.columns >= 1)) errors.push("facet.columns must be a positive integer.");
  }
  if (d.annotations !== undefined) errors.push(...validateAnnotations(d.annotations));
  if (d.export) {
    const x = d.export;
    if (x.format !== "svg" && x.format !== "png") errors.push("export.format must be svg or png.");
    for (const k of ["widthMm", "heightMm", "fontSize", "scale"] as const) if (!(typeof x[k] === "number" && x[k] > 0 && x[k] < 10000)) errors.push(`export.${k} must be a positive number.`);
  }
  return errors;
}

export function parseChartDocument(text: string): ChartDocument {
  let doc: unknown;
  try {
    doc = JSON.parse(text);
  } catch (e) {
    throw new Error(`Not JSON: ${e instanceof Error ? e.message : String(e)}`);
  }
  const errors = validateChartDocument(doc);
  if (errors.length) throw new Error(errors.join(" "));
  return doc as ChartDocument;
}

/** Re-draw a document. Warns (does not fail) when the dataset or run differ from the recorded source. */
export async function renderChartDocument(doc: ChartDocument, ctx: ChartContext): Promise<{ data: unknown; option: EChartsOption; warnings: string[] }> {
  const errors = validateChartDocument(doc);
  if (errors.length) throw new Error(errors.join(" "));
  const warnings: string[] = [];
  const src = doc.source;
  if (src?.datasetFingerprint && ctx.dataset && ctx.dataset.fingerprint !== src.datasetFingerprint) warnings.push("The dataset differs from the one this chart was drawn from.");
  if (src?.runAlgorithm && ctx.run && ctx.run.algorithmId !== src.runAlgorithm) warnings.push(`The chart was drawn from a ${src.runAlgorithm} run; this run is ${ctx.run.algorithmId}.`);
  const req = { columns: doc.columns, groupBy: doc.groupBy, options: doc.options };
  let data: unknown;
  let option: EChartsOption;
  if (doc.facet) {
    const f = await facetChart(doc.kind, ctx, req, doc.facet.by, { ...doc.facet, ...(doc.title ? { title: doc.title } : {}) });
    data = f.panels.map((p) => p.data);
    option = f.option;
    if (f.dropped.length) warnings.push(`${f.dropped.length} facet level(s) not drawn (at most ${f.panels.length}).`);
  } else {
    const r = await computeChartAsync(doc.kind, ctx, req);
    data = r.data;
    option = r.option;
    if (doc.title) option = { ...option, title: { ...((Array.isArray(option.title) ? option.title[0] : option.title) ?? {}), text: doc.title } };
  }
  option = applyAnnotations(option, doc.annotations ?? []);
  return { data, option: applyLargeDataPolicy(option), warnings };
}

export { composePanels };
