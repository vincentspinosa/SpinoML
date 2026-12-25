/**
 * Chart annotations (engines plan 8.4): reference lines, shaded bands, text labels and a caption,
 * stored with the chart document and drawn on the first cartesian grid.
 */
import type { EChartsOption } from "echarts";
import { chartPalette } from "../styles/palette";

export type ChartAnnotation =
  | { type: "hline"; y: number; label?: string }
  | { type: "vline"; x: number | string; label?: string }
  | { type: "band"; axis: "x" | "y"; from: number; to: number; label?: string }
  | { type: "text"; x: number | string; y: number; text: string }
  | { type: "caption"; text: string };

const MAX_TEXT = 300;

/** Errors in a list of annotations (empty when valid). */
export function validateAnnotations(list: unknown): string[] {
  if (!Array.isArray(list)) return ["annotations must be a list."];
  const errors: string[] = [];
  const num = (v: unknown) => typeof v === "number" && Number.isFinite(v);
  const xv = (v: unknown) => num(v) || typeof v === "string";
  const txt = (v: unknown, need: boolean) => (v === undefined ? !need : typeof v === "string" && v.length <= MAX_TEXT);
  list.forEach((a, i) => {
    const at = `annotation ${i + 1}`;
    if (!a || typeof a !== "object") return errors.push(`${at}: not an object.`);
    const o = a as Record<string, unknown>;
    switch (o.type) {
      case "hline":
        if (!num(o.y) || !txt(o.label, false)) errors.push(`${at}: hline needs a finite y (and an optional label).`);
        break;
      case "vline":
        if (!xv(o.x) || !txt(o.label, false)) errors.push(`${at}: vline needs x (and an optional label).`);
        break;
      case "band":
        if ((o.axis !== "x" && o.axis !== "y") || !num(o.from) || !num(o.to) || !txt(o.label, false)) errors.push(`${at}: band needs axis x or y and finite from / to.`);
        break;
      case "text":
        if (!xv(o.x) || !num(o.y) || !txt(o.text, true)) errors.push(`${at}: text needs x, y and a text of at most ${MAX_TEXT} characters.`);
        break;
      case "caption":
        if (!txt(o.text, true)) errors.push(`${at}: caption needs a text of at most ${MAX_TEXT} characters.`);
        break;
      default:
        errors.push(`${at}: unknown type "${String(o.type)}".`);
    }
  });
  return errors;
}

const hasCartesian = (o: EChartsOption) => o.xAxis !== undefined && o.yAxis !== undefined;

/** Draw annotations onto an option (returns a new top-level object; series are appended). */
export function applyAnnotations(option: EChartsOption, list: ChartAnnotation[]): EChartsOption {
  if (!list.length) return option;
  const errors = validateAnnotations(list);
  if (errors.length) throw new Error(errors.join(" "));
  const c = chartPalette();
  const lines: Array<Record<string, unknown>> = [];
  const areas: Array<Array<Record<string, unknown>>> = [];
  const points: Array<Record<string, unknown>> = [];
  const captions: string[] = [];
  for (const a of list) {
    if (a.type === "hline") lines.push({ yAxis: a.y, ...(a.label ? { name: a.label } : {}) });
    else if (a.type === "vline") lines.push({ xAxis: a.x, ...(a.label ? { name: a.label } : {}) });
    else if (a.type === "band") areas.push(a.axis === "x" ? [{ xAxis: a.from, ...(a.label ? { name: a.label } : {}) }, { xAxis: a.to }] : [{ yAxis: a.from, ...(a.label ? { name: a.label } : {}) }, { yAxis: a.to }]);
    else if (a.type === "text") points.push({ coord: [a.x, a.y], value: a.text });
    else captions.push(a.text);
  }
  const out: EChartsOption = { ...option };
  if ((lines.length || areas.length || points.length) && !hasCartesian(option)) throw new Error("Lines, bands and text annotations need a chart with x and y axes.");
  const series = (Array.isArray(option.series) ? [...option.series] : option.series ? [option.series] : []) as Array<Record<string, unknown>>;
  if (lines.length || areas.length || points.length) {
    series.push({
      name: "annotations",
      type: "line",
      data: [],
      silent: true,
      xAxisIndex: 0,
      yAxisIndex: 0,
      ...(lines.length ? { markLine: { symbol: "none", silent: true, data: lines, lineStyle: { color: c.black, type: "dashed", width: 1.2 }, label: { formatter: "{b}", color: c.black } } } : {}),
      ...(areas.length ? { markArea: { silent: true, data: areas, itemStyle: { color: c.black, opacity: 0.08 }, label: { color: c.black } } } : {}),
      ...(points.length ? { markPoint: { symbol: "circle", symbolSize: 4, silent: true, data: points, itemStyle: { color: c.black }, label: { show: true, position: "top", formatter: "{c}", color: c.black } } } : {}),
    });
    out.series = series as NonNullable<EChartsOption["series"]>;
  }
  if (captions.length) {
    const g = Array.isArray(option.graphic) ? [...option.graphic] : option.graphic ? [option.graphic] : [];
    g.push({ type: "text", left: 8, bottom: 4, silent: true, style: { text: captions.join("\n"), fill: c.black, fontSize: 11 } });
    out.graphic = g as NonNullable<EChartsOption["graphic"]>;
  }
  return out;
}
