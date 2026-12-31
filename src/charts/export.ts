/**
 * Publication export: a print style (sizes in millimetres, larger type, plain
 * axes, no animation), SVG through ECharts' server-side renderer with the chart document embedded
 * as metadata (so the figure can be re-drawn).
 */
import * as echarts from "echarts";
import type { EChartsOption } from "echarts";
import { chartPalette } from "../styles/palette";
import { arr, layoutOption } from "./layout";
import type { ChartDocument, ChartExportSettings } from "./document";
import { serializeChartDocument } from "./document";

export const JOURNAL_WIDTH_MM = { single: 85, double: 174 } as const;
export const DEFAULT_EXPORT: ChartExportSettings = { format: "svg", widthMm: JOURNAL_WIDTH_MM.single, heightMm: 70, fontSize: 9, scale: 4 };
/** CSS pixels per millimetre (96 px per inch). */
export const mmToPx = (mm: number) => Math.round((mm / 25.4) * 96);

type Obj = Record<string, unknown>;

/** Print style: one font, black axes without grid lines, white background, no animation, on the parts placed for the size. */
export function publicationStyle(option: EChartsOption, opts: { fontSize?: number; widthPx?: number; heightPx?: number } = {}): EChartsOption {
  const c = chartPalette();
  const fs = opts.fontSize ?? DEFAULT_EXPORT.fontSize;
  const font = { fontSize: fs, color: c.black, fontFamily: "Helvetica, Arial, sans-serif" };
  const o = layoutOption(option, { width: opts.widthPx ?? mmToPx(DEFAULT_EXPORT.widthMm), height: opts.heightPx ?? mmToPx(DEFAULT_EXPORT.heightMm), fontSize: fs });
  const axis = (a: Obj): Obj => ({
    ...a,
    axisLine: { ...((a.axisLine as Obj) ?? {}), lineStyle: { color: c.black, width: 1 } },
    axisTick: { ...((a.axisTick as Obj) ?? {}), lineStyle: { color: c.black } },
    axisLabel: { ...((a.axisLabel as Obj) ?? {}), ...font },
    nameTextStyle: { ...((a.nameTextStyle as Obj) ?? {}), ...font },
    splitLine: { ...((a.splitLine as Obj) ?? {}), show: false },
  });
  const styled = <T>(v: T, f: (x: Obj, i: number) => Obj): T => (v === undefined ? v : (arr(v).map(f) as T));
  return {
    ...o,
    animation: false,
    backgroundColor: c.white,
    textStyle: { ...((o.textStyle as Obj) ?? {}), ...font },
    ...(o.xAxis ? { xAxis: styled(o.xAxis, axis) } : {}),
    ...(o.yAxis ? { yAxis: styled(o.yAxis, axis) } : {}),
    ...(o.title ? { title: styled(o.title, (t, i) => ({ ...t, show: true, textStyle: { ...((t.textStyle as Obj) ?? {}), color: font.color, fontFamily: font.fontFamily, fontSize: i === 0 ? fs + 1 : fs, fontWeight: i === 0 ? 600 : 500 } })) } : {}),
    ...(o.legend ? { legend: styled(o.legend, (l) => ({ ...l, textStyle: { ...((l.textStyle as Obj) ?? {}), ...font } })) } : {}),
    ...(o.graphic ? { graphic: styled(o.graphic as Obj[], (g) => (g.type === "text" ? { ...g, style: { ...(g.style as Obj), fontFamily: font.fontFamily } } : g)) } : {}),
    ...(o.visualMap ? { visualMap: styled(o.visualMap, (v) => ({ ...v, textStyle: font })) } : {}),
    toolbox: { show: false },
    dataZoom: [],
  } as EChartsOption;
}

const escapeXml = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** SVG text of a chart; the chart document (if given) is embedded in <metadata> for re-drawing. */
export function chartToSvg(option: EChartsOption, settings: Partial<ChartExportSettings> = {}, doc?: ChartDocument): string {
  const s = { ...DEFAULT_EXPORT, ...settings };
  const [widthPx, heightPx] = [mmToPx(s.widthMm), mmToPx(s.heightMm)];
  const chart = echarts.init(null, null, { renderer: "svg", ssr: true, width: widthPx, height: heightPx });
  try {
    chart.setOption(publicationStyle(option, { fontSize: s.fontSize, widthPx, heightPx }));
    let svg = chart.renderToSVGString();
    if (doc) {
      const meta = `<metadata id="spinoml-chart">${escapeXml(serializeChartDocument({ ...doc, export: s }))}</metadata>`;
      svg = svg.replace(/^(<svg[^>]*>)/, `$1${meta}`);
    }
    return svg;
  } finally {
    chart.dispose();
  }
}

/** The chart document embedded in an SVG exported by chartToSvg, or null. */
export function chartDocumentFromSvg(svg: string): string | null {
  const m = /<metadata id="spinoml-chart">([\s\S]*?)<\/metadata>/.exec(svg);
  return m ? m[1]!.replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&amp;/g, "&") : null;
}
