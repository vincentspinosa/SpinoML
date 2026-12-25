/**
 * Publication export (engines plan 8.4): a print style (sizes in millimetres, larger type, plain
 * axes, no animation), SVG through ECharts' server-side renderer with the chart document embedded
 * as metadata (so the figure can be re-drawn), and PNG at a chosen pixel ratio in the browser.
 */
import * as echarts from "echarts";
import type { EChartsOption } from "echarts";
import { chartPalette } from "../styles/palette";
import type { ChartDocument, ChartExportSettings } from "./document";
import { serializeChartDocument } from "./document";

export const JOURNAL_WIDTH_MM = { single: 85, oneAndHalf: 114, double: 174 } as const;
export const DEFAULT_EXPORT: ChartExportSettings = { format: "svg", widthMm: JOURNAL_WIDTH_MM.single, heightMm: 70, fontSize: 9, scale: 4 };
/** CSS pixels per millimetre (96 px per inch). */
export const mmToPx = (mm: number) => Math.round((mm / 25.4) * 96);

type Obj = Record<string, unknown>;
const arr = (v: unknown): Obj[] => (v === undefined ? [] : Array.isArray(v) ? (v as Obj[]) : [v as Obj]);

/** Print style: one font size, black axes without grid lines, white background, no animation. */
export function publicationStyle(option: EChartsOption, opts: { fontSize?: number; fontFamily?: string; showTitle?: boolean; gridLines?: boolean } = {}): EChartsOption {
  const c = chartPalette();
  const fs = opts.fontSize ?? DEFAULT_EXPORT.fontSize;
  const font = { fontSize: fs, color: c.black, fontFamily: opts.fontFamily ?? "Helvetica, Arial, sans-serif" };
  const axis = (a: Obj): Obj => ({
    ...a,
    axisLine: { ...((a.axisLine as Obj) ?? {}), lineStyle: { color: c.black, width: 1 } },
    axisTick: { ...((a.axisTick as Obj) ?? {}), lineStyle: { color: c.black } },
    axisLabel: { ...((a.axisLabel as Obj) ?? {}), ...font },
    nameTextStyle: { ...((a.nameTextStyle as Obj) ?? {}), ...font },
    splitLine: { ...((a.splitLine as Obj) ?? {}), show: opts.gridLines ?? false },
  });
  const xs = arr(option.xAxis).map(axis);
  const ys = arr(option.yAxis).map(axis);
  const titles = arr(option.title).map((t, i) => ({ ...t, show: opts.showTitle ?? true, textStyle: { ...((t.textStyle as Obj) ?? {}), ...font, fontSize: i === 0 ? fs + 1 : fs, fontWeight: i === 0 ? 600 : 500 } }));
  const legends = arr(option.legend).map((l) => ({ ...l, textStyle: { ...((l.textStyle as Obj) ?? {}), ...font }, itemWidth: 14, itemHeight: 8 }));
  return {
    ...option,
    animation: false,
    backgroundColor: c.white,
    textStyle: { ...((option.textStyle as Obj) ?? {}), ...font },
    ...(xs.length ? { xAxis: (Array.isArray(option.xAxis) ? xs : xs[0]) as EChartsOption["xAxis"] & object } : {}),
    ...(ys.length ? { yAxis: (Array.isArray(option.yAxis) ? ys : ys[0]) as EChartsOption["yAxis"] & object } : {}),
    ...(titles.length ? { title: (Array.isArray(option.title) ? titles : titles[0]) as EChartsOption["title"] & object } : {}),
    ...(legends.length ? { legend: (Array.isArray(option.legend) ? legends : legends[0]) as EChartsOption["legend"] & object } : {}),
    toolbox: { show: false },
    dataZoom: [],
  } as EChartsOption;
}

const escapeXml = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

/** SVG text of a chart; the chart document (if given) is embedded in <metadata> for re-drawing. */
export function chartToSvg(option: EChartsOption, settings: Partial<ChartExportSettings> = {}, doc?: ChartDocument): string {
  const s = { ...DEFAULT_EXPORT, ...settings };
  const chart = echarts.init(null, null, { renderer: "svg", ssr: true, width: mmToPx(s.widthMm), height: mmToPx(s.heightMm) });
  try {
    chart.setOption(publicationStyle(option, { fontSize: s.fontSize }));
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

/** PNG of an SVG at `scale` pixels per CSS pixel (browser only: needs Image and canvas). */
export async function svgToPng(svg: string, widthPx: number, heightPx: number, scale = DEFAULT_EXPORT.scale): Promise<Blob> {
  if (typeof document === "undefined" || typeof Image === "undefined") throw new Error("PNG export needs a browser.");
  const url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
  try {
    const img = new Image();
    await new Promise<void>((ok, fail) => {
      img.onload = () => ok();
      img.onerror = () => fail(new Error("The SVG could not be rasterised."));
      img.src = url;
    });
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(widthPx * scale);
    canvas.height = Math.round(heightPx * scale);
    const g = canvas.getContext("2d");
    if (!g) throw new Error("No 2-D canvas.");
    g.drawImage(img, 0, 0, canvas.width, canvas.height);
    return await new Promise<Blob>((ok, fail) => canvas.toBlob((b) => (b ? ok(b) : fail(new Error("PNG encoding failed."))), "image/png"));
  } finally {
    URL.revokeObjectURL(url);
  }
}
