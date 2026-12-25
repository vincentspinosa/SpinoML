/**
 * Chart exports (UI plan U11.4, MVP M5.3 / D15): values as CSV, SVG and PNG (at a chosen DPI) and
 * PDF, each carrying the chart document so it can be imported back; copy as PNG; the whole
 * dashboard as one ZIP (one SVG and one document per chart).
 */
import type { EChartsOption } from "echarts";
import { chartToSvg, DEFAULT_EXPORT, mmToPx, svgToPng } from "../../../charts/export";
import { makeChartDocument, serializeChartDocument, type ChartDocument, type ChartExportSettings } from "../../../charts/document";
import { chartPdf, embedPngText } from "../../../charts/export-embed";
import type { ChartContext } from "../../../charts/registry";
import { downloadBlob, downloadFiles, readBytes, safeNamePart, type DownloadFile } from "../../download";
import { cardOptions, type ChartCardSpec } from "./state";
import { documentFor, optionCsv, settingsOf, svgFromDocument } from "../../../app-core/charts";

export { optionCsv, svgFromDocument };

export function documentOf(card: ChartCardSpec, ctx: ChartContext | null): ChartDocument {
  return documentFor(card.kind, { columns: card.columns, groupBy: card.groupBy, options: cardOptions(card), facetBy: card.facetBy, title: card.title, export: card.export }, ctx);
}

const fileBase = (card: ChartCardSpec) => safeNamePart(card.title || card.kind) || "chart";


export async function pngFromDocument(option: EChartsOption, doc: ChartDocument): Promise<Uint8Array> {
  const e = settingsOf(doc);
  const svg = chartToSvg(option, e, doc);
  const blob = await svgToPng(svg, mmToPx(e.widthMm), mmToPx(e.heightMm), e.scale);
  return embedPngText(await readBytes(blob), serializeChartDocument(doc));
}

export async function pdfFromDocument(option: EChartsOption, doc: ChartDocument): Promise<Uint8Array> {
  const e = settingsOf(doc);
  const svg = chartToSvg(option, e, doc);
  const j = await jpegOf(svg, mmToPx(e.widthMm), mmToPx(e.heightMm), e.scale);
  return chartPdf(j.bytes, j.w, j.h, e.widthMm, e.heightMm, serializeChartDocument(doc));
}

export function svgOf(card: ChartCardSpec, option: EChartsOption, ctx: ChartContext | null): string {
  return svgFromDocument(option, documentOf(card, ctx));
}

export async function pngOf(card: ChartCardSpec, option: EChartsOption, ctx: ChartContext | null): Promise<Uint8Array> {
  return pngFromDocument(option, documentOf(card, ctx));
}

async function jpegOf(svg: string, w: number, h: number, scale: number): Promise<{ bytes: Uint8Array; w: number; h: number }> {
  const url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml" }));
  try {
    const img = new Image();
    await new Promise<void>((ok, fail) => {
      img.onload = () => ok();
      img.onerror = () => fail(new Error("The chart could not be rasterised."));
      img.src = url;
    });
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(w * scale);
    canvas.height = Math.round(h * scale);
    const g = canvas.getContext("2d");
    if (!g) throw new Error("No 2-D canvas.");
    g.fillStyle = getComputedStyle(document.documentElement).getPropertyValue("--color-white").trim() || "white";
    g.fillRect(0, 0, canvas.width, canvas.height);
    g.drawImage(img, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise<Blob>((ok, fail) => canvas.toBlob((b) => (b ? ok(b) : fail(new Error("JPEG encoding failed."))), "image/jpeg", 0.95));
    return { bytes: await readBytes(blob), w: canvas.width, h: canvas.height };
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function pdfOf(card: ChartCardSpec, option: EChartsOption, ctx: ChartContext | null): Promise<Uint8Array> {
  return pdfFromDocument(option, documentOf(card, ctx));
}

export function downloadCsv(card: ChartCardSpec, option: EChartsOption): void {
  downloadBlob(`${fileBase(card)}_values.csv`, optionCsv(option), "text/csv");
}

export function downloadSvg(card: ChartCardSpec, option: EChartsOption, ctx: ChartContext | null): void {
  downloadBlob(`${fileBase(card)}.svg`, svgOf(card, option, ctx), "image/svg+xml");
}

export async function downloadPng(card: ChartCardSpec, option: EChartsOption, ctx: ChartContext | null): Promise<void> {
  downloadBlob(`${fileBase(card)}.png`, await pngOf(card, option, ctx), "image/png");
}

export async function downloadPdf(card: ChartCardSpec, option: EChartsOption, ctx: ChartContext | null): Promise<void> {
  downloadBlob(`${fileBase(card)}.pdf`, await pdfOf(card, option, ctx), "application/pdf");
}

/** Copy the chart as a PNG image (where the browser allows writing images to the clipboard). */
export async function copyPng(card: ChartCardSpec, option: EChartsOption, ctx: ChartContext | null): Promise<void> {
  const Item = (globalThis as { ClipboardItem?: new (items: Record<string, Blob>) => unknown }).ClipboardItem;
  if (!Item || !navigator.clipboard?.write) throw new Error("This browser cannot copy images: download the PNG instead.");
  const bytes = await pngOf(card, option, ctx);
  await navigator.clipboard.write([new Item({ "image/png": new Blob([bytes as Uint8Array<ArrayBuffer>], { type: "image/png" }) }) as ClipboardItem]);
}

export type PlotFormat = "png" | "svg" | "pdf";

/** Every drawn chart of the dashboard as images of one format (each with its document embedded): one ZIP or one file each [D15]. */
export async function downloadDashboard(name: string, drawn: Array<{ card: ChartCardSpec; option: EChartsOption; ctx: ChartContext | null }>, format: PlotFormat = "png"): Promise<string[]> {
  const files: DownloadFile[] = [];
  for (const [i, { card, option, ctx }] of drawn.entries()) {
    const base = `${String(i + 1).padStart(2, "0")}_${fileBase(card)}`;
    if (format === "svg") files.push({ name: `${base}.svg`, data: svgOf(card, option, ctx), mime: "image/svg+xml" });
    else if (format === "png") files.push({ name: `${base}.png`, data: await pngOf(card, option, ctx), mime: "image/png" });
    else files.push({ name: `${base}.pdf`, data: await pdfOf(card, option, ctx), mime: "application/pdf" });
  }
  return files.length ? downloadFiles(files, `${safeNamePart(name)}_plots`) : [];
}
