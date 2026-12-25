/**
 * Plots exported by SpinoML as images (MVP plan 2.1, D15–D16): PNG (iTXt/tEXt chunk), SVG
 * (<metadata>) and PDF (document info) carry the chart document. Images without it are refused.
 */
import { readPdfChart, readPngText } from "../charts/export-embed";
import { chartDocumentFromSvg } from "../charts/export";
import { parseChartDocument, type ChartDocument } from "../charts/document";

export const NOT_SPINOML_IMAGE = "This image was not exported by SpinoML: it cannot be opened as a plot.";

export type ImageKind = "png" | "svg" | "pdf";

/** The image type of a file's bytes, or null when it is not an image (e.g. JSON). */
export function imageKind(bytes: Uint8Array): ImageKind | null {
  if (bytes.length >= 8 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) return "png";
  if (bytes.length >= 5 && String.fromCharCode(...bytes.subarray(0, 5)) === "%PDF-") return "pdf";
  const head = new TextDecoder().decode(bytes.subarray(0, 512)).trimStart();
  if (head.startsWith("<svg") || (head.startsWith("<?xml") && head.includes("<svg"))) return "svg";
  return null;
}

export function readChartImage(bytes: Uint8Array): ChartDocument {
  const kind = imageKind(bytes);
  if (!kind) throw new Error("This file is not a PNG, SVG or PDF image.");
  const text = kind === "png" ? readPngText(bytes) : kind === "pdf" ? readPdfChart(bytes) : chartDocumentFromSvg(new TextDecoder().decode(bytes));
  if (!text) throw new Error(NOT_SPINOML_IMAGE);
  try {
    return parseChartDocument(text);
  } catch {
    throw new Error(NOT_SPINOML_IMAGE);
  }
}
