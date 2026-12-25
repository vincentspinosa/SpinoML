/**
 * PNG / SVG chart image export (MET-17). Does not change source data.
 */

import type { ECharts } from "echarts";
import { chartPalette } from "../styles/palette";

export function downloadDataUrl(filename: string, dataUrl: string): void {
  const a = document.createElement("a");
  a.href = dataUrl;
  a.download = filename;
  a.click();
}

export function downloadBlob(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

/** PNG via ECharts canvas getDataURL (always available for canvas renderer). */
export function exportChartPng(
  instance: ECharts,
  filename: string,
): void {
  const url = instance.getDataURL({
    type: "png",
    pixelRatio: 2,
    backgroundColor: chartPalette().white,
  });
  downloadDataUrl(filename, url);
}

/**
 * SVG when the instance uses the SVG renderer; otherwise throws so the UI
 * can fall back to remounting with renderer:"svg".
 */
export function exportChartSvg(
  instance: ECharts,
  filename: string,
): void {
  const dom = instance.getDom();
  const svg = dom.querySelector("svg");
  if (!svg) {
    throw new Error(
      "SVG export requires the ECharts SVG renderer (remount with renderer:\"svg\")",
    );
  }
  const clone = svg.cloneNode(true) as SVGElement;
  if (!clone.getAttribute("xmlns")) {
    clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  }
  const xml = new XMLSerializer().serializeToString(clone);
  const blob = new Blob([xml], { type: "image/svg+xml;charset=utf-8" });
  downloadBlob(filename, blob);
}
