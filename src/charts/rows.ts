/**
 * Row-id payloads (engines plan 8.4): the dataset rows behind clicked or brushed chart elements,
 * so a chart selection can filter the table, be excluded in the Script builder, or be exported.
 */
import type { ChartContext } from "./registry";
import { getChart } from "./registry";

export interface ChartSelection {
  seriesIndex: number;
  dataIndex: number[];
}
export interface RowPayload {
  kind: string;
  /** Unique row ids, in first-picked order. */
  rowIds: string[];
  /** Picked elements that carry no rows (trend lines, reference lines, bins). */
  ignored: number;
}

/** True when the chart can map its drawn elements back to rows. */
export function chartLinksRows(kind: string): boolean {
  return typeof getChart(kind).rowsAt === "function";
}

/** Rows behind a selection (ECharts click: one index; brushSelected: batch[].selected[] lists). */
export function rowsForSelection(kind: string, data: unknown, ctx: ChartContext, selections: ChartSelection[]): RowPayload {
  const spec = getChart(kind);
  if (!spec.rowsAt) throw new Error(`${spec.label} does not link its marks to rows.`);
  const seen = new Set<string>();
  const rowIds: string[] = [];
  let ignored = 0;
  for (const s of selections) {
    for (const dataIndex of s.dataIndex) {
      const ids = spec.rowsAt(data, { seriesIndex: s.seriesIndex, dataIndex }, ctx);
      if (!ids.length) ignored++;
      for (const id of ids) {
        if (seen.has(id)) continue;
        seen.add(id);
        rowIds.push(id);
      }
    }
  }
  return { kind, rowIds, ignored };
}
