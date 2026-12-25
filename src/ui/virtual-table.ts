/**
 * P-06 virtualized data table.
 * Never creates a DOM row per dataset row — only the visible window (+ overscan).
 */

export interface VirtualTableColumn {
  id: string;
  label: string;
}

export interface VirtualTableModel {
  columns: VirtualTableColumn[];
  rowCount: number;
  /** Cell text for (rowIndex, columnId). */
  getCell: (rowIndex: number, columnId: string) => string;
  /** Optional stable row id label. */
  getRowId?: (rowIndex: number) => string;
}

export interface VirtualTableOptions {
  rowHeightPx?: number;
  overscan?: number;
  /** Visible viewport height in CSS rem. */
  viewportRem?: number;
  showRowId?: boolean;
  testId?: string;
}

export interface VirtualTableController {
  mount: (container: HTMLElement) => void;
  refresh: () => void;
  destroy: () => void;
  /** How many body rows currently exist in the DOM (for tests). */
  renderedRowCount: () => number;
}

const DEFAULT_ROW_PX = 28;
const DEFAULT_OVERSCAN = 8;
const DEFAULT_VIEWPORT_REM = 20;

function escapeHtml(s: string): string {
  return s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/**
 * Pure helper: compute the window [start, end) for a scroll position.
 */
export function virtualWindow(
  rowCount: number,
  scrollTop: number,
  viewportHeight: number,
  rowHeight: number,
  overscan: number,
): { start: number; end: number } {
  const start = Math.max(0, Math.floor(scrollTop / rowHeight) - overscan);
  const visible = Math.ceil(viewportHeight / rowHeight) + overscan * 2;
  const end = Math.min(rowCount, start + visible);
  return { start, end };
}

/**
 * Build a virtual table controller. Call `mount` after the container is in the DOM.
 */
export function createVirtualTable(
  model: VirtualTableModel,
  options: VirtualTableOptions = {},
): VirtualTableController {
  const rowHeight = options.rowHeightPx ?? DEFAULT_ROW_PX;
  const overscan = options.overscan ?? DEFAULT_OVERSCAN;
  const viewportRem = options.viewportRem ?? DEFAULT_VIEWPORT_REM;
  const showRowId = options.showRowId ?? Boolean(model.getRowId);
  const testId = options.testId ?? "virtual-table";

  let root: HTMLElement | null = null;
  let scroller: HTMLElement | null = null;
  let windowEl: HTMLElement | null = null;
  let onScroll: (() => void) | null = null;
  let rendered = 0;

  function colCount(): number {
    return model.columns.length + (showRowId && model.getRowId ? 1 : 0);
  }

  function renderWindow(): void {
    if (!scroller || !windowEl) return;
    const total = model.rowCount;
    const scrollTop = scroller.scrollTop;
    const vh = scroller.clientHeight || viewportRem * 16;
    const { start, end } = virtualWindow(
      total,
      scrollTop,
      vh,
      rowHeight,
      overscan,
    );

    const head: string[] = [];
    if (showRowId && model.getRowId) head.push("row_id");
    for (const c of model.columns) head.push(c.label);

    const rows: string[] = [];
    for (let r = start; r < end; r++) {
      const cells: string[] = [];
      if (showRowId && model.getRowId) {
        cells.push(
          `<div class="vt-cell vt-rowid" role="gridcell">${escapeHtml(model.getRowId(r))}</div>`,
        );
      }
      for (const c of model.columns) {
        cells.push(
          `<div class="vt-cell" role="gridcell">${escapeHtml(model.getCell(r, c.id))}</div>`,
        );
      }
      rows.push(
        `<div class="vt-row" role="row" data-row="${r}" style="top:${r * rowHeight}px;height:${rowHeight}px;grid-template-columns:repeat(${colCount()}, minmax(6rem, 1fr))">${cells.join("")}</div>`,
      );
    }

    windowEl.innerHTML = `
      <div class="vt-spacer" style="height:${total * rowHeight}px" aria-hidden="true"></div>
      ${rows.join("")}
    `;
    rendered = end - start;
  }

  function mount(container: HTMLElement): void {
    destroy();
    root = container;
    const headCells: string[] = [];
    if (showRowId && model.getRowId) {
      headCells.push(`<div class="vt-cell vt-rowid">row_id</div>`);
    }
    for (const c of model.columns) {
      headCells.push(`<div class="vt-cell">${escapeHtml(c.label)}</div>`);
    }

    container.innerHTML = `
      <div class="virtual-table" data-testid="${escapeHtml(testId)}" role="grid" aria-rowcount="${model.rowCount}">
        <div class="vt-head" role="row" style="grid-template-columns:repeat(${colCount()}, minmax(6rem, 1fr))">${headCells.join("")}</div>
        <div class="vt-scroll" data-testid="${escapeHtml(testId)}-scroll" tabindex="0" style="height:${viewportRem}rem" role="rowgroup">
          <div class="vt-window" data-testid="${escapeHtml(testId)}-window"></div>
        </div>
        <p class="hint vt-meta" data-testid="${escapeHtml(testId)}-meta">Virtual window — ${model.rowCount} rows (P-06); DOM rows ≪ dataset rows</p>
      </div>
    `;
    scroller = container.querySelector(".vt-scroll");
    windowEl = container.querySelector(".vt-window");
    onScroll = () => renderWindow();
    scroller?.addEventListener("scroll", onScroll, { passive: true });
    renderWindow();
  }

  function refresh(): void {
    renderWindow();
  }

  function destroy(): void {
    if (scroller && onScroll) {
      scroller.removeEventListener("scroll", onScroll);
    }
    if (root) root.innerHTML = "";
    root = null;
    scroller = null;
    windowEl = null;
    onScroll = null;
    rendered = 0;
  }

  return {
    mount,
    refresh,
    destroy,
    renderedRowCount: () => rendered,
  };
}
