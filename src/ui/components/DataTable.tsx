/**
 * Data table (UI plan U4.3, audit 3.2–3.3): virtualized rows; display-only sort, column filters
 * and search; statistics on header hover; show / hide, freeze and resize columns; jump to a row id;
 * a header menu with host actions (rename, cast, set role, add operation to script…).
 * The dataset is never modified here.
 */
import { digits } from "../store/display";
import { useEffect, useMemo, useRef, useState } from "preact/hooks";
import type { CanonicalDataset } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import { virtualWindow } from "../virtual-table";
import { cellText, columnStats, MISSING_TEXT, viewRows, type ColumnStats, type ViewSpec } from "./table-model";
import { t } from "../../i18n/translate";

export interface HeaderAction {
  id: string;
  label: string;
}

export interface DataTableProps {
  dataset: CanonicalDataset;
  exports: EngineExports | null;
  /** Host actions in the header menu; `onHeaderAction(actionId, columnId)` runs them. */
  headerActions?: HeaderAction[];
  onHeaderAction?: (action: string, columnId: string) => void;
  /** Row selected (click or jump). */
  onRowSelect?: (rowIndex: number) => void;
  selectedRowId?: string | null;
  viewportRem?: number;
  testId?: string;
}

const ROW_PX = 30;
const DEFAULT_WIDTH = 140;

function fmt(n: number | undefined): string {
  if (n === undefined || !Number.isFinite(n)) return "–";
  const d = digits();
  return Math.abs(n) >= 1e6 || (Math.abs(n) < 1e-3 && n !== 0) ? n.toExponential(Math.max(1, d - 3)) : String(Number(n.toPrecision(d)));
}

function statsText(s: ColumnStats): string {
  const parts = [`${s.type}`, t("table.stats.missing", { n: s.missing, total: s.count })];
  if (s.distinct !== undefined) parts.push(t("table.stats.distinct", { n: s.distinct }));
  if (s.min !== undefined) parts.push(`min ${fmt(s.min)} · max ${fmt(s.max)} · mean ${fmt(s.mean)}`);
  return parts.join(" · ");
}

export function DataTable({ dataset, exports, headerActions = [], onHeaderAction, onRowSelect, selectedRowId = null, viewportRem = 22, testId = "data-table" }: DataTableProps) {
  const allIds = dataset.columns.map((c) => c.meta.id);
  const [search, setSearch] = useState("");
  const [filters, setFilters] = useState<Record<string, string>>({});
  const [sort, setSort] = useState<ViewSpec["sort"]>(null);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [frozen, setFrozen] = useState(0);
  const [widths, setWidths] = useState<Record<string, number>>({});
  const [menu, setMenu] = useState<{ column: string; x: number; y: number } | null>(null);
  const [showColumns, setShowColumns] = useState(false);
  const [stats, setStats] = useState<Record<string, string>>({});
  const [scrollTop, setScrollTop] = useState(0);
  const [jump, setJump] = useState("");
  const [jumpError, setJumpError] = useState("");
  const scroller = useRef<HTMLDivElement>(null);

  // A different dataset (another version) keeps the view settings that still apply.
  useEffect(() => {
    setStats({});
    setHidden((h) => new Set([...h].filter((id) => allIds.includes(id))));
    setSort((s) => (s && allIds.includes(s.column) ? s : null));
  }, [dataset.fingerprint]);

  const visible = allIds.filter((id) => !hidden.has(id));
  const rows = useMemo(() => viewRows(dataset, exports, { search, filters, sort, visible }), [dataset.fingerprint, exports, search, filters, sort, visible.join("\u0000")]);
  const byId = new Map(dataset.columns.map((c) => [c.meta.id, c]));
  const viewportPx = viewportRem * 16;
  const win = virtualWindow(rows.length, scrollTop, viewportPx, ROW_PX, 8);
  const width = (id: string) => widths[id] ?? DEFAULT_WIDTH;
  const ROWID_W = 110;
  const left = (i: number) => ROWID_W + visible.slice(0, i).reduce((s, id) => s + width(id), 0);
  const totalW = ROWID_W + visible.reduce((s, id) => s + width(id), 0);
  const stickyStyle = (i: number) => (i < frozen ? { position: "sticky", left: `${left(i)}px`, zIndex: 2 } : {});

  const toggleSort = (id: string, dir?: "asc" | "desc") =>
    setSort((s) => (dir ? { column: id, dir } : !s || s.column !== id ? { column: id, dir: "asc" } : s.dir === "asc" ? { column: id, dir: "desc" } : null));

  const doJump = () => {
    const target = jump.trim();
    if (!target) return;
    const r = dataset.rowIds.indexOf(target);
    if (r < 0) {
      setJumpError(t("table.jump.notFound", { id: target }));
      return;
    }
    const pos = rows.indexOf(r);
    if (pos < 0) {
      setJumpError(t("table.jump.filtered", { id: target }));
      return;
    }
    setJumpError("");
    scroller.current?.scrollTo({ top: pos * ROW_PX });
    setScrollTop(pos * ROW_PX);
    onRowSelect?.(r);
  };

  const startResize = (id: string, e: MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const x0 = e.clientX;
    const w0 = width(id);
    const move = (ev: MouseEvent) => setWidths((w) => ({ ...w, [id]: Math.max(60, w0 + ev.clientX - x0) }));
    const up = () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  };

  const ensureStats = (id: string) => {
    if (stats[id]) return;
    const c = byId.get(id);
    if (c) setStats((s) => ({ ...s, [id]: statsText(columnStats(c, exports)) }));
  };

  return (
    <div class="data-table" data-testid={testId} onClick={() => menu && setMenu(null)}>
      <div class="dt-toolbar">
        <input type="search" placeholder={t("table.search")} aria-label={t("table.search")} value={search} data-testid={`${testId}-search`} onInput={(e) => setSearch((e.currentTarget as HTMLInputElement).value)} />
        <span class="dt-jump">
          <input type="text" placeholder={t("table.jump")} aria-label={t("table.jump")} value={jump} data-testid={`${testId}-jump`} onInput={(e) => setJump((e.currentTarget as HTMLInputElement).value)} onKeyDown={(e) => e.key === "Enter" && doJump()} />
          <button type="button" class="header-btn" onClick={doJump}>
            {t("table.jump.go")}
          </button>
        </span>
        <button type="button" class="header-btn" aria-expanded={showColumns} data-testid={`${testId}-columns`} onClick={(e) => {
          e.stopPropagation();
          setShowColumns(!showColumns);
        }}>
          {t("table.columns", { shown: visible.length, total: allIds.length })}
        </button>
        <span class="hint" data-testid={`${testId}-count`}>
          {t("table.count", { shown: rows.length, total: dataset.rowIds.length })}
        </span>
        {sort || Object.values(filters).some((f) => f.trim()) || search ? (
          <button type="button" class="link-btn" onClick={() => {
            setSort(null);
            setFilters({});
            setSearch("");
          }}>
            {t("table.reset")}
          </button>
        ) : null}
      </div>
      {jumpError ? <p class="status-err">{jumpError}</p> : null}
      {showColumns ? (
        <div class="dt-columns" data-testid={`${testId}-column-list`} onClick={(e) => e.stopPropagation()}>
          {allIds.map((id) => (
            <label key={id} class="dt-col-toggle">
              <input type="checkbox" checked={!hidden.has(id)} onChange={() => setHidden((h) => {
                const n = new Set(h);
                if (n.has(id)) n.delete(id);
                else if (visible.length > 1) n.add(id);
                return n;
              })} />
              {byId.get(id)!.meta.name}
            </label>
          ))}
        </div>
      ) : null}
      <div class="dt-scroll" ref={scroller} style={{ height: `${viewportRem}rem` }} tabIndex={0} role="grid" aria-rowcount={rows.length} onScroll={(e) => setScrollTop((e.currentTarget as HTMLDivElement).scrollTop)}>
        <div class="dt-inner" style={{ width: `${totalW}px` }}>
          <div class="dt-head" role="row">
            <div class="dt-cell dt-rowid" style={{ width: `${ROWID_W}px`, position: "sticky", left: 0, zIndex: 3 }}>
              {t("table.rowId")}
            </div>
            {visible.map((id, i) => {
              const c = byId.get(id)!;
              const s = sort && sort.column === id ? sort.dir : null;
              return (
                <div
                  key={id}
                  class={`dt-cell dt-hcell${i < frozen ? " dt-frozen" : ""}`}
                  role="columnheader"
                  aria-sort={s === "asc" ? "ascending" : s === "desc" ? "descending" : "none"}
                  style={{ width: `${width(id)}px`, ...stickyStyle(i) }}
                  title={stats[id] ?? ""}
                  onMouseEnter={() => ensureStats(id)}
                  onContextMenu={(e) => {
                    e.preventDefault();
                    setMenu({ column: id, x: (e as MouseEvent).clientX, y: (e as MouseEvent).clientY });
                  }}
                  data-testid={`${testId}-h-${id}`}
                >
                  <button type="button" class="dt-sort" onClick={() => toggleSort(id)}>
                    <span class="dt-name">{c.meta.name}</span>
                    <span class="dt-type">{c.meta.storedType}</span>
                    <span aria-hidden="true">{s === "asc" ? "▲" : s === "desc" ? "▼" : ""}</span>
                  </button>
                  <button type="button" class="dt-menu-btn" aria-label={t("table.menu", { name: c.meta.name })} onClick={(e) => {
                    e.stopPropagation();
                    const b = (e.currentTarget as HTMLElement).getBoundingClientRect();
                    setMenu({ column: id, x: b.left, y: b.bottom });
                  }}>
                    ⋯
                  </button>
                  <span class="dt-resize" aria-hidden="true" onMouseDown={(e) => startResize(id, e as MouseEvent)} />
                </div>
              );
            })}
          </div>
          <div class="dt-filters" role="row">
            <div class="dt-cell dt-rowid" style={{ width: `${ROWID_W}px`, position: "sticky", left: 0, zIndex: 3 }} />
            {visible.map((id, i) => (
              <div key={id} class="dt-cell" style={{ width: `${width(id)}px`, ...stickyStyle(i) }}>
                <input type="text" class="dt-filter" placeholder={t("table.filter")} aria-label={t("table.filterOf", { name: byId.get(id)!.meta.name })} value={filters[id] ?? ""} data-testid={`${testId}-f-${id}`} onInput={(e) => setFilters((f) => ({ ...f, [id]: (e.currentTarget as HTMLInputElement).value }))} />
              </div>
            ))}
          </div>
          <div class="dt-body" style={{ height: `${rows.length * ROW_PX}px` }} role="rowgroup">
            {rows.slice(win.start, win.end).map((r, k) => {
              const rowId = dataset.rowIds[r]!;
              return (
                <div key={r} class={`dt-row${selectedRowId === rowId ? " dt-selected" : ""}`} role="row" style={{ top: `${(win.start + k) * ROW_PX}px`, height: `${ROW_PX}px` }} onClick={() => onRowSelect?.(r)} data-row={r}>
                  <div class="dt-cell dt-rowid" style={{ width: `${ROWID_W}px`, position: "sticky", left: 0, zIndex: 1 }}>
                    {rowId}
                  </div>
                  {visible.map((id, i) => {
                    const text = cellText(byId.get(id)!, r);
                    return (
                      <div key={id} class={`dt-cell${text === MISSING_TEXT ? " dt-missing" : ""}${i < frozen ? " dt-frozen" : ""}`} role="gridcell" style={{ width: `${width(id)}px`, ...stickyStyle(i) }}>
                        {text}
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
        </div>
      </div>
      {menu ? (
        <ul class="dt-menu" role="menu" style={{ left: `${menu.x}px`, top: `${menu.y}px` }} data-testid={`${testId}-menu`} onClick={(e) => e.stopPropagation()}>
          <li role="none"><button type="button" role="menuitem" onClick={() => { toggleSort(menu.column, "asc"); setMenu(null); }}>{t("table.sortAsc")}</button></li>
          <li role="none"><button type="button" role="menuitem" onClick={() => { toggleSort(menu.column, "desc"); setMenu(null); }}>{t("table.sortDesc")}</button></li>
          <li role="none"><button type="button" role="menuitem" onClick={() => { setHidden((h) => (visible.length > 1 ? new Set([...h, menu.column]) : h)); setMenu(null); }}>{t("table.hide")}</button></li>
          <li role="none"><button type="button" role="menuitem" onClick={() => { setFrozen(visible.indexOf(menu.column) + 1); setMenu(null); }}>{t("table.freeze")}</button></li>
          {frozen ? <li role="none"><button type="button" role="menuitem" onClick={() => { setFrozen(0); setMenu(null); }}>{t("table.unfreeze")}</button></li> : null}
          {headerActions.map((a) => (
            <li key={a.id} role="none"><button type="button" role="menuitem" data-testid={`${testId}-action-${a.id}`} onClick={() => { onHeaderAction?.(a.id, menu.column); setMenu(null); }}>
              {a.label}
            </button></li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
