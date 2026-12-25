/**
 * Data workspace page `#/data/datasets` (UI plan U5). It becomes the "Datasets" tab of the merged Data page
 * in the MVP plan (M2, 4.4) unchanged.
 * 1. Datasets panel: list, rename, duplicate, delete, download CSV (export options), set active,
 *    compare schema, origin / lineage line.
 * 2. Version timeline: versions with the script and step that made them; view, compare two,
 *    download, "start a new script from this version".
 * 3. Profile: summary table, missing values, correlations, class balance, co-missingness; exportable.
 * 4. Multi-dataset composition entry points (open the Script builder pre-filled).
 */
import { useState } from "preact/hooks";
import { workspace, defaultDatasetId, csvExportOptions, renameEntry, duplicateEntry, deleteEntry } from "../../store/workspace";
import { wasm, wasmExports } from "../../store";
import { hrefOf, navigate } from "../../router";
import { setInput } from "../prepare/state";
import { toast } from "../../store/notifications";
import { childrenOf, type DatasetEntry, type Workspace } from "../../../workspace/workspace";
import { datasetToCsv, csvExportProblems, schemaDiff, type CsvExportOptions, type SchemaDiff } from "../../../dataset/csv-export";
import { downloadBlob, downloadName } from "../../download";
import { fileName, markDatasetDownloaded } from "../../download-record";
import { Modal } from "../../components/Modal";
import { DataTable } from "../../components/DataTable";
import { ProfileView } from "./ProfileView";
import { t } from "../../../i18n/translate";
import type { CanonicalDataset } from "../../../dataset/types";

type Tab = "versions" | "profile" | "data";

export function lineageText(ws: Workspace, e: DatasetEntry): string {
  const base = baseLineage(ws, e);
  if (e.needsFixing) return `${base} — ${t("dp.needsFixing.short")}`;
  return e.fixedBy ? `${base} — ${t("data.origin.fixed", { name: e.fixedBy })}` : base;
}

function baseLineage(ws: Workspace, e: DatasetEntry): string {
  const first = e.versions[0]!;
  const when = new Date(first.createdAt).toLocaleString();
  if (e.origin === "import") return t("data.lineage.import", { file: e.importRecord?.source.fileName ?? e.name, when });
  const parent = e.lineage.parentId ? (ws.datasets.get(e.lineage.parentId)?.name ?? e.lineage.parentId) : "?";
  const step = e.lineage.stepIndex !== null ? t("data.lineage.step", { n: e.lineage.stepIndex + 1 }) : "";
  if (e.origin === "partition") return t("data.lineage.partition", { part: e.lineage.partition ?? "?", parent, version: e.lineage.parentVersion ?? "?", step });
  return t("data.lineage.derived", { parent, version: e.lineage.parentVersion ?? "?", step });
}

function versionOf(e: DatasetEntry, v: number): CanonicalDataset {
  return (e.versions.find((x) => x.version === v) ?? e.versions[e.versions.length - 1]!).dataset;
}

/**
 * The CSV format a dataset downloads in: the one SpinoML learned when it scanned the file
 * (separator, decimal mark), followed through the datasets it was made from; the Settings' CSV
 * format otherwise and for everything a scan does not tell.
 */
export function scannedCsvOptions(ws: Workspace, entry: DatasetEntry, base: CsvExportOptions): CsvExportOptions {
  let e: DatasetEntry | undefined = entry;
  const seen = new Set<string>();
  while (e && !e.importRecord && e.lineage.parentId && !seen.has(e.id)) {
    seen.add(e.id);
    e = ws.datasets.get(e.lineage.parentId);
  }
  const s = e?.importRecord?.settings;
  if (!s) return base;
  const separator = ([",", ";", "\t", "|"] as const).find((x) => x === s.separator) ?? base.separator;
  const decimal = s.decimal === "," || s.decimal === "." ? s.decimal : base.decimal;
  // A comma cannot be both: the scanned separator wins, the decimal mark falls back to a point.
  return { ...base, separator, decimal: separator === "," && decimal === "," ? "." : decimal };
}

export function downloadDatasetCsv(name: string, ds: CanonicalDataset, opts: CsvExportOptions): void {
  try {
    const csv = datasetToCsv(ds, opts);
    downloadBlob(fileName({ type: "dataset", subject: name, detail: `v${ds.version}`, ext: "csv" }), csv, "text/csv;charset=utf-8");
    void markDatasetDownloaded(ds.fingerprint);
  } catch (err) {
    toast((err as Error).message, "error");
  }
}

export function DataPage() {
  const ws = workspace.value;
  const [selected, setSelected] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("profile");
  const [viewVersion, setViewVersion] = useState<number | null>(null);
  const [renaming, setRenaming] = useState<{ id: string; text: string } | null>(null);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [compare, setCompare] = useState<{ a: string; b: string } | null>(null);

  if (!ws.order.length) {
    return (
      <section class="page data-page" data-testid="data-page">
        <h1>{t("data.title")}</h1>
        <p class="lead">{t("data.empty")}</p>
        <button type="button" class="primary" data-testid="data-go-import" onClick={() => navigate("import")}>
          {t("data.goImport")}
        </button>
      </section>
    );
  }

  const selId = selected && ws.datasets.has(selected) ? selected : (defaultDatasetId(ws) ?? ws.order[0]!);
  const sel = ws.datasets.get(selId)!;
  const shownVersion = viewVersion !== null && sel.versions.some((v) => v.version === viewVersion) ? viewVersion : sel.activeVersion;
  const opts = csvExportOptions.value;

  const doRename = () => {
    if (!renaming) return;
    try {
      renameEntry(renaming.id, renaming.text);
      setRenaming(null);
    } catch (err) {
      toast((err as Error).message, "error");
    }
  };
  const deleting = confirmDelete ? ws.datasets.get(confirmDelete) : null;
  const kids = confirmDelete ? childrenOf(ws, confirmDelete) : [];

  return (
    <section class="page data-page" data-testid="data-page">
      <h1>{t("data.title")}</h1>
      <p class="lead">{t("data.lead")}</p>

      <div class="table-scroll">
        <table class="dataset-list data-panel" data-testid="data-panel">
          <thead>
            <tr>
              <th scope="col">{t("data.list.name")}</th>
              <th scope="col">{t("data.list.origin")}</th>
              <th scope="col">{t("data.list.versions")}</th>
              <th scope="col">{t("data.list.size")}</th>
              <th scope="col">{t("data.list.actions")}</th>
            </tr>
          </thead>
          <tbody>
            {ws.order.map((id) => {
              const e = ws.datasets.get(id)!;
              const ds = versionOf(e, e.activeVersion);
              return (
                <tr key={id} data-testid={`data-row-${id}`}>
                  <td>
                    {renaming?.id === id ? (
                      <form
                        class="inline-form"
                        onSubmit={(ev) => {
                          ev.preventDefault();
                          doRename();
                        }}
                      >
                        <input type="text" aria-label={t("data.rename")} value={renaming.text} data-testid={`data-rename-input-${id}`} onInput={(ev) => setRenaming({ id, text: (ev.currentTarget as HTMLInputElement).value })} />
                        <button type="submit" data-testid={`data-rename-ok-${id}`}>
                          {t("common.ok")}
                        </button>
                        <button type="button" onClick={() => setRenaming(null)}>
                          {t("common.cancel")}
                        </button>
                      </form>
                    ) : (
                      <span class="data-name">{e.name}</span>
                    )}
                  </td>
                  <td class="hint">{lineageText(ws, e)}</td>
                  <td>{t("data.versionOf", { v: e.activeVersion, n: e.versions.length })}</td>
                  <td>{t("data.list.rowsCols", { rows: ds.rowIds.length, cols: ds.columns.length })}</td>
                  <td class="data-actions">
                    <button type="button" class="header-btn" data-testid={`data-rename-${id}`} onClick={() => setRenaming({ id, text: e.name })}>
                      {t("data.rename")}
                    </button>
                    <button
                      type="button"
                      class="header-btn"
                      data-testid={`data-duplicate-${id}`}
                      onClick={() =>
                        void duplicateEntry(id).then(
                          (nid) => toast(t("data.duplicated", { name: workspace.value.datasets.get(nid)?.name ?? nid }), "success"),
                          (err) => toast((err as Error).message, "error"),
                        )
                      }
                    >
                      {t("data.duplicate")}
                    </button>
                    <button type="button" class="header-btn" data-testid={`data-download-${id}`} onClick={() => downloadDatasetCsv(e.name, ds, scannedCsvOptions(ws, e, opts))}>
                      {t("data.downloadCsv")}
                    </button>
                    <button type="button" class="header-btn danger" data-testid={`data-delete-${id}`} onClick={() => setConfirmDelete(id)}>
                      {t("data.delete")}
                    </button>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <div class="data-tools">
        {ws.order.length > 1 ? (
          <button type="button" class="link-btn" data-testid="data-compare" onClick={() => setCompare({ a: ws.order[0]!, b: ws.order[1]! })}>
            {t("data.compare.title")}
          </button>
        ) : null}
      </div>
      {compare ? <CompareSchemas ws={ws} value={compare} onChange={setCompare} onClose={() => setCompare(null)} /> : null}

      <p class="hint" data-testid="data-compose-note">
        {t("data.compose.goPrepare")}{" "}
        <a href={hrefOf("prepare")} data-testid="data-compose-link">
          {t("data.compose.prepareLink")}
        </a>{" "}
        ;)
      </p>

      <section class="data-detail" aria-label={t("data.detail.label")}>
        <select
          class="data-detail-select"
          aria-label={t("data.detail.label")}
          data-testid="data-detail-select"
          value={selId}
          onChange={(ev) => {
            setSelected((ev.currentTarget as HTMLSelectElement).value);
            setViewVersion(null);
          }}
        >
          {ws.order.map((id) => (
            <option key={id} value={id}>
              {ws.datasets.get(id)!.name}
            </option>
          ))}
        </select>
        <div class="tabs" role="tablist">
          {(["versions", "profile", "data"] as const).map((k) => (
            <button key={k} type="button" role="tab" aria-selected={tab === k} class="tab" data-testid={`data-tab-${k}`} onClick={() => setTab(k)}>
              {t(`data.tab.${k}`)}
            </button>
          ))}
        </div>
        {tab === "versions" ? (
          <VersionTimeline
            entry={sel}
            onView={(v) => {
              setViewVersion(v);
              setTab("data");
            }}
            onDownload={(v) => downloadDatasetCsv(sel.name, versionOf(sel, v), scannedCsvOptions(ws, sel, opts))}
            onStartScript={(v) => {
              setInput(sel.id, v);
              navigate("prepare");
              toast(t("data.version.startedFrom", { name: sel.name, v }), "info");
            }}
          />
        ) : null}
        {tab === "profile" ? (wasm.value?.ok ? <ProfileView entry={sel} dataset={versionOf(sel, shownVersion)} exports={wasmExports()!} /> : <p class="hint">{t("data.engineNeeded")}</p>) : null}
        {tab === "data" ? (
          <>
            <p class="hint">{t("data.viewing", { v: shownVersion })}</p>
            <DataTable dataset={versionOf(sel, shownVersion)} exports={wasm.value?.ok ? wasmExports() : null} testId="data-table" />
          </>
        ) : null}
      </section>

      {deleting ? (
        <Modal
          title={t("data.deleteTitle", { name: deleting.name })}
          onClose={() => setConfirmDelete(null)}
          testId="data-delete-dialog"
          actions={
            <>
              <button type="button" class="danger" data-testid="data-delete-confirm" onClick={() => {
                try {
                  deleteEntry(deleting.id, kids.length > 0);
                  toast(t("data.deleted", { name: deleting.name }), "success");
                } catch (err) {
                  toast((err as Error).message, "error");
                }
                setConfirmDelete(null);
              }}>
                {t("data.delete")}
              </button>
              <button type="button" onClick={() => setConfirmDelete(null)}>
                {t("common.cancel")}
              </button>
            </>
          }
        >
          <p>{t("data.deleteBody", { versions: deleting.versions.length })}</p>
          {kids.length ? <p class="status-warn">{t("data.deleteKids", { names: kids.map((k) => ws.datasets.get(k)?.name ?? k).join(", ") })}</p> : null}
        </Modal>
      ) : null}
    </section>
  );
}

export function ExportOptions({ value, onChange }: { value: CsvExportOptions; onChange(o: CsvExportOptions): void }) {
  const problems = csvExportProblems(value);
  const set = <K extends keyof CsvExportOptions>(k: K, v: CsvExportOptions[K]) => onChange({ ...value, [k]: v });
  return (
    <fieldset class="export-options" data-testid="export-options">
      <legend>{t("data.export.title")}</legend>
      <label>
        {t("data.export.separator")}{" "}
        <select value={value.separator} data-testid="export-separator" onChange={(e) => set("separator", (e.currentTarget as HTMLSelectElement).value as CsvExportOptions["separator"])}>
          <option value=",">{t("data.export.sep.comma")}</option>
          <option value=";">{t("data.export.sep.semicolon")}</option>
          <option value={"\t"}>{t("data.export.sep.tab")}</option>
          <option value="|">{t("data.export.sep.pipe")}</option>
        </select>
      </label>
      <label>
        {t("data.export.decimal")}{" "}
        <select value={value.decimal} data-testid="export-decimal" onChange={(e) => set("decimal", (e.currentTarget as HTMLSelectElement).value as "." | ",")}>
          <option value=".">{t("data.export.dec.point")}</option>
          <option value=",">{t("data.export.dec.comma")}</option>
        </select>
      </label>
      <label>
        {t("data.export.na")}{" "}
        <input type="text" value={value.naToken} placeholder={t("data.export.naEmpty")} data-testid="export-na" onInput={(e) => set("naToken", (e.currentTarget as HTMLInputElement).value)} />
      </label>
      <label class="param-check">
        <input type="checkbox" checked={value.includeRowIds} onChange={(e) => set("includeRowIds", (e.currentTarget as HTMLInputElement).checked)} />
        {t("data.export.rowIds")}
      </label>
      <label class="param-check">
        <input type="checkbox" checked={value.bom} onChange={(e) => set("bom", (e.currentTarget as HTMLInputElement).checked)} />
        {t("data.export.bom")}
      </label>
      <label class="param-check">
        <input type="checkbox" checked={value.lineEnding === "\r\n"} onChange={(e) => set("lineEnding", (e.currentTarget as HTMLInputElement).checked ? "\r\n" : "\n")} />
        {t("data.export.crlf")}
      </label>
      {problems.map((p) => (
        <p key={p} class="status-err">
          {p}
        </p>
      ))}
    </fieldset>
  );
}

export function SchemaDiffView({ diff, labelA, labelB }: { diff: SchemaDiff; labelA: string; labelB: string }) {
  const none = !diff.onlyA.length && !diff.onlyB.length && !diff.typeChanged.length;
  return (
    <div class="schema-diff" data-testid="schema-diff">
      <p>{t("data.diff.rows", { a: labelA, b: labelB, ra: diff.rowsA, rb: diff.rowsB })}</p>
      {none ? <p class="status-ok">{t("data.diff.same", { n: diff.same.length })}</p> : null}
      {diff.onlyA.length ? <p>{t("data.diff.only", { name: labelA, cols: diff.onlyA.join(", ") })}</p> : null}
      {diff.onlyB.length ? <p>{t("data.diff.only", { name: labelB, cols: diff.onlyB.join(", ") })}</p> : null}
      {diff.typeChanged.length ? <p>{t("data.diff.types", { cols: diff.typeChanged.map((c) => `${c.name} (${c.a} → ${c.b})`).join(", ") })}</p> : null}
    </div>
  );
}

function CompareSchemas({ ws, value, onChange, onClose }: { ws: Workspace; value: { a: string; b: string }; onChange(v: { a: string; b: string }): void; onClose(): void }) {
  const a = ws.datasets.get(value.a);
  const b = ws.datasets.get(value.b);
  const pick = (k: "a" | "b") => (
    <select value={value[k]} data-testid={`compare-${k}`} onChange={(e) => onChange({ ...value, [k]: (e.currentTarget as HTMLSelectElement).value })}>
      {ws.order.map((id) => (
        <option key={id} value={id}>
          {ws.datasets.get(id)!.name}
        </option>
      ))}
    </select>
  );
  return (
    <fieldset class="data-compare" data-testid="data-compare-panel">
      <legend>{t("data.compare.title")}</legend>
      {pick("a")} ↔ {pick("b")}{" "}
      <button type="button" class="link-btn" onClick={onClose}>
        {t("common.close")}
      </button>
      {a && b ? <SchemaDiffView diff={schemaDiff(versionOf(a, a.activeVersion), versionOf(b, b.activeVersion))} labelA={a.name} labelB={b.name} /> : null}
    </fieldset>
  );
}

function VersionTimeline({ entry, onView, onDownload, onStartScript }: { entry: DatasetEntry; onView(v: number): void; onDownload(v: number): void; onStartScript(v: number): void }) {
  const [cmp, setCmp] = useState<number[]>([]);
  const pair = cmp.length === 2 ? ([...cmp].sort((x, y) => x - y) as [number, number]) : null;
  return (
    <div class="version-timeline" data-testid="version-timeline">
      <p class="hint">{t("data.version.help")}</p>
      <ol class="timeline">
        {entry.versions.map((v) => {
          const isLatest = v.version === entry.activeVersion;
          return (
            <li key={v.version} class={isLatest ? "is-latest" : ""} data-testid={`version-${v.version}`}>
              <div class="timeline-head">
                <strong>{t("data.version.label", { v: v.version })}</strong>
                {isLatest ? <span class="badge badge-ok">{t("data.version.latest")}</span> : null}
                <span class="hint">{new Date(v.createdAt).toLocaleString()}</span>
              </div>
              <div class="hint">
                {v.note ? v.note : v.version === entry.versions[0]!.version ? t(entry.origin === "import" ? "data.version.imported" : "data.version.created") : t("data.version.step")}
                {v.scriptId ? ` · ${t("data.version.script", { id: v.scriptId, step: v.stepIndex !== null && v.stepIndex !== undefined ? v.stepIndex + 1 : "?" })}` : ""}
                {" · "}
                {t("data.list.rowsCols", { rows: v.dataset.rowIds.length, cols: v.dataset.columns.length })}
                {" · "}
                <code title={v.dataset.fingerprint}>{v.dataset.fingerprint.slice(0, 12)}</code>
              </div>
              <div class="timeline-actions">
                <label class="param-check">
                  <input
                    type="checkbox"
                    checked={cmp.includes(v.version)}
                    data-testid={`version-compare-${v.version}`}
                    onChange={() => setCmp(cmp.includes(v.version) ? cmp.filter((x) => x !== v.version) : [...cmp, v.version].slice(-2))}
                  />
                  {t("data.version.compare")}
                </label>
                <button type="button" class="link-btn" data-testid={`version-view-${v.version}`} onClick={() => onView(v.version)}>
                  {t("data.version.view")}
                </button>
                <button type="button" class="link-btn" data-testid={`version-download-${v.version}`} onClick={() => onDownload(v.version)}>
                  {t("data.downloadCsv")}
                </button>
                <button type="button" class="link-btn" data-testid={`version-start-${v.version}`} onClick={() => onStartScript(v.version)}>
                  {t("data.version.start")}
                </button>
              </div>
            </li>
          );
        })}
      </ol>
      {pair ? <SchemaDiffView diff={schemaDiff(versionOf(entry, pair[0]), versionOf(entry, pair[1]))} labelA={t("data.version.label", { v: pair[0] })} labelB={t("data.version.label", { v: pair[1] })} /> : null}
    </div>
  );
}
