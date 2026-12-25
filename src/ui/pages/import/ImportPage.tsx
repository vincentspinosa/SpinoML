/**
 * Import page `#/data/import` (UI plan U6; Plan MVP Improvement §2.7): choose a file → it is
 * scanned and, when the scan succeeds, imported into the session at once. The scan results come
 * first (what failed, what is uncertain, then what was detected with confidence); every change
 * scans again and updates the session's dataset. Every option starts on automatic detection; an
 * ambiguous detection keeps its best guess, highlighted (MVP decision D4). Columns and rows are
 * never removed here: that is Preprocessing's job (ID columns are reported, D6).
 */
import { fixDatasetId } from "../fix/state";
import * as trainState from "../train/state";
import { returnToTrain } from "../train/state";
import * as sb from "../prepare/state";
import { useEffect, useState } from "preact/hooks";
import {
  columnChoices,
  draft,
  importFile,
  lastCommitted,
  outcome,
  resetImport,
  scanError,
  scanNow,
  scanning,
  selectFile,
  setColumnChoice,
  setDraft,
  setTypeOverride,
  typeOverrides,
  selectFiles,
  files,
  currentKey,
  switchFile,
  applyToSameHeader,
  headerOf,
  currentFile,
  numericChoices,
  setNumericRule,
  reconfirm,
  nameConflict,
} from "./state";
import { Modal } from "../../components/Modal";
import { ruleFor, type NumericRule } from "./run-import";
import { sameHeader } from "./memory";
import { choiceProblems, naProposals, sampleValues, type ImportDraftSettings } from "./run-import";
import { AutomationField, type AutomationValue, type Detected } from "../../components/AutomationField";
import { ResultCard } from "../../components/ResultCard";
import { DataTable } from "../../components/DataTable";
import { workspace, csvExportOptions } from "../../store/workspace";
import { wasm, wasmExports } from "../../store";
import { hrefOf, navigate } from "../../router";
import { toast } from "../../store/notifications";
import { pendingFile } from "../../shell/files";
import { downloadDatasetCsv } from "../data/DataPage";
import { returnToPredict, dataDatasetId } from "../predict/state";
import { IMPORT_ENCODINGS, type ImportEncoding } from "../../../preprocessing/import/encoding";
import { DATE_FORMATS, type DateFormatId } from "../../../preprocessing/import/dates";
import type { DecimalMark, ThousandsSeparator } from "../../../preprocessing/import/number-format";
import type { StoredColumnType } from "../../../dataset/types";
import { t } from "../../../i18n/translate";

const TYPES: StoredColumnType[] = ["Integer", "Float", "Boolean", "Categorical", "Text", "Date", "Datetime"];
const SEPARATORS: Array<{ value: string; label: string }> = [
  { value: ",", label: t("imp.sep.comma") },
  { value: ";", label: t("imp.sep.semicolon") },
  { value: "\t", label: t("imp.sep.tab") },
  { value: "|", label: t("imp.sep.pipe") },
  { value: " ", label: t("imp.sep.space") },
];
const THOUSANDS: Array<{ value: ThousandsSeparator; label: string }> = [
  { value: null, label: t("imp.thousands.none") },
  { value: ",", label: t("imp.thousands.comma") },
  { value: ".", label: t("imp.thousands.point") },
  { value: " ", label: t("imp.thousands.space") },
  { value: "'", label: t("imp.thousands.apostrophe") },
];

function det<T>(d: { value: T; confidence: number; evidence: string } | undefined): Detected<T> | null {
  return d ? { value: d.value, confidence: d.confidence, evidence: d.evidence } : null;
}

type FormatField = "encoding" | "separator" | "header" | "decimal" | "thousands";
const FORMAT_FIELDS: FormatField[] = ["encoding", "separator", "header", "decimal", "thousands"];
type ImportDetections = import("../../../preprocessing/import/settings").ImportDetections;

/** A detection below this confidence is reported as uncertain. */
const SURE = 1;

/** One scan finding's status: what needs the user's attention first. */
export function fieldStatus(d: ImportDraftSettings, detections: ImportDetections | null, k: FormatField): "notFound" | "uncertain" | "confident" | "manual" {
  if (d[k].mode === "manual") return "manual";
  const x = detections?.[k];
  if (!x) return k === "thousands" ? "confident" : "notFound";
  return x.confidence < SURE ? "uncertain" : "confident";
}

const RANK = { notFound: 0, uncertain: 1, confident: 2, manual: 3 } as const;
function ORDERED_FIELDS(d: ImportDraftSettings, detections: ImportDetections | null): FormatField[] {
  return [...FORMAT_FIELDS].sort((a, b) => RANK[fieldStatus(d, detections, a)] - RANK[fieldStatus(d, detections, b)]);
}

/** Scan results by kind (the summary line): not found, errors, uncertain, detected with confidence. */
export function scanCounts(out: NonNullable<typeof outcome.value>, d: ImportDraftSettings): { notFound: number; errors: number; uncertain: number; confident: number } {
  const c = { notFound: 0, errors: 0, uncertain: 0, confident: 0 };
  if (!out.base.ok) {
    c.errors = out.base.errors.length;
    return c;
  }
  const det = out.base.detections;
  for (const k of FORMAT_FIELDS) {
    const st = fieldStatus(d, det, k);
    if (st === "notFound") c.notFound++;
    else if (st === "uncertain") c.uncertain++;
    else if (st === "confident") c.confident++;
  }
  for (const x of [...Object.values(det.numericAffixes), ...Object.values(det.booleanTokens)]) {
    if (x.confidence < SURE) c.uncertain++;
    else c.confident++;
  }
  c.uncertain += out.base.commit.warnings.length;
  // Each column's type is a finding too.
  c.confident += out.base.commit.inferences.length;
  if (out.final && !out.final.ok) c.errors += out.final.errors.length;
  return c;
}

/** Why a scan failed, in a line. */
function failureReasons(): string[] {
  const out = outcome.value;
  const err = scanError.value;
  if (err) return [cleanError(err)];
  if (!out) return [];
  if (!out.base.ok) return out.base.errors.map(cleanError);
  if (out.final && !out.final.ok) return out.final.errors.map(cleanError);
  return [];
}

/** Above the two columns: running, then the results summary and what happened to the session. */
/**
 * Opening or closing "Preview the dataset" must not move the page: the summary stays where it was
 * on screen (closing near the bottom of the page keeps the page's height, so the browser does not
 * scroll it up).
 */
function keepPlace(e: MouseEvent): void {
  const summary = e.currentTarget as HTMLElement;
  const details = summary.parentElement as HTMLDetailsElement | null;
  const page = summary.closest(".page") as HTMLElement | null;
  const before = summary.getBoundingClientRect().top;
  if (details?.open && page) page.style.minHeight = `${page.offsetHeight}px`;
  requestAnimationFrame(() => {
    const after = summary.getBoundingClientRect().top;
    if (after !== before) window.scrollBy(0, after - before);
  });
}

function ScanStatus() {
  const f = currentFile.value;
  const out = outcome.value;
  if (!f || (!out && !f.scanning && !scanError.value)) return null;
  const running = f.scanning || !!out?.partial;
  const reasons = running ? [] : failureReasons();
  const failed = !running && reasons.length > 0;
  const counts = out && !running ? scanCounts(out, draft.value) : null;
  const parts = counts
    ? [
        counts.notFound ? t("imp.st.notFound", { n: counts.notFound }) : "",
        counts.errors ? t("imp.st.errors", { n: counts.errors }) : "",
        counts.uncertain ? t("imp.st.uncertain", { n: counts.uncertain }) : "",
        counts.confident ? t("imp.st.confident", { n: counts.confident }) : "",
      ].filter(Boolean)
    : [];
  return (
    <div class="scan-status" data-testid="scan-status" aria-live="polite">
      {running ? (
        <p class="status-info" data-testid="scan-running">
          {t("imp.st.running")}
        </p>
      ) : parts.length ? (
        <p data-testid="scan-summary">{`${t("imp.st.summary")} ${parts.join(" ")}`}</p>
      ) : null}
      {!running && !failed && f.committedId && !workspace.value.datasets.get(f.committedId)?.needsFixing ? (
        <p class="status-ok scan-success" data-testid="scan-success">
          {f.imports > 1 ? t("imp.st.updated") : t("imp.st.imported")} {t("imp.st.review")} <a href={hrefOf("prepare")} data-testid="scan-success-prepare">{t("imp.st.prepareLink")}</a>
          {t("imp.st.reviewEnd")}
        </p>
      ) : null}
      {failed ? (
        <p class="status-err" data-testid="scan-failed">
          {t("imp.st.failed", { reasons: reasons.map((r) => r.replace(/\.+$/, "")).join("; ") })}
          {f.failures > 1 ? (
            <>
              {` ${t("imp.st.failedAgain")} `}
              {t("imp.st.orFix")} <a href={hrefOf("fix")}>{t("nav.fix")}</a>.
            </>
          ) : null}
        </p>
      ) : null}
      {failed && f.committedId && workspace.value.datasets.get(f.committedId)?.needsFixing ? (
        <p class="status-err" data-testid="scan-needs-fixing">
          {t("imp.st.breaking")}{" "}
          <a href={hrefOf("fix")} data-testid="scan-fix-link" onClick={() => (fixDatasetId.value = f.committedId)}>
            {t("imp.st.fixLink")}
          </a>
        </p>
      ) : null}
      {!running && !failed && f.committedId ? (
        <p class="hint" data-testid="scan-auto-update">
          {t("imp.st.autoUpdate")}
        </p>
      ) : null}
    </div>
  );
}

/** A chosen file whose name is already in the session. */
function NameConflictDialog() {
  const c = nameConflict.value;
  if (!c) return null;
  return (
    <Modal
      title={c.name}
      onClose={() => c.answer("cancel")}
      testId="imp-name-conflict"
      actions={
        <>
          <button type="button" class="primary" data-testid="imp-name-number" onClick={() => c.answer("number")}>
            {t("imp.nc.number")}
          </button>
          <button type="button" data-testid="imp-name-replace" onClick={() => c.answer("replace")}>
            {t("imp.nc.replace")}
          </button>
          <button type="button" data-testid="imp-name-cancel" onClick={() => c.answer("cancel")}>
            {t("imp.nc.cancel")}
          </button>
        </>
      }
    >
      <p>{t("imp.nc.body")}</p>
    </Modal>
  );
}

/** Open Preprocessing on this dataset (a script with steps keeps its own dataset). */
function prepareWith(id: string): void {
  const entry = workspace.value.datasets.get(id);
  if (entry && !sb.script.value.steps.length) sb.setInput(entry.id, entry.activeVersion);
  navigate("prepare");
}

export function ImportPage() {
  // A file dropped anywhere in the app (shell drop overlay) lands here.
  useEffect(() => {
    const p = pendingFile.value;
    if (p && p.route === "import") {
      pendingFile.value = null;
      void selectFile(p.file).then(() => toast(t("shell.drop.opened", { name: p.file.name }), "success"));
    }
  }, [pendingFile.value]);

  const f = importFile.value;
  const out = outcome.value;
  const d = draft.value;
  const committed = lastCommitted.value;

  return (
    <section class="page import-page" data-testid="import-page">
      <h1>{t("imp.title")}</h1>
      <div class="import-file">
        <label class="file-pick">
          <span>{t("imp.choose")}</span>
          <input
            type="file"
            accept=".csv,.tsv,.tab,.txt,text/csv,text/plain"
            multiple
            data-testid="csv-file"
            onChange={(e) => {
              const list = [...((e.currentTarget as HTMLInputElement).files ?? [])];
              if (list.length) void selectFiles(list);
            }}
          />
        </label>
        {f ? (
          <p class="import-current" data-testid="import-current">
            {t("imp.current", { name: f.name, size: formatBytes(f.bytes.length) })}{" "}
            <button type="button" class="header-btn" data-testid="scan-dataset" disabled={scanning.value} onClick={() => void scanNow()}>
              {t("imp.rescan")}
            </button>{" "}
            <button type="button" class="link-btn" data-testid="import-reset" onClick={resetImport}>
              {t("imp.reset")}
            </button>
            {committed ? (
              <>
                {" "}
                <a href={hrefOf("prepare")} class="header-btn switch-btn" data-testid="imp-switch-prep-scan">
                  {t("data.switchToPrepare")}
                </a>
              </>
            ) : null}
          </p>
        ) : null}
        {scanning.value ? (
          <p class="status-info" role="status" data-testid="import-scanning">
            {currentFile.value?.stage ? `${t("imp.scanning")} ${currentFile.value.stage}` : t("imp.scanning")}
          </p>
        ) : null}
        {out?.partial ? (
          <p class="status-warn" role="status" data-testid="import-partial">
            {t("imp.partial", { rows: out.partial.rows })}
          </p>
        ) : null}
        {scanError.value ? <p class="status-err">{scanError.value}</p> : null}
      </div>

      {files.value.length > 1 ? <FileCards /> : null}
      <ReappliedBanner />
      <ScanStatus />
      <NameConflictDialog />

      {f && out ? (
        <div class="import-grid">
          <OptionsPanel draft={d} detections={out.base.ok ? out.base.detections : null} ragged={out.base.ok ? out.base.scan.diagnostics.raggedRows.length : (out.base.scan?.diagnostics.raggedRows.length ?? 0)} />
          <div class="import-main">
            {!out.base.ok ? (
              <ResultCard title={t("imp.failed")} status="error" testId="import-failed">
                {out.base.errors.map((e) => (
                  <p key={e}>{e}</p>
                ))}
              </ResultCard>
            ) : (
              <>
                <Findings />
                <NumericIssues />
                <ColumnsTable />
              </>
            )}
          </div>
        </div>
      ) : null}

      {committed ? (
        <ResultCard
          title={t("imp.committed", { name: committed.name })}
          status={committed.warnings.length ? "warning" : "success"}
          testId="commit-ok"
          facts={[
            { label: t("imp.fact.rows"), value: String(committed.dataset.rowIds.length) },
            { label: t("imp.fact.columns"), value: String(committed.dataset.columns.length) },
          ]}
          actions={
            <>
              {returnToTrain.value ? (
                <>
                  <button
                    type="button"
                    class="primary"
                    data-testid="import-back-train"
                    onClick={() => {
                      if (returnToTrain.value === "validation") {
                        trainState.validationMode.value = "dataset";
                        trainState.validationDatasetId.value = committed.id;
                      } else trainState.trainDatasetId.value = committed.id;
                      returnToTrain.value = null;
                      navigate("train");
                    }}
                  >
                    {t("imp.backTrain")}
                  </button>{" "}
                </>
              ) : null}
              {returnToPredict.value ? (
                <>
                  <button
                    type="button"
                    class="primary"
                    data-testid="import-back-predict"
                    onClick={() => {
                      dataDatasetId.value = committed.id;
                      returnToPredict.value = false;
                      navigate("predict");
                    }}
                  >
                    {t("imp.backPredict")}
                  </button>{" "}
                </>
              ) : null}
              <button type="button" class={returnToPredict.value ? "header-btn" : "primary"} data-testid="import-go-prepare" onClick={() => prepareWith(committed.id)}>
                {t("imp.goPrepare")}
              </button>{" "}
              <button type="button" class="header-btn" data-testid="import-go-data" onClick={() => navigate("data")}>
                {t("imp.goData")}
              </button>{" "}
              <button type="button" class="header-btn" data-testid="import-download-clean" onClick={() => downloadDatasetCsv(committed.name, committed.dataset, csvExportOptions.value)}>
                {t("imp.downloadClean")}
              </button>
            </>
          }
        >
          <ul class="commit-types" data-testid="commit-types">
            {committed.dataset.columns.map((c) => (
              <li key={c.meta.id}>
                {c.meta.name}: {c.meta.storedType}
              </li>
            ))}
          </ul>
          {committed.warnings.map((w) => (
            <p key={w} class="status-warn">
              {w}
            </p>
          ))}
          <CommitFixes />
        </ResultCard>
      ) : null}
      {committed ? (
        <p class="switch-bottom">
          <a href={hrefOf("prepare")} class="primary-link" data-testid="imp-switch-prep-bottom">
            {t("data.switchToPrepare")}
          </a>
        </p>
      ) : null}
    </section>
  );
}

/** Engine messages carry requirement codes such as (P-05): they stay out of the page text. */
function cleanError(e: string): string {
  return e.replace(/\s*\((?:[A-Z]+-\d+(?:\s*\/\s*)?)+\)/g, "");
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

/** Fix links of the summary card (2.14): missing values, likely ID columns. */
function CommitFixes() {
  const c = lastCommitted.value;
  if (!c) return null;
  const missing = c.dataset.columns.filter((col) => col.valid.some((v) => !v)).map((col) => col.meta.name);
  if (!missing.length && !c.likelyIds.length) return null;
  return (
    <ul class="commit-fixes" data-testid="commit-fixes">
      {missing.length ? (
        <li>
          {t("imp.fix.missing", { cols: missing.join(", ") })}{" "}
          <button type="button" class="link-btn" onClick={() => prepareWith(c.id)}>
            {t("imp.fix.missingLink")}
          </button>
        </li>
      ) : null}
      {c.likelyIds.length ? (
        <li>
          {t("imp.fix.ids", { cols: c.likelyIds.join(", ") })}{" "}
          <button
            type="button"
            class="link-btn"
            data-testid="imp-fix-ids"
            onClick={() => {
              // A "Delete ID column" step pre-filled with the flagged column's index [D6].
              const entry = workspace.value.datasets.get(c.id);
              if (entry) {
                const cur = sb.scriptInput.value;
                if (sb.script.value.steps.length && cur && cur.entry.id !== entry.id) sb.newEmptyScript();
                sb.setInput(entry.id, entry.activeVersion);
                sb.addStep("drop_column_by_index", { at: 0 });
              }
              navigate("prepare");
            }}
          >
            {t("imp.fix.idsLink")}
          </button>
        </li>
      ) : null}
    </ul>
  );
}

function OptionsPanel({ draft: d, detections, ragged }: { draft: ImportDraftSettings; detections: import("../../../preprocessing/import/settings").ImportDetections | null; ragged: number }) {
  const field = <K extends "encoding" | "separator" | "header" | "decimal" | "thousands">(k: K, label: string, options: Array<{ value: NonNullable<ImportDraftSettings[K]["value"]> | null; label: string }>) => (
    <AutomationField
      label={label}
      detection={det(detections?.[k] as never)}
      options={options as never}
      state={d[k] as AutomationValue<never>}
      onChange={(v) => setDraft({ [k]: v } as Partial<ImportDraftSettings>)}
      ambiguity="best-guess"
      testId={`imp-${k}`}
    />
  );
  const raggedBox = (
    <fieldset class="import-ragged" data-testid="imp-ragged">
          <legend>{t("imp.ragged", { n: ragged })}</legend>
          <label class="param-check">
            <input type="radio" name="ragged" checked={d.raggedPolicy === "pad_missing"} onChange={() => setDraft({ raggedPolicy: "pad_missing" })} />
            {t("imp.ragged.pad")}
          </label>
          <label class="param-check">
            <input type="radio" name="ragged" checked={d.raggedPolicy === "reject"} data-testid="imp-ragged-reject" onChange={() => setDraft({ raggedPolicy: "reject" })} />
            {t("imp.ragged.reject")}
          </label>
        </fieldset>
  );
  return (
    <aside class="import-options" data-testid="import-options" aria-label={t("imp.options")}>
      <h2>{t("imp.options")}</h2>
      {ragged ? raggedBox : null}
      {/* What needs attention first: not found, then uncertain, then detected with confidence, then set by you. */}
      {ORDERED_FIELDS(d, detections).map((k) =>
        k === "encoding"
          ? field("encoding", t("imp.encoding"), IMPORT_ENCODINGS.map((e) => ({ value: e, label: e })))
          : k === "separator"
            ? field("separator", t("imp.separator"), SEPARATORS)
            : k === "header"
              ? field("header", t("imp.header"), [
                  { value: true, label: t("imp.header.present") },
                  { value: false, label: t("imp.header.absent") },
                ])
              : k === "decimal"
                ? field("decimal", t("imp.decimal"), [
                    { value: ".", label: t("imp.decimal.point") },
                    { value: ",", label: t("imp.decimal.comma") },
                  ])
                : field("thousands", t("imp.thousands"), THOUSANDS),
      )}
      <details class="import-more">
        <summary>{t("imp.more")}</summary>
        <label>
          {t("imp.quote")} <input type="text" maxLength={1} value={d.quoteChar} class="narrow" onInput={(e) => setDraft({ quoteChar: (e.currentTarget as HTMLInputElement).value })} />
        </label>
        <label>
          {t("imp.escape")} <input type="text" maxLength={1} value={d.escapeChar} class="narrow" onInput={(e) => setDraft({ escapeChar: (e.currentTarget as HTMLInputElement).value })} />
        </label>
        <label>
          {t("imp.skipRows")} <input type="number" min={0} step={1} value={d.skipRows} class="narrow" data-testid="imp-skip-rows" onInput={(e) => setDraft({ skipRows: Number((e.currentTarget as HTMLInputElement).value) || 0 })} />
        </label>
        <label>
          {t("imp.skipFooter")} <input type="number" min={0} step={1} value={d.skipFooterRows} class="narrow" onInput={(e) => setDraft({ skipFooterRows: Number((e.currentTarget as HTMLInputElement).value) || 0 })} />
        </label>
        <label>
          {t("imp.comment")} <input type="text" maxLength={3} value={d.commentPrefix} class="narrow" placeholder="#" data-testid="imp-comment" onInput={(e) => setDraft({ commentPrefix: (e.currentTarget as HTMLInputElement).value })} />
        </label>
        <label class="param-check">
          <input type="checkbox" checked={d.trim} onChange={(e) => setDraft({ trim: (e.currentTarget as HTMLInputElement).checked })} />
          {t("imp.trim")}
        </label>
        <label>
          {t("imp.missingTokens")}{" "}
          <input
            type="text"
            value={d.missingTokens.filter((x) => x !== "").join(", ")}
            data-testid="imp-missing-tokens"
            onChange={(e) => setDraft({ missingTokens: ["", ...(e.currentTarget as HTMLInputElement).value.split(",").map((x) => x.trim()).filter(Boolean)] })}
          />
          <span class="hint">{t("imp.missingTokensHelp")}</span>
        </label>
        <label>
          {t("imp.dateFormat")}{" "}
          <select value={d.dateFormat} onChange={(e) => setDraft({ dateFormat: (e.currentTarget as HTMLSelectElement).value as DateFormatId })}>
            {DATE_FORMATS.map((x) => (
              <option key={x} value={x}>
                {x}
              </option>
            ))}
          </select>
        </label>
      </details>
    </aside>
  );
}

function Findings() {
  const out = outcome.value!;
  if (!out.base.ok) return null;
  const scan = out.base.scan;
  const proposals = naProposals(scan, draft.value.missingTokens);
  const dg = scan.diagnostics;
  const ids = out.base.commit.inferences.map((inf, i) => ({ inf, i })).filter((x) => x.inf.identifierLike);
  return (
    <section class="import-findings" data-testid="import-findings" aria-labelledby="imp-findings-title">
      <h2 id="imp-findings-title">{t("imp.findings")}</h2>
      <p>{t("imp.findings.size", { rows: scan.rowCount, cols: scan.columnNames.length })}</p>
      {out.dropped.length ? (
        <div class="status-warn" data-testid="imp-dropped-overrides">
          {t("imp.dropped", { list: out.dropped.map((x) => `${x.name} (${t(`imp.dropped.${x.reason}`)})`).join(", ") })}
        </div>
      ) : null}
      {Object.keys(out.kept).length && out.dropped.length ? <p class="hint">{t("imp.kept", { list: Object.keys(out.kept).join(", ") })}</p> : null}
      {ids.length ? (
        <ul data-testid="imp-likely-ids">
          {ids.map(({ inf, i }) => (
            <li key={inf.columnName}>{t("imp.likelyId", { name: inf.columnName, index: i + 1 })}</li>
          ))}
        </ul>
      ) : null}
      {dg.duplicateHeaders.length ? <p>{t("imp.dupHeaders", { list: dg.duplicateHeaders.map((x) => `${x.original} → ${x.renamed}`).join(", ") })}</p> : null}
      {dg.emptyHeaders.length ? <p>{t("imp.emptyHeaders", { list: dg.emptyHeaders.map((i) => String(i + 1)).join(", ") })}</p> : null}
      {dg.parseErrors.map((e) => (
        <p key={e} class="status-warn">
          {e}
        </p>
      ))}
      {out.base.commit.warnings.map((w) => (
        <p key={w} class="status-warn">
          {w}
        </p>
      ))}
      {proposals.length ? (
        <div class="na-proposals" data-testid="imp-na-proposals">
          <p>{t("imp.na.title")}</p>
          <ul>
            {proposals.slice(0, 8).map((p) => (
              <li key={p.token}>
                <code>{p.token}</code> — {t("imp.na.count", { n: p.count, cols: p.columns.slice(0, 4).join(", ") + (p.columns.length > 4 ? "…" : "") })}{" "}
                <button type="button" class="link-btn" data-testid={`imp-na-add-${p.token}`} onClick={() => setDraft({ missingTokens: [...draft.value.missingTokens, p.token] })}>
                  {t("imp.na.add")}
                </button>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  );
}

function ColumnsTable() {
  const out = outcome.value!;
  const [filter, setFilter] = useState("");
  const [typeFilter, setTypeFilter] = useState<string>("");
  if (!out.base.ok) return null;
  const scan = out.base.scan;
  const infs = out.base.commit.inferences;
  const ov = typeOverrides.value;
  const ch = columnChoices.value;
  const failure = out.final && !out.final.ok ? out.final : null;
  const shown = infs
    .map((inf, i) => ({ inf, i }))
    .filter(({ inf }) => (!filter.trim() || inf.columnName.toLowerCase().includes(filter.trim().toLowerCase())) && (!typeFilter || (ov[inf.columnName]?.type ?? inf.storedType) === typeFilter));
  const problems = choiceProblems(infs.map((x) => x.columnName), ch);
  return (
    <section class="import-columns" aria-labelledby="imp-cols-title">
      <h2 id="imp-cols-title">{t("imp.columns")}</h2>
      <div class="colsel-tools">
        <input type="search" placeholder={t("colsel.search")} aria-label={t("colsel.search")} value={filter} data-testid="imp-col-filter" onInput={(e) => setFilter((e.currentTarget as HTMLInputElement).value)} />
        <select aria-label={t("imp.filterType")} value={typeFilter} onChange={(e) => setTypeFilter((e.currentTarget as HTMLSelectElement).value)}>
          <option value="">{t("imp.allTypes")}</option>
          {TYPES.map((x) => (
            <option key={x} value={x}>
              {x}
            </option>
          ))}
        </select>
        <label>
          {t("imp.bulkType", { n: shown.length })}{" "}
          <select
            value=""
            data-testid="imp-bulk-type"
            onChange={(e) => {
              const ty = (e.currentTarget as HTMLSelectElement).value as StoredColumnType;
              if (!ty) return;
              for (const { inf } of shown) setTypeOverride(inf.columnName, ty, out.inferred.get(inf.columnName) ?? inf.storedType);
              (e.currentTarget as HTMLSelectElement).value = "";
            }}
          >
            <option value="">{t("auto.choose")}</option>
            {TYPES.map((x) => (
              <option key={x} value={x}>
                {x}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div class="table-scroll">
        <table class="infer-table" data-testid="infer-table">
          <thead>
            <tr>
              <th scope="col">{t("imp.col.name")}</th>
              <th scope="col">{t("imp.col.detected")}</th>
              <th scope="col">{t("imp.col.type")}</th>
              <th scope="col">{t("imp.col.samples")}</th>
            </tr>
          </thead>
          <tbody>
            {shown.map(({ inf, i }) => {
              const name = inf.columnName;
              const inferred = out.inferred.get(name) ?? inf.storedType;
              const o = ov[name];
              const c = ch[name] ?? { include: true, rename: name };
              const fails = failure?.failingRows?.[name];
              const temporalish = (o?.type ?? inferred) === "Date" || (o?.type ?? inferred) === "Datetime";
              return (
                <tr key={name} data-testid={`imp-col-${i}`}>
                  <td>
                    <input type="text" value={c.rename} aria-label={t("imp.col.rename", { name })} data-testid={`imp-rename-${i}`} onInput={(e) => setColumnChoice(name, { rename: (e.currentTarget as HTMLInputElement).value })} />
                    {inf.identifierLike ? <span class="badge badge-warn">{t("imp.idBadge")}</span> : null}
                  </td>
                  <td>
                    <span title={inf.rule}>{inferred}</span>
                    {inf.numberFormatApplied ? <span class="badge">{t("imp.formatApplied")}</span> : null}
                  </td>
                  <td>
                    <select value={o?.type ?? inferred} aria-label={t("imp.col.typeOf", { name })} data-testid={`imp-type-${i}`} onChange={(e) => setTypeOverride(name, (e.currentTarget as HTMLSelectElement).value as StoredColumnType, inferred, o?.convertFailuresToMissing ?? false)}>
                      {TYPES.map((x) => (
                        <option key={x} value={x}>
                          {x}
                          {x === inferred ? ` (${t("imp.detected")})` : ""}
                        </option>
                      ))}
                    </select>
                    {o && o.type !== inferred ? <span class="badge">{t("imp.overridden")}</span> : null}
                    {temporalish ? (
                      <select
                        aria-label={t("imp.col.dateFormat", { name })}
                        value={draft.value.columnDateFormats[name] ?? draft.value.dateFormat}
                        onChange={(e) => setDraft({ columnDateFormats: { ...draft.value.columnDateFormats, [name]: (e.currentTarget as HTMLSelectElement).value as DateFormatId } })}
                      >
                        {DATE_FORMATS.map((x) => (
                          <option key={x} value={x}>
                            {x}
                          </option>
                        ))}
                      </select>
                    ) : null}
                    {fails && o ? (
                      <div class="status-err" data-testid={`imp-fail-${i}`}>
                        {fails.length
                          ? t("imp.fail", { n: fails.length, rows: fails.slice(0, 5).map((r) => `${r + 1} (“${scan.rows[r]?.[i] ?? ""}”)`).join(", ") })
                          : failure!.errors.filter((e) => e.includes(`"${name}"`)).map(cleanError).join(" ")}
                        <label class="param-check">
                          <input type="checkbox" checked={o.convertFailuresToMissing} data-testid={`imp-lossy-${i}`} onChange={(e) => setTypeOverride(name, o.type, inferred, (e.currentTarget as HTMLInputElement).checked)} />
                          {t("imp.lossy")}
                        </label>
                      </div>
                    ) : null}
                  </td>
                  <td class="samples">{sampleValues(scan, i).map((v) => <code key={v}>{v}</code>)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {problems.map((p) => (
        <p key={p} class="status-err">
          {p}
        </p>
      ))}
      {failure ? failure.errors.filter((e) => !Object.keys(failure.failingRows ?? {}).some((n) => e.includes(`"${n}"`))).map((e) => <p key={e} class="status-err">{cleanError(e)}</p>) : null}
      {out.final && out.final.ok ? (
        <details class="import-preview">
          <summary onClick={keepPlace}>{t("imp.preview")}</summary>
          <DataTable dataset={out.final.dataset} exports={wasm.value?.ok ? wasmExports() : null} viewportRem={16} testId="imp-preview" />
        </details>
      ) : null}
    </section>
  );
}

/** One card per chosen file (2.12): status, columns, switch; shared settings for files with the same header. */
function FileCards() {
  const list = files.value;
  const curF = currentFile.value;
  const curHeader = curF ? headerOf(curF) : null;
  const [busy, setBusy] = useState(false);
  const same = curHeader ? list.filter((x) => x.key !== curF!.key && headerOf(x) && sameHeader(headerOf(x)!, curHeader)).length : 0;
  return (
    <section class="file-cards" data-testid="imp-file-cards" aria-label={t("imp.files")}>
      <div class="file-card-row" role="tablist">
        {list.map((x, i) => {
          const h = headerOf(x);
          const status = x.committedId ? t("imp.card.added") : x.scanning ? t("imp.scanning") : x.error || (x.outcome && !x.outcome.base.ok) ? t("imp.card.error") : x.outcome?.final && !x.outcome.final.ok ? t("imp.card.decide") : h ? t("imp.card.size", { rows: x.outcome!.base.ok ? x.outcome!.base.scan.rowCount : 0, cols: h.length }) : "…";
          const differs = curHeader && h && x.key !== curF!.key && !sameHeader(h, curHeader);
          return (
            <button key={x.key} type="button" role="tab" aria-selected={x.key === currentKey.value} class={`file-card${x.committedId ? " is-done" : ""}`} data-testid={`imp-card-${i}`} onClick={() => switchFile(x.key)}>
              <strong>{x.name}</strong>
              <span class="hint">{status}</span>
              {differs ? <span class="badge badge-warn">{t("imp.card.otherColumns")}</span> : null}
            </button>
          );
        })}
      </div>
      <div class="file-card-actions">
        {same ? (
        <button
          type="button"
          class="header-btn"
          disabled={busy}
          data-testid="imp-apply-all"
          onClick={() => {
            setBusy(true);
            void applyToSameHeader()
              .then((r) => toast(r.different.length ? t("imp.appliedSome", { n: r.applied.length, others: r.different.join(", ") }) : t("imp.applied", { n: r.applied.length }), "success"))
              .finally(() => setBusy(false));
          }}
        >
          {t("imp.applyAll", { n: same })}
        </button>
        ) : null}
      </div>
    </section>
  );
}

/** Remembered settings reapplied (2.11): what, and the lossy choices to confirm again with today's counts. */
function ReappliedBanner() {
  const f = currentFile.value;
  const r = f?.reapplied;
  if (!f || !r) return null;
  if (r.status === "header-changed") {
    return (
      <p class="status-warn" data-testid="imp-reapplied">
        {t("imp.memory.headerChanged", { name: f.name })}
      </p>
    );
  }
  const out = f.outcome;
  const countOf = (item: (typeof r.reconfirm)[number]): number => {
    if (!out) return 0;
    if (item.kind === "convert") return out.final && !out.final.ok ? (out.final.failingRows?.[item.column]?.length ?? 0) : 0;
    return out.numericIssues[item.column]?.[item.kind]?.count ?? 0;
  };
  return (
    <div class="result-card result-info" data-testid="imp-reapplied">
      <p>
        <strong>{t("imp.memory.applied", { name: f.name })}</strong> {r.items.length ? r.items.join(" · ") : t("imp.memory.nothing")}
      </p>
      {r.reconfirm.length ? (
        <ul>
          {r.reconfirm.map((item) => (
            <li key={`${item.column}-${item.kind}`}>
              {t(`imp.memory.lossy.${item.kind}`, { column: item.column, n: countOf(item) })}{" "}
              <button type="button" class="link-btn" data-testid={`imp-reconfirm-${item.column}-${item.kind}`} onClick={() => reconfirm(item)}>
                {t("imp.memory.confirm")}
              </button>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

/** Numbers that need a decision (2.7): per column, with a global default, affected cells and examples. */
function NumericIssues() {
  const out = outcome.value!;
  const issues = Object.entries(out.numericIssues);
  if (!issues.length) return null;
  const n = numericChoices.value;
  const kinds: Array<keyof NumericRule> = ["underflow", "excess", "invalid"];
  const scanNames = out.base.ok ? out.base.scan.columnNames : [];
  return (
    <section class="numeric-issues" data-testid="imp-numeric" aria-labelledby="imp-num-title">
      <h2 id="imp-num-title">{t("imp.num.title")}</h2>
      <p class="hint">{t("imp.num.help")}</p>
      <fieldset class="numeric-global">
        <legend>{t("imp.num.global")}</legend>
        {kinds.map((k) => (
          <label key={k} class="param-check">
            <input type="checkbox" checked={n.global[k]} data-testid={`imp-num-global-${k}`} onChange={(e) => setNumericRule(null, k, (e.currentTarget as HTMLInputElement).checked)} />
            {t(`imp.num.${k}`)}
          </label>
        ))}
      </fieldset>
      <div class="table-scroll">
        <table class="infer-table">
          <thead>
            <tr>
              <th scope="col">{t("imp.col.name")}</th>
              <th scope="col">{t("imp.num.cells")}</th>
              <th scope="col">{t("imp.num.decision")}</th>
            </tr>
          </thead>
          <tbody>
            {issues.map(([col, c]) => {
              const rule = ruleFor(n, col);
              const idx = scanNames.indexOf(col);
              return (
                <tr key={col} data-testid={`imp-num-${col}`}>
                  <th scope="row">{col}</th>
                  <td>
                    {(["underflow", "excess", "invalid", "overflow"] as const)
                      .filter((k) => c[k].count)
                      .map((k) => (
                        <div key={k}>
                          {t(`imp.num.count.${k}`, { n: c[k].count })} {c[k].examples.map((x) => <code key={x}>{x}</code>)}
                        </div>
                      ))}
                  </td>
                  <td>
                    {kinds
                      .filter((k) => c[k].count)
                      .map((k) => (
                        <label key={k} class="param-check">
                          <select
                            value={n.columns[col]?.[k] === undefined ? "default" : n.columns[col]![k] ? "yes" : "no"}
                            aria-label={t(`imp.num.${k}`)}
                            data-testid={`imp-num-${col}-${k}`}
                            onChange={(e) => {
                              const v = (e.currentTarget as HTMLSelectElement).value;
                              setNumericRule(col, k, v === "default" ? null : v === "yes");
                            }}
                          >
                            <option value="default">{t("imp.num.useDefault", { v: n.global[k] ? t("param.yes") : t("param.no") })}</option>
                            <option value="yes">{t("param.yes")}</option>
                            <option value="no">{t("param.no")}</option>
                          </select>
                          {t(`imp.num.${k}`)} {rule[k] ? "✓" : ""}
                        </label>
                      ))}
                    {idx >= 0 ? (
                      <button type="button" class="link-btn" data-testid={`imp-num-text-${col}`} onClick={() => setTypeOverride(col, "Text", out.inferred.get(col) ?? "Float")}>
                        {t("imp.num.keepText")}
                      </button>
                    ) : null}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
