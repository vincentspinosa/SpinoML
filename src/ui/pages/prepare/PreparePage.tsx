/**
 * Prepare `#/data/prepare` — Script builder (UI plan U7, MVP plan 4.3: the only view).
 * Step list (drag-and-drop and keyboard reorder, duplicate, enable / disable, delete), add-step
 * palette, step editor, undo / redo, and "Perform actions": the whole script as one background job
 * with per-step progress and Cancel. The output becomes a new version of the input dataset.
 */
import { rowsIn } from "../../../app-core/script-run";
import { DatasetProblems, problemsFor } from "../../components/DatasetProblems";
import { ArtifactImport } from "../../components/ArtifactImport/ArtifactImport";
import type { ImportedItem } from "../../../registry/navigate";
import { importTutorial } from "../import/state";
import { useEffect, useState } from "preact/hooks";
import { getOperation, hasOperation } from "../../../pipeline/registry";
import {
  cancelRun,
  duplicateStep,
  moveStep,
  applyScriptDefault,
  scriptDefaultValues,
  SOFTWARE_SCRIPT_DEFAULT,
  redo,
  redoStack,
  removeStep,
  renameScript,
  runScript,
  runState,
  outputConfig,
  runSaveSkipped,
  script,
  scriptInput,
  selectedStepId,
  setInput,
  undo,
  undoStack,
  updateStep,
  validation,
  inputRef,
  saveScript,
  scriptFileText,
  loadScriptText,
  partitionLabel,
  runBlockers,
  takePendingComposition,
  scriptInputs,
  inputLetters,
  addDataset,
  setExtraInput,
  removeExtraInput,
  expandedSteps,
  toggleStep,
  setStepInputs,
  letterName,
  type InputSlot,
} from "./state";
import { duplicateTarget, isCombining } from "../../../pipeline/multi";
import { Modal } from "../../components/Modal";
import type { PipelineStep } from "../../../pipeline/spec";
import { pendingComposition } from "../../store/workspace";
import { ResetToDefault } from "../../components/ResetToDefault";
import { SCRIPT_DEFAULT_KEY } from "../../../remembered/store";
import { OutputSection } from "./OutputSection";
import { StepDetails, PandasButton, opLabel } from "./RunDetails";
import { downloadBlob, readBytes } from "../../download";
import { fileName, markLatestDownloaded } from "../../download-record";
import { Palette } from "./Palette";
import { StepEditor } from "./StepEditor";
import { ResultCard } from "../../components/ResultCard";
import { workspace, csvExportOptions } from "../../store/workspace";
import { navigate } from "../../router";
import { toast } from "../../store/notifications";
import { trainDatasetId } from "../train/state";
import { datasetToCsv } from "../../../dataset/csv-export";
import { downloadFiles, downloadName, type DownloadFile } from "../../download";
import { t } from "../../../i18n/translate";

/** Load a script from a file (MVP plan 2.3): steps whose columns are missing are marked, not refused. */
function loadScriptItems(items: ImportedItem[]): void {
  const it = items.find((x) => x.format === "spinoml-script");
  if (!it) throw new Error(t("sb.uploadFailed", { reason: "no script in this element" }));
  const r = loadScriptText(JSON.stringify(it.value));
  toast(r.unmatched.length ? t("sb.uploadedMissing", { cols: r.unmatched.join(", ") }) : t("sb.uploaded", { name: script.value.name }), r.unmatched.length ? "warning" : "success");
}

export function PreparePage() {
  // "Combine datasets" on the Datasets page: open the step with its input datasets.
  useEffect(() => {
    if (pendingComposition.value) takePendingComposition();
  }, [pendingComposition.value]);
  const input = scriptInput.value;
  const s = script.value;
  const v = validation.value;
  const sel = s.steps.find((x) => x.id === selectedStepId.value) ?? null;
  const selIndex = sel ? s.steps.indexOf(sel) : -1;

  if (!input) {
    return (
      <section class="page prepare-page" data-testid="prepare-page">
        <h1>{t("sb.title")}</h1>
        <p class="lead" data-testid="prep-need-import">
          {t("sb.empty.before")}{" "}
          <button
            type="button"
            class="accent-link"
            data-testid="prep-tutorial"
            onClick={() => {
              navigate("import");
              void importTutorial()
                .then(() => toast(t("sb.tutorial.done"), "success"))
                .catch((err) => toast((err as Error).message, "error"));
            }}
          >
            {t("sb.empty.link")}
          </button>
          .
        </p>
        <p class="hint" data-testid="prep-tutorial-credit">
          {t("sb.tutorial.credit")}
        </p>
        <button type="button" class="header-btn" onClick={() => navigate("import")}>
          {t("data.goImport")}
        </button>
      </section>
    );
  }

  return (
    <section class="page prepare-page" data-testid="prepare-page">
      <h1>{t("sb.title")}</h1>
      <ScriptSave />
      <div class="sb-toolbar">
        <label>
          {t("sb.name")}{" "}
          <input type="text" value={s.name} data-testid="sb-name" onChange={(e) => renameScript((e.currentTarget as HTMLInputElement).value)} />
        </label>
        <button type="button" class="header-btn" disabled={!undoStack.value.length} data-testid="sb-undo" onClick={undo}>
          {t("sb.undo")}
        </button>
        <button type="button" class="header-btn" disabled={!redoStack.value.length} data-testid="sb-redo" onClick={redo}>
          {t("sb.redo")}
        </button>
        <ArtifactImport
          accepted={["script", "scriptRun"]}
          note={t("sb.uploadNote")}
          fileLabel={t("sb.upload")}
          testId="sb-upload"
          onImport={(items) => loadScriptItems(items)}
        />
      </div>
      <DatasetsUsed />

      <div class="sb-column">
        {s.steps.length ? (
          <>
            <StepList />
            <AddAction />
          </>
        ) : (
          <>
            <p class="hint sb-no-action" data-testid="sb-no-action">
              {t("sb.noAction")}
            </p>
            <Palette />
          </>
        )}
      </div>
      {v?.inputErrors.length ? (
        <ul class="sb-input-errors" data-testid="sb-input-errors">
          {v.inputErrors.map((e) => (
            <li key={e} class="status-err">
              {e}
            </li>
          ))}
        </ul>
      ) : null}

      <OutputSection />
      <RunBar ok={!!v?.ok && !scriptInputs.value.some((x) => x.entry.needsFixing)} errors={v ? v.steps.filter((x) => x.errors.length).length : 0} />
      <RunResult />
    </section>
  );
}

/** "Dataset(s) used" (Plan MVP Improvement M5.4): one row per dataset of the script, A first. */
function DatasetsUsed() {
  const slots = scriptInputs.value;
  const [info, setInfo] = useState<InputSlot | null>(null);
  const ws = workspace.value;
  const options = (current: string) =>
    ws.order.map((id) => {
      const e = ws.datasets.get(id)!;
      return e.versions.map((x) => (
        <option key={`${id}@${x.version}`} value={`${id}@${x.version}`} disabled={`${id}@${x.version}` !== current && slots.some((sl) => sl.entry.id === id)}>
          {e.name} — {t("data.version.label", { v: x.version })}
          {e.needsFixing ? ` — ${t("dp.needsFixing.short")}` : ""}
        </option>
      ));
    });
  return (
    <section class="sb-datasets" aria-labelledby="sb-datasets-title" data-testid="sb-datasets">
      <h2 id="sb-datasets-title">{t("sb.datasets")}</h2>
      {slots.map((sl) => {
        const cur = `${sl.entry.id}@${sl.dataset.version}`;
        return (
          <div key={sl.letter} class="sb-dataset-row" data-testid={sl.letter === "A" ? "sb-input" : `sb-input-${sl.letter}`}>
            <span class="sb-letter" aria-hidden="true">
              {sl.letter}
            </span>
            <select
              aria-label={t("sb.datasetOf", { letter: sl.letter })}
              value={cur}
              data-testid={sl.letter === "A" ? "sb-input-select" : `sb-input-select-${sl.letter}`}
              onChange={(e) => {
                const [id, ver] = (e.currentTarget as HTMLSelectElement).value.split("@");
                if (sl.letter === "A") setInput(id!, Number(ver));
                else setExtraInput(sl.letter, id!, Number(ver));
              }}
            >
              {options(cur)}
            </select>
            <span class="hint">{t("sb.input", { name: sl.entry.name, v: sl.dataset.version, rows: sl.dataset.rowIds.length, cols: sl.dataset.columns.length })}</span>
            <button type="button" class="link-btn" data-testid={`sb-info-${sl.letter}`} onClick={() => setInfo(sl)}>
              {t("sb.showInfo")}
            </button>
            {sl.letter !== "A" ? (
              <button type="button" class="link-btn danger" data-testid={`sb-remove-${sl.letter}`} onClick={() => removeExtraInput(sl.letter)}>
                {t("sb.removeDataset")}
              </button>
            ) : null}
            <DatasetProblems name={sl.entry.name} problems={problemsFor(sl.entry, () => [])} testId={sl.letter === "A" ? "sb-dataset-problems" : `sb-dataset-problems-${sl.letter}`} />
          </div>
        );
      })}
      <button type="button" class="header-btn" data-testid="sb-add-dataset" disabled={slots.length >= ws.order.length} onClick={() => addDataset()}>
        {t("sb.addDataset")}
      </button>
      {info ? (
        <Modal title={`${info.letter} — ${info.entry.name}`} onClose={() => setInfo(null)} testId="sb-info-dialog">
          <ul class="sb-facts" data-testid="sb-info-facts">
            {datasetFacts(info).map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
        </Modal>
      ) : null}
    </section>
  );
}

/** Every known fact of a dataset of the script, one per line. */
function datasetFacts(sl: InputSlot): string[] {
  const d = sl.dataset;
  const missing = d.columns.reduce((n, c) => n + c.valid.filter((x) => !x).length, 0);
  const roles = Object.entries(sl.roles).filter(([, r]) => r !== "feature");
  const name = (id: string) => d.columns.find((c) => c.meta.id === id)?.meta.name ?? id;
  return [
    t("sb.fact.name", { v: sl.entry.name }),
    t("sb.fact.version", { v: d.version, n: sl.entry.versions.length }),
    t("sb.fact.origin", { v: sl.entry.origin }),
    ...(sl.entry.importRecord ? [t("sb.fact.file", { v: sl.entry.importRecord.source.fileName, bytes: sl.entry.importRecord.source.byteLength })] : []),
    t("sb.fact.rows", { v: d.rowIds.length }),
    t("sb.fact.columns", { v: d.columns.length }),
    t("sb.fact.missing", { v: missing }),
    ...roles.map(([id, r]) => t("sb.fact.role", { role: r, col: name(id) })),
    ...d.columns.map((c) => t("sb.fact.column", { name: c.meta.name, type: c.meta.storedType })),
    ...(sl.entry.fixedBy ? [t("data.origin.fixed", { name: sl.entry.fixedBy })] : []),
    ...(sl.entry.needsFixing ? [t("dp.needsFixing")] : []),
  ];
}

/** "Add action": the categories grid under the last step. */
function AddAction() {
  const [open, setOpen] = useState(false);
  return open ? (
    <div class="sb-add-here">
      <Palette onAdded={() => setOpen(false)} />
      <button type="button" class="link-btn" data-testid="sb-add-action-close" onClick={() => setOpen(false)}>
        {t("common.cancel")}
      </button>
    </div>
  ) : (
    <button type="button" class="header-btn sb-add-action" data-testid="sb-add-action" onClick={() => setOpen(true)}>
      {t("sb.addAction")}
    </button>
  );
}

/** The datasets a step uses: one select per input (2 for combining steps), when the script has several datasets. */
function StepInputs({ step, index }: { step: PipelineStep; index: number }) {
  const letters = inputLetters.value;
  if (letters.length < 2 || !hasOperation(step.opId) || getOperation(step.opId).kind === "split") return null;
  const combining = isCombining(step.opId);
  const ins = step.inputs?.length ? step.inputs : ["A"];
  const count = combining ? Math.max(2, ins.length) : 1;
  return (
    <fieldset class="step-section" data-testid={`sb-inputs-${index}`}>
      <legend>{t("sb.stepDatasets")}</legend>
      {Array.from({ length: count }, (_, k) => (
        <label key={k} class="sb-step-input">
          {k === 0 ? t("sb.stepTarget") : t("sb.stepWith", { n: k })}{" "}
          <select
            value={ins[k] ?? ""}
            data-testid={`sb-step-input-${index}-${k}`}
            onChange={(e) => {
              const next = [...ins];
              next[k] = (e.currentTarget as HTMLSelectElement).value;
              setStepInputs(step.id, next.filter(Boolean));
            }}
          >
            {ins[k] ? null : <option value="">{t("auto.choose")}</option>}
            {letters.map((l) => (
              <option key={l} value={l}>
                {letterName(l)}
              </option>
            ))}
          </select>
        </label>
      ))}
    </fieldset>
  );
}

/** The script: one panel per step (header: name and datasets; the configuration when expanded). */
function StepList() {
  const s = script.value;
  const v = validation.value;
  const letters = inputLetters.value;
  if (!s.steps.length) return null;
  const n = s.steps.length;
  return (
    <ol class="step-list" data-testid="sb-steps" aria-label={t("sb.steps")}>
      {s.steps.map((st, i) => {
        const op = hasOperation(st.opId) ? getOperation(st.opId) : null;
        const errs = v?.steps.find((x) => x.stepId === st.id)?.errors.length ?? 0;
        const open = expandedSteps.value.has(st.id);
        const uses = letters.length > 1 && op?.kind !== "split" ? (st.inputs?.length ? st.inputs : ["A"]).map(letterName).join(" + ") : null;
        const dup = duplicateTarget(s, i, letters);
        return (
          <li key={st.id} class={`step-item step-panel${open ? " is-open" : ""}${st.enabled ? "" : " is-disabled"}${errs ? " has-error" : ""}`} data-testid={`sb-step-${i}`}>
            <div class="step-head">
              <button type="button" class="step-pick" aria-expanded={open} data-testid={`sb-select-${i}`} onClick={() => toggleStep(st.id)}>
                <span class="step-num">{i + 1}</span>
                <span class="step-label">{op?.label ?? st.opId}</span>
                {uses ? <span class="hint step-uses" data-testid={`sb-uses-${i}`}>{uses}</span> : null}
                {errs ? <span class="badge badge-err">{t("sb.errors", { n: errs })}</span> : null}
                {!st.enabled ? <span class="badge">{t("sb.disabledBadge")}</span> : null}
                {st.downloadAfter ? <span class="badge">{t("sb.downloadBadge")}</span> : null}
                <span class="step-toggle" aria-hidden="true">
                  {open ? "▾" : "▸"}
                </span>
              </button>
              <span class="step-actions">
                {i > 0 ? (
                  <button type="button" class="icon-btn" aria-label={t("sb.moveUp", { n: i + 1 })} data-testid={`sb-up-${i}`} onClick={() => moveStep(i, i - 1)}>
                    ↑
                  </button>
                ) : null}
                {i < n - 1 ? (
                  <button type="button" class="icon-btn" aria-label={t("sb.moveDown", { n: i + 1 })} data-testid={`sb-down-${i}`} onClick={() => moveStep(i, i + 1)}>
                    ↓
                  </button>
                ) : null}
                {dup ? (
                  <button type="button" class="icon-btn" aria-label={t("sb.duplicateTo", { n: i + 1, letter: dup })} title={t("sb.duplicateTo", { n: i + 1, letter: dup })} data-testid={`sb-dup-${i}`} onClick={() => duplicateStep(st.id)}>
                    ⧉
                  </button>
                ) : null}
                <label class="icon-btn" title={t("sb.enabled")}>
                  <input type="checkbox" checked={st.enabled} aria-label={t("sb.enableStep", { n: i + 1 })} data-testid={`sb-enable-${i}`} onChange={(e) => updateStep(st.id, { enabled: (e.currentTarget as HTMLInputElement).checked })} />
                </label>
                <button type="button" class="icon-btn danger" aria-label={t("sb.delete", { n: i + 1 })} title={t("sb.delete", { n: i + 1 })} data-testid={`sb-del-${i}`} onClick={() => removeStep(st.id)}>
                  ✕
                </button>
              </span>
            </div>
            {open ? (
              <div class="step-body">
                <StepInputs step={st} index={i} />
                <StepEditor key={st.id} step={st} index={i} />
              </div>
            ) : null}
          </li>
        );
      })}
    </ol>
  );
}

/** The script's default / modified label and Reset to default, on top of the builder. */
function ScriptSave() {
  const s = script.value;
  return (
    <div class="sb-save" data-testid="sb-save-bar">
      <ResetToDefault defaultsKey={SCRIPT_DEFAULT_KEY} form={scriptDefaultValues(s)} software={SOFTWARE_SCRIPT_DEFAULT} onApply={applyScriptDefault} testId="sb-defaults" />
    </div>
  );
}

function RunBar({ ok, errors }: { ok: boolean; errors: number }) {
  const r = runState.value;
  const running = r?.status === "running";
  const steps = script.value.steps.filter((x) => x.enabled).length;
  return (
    <div class="run-bar" data-testid="sb-run-bar">
      <button
        type="button"
        class="primary"
        disabled={!ok || !steps || running || runBlockers.value.length > 0}
        data-testid="sb-run"
        onClick={() => void runScript().catch((err) => toast((err as Error).message, "error"))}
      >
        {t("sb.run")}
      </button>
      <button type="button" class="primary" disabled={!script.value.steps.length} data-testid="sb-download-script" onClick={() => {
        downloadBlob(fileName({ type: "script", detail: script.value.name, ext: "json" }), scriptFileText(), "application/json");
        void saveScript().then(() => markLatestDownloaded("script")).catch(() => undefined);
      }}>
        {t("sb.downloadScript")}
      </button>
      <span class="hint run-bar-script-hint" data-testid="sb-download-script-hint">
        {t("sb.downloadScriptHint")}
      </span>
      {running ? (
        <>
          <span role="status" data-testid="sb-progress">
            {r!.progress ? t("sb.progress", { i: r!.progress.stepIndex + 1, n: r!.progress.total, label: r!.progress.label }) : t("sb.starting")}
          </span>
          {r!.job ? (
            <button type="button" class="header-btn" data-testid="sb-cancel" onClick={cancelRun}>
              {t("common.cancel")}
            </button>
          ) : null}
        </>
      ) : null}
      {!running && errors ? <span class="status-err">{t("sb.blocked", { n: errors })}</span> : null}
      {!running && runBlockers.value.includes("order") ? <span class="status-err" data-testid="sb-blocked-order">{t("sb.order.blocked")}</span> : null}
      {!running && !steps ? <span class="hint">{t("sb.noSteps")}</span> : null}
    </div>
  );
}

function RunResult() {
  const r = runState.value;
  if (!r || r.status === "running") return null;
  if (r.status === "cancelled") return <p class="status-warn" data-testid="sb-cancelled">{t("sb.cancelled")}</p>;
  if (r.status === "failed") {
    return (
      <ResultCard title={t("sb.failed")} status="error" testId="sb-failed">
        <p>{r.error}</p>
      </ResultCard>
    );
  }
  const res = r.result!;
  const input = scriptInput.value;
  const name = input?.entry.name ?? res.output.id;
  const parts = r.partitionIds;
  const base = name.replace(/\.csv$/i, "");
  /** The steps' datasets are split like the final one (download section), or downloaded whole. */
  const splitSteps = parts.length > 0 && (outputConfig.value.intermediate ?? "same") === "same";
  /** Rows of the k-th part, as the split assigned them. */
  const partRows = (k: number) => new Set(res.partitions ? (res.partitions.rowIds[res.partitions.names[k]!] ?? []) : []);
  /** Every dataset the run made: the parts (train / validation / test), or the full dataset; then the steps' datasets asked for. */
  const downloads = (): DownloadFile[] => {
    const files: DownloadFile[] = parts.length
      ? parts.flatMap((x) => {
          const ds = workspace.value.datasets.get(x.id)?.versions[0]?.dataset;
          return ds ? [{ name: `${base}_${partitionLabel(x.name, r.output)}.csv`, data: datasetToCsv(ds, csvExportOptions.value), mime: "text/csv" }] : [];
        })
      : [{ name: downloadName({ dataset: name, version: r.savedVersion, operation: "result", ext: "csv" }), data: datasetToCsv(res.output, csvExportOptions.value), mime: "text/csv" }];
    r.ran!.steps.forEach((st, i) => {
      const out = res.stepOutputs[i];
      if (!st.enabled || !st.downloadAfter || !out) return;
      if (!splitSteps) {
        files.push({ name: downloadName({ dataset: name, operation: `step${i + 1}_${st.opId}`, ext: "csv" }), data: datasetToCsv(out, csvExportOptions.value), mime: "text/csv" });
        return;
      }
      parts.forEach((x, k) => {
        files.push({ name: downloadName({ dataset: name, operation: `step${i + 1}_${st.opId}_${x.name}`, ext: "csv" }), data: datasetToCsv(rowsIn(out, partRows(k)), csvExportOptions.value), mime: "text/csv" });
      });
    });
    return files;
  };
  const extra = r.ran!.steps.filter((x) => x.enabled && x.downloadAfter && res.stepOutputs[r.ran!.steps.indexOf(x)]).length;
  const count = (parts.length || 1) + extra * (splitSteps ? parts.length : 1);
  return (
    <ResultCard
      title={t("sb.done", { v: r.savedVersion ?? "?" })}
      status={res.record.checks.length || res.record.explorationFit ? "warning" : "success"}
      testId="sb-done"
      facts={[
        { label: t("imp.fact.rows"), value: `${res.record.steps[0]?.rowsBefore ?? "?"} → ${res.output.rowIds.length}` },
        { label: t("imp.fact.columns"), value: String(res.output.columns.length) },
        { label: t("sb.time"), value: `${Math.round(res.record.ms)} ms` },
      ]}
      actions={
        <>
          <button
            type="button"
            class="primary"
            data-testid={parts.length ? "sb-download-parts" : "sb-download-result"}
            onClick={() =>
              void downloadFiles(downloads(), fileName({ type: "processed-dataset", subject: name, ext: "" }).replace(/\.$/, ""))
                .then((names) => names.length && markLatestDownloaded("scriptRun"))
                .catch((err) => toast((err as Error).message, "error"))
            }
          >
            {count > 1 ? t("sb.downloadAll", { n: count }) : t("sb.downloadResult")}
          </button>{" "}
          <button type="button" class="header-btn" onClick={() => navigate("data")}>
            {t("imp.goData")}
          </button>{" "}
          <button
            type="button"
            class="header-btn"
            onClick={() => {
              if (input) trainDatasetId.value = input.entry.id;
              navigate("train");
            }}
          >
            {t("sb.goTrain")}
          </button>{" "}
          <PandasButton result={res} datasetName={name} />
        </>
      }
    >
      {runSaveSkipped.value ? (
        <p class="hint" data-testid="sb-run-save-skipped">
          {t("sb.runSaveSkipped")}
        </p>
      ) : null}
      {res.record.explorationFit ? <p class="status-warn">{t("sb.exploration")}</p> : null}
      {res.record.checks.map((c) => (
        <p key={c.message} class="status-warn">
          {c.message}
        </p>
      ))}
      {r.partitionIds.length ? (
        <div class="run-partitions" data-testid="sb-partitions">
          <p>
            <strong>{t("sb.partitions")}</strong>{" "}
            {r.partitionIds.map((x) => {
              const e = workspace.value.datasets.get(x.id);
              return (
                <span key={x.id} class="badge">
                  {x.name}: {t("sb.rows", { n: e?.versions[0]?.dataset.rowIds.length ?? 0 })}
                </span>
              );
            })}
          </p>
        </div>
      ) : null}
      <ol class="run-steps" data-testid="sb-run-steps">
        {res.record.steps.map((st, k) => (
          <li key={st.stepId} class={st.enabled ? "" : "is-disabled"}>
            <strong>{opLabel(st.opId)}</strong>{" "}
            {st.enabled ? (
              <span class="hint">
                {t("sb.stepLine", { rows: `${st.rowsBefore} → ${st.rowsAfter}`, ms: Math.round(st.ms) })}
                {st.columnsAdded.length ? ` · ${t("sb.effect.added", { cols: st.columnsAdded.join(", ") })}` : ""}
                {st.columnsRemoved.length ? ` · ${t("sb.effect.removed", { cols: st.columnsRemoved.join(", ") })}` : ""}
                {st.fitRowCount !== null ? ` · ${t("sb.fittedOn", { n: st.fitRowCount })}` : ""}
              </span>
            ) : (
              <span class="hint">{t("sb.skipped")}</span>
            )}
            {st.warnings.map((w) => (
              <div key={w} class="status-warn">
                {w}
              </div>
            ))}
            {st.enabled && input ? <StepDetails st={st} index={k} result={res} input={r.inputDataset ?? input.dataset} /> : null}
          </li>
        ))}
      </ol>
    </ResultCard>
  );
}
