/**
 * Predict `#/predict` (UI plan U9, MVP plan M4.1–M4.4): models (trained in this session or files),
 * the data (a session dataset, or a new file through Import), the check of every model against the
 * data, "Make predictions" (one job, one step per model), and the results per model with metrics
 * side by side.
 */
import { digits } from "../../store/display";
import { useEffect, useState } from "preact/hooks";
import { pendingFile } from "../../shell/files";
import type { NewDataPrediction } from "../../../predictions/predict";
import { ResultCard } from "../../components/ResultCard";
import { readBytes, downloadBlob, downloadName } from "../../download";
import { fileName, markLatestDownloaded } from "../../download-record";
import { workspace } from "../../store/workspace";
import { navigate } from "../../router";
import { toast } from "../../store/notifications";
import { trainedModels } from "../train/state";
import {
  addModelFile,
  addSessionModel,
  cancelPredict,
  checks,
  prepUses,
  answerPrep,
  type PrepUse,
  dataDatasetId,
  isBinary,
  makePredictions,
  models,
  newPredictionsCsv,
  outputsOfRun,
  predictData,
  predictState,
  removeModel,
  returnToPredict,
  runnable,
  setThreshold,
} from "./state";
import { t } from "../../../i18n/translate";
import { ArtifactImport } from "../../components/ArtifactImport/ArtifactImport";
import type { SessionRecord } from "../../../registry/store";
import type { ImportedItem } from "../../../registry/navigate";
import type { PredictionRunFile } from "../../../registry/formats";
import { importPredictItems, importPredictionRun, predictSeed, predictionDefaultValues, SOFTWARE_PREDICTION_DEFAULT, applyPredictionDefault } from "./state";
import { ResetToDefault } from "../../components/ResetToDefault";
import { addImportedOutputs, dashboardKey, OUTPUTS_DASHBOARD } from "../charts/state";
import { canRank, ordinal, ranks, standingOrder } from "../../../predictions/rank";
import { PREDICTION_DEFAULT_KEY } from "../../../remembered/store";
import { DatasetProblems, predictProblems, problemsFor } from "../../components/DatasetProblems";
import type { PredictionPair } from "../../../predictions/compare-new-data";

/** Whether the model's preprocessing is replayed on these rows (once: never on rows already preprocessed). */
function PrepLine({ use, modelKey, index, steps }: { use: PrepUse; modelKey: string; index: number; steps: number }) {
  const { decision, mode } = use;
  const cols = decision.columns.slice(0, 4).map((c) => `“${c}”`).join(", ");
  if (decision.mode === "ask") {
    return (
      <fieldset class="predict-prep" data-testid={`predict-prep-${index}`}>
        <legend>{t(decision.why === "other_run" ? "pr.prep.askOther" : "pr.prep.ask", { n: steps })}</legend>
        <label class="param-check">
          <input type="radio" name={`prep-${modelKey}`} checked={mode === "apply"} data-testid={`predict-prep-apply-${index}`} onChange={() => answerPrep(modelKey, "apply")} />
          {t("pr.prep.answerApply")}
        </label>
        <label class="param-check">
          <input type="radio" name={`prep-${modelKey}`} checked={mode === "skip"} data-testid={`predict-prep-skip-${index}`} onChange={() => answerPrep(modelKey, "skip")} />
          {t("pr.prep.answerSkip")}
        </label>
      </fieldset>
    );
  }
  const key = decision.why === "same_run" ? "pr.prep.sameRun" : decision.why === "raw_columns" ? "pr.prep.raw" : decision.why === "other_run" ? "pr.prep.otherRun" : "pr.prep.processed";
  return (
    <p class={decision.why === "other_run" ? "status-warn" : "hint"} data-testid={`predict-prep-${index}`}>
      {t(key, { n: steps, cols })}
    </p>
  );
}

export function PredictPage() {
  // A model file dropped anywhere in the app lands here.
  useEffect(() => {
    const p = pendingFile.value;
    if (!p || p.route !== "predict") return;
    pendingFile.value = null;
    void readBytes(p.file)
      .then((b) => addModelFile(p.file.name, new TextDecoder().decode(b)))
      .then((m) => toast(t("pr.added", { name: m.label }), "success"))
      .catch((err) => toast(t("pr.badFile", { name: p.file.name, reason: (err as Error).message }), "error"));
  }, [pendingFile.value]);
  return (
    <section class="page predict-page" data-testid="predict-page">
      <h1>{t("pr.title")}</h1>
      <div class="page-topbar">
        <ArtifactImport
          accepted={[]}
          formats={["spinoml-model"]}
          multiple
          wrongFile={t("pr.notTrainedModel")}
          accept=".json,application/json"
          note={t("pr.uploadNote")}
          zipNote={false}
          fileLabel={t("pr.uploadJson")}
          testId="predict-upload"
          onImport={(items, from) => onPredictImport(items, from.name)}
        />
      </div>
      <p class="lead">{t("pr.lead")}</p>
      <ResetToDefault defaultsKey={PREDICTION_DEFAULT_KEY} form={predictionDefaultValues()} software={SOFTWARE_PREDICTION_DEFAULT} onApply={applyPredictionDefault} testId="predict-defaults" />
      <div class="train-grid">
        <ModelsSection />
        <DataSection />
      </div>
      <RunBar />
      <Results />
    </section>
  );
}

function ModelsSection() {
  const list = models.value;
  const added = new Set(list.filter((m) => m.source === "session").map((m) => m.label));
  const available = trainedModels.value.filter((m) => !added.has(m.label));
  const d = predictData.value;
  return (
    <fieldset class="train-section" data-testid="predict-models">
      <legend>{t("pr.models")}</legend>
      {/* Always shown, so adding a model is visibly possible; disabled until a model is trained. */}
      <label class="field">
        <span>{t("pr.fromSession")}</span>
        <select
          value=""
          disabled={!available.length}
          data-testid="predict-add-session"
          onChange={(e) => {
              const id = (e.currentTarget as HTMLSelectElement).value;
              if (id) void addSessionModel(id).catch((err) => toast((err as Error).message, "error"));
            }}
          >
            <option value="">{available.length ? t("pr.pickTrained") : t("pr.noneTrained")}</option>
            {available.map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
      </label>
      {available.length ? null : (
        <p class="hint" data-testid="predict-no-trained">
          {t("pr.noTrained")}
        </p>
      )}
      <label class="field">
        <span>{t("pr.fromFile")}</span>
        <input
          type="file"
          accept=".json,.spinoml,application/json"
          multiple
          data-testid="predict-model-file"
          onChange={(e) => {
            const files = [...((e.currentTarget as HTMLInputElement).files ?? [])];
            (e.currentTarget as HTMLInputElement).value = "";
            for (const f of files) {
              void readBytes(f)
                .then((b) => addModelFile(f.name, new TextDecoder().decode(b)))
                .then((m) => toast(t("pr.added", { name: m.label }), "success"))
                .catch((err) => toast(t("pr.badFile", { name: f.name, reason: (err as Error).message }), "error"));
            }
          }}
        />
      </label>
      {list.length ? (
        <ul class="model-list" data-testid="predict-model-list">
          {list.map((m, i) => {
            const c = checks.value.get(m.key);
            return (
              <li key={m.key} class={c && !c.ok ? "has-error" : ""} data-testid={`predict-model-${i}`}>
                <div class="model-head">
                  <strong>{m.label}</strong>
                  <span class="badge">{m.file.details?.task ?? "model v1"}</span>
                  <button type="button" class="icon-btn danger" aria-label={t("pr.remove", { name: m.label })} onClick={() => removeModel(m.key)}>
                    ✕
                  </button>
                </div>
                {d && c ? (
                  c.ok ? (
                    <p class="status-ok" data-testid={`predict-check-${i}`}>
                      {t("pr.checkOk")}
                      {c.targetPresent ? ` ${t("pr.targetPresent", { name: m.file.targetName ?? "" })}` : ""}
                    </p>
                  ) : (
                    <p class="status-err" data-testid={`predict-check-${i}`}>
                      {c.errors.join(" ")}
                    </p>
                  )
                ) : null}
                {d && prepUses.value.get(m.key) ? <PrepLine use={prepUses.value.get(m.key)!} modelKey={m.key} index={i} steps={(m.file.details?.fittedPipeline as { steps?: unknown[] } | null)?.steps?.length ?? 0} /> : null}
                {c?.warnings.map((w) => (
                  <p key={w} class="status-warn">
                    {w}
                  </p>
                ))}
                {isBinary(m.file) ? (
                  <label class="threshold">
                    {t("pr.threshold", { cls: m.file.details?.positiveClass ?? m.file.details?.labels?.[1] ?? "1" })}{" "}
                    <input
                      type="number"
                      min={0}
                      max={1}
                      step={0.01}
                      class="narrow"
                      value={m.threshold ?? m.file.details?.threshold ?? 0.5}
                      data-testid={`predict-threshold-${i}`}
                      onChange={(e) => {
                        const v = Number((e.currentTarget as HTMLInputElement).value);
                        setThreshold(m.key, Number.isFinite(v) && v >= 0 && v <= 1 ? v : null);
                      }}
                    />
                  </label>
                ) : null}
              </li>
            );
          })}
        </ul>
      ) : null}
    </fieldset>
  );
}

function DataSection() {
  const ws = workspace.value;
  const d = predictData.value;
  return (
    <fieldset class="train-section" data-testid="predict-data">
      <legend>{t("pr.data")}</legend>
      {ws.order.length ? (
        <label class="field">
          <span>{t("pr.dataset")}</span>
          <select value={d?.entry.id ?? ""} data-testid="predict-dataset" onChange={(e) => (dataDatasetId.value = (e.currentTarget as HTMLSelectElement).value)}>
            {ws.order.map((id) => (
              <option key={id} value={id}>
                {ws.datasets.get(id)!.name}
              </option>
            ))}
          </select>
        </label>
      ) : (
        <p class="hint">{t("pr.noData")}</p>
      )}
      {d ? <p class="hint">{t("data.list.rowsCols", { rows: d.dataset.rowIds.length, cols: d.dataset.columns.length })}</p> : null}
      {d ? <DatasetProblems name={d.entry.name} problems={problemsFor(d.entry, () => predictProblems(d.dataset, models.value.map((m) => ({ label: m.label, errors: checks.value.get(m.key)?.errors ?? [] }))))} testId="predict-dataset-problems" /> : null}
      <button
        type="button"
        class="header-btn"
        data-testid="predict-import"
        onClick={() => {
          returnToPredict.value = true;
          navigate("import");
        }}
      >
        {t("pr.importFile")}
      </button>
      <p class="hint">{t("pr.importHelp")}</p>
      <ConfigBar />
    </fieldset>
  );
}

/** The seed of the predictions. */
function ConfigBar() {
  return (
    <div class="save-model" data-testid="predict-config">
      <label class="field">
        <span>{t("tp.seed")}</span>
        <input type="text" inputMode="numeric" class="narrow" value={predictSeed.value} data-testid="predict-seed" onInput={(e) => (predictSeed.value = (e.currentTarget as HTMLInputElement).value.trim())} />
      </label>
      <p class="hint">{t("pr.seed.help")}</p>
    </div>
  );
}

function RunBar() {
  const s = predictState.value;
  const running = s?.status === "running";
  const n = runnable.value.length;
  const skipped = models.value.length - n;
  return (
    <div class="run-bar">
      <button type="button" class="primary" disabled={running || !n || !predictData.value || !!predictData.value.entry.needsFixing} data-testid="predict-run" onClick={() => void makePredictions().catch((err) => toast((err as Error).message, "error"))}>
        {t("pr.run", { n })}
      </button>
      {skipped ? <span class="status-warn">{t("pr.skipped", { n: skipped })}</span> : null}
      {running ? (
        <>
          <span role="status" data-testid="predict-progress">
            {s!.progress ? t("pr.progress", { done: s!.progress.done + 1 > s!.progress.total ? s!.progress.total : s!.progress.done + 1, total: s!.progress.total, label: s!.progress.label }) : t("sb.starting")}
          </span>
          {s!.job ? (
            <button type="button" class="header-btn" onClick={cancelPredict}>
              {t("common.cancel")}
            </button>
          ) : null}
        </>
      ) : null}
    </div>
  );
}

function fmt(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number.isInteger(v) ? String(v) : v.toPrecision(Math.max(2, digits() - 2));
}

async function onPredictImport(items: ImportedItem[], from: string): Promise<void> {
  toast(await importPredictItems(items, from), "success");
}

function Results() {
  const s = predictState.value;
  const [sortBy, setSortBy] = useState("");
  if (!s || s.status === "running") return null;
  if (s.status === "cancelled") return <p class="status-warn">{t("pr.cancelled")}</p>;
  if (s.status === "failed")
    return (
      <ResultCard title={t("pr.failed")} status="error" testId="predict-failed">
        <p>{s.error}</p>
      </ResultCard>
    );
  const withMetrics = s.runs.filter((r) => r.result?.metrics);
  // Standings on one metric: the cards and the table follow it (the order added otherwise).
  const metricsOf = (r: (typeof s.runs)[number]) => r.result?.metrics?.metrics ?? [];
  const all = s.runs.flatMap(metricsOf);
  const sortable = [...new Map(all.filter(canRank).map((m) => [m.id, m])).values()];
  const spec = sortable.find((m) => m.id === sortBy) ?? null;
  const vals = s.runs.map((r) => metricsOf(r).find((x) => x.id === sortBy)?.value ?? null);
  const order = spec ? standingOrder(spec, vals) : s.runs.map((_r, i) => i);
  const rank = spec ? ranks(spec, vals) : null;
  const rankText = (i: number) => (rank ? (rank[i] !== null ? ordinal(rank[i]!) : "—") : null);
  return (
    <div class="predict-results" data-testid="predict-results">
      {withMetrics.length > 1 && sortable.length ? (
        <div class="predict-sort">
          <label class="field">
            <span>{t("pr.sortBy")}</span>
            <select value={sortBy} data-testid="predict-sort" onChange={(e) => setSortBy((e.currentTarget as HTMLSelectElement).value)}>
              <option value="">{t("pr.sortNone")}</option>
              {sortable.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                  {m.direction === "higher" ? " ↑" : m.direction === "lower" ? " ↓" : ""}
                </option>
              ))}
            </select>
          </label>
          {all.some((m) => !canRank(m)) ? <p class="hint">{t("pr.sortUnrankable")}</p> : null}
        </div>
      ) : null}
      {s.importedFrom ? (
        <p class="hint" data-testid="predict-imported">
          {t("pr.importedFrom", { from: s.importedFrom })}
        </p>
      ) : null}
      {withMetrics.length > 1 ? (
        <MetricsSideBySide
          runs={order
            .map((i) => ({ run: s.runs[i]!, rank: rankText(i) }))
            .filter((x) => x.run.result?.metrics)
            .map((x) => ({ label: x.run.label, result: x.run.result!, rank: x.rank }))}
        />
      ) : null}
      {s.runs.filter((r) => r.result).length > 1 ? <SignificanceTests pairs={s.pairs ?? []} /> : null}
      {order.map((i) => {
        const r = s.runs[i]!;
        return <RunCard key={r.key} runKey={r.key} label={r.label} rank={rankText(i)} result={r.result} error={r.error} index={i} datasetName={s.datasetName} />;
      })}
    </div>
  );
}

function MetricsSideBySide({ runs }: { runs: Array<{ label: string; result: NewDataPrediction; rank?: string | null }> }) {
  const ids = [...new Set(runs.flatMap((r) => r.result.metrics!.metrics.map((m) => m.id)))];
  const labelOf = (id: string) => runs.flatMap((r) => r.result.metrics!.metrics).find((m) => m.id === id);
  return (
    <section class="results-section" aria-labelledby="pr-cmp-title" data-testid="predict-compare">
      <h2 id="pr-cmp-title">{t("pr.compare")}</h2>
      <div class="table-scroll">
        <table class="profile-table metrics-table">
          <thead>
            <tr>
              <th scope="col">{t("tp.metric")}</th>
              {runs.map((r) => (
                <th key={r.label} scope="col">
                  {r.rank ? <span class="badge rank-badge">{r.rank}</span> : null} {r.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ids.map((id) => {
              const m = labelOf(id)!;
              return (
                <tr key={id}>
                  <th scope="row">
                    {m.label}
                    {m.direction === "higher" ? " ↑" : m.direction === "lower" ? " ↓" : ""}
                  </th>
                  {runs.map((r) => {
                    const v = r.result.metrics!.metrics.find((x) => x.id === id);
                    return <td key={r.label}>{v ? fmt(v.value) : "—"}</td>;
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p class="hint">{t("pr.compareNote")}</p>
    </section>
  );
}

const pv = (p: number) => (p < 0.001 ? "< 0.001" : p.toFixed(3));

function SignificanceTests({ pairs }: { pairs: PredictionPair[] }) {
  return (
    <section class="results-section" aria-labelledby="pr-tests-title" data-testid="predict-tests">
      <h2 id="pr-tests-title">{t("pr.tests")}</h2>
      {pairs.length ? (
        <ul class="plain-list">
          {pairs.map((p, i) => {
            const c = p.comparison;
            return (
              <li key={i} data-testid={`predict-pair-${i}`}>
                <strong>{t("pr.pair", { a: p.a, b: p.b })}</strong>
                {!c.comparable ? (
                  <p class="status-warn" data-testid={`predict-pair-guard-${i}`}>
                    {t("pr.notComparable", { reason: c.reason ?? "" })}
                  </p>
                ) : (
                  <ul>
                    {c.mcnemar ? <li>{t("pr.mcnemar", { a: p.a, b: p.b, ab: c.mcnemar.aRightBWrong, ba: c.mcnemar.aWrongBRight, p: pv(c.mcnemar.pValue) })}</li> : null}
                    {c.delong ? <li>{t("pr.delong", { aucA: fmt(c.delong.aucA), aucB: fmt(c.delong.aucB), p: pv(c.delong.pValue) })}</li> : null}
                    {p.errorTests?.pairedT ? <li>{t("pr.errT", { rows: p.errorTests.rows, d: fmt(p.errorTests.pairedT.meanDifference), p: pv(p.errorTests.pairedT.pValue) })}</li> : null}
                    {p.errorTests?.wilcoxon ? <li>{t("pr.errW", { p: pv(p.errorTests.wilcoxon.pValue) })}</li> : null}
                    {c.notes.map((n, j) => (
                      <li key={`n${j}`} class="hint">
                        {n}
                      </li>
                    ))}
                  </ul>
                )}
              </li>
            );
          })}
        </ul>
      ) : (
        <p class="hint">{t("pr.testsNeedTarget")}</p>
      )}
    </section>
  );
}

function RunCard({ runKey, label, rank, result, error, index, datasetName }: { runKey: string; label: string; rank?: string | null; result: NewDataPrediction | null; error: string | null; index: number; datasetName: string }) {
  const [rows, setRows] = useState(15);
  const [allMetrics, setAllMetrics] = useState(false);
  if (!result)
    return (
      <ResultCard title={rank ? `${rank} · ${label}` : label} status="error" testId={`predict-run-${index}`}>
        <p>{error}</p>
      </ResultCard>
    );
  const ex = result.extrapolation;
  const k = result.classLabels?.length ?? 0;
  const n = result.rowIds.length;
  return (
    <ResultCard
      title={rank ? `${rank} · ${label}` : label}
      status={result.warnings.length ? "warning" : "success"}
      testId={`predict-run-${index}`}
      facts={[
        { label: t("pr.rows"), value: String(n) },
        ...(result.thresholdApplied !== null ? [{ label: t("pr.thresholdUsed", { cls: result.positiveClass ?? "" }), value: String(result.thresholdApplied) }] : []),
        ...(ex ? [{ label: t("pr.flagged"), value: `${ex.flagged.filter(Boolean).length} / ${n}` }] : []),
        { label: t("pr.preprocessing"), value: result.embeddedPreprocessing ? t("pr.preprocessing.replayed") : t("pr.preprocessing.none") },
      ]}
      actions={
        <>
          <button
            type="button"
            class="header-btn"
            data-testid={`predict-download-${index}`}
            onClick={() => {
              downloadBlob(fileName({ type: "predictions", subject: datasetName, detail: label.split(" ")[0] ?? null, ext: "csv" }), newPredictionsCsv(result), "text/csv");
              markLatestDownloaded("prediction");
            }}
          >
            {t("pr.download")}
          </button>{" "}
          <button
            type="button"
            class="header-btn"
            data-testid={`predict-outputs-${index}`}
            onClick={() => {
              const o = outputsOfRun(runKey);
              if (!o) return toast(t("pr.outputsGone"), "error");
              downloadBlob(fileName({ type: "prediction-outputs", subject: datasetName, detail: o.model.manifest.algorithmId, ext: "json" }), JSON.stringify(o.outputs, null, 1), "application/json");
              toast(t("dl.done", { name: o.label }), "success");
            }}
          >
            {t("pr.downloadOutputs")}
          </button>{" "}
          <button
            type="button"
            class="header-btn"
            data-testid={`predict-visualize-${index}`}
            onClick={() => {
              const o = outputsOfRun(runKey);
              if (!o) return toast(t("pr.outputsGone"), "error");
              addImportedOutputs(`${o.label} — ${t("pr.onRows", { name: datasetName })}`, o.outputs, o.model, null);
              dashboardKey.value = OUTPUTS_DASHBOARD;
              navigate("visualize");
              toast(t("pr.sentToVisualize", { name: o.label }), "success");
            }}
          >
            {t("pr.visualize")}
          </button>
        </>
      }
    >
      {result.warnings.map((w) => (
        <p key={w} class="status-warn">
          {w}
        </p>
      ))}
      {ex && Object.values(ex.summary.perFeature).some((x) => x > 0) ? (
        <p class="hint" data-testid={`predict-extrapolation-${index}`}>
          {t("pr.outOfRange", {
            list: Object.entries(ex.summary.perFeature)
              .filter(([, v]) => v > 0)
              .map(([f, v]) => `${f} (${v})`)
              .join(", "),
          })}
        </p>
      ) : null}
      {result.metrics ? (
        <div class="table-scroll">
          <table class="profile-table metrics-table" data-testid={`predict-metrics-${index}`}>
            <thead>
              <tr>
                <th scope="col">{t("tp.metric")}</th>
                <th scope="col">{t("pr.value", { n: result.metrics.n })}</th>
                <th scope="col">{t("pr.ci")}</th>
              </tr>
            </thead>
            <tbody>
              {(allMetrics ? result.metrics.metrics : result.metrics.metrics.slice(0, 8)).map((m) => (
                <tr key={m.id}>
                  <th scope="row">{m.label}</th>
                  <td>{fmt(m.value)}</td>
                  <td>{m.ci ? `${fmt(m.ci.low)} – ${fmt(m.ci.high)}` : (m.note ?? "—")}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {result.metrics.metrics.length > 8 ? (
            <button type="button" class="link-btn" data-testid={`predict-all-metrics-${index}`} onClick={() => setAllMetrics(!allMetrics)}>
              {allMetrics ? t("pr.fewerMetrics") : t("pr.allMetrics", { n: result.metrics.metrics.length })}
            </button>
          ) : null}
        </div>
      ) : (
        <p class="hint">{t("pr.noTarget")}</p>
      )}
      <div class="table-scroll">
        <table class="profile-table" data-testid={`predict-preview-${index}`}>
          <thead>
            <tr>
              <th scope="col">{t("table.rowId")}</th>
              <th scope="col">{t("pr.prediction")}</th>
              {k ? <th scope="col">{t("pr.proba")}</th> : null}
              {ex ? <th scope="col">{t("pr.extrapolation")}</th> : null}
            </tr>
          </thead>
          <tbody>
            {result.rowIds.slice(0, rows).map((id, i) => (
              <tr key={id} class={ex?.flagged[i] ? "is-flagged" : ""}>
                <th scope="row">{id}</th>
                <td>{typeof result.predictions[i] === "number" ? fmt(result.predictions[i] as number) : String(result.predictions[i])}</td>
                {k ? <td>{result.proba ? fmt(Math.max(...result.proba.slice(i * k, i * k + k))) : "—"}</td> : null}
                {ex ? <td>{ex.flagged[i] ? (ex.outOfRange[i]!.length ? t("pr.outside", { cols: ex.outOfRange[i]!.join(", ") }) : t("pr.unusual", { p: fmt(ex.mahalanobisPercentile[i]) })) : ""}</td> : null}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {n > rows ? (
        <button type="button" class="link-btn" onClick={() => setRows(rows + 50)}>
          {t("pr.more", { n: Math.min(50, n - rows) })}
        </button>
      ) : null}
    </ResultCard>
  );
}
