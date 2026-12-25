/**
 * Train results (UI plan U8.3–U8.5): the model's charts inline with the result ↔ data link,
 * what the model learned, exports (model, predictions, metrics, report) and "predictions as a new
 * dataset" (held-out rows only).
 */
import { modelJsonText } from "../../../registry/formats";
import { useMemo, useState } from "preact/hooks";
import { computeChart, getChart, listCharts } from "../../../charts/registry";
import "../../../charts/specs";
import type { ExperimentResult } from "../../../evaluation/protocol";
import { buildModelFileV2 } from "../../../evaluation/model-file";
import { buildReportModel, renderReportHtml, renderReportMarkdown } from "../../../report";
import { addDerivedDataset, setRole } from "../../../workspace/workspace";
import { ChartView } from "../../components/ChartView";
import { downloadBlob, downloadName } from "../../download";
import { fileName, markLatestDownloaded } from "../../download-record";
import { wasmExports } from "../../store";
import { workspace } from "../../store/workspace";
import { toast } from "../../store/notifications";
import { navigate } from "../../router";
import { cellText } from "../../components/table-model";
import { fitState, trainData } from "./state";
import { FoldView } from "./Advanced";
import { buildLinearForeignPayload, foreignPayloadToJson, listForeignOffers } from "../../../export/foreign";
import { introspectionTables, metricsCsv, metricsJson, outputsFile, predictionDataset, predictionsCsv, type IntroTable } from "./results";
import { t } from "../../../i18n/translate";

const DEFAULT_CHART: Record<string, string> = { regression: "pred_vs_actual", binary: "confusion", multiclass: "confusion", clustering: "cluster_scatter", anomaly: "anomaly_scores", decomposition: "scree" };

/** Model charts that work on a finished run (no refit). */
function modelCharts() {
  return listCharts("model").filter((s) => !s.refits && s.inputs.needs.every((n) => n === "run" || n === "dataset") && !s.inputs.columns);
}

export function ResultsPanel({ r }: { r: ExperimentResult }) {
  return (
    <div class="results-panel" data-testid="train-results-panel">
      <ModelCharts r={r} />
      <FoldView r={r} metric={null} />
      <Introspection r={r} />
      <Exports r={r} />
    </div>
  );
}

function ModelCharts({ r }: { r: ExperimentResult }) {
  const f = fitState.value!;
  const specs = useMemo(modelCharts, []);
  const [kind, setKind] = useState<string>(DEFAULT_CHART[r.task] ?? specs[0]?.kind ?? "");
  const [picked, setPicked] = useState<string[] | null>(null);
  const ctx = { exports: wasmExports()!, run: r, ...(f.dataset ? { dataset: f.dataset } : {}) };
  const chart = useMemo(() => {
    try {
      return { value: computeChart(kind, ctx), error: null };
    } catch (err) {
      return { value: null, error: (err as Error).message };
    }
  }, [kind, r]);
  const spec = kind ? getChart(kind) : null;
  const rows = picked && f.dataset ? picked.slice(0, 10).map((id) => f.dataset!.rowIds.indexOf(id)).filter((i) => i >= 0) : [];
  return (
    <section class="results-section" aria-labelledby="tp-charts-title">
      <h3 id="tp-charts-title">{t("tp.charts")}</h3>
      <label>
        {t("tp.chart")}{" "}
        <select value={kind} data-testid="train-chart" onChange={(e) => (setKind((e.currentTarget as HTMLSelectElement).value), setPicked(null))}>
          {specs.map((s) => (
            <option key={s.kind} value={s.kind}>
              {s.label}
            </option>
          ))}
        </select>
      </label>
      {spec ? <p class="hint">{spec.doc}</p> : null}
      {chart.value ? (
        <ChartView
          option={chart.value.option}
          label={spec?.label ?? kind}
          testId="train-chart-view"
          onPick={
            spec?.rowsAt
              ? (p) => {
                  try {
                    setPicked(spec.rowsAt!(chart.value!.data, p, ctx));
                  } catch {
                    setPicked([]);
                  }
                }
              : undefined
          }
        />
      ) : (
        <p class="hint" data-testid="train-chart-na">
          {chart.error}
        </p>
      )}
      {spec?.rowsAt ? <p class="hint">{t("tp.chartClick")}</p> : null}
      {picked ? (
        <div class="picked-rows" data-testid="train-picked">
          <p>
            <strong>{t("tp.pickedRows", { n: picked.length })}</strong>
          </p>
          {rows.length && f.dataset ? (
            <div class="table-scroll">
              <table class="profile-table">
                <thead>
                  <tr>
                    <th scope="col">{t("table.rowId")}</th>
                    {f.dataset.columns.map((c) => (
                      <th key={c.meta.id} scope="col">
                        {c.meta.name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.map((i) => (
                    <tr key={i}>
                      <th scope="row">{f.dataset!.rowIds[i]}</th>
                      {f.dataset!.columns.map((c) => (
                        <td key={c.meta.id}>{cellText(c, i)}</td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}

function IntroTableView({ table, first, testId }: { table: IntroTable; first: string; testId: string }) {
  return (
    <div class="table-scroll">
      <table class="profile-table" data-testid={testId}>
        <thead>
          <tr>
            <th scope="col">{first}</th>
            {table.columns.map((c) => (
              <th key={c} scope="col">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {table.rows.map((row) => (
            <tr key={row.name}>
              <th scope="row">{row.name}</th>
              {row.values.map((v, i) => (
                <td key={i}>{v}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Introspection({ r }: { r: ExperimentResult }) {
  const { perFeature, inference, scalars } = introspectionTables(r);
  if (!perFeature && !inference && !scalars.length) return null;
  return (
    <section class="results-section" aria-labelledby="tp-intro-title" data-testid="train-introspection">
      <h3 id="tp-intro-title">{t("tp.learned")}</h3>
      {perFeature ? <IntroTableView table={perFeature} first={t("tp.feature")} testId="train-intro-features" /> : null}
      {inference ? (
        <>
          <p class="hint">{t("tp.inference")}</p>
          <IntroTableView table={inference} first={t("tp.term")} testId="train-intro-inference" />
        </>
      ) : null}
      {scalars.length ? (
        <dl class="kv-list">
          {scalars.map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>{v.length > 60 ? v : <code>{v}</code>}</dd>
            </div>
          ))}
        </dl>
      ) : null}
    </section>
  );
}

function Exports({ r }: { r: ExperimentResult }) {
  const f = fitState.value!;
  const d = trainData.value;
  const base = fileName({ type: "training", subject: f.datasetName, detail: r.algorithmId, ext: "x" }).replace(/\.x$/, "");
  const [busy, setBusy] = useState(false);
  const run = (fn: () => Promise<void> | void) => {
    setBusy(true);
    void Promise.resolve()
      .then(fn)
      .then(() => markLatestDownloaded("trainingRun", "training"))
      .catch((err) => toast((err as Error).message, "error"))
      .finally(() => setBusy(false));
  };
  const reportModel = () => buildReportModel(wasmExports()!, r, { title: `${r.algorithmId} — ${f.datasetName}` });
  return (
    <section class="results-section" aria-labelledby="tp-export-title" data-testid="train-exports">
      <h3 id="tp-export-title">{t("tp.exports")}</h3>
      {f.preprocessing?.fitted ? (
        <p class="hint" data-testid="train-prep-kept">
          {t("tp.prepKept", { n: f.preprocessing.fitted.steps.length })}
        </p>
      ) : f.preprocessing?.unknown ? (
        <p class="status-warn" data-testid="train-prep-unknown">
          {t("tp.prepUnknown", { reason: f.preprocessing.unknown })}
        </p>
      ) : null}
      <div class="export-buttons">
        <button
          type="button"
          class="header-btn"
          disabled={busy}
          data-testid="train-export-model"
          onClick={() =>
            run(async () => {
              const ds = f.dataset;
              const cols = ds ? ds.columns.filter((c) => r.featureNames.includes(c.meta.name)).map((c) => ({ name: c.meta.name, type: c.meta.storedType, ...(c.meta.categories ? { categories: c.meta.categories } : {}) })) : [];
              const file = await buildModelFileV2(r, { inputColumns: cols, fittedPipeline: f.preprocessing?.fitted ?? null });
              downloadBlob(`${base}_model.json`, modelJsonText(file), "application/json");
            })
          }
        >
          {t("tp.exp.model")}
        </button>
        <button type="button" class="header-btn" disabled={busy || r.task === "decomposition"} data-testid="train-export-predictions" onClick={() => run(() => downloadBlob(`${base}_predictions.csv`, predictionsCsv(r, f.evalLabel), "text/csv"))}>
          {r.oof ? t("tp.exp.oof") : t("tp.exp.predictions")}
        </button>
        <button type="button" class="header-btn" disabled={busy} data-testid="train-export-metrics-csv" onClick={() => run(() => downloadBlob(`${base}_metrics.csv`, metricsCsv(r, f.evalLabel), "text/csv"))}>
          {t("tp.exp.metricsCsv")}
        </button>
        <button type="button" class="header-btn" disabled={busy || r.task === "decomposition"} data-testid="train-export-outputs" onClick={() => run(() => downloadBlob(`${base}_outputs.json`, JSON.stringify(outputsFile(r, f.evalLabel), null, 2), "application/json"))}>
          {t("tp.exp.outputs")}
        </button>
        <button type="button" class="header-btn" disabled={busy} data-testid="train-export-metrics-json" onClick={() => run(() => downloadBlob(`${base}_metrics.json`, metricsJson(r, f.evalLabel), "application/json"))}>
          {t("tp.exp.metricsJson")}
        </button>
        <button type="button" class="header-btn" disabled={busy} data-testid="train-export-report-html" onClick={() => run(() => downloadBlob(`${base}_report.html`, renderReportHtml(reportModel()), "text/html"))}>
          {t("tp.exp.reportHtml")}
        </button>
        <button type="button" class="header-btn" disabled={busy} data-testid="train-export-report-md" onClick={() => run(() => downloadBlob(`${base}_report.md`, renderReportMarkdown(reportModel()), "text/markdown"))}>
          {t("tp.exp.reportMd")}
        </button>
        {listForeignOffers(r.algorithmId).some((o) => o.offered) ? (
          <button
            type="button"
            class="header-btn"
            disabled={busy}
            data-testid="train-export-foreign"
            title={t("tp.exp.foreignHelp")}
            onClick={() =>
              run(async () => {
                const file = await buildModelFileV2(r, {});
                downloadBlob(`${base}_linear_payload.json`, foreignPayloadToJson(buildLinearForeignPayload(file)), "application/json");
              })
            }
          >
            {t("tp.exp.foreign")}
          </button>
        ) : null}
        <button
          type="button"
          class="header-btn"
          disabled={busy}
          data-testid="train-export-print"
          onClick={() =>
            run(() => {
              const w = window.open("", "_blank");
              if (!w) throw new Error(t("tp.exp.popup"));
              w.document.open();
              w.document.write(renderReportHtml(reportModel()));
              w.document.close();
              w.focus();
              w.print();
            })
          }
        >
          {t("tp.exp.print")}
        </button>
      </div>
      {d && f.dataset && f.dataset.id === d.dataset.id && r.task !== "decomposition" && r.protocol.kind !== "none" ? (
        <p>
          <button
            type="button"
            class="link-btn"
            disabled={busy}
            data-testid="train-add-predictions"
            onClick={() =>
              run(async () => {
                let ws = workspace.value;
                let id = `${d.entry.id}-predictions`;
                for (let k = 2; ws.datasets.has(id); k++) id = `${d.entry.id}-predictions-${k}`;
                const { dataset, outputIds } = await predictionDataset(r, d.dataset, id, f.evalLabel);
                ws = addDerivedDataset(ws, { name: `${d.entry.name} — ${r.oof ? "out-of-fold" : "test"} predictions (${r.algorithmId})`, dataset, parentId: d.entry.id }).workspace;
                for (const c of outputIds) ws = setRole(ws, id, c, "exclude").workspace;
                workspace.value = ws;
                toast(t("tp.addedPredictions", { n: dataset.rowIds.length }), "success", { label: t("imp.goData"), run: () => navigate("data") });
              })
            }
          >
            {t("tp.addPredictions")}
          </button>{" "}
          <span class="hint">{t("tp.addPredictionsHelp")}</span>
        </p>
      ) : null}
    </section>
  );
}
