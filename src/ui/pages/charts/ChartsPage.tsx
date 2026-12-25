/**
 * Visualize Data `#/visualize` (UI plan U11, MVP M1 rename, M5): a dashboard of chart cards per
 * dataset. Sources: session datasets, trainings of this session, and model outputs imported from
 * files. Top bar: Upload from the session (plots, trainings, prediction runs) and Upload
 * JSON / Image (a chart document, or a PNG / SVG / PDF exported by SpinoML [D16]).
 */
import { markTypesDownloaded } from "../../download-record";
import { DatasetProblems, problemsFor } from "../../components/DatasetProblems";
import { useEffect, useRef, useState } from "preact/hooks";
import { workspace } from "../../store/workspace";
import { navigate } from "../../router";
import { toast } from "../../store/notifications";
import { ChartCard, type CardDraw } from "./ChartCard";
import { addCard, cards, currentKey, dashboardKey, importChartItems, importedOutputs, recordPlotExport, OUTPUTS_DASHBOARD } from "./state";
import { ArtifactImport } from "../../components/ArtifactImport/ArtifactImport";
import { importTableFile } from "../import/state";
import type { SessionRecord } from "../../../registry/store";
import { documentOf, downloadDashboard, type PlotFormat } from "./exports";
import { t } from "../../../i18n/translate";
import { listCharts } from "../../../charts/registry";

export function ChartsPage() {
  const drawnRef = useRef(new Map<string, CardDraw>());
  const [, setTick] = useState(0);
  const [format, setFormat] = useState<PlotFormat>("png");
  const ws = workspace.value;
  const key = currentKey.value;
  if (!key) {
    return (
      <section class="page charts-page" data-testid="charts-page">
        <h1>{t("ch.title.page")}</h1>
        <TopBar />
        <p class="lead" data-testid="charts-empty">
          {t("ch.empty")}
        </p>
        <button type="button" class="primary charts-go-import" onClick={() => navigate("import")}>
          {t("data.goImport")}
        </button>
        <NoDataKinds />
      </section>
    );
  }
  const list = cards.value;
  const onDrawn = (d: CardDraw) => {
    drawnRef.current.set(d.card.id, d);
    setTick((x) => x + 1);
  };
  const ready = list.map((c) => drawnRef.current.get(c.id)).filter((d): d is CardDraw => !!d?.drawn);
  return (
    <section class="page charts-page" data-testid="charts-page">
      <h1>{t("ch.title.page")}</h1>
      <TopBar />
      <DatasetProblems name={ws.datasets.get(key)?.name ?? ""} problems={problemsFor(ws.datasets.get(key), () => [])} testId="charts-dataset-problems" />
      <div class="charts-toolbar">
        <label>
          {t("ch.dashboard")}{" "}
          <select value={key} data-testid="charts-dashboard" onChange={(e) => (dashboardKey.value = (e.currentTarget as HTMLSelectElement).value)}>
            {ws.order.map((id) => (
              <option key={id} value={id}>
                {ws.datasets.get(id)!.name}
                {ws.datasets.get(id)!.needsFixing ? ` — ${t("dp.needsFixing.short")}` : ""}
              </option>
            ))}
            {importedOutputs.value.length ? <option value={OUTPUTS_DASHBOARD}>{t("ch.outputsDashboard")}</option> : null}
          </select>
        </label>
        <button type="button" class="primary" data-testid="charts-add" disabled={!!ws.datasets.get(key)?.needsFixing} onClick={() => addCard()}>
          {t("ch.add")}
        </button>
        <select value={format} aria-label={t("ch.allFormat")} data-testid="charts-export-format" onChange={(e) => setFormat((e.currentTarget as HTMLSelectElement).value as PlotFormat)}>
          <option value="png">PNG</option>
          <option value="svg">SVG</option>
          <option value="pdf">PDF</option>
        </select>
        <button
          type="button"
          class="header-btn"
          disabled={!ready.length}
          data-testid="charts-export-all"
          onClick={() => {
            const items = ready.map((d) => ({ card: list.find((c) => c.id === d.card.id) ?? d.card, option: d.drawn!.option, ctx: d.ctx }));
            void downloadDashboard(key === OUTPUTS_DASHBOARD ? "model_outputs" : (ws.datasets.get(key)?.name ?? key), items, format)
              .then(async (names) => {
                if (!names.length) return;
                await Promise.all(items.map((x) => recordPlotExport(x.card, documentOf(x.card, x.ctx))));
                markTypesDownloaded("plot", "visualization");
              })
              .catch((err) => toast((err as Error).message, "error"));
          }}
        >
          {t("ch.exportAll", { n: ready.length })}
        </button>
      </div>
      {list.length ? null : <p class="hint">{t("ch.noCards")}</p>}
      <div class="chart-cards">
        {list.map((c, i) => (
          <ChartCard key={c.id} card={c} index={i} count={list.length} onDrawn={onDrawn} />
        ))}
      </div>
      {list.length ? (
        <div class="charts-add-bottom">
          <button type="button" class="header-btn" data-testid="charts-add-bottom" disabled={!!ws.datasets.get(key)?.needsFixing} onClick={() => addCard()}>
            + {t("ch.addBottom")}
          </button>
        </div>
      ) : null}
    </section>
  );
}

/** Without data the plot types stay listed, but cannot be chosen (MVP plan M8). */
function NoDataKinds() {
  const [tried, setTried] = useState(false);
  return (
    <div class="charts-toolbar" data-testid="charts-kinds-nodata">
      <label>
        {t("ch.kind")}{" "}
        <select disabled data-testid="charts-kind-nodata">
          {listCharts().map((k) => (
            <option key={k.kind} value={k.kind}>
              {k.label}
            </option>
          ))}
        </select>
      </label>
      <button type="button" class="header-btn" data-testid="charts-add-nodata" onClick={() => setTried(true)}>
        {t("ch.add")}
      </button>
      {tried ? (
        <p class="status-warn" role="alert" data-testid="charts-need-data">
          {t("ch.needData")}
        </p>
      ) : null}
    </div>
  );
}

/** A CSV dataset: the Import page's automatic scan, into the session, then its dashboard. */
async function uploadCsv(file: File): Promise<void> {
  try {
    const id = await importTableFile(file);
    const e = workspace.value.datasets.get(id);
    if (!e || e.needsFixing) {
      toast(t("ch.csvNeedsImport", { name: file.name }), "warning");
      return;
    }
    dashboardKey.value = id;
    toast(t("ch.csvAdded", { name: e.name }), "success");
  } catch (err) {
    toast(t("ch.csvFailed", { name: file.name, reason: (err as Error).message }), "error");
  }
}

function TopBar() {
  return (
    <div class="page-topbar page-topbar-start charts-uploads">
      <label class="header-btn file-btn" data-testid="charts-upload-csv">
        {t("ch.uploadCsv")}
        <input
          type="file"
          accept=".csv,.tsv,.txt,text/csv,text/plain,text/tab-separated-values"
          hidden
          data-testid="charts-upload-csv-file"
          onChange={(e) => {
            const input = e.currentTarget as HTMLInputElement;
            const f = input.files?.[0];
            input.value = "";
            if (f) void uploadCsv(f);
          }}
        />
      </label>
      <ArtifactImport
        accepted={["plot"]}
        formats={[]}
        wrongFile={t("ch.notPlotImage")}
        note={null}
        fileLabel={t("ch.uploadImage")}
        accept=".png,.svg,.pdf,image/png,image/svg+xml,application/pdf"
        testId="charts-upload"
        onImport={(items, from) => importChartItems(items, from.name, null).then((m) => void toast(m, "success"))}
      />
      <ArtifactImport
        accepted={[]}
        formats={["spinoml-model-outputs"]}
        wrongFile={t("ch.notOutputs")}
        note={null}
        fileLabel={t("ch.uploadOutputs")}
        accept=".json,application/json"
        testId="charts-upload-outputs"
        onImport={(items, from) => importChartItems(items, from.name, null).then((m) => void toast(m, "success"))}
      />
      <p class="hint artifact-import-note" data-testid="charts-upload-note">
        {t("ch.uploadNote")}
      </p>
    </div>
  );
}
