/**
 * Charts page state (UI plan U11): one dashboard per dataset, made of chart cards. A card is a
 * chart kind from the engine registry, a data source (a session dataset version, or a model trained
 * in this session), its columns / group / facet, the spec's options and the export settings.
 * Dashboards are kept in the session database when local storage is allowed.
 */
import { computed, effect, signal } from "@preact/signals";
import type { EChartsOption } from "echarts";
import { computeChartAsync, getChart, listCharts, type ChartContext, type ChartSpec } from "../../../charts/registry";
import { facetChart } from "../../../charts/facets";
import { DEFAULT_EXPORT } from "../../../charts/export";
import type { ChartExportSettings } from "../../../charts/document";
import { outputsFile } from "../train/results";
import { buildModelFileV2 } from "../../../evaluation/model-file";
import { modelJsonText } from "../../../registry/formats";
import { NEEDS_FITTED_MODEL, outputsAsRun } from "../../../charts/outputs-run";
import { canFacetKind, kindsForSource, outputsBlockCore } from "../../../app-core/charts";
import type { ChartDocument } from "../../../charts/document";
import type { ModelOutputsFile, PredictionRunFile } from "../../../registry/formats";
import type { SpinomlModelFile } from "../../../models/bundle";
import { addRecord, saveAuto, saveExplicit, type SessionRecord, type NewRecord } from "../../../registry/store";
import "../../../charts/specs";
import type { ParamValues } from "../../../core/params";
import type { CanonicalDataset } from "../../../dataset/types";
import { workspace, defaultDatasetId } from "../../store/workspace";
import { wasmExports } from "../../store";
import { trainedModels } from "../train/state";
import { normalizeValues, paramDefaults, plotDefaultKey, recordUse } from "../../../remembered/store";

export type ChartSource = { type: "dataset"; id: string; version: number | null } | { type: "run"; modelId: string } | { type: "outputs"; key: string };

/** Model outputs imported from a file (MVP plan M5.1), with the model when it came too. */
export interface ImportedOutputs {
  key: string;
  label: string;
  outputs: ModelOutputsFile;
  model: SpinomlModelFile | null;
  /** The session record it came from (to fetch the model later). */
  recordId: string | null;
}
export const importedOutputs = signal<ImportedOutputs[]>([]);
/** Dashboard of the imported outputs when the session has no dataset. */
export const OUTPUTS_DASHBOARD = "__outputs__";

export interface ChartCardSpec {
  id: string;
  kind: string;
  source: ChartSource;
  /** Column NAMES (a card works on another version or dataset with the same names). */
  columns: string[];
  groupBy: string | null;
  facetBy: string | null;
  options: ParamValues;
  title: string;
  export: ChartExportSettings;
  /** "Redraw after each change" (M8; off by default): on, the plot redraws by itself and is not saved automatically. */
  redraw?: boolean;
}

export const dashboards = signal<Record<string, ChartCardSpec[]>>({});
/** Dashboard shown (a dataset id; null = the first dataset). */
export const dashboardKey = signal<string | null>(null);

export const currentKey = computed<string | null>(() => {
  const k = dashboardKey.value;
  if (k && (workspace.value.datasets.has(k) || (k === OUTPUTS_DASHBOARD && importedOutputs.value.length))) return k;
  return defaultDatasetId(workspace.value) ?? (importedOutputs.value.length ? OUTPUTS_DASHBOARD : null);
});

export const cards = computed<ChartCardSpec[]>(() => (currentKey.value ? (dashboards.value[currentKey.value] ?? []) : []));

function setCards(list: ChartCardSpec[]): void {
  const k = currentKey.value;
  if (!k) return;
  dashboards.value = { ...dashboards.value, [k]: list };
}

let n = 1;
const newId = () => `chart_${Date.now().toString(36)}_${n++}`;

/** Chart kinds a source can draw (dataset: data charts; model: model and refit charts). */
export function kindsFor(source: ChartSource): ChartSpec[] {
  return kindsForSource(source.type);
}

/** The first chart offered for a source: one that fits its task (a model's) or the registry's first. */
export function defaultKind(source: ChartSource): string {
  const ks = kindsFor(source);
  let task: string | null = null;
  if (source.type === "run") task = trainedModels.value.find((m) => m.id === source.modelId)?.result.task ?? null;
  if (source.type === "outputs") {
    const o = importedOutputs.value.find((x) => x.key === source.key)?.outputs;
    task = o ? (o.labels ? (o.labels.length > 2 ? "multiclass" : "binary") : o.task) : null;
  }
  const want = task === "binary" || task === "multiclass" ? "confusion" : task === "regression" ? "pred_vs_actual" : task === "clustering" ? "cluster_scatter" : task === "anomaly" ? "anomaly_scores" : task === "decomposition" ? "scree" : null;
  return ks.find((k) => k.kind === want)?.kind ?? ks[0]!.kind;
}

export function addCard(kind?: string, source?: ChartSource): string {
  const k = currentKey.value;
  if (!k) throw new Error("No dataset in the session yet.");
  // Once it has a plot, the dashboard stays shown (a dataset added later does not replace it).
  dashboardKey.value ??= k;
  const src: ChartSource = source ?? (k === OUTPUTS_DASHBOARD ? { type: "outputs", key: importedOutputs.value[0]!.key } : { type: "dataset", id: k, version: null });
  const spec = getChart(kind ?? defaultKind(src));
  const card: ChartCardSpec = { id: newId(), kind: spec.kind, source: src, columns: [], groupBy: null, facetBy: null, options: {}, title: "", export: { ...DEFAULT_EXPORT } };
  setCards([...cards.value, card]);
  return card.id;
}

/** Facets split a dataset: not for charts drawn from a model run, nor for charts that refit the model. */
export function canFacet(card: Pick<ChartCardSpec, "kind" | "source">): boolean {
  return canFacetKind(card.kind, card.source.type);
}

export function updateCard(id: string, patch: Partial<ChartCardSpec>): void {
  setCards(
    cards.value.map((c) => {
      if (c.id !== id) return c;
      const next = { ...c, ...patch };
      // A facet chosen for another chart or source does not follow to one that cannot be split.
      return next.facetBy && !canFacet(next) ? { ...next, facetBy: null } : next;
    }),
  );
}

export function duplicateCard(id: string): void {
  const i = cards.value.findIndex((c) => c.id === id);
  if (i < 0) return;
  const copy = { ...cards.value[i]!, id: newId(), title: cards.value[i]!.title ? `${cards.value[i]!.title} (copy)` : "" };
  setCards([...cards.value.slice(0, i + 1), copy, ...cards.value.slice(i + 1)]);
}

export function moveCard(id: string, delta: number): void {
  const list = [...cards.value];
  const i = list.findIndex((c) => c.id === id);
  const j = i + delta;
  if (i < 0 || j < 0 || j >= list.length) return;
  [list[i], list[j]] = [list[j]!, list[i]!];
  setCards(list);
}

export function removeCard(id: string): void {
  setCards(cards.value.filter((c) => c.id !== id));
}

/** Dataset a dataset source points at (its active version unless a version is chosen). */
export function sourceDataset(src: ChartSource): CanonicalDataset | null {
  if (src.type === "run") return trainedModels.value.find((m) => m.id === src.modelId)?.dataset ?? null;
  if (src.type === "outputs") {
    const o = importedOutputs.value.find((x) => x.key === src.key);
    return o ? datasetWithFingerprint(o.outputs.datasetFingerprint) : null;
  }
  const e = workspace.value.datasets.get(src.id);
  if (!e) return null;
  const v = src.version === null ? e.activeVersion : src.version;
  return (e.versions.find((x) => x.version === v) ?? e.versions[e.versions.length - 1]!).dataset;
}

export function contextFor(card: ChartCardSpec): ChartContext | null {
  const ex = wasmExports();
  if (!ex) return null;
  if (card.source.type === "dataset") {
    const ds = sourceDataset(card.source);
    return ds ? { exports: ex, dataset: ds } : null;
  }
  if (card.source.type === "outputs") {
    const key = card.source.key;
    const o = importedOutputs.value.find((x) => x.key === key);
    if (!o) return null;
    const ds = datasetWithFingerprint(o.outputs.datasetFingerprint);
    return { exports: ex, run: outputsAsRun(o.outputs, o.model, ex), ...(ds ? { dataset: ds } : {}) };
  }
  const id = card.source.modelId;
  const m = trainedModels.value.find((x) => x.id === id);
  if (!m) return null;
  return { exports: ex, run: m.result, ...(m.dataset ? { dataset: m.dataset } : {}), experiment: m.experiment };
}

/** Rows beyond which a chart waits for "Draw" instead of redrawing on every change. */
export const AUTO_DRAW_MAX_ROWS = 100_000;

/**
 * With "Redraw after each change" on: why this card still waits for Display Plot (null: it redraws by
 * itself). With the checkbox off every plot waits for Display Plot.
 */
export function manualReason(card: ChartCardSpec, ctx: ChartContext | null): string | null {
  const spec = getChart(card.kind);
  if (spec.refits) return "This chart refits the model many times: press Display Plot when the settings are ready.";
  const rows = ctx?.dataset?.rowIds.length ?? 0;
  if (rows > AUTO_DRAW_MAX_ROWS) return `${rows.toLocaleString("en")} rows: press Display Plot when the settings are ready.`;
  return null;
}

/** The card redraws after each change (checkbox on, and nothing makes it wait). */
export function redrawsByItself(card: ChartCardSpec, ctx: ChartContext | null): boolean {
  return !!card.redraw && manualReason(card, ctx) === null;
}

export interface Drawn {
  option: EChartsOption;
  data: unknown;
  warnings: string[];
}

/** Compute one card (faceted when a facet column is set). */
/** The chart's options in force: the default of this kind (remembered values), then the card's. */
export function cardOptions(card: ChartCardSpec): ParamValues {
  return { ...paramDefaults(plotDefaultKey(card.kind), getChart(card.kind).options), ...card.options };
}

export async function drawCard(card: ChartCardSpec, ctx: ChartContext): Promise<Drawn> {
  if (card.source.type === "outputs") {
    const why = outputsChartBlock(card);
    if (why) throw new Error(why);
    if (getChart(card.kind).inputs.needs.includes("dataset") && !ctx.dataset) throw new Error("This chart also reads the data the model was evaluated on: import that dataset (same rows) first.");
  }
  const req = { columns: card.columns, groupBy: card.groupBy, options: cardOptions(card) };
  if (card.facetBy && canFacet(card)) {
    const r = await facetChart(card.kind, ctx, req, card.facetBy);
    usedOptions(card);
    return { option: r.option, data: null, warnings: r.dropped.length ? [`${r.dropped.length} group(s) not drawn (at most 12 panels): ${r.dropped.slice(0, 5).join(", ")}${r.dropped.length > 5 ? "…" : ""}.`] : [] };
  }
  const r = await computeChartAsync(card.kind, ctx, req);
  usedOptions(card);
  return { option: r.option, data: r.data, warnings: [] };
}

/**
 * A drawn chart's options become the default of its kind (remembered values).
 * While charts redraw after each change, the edits of one card update that default in place.
 */
function usedOptions(card: ChartCardSpec): void {
  const specs = getChart(card.kind).options;
  recordUse(plotDefaultKey(card.kind), normalizeValues(cardOptions(card), specs), card.redraw ? { coalesce: card.id } : {});
}

// ── Imported outputs and plots (MVP plan M5.1, M5.4) ─────────────────────

/** A session dataset (any version) with this fingerprint. */
export function datasetWithFingerprint(fp: string): CanonicalDataset | null {
  for (const id of workspace.value.order) {
    const e = workspace.value.datasets.get(id)!;
    const v = e.versions.find((x) => x.dataset.fingerprint === fp);
    if (v) return v.dataset;
  }
  return null;
}

/** Why an outputs card cannot draw this kind yet (the fitted model is missing), or null. */
export function outputsChartBlock(card: ChartCardSpec): string | null {
  if (card.source.type !== "outputs") return null;
  const key = card.source.key;
  const o = importedOutputs.value.find((x) => x.key === key);
  return o ? outputsBlockCore(card.kind, o.outputs, o.model) : null;
}

let outN = 1;
export function addImportedOutputs(label: string, outputs: ModelOutputsFile, model: SpinomlModelFile | null, recordId: string | null): ImportedOutputs {
  const o: ImportedOutputs = { key: `o${Date.now().toString(36)}_${outN++}`, label, outputs, model, recordId };
  importedOutputs.value = [...importedOutputs.value, o];
  return o;
}

export function attachModel(key: string, model: SpinomlModelFile): void {
  importedOutputs.value = importedOutputs.value.map((o) => (o.key === key ? { ...o, model } : o));
}

/** A run source for a plot that shows a model: the session's trainings first, then imported outputs. */
function runSourceFor(doc: ChartDocument): ChartSource | null {
  const algo = doc.source?.runAlgorithm ?? null;
  const tm = trainedModels.value.find((m) => !algo || m.result.algorithmId === algo);
  if (tm) return { type: "run", modelId: tm.id };
  const o = [...importedOutputs.value].reverse().find((x) => !algo || x.outputs.algorithmId === algo) ?? importedOutputs.value[importedOutputs.value.length - 1];
  return o ? { type: "outputs", key: o.key } : null;
}

/** A card re-drawn from a plot document (a JSON file or an image exported by SpinoML). */
export function addCardFromDocument(doc: ChartDocument): string {
  const spec = getChart(doc.kind);
  const dataOnly = spec.inputs.needs.every((x) => x === "dataset");
  let src: ChartSource | null;
  if (dataOnly) {
    const k = currentKey.value && currentKey.value !== OUTPUTS_DASHBOARD ? currentKey.value : null;
    if (!k) throw new Error("This plot is drawn from a dataset: import a dataset first, then open the plot again.");
    src = { type: "dataset", id: k, version: null };
  } else {
    src = runSourceFor(doc);
    if (!src) throw new Error("This plot shows a model's outputs: import the training (or its outputs) first, then open the plot again.");
  }
  if (!currentKey.value) throw new Error("No dataset or model outputs in the session yet.");
  const card: ChartCardSpec = {
    id: newId(),
    kind: spec.kind,
    source: src,
    columns: doc.columns ?? [],
    groupBy: doc.groupBy ?? null,
    facetBy: doc.facet?.by ?? null,
    options: doc.options ?? {},
    title: doc.title ?? "",
    export: { ...DEFAULT_EXPORT, ...(doc.export ?? {}) },
  };
  setCards([...cards.value, card]);
  // Opened from a file: displayed as soon as the card is on the page (MVP: no click needed).
  openedCards.add(card.id);
  return card.id;
}

/** Cards just opened from a file, to display once without a click (and without saving them again). */
export const openedCards = new Set<string>();

/** Plots, trainings (outputs, with the model when present) and prediction runs (outputs of each model). */
export async function importChartItems(items: Array<{ format: string; value: unknown }>, from: string, recordId: string | null = null): Promise<string> {
  const notes: string[] = [];
  const model = items.find((i) => i.format === "spinoml-model")?.value as SpinomlModelFile | undefined;
  for (const it of items) {
    if (it.format === "spinoml-model-outputs") {
      const o = it.value as ModelOutputsFile;
      addImportedOutputs(`${o.algorithmId} — ${from}`, o, model ?? null, recordId);
      notes.push(`Model outputs added as a source: ${from}.`);
    } else if (it.format === "spinoml-prediction-run") {
      const run = it.value as PredictionRunFile;
      run.outputs.forEach((x, i) => {
        if (x.output) addImportedOutputs(x.model, x.output, (run.models[i] as unknown as SpinomlModelFile) ?? null, recordId);
      });
      notes.push(`${run.outputs.length} model output(s) added as sources.`);
    }
  }
  // Plots last: their model source may be the outputs just added.
  for (const it of items) {
    if (it.format === "spinoml-chart") {
      addCardFromDocument(it.value as ChartDocument);
      notes.push(`Plot added: ${(it.value as ChartDocument).title || getChart((it.value as ChartDocument).kind).label}.`);
    }
  }
  if (!notes.length) throw new Error("Nothing to draw in this element (a plot, model outputs or a prediction run).");
  return notes.join(" ");
}

// ── Save Plot (MVP plan M5.2, 2.2) ────────────────────────────────────────

export const plotSaveSkipped = signal<Record<string, boolean>>({});

export async function plotRecord(card: ChartCardSpec, doc: ChartDocument): Promise<Omit<NewRecord, "how">> {
  const ds = sourceDataset(card.source);
  const name = card.source.type === "dataset" ? (workspace.value.datasets.get(card.source.id)?.name ?? null) : null;
  let srcLabel = name ?? "dataset";
  // A plot of a model keeps that model's outputs (and the model when the chart reads it), so it redraws anywhere.
  const slots: Record<string, unknown> = { chart: doc };
  const src = card.source;
  if (src.type === "run") {
    const m = trainedModels.value.find((x) => x.id === src.modelId);
    srcLabel = m?.label ?? "model";
    if (m) {
      slots.outputs = outputsFile(m.result);
      if (NEEDS_FITTED_MODEL.has(card.kind)) slots.model = JSON.parse(modelJsonText(await buildModelFileV2(m.result, { inputColumns: m.inputColumns }))) as unknown;
    }
  } else if (src.type === "outputs") {
    const o = importedOutputs.value.find((x) => x.key === src.key);
    srcLabel = o?.label ?? "model outputs";
    if (o) {
      slots.outputs = o.outputs;
      if (o.model && NEEDS_FITTED_MODEL.has(card.kind)) slots.model = JSON.parse(modelJsonText(o.model)) as unknown;
    }
  }
  return {
    type: "plot",
    source: { page: "visualize", datasetName: name, datasetFingerprint: ds?.fingerprint ?? (slots.outputs as ModelOutputsFile | undefined)?.datasetFingerprint ?? null },
    title: card.title || getChart(card.kind).label,
    facts: [
      { label: "Chart", value: getChart(card.kind).label },
      { label: "Source", value: srcLabel },
      ...(card.columns.length ? [{ label: "Columns", value: card.columns.join(", ") }] : []),
    ],
    slots,
  };
}

const plotKey = (card: ChartCardSpec) => `visualize/plot:${card.id}`;

/** The main element of a saved plot: the plot with its data, referencing the plot element. */
async function addVisualization(base: Omit<NewRecord, "how">, plot: SessionRecord, how: "auto" | "manual"): Promise<void> {
  await addRecord({ ...base, type: "visualization", refs: { plot: [plot.id] }, how });
}

/** "Save plot" (redraw on): null when it equals the last explicit save of this card. */
export async function savePlot(card: ChartCardSpec, doc: ChartDocument): Promise<SessionRecord | null> {
  plotSaveSkipped.value = { ...plotSaveSkipped.value, [card.id]: false };
  const base = await plotRecord(card, doc);
  const rec = await saveExplicit(plotKey(card), base);
  if (rec) {
    lastAuto.set(card.id, JSON.stringify(doc));
    await addVisualization(base, rec, "manual");
  }
  return rec;
}

const lastAuto = new Map<string, string>();

/** A plot opened from the session is already there: displaying it saves nothing; only a change does. */
export function markPlotShown(card: ChartCardSpec, doc: ChartDocument): void {
  lastAuto.set(card.id, JSON.stringify(doc));
}

/**
 * A plot displayed with "Redraw after each change" off is saved automatically (plot and main element),
 * unless it equals the last one saved for this card. Null when skipped.
 */
export async function recordDrawnPlot(card: ChartCardSpec, doc: ChartDocument): Promise<SessionRecord | null> {
  const text = JSON.stringify(doc);
  if (lastAuto.get(card.id) === text) return null;
  try {
    const base = await plotRecord(card, doc);
    const r = await saveAuto(plotKey(card), base);
    lastAuto.set(card.id, text);
    if (!r.record) return null;
    await addVisualization(base, r.record, "auto");
    return r.record;
  } catch {
    return null;
  }
}

/** Every export records the plot, unless it equals the last Save Plot of the card. */
export async function recordPlotExport(card: ChartCardSpec, doc: ChartDocument): Promise<void> {
  try {
    const r = await saveAuto(plotKey(card), await plotRecord(card, doc));
    plotSaveSkipped.value = { ...plotSaveSkipped.value, [card.id]: r.skippedSameAs !== null };
  } catch {
    /* the session registry is a convenience: the plot is drawn anyway */
  }
}

// ── Work in progress (Plan MVP Improvement §2.5) ────────────────────────────
interface VisualizeSnapshot {
  dashboards: Record<string, ChartCardSpec[]>;
  dashboardKey: string | null;
}
