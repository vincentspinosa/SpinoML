/**
 * Report model (engines plan 7.6, R-G1 / R-G5 / V-G1): everything a report shows, built from an
 * evaluation run: data and lineage, the preprocessing script with each operation's
 * documentation, the model and all its parameters, the protocol, metric summaries per split
 * with baselines, the metric report with confidence intervals and its tables, model details,
 * optional comparison / subgroups / permutation importance, charts, every metric definition,
 * warnings and all versions. Renderers: html.ts, markdown.ts.
 */
import type { EngineExports } from "../engine/types";
import { APP_VERSION, ENGINE_ID } from "../engine/types";
import type { ExperimentInput, ExperimentResult, EvaluationProtocol } from "../evaluation/protocol";
import type { SubgroupReport } from "../evaluation/subgroups";
import type { ModelComparison } from "../experiments/compare-models";
import { getOperation, hasOperation } from "../pipeline/registry";
import "../pipeline/ops";
import { getAlgorithm, isClassificationTask } from "../models/registry";
import { evaluateMetrics, type EvaluateOptions, type MetricReport } from "../metrics/evaluate";
import { getMetric, type MetricInput } from "../metrics/registry";
import { buildReportCharts, type ReportChart } from "./charts";

export interface ReportTable {
  title: string;
  columns: string[];
  rows: Array<Array<string | number | null>>;
  note?: string;
}

export interface ReportModel {
  title: string;
  createdAt: string;
  versions: Record<string, string>;
  data: { fingerprint: string; targetName: string | null; featureNames: string[]; nRowsEvaluated: number; lineage: string[] };
  protocol: { description: string; settings: Record<string, unknown> };
  pipeline: Array<{ index: number; label: string; opId: string; columns: string; params: Record<string, unknown>; doc: { summary: string; formula?: string; reference?: string } | null; enabled: boolean }>;
  model: { algorithmId: string; label: string; summary: string; reference: string | null; task: string; labels: string[] | null; params: Record<string, unknown> };
  summaryTables: ReportTable[];
  /** Metric report with confidence intervals on the honest predictions. */
  metrics: MetricReport | null;
  metricSource: string;
  detailTables: ReportTable[];
  modelDetails: ReportTable[];
  extras: ReportTable[];
  charts: ReportChart[];
  metricDocs: Array<{ id: string; label: string; formula: string; reference: string; range: string; note?: string }>;
  warnings: string[];
}

export interface ReportOptions {
  title?: string;
  /** The run's input (dataset, roles, script): pipeline documentation and lineage. */
  input?: ExperimentInput;
  /** Dataset lineage lines (versions and the operations that produced them), from the workspace. */
  lineage?: string[];
  comparison?: { other: string; result: ModelComparison } | null;
  subgroups?: SubgroupReport | null;
  /** Confidence-interval settings of the metric report. */
  metricOptions?: EvaluateOptions;
}

const fmt = (v: unknown) => (typeof v === "bigint" ? v.toString() : v);

export function describeProtocol(p: EvaluationProtocol & { seed?: string }): string {
  const seed = p.seed !== undefined ? `, seed ${p.seed}` : "";
  const shuffled = p.shuffle === false ? ", not shuffled" : "";
  switch (p.kind) {
    case "none":
      return "No held-out data: the model is fitted on all rows (unsupervised use).";
    case "holdout":
      return `Hold-out: ${Math.round((p.test ?? 0.2) * 100)}% of rows for testing${p.stratify ? ", stratified" : ""}${shuffled}${seed}.`;
    case "train_val_test":
      return `Train / validation / test: ${Math.round((p.validation ?? 0.15) * 100)}% validation and ${Math.round((p.test ?? 0.15) * 100)}% test${p.stratify ? ", stratified" : ""}${seed}.`;
    case "temporal":
      return `Temporal hold-out: the last ${Math.round((p.test ?? 0.2) * 100)}% of rows in time order for testing.`;
    case "kfold":
      return `${p.nFolds ?? 5}-fold cross-validation${shuffled}${seed}.`;
    case "repeated_kfold":
      return `${p.nFolds ?? 5}-fold cross-validation repeated ${p.nRepeats ?? 3} times${seed}.`;
    case "stratified_kfold":
      return `Stratified ${p.nFolds ?? 5}-fold cross-validation${(p.nRepeats ?? 1) > 1 ? ` repeated ${p.nRepeats} times` : ""}${shuffled}${seed}.`;
    case "group_kfold":
      return `Group ${p.nFolds ?? 5}-fold cross-validation (rows of a group never split across training and test).`;
    case "leave_one_out":
      return "Leave-one-out cross-validation.";
    case "leave_p_groups_out":
      return `Leave-${p.p ?? 1}-groups-out cross-validation.`;
    case "time_series_cv":
      return `Time-series cross-validation with ${p.nFolds ?? 5} expanding windows.`;
    case "predefined":
      return `${p.splits?.length ?? 0} predefined split(s).`;
  }
}

function columnsText(sel: unknown): string {
  if (Array.isArray(sel)) return sel.join(", ");
  const s = sel as { mode?: string; explicit?: string[]; rules?: unknown[] } | null;
  if (!s) return "";
  const parts = [s.explicit?.length ? s.explicit.join(", ") : "", s.rules?.length ? `${s.rules.length} rule(s)` : ""].filter(Boolean).join("; ");
  return `${s.mode === "exclude" ? "all except " : ""}${parts || "(none)"}`;
}

function honestInput(r: ExperimentResult): { input: MetricInput | null; source: string } {
  const k = r.labels?.length ?? 0;
  const task: MetricInput["task"] | null = r.task === "regression" ? "regression" : isClassificationTask(r.task) ? (k === 2 ? "binary" : "multiclass") : r.task === "clustering" ? "clustering" : r.task === "anomaly" ? "anomaly" : null;
  if (!task) return { input: null, source: "" };
  const withK = (m: MetricInput) => (k ? { ...m, k } : m);
  if (r.oof && r.oof.yTrue.length) return { input: withK({ task, yTrue: r.oof.yTrue, yPred: r.oof.predictions, ...(r.oof.proba ? { proba: r.oof.proba } : {}) }), source: "Out-of-fold predictions: every row predicted by a model that did not see it." };
  if (r.splits.length === 1) {
    const e = r.splits[0]!.evals.find((x) => x.name === "test") ?? r.splits[0]!.evals.find((x) => x.name === "validation") ?? r.splits[0]!.evals[0];
    if (!e) return { input: null, source: "" };
    const m: MetricInput = { task, yPred: e.predictions };
    if (e.yTrue.length) m.yTrue = e.yTrue;
    if (e.proba) m.proba = e.proba;
    if (task === "binary" && e.decision) m.scores = e.decision;
    if (task === "anomaly" && e.scores) m.scores = e.scores;
    return { input: withK(m), source: e.name === "train" ? "Training rows (no held-out data)." : `The ${e.name} rows of the split.` };
  }
  return { input: null, source: "" };
}

const num = (v: number | null | undefined) => (v === null || v === undefined || !Number.isFinite(v) ? null : v);

export function buildReportModel(ex: EngineExports, r: ExperimentResult, options: ReportOptions = {}): ReportModel {
  const spec = getAlgorithm(r.algorithmId);
  const warnings = [...r.warnings, ...r.checks.map((c) => `${c.severity}: ${c.message}`)];
  // metric report with CI
  const { input, source } = honestInput(r);
  let metrics: MetricReport | null = null;
  if (input) {
    try {
      metrics = evaluateMetrics(ex, input, options.metricOptions ?? {});
    } catch (e) {
      warnings.push(`Metric report unavailable: ${e instanceof Error ? e.message : String(e)}`);
    }
  }
  // per-split summary tables
  const label = (id: string) => {
    try {
      return getMetric(id).label;
    } catch {
      return id;
    }
  };
  const summaryTables: ReportTable[] = Object.entries(r.summary)
    .filter(([, m]) => Object.keys(m).length)
    .map(([set, m]) => ({
      title: set === "train" ? "Training rows (optimistic)" : `${set[0]!.toUpperCase()}${set.slice(1)} rows`,
      columns: ["Metric", "Mean", "Std (folds)", "Min", "Max", "Splits", ...(set !== "train" ? ["Baseline mean"] : [])],
      rows: Object.entries(m).map(([id, s]) => [label(id), num(s.mean), num(s.std), num(s.min), num(s.max), s.n, ...(set !== "train" ? [num(r.baselineSummary[set]?.[id]?.mean)] : [])]),
      ...(set !== "train" ? { note: "Baseline: a dummy model (mean / most frequent class) scored on the same splits." } : {}),
    }));
  // detail tables
  const detailTables: ReportTable[] = [];
  const d = metrics?.details ?? {};
  if (d.confusionMatrix && r.labels) {
    detailTables.push({ title: "Confusion matrix (rows: true class, columns: predicted)", columns: ["", ...r.labels], rows: (d.confusionMatrix as number[][]).map((row, i) => [r.labels![i]!, ...row]) });
  }
  if (d.classReport && r.labels && !(d.classReport as { unavailable?: string }).unavailable) {
    const c = d.classReport as { precision: number[]; recall: number[]; f1: number[]; support: number[]; macro: Record<string, number>; weighted: Record<string, number> };
    detailTables.push({
      title: "Per-class report",
      columns: ["Class", "Precision", "Recall", "F1", "Support"],
      rows: [...r.labels.map((l, i) => [l, c.precision[i]!, c.recall[i]!, c.f1[i]!, c.support[i]!]), ["macro avg", c.macro.precision!, c.macro.recall!, c.macro.f1!, null], ["weighted avg", c.weighted.precision!, c.weighted.recall!, c.weighted.f1!, null]],
    });
  }
  if (d.thresholds && !(d.thresholds as { unavailable?: string }).unavailable) {
    const t = d.thresholds as { basedOn: string; youden: Record<string, number>; f1: Record<string, number> };
    detailTables.push({ title: `Decision thresholds (on the ${t.basedOn})`, columns: ["Criterion", "Threshold", "Value", "Detail"], rows: [["Youden J (TPR − FPR)", t.youden.threshold!, t.youden.j!, `TPR ${t.youden.tpr!.toFixed(3)}, FPR ${t.youden.fpr!.toFixed(3)}`], ["Best F1", t.f1.threshold!, t.f1.f1!, `precision ${t.f1.precision!.toFixed(3)}, recall ${t.f1.recall!.toFixed(3)}`]], note: "Chosen on these predictions: an optimistic choice unless confirmed on other data." });
  }
  if (d.residuals && !(d.residuals as { unavailable?: string }).unavailable) {
    const x = d.residuals as Record<string, { statistic?: number; pValue?: number } | number | string>;
    const rows: ReportTable["rows"] = [];
    const t = (name: string, v: unknown) => {
      if (v && typeof v === "object") rows.push([name, (v as { statistic: number }).statistic, (v as { pValue: number }).pValue]);
      else if (typeof v === "number") rows.push([name, v, null]);
    };
    t("Shapiro–Wilk (normality)", x.shapiroWilk);
    t("Jarque–Bera (normality)", x.jarqueBera);
    t("Durbin–Watson (autocorrelation)", x.durbinWatson);
    t("Breusch–Pagan on fitted values (heteroscedasticity)", x.breuschPaganOnFitted);
    detailTables.push({ title: "Residual diagnostics", columns: ["Test", "Statistic", "p-value"], rows, note: String(x.note ?? "") });
  }
  if (d.clusterSizes) {
    detailTables.push({ title: "Cluster sizes", columns: ["Cluster", "Rows"], rows: Object.entries(d.clusterSizes as Record<string, number>).map(([c, n]) => [c === "-1" ? "noise (−1)" : c, n]) });
  }
  // model details from the introspection
  const modelDetails: ReportTable[] = [];
  const intro = r.final.introspection ?? {};
  const scalars: ReportTable["rows"] = [];
  for (const [k, v] of Object.entries(intro)) {
    if (v === null || v === undefined) continue;
    if (typeof v === "number" || typeof v === "string" || typeof v === "boolean") scalars.push([k, typeof v === "boolean" ? String(v) : v]);
    else if (!Array.isArray(v) && typeof v === "object" && Object.values(v).every((x) => typeof x === "number")) {
      const entries = Object.entries(v as Record<string, number>).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
      modelDetails.push({ title: k === "importances" ? "Feature importances" : k === "coefficients" ? "Coefficients" : k, columns: ["Feature", "Value"], rows: entries.slice(0, 50).map(([f, x]) => [f, x]), ...(entries.length > 50 ? { note: `Top 50 of ${entries.length} by absolute value.` } : {}) });
    }
  }
  if (scalars.length) modelDetails.unshift({ title: "Model summary", columns: ["Item", "Value"], rows: scalars });
  // extras
  const extras: ReportTable[] = [];
  if (r.permutationImportance) {
    const pi = r.permutationImportance;
    extras.push({ title: `Permutation importance (${pi.evalSet} rows, ${pi.nRepeats} repeats, score: ${pi.scoring})`, columns: ["Feature", "Mean score drop", "Std across splits"], rows: pi.features.map((f, j) => [f, pi.mean[j]!, pi.stdAcrossSplits?.[j] ?? null]).sort((a, b) => (b[1] as number) - (a[1] as number)) });
  }
  if (options.comparison) {
    const c = options.comparison.result;
    const rows: ReportTable["rows"] = [];
    if (!c.comparable) rows.push(["Not comparable", c.reason ?? "", null]);
    if (c.correctedT) rows.push(["Corrected resampled t (Nadeau–Bengio)", c.correctedT.statistic, c.correctedT.pValue]);
    if (c.pairedT) rows.push(["Paired t on folds", c.pairedT.statistic, c.pairedT.pValue]);
    if (c.wilcoxon) rows.push([`Wilcoxon signed-rank (${c.wilcoxon.exact ? "exact" : "normal approx."})`, c.wilcoxon.statistic, c.wilcoxon.pValue]);
    if (c.mcnemar) rows.push([`McNemar (${c.mcnemar.exact ? "exact" : "χ²"}; ${c.mcnemar.aRightBWrong} vs ${c.mcnemar.aWrongBRight} discordant)`, c.mcnemar.statistic, c.mcnemar.pValue]);
    if (c.delong) rows.push([`DeLong (AUC ${c.delong.aucA.toFixed(4)} vs ${c.delong.aucB.toFixed(4)})`, c.delong.z, c.delong.pValue]);
    extras.push({ title: `Comparison with ${options.comparison.other} (metric ${c.metric})`, columns: ["Test", "Statistic", "p-value"], rows, note: [...c.differences.map((x) => `${x.field} differs`), ...c.notes].join(" · ") });
  }
  if (options.subgroups) {
    const s = options.subgroups;
    const ids = (s.overall.metrics.filter((m) => getMetric(m.id).summary).map((m) => m.id)).slice(0, 4);
    const cell = (rep: MetricReport, id: string) => {
      const m = rep.metrics.find((x) => x.id === id);
      if (!m || m.value === null) return null;
      return m.ci ? `${m.value.toFixed(3)} [${m.ci.low.toFixed(3)}, ${m.ci.high.toFixed(3)}]` : m.value.toFixed(3);
    };
    extras.push({ title: `Subgroups by ${s.column}`, columns: ["Group", "Rows", ...ids.map(label)], rows: [...s.groups.map((g) => [g.small ? `${g.value} (small)` : g.value, g.n, ...ids.map((id) => cell(g.report, id))]), ["All", s.overall.n, ...ids.map((id) => cell(s.overall, id))]], note: s.warnings.join(" ") });
  }
  // pipeline
  const steps = options.input?.pipeline?.steps ?? [];
  const pipeline = steps.map((st, i) => {
    const op = hasOperation(st.opId) ? getOperation(st.opId) : null;
    return { index: i + 1, label: op?.label ?? st.opId, opId: st.opId, columns: columnsText(st.columns), params: Object.fromEntries(Object.entries(st.params).map(([k, v]) => [k, fmt(v)])), doc: op ? { summary: op.doc.summary, ...(op.doc.formula ? { formula: op.doc.formula } : {}), ...(op.doc.reference ? { reference: op.doc.reference } : {}) } : null, enabled: st.enabled !== false };
  });
  // metric docs for every metric shown
  const shown = new Set<string>([...(metrics?.metrics.map((m) => m.id) ?? []), ...Object.values(r.summary).flatMap((m) => Object.keys(m))]);
  const metricDocs = [...shown].flatMap((id) => {
    try {
      const m = getMetric(id);
      return [{ id, label: m.label, formula: m.doc.formula, reference: m.doc.reference, range: m.doc.range, ...(m.doc.note ? { note: m.doc.note } : {}) }];
    } catch {
      return [];
    }
  });
  const nRowsEvaluated = input?.yPred?.length ?? 0;
  return {
    title: options.title ?? `${spec.label} — ${r.targetName ?? "model"} report`,
    createdAt: new Date().toISOString(),
    versions: { app: APP_VERSION, engine: ENGINE_ID, algorithm: `${spec.id} v${r.algorithmVersion}`, protocolSeed: r.protocol.seed, datasetFingerprint: r.datasetFingerprint },
    data: { fingerprint: r.datasetFingerprint, targetName: r.targetName, featureNames: r.featureNames, nRowsEvaluated, lineage: options.lineage ?? [] },
    protocol: { description: `${describeProtocol(r.protocol)}${options.input?.pipeline?.steps.length ? " The preprocessing script is refitted on the training rows of every split." : ""}`, settings: { ...r.protocol } as Record<string, unknown> },
    pipeline,
    model: { algorithmId: spec.id, label: spec.label, summary: spec.doc.summary, reference: spec.doc.reference ?? null, task: r.task, labels: r.labels, params: r.params },
    summaryTables,
    metrics,
    metricSource: source,
    detailTables,
    modelDetails,
    extras,
    charts: buildReportCharts(ex, r, metrics, input),
    metricDocs,
    warnings,
  };
}
