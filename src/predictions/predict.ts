/**
 * Prediction on new data: replays the model file's
 * fitted preprocessing, predicts, applies (and reports) the decision threshold, flags rows that
 * extrapolate beyond the training inputs (outside a feature's [min, max], or a Mahalanobis
 * distance beyond the training distribution), and scores the predictions when the target
 * column is present.
 */
import { subsetRows } from "../workflow/script-run";
import { isLong, type CanonicalDataset, type ColumnData } from "../dataset/types";
import { cellText } from "../dataset/datetime-text";
import type { EngineExports } from "../engine/types";
import { applyFitted, type FittedPipeline } from "../pipeline/fitted";
import { type SpinomlModelFile } from "../models/bundle";
import { algorithmForStateKind, getAlgorithm, isClassificationTask, type ResolvedTask } from "../models/registry";
import "../models/specs";
import { buildX } from "../training/matrix";
import { mahalanobisPercentiles, type TrainingProfile } from "../engine/profile-api";
import { evaluateMetrics, type EvaluateOptions, type MetricReport } from "../metrics/evaluate";
import type { MetricInput } from "../metrics/registry";
import { columnAs, conform, type TrainedColumn } from "../pipeline/conform";
import { isNumericType } from "../pipeline/schema";

export interface Extrapolation {
  /** Per row: features outside the training [min, max]. */
  outOfRange: string[][];
  /** Per row: percent of training rows with a smaller Mahalanobis distance (100 = beyond all). */
  mahalanobisPercentile: number[];
  /** Out of range, or beyond the 99th percentile of the training distances. */
  flagged: boolean[];
  summary: { rowsOutOfRange: number; rowsBeyondP99: number; perFeature: Record<string, number> };
}

export interface NewDataPrediction {
  rowIds: string[];
  predictions: Array<number | string | boolean>;
  /** n × classes, columns in `classLabels` order. */
  proba?: number[];
  classLabels?: string[];
  scores?: number[];
  /** Binary: probability of the positive class above which it is predicted. */
  thresholdApplied: number | null;
  positiveClass: string | null;
  extrapolation: Extrapolation | null;
  /** When the new data contains the target column. */
  metrics: MetricReport | null;
  warnings: string[];
  embeddedPreprocessing: boolean;
}

const cellKey = (c: ColumnData, i: number): string => cellText(c.values[i]!);
/** A class in the type of the target. A whole number too long for a number stays a text, as in `rows()`. */
const castLabel = (l: string, t: string | null): number | string | boolean => (t === "number" ? (/^-?\d+$/.test(l) && isLong(BigInt(l)) ? l : Number(l)) : t === "boolean" ? l === "true" : l);

export interface PredictOptions {
  threshold?: number;
  metrics?: EvaluateOptions | false;
  /** false: no extrapolation flags (nor the warning they give). */
  extrapolation?: false;
  /**
   * Predict and score only these rows (row ids; the scores count a repeated one again): the package's
   * row selection. The preprocessing still reads every row, since a step such as `lag` needs those
   * before. Rows the model's preprocessing dropped are left out.
   */
  metricRowIds?: readonly string[];
}

export async function predictNewData(ex: EngineExports, file: SpinomlModelFile, given: CanonicalDataset, options: PredictOptions = {}): Promise<NewDataPrediction> {
  const d = file.details;
  const st = file.algorithmState;
  const spec = algorithmForStateKind(String(st.state.kind ?? "")) ?? getAlgorithm(st.algorithmId);
  const warnings: string[] = [];
  let data = given;
  let ds = data;
  if (d.fittedPipeline) {
    const r = await applyFitted(ex, d.fittedPipeline as unknown as FittedPipeline, data);
    ds = r.dataset;
    warnings.push(...r.warnings);
  } else ds = await conform(data, d.inputSchema as TrainedColumn[]);
  const asked = options.metricRowIds && new Set(options.metricRowIds);
  if (asked && ds.rowIds.some((id) => !asked.has(id))) {
    ds = await subsetRows(ds, ds.rowIds.filter((id) => asked.has(id)), ds.id);
    data = await subsetRows(data, data.rowIds.filter((id) => asked.has(id)), data.id);
  }
  const rows = ds.rowIds.map((_, i) => i);
  const { X, nFeatures } = buildX(ds, file.featureNames, rows, "name");
  const o = spec.predict(ex, st.state as never, X);
  const task = d.task as ResolvedTask;
  const out: NewDataPrediction = { rowIds: [...ds.rowIds], predictions: o.predictions, thresholdApplied: null, positiveClass: null, extrapolation: null, metrics: null, warnings, embeddedPreprocessing: !!d.fittedPipeline };
  if (o.scores) out.scores = o.scores;

  // Classification: global class ids, probabilities over every training class, threshold.
  let globalPred: number[] | null = null;
  let globalProba: number[] | null = null;
  const labels = d.labels;
  if (isClassificationTask(task) && labels) {
    const k = labels.length;
    const local = (st.state.classIds as number[] | undefined) ?? labels.map((_, i) => i);
    globalPred = o.predictions.map((id) => local[Math.trunc(id)] ?? -1);
    if (o.proba && o.width) {
      globalProba = new Array<number>(rows.length * k).fill(0);
      for (let i = 0; i < rows.length; i++) for (let j = 0; j < o.width; j++) globalProba[i * k + local[j]!] = o.proba[i * o.width + j]!;
      out.proba = globalProba;
      out.classLabels = [...labels];
      if (k === 2) {
        const pos = d.positiveClass ?? labels[1]!;
        const posId = labels.indexOf(pos) >= 0 ? labels.indexOf(pos) : 1;
        // Without a threshold of the caller, the class is the one the model gives, as in the evaluation (at exactly 0.5 too).
        const asked = options.threshold ?? d.threshold ?? null;
        const t = asked ?? (typeof st.state.threshold === "number" ? st.state.threshold : 0.5);
        if (!(t >= 0 && t <= 1)) throw new Error("The threshold must be in [0, 1].");
        if (asked !== null) globalPred = globalProba.filter((_, q) => q % 2 === posId).map((p) => (p >= t ? posId : 1 - posId));
        out.thresholdApplied = t;
        out.positiveClass = pos;
      }
    }
    out.predictions = globalPred.map((id) => castLabel(labels[id] ?? "?", d.labelType));
  }

  // Extrapolation flags.
  const prof = d.trainingProfile as unknown as TrainingProfile | null | undefined;
  if (options.extrapolation === false) {
    // Not asked for.
  } else if (prof && prof.featureNames.length === nFeatures) {
    try {
      const m = mahalanobisPercentiles(ex, prof, X);
      const perFeature: Record<string, number> = Object.fromEntries(prof.featureNames.map((f) => [f, 0]));
      const outOfRange = rows.map((i) => {
        const bad: string[] = [];
        for (let j = 0; j < nFeatures; j++) {
          const v = X[i * nFeatures + j]!;
          if (v < prof.min[j]! || v > prof.max[j]!) {
            bad.push(prof.featureNames[j]!);
            perFeature[prof.featureNames[j]!]!++;
          }
        }
        return bad;
      });
      const flagged = rows.map((i) => outOfRange[i]!.length > 0 || m.percentile[i]! > 99);
      out.extrapolation = { outOfRange, mahalanobisPercentile: m.percentile, flagged, summary: { rowsOutOfRange: outOfRange.filter((b) => b.length).length, rowsBeyondP99: m.percentile.filter((p) => p > 99).length, perFeature } };
      if (out.extrapolation.summary.rowsOutOfRange || out.extrapolation.summary.rowsBeyondP99) {
        warnings.push(`${flagged.filter(Boolean).length} of ${rows.length} row(s) lie outside the training data (feature range or Mahalanobis distance): their predictions are extrapolations.`);
      }
    } catch (e) {
      warnings.push(`No extrapolation flags: ${e instanceof Error ? e.message : String(e)}`);
    }
  } else if (!prof) warnings.push("This model file has no training profile: no extrapolation flags.");

  // Metrics when the target column is present.
  const tName = file.targetName;
  const found = options.metrics === false ? null : (ds.columns.find((c) => c.meta.name === tName) ?? data.columns.find((c) => c.meta.name === tName) ?? null);
  // Classes 0 and 1 in one file, true and false in the other (a file with one row has one of them).
  const tCol = found && ((d.labelType === "boolean" ? columnAs(found, "Boolean") : d.labelType === "number" && found.meta.storedType === "Boolean" ? columnAs(found, "Integer") : null) ?? found);
  if (tCol && tCol.values.length === rows.length) {
    let scored: readonly number[] = rows;
    if (options.metricRowIds) {
      const at = new Map(ds.rowIds.map((id, i) => [id, i]));
      scored = options.metricRowIds.flatMap((id) => (at.has(id) ? [at.get(id)!] : []));
    }
    const keep = scored.filter((i) => tCol.valid[i]);
    let input: MetricInput | null = null;
    if (task === "regression" && isNumericType(tCol.meta.storedType)) input = { task: "regression", yTrue: keep.map((i) => Number(tCol.values[i])), yPred: keep.map((i) => o.predictions[i]!) };
    else if (isClassificationTask(task) && labels && globalPred) {
      const idx = new Map(labels.map((l, c) => [l, c]));
      const known = keep.filter((i) => idx.has(cellKey(tCol, i)));
      if (known.length < keep.length) warnings.push(`${keep.length - known.length} row(s) have a class not seen in training: left out of the metrics.`);
      const k = labels.length;
      input = { task: k === 2 ? "binary" : "multiclass", k, yTrue: known.map((i) => idx.get(cellKey(tCol, i))!), yPred: known.map((i) => globalPred![i]!) };
      if (globalProba) input.proba = known.flatMap((i) => globalProba!.slice(i * k, (i + 1) * k));
    }
    if (input && input.yTrue!.length) out.metrics = evaluateMetrics(ex, input, options.metrics || {});
  }
  return out;
}
