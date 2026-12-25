/**
 * A training read back from its files (SDK Implementation, Step 13, D T1): what No-Code's Train
 * page shows when a training's outputs, metrics and model files are uploaded (`importTrainItems`
 * → `importedResults`): the summary and baseline summary, each split's metrics, the warnings, the
 * held-out outputs and the model. A file carries no introspection, diagnostics or loss history.
 */
import { readSpinomlFile } from "../internal/files";
import path from "node:path";
import { metricsCsv } from "../../../../src/app-core/training-files";
import type { ExperimentResult } from "../../../../src/evaluation/protocol";
import { readArtifact, type ArtifactFormat, type MetricsReportFile, type ModelOutputsFile } from "../../../../src/registry/formats";
import { Dataset, requireImported } from "../data/dataset";
import { OptionError, UnsupportedFormatError } from "../internal/errors";
import { readBytes, writeAtomic } from "../runtime/fs";
import { loadModelFile, TrainedModel } from "./trained";
import { protocolView } from "./train";

export interface TrainingFilesInput {
  /** A metrics report (Train › Download metrics JSON, `spinoml-metrics-report`). */
  metrics?: string;
  /** A model outputs file (Train › Download outputs, `spinoml-model-outputs`). */
  outputs?: string;
  /** The model file (Train › Download model, `spinoml-model`). */
  model?: string;
  /** The training data, to give the outputs' rows their 0-based indexes (by row id). */
  data?: Dataset;
}

export interface UploadedOutputSet {
  name: string;
  row_ids: string[];
  /** 0-based rows of `data` (null without `data`, or for a row not in it). */
  row_indexes: Array<number | null> | null;
  y_true: number[];
  predictions: number[];
  proba: number[][] | null;
  decision: number[] | null;
}

const plain = (v: unknown): unknown => (v === undefined || v === null ? null : JSON.parse(JSON.stringify(v)));
const rows = (flat: number[] | undefined, n: number): number[][] | null => {
  if (!flat || !n) return null;
  const w = flat.length / n;
  return Array.from({ length: n }, (_, i) => flat.slice(i * w, (i + 1) * w));
};

async function readFile<T>(file: string, format: string, what: string): Promise<T> {
  if (typeof file !== "string" || !file) throw new OptionError(`TrainingResult.fromFiles: "${what}" is a path.`, { option: what });
  const { text } = await readSpinomlFile(file, [format as ArtifactFormat], "TrainingResult.fromFiles");
  let items;
  try {
    items = readArtifact(text, ["training"]).items;
  } catch (err) {
    throw new UnsupportedFormatError(`TrainingResult.fromFiles: ${what}: ${(err as Error).message}`, { path: file });
  }
  const it = items.find((i) => i.format === format);
  if (!it) throw new UnsupportedFormatError(`TrainingResult.fromFiles: ${path.basename(file)} is not a ${format} file.`, { path: file });
  return it.value as T;
}

/** A training read back from its files (No-Code's Train › Upload). */
export class TrainingFiles {
  readonly algorithm_id: string;
  readonly task: string | null;
  readonly target: string | null;
  readonly labels: string[] | null;
  readonly protocol: Record<string, unknown> | null;
  readonly summary: Record<string, Record<string, unknown>> | null;
  readonly baseline_summary: Record<string, Record<string, unknown>> | null;
  /** Each split's metrics (the row-level values are in `outputs`). */
  readonly splits: Array<{ repeat: number; fold: number; n_train: number; train_metrics: Record<string, unknown>; evals: Array<{ name: string; n: number; metrics: Record<string, unknown>; baseline_metrics: Record<string, unknown> }>; converged: boolean | null; n_iter: number | null; fit_ms: number }> | null;
  readonly warnings: string[];
  readonly outputs: UploadedOutputSet[] | null;
  readonly model: TrainedModel | null;
  readonly dataset_fingerprint: string | null;
  /** Not in the files (null): what only a training in this process has. */
  readonly introspection = null;
  readonly diagnostics = null;
  readonly history = null;
  readonly #metrics: MetricsReportFile | null;
  readonly #outputs: ModelOutputsFile | null;

  private constructor(m: MetricsReportFile | null, o: ModelOutputsFile | null, model: TrainedModel | null, data: Dataset | null) {
    this.#metrics = m;
    this.#outputs = o;
    const algos = [m?.algorithmId, o?.algorithmId, model?.algorithm_id].filter((x): x is string => !!x);
    if (new Set(algos).size > 1) throw new OptionError(`TrainingResult.fromFiles: the files are of different models (${[...new Set(algos)].join(", ")}).`, {});
    const fps = [m?.datasetFingerprint, o?.datasetFingerprint].filter((x): x is string => !!x);
    if (new Set(fps).size > 1) throw new OptionError("TrainingResult.fromFiles: the metrics and the outputs are of two different trainings (other data).", {});
    this.algorithm_id = algos[0]!;
    this.task = m?.task ?? o?.task ?? model?.task ?? null;
    this.target = o?.targetName ?? model?.target ?? null;
    this.labels = o?.labels ? [...o.labels] : (model?.labels ?? null);
    this.protocol = m ? protocolView(m.protocol as Record<string, unknown>, null) : null;
    this.summary = m ? (plain(m.summary) as TrainingFiles["summary"]) : null;
    this.baseline_summary = m ? (plain(m.baselineSummary) as TrainingFiles["baseline_summary"]) : null;
    this.splits = m
      ? (m.splits as Array<Record<string, unknown>>).map((s) => ({
          repeat: s.repeat as number,
          fold: s.fold as number,
          n_train: s.nTrain as number,
          train_metrics: plain(s.trainMetrics) as Record<string, unknown>,
          evals: (s.evals as Array<Record<string, unknown>>).map((e) => ({ name: (m.evalSetNames as Record<string, string>)[e.name as string] ?? (e.name as string), n: e.n as number, metrics: plain(e.metrics) as Record<string, unknown>, baseline_metrics: plain(e.baselineMetrics) as Record<string, unknown> })),
          converged: (s.converged as boolean | null) ?? null,
          n_iter: (s.nIter as number | null) ?? null,
          fit_ms: s.fitMs as number,
        }))
      : null;
    this.warnings = m ? [...m.warnings] : [];
    const at = data ? new Map(requireImported(data, "TrainingResult.fromFiles").ds.rowIds.map((id, i) => [id, i])) : null;
    this.outputs = o
      ? o.sets.map((s) => ({
          name: s.name,
          row_ids: [...s.rowIds],
          row_indexes: at ? s.rowIds.map((id) => at.get(id) ?? null) : null,
          y_true: [...s.yTrue],
          predictions: [...s.predictions],
          proba: rows(s.proba, s.rowIds.length),
          decision: s.decision ? [...s.decision] : null,
        }))
      : null;
    this.model = model;
    this.dataset_fingerprint = fps[0] ?? null;
  }

  static async read(input: TrainingFilesInput): Promise<TrainingFiles> {
    const o = input ?? {};
    const bad = Object.keys(o).filter((k) => !["metrics", "outputs", "model", "data"].includes(k));
    if (bad.length) throw new OptionError(`TrainingResult.fromFiles: unknown key${bad.length > 1 ? "s" : ""} ${bad.map((k) => `"${k}"`).join(", ")} (metrics, outputs, model, data).`, {});
    if (!o.metrics && !o.outputs && !o.model) throw new OptionError("TrainingResult.fromFiles: give at least one of metrics, outputs and model (paths).", {});
    if (o.data !== undefined && !(o.data instanceof Dataset)) throw new OptionError('TrainingResult.fromFiles: "data" is a Dataset.', { option: "data" });
    const m = o.metrics ? await readFile<MetricsReportFile>(o.metrics, "spinoml-metrics-report", "metrics") : null;
    const out = o.outputs ? await readFile<ModelOutputsFile>(o.outputs, "spinoml-model-outputs", "outputs") : null;
    const model = o.model ? await loadModelFile(o.model) : null;
    return new TrainingFiles(m, out, model, o.data ?? null);
  }

  /** The outputs file again (as read). */
  async saveOutputs(file: string): Promise<string> {
    if (!this.#outputs) throw new OptionError("saveOutputs: no outputs file was read.", {});
    const p = path.extname(path.resolve(file)) ? path.resolve(file) : `${path.resolve(file)}.json`;
    await writeAtomic(p, JSON.stringify(this.#outputs, null, 2));
    return p;
  }

  /** The metrics again: JSON (the report as read) or CSV (Train › Download metrics CSV). */
  async saveMetrics(file: string, options: { format?: "json" | "csv" } = {}): Promise<string> {
    if (!this.#metrics) throw new OptionError("saveMetrics: no metrics file was read.", {});
    const format = options.format ?? (path.extname(file).toLowerCase() === ".csv" ? "csv" : "json");
    if (format !== "json" && format !== "csv") throw new OptionError('saveMetrics: "format" is "json" or "csv".', { option: "format" });
    const p = path.extname(path.resolve(file)) ? path.resolve(file) : `${path.resolve(file)}.${format}`;
    const m = this.#metrics;
    await writeAtomic(p, format === "csv" ? metricsCsv({ summary: m.summary, baselineSummary: m.baselineSummary } as unknown as ExperimentResult, m.evalSetNames as Record<string, string>) : JSON.stringify(m, null, 2));
    return p;
  }
}
