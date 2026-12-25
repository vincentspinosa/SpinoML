/**
 * Owner evening lock — automatic checkpoint download schedule.
 *
 * Modes: every step | every N steps | on metric/loss improvement.
 * "Stop training after each download…" checkbox is off by default.
 */

export type CheckpointScheduleMode =
  | "every_step"
  | "every_n"
  | "on_improvement";

/** Native reopen bundle, or a proven Linear/Ridge foreign format. */
export type CheckpointFormatId =
  | "native_spinoml"
  | "onnx"
  | "skops"
  | "joblib";

export interface CheckpointScheduleConfig {
  mode: CheckpointScheduleMode;
  /** Used when mode === every_n; must be >= 1. */
  everyN: number;
  /**
   * When true, training pauses after each successful checkpoint download
   * so the researcher can review. Off by default (owner lock).
   */
  stopAfterDownload: boolean;
  /** User-selected download formats (native and/or proven foreign). */
  formats: CheckpointFormatId[];
}

export const FACTORY_CHECKPOINT_SCHEDULE: CheckpointScheduleConfig = {
  mode: "every_n",
  everyN: 10,
  stopAfterDownload: false,
  formats: ["native_spinoml"],
};

/** Exact checkbox label from the owner evening lock / decision register. */
export const STOP_AFTER_DOWNLOAD_LABEL =
  "Stop training after each download to allow review. Not recommended: this will slow the research run.";

export interface CheckpointDecisionInput {
  /** 1-based epoch-equivalent step (epoch, tree, boosting stage, …). */
  step: number;
  /** Optional scalar for on_improvement (loss or metric). */
  metric?: number;
  /** Best metric seen so far (exclusive of this step); null on first check. */
  bestMetric: number | null;
  /**
   * Improvement direction. Loss → "lower"; accuracy-style → "higher".
   * Factory for training curves is lower-is-better (loss).
   */
  improveDirection?: "lower" | "higher";
  /**
   * Finished fit / last epoch. Ensures every_n still fires once for
   * one-shot algorithms (Linear/Ridge) and at the end of iterative runs.
   */
  terminal?: boolean;
  config: CheckpointScheduleConfig;
}

export interface CheckpointDecision {
  shouldDownload: boolean;
  /** Updated best metric after this step (for on_improvement). */
  nextBestMetric: number | null;
  reason: string;
}

function hasFormats(config: CheckpointScheduleConfig): boolean {
  return config.formats.length > 0;
}

/**
 * Decide whether this step should trigger automatic checkpoint downloads.
 */
export function shouldCheckpointAtStep(
  input: CheckpointDecisionInput,
): CheckpointDecision {
  const { step, metric, bestMetric, config } = input;
  const direction = input.improveDirection ?? "lower";

  if (!hasFormats(config)) {
    return {
      shouldDownload: false,
      nextBestMetric: bestMetric,
      reason: "no formats selected",
    };
  }
  if (!(step >= 1) || !Number.isFinite(step)) {
    return {
      shouldDownload: false,
      nextBestMetric: bestMetric,
      reason: "invalid step",
    };
  }

  if (config.mode === "every_step") {
    return {
      shouldDownload: true,
      nextBestMetric: metric ?? bestMetric,
      reason: "every_step",
    };
  }

  if (config.mode === "every_n") {
    const n = Math.max(1, Math.trunc(config.everyN));
    const hit = step % n === 0 || input.terminal === true;
    return {
      shouldDownload: hit,
      nextBestMetric: metric ?? bestMetric,
      reason: hit
        ? step % n === 0
          ? `every_n(${n})`
          : `every_n(${n}) terminal`
        : `every_n(${n}) skip`,
    };
  }

  // on_improvement
  if (metric == null || !Number.isFinite(metric)) {
    return {
      shouldDownload: false,
      nextBestMetric: bestMetric,
      reason: "on_improvement needs finite metric",
    };
  }
  if (bestMetric == null || !Number.isFinite(bestMetric)) {
    return {
      shouldDownload: true,
      nextBestMetric: metric,
      reason: "on_improvement first finite metric",
    };
  }
  const improved =
    direction === "lower" ? metric < bestMetric : metric > bestMetric;
  return {
    shouldDownload: improved,
    nextBestMetric: improved ? metric : bestMetric,
    reason: improved ? "on_improvement" : "on_improvement no change",
  };
}

export function normalizeCheckpointConfig(
  partial: Partial<CheckpointScheduleConfig>,
): CheckpointScheduleConfig {
  const mode =
    partial.mode === "every_step" ||
    partial.mode === "every_n" ||
    partial.mode === "on_improvement"
      ? partial.mode
      : FACTORY_CHECKPOINT_SCHEDULE.mode;
  const everyN = Math.max(
    1,
    Math.trunc(
      partial.everyN ?? FACTORY_CHECKPOINT_SCHEDULE.everyN,
    ),
  );
  const formats = Array.isArray(partial.formats)
    ? uniqueFormats(partial.formats)
    : [...FACTORY_CHECKPOINT_SCHEDULE.formats];
  return {
    mode,
    everyN,
    stopAfterDownload: partial.stopAfterDownload === true,
    formats,
  };
}

function uniqueFormats(formats: CheckpointFormatId[]): CheckpointFormatId[] {
  const out: CheckpointFormatId[] = [];
  for (const f of formats) {
    if (
      (f === "native_spinoml" ||
        f === "onnx" ||
        f === "skops" ||
        f === "joblib") &&
      !out.includes(f)
    ) {
      out.push(f);
    }
  }
  return out;
}

/** Formats offered for an algorithm (native always; foreign only when reload-parity proven). */
export function offeredCheckpointFormats(
  algorithmId: string,
): CheckpointFormatId[] {
  const base: CheckpointFormatId[] = ["native_spinoml"];
  // Keep in sync with PROVEN_LINEAR_ALGORITHMS (F-25): Linear/Ridge/Lasso/ElasticNet.
  if (
    algorithmId === "linear_regression" ||
    algorithmId === "ridge" ||
    algorithmId === "lasso" ||
    algorithmId === "elastic_net"
  ) {
    return [...base, "onnx", "skops", "joblib"];
  }
  return base;
}
