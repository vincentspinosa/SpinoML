/**
 * Leakage-safe learned preprocessing.
 * Predictive mode: fit only on training (or fold-train) row indices.
 * Exploration mode: fit on the full table is allowed with a warning flag.
 * Cross-validation must call fit per fold train indices — never once before the loop.
 */


export class LeakageBlockedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "LeakageBlockedError";
  }
}

/** Assert a predictive pipeline never lists validation/test as fit sources. */
export function assertPredictiveFitPartitions(labels: string[]): void {
  for (const lab of labels) {
    if (lab === "validation" || lab === "test") {
      throw new LeakageBlockedError(
        `Fitting learned preprocessing on ${lab} rows is blocked in predictive mode`,
      );
    }
  }
}

/**
 * Rows a fitted pipeline step may learn from — the single
 * enforcement point used by the pipeline executor.
 * - After a split: only rows of the fit partition ("train"); `fitOn: "all"`
 *   is refused.
 * - Without a split: all rows, flagged `exploration` (the fitted state saw
 *   every row, so results on this data are not an evaluation).
 */
export function resolveStepFitRows(args: {
  rowIds: readonly string[];
  partitions: { fitPartition: string; rowIds: Record<string, readonly string[]> } | null;
  fitOn: "train" | "all";
  stepLabel: string;
}): { fitRows: number[]; exploration: boolean } {
  if (!args.partitions) {
    return { fitRows: args.rowIds.map((_, i) => i), exploration: true };
  }
  if (args.fitOn === "all") {
    throw new LeakageBlockedError(
      `Step "${args.stepLabel}" fits on all rows after a split: validation/test rows would leak into the fitted state. Use fitOn "train".`,
    );
  }
  assertPredictiveFitPartitions([args.partitions.fitPartition]);
  const train = new Set(args.partitions.rowIds[args.partitions.fitPartition] ?? []);
  const fitRows: number[] = [];
  args.rowIds.forEach((id, i) => {
    if (train.has(id)) fitRows.push(i);
  });
  if (fitRows.length === 0) {
    throw new LeakageBlockedError(`Step "${args.stepLabel}": no training rows left to fit on.`);
  }
  return { fitRows, exploration: false };
}
