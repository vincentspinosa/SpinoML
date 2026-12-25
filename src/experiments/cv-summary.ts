/**
 * MET-14 CV summaries: mean and sample standard deviation (divisor folds−1)
 * across successful folds. Failed folds listed and excluded.
 */

import type { EngineExports } from "../engine/types";
import { apiMean, apiSampleStd } from "../preprocessing/ops/agg-wasm";
import type { CvKind, CvSummary, FoldScore } from "./types";

export function summarizeCvScores(
  exports: EngineExports,
  args: {
    kind: CvKind;
    nFolds: number;
    nRepeats: number;
    seed: string;
    shuffle: boolean;
    primary: string;
    foldScores: FoldScore[];
  },
): CvSummary {
  const successful: number[] = [];
  const failed: { repeat: number; fold: number; error: string }[] = [];
  for (const f of args.foldScores) {
    if (f.error != null || f.value == null || !Number.isFinite(f.value)) {
      failed.push({
        repeat: f.repeat,
        fold: f.fold,
        error: f.error ?? "non-finite primary metric",
      });
    } else {
      successful.push(f.value);
    }
  }

  let mean: number | null = null;
  let sampleStd: number | null = null;
  if (successful.length >= 1) {
    mean = apiMean(exports, successful);
  }
  if (successful.length >= 2) {
    sampleStd = apiSampleStd(exports, successful);
  } else {
    sampleStd = null; // MET-14: undefined when fewer than 2 successful folds
  }

  return {
    kind: args.kind,
    nFolds: args.nFolds,
    nRepeats: args.nRepeats,
    seed: args.seed,
    shuffle: args.shuffle,
    primary: args.primary,
    foldScores: args.foldScores.map((f) => ({ ...f })),
    successfulValues: successful,
    mean,
    sampleStd,
    failedFolds: failed,
  };
}
