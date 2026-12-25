/**
 * Leakage-safe CV runner (F-47): fit only on each fold's training indices.
 * No preprocessing fit outside the fold loop.
 */

import type { CanonicalDataset } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { rmse, accuracy } from "../engine/metrics-api";
import {
  kFold,
  stratifiedKFold,
  groupKFold,
  timeSeriesSplit,
  leaveOneOut,
  leavePGroupsOut,
  FACTORY_CV_FOLDS,
  FACTORY_CV_REPEATS,
  FACTORY_CV_SHUFFLE_KFOLD,
  FACTORY_CV_SHUFFLE_GROUP_TIME,
  FACTORY_SPLIT_SEED,
  type CvResult,
} from "../preprocessing/splits";
import { buildXY } from "../training/matrix";
import { fitAdapter, type AdapterOptions } from "../training/adapters";
import { catalogEntry } from "../training/catalog";
import { summarizeCvScores } from "./cv-summary";
import type { CvKind, CvSummary, FoldScore, MetricSettings } from "./types";

export interface CvConfig {
  kind: CvKind;
  nFolds: number;
  nRepeats: number;
  seed: bigint;
  algorithmId: string;
  featureRefs: string[];
  targetRef: string;
  stratifyColumn?: string;
  groupColumn?: string;
  timeColumn?: string;
  /** Groups left out per fold (leave_p_groups_out). */
  leavePGroups?: number;
  /** Merged into each fold fit (F-48 trial hyperparameters). */
  adapterOptions?: AdapterOptions;
}

export function factoryCvConfig(
  partial: Partial<CvConfig> &
    Pick<CvConfig, "algorithmId" | "featureRefs" | "targetRef">,
): CvConfig {
  const kind = partial.kind ?? "kfold";
  const shuffleDefault =
    kind === "kfold" || kind === "stratified_kfold"
      ? FACTORY_CV_SHUFFLE_KFOLD
      : FACTORY_CV_SHUFFLE_GROUP_TIME;
  void shuffleDefault;
  return {
    kind,
    nFolds: partial.nFolds ?? FACTORY_CV_FOLDS,
    nRepeats:
      kind === "timeseries" || kind === "leave_one_out" || kind === "leave_p_groups_out" ? 1 : (partial.nRepeats ?? FACTORY_CV_REPEATS),
    seed: partial.seed ?? FACTORY_SPLIT_SEED,
    algorithmId: partial.algorithmId,
    featureRefs: partial.featureRefs,
    targetRef: partial.targetRef,
    ...(partial.stratifyColumn ? { stratifyColumn: partial.stratifyColumn } : {}),
    ...(partial.groupColumn ? { groupColumn: partial.groupColumn } : {}),
    ...(partial.timeColumn ? { timeColumn: partial.timeColumn } : {}),
    ...(partial.leavePGroups ? { leavePGroups: partial.leavePGroups } : {}),
  };
}

export function buildCvFolds(
  exports: EngineExports,
  ds: CanonicalDataset,
  config: CvConfig,
): CvResult {
  switch (config.kind) {
    case "kfold":
      return kFold(exports, ds, {
        nFolds: config.nFolds,
        nRepeats: config.nRepeats,
        seed: config.seed,
        shuffle: FACTORY_CV_SHUFFLE_KFOLD,
      });
    case "stratified_kfold": {
      if (!config.stratifyColumn) {
        throw new Error("Stratified K-fold requires a stratify column");
      }
      return stratifiedKFold(exports, ds, {
        nFolds: config.nFolds,
        nRepeats: config.nRepeats,
        seed: config.seed,
        shuffle: FACTORY_CV_SHUFFLE_KFOLD,
        stratifyColumn: config.stratifyColumn,
      });
    }
    case "group_kfold": {
      if (!config.groupColumn) {
        throw new Error("Group K-fold requires a group column");
      }
      return groupKFold(exports, ds, {
        nFolds: config.nFolds,
        nRepeats: config.nRepeats,
        seed: config.seed,
        shuffle: FACTORY_CV_SHUFFLE_GROUP_TIME,
        groupColumn: config.groupColumn,
      });
    }
    case "leave_one_out":
      return leaveOneOut(ds);
    case "leave_p_groups_out":
      if (!config.groupColumn) throw new Error("Leave-P-groups-out requires a group column");
      return leavePGroupsOut(ds, { groupColumn: config.groupColumn, p: config.leavePGroups ?? 1 });
    case "timeseries":
      return timeSeriesSplit(ds, {
        nFolds: config.nFolds,
        seed: config.seed,
        ...(config.timeColumn ? { timeColumn: config.timeColumn } : {}),
      });
    default:
      throw new Error(`Unknown CV kind: ${config.kind}`);
  }
}

export function primaryMetricSettings(
  metricKind: "regression" | "classification" | "unsupervised",
): MetricSettings {
  if (metricKind === "regression") {
    return { primary: "rmse", higherBetter: false };
  }
  if (metricKind === "classification") {
    // Probabilities not yet wired through CV — MET-11 falls back to accuracy.
    return { primary: "accuracy", higherBetter: true };
  }
  return { primary: "n_predictions", higherBetter: true };
}

export function runLeakSafeCv(
  exports: EngineExports,
  ds: CanonicalDataset,
  config: CvConfig,
): { cv: CvResult; summary: CvSummary; metricKind: "regression" | "classification" | "unsupervised" } {
  const entry = catalogEntry(config.algorithmId);
  if (!entry.needsTarget) {
    throw new Error("CV runner requires a supervised algorithm with a target");
  }
  const cv = buildCvFolds(exports, ds, config);
  const foldScores: FoldScore[] = [];

  // Probe metric kind from a tiny fit on first fold train (or first rows).
  let metricKind: "regression" | "classification" | "unsupervised" = "regression";
  const adapterOpts: AdapterOptions = {
    ...(config.adapterOptions ?? {}),
    seed: config.seed,
  };

  for (const fold of cv.folds) {
    try {
      const train = buildXY(
        ds,
        config.featureRefs,
        config.targetRef,
        fold.trainIndices,
      );
      const test = buildXY(
        ds,
        config.featureRefs,
        config.targetRef,
        fold.testIndices,
      );
      const bundle = fitAdapter(
        exports,
        config.algorithmId,
        train.X,
        train.y,
        train.nFeatures,
        adapterOpts,
      );
      metricKind = bundle.metricKind;
      const pred = bundle.predict(exports, test.X);
      if (pred.length !== test.y.length) {
        throw new Error(
          `Prediction length ${pred.length} ≠ test y ${test.y.length}`,
        );
      }
      let value: number;
      if (bundle.metricKind === "regression") {
        value = rmse(exports, test.y, pred).value;
      } else if (bundle.metricKind === "classification") {
        value = accuracy(exports, test.y, pred);
      } else {
        value = pred.length;
      }
      foldScores.push({
        repeat: fold.repeat,
        fold: fold.fold,
        value,
      });
    } catch (err) {
      foldScores.push({
        repeat: fold.repeat,
        fold: fold.fold,
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  const settings = primaryMetricSettings(metricKind);
  const summary = summarizeCvScores(exports, {
    kind: config.kind,
    nFolds: cv.nFolds,
    nRepeats: cv.nRepeats,
    seed: String(config.seed),
    shuffle: cv.shuffle,
    primary: settings.primary,
    foldScores,
  });

  return { cv, summary, metricKind };
}
