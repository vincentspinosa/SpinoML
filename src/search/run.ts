/**
 * F-48 hyperparameter search: grid + randomized, leakage-safe CV, sequential trials.
 * Ties keep every tied trial; first in enumeration order wins; UI must show the tie.
 * Failed trials stored with error and excluded from best. Refit on full training partition.
 */

import type { CanonicalDataset } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { seedPrng } from "../engine/api";
import {
  FACTORY_CV_FOLDS,
  FACTORY_CV_REPEATS,
} from "../preprocessing/splits";
import { buildXY } from "../training/matrix";
import { fitAdapter, type AdapterOptions } from "../training/adapters";
import {
  factoryCvConfig,
  primaryMetricSettings,
  runLeakSafeCv,
} from "../experiments/cv-run";
import {
  expandGrid,
  mergeOptions,
  resolveNIter,
  sampleRandomParams,
  validateSpace,
} from "./space";
import type { SearchConfig, SearchResult, SearchTrial } from "./types";

function isBetter(
  score: number,
  best: number,
  higherBetter: boolean,
): boolean {
  return higherBetter ? score > best : score < best;
}

function isTie(score: number, best: number): boolean {
  return score === best || Object.is(score, best);
}

/**
 * Run grid or randomized search on `ds` treated as the training partition.
 * CV fits preprocessing/models inside each training fold only (F-47 / F-48).
 */
export function runHyperparameterSearch(
  exports: EngineExports,
  ds: CanonicalDataset,
  config: SearchConfig,
): SearchResult {
  validateSpace(config.strategy, config.space);
  seedPrng(exports, config.seed);

  const candidates: AdapterOptions[] =
    config.strategy === "grid"
      ? expandGrid(config.space)
      : (() => {
          const n = resolveNIter(exports, config.nIter);
          const out: AdapterOptions[] = [];
          for (let i = 0; i < n; i++) {
            out.push(sampleRandomParams(exports, config.space));
          }
          return out;
        })();

  const trials: SearchTrial[] = [];
  let higherBetter = false;
  let primary = "rmse";

  for (let index = 0; index < candidates.length; index++) {
    const trialParams = candidates[index]!;
    const adapterOptions = mergeOptions(
      config.baseOptions,
      trialParams,
      config.seed,
    );
    try {
      const cvConfig = factoryCvConfig({
        kind: config.cvKind ?? "kfold",
        nFolds: config.nFolds ?? FACTORY_CV_FOLDS,
        nRepeats: config.nRepeats ?? FACTORY_CV_REPEATS,
        seed: config.seed,
        algorithmId: config.algorithmId,
        featureRefs: config.featureRefs,
        targetRef: config.targetRef,
        ...(config.stratifyColumn
          ? { stratifyColumn: config.stratifyColumn }
          : {}),
      });
      // Inject trial hyperparameters into each fold fit
      cvConfig.adapterOptions = adapterOptions;

      const { summary, metricKind } = runLeakSafeCv(exports, ds, cvConfig);
      const settings = primaryMetricSettings(metricKind);
      higherBetter = settings.higherBetter;
      primary = settings.primary;

      if (summary.mean == null || !Number.isFinite(summary.mean)) {
        trials.push({
          index,
          params: { ...trialParams },
          score: null,
          higherBetter,
          primary,
          cvSummary: summary,
          error:
            summary.failedFolds.length > 0
              ? `All or too few folds failed (${summary.failedFolds.length} failed)`
              : "CV mean undefined",
          tiedBest: false,
        });
      } else {
        trials.push({
          index,
          params: { ...trialParams },
          score: summary.mean,
          higherBetter,
          primary,
          cvSummary: summary,
          error: null,
          tiedBest: false,
        });
      }
    } catch (err) {
      trials.push({
        index,
        params: { ...trialParams },
        score: null,
        higherBetter,
        primary,
        cvSummary: null,
        error: err instanceof Error ? err.message : String(err),
        tiedBest: false,
      });
    }
  }

  // Select best: exclude failed; ties keep all; first in enumeration order wins
  let bestIndex: number | null = null;
  let bestScore: number | null = null;
  const tiedBestIndices: number[] = [];

  for (const t of trials) {
    if (t.score == null || t.error != null) continue;
    if (bestScore == null) {
      bestScore = t.score;
      bestIndex = t.index;
      tiedBestIndices.length = 0;
      tiedBestIndices.push(t.index);
      continue;
    }
    if (isTie(t.score, bestScore)) {
      tiedBestIndices.push(t.index);
      // keep bestIndex as the first (already set)
    } else if (isBetter(t.score, bestScore, higherBetter)) {
      bestScore = t.score;
      bestIndex = t.index;
      tiedBestIndices.length = 0;
      tiedBestIndices.push(t.index);
    }
  }

  for (const t of trials) {
    t.tiedBest = tiedBestIndices.includes(t.index);
  }

  const tieAnnounced = tiedBestIndices.length > 1;

  let refit = null;
  let bestParams: AdapterOptions | null = null;
  if (bestIndex != null) {
    bestParams = { ...trials[bestIndex]!.params };
    const opts = mergeOptions(config.baseOptions, bestParams, config.seed);
    const allIdx = Array.from({ length: ds.rowIds.length }, (_, i) => i);
    const mat = buildXY(ds, config.featureRefs, config.targetRef, allIdx);
    refit = fitAdapter(
      exports,
      config.algorithmId,
      mat.X,
      mat.y,
      mat.nFeatures,
      opts,
    );
  }

  return {
    strategy: config.strategy,
    trials,
    bestIndex,
    bestParams,
    tiedBestIndices,
    tieAnnounced,
    refit,
    nTrain: ds.rowIds.length,
  };
}
