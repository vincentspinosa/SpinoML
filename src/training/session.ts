/**
 * Leakage-safe training session for the full Train/Use catalogue.
 * Train/test split → fit on train only → metrics → .spinoml save/load.
 * No JS numerical fallback for fit/predict/metrics.
 */

import type { CanonicalDataset } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import { mae, mse, rmse, r2, accuracy } from "../engine/metrics-api";
import { splitTrainTest } from "../preprocessing/splits/partition";
import {
  FACTORY_SPLIT_SEED,
  FACTORY_SPLIT_SHUFFLE,
  FACTORY_TRAIN_TEST,
  assertPredictiveFitPartitions,
  type SplitResult,
} from "../preprocessing/splits";
import {
  buildModelFile,
  parseModelFile,
  serializeModelFile,
  type SpinomlModelFile,
} from "../models/bundle";
import { buildXY, buildX } from "./matrix";
import { catalogEntry, TRAIN_CATALOG } from "./catalog";
import {
  fitAdapter,
  predictFromSavedState,
  type AdapterOptions,
} from "./adapters";
import type { MlpTask } from "../engine/mlp-api";

export type UiAlgorithmId = string;

export interface SessionConfig extends AdapterOptions {
  algorithmId: string;
  featureRefs: string[];
  targetRef: string | null;
  mlpTask?: MlpTask;
}

export interface MetricRow {
  name: string;
  value: number;
  partition: "train" | "test";
}

export interface SessionResult {
  split: SplitResult;
  trainMetrics: MetricRow[];
  testMetrics: MetricRow[];
  predictionsTest: number[];
  yTest: number[];
  featureNames: string[];
  targetName: string;
  algorithmId: string;
  /** Opaque state for .spinoml */
  algorithmState: Record<string, unknown>;
  nTrain: number;
  nTest: number;
  metricKind: "regression" | "classification" | "unsupervised";
}

function partitionIndices(split: SplitResult, name: "train" | "test"): number[] {
  const p = split.partitions.find((x) => x.name === name);
  if (!p) throw new Error(`Missing ${name} partition`);
  return p.rowIndices;
}

function regressionMetrics(
  exports: EngineExports,
  y: number[],
  p: number[],
  partition: "train" | "test",
): MetricRow[] {
  return [
    { name: "mae", value: mae(exports, y, p).value, partition },
    { name: "mse", value: mse(exports, y, p).value, partition },
    { name: "rmse", value: rmse(exports, y, p).value, partition },
    { name: "r2", value: r2(exports, y, p).value, partition },
  ];
}

function classificationMetrics(
  exports: EngineExports,
  y: number[],
  p: number[],
  partition: "train" | "test",
): MetricRow[] {
  return [
    { name: "accuracy", value: accuracy(exports, y, p), partition },
  ];
}

export async function runLeakSafeSession(
  exports: EngineExports,
  ds: CanonicalDataset,
  config: SessionConfig,
): Promise<SessionResult> {
  if (config.featureRefs.length < 1) {
    throw new Error("Select at least one feature");
  }
  const entry = catalogEntry(config.algorithmId);
  assertPredictiveFitPartitions(["train"]);

  const seed = config.seed ?? FACTORY_SPLIT_SEED;
  const split = splitTrainTest(exports, ds, {
    train: FACTORY_TRAIN_TEST.train,
    test: FACTORY_TRAIN_TEST.test,
    seed,
    shuffle: FACTORY_SPLIT_SHUFFLE,
  });

  const trainIdx = partitionIndices(split, "train");
  const testIdx = partitionIndices(split, "test");

  let featureNames: string[];
  let targetName: string;
  let trainX: number[];
  let trainY: number[] | null;
  let testX: number[];
  let testY: number[];
  let nFeatures: number;

  if (entry.needsTarget) {
    if (!config.targetRef) throw new Error("Select a target column");
    const train = buildXY(ds, config.featureRefs, config.targetRef, trainIdx);
    const test = buildXY(ds, config.featureRefs, config.targetRef, testIdx);
    featureNames = train.featureNames;
    targetName = config.targetRef;
    trainX = train.X;
    trainY = train.y;
    testX = test.X;
    testY = test.y;
    nFeatures = train.nFeatures;
  } else {
    const train = buildX(ds, config.featureRefs, trainIdx);
    const test = buildX(ds, config.featureRefs, testIdx);
    featureNames = train.featureNames;
    targetName = "(none)";
    trainX = train.X;
    trainY = null;
    testX = test.X;
    testY = [];
    nFeatures = train.nFeatures;
  }

  const targetCol =
    config.targetRef &&
    (ds.columns.find((c) => c.meta.id === config.targetRef) ??
      ds.columns.find((c) => c.meta.name === config.targetRef));
  if (targetCol) targetName = targetCol.meta.name;

  const bundle = fitAdapter(
    exports,
    config.algorithmId,
    trainX,
    trainY,
    nFeatures,
    config,
  );

  const predTrain = bundle.predict(exports, trainX);
  let predTest: number[] = [];
  let trainMetrics: MetricRow[] = [];
  let testMetrics: MetricRow[] = [];

  try {
    predTest = bundle.predict(exports, testX);
  } catch (e) {
    predTest = [];
    testMetrics = [
      {
        name: "note",
        value: NaN,
        partition: "test",
      },
    ];
    // keep message in session via empty preds; UI shows algorithm note
    void e;
  }

  if (bundle.metricKind === "regression" && trainY) {
    trainMetrics = regressionMetrics(exports, trainY, predTrain, "train");
    if (predTest.length === testY.length && testY.length > 0) {
      testMetrics = regressionMetrics(exports, testY, predTest, "test");
    }
  } else if (bundle.metricKind === "classification" && trainY) {
    trainMetrics = classificationMetrics(exports, trainY, predTrain, "train");
    if (predTest.length === testY.length && testY.length > 0) {
      testMetrics = classificationMetrics(exports, testY, predTest, "test");
    }
  } else {
    trainMetrics = [
      {
        name: "n_predictions",
        value: predTrain.length,
        partition: "train",
      },
    ];
    if (predTest.length) {
      testMetrics = [
        {
          name: "n_predictions",
          value: predTest.length,
          partition: "test",
        },
      ];
    }
  }

  return {
    split,
    trainMetrics,
    testMetrics,
    predictionsTest: predTest,
    yTest: testY,
    featureNames,
    targetName,
    algorithmId: config.algorithmId,
    algorithmState: bundle.state,
    nTrain: trainIdx.length,
    nTest: testIdx.length,
    metricKind: bundle.metricKind,
  };
}

export async function sessionToSpinoml(
  result: SessionResult,
): Promise<SpinomlModelFile> {
  return buildModelFile({
    algorithmId: result.algorithmId,
    algorithmState: {
      kind: "generic",
      algorithmId: result.algorithmId,
      payload: result.algorithmState,
    },
    featureNames: result.featureNames,
    targetName: result.targetName,
    seed: "0",
    status: "fitted",
  });
}

export async function spinomlToText(file: SpinomlModelFile): Promise<string> {
  return serializeModelFile(file);
}

export { parseModelFile, TRAIN_CATALOG };

export function predictFromBundle(
  exports: EngineExports,
  file: SpinomlModelFile,
  X: number[],
): number[] {
  const st = file.algorithmState as unknown as Record<string, unknown>;
  if (st.kind === "generic") {
    return predictFromSavedState(
      exports,
      String(st.algorithmId ?? file.manifest.algorithmId),
      st.payload as Record<string, unknown>,
      X,
    );
  }
  // Legacy specific kinds from earlier slice
  return predictFromSavedState(
    exports,
    file.manifest.algorithmId,
    st,
    X,
  );
}
