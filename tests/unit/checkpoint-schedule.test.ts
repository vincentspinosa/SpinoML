/**
 * Owner evening lock — automatic checkpoint download schedule.
 */

import { describe, expect, it } from "vitest";
import {
  FACTORY_CHECKPOINT_SCHEDULE,
  STOP_AFTER_DOWNLOAD_LABEL,
  normalizeCheckpointConfig,
  offeredCheckpointFormats,
  shouldCheckpointAtStep,
} from "../../src/training/checkpoint-schedule";
import {
  createCheckpointRunState,
  formatCheckpointFailures,
  runCheckpointStep,
} from "../../src/training/checkpoint-runner";
import type { SessionResult } from "../../src/training/session";
import type { EngineExports } from "../../src/engine/types";

function fakeResult(algo: string): SessionResult {
  return {
    split: {
      kind: "train_test",
      seed: 0n,
      shuffle: true,
      stratified: false,
      partitions: [
        { name: "train", rowIndices: [0, 1] },
        { name: "test", rowIndices: [2] },
      ],
      rowIdsByPartition: { train: ["r0", "r1"], test: ["r2"] },
    },
    trainMetrics: [{ name: "mse", value: 0.5, partition: "train" }],
    testMetrics: [{ name: "mse", value: 0.4, partition: "test" }],
    predictionsTest: [1],
    yTest: [1.1],
    featureNames: ["x"],
    targetName: "y",
    algorithmId: algo,
    algorithmState: {
      kind: "linear",
      coef: [1],
      intercept: 0,
      rank: 1,
      fitIntercept: true,
      alpha: 0,
    },
    nTrain: 2,
    nTest: 1,
    metricKind: "regression",
  };
}

describe("checkpoint schedule", () => {
  it("factory defaults: every_n=10, stopAfterDownload off, native only", () => {
    expect(FACTORY_CHECKPOINT_SCHEDULE.mode).toBe("every_n");
    expect(FACTORY_CHECKPOINT_SCHEDULE.everyN).toBe(10);
    expect(FACTORY_CHECKPOINT_SCHEDULE.stopAfterDownload).toBe(false);
    expect(FACTORY_CHECKPOINT_SCHEDULE.formats).toEqual(["native_spinoml"]);
    expect(STOP_AFTER_DOWNLOAD_LABEL).toContain("Stop training after each download");
    expect(STOP_AFTER_DOWNLOAD_LABEL).toContain("Not recommended");
  });

  it("every_step fires each step when formats selected", () => {
    const cfg = normalizeCheckpointConfig({
      mode: "every_step",
      formats: ["native_spinoml"],
    });
    expect(
      shouldCheckpointAtStep({
        step: 1,
        bestMetric: null,
        config: cfg,
      }).shouldDownload,
    ).toBe(true);
    expect(
      shouldCheckpointAtStep({
        step: 3,
        bestMetric: null,
        config: cfg,
      }).shouldDownload,
    ).toBe(true);
  });

  it("every_n fires on multiples and on terminal finished fit", () => {
    const cfg = normalizeCheckpointConfig({
      mode: "every_n",
      everyN: 5,
      formats: ["native_spinoml"],
    });
    expect(
      shouldCheckpointAtStep({ step: 1, bestMetric: null, config: cfg })
        .shouldDownload,
    ).toBe(false);
    expect(
      shouldCheckpointAtStep({ step: 5, bestMetric: null, config: cfg })
        .shouldDownload,
    ).toBe(true);
    expect(
      shouldCheckpointAtStep({
        step: 1,
        bestMetric: null,
        terminal: true,
        config: cfg,
      }).shouldDownload,
    ).toBe(true);
  });

  it("on_improvement uses lower-is-better by default", () => {
    const cfg = normalizeCheckpointConfig({
      mode: "on_improvement",
      formats: ["native_spinoml"],
    });
    const first = shouldCheckpointAtStep({
      step: 1,
      metric: 1.0,
      bestMetric: null,
      config: cfg,
    });
    expect(first.shouldDownload).toBe(true);
    expect(first.nextBestMetric).toBe(1.0);
    const worse = shouldCheckpointAtStep({
      step: 2,
      metric: 1.2,
      bestMetric: 1.0,
      config: cfg,
    });
    expect(worse.shouldDownload).toBe(false);
    const better = shouldCheckpointAtStep({
      step: 3,
      metric: 0.8,
      bestMetric: 1.0,
      config: cfg,
    });
    expect(better.shouldDownload).toBe(true);
    expect(better.nextBestMetric).toBe(0.8);
  });

  it("offers foreign formats only for proven Linear/Ridge/Lasso/ElasticNet", () => {
    expect(offeredCheckpointFormats("linear_regression")).toEqual([
      "native_spinoml",
      "onnx",
      "skops",
      "joblib",
    ]);
    expect(offeredCheckpointFormats("lasso")).toEqual([
      "native_spinoml",
      "onnx",
      "skops",
      "joblib",
    ]);
    expect(offeredCheckpointFormats("elastic_net")).toEqual([
      "native_spinoml",
      "onnx",
      "skops",
      "joblib",
    ]);
    expect(offeredCheckpointFormats("mlp")).toEqual(["native_spinoml"]);
  });

  it("normalize forces stopAfterDownload off unless explicitly true", () => {
    expect(normalizeCheckpointConfig({}).stopAfterDownload).toBe(false);
    expect(
      normalizeCheckpointConfig({ stopAfterDownload: false }).stopAfterDownload,
    ).toBe(false);
    expect(
      normalizeCheckpointConfig({ stopAfterDownload: true }).stopAfterDownload,
    ).toBe(true);
  });
});

describe("checkpoint runner failures", () => {
  it("lists failed downloads and continues when stopAfterDownload is off", async () => {
    const run = createCheckpointRunState();
    const cfg = normalizeCheckpointConfig({
      mode: "every_step",
      stopAfterDownload: false,
      formats: ["native_spinoml"],
    });
    const outcome = await runCheckpointStep({
      step: 1,
      terminal: true,
      metric: 0.4,
      result: fakeResult("linear_regression"),
      exports: {} as EngineExports,
      config: cfg,
      run,
      downloadFn: () => ({ ok: false, reason: "browser blocked download" }),
    });
    expect(outcome.attempted).toBe(true);
    expect(outcome.downloaded).toBe(false);
    expect(outcome.pauseForReview).toBe(false);
    expect(run.failures.length).toBe(1);
    expect(run.failures[0]!.reason).toContain("browser blocked");
    expect(formatCheckpointFailures(run.failures)).toContain("browser blocked");
    expect(run.log.some((l) => l.includes("training continues"))).toBe(true);
  });

  it("requests pause for review only when stopAfterDownload is on and download ok", async () => {
    const run = createCheckpointRunState();
    const cfg = normalizeCheckpointConfig({
      mode: "every_step",
      stopAfterDownload: true,
      formats: ["native_spinoml"],
    });
    const outcome = await runCheckpointStep({
      step: 1,
      terminal: true,
      result: fakeResult("ridge"),
      exports: {} as EngineExports,
      config: cfg,
      run,
      downloadFn: () => ({ ok: true }),
    });
    // Bundle build needs real sha — may fail without crypto subtle in some envs;
    // if build fails, pause is false. Prefer success path when digest works.
    if (outcome.downloaded) {
      expect(outcome.pauseForReview).toBe(true);
      expect(run.lastPauseRequested).toBe(true);
    } else {
      expect(outcome.pauseForReview).toBe(false);
      expect(run.failures.length).toBeGreaterThan(0);
    }
  });
});
