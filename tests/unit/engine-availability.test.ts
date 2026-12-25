/**
 * Vincent lock: unbuilt engine edges must not appear as selectable UI.
 */

import { describe, expect, it } from "vitest";
import { t } from "../../src/i18n/translate";
import {
  PREPROCESS_HIDDEN_OPS,
  PREPROCESS_UI_OPS,
  isPreprocessOpSelectable,
  searchableDistsForStrategy,
  showsNClustersControl,
  showsSvcProbabilityControl,
  hasProvenForeignCheckpoint,
  MLP_DEFERRED_UI_FLAGS,
} from "../../src/ui/engine-availability";
import { offeredCheckpointFormats } from "../../src/training/checkpoint-schedule";
import { TRAIN_CATALOG } from "../../src/training/catalog";

describe("engine-availability UI gating", () => {
  it("hides join_note from preprocess selectable ops", () => {
    expect(isPreprocessOpSelectable("join_note")).toBe(false);
    expect(PREPROCESS_HIDDEN_OPS).toContain("join_note");
    expect(PREPROCESS_UI_OPS).not.toContain("join_note");
    expect(isPreprocessOpSelectable("concat")).toBe(true);
    expect(isPreprocessOpSelectable("standard")).toBe(true);
  });

  it("hides n_clusters for DBSCAN; shows for other clustering algos", () => {
    expect(showsNClustersControl("dbscan")).toBe(false);
    expect(showsNClustersControl("kmeans")).toBe(true);
    expect(showsNClustersControl("agglomerative")).toBe(true);
    expect(showsNClustersControl("gaussian_mixture")).toBe(true);
    expect(showsNClustersControl("linear_regression")).toBe(false);
  });

  it("offers Platt probability only for non-linear SVC", () => {
    expect(showsSvcProbabilityControl("svc", "rbf")).toBe(true);
    expect(showsSvcProbabilityControl("svc", "linear")).toBe(false);
    expect(showsSvcProbabilityControl("svr", "rbf")).toBe(false);
  });

  it("grid search only exposes list distribution", () => {
    expect(searchableDistsForStrategy("grid")).toEqual(["list"]);
    expect(searchableDistsForStrategy("random")).toEqual([
      "list",
      "uniform",
      "log_uniform",
    ]);
  });

  it("checkpoint foreign formats match proven linear set only", () => {
    for (const id of [
      "linear_regression",
      "ridge",
      "lasso",
      "elastic_net",
    ]) {
      expect(hasProvenForeignCheckpoint(id)).toBe(true);
      expect(offeredCheckpointFormats(id)).toContain("onnx");
    }
    expect(hasProvenForeignCheckpoint("mlp")).toBe(false);
    expect(offeredCheckpointFormats("logistic_regression")).toEqual([
      "native_spinoml",
    ]);
  });

  it("does not list deferred MLP BN flags as offered UI", () => {
    expect(MLP_DEFERRED_UI_FLAGS).toContain("batchNormAffineFalse");
    expect(MLP_DEFERRED_UI_FLAGS).toContain(
      "batchNormTrackRunningStatsFalse",
    );
  });

  it("mlpFullNote does not claim landed optimizers as deferred", () => {
    const note = t("train.mlpFullNote");
    expect(note.toLowerCase()).not.toMatch(
      /adamw.*remain deferred|rmsprop.*remain deferred/,
    );
    expect(note).toMatch(/affine=false/);
    expect(note).toMatch(/factory defaults/);
  });

  it("Train catalog only lists registered algorithms (no ghost entries)", () => {
    const ids = TRAIN_CATALOG.map((c) => c.algorithmId);
    expect(new Set(ids).size).toBe(ids.length);
    expect(ids).not.toContain("join_note");
  });
});
