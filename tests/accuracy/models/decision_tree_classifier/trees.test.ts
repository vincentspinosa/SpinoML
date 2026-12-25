import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import {
  fitDecisionTree,
  predictDecisionTree,
  fitRandomForest,
  predictRandomForest,
} from "../../../../src/engine/cart-api";
import { listRegisteredAlgorithms } from "../../../../src/models/lifecycle";
import "../../../../src/models/register-implemented";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

describe("Decision Tree and Random Forest", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("registers tree and forest estimators", () => {
    const ids = listRegisteredAlgorithms();
    expect(ids).toContain("decision_tree_regressor");
    expect(ids).toContain("decision_tree_classifier");
    expect(ids).toContain("random_forest_regressor");
    expect(ids).toContain("random_forest_classifier");
  });

  it("DecisionTreeRegressor recovers piecewise constant y", () => {
    // x < 0.5 → 0; else → 10
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 20; i++) {
      const x = i / 19;
      X.push(x);
      y.push(x < 0.5 ? 0 : 10);
    }
    const fit = fitDecisionTree(ex, X, y, 1, {
      task: "regressor",
      criterion: "squared_error",
      seed: 0n,
    });
    const pred = predictDecisionTree(ex, [0.1, 0.9], fit);
    expect(Math.abs(pred[0]!)).toBeLessThan(1e-9);
    expect(Math.abs(pred[1]! - 10)).toBeLessThan(1e-9);
  });

  it("DecisionTreeClassifier separates two classes (gini)", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 10; i++) {
      X.push(i * 0.05, 0);
      y.push(0);
      X.push(5 + i * 0.05, 0);
      y.push(1);
    }
    const fit = fitDecisionTree(ex, X, y, 2, {
      task: "classifier",
      criterion: "gini",
      nClasses: 2,
      seed: 0n,
    });
    const pred = predictDecisionTree(ex, [0.1, 0, 5.2, 0], fit);
    expect(pred[0]).toBe(0);
    expect(pred[1]).toBe(1);
  });

  it("RandomForestRegressor averages toward true level", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 30; i++) {
      X.push(i / 29);
      y.push(2 + 3 * (i / 29));
    }
    const fit = fitRandomForest(ex, X, y, 1, {
      task: "regressor",
      nEstimators: 20,
      maxFeatures: 1.0,
      bootstrap: true,
      seed: 0n,
    });
    const { predictions } = predictRandomForest(ex, X, fit);
    let mse = 0;
    for (let i = 0; i < y.length; i++) {
      const d = predictions[i]! - y[i]!;
      mse += d * d;
    }
    mse /= y.length;
    expect(mse).toBeLessThan(0.5);
  });

  it("RandomForestClassifier majority vote on blobs", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 15; i++) {
      X.push(i * 0.02, i * 0.01);
      y.push(0);
      X.push(3 + i * 0.02, 3 + i * 0.01);
      y.push(1);
    }
    const fit = fitRandomForest(ex, X, y, 2, {
      task: "classifier",
      nEstimators: 15,
      maxFeatures: "sqrt",
      nClasses: 2,
      bootstrap: true,
      seed: 0n,
    });
    const { predictions } = predictRandomForest(
      ex,
      [0.05, 0.02, 3.1, 3.05],
      fit,
    );
    expect(predictions[0]).toBe(0);
    expect(predictions[1]).toBe(1);
  });
});
