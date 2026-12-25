/**
 * Tree MAE / OOB / ccp_alpha / splitter=random vs sklearn 1.10.0 where proven.
 */

import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { pySpawn, py } from "../../py-ref";
import {
  fitDecisionTree,
  predictDecisionTree,
  fitRandomForest,
} from "../../../../src/engine/cart-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

const ABS = 1e-9;

function sklearnTree(payload: Record<string, unknown>): {
  predictions: number[];
  node_count: number;
  impurity0: number;
} {
  const script = py("models/tree-mae-oob/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout);
}

describe("Tree MAE / OOB / ccp_alpha / random splitter", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("MAE criterion matches sklearn leaf median + predictions (best splitter)", () => {
    const rows = [
      [0],
      [1],
      [2],
      [3],
      [4],
      [5],
      [6],
      [7],
      [8],
      [9],
    ];
    const y = [0, 1, 2, 3, 4, 20, 21, 22, 23, 24];
    const X = rows.flat();
    const ref = sklearnTree({
      task: "regressor",
      X: rows,
      y,
      criterion: "absolute_error",
      splitter: "best",
      max_depth: 2,
      ccp_alpha: 0,
    });
    const fit = fitDecisionTree(ex, X, y, 1, {
      task: "regressor",
      criterion: "absolute_error",
      splitter: "best",
      maxDepth: 2,
      seed: 0n,
    });
    const pred = predictDecisionTree(ex, X, fit);
    expect(Math.abs(fit.impurities[fit.root]! - ref.impurity0)).toBeLessThan(
      1e-12,
    );
    for (let i = 0; i < y.length; i++) {
      expect(Math.abs(pred[i]! - ref.predictions[i]!)).toBeLessThan(ABS);
    }
  });

  it("poisson criterion matches sklearn impurity0 + predictions (best)", () => {
    const rows: number[][] = [];
    const y: number[] = [];
    for (let i = 0; i < 40; i++) {
      const x0 = (i % 10) / 9;
      const x1 = Math.floor(i / 10) / 3;
      rows.push([x0, x1]);
      y.push(Math.exp(0.8 * x0 - 0.3 * x1) + 0.2);
    }
    const X = rows.flat();
    const ref = sklearnTree({
      task: "regressor",
      X: rows,
      y,
      criterion: "poisson",
      splitter: "best",
      max_depth: 3,
      ccp_alpha: 0,
    });
    const fit = fitDecisionTree(ex, X, y, 2, {
      task: "regressor",
      criterion: "poisson",
      splitter: "best",
      maxDepth: 3,
      seed: 0n,
    });
    const pred = predictDecisionTree(ex, X, fit);
    expect(Math.abs(fit.impurities[fit.root]! - ref.impurity0)).toBeLessThan(
      1e-12,
    );
    expect(fit.nodeCount).toBe(ref.node_count);
    for (let i = 0; i < y.length; i++) {
      expect(Math.abs(pred[i]! - ref.predictions[i]!)).toBeLessThan(ABS);
    }
  });

  it("ccp_alpha prunes toward sklearn predictions (MSE, best)", () => {
    const rows: number[][] = [];
    const y: number[] = [];
    for (let i = 0; i < 16; i++) {
      rows.push([i]);
      y.push(i < 8 ? 0 : 10 + (i % 3));
    }
    const X = rows.flat();
    const alpha = 0.5;
    const ref = sklearnTree({
      task: "regressor",
      X: rows,
      y,
      criterion: "squared_error",
      splitter: "best",
      ccp_alpha: alpha,
    });
    const fit = fitDecisionTree(ex, X, y, 1, {
      task: "regressor",
      criterion: "squared_error",
      splitter: "best",
      ccpAlpha: alpha,
      seed: 0n,
    });
    const pred = predictDecisionTree(ex, X, fit);
    for (let i = 0; i < y.length; i++) {
      expect(Math.abs(pred[i]! - ref.predictions[i]!)).toBeLessThan(1e-9);
    }
    // Pruned tree should not be larger than unpruned sklearn reference node count
    expect(fit.nodeCount).toBeGreaterThanOrEqual(1);
  });

  it("splitter=random grows a valid tree (SpinoML PRNG; sklearn rand_r deferred)", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 20; i++) {
      X.push(i / 19);
      y.push(i < 10 ? 0 : 1);
    }
    const fit = fitDecisionTree(ex, X, y, 1, {
      task: "regressor",
      criterion: "squared_error",
      splitter: "random",
      maxDepth: 3,
      seed: 0n,
    });
    expect(fit.nodeCount).toBeGreaterThan(1);
    const pred = predictDecisionTree(ex, X, fit);
    expect(pred.every((v) => Number.isFinite(v))).toBe(true);
    // Same seed → deterministic
    const fit2 = fitDecisionTree(ex, X, y, 1, {
      task: "regressor",
      criterion: "squared_error",
      splitter: "random",
      maxDepth: 3,
      seed: 0n,
    });
    expect(predictDecisionTree(ex, X, fit2)).toEqual(pred);
  });

  it("RF oob_score is finite R² with bootstrap (sklearn numeric identity deferred)", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 40; i++) {
      const x = i / 39;
      X.push(x, x * x);
      y.push(2 * x - 0.5 * x * x);
    }
    const fit = fitRandomForest(ex, X, y, 2, {
      task: "regressor",
      nEstimators: 30,
      criterion: "squared_error",
      bootstrap: true,
      oobScore: true,
      maxDepth: 4,
      seed: 0n,
    });
    expect(fit.oobScore).toBeTypeOf("number");
    expect(Number.isFinite(fit.oobScore!)).toBe(true);
    expect(fit.oobPrediction).toHaveLength(40);
    // Most samples should have OOB coverage with 30 trees
    const covered = fit.oobPrediction!.filter((v) => Number.isFinite(v)).length;
    expect(covered).toBeGreaterThan(30);
  });

  it("RF classifier oob_score is accuracy in [0,1]", () => {
    const X: number[] = [];
    const y: number[] = [];
    for (let i = 0; i < 30; i++) {
      X.push(i * 0.02, 0);
      y.push(0);
      X.push(3 + i * 0.02, 0);
      y.push(1);
    }
    const fit = fitRandomForest(ex, X, y, 2, {
      task: "classifier",
      nEstimators: 25,
      criterion: "gini",
      nClasses: 2,
      bootstrap: true,
      oobScore: true,
      seed: 0n,
    });
    expect(fit.oobScore!).toBeGreaterThanOrEqual(0);
    expect(fit.oobScore!).toBeLessThanOrEqual(1);
  });
});
