/**
 * CART sample_weight / class_weight vs sklearn 1.10.0
 * (MSE / Gini / Entropy; ccp_alpha=0; min_impurity_decrease=0).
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
} from "../../../../src/engine/cart-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

function sklearnTree(payload: Record<string, unknown>): {
  predictions: number[];
  impurity0: number;
} {
  const script = py("models/tree-sample-weight/01.py");
  const r = pySpawn(script, {
    input: JSON.stringify(payload),
    encoding: "utf8",
  });
  if (r.status !== 0) throw new Error(r.stderr || r.stdout);
  return JSON.parse(r.stdout);
}

describe("Tree sample_weight / class_weight", () => {
  let ex: EngineExports;
  const rows: number[][] = [];
  const X: number[] = [];
  const yReg: number[] = [];
  const yClf: number[] = [];
  const w: number[] = [];

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;

    for (let i = 0; i < 24; i++) {
      const x = i / 23;
      rows.push([x]);
      X.push(x);
      yReg.push(i < 12 ? 0 : 10);
      yClf.push(i < 12 ? 0 : 1);
      w.push(i < 12 ? 1 : 3);
    }
  });

  it("MSE sample_weight: preds + root impurity match sklearn", () => {
    const ref = sklearnTree({
      task: "regressor",
      X: rows,
      y: yReg,
      sample_weight: w,
      criterion: "squared_error",
      max_depth: 3,
    });
    const fit = fitDecisionTree(ex, X, yReg, 1, {
      task: "regressor",
      criterion: "squared_error",
      maxDepth: 3,
      sampleWeights: w,
      seed: 0n,
    });
    expect(Math.abs(fit.impurities[0]! - ref.impurity0)).toBeLessThan(1e-12);
    const pred = predictDecisionTree(ex, X, fit);
    for (let i = 0; i < yReg.length; i++) {
      expect(Math.abs(pred[i]! - ref.predictions[i]!)).toBeLessThan(1e-12);
    }
  });

  it("Gini sample_weight: preds match sklearn", () => {
    const ref = sklearnTree({
      task: "classifier",
      X: rows,
      y: yClf,
      sample_weight: w,
      criterion: "gini",
      max_depth: 3,
    });
    const fit = fitDecisionTree(ex, X, yClf, 1, {
      task: "classifier",
      criterion: "gini",
      nClasses: 2,
      maxDepth: 3,
      sampleWeights: w,
      seed: 0n,
    });
    expect(Math.abs(fit.impurities[0]! - ref.impurity0)).toBeLessThan(1e-12);
    const pred = predictDecisionTree(ex, X, fit);
    for (let i = 0; i < yClf.length; i++) {
      expect(pred[i]).toBe(ref.predictions[i]);
    }
  });

  it("class_weight balanced expands and matches sklearn", () => {
    const ref = sklearnTree({
      task: "classifier",
      X: rows,
      y: yClf,
      criterion: "gini",
      max_depth: 2,
      class_weight: "balanced",
    });
    const fit = fitDecisionTree(ex, X, yClf, 1, {
      task: "classifier",
      criterion: "gini",
      nClasses: 2,
      maxDepth: 2,
      classWeight: "balanced",
      seed: 0n,
    });
    const pred = predictDecisionTree(ex, X, fit);
    for (let i = 0; i < yClf.length; i++) {
      expect(pred[i]).toBe(ref.predictions[i]);
    }
  });

  it("unit weights reproduce unweighted MSE path", () => {
    const ones = yReg.map(() => 1);
    const a = fitDecisionTree(ex, X, yReg, 1, {
      task: "regressor",
      criterion: "squared_error",
      maxDepth: 2,
      seed: 0n,
    });
    const b = fitDecisionTree(ex, X, yReg, 1, {
      task: "regressor",
      criterion: "squared_error",
      maxDepth: 2,
      sampleWeights: ones,
      seed: 0n,
    });
    const pa = predictDecisionTree(ex, X, a);
    const pb = predictDecisionTree(ex, X, b);
    for (let i = 0; i < yReg.length; i++) {
      expect(Math.abs(pa[i]! - pb[i]!)).toBeLessThan(1e-12);
    }
  });
});
