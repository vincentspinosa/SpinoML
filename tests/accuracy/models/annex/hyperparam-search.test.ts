import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { seedPrng } from "../../../../src/engine/api";
import { createDataset } from "../../../../src/dataset/canonical";
import {
  FACTORY_SEARCH_ITERATIONS,
  SearchSpaceError,
  expandGrid,
  runHyperparameterSearch,
  sampleRandomParams,
  validateSpace,
} from "../../../../src/search";
import {
  sampleLogUniform,
  sampleUniform,
  factorySearchIterations,
} from "../../../../src/engine/search-sample-api";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../../..",
);

async function tinyRegressionDs() {
  // y ≈ 2x + noise
  const x = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
  const y = x.map((v) => 2 * v + (v % 2) * 0.1);
  return createDataset({
    id: "search-reg",
    rowCount: x.length,
    columns: [
      {
        meta: {
          id: "x",
          name: "x",
          storedType: "Float",
          identifierLike: false,
        },
        values: x,
        valid: x.map(() => true),
      },
      {
        meta: {
          id: "y",
          name: "y",
          storedType: "Float",
          identifierLike: false,
        },
        values: y,
        valid: y.map(() => true),
      },
    ],
  });
}

describe("F-48 search space", () => {
  it("factory grid empty until user adds values", () => {
    expect(() => validateSpace("grid", {})).toThrow(SearchSpaceError);
    expect(() => expandGrid({})).toThrow(/empty/i);
  });

  it("grid rejects continuous ranges (deferred)", () => {
    expect(() =>
      expandGrid({ alpha: { kind: "uniform", low: 0.1, high: 1 } }),
    ).toThrow(/deferred|list/i);
  });

  it("grid cartesian product is deterministic", () => {
    const combos = expandGrid({
      alpha: { kind: "list", values: [0.1, 1] },
      fitIntercept: { kind: "list", values: [true, false] },
    });
    expect(combos).toHaveLength(4);
    // alphabetical: alpha then fitIntercept
    expect(combos[0]).toEqual({ alpha: 0.1, fitIntercept: true });
    expect(combos[1]).toEqual({ alpha: 0.1, fitIntercept: false });
    expect(combos[2]).toEqual({ alpha: 1, fitIntercept: true });
    expect(combos[3]).toEqual({ alpha: 1, fitIntercept: false });
  });
});

describe("F-48 search PRNG stream sampling", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("factory iterations = 10 from Wasm", () => {
    expect(factorySearchIterations(ex)).toBe(10);
    expect(FACTORY_SEARCH_ITERATIONS).toBe(10);
  });

  it("uniform / log-uniform draw on STREAM_SEARCH", () => {
    seedPrng(ex, 0n);
    const u = sampleUniform(ex, 0, 1);
    expect(u).toBeGreaterThanOrEqual(0);
    expect(u).toBeLessThan(1);
    const lu = sampleLogUniform(ex, 1e-3, 1e2);
    expect(lu).toBeGreaterThanOrEqual(1e-3);
    expect(lu).toBeLessThan(1e2);
  });

  it("random sampling is reproducible for the same seed", () => {
    seedPrng(ex, 42n);
    const a = sampleRandomParams(ex, {
      alpha: { kind: "log_uniform", low: 0.01, high: 10 },
    });
    seedPrng(ex, 42n);
    const b = sampleRandomParams(ex, {
      alpha: { kind: "log_uniform", low: 0.01, high: 10 },
    });
    expect(a.alpha).toBe(b.alpha);
  });
});

describe("F-48 grid / random search with leakage-safe CV", () => {
  let ex: EngineExports;

  beforeAll(async () => {
    const status = await instantiateEngine(
      fs.readFileSync(path.join(repoRoot, "build/spinoml-engine.wasm")),
    );
    if (!status.ok) throw new Error(status.causes.join("; "));
    ex = status.exports;
  });

  it("grid search selects best, announces ties, refits", async () => {
    const ds = await tinyRegressionDs();
    const result = runHyperparameterSearch(ex, ds, {
      strategy: "grid",
      space: { alpha: { kind: "list", values: [0.01, 1, 100] } },
      seed: 0n,
      algorithmId: "ridge",
      featureRefs: ["x"],
      targetRef: "y",
      nFolds: 3,
      nRepeats: 1,
    });
    expect(result.trials).toHaveLength(3);
    expect(result.bestIndex).not.toBeNull();
    expect(result.refit).not.toBeNull();
    expect(result.refit!.algorithmId).toBe("ridge");
    // Failed trials excluded — all should succeed here
    expect(result.trials.every((t) => t.error == null)).toBe(true);
    expect(result.tiedBestIndices.length).toBeGreaterThanOrEqual(1);
    if (result.tiedBestIndices.length > 1) {
      expect(result.tieAnnounced).toBe(true);
      expect(result.bestIndex).toBe(result.tiedBestIndices[0]);
    }
  });

  it("randomized search uses factory n_iter when omitted", async () => {
    const ds = await tinyRegressionDs();
    const result = runHyperparameterSearch(ex, ds, {
      strategy: "random",
      space: { alpha: { kind: "uniform", low: 0.01, high: 10 } },
      seed: 1n,
      algorithmId: "ridge",
      featureRefs: ["x"],
      targetRef: "y",
      nFolds: 2,
      nRepeats: 1,
    });
    expect(result.trials).toHaveLength(FACTORY_SEARCH_ITERATIONS);
    expect(result.strategy).toBe("random");
  });

  it("stores failed trials and excludes them from best", async () => {
    const ds = await tinyRegressionDs();
    // nClusters is ignored by ridge but still a valid AdapterOptions key —
    // use an invalid algorithm path: empty feature would fail; instead force
    // a bad C-only logistic on continuous y (may still fit). Use nFolds too high.
    const result = runHyperparameterSearch(ex, ds, {
      strategy: "grid",
      space: { alpha: { kind: "list", values: [1] } },
      seed: 0n,
      algorithmId: "ridge",
      featureRefs: ["x"],
      targetRef: "y",
      nFolds: 3,
      nRepeats: 1,
      baseOptions: { alpha: 1 },
    });
    // Inject a synthetic failed trial by checking the selection logic with
    // a second run that includes a deliberately broken feature ref via catch path:
    expect(result.bestIndex).not.toBeNull();
    const broken = runHyperparameterSearch(ex, ds, {
      strategy: "grid",
      space: { alpha: { kind: "list", values: [0.1, 1] } },
      seed: 0n,
      algorithmId: "ridge",
      featureRefs: ["x", "missing_col"],
      targetRef: "y",
      nFolds: 2,
    });
    expect(broken.trials.every((t) => t.error != null)).toBe(true);
    expect(broken.bestIndex).toBeNull();
    expect(broken.refit).toBeNull();
  });
});
