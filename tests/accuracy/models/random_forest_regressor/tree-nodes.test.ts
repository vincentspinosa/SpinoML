/**
 * Packed tree nodes survive JavaScript copies:
 * a leaf's (feature −1, left −1) pair is a NaN bit pattern that JavaScript may canonicalize, and
 * JSON turns into null.
 */
import { decodeNodes } from "../../../helpers/one-tree";
import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import "../../../../src/models/specs";
import { instantiateEngine } from "../../../../src/engine/load";
import type { EngineExports } from "../../../../src/engine/types";
import { getAlgorithm } from "../../../../src/models/registry";
import { resolveParams } from "../../../../src/core/params";
import { createDataset } from "../../../../src/dataset/canonical";
import { runExperiment } from "../../../../src/evaluation/protocol";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../..");
async function engine(): Promise<EngineExports> {
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error(s.causes.join("; "));
  return s.exports;
}
function data(n: number, seed: number) {
  let st = seed;
  const r = () => ((st = (Math.imul(st, 1664525) + 1013904223) >>> 0) + 0.5) / 4294967296;
  const X = Array.from({ length: n * 4 }, r);
  const y = Array.from({ length: n }, (_, i) => X[i * 4]! * 2 + r());
  return { X, y, yc: y.map((v) => (v > 1.5 ? 1 : 0)) };
}

describe("tree nodes", () => {
  it("predictions are unchanged after canonical-NaN and JSON copies of the state (forest, boosting, isolation forest)", async () => {
    const ex = await engine();
    const { X, y, yc } = data(400, 3);
    const cases: Array<[string, number[] | undefined, Record<string, unknown>]> = [
      ["random_forest_classifier", yc, { nEstimators: 5 }],
      ["random_forest_regressor", y, { nEstimators: 5 }],
      ["gradient_boosting_classifier", yc, { nEstimators: 5 }],
      ["isolation_forest", undefined, { nEstimators: 5 }],
    ];
    for (const [id, target, p] of cases) {
      const spec = getAlgorithm(id);
      const task = id.includes("classifier") ? "binary" : id === "isolation_forest" ? "anomaly" : "regression";
      const out = spec.fit(ex, { X, nFeatures: 4, nRows: 400, task, ...(target ? { y: target } : {}), ...(task === "binary" ? { nClasses: 2 } : {}) } as never, resolveParams(spec.params, p as never));
      const ref = spec.predict(ex, out.state as never, X);
      const state = out.state as Record<string, unknown> & { nodes: number[] };
      expect(state.nodes.some(Number.isNaN), id).toBe(true);
      const canonical = { ...state, nodes: state.nodes.map((v) => (Number.isNaN(v) ? Number.NaN : v)) };
      const viaJson = JSON.parse(JSON.stringify(state)) as typeof state;
      expect(viaJson.nodes.includes(null as never), id).toBe(true);
      for (const st of [canonical, viaJson]) {
        const o = spec.predict(ex, st as never, X);
        expect(o.predictions, id).toEqual(ref.predictions);
        if (ref.scores) expect(o.scores, id).toEqual(ref.scores);
      }
    }
    const spec = getAlgorithm("random_forest_regressor");
    const t = spec.fit(ex, { X, nFeatures: 4, nRows: 400, task: "regression", y } as never, resolveParams(spec.params, { nEstimators: 1, bootstrap: false }));
    const leaves = decodeNodes({ nodes: (t.state as { nodes: number[] }).nodes.map((v) => (Number.isNaN(v) ? Number.NaN : v)), nodeCount: (t.state as { nodeCount: number }).nodeCount }).filter((n) => n.feature < 0);
    expect(leaves.every((n) => n.left === -1)).toBe(true);
  });

  it("a large fully grown tree: a full run works", async () => {
    const ex = await engine();
    const n = 16000;
    const { X, y } = data(n, 9);
    const cols = Array.from({ length: 4 }, (_, j) => ({ meta: { id: `x${j}`, name: `x${j}`, storedType: "Float" as const, identifierLike: false }, values: Array.from({ length: n }, (_, i) => X[i * 4 + j]!), valid: Array.from({ length: n }, () => true) }));
    const ds = await createDataset({ id: "t", rowCount: n, columns: [...cols, { meta: { id: "y", name: "y", storedType: "Float", identifierLike: false }, values: y, valid: y.map(() => true) }] });
    const res = await runExperiment(ex, { dataset: ds, roles: { x0: "feature", x1: "feature", x2: "feature", x3: "feature", y: "target" } }, { algorithmId: "random_forest_regressor", params: { nEstimators: 1, bootstrap: false }, protocol: { kind: "holdout", test: 0.25, seed: 1 }, baselines: false });
    expect(res.warnings.filter((w) => /details unavailable/i.test(w))).toEqual([]);
    const spec = getAlgorithm("random_forest_regressor");
    const big = spec.fit(ex, { X, nFeatures: 4, nRows: n, task: "regression", y } as never, resolveParams(spec.params, { nEstimators: 1, bootstrap: false }));
    expect((big.state as { nodeCount: number }).nodeCount).toBeGreaterThan(16384);
    expect(res.summary.test?.r2?.mean ?? -1).toBeGreaterThan(0.5);
  }, 120000);
});
