/** Shared by the two baseline tests (tests/accuracy/models/dummy_*): fit on the given rows, predict all. */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../../src/engine/load";
import type { EngineExports } from "../../../src/engine/types";
import { getAlgorithm } from "../../../src/models/registry";
import "../../../src/models/specs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../..");
let ex: EngineExports | null = null;

export async function engine(): Promise<EngineExports> {
  if (ex) return ex;
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error(s.causes.join("; "));
  return (ex = s.exports);
}

/** Fit `id` on rows `train` of y (X is a dummy column: baselines ignore features); predict every row. */
export async function fitPredict(id: "dummy_regressor" | "dummy_classifier", y: number[], train: number[], params: Record<string, unknown>, k?: number): Promise<{ predictions: number[]; proba: number[] | null }> {
  const e = await engine();
  const spec = getAlgorithm(id);
  const fit = spec.fit(e, { X: train.map(() => 0), nFeatures: 1, nRows: train.length, y: train.map((i) => y[i]!), ...(k ? { nClasses: k } : {}), task: id === "dummy_regressor" ? "regression" : k === 2 ? "binary" : "multiclass" }, params as never);
  const p = spec.predict(e, fit.state, y.map(() => 0));
  return { predictions: p.predictions, proba: p.proba ?? null };
}

export const first70 = (n: number) => Array.from({ length: Math.ceil(n * 0.7) }, (_, i) => i);
