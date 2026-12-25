/**
 * Parity suite (SDK Implementation, Step 13, A T1): for every algorithm, a training and a prediction
 * in the SDK equal the same work done with the shared core directly (Train a Model's
 * `buildExperimentCore` → `runExperiment` → `buildModelFileV2`, Predict's `predictNewData`):
 * the result, the metrics, the predictions and the saved model's bytes (but its creation time,
 * timings and the digest over them).
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { buildExperimentCore, experimentRolesCore } from "../../../../src/app-core/training";
import { taskInForce } from "../../../../src/app-core/preflight";
import { runExperiment, type ExperimentResult } from "../../../../src/evaluation/protocol";
import { buildModelFileV2 } from "../../../../src/evaluation/model-file";
import type { EngineExports } from "../../../../src/engine/types";
import { getAlgorithm, listAlgorithms } from "../../../../src/models/registry";
import { predictNewData } from "../../../../src/predictions/predict";
import { modelJsonText } from "../../../../src/registry/formats";
import { Dataset } from "../../src/data/index";
import { stateOf } from "../../src/data/dataset";
import { Model, TrainedModel, TrainingResult } from "../../src/models/index";
import { SpinoML } from "../../src/runtime/spinoml";
import { unitTestEngine } from "../helpers";
import { tmpDir } from "../data-helpers";

let ex: EngineExports;
let data: Dataset;
const dir = tmpDir("parity");
const UI_PROTOCOL = { kind: "holdout" as const, test: 0.2, stratify: true, shuffle: true, nFolds: 5, nRepeats: 3 };

beforeAll(async () => {
  ex = (await unitTestEngine()).ex;
  const lines = ["x1,x2,x3,x4,yreg,ycls"];
  for (let i = 0; i < 120; i++) {
    const x1 = Math.sin(i * 0.37) * 3;
    const x2 = Math.cos(i * 0.11) * 2;
    const x3 = ((i * 7) % 13) / 4;
    const x4 = Math.sin(i * 1.3) + (i % 5) * 0.2;
    lines.push([x1, x2, x3, x4, 2 * x1 - x2 + 0.5 * x3 + Math.cos(i * 0.9) * 0.4].map((v) => v.toFixed(4)).join(",") + `,${x1 + 0.3 * x2 > 0 ? "yes" : "no"}`);
  }
  data = await Dataset.fromText(`${lines.join("\n")}\n`, { name: "parity.csv" });
});
afterAll(() => SpinoML.close());

const noClock = (text: string) => text.replace(/"createdAt": "[^"]*"/g, '"createdAt": ""').replace(/"payloadDigest": "[0-9a-f]*"/g, '"payloadDigest": ""').replace(/"timings": \{[^}]*\}/g, '"timings": {}');
function comparable(r: ExperimentResult): unknown {
  const { timings: _t, ...rest } = r;
  return JSON.parse(JSON.stringify({ ...rest, splits: r.splits.map(({ fitMs: _f, ...s }) => s) }, (_k, v) => (typeof v === "bigint" ? v.toString() : v)));
}

describe("every algorithm: the SDK equals the shared core", () => {
  for (const a of listAlgorithms({ includeBaselines: true })) {
    it(a.id, async () => {
      const target = !a.needsTarget ? null : a.family === "regression" ? "yreg" : "ycls";
      const features = ["x1", "x2", "x3", "x4"];
      const protocol = a.needsTarget ? UI_PROTOCOL : { ...UI_PROTOCOL, kind: "none" as const };
      // The SDK.
      const r = await new Model(a.id).train(target, data, { features: { include: features }, ...(a.needsTarget ? {} : { protocol: { kind: "none" } }) });
      // The core, as Train a Model calls it.
      const s = stateOf(data);
      const tid = target ? s.ds.columns.find((c) => c.meta.name === target)!.meta.id : null;
      const roles = experimentRolesCore(s.ds, s.roles, tid, { mode: "include", explicit: features.map((n) => s.ds.columns.find((c) => c.meta.name === n)!.meta.id), rules: [] });
      const b = await buildExperimentCore({ dataset: s.ds, roles, algorithmId: a.id, params: {}, task: taskInForce(tid ? s.ds.columns.find((c) => c.meta.id === tid)! : null, null), protocol, seed: "0", validation: null });
      const ref = await runExperiment(ex, b.input, b.config);
      expect(comparable(TrainingResult.resultOf(r))).toEqual(comparable(ref));
      expect(r.summary).toEqual(JSON.parse(JSON.stringify(ref.summary)));
      // The saved model's bytes.
      const cols = s.ds.columns.filter((c) => ref.featureNames.includes(c.meta.name)).map((c) => ({ name: c.meta.name, type: c.meta.storedType, ...(c.meta.categories ? { categories: c.meta.categories } : {}) }));
      const refFile = await buildModelFileV2(ref, { inputColumns: cols, fittedPipeline: null });
      const saved = fs.readFileSync(await r.model.save(path.join(dir, `${a.id}.json`)), "utf8");
      expect(noClock(saved)).toBe(noClock(modelJsonText(refFile)));
      // Predictions on the data.
      if (getAlgorithm(a.id).supports.predictsNewData) {
        const o = await r.model.predict(data);
        const p = await predictNewData(ex, TrainedModel.fileOf(r.model), s.ds);
        expect(o.predictions).toEqual(p.predictions);
        expect(o.metrics.values ? Object.fromEntries(Object.entries(o.metrics.values).map(([k, v]) => [k, v.value])) : null).toEqual(p.metrics ? Object.fromEntries(p.metrics.metrics.map((m) => [m.id, m.value])) : null);
      }
    });
  }
});
