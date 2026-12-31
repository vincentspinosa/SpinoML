/**
 * Preprocessing lineage: the fitted script of a run is kept with the datasets it gives and chained run after
 * run; a model trained on such a dataset keeps it in its model file; a prediction replays it on data as
 * imported, and never on data already preprocessed.
 */
import { beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { importCsvBytes } from "../../src/preprocessing/import/import-file";
import { runPipeline } from "../../src/pipeline/executor";
import { makeStep, newScript } from "../../src/pipeline/serialize";
import { chainFitted, decidePrep, fittedKey, prepAfterRun } from "../../src/pipeline/lineage";
import type { FittedPipeline } from "../../src/pipeline/fitted";
import { runExperiment } from "../../src/evaluation/protocol";
import { buildModelFile } from "../../src/evaluation/model-file";
import { predictNewData } from "../../src/predictions/predict";
import { modelJsonText } from "../../src/registry/formats";
import { parseModelFile, type SpinomlModelFile } from "../../src/models/bundle";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset } from "../../src/dataset/types";
import type { RoleMap } from "../../src/dataset/roles";
import "../../src/models/specs";
import "../../src/metrics/specs";
import "../../src/pipeline/ops";

/** The predictions, without the metrics nor the search for unusual rows. */
const ONLY = { metrics: false, extrapolation: false } as const;

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
let ex: EngineExports;

beforeAll(async () => {
  const st = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!st.ok) throw new Error("engine");
  ex = st.exports;
});

const CITIES = ["Paris", "Lyon", "Nice"];
function csv(n: number, withTarget = true): string {
  const lines = [withTarget ? "id,x1,x2,city,y" : "id,x1,x2,city"];
  for (let i = 0; i < n; i++) {
    const x1 = i % 9 === 4 ? "" : (Math.sin(i * 0.7) * 10 + 50).toFixed(3);
    const x2 = (Math.cos(i * 0.3) * 3).toFixed(3);
    const city = CITIES[i % 3]!;
    const y = (Number(x1 || 50) * 0.5 - Number(x2) * 2 + (city === "Lyon" ? 4 : 0) + Math.sin(i)).toFixed(3);
    lines.push([`P${1000 + i}`, x1, x2, city, ...(withTarget ? [y] : [])].join(","));
  }
  return lines.join("\n") + "\n";
}

async function load(text: string, id: string): Promise<CanonicalDataset> {
  const r = await importCsvBytes(new TextEncoder().encode(text), {}, { datasetId: id, raggedPolicy: "reject", idColumnPolicy: "do_not_delete" });
  if (!r.ok) throw new Error(r.errors.join("; "));
  return r.commit.dataset;
}

const idOf = (ds: CanonicalDataset, name: string) => ds.columns.find((c) => c.meta.name === name)!.meta.id;
const rolesOf = (ds: CanonicalDataset): RoleMap => Object.fromEntries(ds.columns.map((c) => [c.meta.id, c.meta.name === "y" ? "target" : "feature"]));
const names = (ds: CanonicalDataset) => ds.columns.map((c) => c.meta.name);

async function subset(ds: CanonicalDataset, ids: readonly string[], id: string): Promise<CanonicalDataset> {
  const keep = new Set(ids);
  const idx: number[] = [];
  ds.rowIds.forEach((r, i) => keep.has(r) && idx.push(i));
  const columns = ds.columns.map((c) => ({ ...c, valid: idx.map((i) => c.valid[i]!), values: idx.map((i) => (c.values as unknown[])[i]) as typeof c.values }));
  return createDataset({ id, columns, rowCount: idx.length, rowIds: idx.map((i) => ds.rowIds[i]!), parentFingerprint: ds.fingerprint });
}

/** As a script runs it: split first, then the ID column dropped, imputation, one-hot, scaling. */
async function preprocess(raw: CanonicalDataset) {
  const p = newScript("Prepare");
  p.steps.push(makeStep("split_train_test", [], { test: 0.25 }));
  p.steps.push(makeStep("drop_columns", [idOf(raw, "id")]));
  p.steps.push(makeStep("impute_simple", [idOf(raw, "x1")], { strategy: "median" }));
  p.steps.push(makeStep("one_hot", [idOf(raw, "city")]));
  p.steps.push(makeStep("scale_standard", [idOf(raw, "x1"), idOf(raw, "x2")]));
  return runPipeline(ex, raw, rolesOf(raw), p, { keepStepOutputs: false });
}

describe("preprocessing lineage", () => {
  it("keeps the run's fitted script, chains runs, and marks scripts that combine datasets", async () => {
    const raw = await load(csv(60), "raw");
    const run = await preprocess(raw);
    const prep = prepAfterRun(undefined, run);
    expect(prep?.kind).toBe("fitted");
    if (prep?.kind !== "fitted") return;
    expect(prep.key).toBe(fittedKey(run.fitted));
    // A second run on the result: one chain from the data as imported.
    const p2 = newScript("Second");
    p2.steps.push(makeStep("scale_minmax", [idOf(run.output, "x2")]));
    const run2 = await runPipeline(ex, run.output, run.roles, p2, { keepStepOutputs: false });
    const prep2 = prepAfterRun(prep, run2);
    if (prep2?.kind !== "fitted") throw new Error("chain");
    expect(prep2.fitted.steps.length).toBe(run.fitted.steps.length + run2.fitted.steps.length);
    expect(prep2.fitted.inputSchema).toEqual(run.fitted.inputSchema);
    expect(prep2.key).not.toBe(prep.key);
    expect(chainFitted(null, run.fitted)).toBe(run.fitted);
    expect(prepAfterRun({ kind: "unknown", reason: "x" }, run2)?.kind).toBe("unknown");
  });

  it("a joined, stacked or grouped table is a new one: as imported when its sources are", async () => {
    const raw = await load(csv(60), "raw");
    const other = await load("city,size\nParis,10\nLyon,5\nNice,3\n", "cities");
    const roles = rolesOf(raw);
    const run = async (ds: CanonicalDataset, ...steps: ReturnType<typeof makeStep>[]) => {
      const p = newScript("Run");
      p.steps.push(...steps);
      return runPipeline(ex, ds, roles, p, { keepStepOutputs: false, datasets: new Map([["cities", other], ["raw2", raw]]) });
    };
    const join = () => makeStep("join", [], { other: "cities", leftKeys: ["city"], rightKeys: ["city"] });
    const scale = () => makeStep("scale_standard", [idOf(raw, "x2")]);
    const stack = () => makeStep("concat_rows", [], { others: ["raw2"] });
    const scaled = await run(raw, scale());
    const prepared = prepAfterRun(undefined, scaled)!;
    // Made of data as imported: as imported. The steps after it are the preparation, and new rows have its columns.
    expect(prepAfterRun(undefined, await run(raw, join()), { others: [undefined] })).toBeUndefined();
    const after = prepAfterRun(undefined, await run(raw, join(), scale()), { others: [undefined] });
    if (after?.kind !== "fitted") throw new Error("after");
    expect(after.fitted.steps.map((s) => s.opId)).toEqual(["scale_standard"]);
    expect(after.fitted.inputSchema.map((c) => c.name)).toEqual(["id", "x1", "x2", "city", "y", "size"]);
    // Made of prepared data, or after a step that changed values: its preparation can't be replayed.
    expect(prepAfterRun(prepared, await run(scaled.output, join()), { others: [undefined] })).toMatchObject({ kind: "unknown" });
    expect(prepAfterRun(undefined, await run(raw, join()), { others: [prepared] })).toMatchObject({ kind: "unknown" });
    expect(prepAfterRun(undefined, await run(raw, scale(), join()), { others: [undefined] })).toMatchObject({ kind: "unknown" });
    // Steps that only choose rows or columns change nothing to that.
    expect(prepAfterRun(undefined, await run(raw, makeStep("drop_columns", [idOf(raw, "id")]), join()), { others: [undefined] })).toBeUndefined();
    // The parts of one split, stacked again, keep their preparation; two datasets prepared apart don't have one.
    expect(prepAfterRun(prepared, await run(scaled.output, stack()), { others: [prepared] })).toBe(prepared);
    const own = prepAfterRun(undefined, await run(raw, makeStep("scale_minmax", [idOf(raw, "x2")])))!;
    expect(prepAfterRun(prepared, await run(scaled.output, stack()), { others: [own] })).toMatchObject({ kind: "unknown" });
  });

  it("trains on the preprocessed part, keeps the preprocessing in the model file, and replays it once", async () => {
    const raw = await load(csv(90), "raw");
    const run = await preprocess(raw);
    const prep = prepAfterRun(undefined, run);
    if (prep?.kind !== "fitted") throw new Error("prep");
    const train = await subset(run.output, run.partitions!.rowIds.train!, "raw-train");
    const test = await subset(run.output, run.partitions!.rowIds.test!, "raw-test");

    const result = await runExperiment(ex, { dataset: train, roles: rolesOf(train) }, { algorithmId: "ridge", task: "regression", protocol: { kind: "none", seed: "0" } });
    // The training itself did not preprocess anything: no second run of the script.
    expect(result.final.fittedPipeline).toBeNull();
    const file = await parseModelFile(modelJsonText(await buildModelFile(result, { fittedPipeline: prep.fitted })), "model.json");
    const fp = file.details!.fittedPipeline as unknown as FittedPipeline;
    expect(fp.steps.map((s) => s.opId)).toEqual(prep.fitted.steps.map((s) => s.opId));
    expect(file.details!.inputSchema.map((c) => c.name)).toEqual(expect.arrayContaining(["id", "x1", "x2", "city"]));
    const skipFile: SpinomlModelFile = { ...file, details: { ...file.details!, fittedPipeline: null } };

    // The same run's test part: already preprocessed → not replayed.
    expect(decidePrep(fp, { prep, columns: names(test) })).toMatchObject({ mode: "skip", why: "same_run" });
    const onTest = await predictNewData(ex, skipFile, test, ONLY);

    // New data as imported (ID and city present, no one-hot columns) → replayed, with the training's values.
    const fresh = await load(csv(90, false), "fresh");
    const d = decidePrep(fp, { prep: undefined, columns: names(fresh) });
    expect(d.mode).toBe("apply");
    expect(d.columns).toEqual(expect.arrayContaining(["id", "city"]));
    const onRaw = await predictNewData(ex, file, fresh, ONLY);
    expect(onRaw.embeddedPreprocessing).toBe(true);
    const byRow = new Map(onRaw.rowIds.map((id, i) => [id, onRaw.predictions[i]]));
    expect(onTest.rowIds.map((id) => byRow.get(id))).toEqual(onTest.predictions);

    // A preprocessed file read again (no lineage): its one-hot columns say it is preprocessed.
    expect(decidePrep(fp, { prep: undefined, columns: names(test) })).toMatchObject({ mode: "skip", why: "processed_columns" });
    // Only scaling (same column names before and after): SpinoML cannot tell, the caller says.
    const p = newScript("Scale only");
    p.steps.push(makeStep("scale_standard", [idOf(raw, "x1")]));
    const scaled = await runPipeline(ex, raw, rolesOf(raw), p, { keepStepOutputs: false });
    expect(decidePrep(scaled.fitted, { prep: undefined, columns: names(raw) }).mode).toBe("ask");
    // Prepared by another run, whose values are its own: refused.
    const other = prepAfterRun(undefined, scaled);
    expect(decidePrep(fp, { prep: other, columns: names(test) })).toMatchObject({ mode: "refuse", why: "other_values", columns: ["scale_standard"] });
    const again = prepAfterRun(undefined, await preprocess(await load(csv(40), "again")));
    expect(decidePrep(fp, { prep: again, columns: names(test) }).mode).toBe("refuse");
    // The first steps of the same run only: the next ones are left to replay.
    const first = { ...fp, steps: fp.steps.slice(0, 2) };
    expect(decidePrep(fp, { prep: { kind: "fitted", fitted: first, key: fittedKey(first) }, columns: names(test) })).toMatchObject({ mode: "apply", why: "first_steps", from: 2 });
  });
});
