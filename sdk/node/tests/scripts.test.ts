/**
 * DataScript and Data.run (SDK Implementation, Step 7 A–B, O5, O6): script files read and written
 * as No-Code reads and writes them; the builder; checks; runs equal to No-Code's own sequence
 * (placeSplit → prepareScriptRun → runPipeline), with splits, several inputs, step outputs, files,
 * "run up to here", the row-order rule and the preprocessing lineage.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { outputFromFile, rebindColumns, type ScriptFile } from "../../../src/app-core/script-file";
import { placeSplit } from "../../../src/app-core/script-output";
import { partitionLabel, prepareScriptRun, runScriptPayload, subsetRows } from "../../../src/app-core/script-run";
import { createDataset } from "../../../src/dataset/canonical";
import { datasetToCsv, DEFAULT_CSV_EXPORT } from "../../../src/dataset/csv-export";
import type { EngineExports } from "../../../src/engine/types";
import { prepAfterRun } from "../../../src/pipeline/lineage";
import { parseScript } from "../../../src/pipeline/serialize";
import { Data, Dataset, DataScript, type SplitDatasets } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import { DatasetNeedsFixingError, OptionError, OutputCollisionError, ScriptFormatError, ScriptInputError, ScriptValidationError, SplitError, UnsupportedFormatError } from "../src/internal/errors";
import { sha256Hex } from "../src/runtime/fs";
import { SpinoML } from "../src/runtime/spinoml";
import { repoRoot, unitTestEngine } from "./helpers";
import { tmpDir, writeFile } from "./data-helpers";

let ex: EngineExports;
beforeAll(async () => {
  ex = (await unitTestEngine()).ex;
});
afterAll(() => SpinoML.close());
const dir = tmpDir("scripts");
const fixtures = path.join(repoRoot, "tests/fixtures/sdk");
const tutorial = path.join(repoRoot, "src/assets/breast-cancer-dataset.csv");
const CITIES = ["Paris", "Lyon", "Nice"];
function csv(n: number, offset = 0): string {
  const lines = ["id,x1,x2,city,y"];
  for (let i = offset; i < n + offset; i++) {
    const x1 = i % 9 === 4 ? "" : (Math.sin(i * 0.7) * 10 + 50).toFixed(3);
    lines.push([`P${1000 + i}`, x1, (Math.cos(i * 0.3) * 3).toFixed(3), CITIES[i % 3], i % 2 ? "yes" : "no"].join(","));
  }
  return `${lines.join("\n")}\n`;
}

/** No-Code's run of a bound script on one dataset (PreparePage's sequence), for comparison. */
async function noCodeRun(d: Dataset, script: DataScript) {
  const s = stateOf(d);
  const file = script.toObject();
  const names = file.columnNames ?? {};
  const bound = rebindColumns(parseScript(JSON.stringify(file)), names, s.ds.columns.map((c) => ({ id: c.meta.id, name: c.meta.name }))).script;
  const cfg = outputFromFile(file, (n) => s.ds.columns.find((c) => c.meta.name === n)?.meta.id);
  const target = s.ds.columns.find((c) => s.roles[c.meta.id] === "target")?.meta.id ?? null;
  const place = placeSplit(bound, cfg, target);
  const prepared = await prepareScriptRun(null, { slots: [{ letter: "A", id: s.ds.id, name: s.name, needsFixing: false, dataset: s.ds, roles: s.roles }], pipeline: place.pipeline, others: {} });
  return { result: await runScriptPayload(ex, prepared.payload), cfg };
}

describe("DataScript files", () => {
  it("reads the script No-Code downloaded (fixture), with its download section", async () => {
    const sc = await DataScript.load(path.join(fixtures, "script.json"));
    expect(sc.steps.map((s) => s.op_id)).toEqual(["drop_column_by_index", "scale_minmax"]);
    expect(sc.output).toEqual({ mode: "train_val", percentages: [80, 20], stratify_by: "diagnosis", seed: "0", intermediate: "same" });
  });

  it("refuses what is not a script; an unknown major version is UnsupportedFormatError", async () => {
    await expect(DataScript.load(writeFile(dir, "nojson.json", "{"))).rejects.toBeInstanceOf(ScriptFormatError);
    expect(() => DataScript.fromObject({ kind: "spinoml-model" })).toThrow(ScriptFormatError);
    expect(() => DataScript.fromObject({ kind: "spinoml-script", schemaVersion: "9.0.0", id: "s", name: "s", steps: [] })).toThrow(UnsupportedFormatError);
    expect(() => DataScript.fromObject({ kind: "spinoml-script", schemaVersion: "2.1.0", id: "s", name: "s", steps: [{ opId: "nope" }] })).toThrow(/Unknown operation/);
  });

  it("converts a legacy 1.0 pipeline and binds it by column name", async () => {
    const sc = DataScript.fromObject({ kind: "spinoml-pipeline", pipelineSchemaVersion: "1.0.0", name: "old", operations: [{ id: "standard_scale", params: { columns: ["x2"] } }] });
    const d = await Dataset.fromText(csv(30), { name: "a.csv" });
    const r = (await sc.run(d)) as Dataset;
    const x2 = r.rows().map((row) => row.x2 as number);
    expect(Math.abs(x2.reduce((a, b) => a + b, 0) / x2.length)).toBeLessThan(1e-12);
  });

  it("save writes No-Code's script file; No-Code's reading gives the same script back", async () => {
    const sc = new DataScript("Prep").add("impute_simple", { columns: ["x1"], strategy: "median" }).add("one_hot", { columns: ["city"] }).add("scale_standard", { columns: { rules: [{ by: "type", types: ["numeric"] }] } });
    sc.output = { mode: "train_test", percentages: [75, 25], stratify_by: "y", seed: "7" };
    const f = await sc.save(path.join(dir, "prep"));
    expect(f).toBe(path.join(dir, "prep.json"));
    const text = fs.readFileSync(f, "utf8");
    const raw = JSON.parse(text) as ScriptFile;
    expect(raw.kind).toBe("spinoml-script");
    expect(raw.output).toEqual({ mode: "train_test", percentages: [75, 25], stratifyBy: "y", seed: "7" });
    // No-Code's loadScriptText: parseScript, rebindColumns by columnNames, outputFromFile.
    const d = await Dataset.fromText(csv(30), { name: "a.csv" });
    const cols = stateOf(d).ds.columns.map((c) => ({ id: c.meta.id, name: c.meta.name }));
    const { script, unmatched } = rebindColumns(parseScript(text), raw.columnNames!, cols);
    expect(unmatched).toEqual([]);
    expect(script.steps[0]!.columns.explicit).toEqual([cols.find((c) => c.name === "x1")!.id]);
    expect(outputFromFile(raw, (n) => cols.find((c) => c.name === n)?.id)).toMatchObject({ mode: "train_test", parts: [75, 25], stratify: true, stratifyColumn: cols.find((c) => c.name === "y")!.id, seed: "7" });
    expect((await DataScript.load(f)).toObject()).toEqual(raw);
  });
});

describe("the builder", () => {
  it("add, steps, remove, move; parameters checked against the operation", () => {
    const sc = new DataScript("b").add("scale_standard", { columns: ["x1"] }).add("log", { columns: ["x2"], base: "e", fit_on: "all" }).add("one_hot", { columns: ["city"], download_after: true });
    expect(sc.steps.map((s) => [s.index, s.op_id, s.columns.explicit])).toEqual([[0, "scale_standard", ["x1"]], [1, "log", ["x2"]], [2, "one_hot", ["city"]]]);
    expect(sc.steps[2]!.download_after).toBe(true);
    sc.move(2, -1).remove(0);
    expect(sc.steps.map((s) => s.op_id)).toEqual(["one_hot", "log"]);
    expect(() => sc.add("scale_standrd")).toThrow(/did you mean "scale_standard"/);
    expect(() => sc.add("impute_simple", { strategy: "average" })).toThrow(/"strategy" must be one of/);
    expect(() => sc.add("impute_simple", { strategi: "mean" })).toThrow(/did you mean "strategy"/);
    expect(() => sc.add("scale_standard", { columns: [0] })).toThrow(/is an index/);
    expect(() => sc.add("join", { other: "B" })).toThrow(/is a dataset/);
    expect(() => sc.remove(5)).toThrow(OptionError);
    expect(() => sc.move(0, -1)).toThrow(/cannot move up/);
  });

  it("the download section is checked", () => {
    const sc = new DataScript();
    expect(() => (sc.output = { mode: "train_test", percentages: [70, 20] })).toThrow(SplitError);
    expect(() => (sc.output = { mode: "split" as never })).toThrow(OptionError);
    expect(() => (sc.output = { mode: "train_val_test", seed: "x" })).toThrow(/digits/);
    sc.output = { mode: "train_val_test" };
    expect(sc.output.percentages).toEqual([70, 15, 15]);
  });

  it("validate: No-Code's per-step checks, columns the data lacks, the split", async () => {
    const d = await Dataset.fromText(csv(30), { name: "a.csv" });
    expect(new DataScript().add("scale_standard", { columns: ["x1"] }).validate(d).ok).toBe(true);
    const bad = new DataScript().add("scale_standard", { columns: ["city"] }).add("log", { columns: ["nope"] });
    const v = bad.validate(d);
    expect(v.ok).toBe(false);
    expect(v.steps[0]!.errors.length).toBeGreaterThan(0);
    expect(v.unmatched_columns).toEqual(["nope"]);
    await expect(bad.run(d)).rejects.toBeInstanceOf(ScriptValidationError);
    await expect(bad.run(d)).rejects.toThrow(/no column “nope”/);
    const strat = new DataScript();
    strat.output = { mode: "train_test", stratify_by: "zzz" };
    expect(strat.validate(d).output_errors[0]).toMatch(/not a column/);
  });
});

describe("runs equal No-Code's", () => {
  it("full mode: the next version of the input, with No-Code's output; a column an earlier step made can be named", async () => {
    const d = await Dataset.fromText(csv(40), { name: "a.csv" });
    const sc = new DataScript("s").add("impute_simple", { columns: ["x1"], strategy: "median", fit_on: "all" }).add("one_hot", { columns: ["city"], fit_on: "all" }).add("scale_standard", { columns: ["x1", "x2"], fit_on: "all" });
    const r = (await sc.run(d)) as Dataset;
    // A step may name a column an earlier step made (bound step by step, on what each step receives).
    const named = (await new DataScript().add("one_hot", { columns: ["city"], fit_on: "all" }).add("scale_standard", { columns: ["city_Paris"], fit_on: "all" }).run(d)) as Dataset;
    const cp = named.rows().map((x) => x.city_Paris as number);
    expect(Math.abs(cp.reduce((a, v) => a + v, 0))).toBeLessThan(1e-9);
    const { result } = await noCodeRun(d, sc);
    const out = stateOf(r).ds;
    expect(out.columns).toEqual(result.output.columns);
    expect(out.rowIds).toEqual(result.output.rowIds);
    const expected = await createDataset({ id: stateOf(d).ds.id, columns: result.output.columns, rowCount: result.output.rowIds.length, rowIds: result.output.rowIds, version: 2, parentFingerprint: d.fingerprint });
    expect([r.version, r.fingerprint, r.name, r.parent]).toEqual([2, expected.fingerprint, "a.csv", d]);
    expect(r.exploration_fit).toBe(true);
  });

  it("split modes with stratify and seed; fitted steps learn on the training part", async () => {
    const d = (await Dataset.fromText(csv(60), { name: "a.csv" })).setTarget("y");
    for (const mode of ["train_test", "train_val", "train_val_test"] as const) {
      const sc = new DataScript().add("scale_standard", { columns: ["x2"] });
      sc.output = { mode, stratify_by: null, seed: "3" };
      const r = (await sc.run(d)) as SplitDatasets;
      const { result, cfg } = await noCodeRun(d, sc);
      const p = result.partitions!;
      expect(Object.keys(r)).toEqual(p.names.map((n) => partitionLabel(n, cfg)));
      for (const nm of p.names) {
        const part = (r as unknown as Record<string, Dataset>)[partitionLabel(nm, cfg)]!;
        const ref = await subsetRows(result.output, p.rowIds[nm]!, `${stateOf(d).ds.id}-${partitionLabel(nm, cfg)}`);
        expect([part.fingerprint, part.name]).toEqual([ref.fingerprint, `a.csv — ${partitionLabel(nm, cfg)}`]);
      }
      expect(r.train.exploration_fit).toBe(false);
    }
  });

  it("several inputs: A, B in order (a join); the multi-input lineage is unknown", async () => {
    const a = await Dataset.fromText("k,x\n1,10\n2,20\n3,30\n", { name: "a.csv" });
    const b = await Dataset.fromText("k,y\n1,a\n2,b\n4,d\n", { name: "b.csv" });
    const sc = new DataScript("j");
    sc.add("scale_minmax", { columns: ["x"], inputs: ["A"], fit_on: "all" }).add("join", { inputs: ["A", "B"], how: "left", left_keys: ["k"], right_keys: ["k"] });
    const r = (await Data.run(sc, [a, b])) as Dataset;
    expect(r.columns.map((c) => c.name)).toEqual(["k", "x", "y"]);
    expect(r.rows().map((x) => x.y)).toEqual(["a", "b", null]);
    expect(stateOf(r).prep).toEqual({ kind: "unknown", reason: "it was made by a script that combines several datasets" });
    // The same sequence directly.
    const sa = stateOf(a), sb = stateOf(b);
    const file = sc.toObject();
    const bound = { ...parseScript(JSON.stringify(file)) };
    bound.steps = bound.steps.map((st, i) => rebindColumns({ ...bound, steps: [st] }, file.columnNames!, (i === 0 || i === 1 ? sa : sb).ds.columns.map((c) => ({ id: c.meta.id, name: c.meta.name }))).script.steps[0]!);
    const prepared = await prepareScriptRun(ex, { slots: [{ letter: "A", id: sa.ds.id, name: "a", needsFixing: false, dataset: sa.ds, roles: sa.roles }, { letter: "B", id: sb.ds.id, name: "b", needsFixing: false, dataset: sb.ds, roles: sb.roles }], pipeline: bound, others: {} });
    const direct = await runScriptPayload(ex, prepared.payload);
    expect(stateOf(r).ds.columns).toEqual(direct.output.columns);
    await expect(Data.run(sc, a)).rejects.toThrow(/uses 2 datasets/);
    await expect(Data.run(sc, [a])).rejects.toBeInstanceOf(ScriptInputError);
    const notJoined = new DataScript().add("scale_minmax", { columns: ["x"], inputs: ["A"] }).add("log", { columns: ["y"], inputs: ["B"] });
    await expect(Data.run(notJoined, [a, b])).rejects.toBeInstanceOf(ScriptInputError);
  });

  it("a one-input script on a list runs on each; output_file is a folder or a list", async () => {
    const f1 = writeFile(dir, "jan.csv", csv(20)), f2 = writeFile(dir, "feb.csv", csv(20, 5));
    const sc = new DataScript().add("scale_minmax", { columns: ["x2"], fit_on: "all" });
    fs.mkdirSync(path.join(dir, "out"));
    const r = (await Data.run(sc, [f1, f2], `${path.join(dir, "out")}${path.sep}`)) as Dataset[];
    expect(r.map((d) => d.name)).toEqual(["jan.csv", "feb.csv"]);
    expect(fs.readdirSync(path.join(dir, "out")).sort()).toEqual(["feb.csv", "jan.csv"]);
    expect(fs.readFileSync(path.join(dir, "out", "jan.csv"), "utf8")).toBe(datasetToCsv(stateOf(r[0]!).ds, DEFAULT_CSV_EXPORT));
    await expect(Data.run(sc, [f1, f2], path.join(dir, "one.csv"))).rejects.toThrow(/is a folder/);
    await expect(Data.run(sc, [f1, f2], [path.join(dir, "x.csv")])).rejects.toThrow(/2 datasets but 1/);
    const two = (await Data.run(sc, [f1, f2], [path.join(dir, "j2.csv"), path.join(dir, "f2.csv")])) as Dataset[];
    expect(two.length).toBe(2);
    expect(fs.existsSync(path.join(dir, "f2.csv"))).toBe(true);
  });

  it("output files: the exact path (full), <stem>_<part> (split), step outputs; all or none; never the input; the input is unchanged", async () => {
    const src = writeFile(dir, "in.csv", csv(40));
    const sha = sha256Hex(fs.readFileSync(src));
    const full = new DataScript().add("scale_minmax", { columns: ["x2"], fit_on: "all", download_after: true }).add("log", { columns: ["x2"], fit_on: "all" });
    const r = (await Data.run(full, src, path.join(dir, "res.csv"))) as Dataset & { step_outputs: Array<{ step_index: number; op_id: string; dataset: Dataset }> };
    expect(fs.readFileSync(path.join(dir, "res.csv"), "utf8")).toBe(datasetToCsv(stateOf(r).ds, DEFAULT_CSV_EXPORT));
    expect(r.step_outputs.map((s) => [s.step_index, s.op_id])).toEqual([[0, "scale_minmax"]]);
    expect(fs.existsSync(path.join(dir, "res_step1_scale_minmax.csv"))).toBe(true);
    expect(Object.keys(r)).not.toContain("step_outputs");
    const split = new DataScript().add("scale_standard", { columns: ["x2"], download_after: true });
    split.output = { mode: "train_val" };
    const s = (await Data.run(split, src, path.join(dir, "parts"))) as SplitDatasets;
    // Step numbers count the download section's split, as in No-Code's file names (the split is step 1 here).
    for (const f of ["parts_train.csv", "parts_validation.csv", "parts_step2_scale_standard_train.csv", "parts_step2_scale_standard_validation.csv"]) expect(fs.existsSync(path.join(dir, f)), f).toBe(true);
    expect(s.step_outputs!.length).toBe(1);
    const whole = new DataScript().add("scale_standard", { columns: ["x2"], download_after: true });
    whole.output = { mode: "train_val", intermediate: "full" };
    const w = (await Data.run(whole, src, path.join(dir, "whole"))) as SplitDatasets;
    expect(w.step_outputs![0]!.dataset).toBeInstanceOf(Dataset);
    expect(fs.existsSync(path.join(dir, "whole_step2_scale_standard.csv"))).toBe(true);
    await expect(Data.run(full, src, src)).rejects.toBeInstanceOf(OutputCollisionError);
    expect(sha256Hex(fs.readFileSync(src))).toBe(sha);
  });

  it("No-Code's exported script on the raw tutorial gives the bytes No-Code downloaded", async () => {
    const out = tmpDir("browser");
    await Data.run(path.join(fixtures, "script.json"), tutorial, path.join(out, "breast-cancer-dataset.csv"));
    for (const part of ["train", "validation"]) {
      expect(fs.readFileSync(path.join(out, `breast-cancer-dataset_${part}.csv`)), part).toEqual(fs.readFileSync(path.join(fixtures, `breast-cancer-dataset_${part}.csv`)));
    }
  });

  it("until_step and the row order", async () => {
    const d = await Dataset.fromText(csv(20), { name: "a.csv" });
    const sc = new DataScript().add("scale_minmax", { columns: ["x2"], fit_on: "all" }).add("lag", { columns: ["x2"] }).add("drop_columns", { columns: ["city"] });
    const up = (await sc.run(d, null, { until_step: 1 })) as Dataset;
    expect(up.columns.some((c) => c.name === "city")).toBe(true);
    const all = (await sc.run(d)) as Dataset;
    expect(all.columns.some((c) => c.name === "city")).toBe(false);
    await expect(sc.run(d, null, { confirm_row_order: false })).rejects.toThrow(/lag depends on the order of the rows/);
    await expect(sc.run(d, null, { until_step: 3 })).rejects.toBeInstanceOf(OptionError);
    await expect((Data.run as (...a: unknown[]) => Promise<unknown>)(sc, d, null, {})).rejects.toThrow(/three arguments/);
  });

  it("a dataset that needs fixing is refused", async () => {
    const nf = await Dataset.fromText("a,b\n1,2\n3,4,5\n", { ragged_policy: "reject" });
    await expect(new DataScript().add("scale_minmax", { columns: ["a"] }).run(nf)).rejects.toBeInstanceOf(DatasetNeedsFixingError);
  });
});

describe("preprocessing lineage", () => {
  it("chained runs carry No-Code's chain and key", async () => {
    const d = (await Dataset.fromText(csv(60), { name: "a.csv" })).setTarget("y");
    const first = new DataScript().add("impute_simple", { columns: ["x1"], strategy: "median" });
    first.output = { mode: "train_test" };
    const r1 = (await first.run(d)) as SplitDatasets;
    const { result: n1 } = await noCodeRun(d, first);
    const p1 = prepAfterRun(undefined, n1.fitted, { multiInput: false });
    expect(stateOf(r1.train).prep).toEqual(p1);
    const second = new DataScript().add("scale_standard", { columns: ["x2"], fit_on: "all" });
    const r2 = (await second.run(r1.train)) as Dataset;
    const { result: n2 } = await noCodeRun(r1.train, second);
    const p2 = prepAfterRun(p1, n2.fitted, { multiInput: false });
    expect(stateOf(r2).prep).toEqual(p2);
    expect(p2?.kind === "fitted" && p2.fitted.steps.map((s) => s.opId)).toEqual(["impute_simple", "scale_standard"]);
  });
});
