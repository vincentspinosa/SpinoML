// @vitest-environment jsdom
/**
 * MVP plan 4.3 / 2.4: "Delete ID column" (index, pre-fill from Import's flag, name shown, pandas
 * parity), "Math operations" (a list applied in order, pandas parity), the script file 2.1.0
 * with its download block (migration from 2.0.0), and the run that does not save a duplicate.
 */
import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import "fake-indexeddb/auto";
import { resetSessionForTests } from "../../src/registry/store";
import { instantiateEngine } from "../../src/engine/load";
import type { EngineExports } from "../../src/engine/types";
import { createDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { generatePandasScript, makeStep, newScript, runPipeline, schemaOf, validatePipeline } from "../../src/pipeline";
import { parseMathOp } from "../../src/pipeline/ops/transform";
import { wasm } from "../../src/ui/store";
import { adoptWorkspace } from "../../src/ui/store/workspace";
import { addImportedDataset, createWorkspace } from "../../src/workspace/workspace";
import * as sb from "../../src/ui/pages/prepare/state";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const f = (id: string, v: number[]): ColumnData => ({ meta: { id, name: id, storedType: "Float", identifierLike: false }, values: v, valid: v.map(() => true) });
const ROWS = 12;
const X = Array.from({ length: ROWS }, (_, i) => (i - 4) * 1.7 + 0.3);
const Y = Array.from({ length: ROWS }, (_, i) => i % 3);
let ex: EngineExports;
let ds: CanonicalDataset;

beforeAll(async () => {
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error("engine");
  ex = s.exports;
  wasm.value = s;
  ds = await createDataset({
    id: "d",
    rowCount: ROWS,
    columns: [
      { meta: { id: "rowid", name: "rowid", storedType: "Integer", identifierLike: true }, values: Array.from({ length: ROWS }, (_, i) => BigInt(1000 + i)), valid: Array(ROWS).fill(true) },
      f("x", X),
      f("y", Y),
    ],
  });
});
beforeEach(async () => {
  await resetSessionForTests();
  adoptWorkspace(addImportedDataset(createWorkspace(), { name: "d.csv", dataset: ds }).workspace);
  sb.newEmptyScript();
  sb.setInput("d", 1);
});

const roles = { rowid: "id", x: "feature", y: "target" } as const;
const MATH = ["+ 8", "log", "* 3", "^ 2", "/ 4", "sqrt", "- 1.5", "abs", "log10", "+ 1", "log2"];

describe("Delete ID column and Math operations (engine)", () => {
  it("run, then the generated pandas code gives the same table", async () => {
    const p = newScript("m2");
    p.steps.push(makeStep("drop_column_by_index", [], { index: 1 }));
    p.steps.push(makeStep("math_ops", ["x"], { operations: MATH }));
    const res = await runPipeline(ex, ds, roles as never, p);
    expect(res.output.columns.map((c) => c.meta.name)).toEqual(["x", "y"]);
    const ours = res.output.columns[0]!;
    const code = generatePandasScript(res.record, "data.csv");
    const csv = ["rowid,x,y", ...X.map((x, i) => `${1000 + i},${x},${Y[i]}`)].join("\n");
    const tmp = fs.mkdtempSync(path.join(fs.realpathSync("/tmp"), "spino-"));
    fs.writeFileSync(path.join(tmp, "data.csv"), csv);
    const py = spawnSync("python3", ["-c", `${code}\nimport json\nprint(json.dumps({"cols": list(df.columns), "x": [None if v != v else v for v in df["x"].tolist()]}))`], { cwd: tmp, encoding: "utf8" });
    expect(py.stderr).toBe("");
    const out = JSON.parse(py.stdout) as { cols: string[]; x: Array<number | null> };
    expect(out.cols).toEqual(["x", "y"]);
    out.x.forEach((v, i) => {
      if (v === null) expect(ours.valid[i]).toBe(false);
      else expect(ours.values[i] as number).toBeCloseTo(v, 10);
    });
    // x + 8 ≤ 0 for no row here, so every row is a number; a negative argument would be missing.
    expect(ours.valid.every(Boolean)).toBe(true);
  });

  it("validation: the index must be inside the data and not the target; operations must be understood", () => {
    const schema = schemaOf(ds);
    const bad = newScript("v");
    bad.steps.push(makeStep("drop_column_by_index", [], { index: 9 }));
    expect(validatePipeline(bad, schema, roles as never).steps[0]!.errors.join(" ")).toMatch(/outside 1–3/);
    const tgt = newScript("t");
    tgt.steps.push(makeStep("drop_column_by_index", [], { index: 3 }));
    expect(validatePipeline(tgt, schema, roles as never).steps[0]!.errors.join(" ")).toMatch(/the target/);
    const ops = newScript("o");
    ops.steps.push(makeStep("math_ops", ["x"], { operations: ["* 2", "cube", "/ 0"] }));
    const errs = validatePipeline(ops, schema, roles as never).steps[0]!.errors.join(" ");
    expect(errs).toMatch(/Operation 2 \("cube"\) is not understood/);
    expect(errs).toMatch(/Operation 3 divides by zero/);
    expect(parseMathOp("-3")).toEqual({ op: "-", k: 3 });
    expect(parseMathOp(" LOG10 ")).toEqual({ op: "log10" });
  });
});

describe("Script Builder", () => {
  it("Delete ID column is pre-filled with the flagged column's index, counted at its position", () => {
    const id = sb.addStep("drop_column_by_index");
    expect(sb.script.value.steps.find((s) => s.id === id)!.params.index).toBe(1);
    // Once the flagged column is removed by an earlier step, nothing is flagged: the plain default (1) stays.
    sb.newEmptyScript();
    sb.setInput("d", 1);
    sb.addStep("drop_columns", { columns: ["rowid"] });
    expect(sb.flaggedIdIndex(1)).toBeNull();
    const id2 = sb.addStep("drop_column_by_index");
    expect(sb.script.value.steps.find((s) => s.id === id2)!.params.index).toBe(1);
  });

  it("the script file is 2.1.0 with its download block; 2.0.0 files read as full dataset", () => {
    sb.addStep("scale_standard", { columns: ["x"] });
    sb.outputConfig.value = { mode: "train_test", parts: [75, 25], stratify: true, stratifyColumn: "y", seed: "7" };
    const text = sb.scriptFileText();
    const file = JSON.parse(text);
    expect(file.schemaVersion).toBe("2.1.0");
    expect(file.output).toEqual({ mode: "train_test", percentages: [75, 25], stratifyBy: "y", seed: "7" });
    sb.outputConfig.value = { mode: "full", parts: [100], stratify: false, stratifyColumn: null, seed: "0" };
    sb.loadScriptText(text);
    expect(sb.outputConfig.value).toMatchObject({ mode: "train_test", parts: [75, 25], stratify: true, stratifyColumn: "y", seed: "7" });
    const old = { ...file, schemaVersion: "2.0.0" };
    delete old.output;
    sb.loadScriptText(JSON.stringify(old));
    expect(sb.outputConfig.value).toMatchObject({ mode: "full", parts: [100], stratify: false });
    const oldShape = { ...old, output: { mode: "train_val", parts: [70, 30], stratify: false, stratifyColumn: null, seed: "3" } };
    sb.loadScriptText(JSON.stringify(oldShape));
    expect(sb.outputConfig.value).toMatchObject({ mode: "train_val", parts: [70, 30], seed: "3" });
  });

  it("a run after an explicit save of the same script does not save a duplicate, and says so", async () => {
    sb.addStep("scale_standard", { columns: ["x"] });
    expect(await sb.saveScript()).not.toBeNull();
    await sb.runScript();
    expect(sb.runState.value!.status).toBe("done");
    expect(sb.runSaveSkipped.value).toBe(true);
    sb.addStep("drop_columns", { columns: ["y"] });
    await sb.runScript();
    expect(sb.runSaveSkipped.value).toBe(false);
  });
});
