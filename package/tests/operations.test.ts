/**
 * Direct operation functions: every one of the 54 is called
 * once and gives what the engine's own run of that one step gives; fitted operations learn from all
 * rows (exploration); combining operations take the other dataset; splits return their parts; the
 * import tree.
 */
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { runScriptPayload } from "../../tests/helpers/script-run";
import { prepareScriptRun, partitionLabel } from "../../src/workflow/script-run";
import type { EngineExports } from "../../src/engine/types";
import { extraSlot, validateMulti } from "../../src/pipeline/multi";
import { schemaOf } from "../../src/pipeline/schema";
import { getOperation, listOperations } from "../../src/pipeline/registry";
import { makeStep, newScript } from "../../src/pipeline/serialize";
import "../../src/pipeline/ops";
import { Dataset, type SplitDatasets } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import * as pre from "../src/preprocessing/index";
import { OPERATION_FUNCTIONS, PREPROCESSING_CATEGORIES } from "../src/internal/names.generated";
import { OptionError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { repoRoot, unitTestEngine } from "./helpers";

let ex: EngineExports;
let data: Dataset;
let other: Dataset;
beforeAll(async () => {
  ex = (await unitTestEngine()).ex;
  const rows = ["id,num,int,cat,txt,flag,day,label"];
  for (let i = 0; i < 40; i++) {
    const num = i % 7 === 3 ? "" : (Math.sin(i) * 10 + 20).toFixed(3);
    rows.push([`R${100 + i}`, num, String((i * 7) % 11), ["red", "green", "blue"][i % 3], `item ${i} a,b`.replace(",", ";"), i % 2 ? "true" : "false", `2024-0${(i % 9) + 1}-1${i % 9}`, i % 3 ? "yes" : "no"].join(","));
  }
  data = (await Dataset.fromText(`${rows.join("\n")}\n`, { name: "ops.csv" })).setTarget("label");
  other = await Dataset.fromText(`${rows.join("\n")}\n`, { name: "other.csv" });
});
afterAll(() => SpinoML.close());

/** Columns for an operation: as many as its requirement asks (at least one), of an accepted type. */
function columnsFor(opId: string): string[] {
  const req = getOperation(opId).columns;
  if (!req) return [];
  const s = stateOf(data);
  const ok = s.ds.columns.filter((c) => s.roles[c.meta.id] !== "target" && s.roles[c.meta.id] !== "id" && (!req.types || req.types.includes(c.meta.storedType)));
  return ok.slice(0, Math.max(1, req.min)).map((c) => c.meta.name);
}

/** The engine's run of the same one step (the core's sequence: prepareScriptRun → runPipeline). */
async function direct(opId: string, cols: string[]) {
  const a = stateOf(data), b = stateOf(other);
  const op = getOperation(opId);
  const slot = extraSlot(opId);
  const ids = cols.map((n) => a.ds.columns.find((c) => c.meta.name === n)!.meta.id);
  const step = { ...makeStep(opId, ids, {}, { fitOn: op.kind === "fitted" ? "all" : "train" }), ...(slot ? { inputs: ["A", "B"] } : {}) };
  const p = { ...newScript("x"), steps: [step] };
  const slots = [{ letter: "A", id: a.ds.id, name: "a", needsFixing: false, dataset: a.ds, roles: a.roles }, ...(slot ? [{ letter: "B", id: b.ds.id, name: "b", needsFixing: false, dataset: b.ds, roles: b.roles }] : [])];
  // The package checks the script before it runs it, so the reference does too.
  const v = validateMulti(p, Object.fromEntries(slots.map((x) => [x.letter, { schema: schemaOf(x.dataset), roles: x.roles }])));
  const errs = [...v.inputErrors, ...v.steps.flatMap((st) => st.errors)];
  if (errs.length) throw new Error(errs.join("; "));
  const prepared = await prepareScriptRun(slot ? ex : null, { slots, pipeline: p, others: {} });
  return runScriptPayload(ex, prepared.payload);
}

describe("each of the 54 operations, called once with its defaults, equals the engine's run of that step", () => {
  const ops = listOperations();
  const outcome: Record<string, "ran" | "refused"> = {};
  it("there are 54", () => {
    expect(ops.length).toBe(54);
  });
  for (const op of ops) {
    it(op.id, async () => {
      const cols = columnsFor(op.id);
      const slot = extraSlot(op.id);
      const fn = (pre as unknown as Record<string, (d: Dataset, o?: object) => Promise<Dataset | SplitDatasets>>)[OPERATION_FUNCTIONS[op.id]!]!;
      const opts = { ...(cols.length ? { columns: cols } : {}), ...(slot ? { [slot.param]: slot.many ? [other] : other } : {}) };
      const ref = await direct(op.id, cols).catch((e: unknown) => e as Error);
      const got = await fn(data, opts).catch((e: unknown) => e as Error);
      if (ref instanceof Error) {
        // The step cannot run with its defaults here: the package refuses it too.
        expect(got, `${op.id}: the engine refused (${ref.message}) but the package ran`).toBeInstanceOf(Error);
        outcome[op.id] = "refused";
        return;
      }
      expect(got, `${op.id}: ${(got as Error).message}`).not.toBeInstanceOf(Error);
      outcome[op.id] = "ran";
      if (op.kind === "split" || ref.partitions) {
        const parts = got as SplitDatasets;
        for (const nm of ref.partitions!.names) {
          const part = (parts as unknown as Record<string, Dataset>)[partitionLabel(nm, null)]!;
          // A part keeps the file's row order (the core's subsetRows); the split gives the set of rows.
          expect([...stateOf(part).ds.rowIds].sort(), `${op.id} ${nm}`).toEqual([...ref.partitions!.rowIds[nm]!].sort());
        }
        return;
      }
      const ds = stateOf(got as Dataset).ds;
      expect(ds.columns, op.id).toEqual(ref.output.columns);
      expect(ds.rowIds, op.id).toEqual(ref.output.rowIds);
      expect((got as Dataset).explorationFit, op.id).toBe(!!ref.record.explorationFit);
      if (op.kind === "fitted") expect((got as Dataset).explorationFit, op.id).toBe(true);
    });
  }
  it("most run with their defaults (the others need a parameter, as in the core)", () => {
    const ran = Object.values(outcome).filter((x) => x === "ran").length;
    console.log(`operations: ${ran} ran with defaults, ${54 - ran} need a parameter: ${Object.keys(outcome).filter((k) => outcome[k] === "refused").join(", ")}`);
    expect(ran).toBeGreaterThanOrEqual(40);
  });
});

describe("direct operations", () => {
  it("documented calls: parameters by name, columns by name or index, the namespaces", async () => {
    let ds = await pre.missing.imputeSimple(data, { columns: ["num"], strategy: "median" });
    expect(ds.columns.find((c) => c.name === "num")!.missing).toBe(0);
    ds = await pre.scaleStandard(ds, { columns: [1, "int"] });
    ds = await pre.oneHot(ds, { columns: ["cat"] });
    expect(ds.columns.map((c) => c.name)).toEqual(expect.arrayContaining(["cat_red", "cat_green", "cat_blue"]));
    expect(ds.version).toBe(stateOf(data).ds.version + 3);
    expect(ds.lineage.length).toBe(4);
    const prep = stateOf(ds).prep;
    expect(prep?.kind === "fitted" && prep.fitted.steps.map((s) => s.opId)).toEqual(["impute_simple", "scale_standard", "one_hot"]);
    const e = await pre.expression(data, { name: "double", formula: "[num] * 2" });
    expect(e.columns.some((c) => c.name === "double")).toBe(true);
  });

  it("a formula compares a column with a text as a value of its type, and refuses a text that can't be one", async () => {
    const d = await Dataset.fromText("paid,day,price,n,city\nyes,2024-03-01,1.50,42,Paris\nno,2024-03-02,2.25,7,Lyon\n");
    const is = async (formula: string) => (await pre.expression(d, { formula, name: "is" })).rows().map((r) => Number(r.is));
    for (const formula of ['[paid] == "yes"', '[paid] == "true"', '[paid] != "no"', '[day] == "2024-03-01"', '[price] == "1.50"', '"1.5" == [price]', '[n] == "42"', '[n] == "42.0"', '[city] == "Paris"', '[city] != "Lyon"'])
      expect(await is(formula), formula).toEqual([1, 0]);
    expect(await is('[city] == "Rome"')).toEqual([0, 0]); // a text column can have any text
    for (const [formula, like] of [['[paid] == "maybe"', /"true" or "false"/], ['[day] == "01/03/2024"', /"2024-12-31"/], ['[price] == "cheap"', /1\.5, without quotes/]] as const)
      await expect(is(formula), formula).rejects.toThrow(like);
  });

  it("checks its options", async () => {
    await expect(pre.scaleStandard(data, { columns: ["nope"] })).rejects.toThrow(/no column “nope”/);
    await expect(pre.scaleStandard(data, { fitOn: "train" as never })).rejects.toThrow(/learns from all its rows/);
    await expect(pre.log(data, { fitOn: "all" } as never)).rejects.toBeInstanceOf(OptionError);
  });

  it("combining operations take the other dataset; splits return their parts", async () => {
    const a = await Dataset.fromText("k,x\n1,10\n2,20\n", { name: "a.csv" });
    const b = await Dataset.fromText("k,y\n1,p\n2,q\n", { name: "b.csv" });
    const j = await pre.join(a, { other: b, how: "inner", leftKeys: ["k"], rightKeys: ["k"] });
    expect(j.rows()).toEqual([{ k: 1, x: 10, y: "p" }, { k: 2, x: 20, y: "q" }]);
    await expect(pre.join(a, { leftKeys: ["k"] } as never)).rejects.toThrow(/"other" is a Dataset/);
    const s = await pre.split.splitTrainValTest(data, { validation: 0.2, test: 0.2 });
    expect(Object.keys(s)).toEqual(["train", "validation", "test"]);
    expect(s.train.nRows + s.validation!.nRows + s.test!.nRows).toBe(data.nRows);
  });
});

describe("import tree", () => {
  it("spinoml/preprocessing/<category>: the 14 subpaths, built, with their category's functions", async () => {
    for (const c of PREPROCESSING_CATEGORIES.filter((x) => x.subpath)) {
      const m = (await import(pathToFileURL(path.join(repoRoot, "package/dist/preprocessing", `${c.id.replace(/_([a-z])/g, (_m, x: string) => x.toUpperCase())}.js`)).href)) as Record<string, unknown>;
      expect(Object.keys(m).filter((k) => typeof m[k] === "function").sort(), c.id).toEqual(c.ops.map((o) => OPERATION_FUNCTIONS[o]).sort());
    }
  });
});
