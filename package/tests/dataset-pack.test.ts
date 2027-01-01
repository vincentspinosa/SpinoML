/** The trip of a dataset to a worker thread and back: exactly the same lists arrive. */
import { afterAll, describe, expect, it } from "vitest";
import { fingerprintDataset } from "../../src/dataset/canonical";
import type { CanonicalDataset, ColumnData } from "../../src/dataset/types";
import { packer, unpacker, type PackedDataset } from "../../src/workers/dataset-pack";
import { Dataset, DataScript } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import { LinearRegression } from "../src/models/index";
import { SpinoML } from "../src/runtime/spinoml";
import { memoryFiles } from "./memory-files";

afterAll(() => SpinoML.close());

/** As a message between two threads copies it. */
const travel = <T>(v: T): T => structuredClone(v);
const roundTrip = (ds: CanonicalDataset): CanonicalDataset => unpacker()(travel(packer()(ds)));
const withColumn = (values: unknown[], storedType: ColumnData["meta"]["storedType"], rowIds = values.map((_, i) => `r${i}`)): CanonicalDataset => ({
  id: "d", version: 3, fingerprint: "", parentFingerprint: "p", rowIds,
  columns: [{ meta: { id: "c", name: "c", storedType, identifierLike: false }, valid: values.map((_, i) => i !== 1), values: values as ColumnData["values"] }],
});

describe("the compact form of a dataset", () => {
  it("each file arrives with the same values and the same fingerprint", async () => {
    for (const [name, text] of Object.entries(memoryFiles())) {
      const { ds } = stateOf(await Dataset.fromText(text, { name }));
      const back = roundTrip(ds);
      expect(back, name).toEqual(ds);
      expect(await fingerprintDataset(back), name).toBe(ds.fingerprint);
    }
  });

  it.each([
    ["numbers, with both zeros and the infinities", [-0, 0, Infinity, -Infinity, 5e-324, 0.1 + 0.2, 2 ** 53 + 2], "Float"],
    ["whole numbers, up to the ends of 64 bits", [0n, 9007199254740993n, -9223372036854775808n, 9223372036854775807n, 5n, 5n], "Integer"],
    ["booleans", [true, false, false, true], "Boolean"],
    ["booleans that are all true", [true, true, true], "Boolean"],
    ["texts: empty, repeated, accents, emojis, half an emoji, a zero byte", ["", "a", "a", "é", "👩‍🔬", "\ud83d", "\u0000", "日本語"], "Text"],
    ["texts that look like the names of rows", ["r000000001", "r000000002", "r000000003"], "Text"],
    ["times", [{ epochMs: 0.5, offsetMinutes: null, naive: true }, { epochMs: -1, offsetMinutes: -330, naive: false }, { epochMs: 1e12, offsetMinutes: 0, naive: false }], "Datetime"],
    ["one row", [1.5], "Float"],
    ["no row", [], "Float"],
    ["a list of two types, which the compact form does not know", [1, "a", null, 2n], "Text"],
  ] as Array<[string, unknown[], ColumnData["meta"]["storedType"]]>)("%s", (_name, values, type) => {
    const ds = withColumn(values, type);
    const back = roundTrip(ds);
    expect(back).toEqual(ds);
    back.columns[0]!.values.forEach((v, i) => expect(Object.is(v, values[i]) || typeof v === "object").toBe(true));
  });

  it("names of rows: in order, in another order, after a filter, made by a step", () => {
    for (const rowIds of [["r000000001", "r000000002"], ["r000000002", "r000000001"], ["r000000002", "r000000004"], ["r000000001", "synthetic_1"]]) {
      expect(roundTrip(withColumn([1, 2], "Float", rowIds)).rowIds).toEqual(rowIds);
    }
    const joined = { ...withColumn([1, 2], "Float"), rowProvenance: ["a+b", "c+d"] };
    expect(roundTrip(joined)).toEqual(joined);
  });

  it("more different texts than the 65,536 that are followed", () => {
    const ds = withColumn(Array.from({ length: 70_000 }, (_, i) => `t${i % 66_000}`), "Text");
    expect(roundTrip(ds)).toEqual(ds);
  });

  it("numbers travel in 8 bytes, and a repeated text in 4", () => {
    const numbers = packer()(withColumn(Array.from({ length: 1000 }, (_, i) => i / 3), "Float"));
    expect(numbers.columns[0]!.values).toEqual({ numbers: expect.any(Float64Array) });
    const cities = packer()(withColumn(Array.from({ length: 1000 }, (_, i) => ["Paris", "Lyon"][i % 2]), "Categorical"));
    expect(cities.columns[0]!.values).toMatchObject({ texts: ["Paris", "Lyon"] });
  });

  it("a column that two datasets share travels once, and is shared on arrival", () => {
    const first = withColumn([1, 2, 3], "Float");
    const second = { ...first, id: "e", columns: [...first.columns, ...withColumn([4, 5, 6], "Float").columns] };
    const pack = packer();
    const unpack = unpacker();
    const [a, b] = travel([pack(first), pack(second)] as [PackedDataset, PackedDataset]).map(unpack) as [CanonicalDataset, CanonicalDataset];
    expect([a, b]).toEqual([first, second]);
    expect(b.columns[0]!.values).toBe(a.columns[0]!.values);
    expect(b.rowIds).toBe(a.rowIds);
  });

  it("a column that the receiver has does not travel", () => {
    const input = withColumn([1, 2, 3], "Float");
    const output = { ...input, version: 4, columns: [input.columns[0]!, ...withColumn([4, 5, 6], "Float").columns] };
    const sent = packer([input])(output);
    expect(sent.columns[0]!.values).toEqual({ known: 2 });
    const here = travel(input); // The receiver's own copy.
    const back = unpacker([here])(travel(sent));
    expect(back).toEqual(output);
    expect(back.columns[0]!.values).toBe(here.columns[0]!.values);
    expect(() => unpacker()(sent)).toThrow(/does not have/);
  });
});

describe("in the worker threads", () => {
  const file = memoryFiles()["mixed.csv"]!;

  it("a script: the columns that did not change stay the ones of the program, the others are right", async () => {
    const data = await Dataset.fromText(file);
    const out = await new DataScript().add("expression", { formula: "[price] * 2", name: "double" }).run(data) as Dataset;
    const [before, after] = [stateOf(data).ds, stateOf(out).ds];
    for (const c of before.columns) expect(after.columns.find((x) => x.meta.name === c.meta.name)!.values, c.meta.name).toBe(c.values);
    expect(after.columns.find((c) => c.meta.name === "double")!.values).toEqual((before.columns[0]!.values as number[]).map((v) => v * 2));
  });

  it("the fingerprint of each result is the one of its data: one or two inputs, rows removed, sorted or split, steps kept", async () => {
    const data = await Dataset.fromText(file, { name: "a.csv" });
    const other = await Dataset.fromText("city,people\nParis,2100000\nLyon,520000\n", { name: "b.csv" });
    const check = async (d: Dataset) => expect(await fingerprintDataset(stateOf(d).ds)).toBe(d.fingerprint);
    await check(await new DataScript().add("filter_rows", { formula: "[price] > 500" }).add("sort_rows", { columns: ["price"] }).run(data) as Dataset);
    await check(await new DataScript().add("join", { inputs: ["A", "B"], how: "left", leftKeys: ["city"], rightKeys: ["city"] }).run([data, other]) as Dataset);
    const kept = await new DataScript().add("impute_simple", { columns: ["gap"], strategy: "mean", keepOutput: true }).add("split_train_test", { test: 0.3 }).run(data) as unknown as Record<string, Dataset>;
    for (const part of ["train", "test"]) await check(kept[part]!);
    expect(kept.train!.nRows + kept.test!.nRows).toBe(3000);
    const steps = (kept as unknown as { stepOutputs: Array<{ dataset: Record<string, Dataset> }> }).stepOutputs;
    expect(steps).toHaveLength(1);
    for (const d of [steps[0]!.dataset.train!, steps[0]!.dataset.test!]) await check(d);
  });

  it("the program's data are not changed by a script or a training", async () => {
    const data = await Dataset.fromText(file);
    await new DataScript().add("impute_simple", { columns: ["gap"], strategy: "mean" }).run(data);
    await new LinearRegression().train("price", data, { features: { include: ["age", "user"] } });
    expect(await fingerprintDataset(stateOf(data).ds)).toBe(data.fingerprint);
  });
});
