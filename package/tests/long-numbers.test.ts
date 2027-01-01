/**
 * Whole numbers of more than 15 digits: identifiers, times in nanoseconds. A decimal number would round them,
 * and two of them could become the same one. They keep their digits, or a message says why it isn't possible.
 */
import { afterAll, describe, expect, it } from "vitest";
import { DataScript, Dataset } from "../src/data/index";
import { LinearRegression, LogisticRegression } from "../src/models/index";
import { cast, concatRows, expression, filterRows, groupBy, join, scaleStandard, sortRows, splitTemporal } from "../src/preprocessing/index";
import { SpinoML } from "../src/runtime/spinoml";

afterAll(() => SpinoML.close());

/** Numbers that follow each other: rounded, they would all be 1234567890123456800. */
const id = (i: number) => String(1234567890123456789n + BigInt(i));
const values = (d: Dataset, column: string) => d.rows().map((r) => r[column]);
const users = () => Dataset.fromText(`user,n\n${id(0)},0\n${id(1)},1\n${id(2)},2\n`);

describe("whole numbers of more than 15 digits", () => {
  it("join the right rows; a short one still joins the same decimal number", async () => {
    const plans = await Dataset.fromText(`user,plan\n${id(2)},c\n${id(0)},a\n`);
    expect(values(await join(await users(), { other: plans, leftKeys: ["user"], rightKeys: ["user"] }), "plan")).toEqual(["a", null, "c"]);
    const [whole, decimal] = [await Dataset.fromText("x,n\n1,0\n2,1\n"), await Dataset.fromText("y,info\n2.0,two\n1.5,no\n")];
    expect(values(await join(whole, { other: decimal, leftKeys: ["x"], rightKeys: ["y"] }), "info")).toEqual([null, "two"]);
  });

  it("keep their digits in groupBy, sortRows and cast", async () => {
    const d = await Dataset.fromText(`shop,user\nA,${id(2)}\nA,${id(0)}\nB,${id(1)}\nA,${id(1)}\n`);
    expect((await groupBy(d, { keys: ["shop"], columns: ["user"], aggregations: ["min", "max", "mode", "nunique"] })).rows()).toEqual([
      { shop: "A", user_min: id(0), user_max: id(2), user_mode: id(0), user_nunique: 3 },
      { shop: "B", user_min: id(1), user_max: id(1), user_mode: id(1), user_nunique: 1 },
    ]);
    expect(values(await sortRows(d, { columns: ["user"] }), "user")).toEqual([id(0), id(1), id(1), id(2)]);
    const text = await Dataset.fromText(`user,n\n${id(0)},0\nsomeone,1\n${id(1)},2\n`);
    expect(values(await cast(text, { columns: ["user"], to: "Integer", failuresToMissing: true }), "user")).toEqual([id(0), null, id(1)]);
  });

  it("are found by a formula when they are between quotes", async () => {
    const d = await users();
    expect(values(await filterRows(d, { formula: `[user] == "${id(1)}"` }), "n")).toEqual([1]);
    expect(values(await filterRows(d, { formula: `[user] != "${id(1)}"` }), "n")).toEqual([0, 2]);
    expect(values(await filterRows(d, { formula: "ismissing([user]) == 0" }), "n")).toEqual([0, 1, 2]);
  });

  it("are never rounded without a message", async () => {
    const d = await users();
    for (const formula of [`[user] == ${id(1)}`, "[user] > 5", "[user] / 1000"]) await expect(filterRows(d, { formula }), formula).rejects.toThrow(/\[user\] holds whole numbers of more than 15 digits.*between quotes/);
    await expect(scaleStandard(d, { columns: ["user"] })).rejects.toThrow(/"user" holds whole numbers of more than 15 digits/);
    await expect(concatRows(d, { others: [await Dataset.fromText("user,n\n1.5,3\n")] })).rejects.toThrow(/"user" holds whole numbers of more than 15 digits/);
    // Asked for, the rounding is done.
    const rounded = await cast(d, { columns: ["user"], to: "Float" });
    expect(values(await expression(rounded, { formula: "[user] / 1e18", name: "x" }), "x")[0]).toBeCloseTo(1.2345678901234568, 12);
  });

  it("as times, put the most recent rows in the test part", async () => {
    const d = await Dataset.fromText(`stamp,x,y\n${Array.from({ length: 40 }, (_, i) => 39 - i).map((i) => `${id(i)},${i / 2},${i}`).join("\n")}\n`);
    const latest = Array.from({ length: 10 }, (_, i) => 30 + i);
    const sorted = (y: readonly unknown[]) => y.map(Number).sort((a, b) => a - b);
    expect(sorted(values((await splitTemporal(d, { timeColumn: "stamp", test: 0.25 })).test!, "y"))).toEqual(latest);
    for (const protocol of [{ kind: "temporal", test: 0.25, timeColumn: "stamp" }, { kind: "time_series_cv", nFolds: 3, timeColumn: "stamp" }] as const) {
      const { splits } = await new LinearRegression().train("y", d, { protocol, features: { include: ["x"] } });
      expect(sorted([...splits.at(-1)!.evals.at(-1)!.yTrue!]), protocol.kind).toEqual(latest);
    }
  });

  it("are recognised by predict, in rows as in a file", async () => {
    const data = await Dataset.fromText(`user,x,y\n${Array.from({ length: 30 }, (_, i) => `${id(i % 3)},${i},${[10, 20, 60][i % 3]! + i}`).join("\n")}\n`);
    const file = await Dataset.fromText(`user,x\n${id(0)},1\n${id(1)},1\n${id(2)},1\n`);
    for (const script of [new DataScript().add("one_hot", { columns: ["user"] }), new DataScript().add("target_encode", { columns: ["user"] })]) {
      const { model } = await new LinearRegression().train("y", data, { script, protocol: { kind: "none" } });
      const expected = [...(await model.predict(file)).predictions];
      expect(new Set(expected).size).toBe(3);
      expect([...(await model.predict([0, 1, 2].map((i) => ({ user: id(i), x: 1 })))).predictions]).toEqual(expected);
      expect([...(await model.predict([0, 1, 2].map((i) => ({ user: BigInt(id(i)), x: 1 })))).predictions]).toEqual(expected);
    }
  });

  it("stay whole in the names of classes and in the profile", async () => {
    const d = await Dataset.fromText(`plan,x\n${Array.from({ length: 30 }, (_, i) => `${id(i % 3)},${(i % 3) * 10 + i / 30}`).join("\n")}\n`);
    const { model } = await new LogisticRegression().train("plan", d, { task: "classification", protocol: { kind: "none" } });
    const o = await model.predict([{ x: 0 }, { x: 10 }, { x: 20 }]);
    expect(o.predictions).toEqual([id(0), id(1), id(2)]);
    expect(values(await o.toDataset(), "predicted_plan")).toEqual([id(0), id(1), id(2)]);
    const p = d.profile.summary.find((s) => s.column === "plan")!;
    expect([p.uniqueCount, p.mode, p.modeCount]).toEqual([3, id(0), 10]);
  });
});
