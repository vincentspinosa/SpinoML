/**
 * Dates with a time: read to the millisecond from a file, a text or a Date object; compared, grouped and
 * shown as times everywhere; and the same results whatever the time zone of the computer.
 */
import { afterAll, afterEach, describe, expect, it, vi } from "vitest";
import { Chart } from "../src/charts/index";
import { DataScript, Dataset, fixData } from "../src/data/index";
import { LinearRegression, LogisticRegression } from "../src/models/index";
import { cast, dateDifference, diff, dropDuplicates, expression, fillForward, filterRows, groupBy, groupStats, imputeGroup, lag, rolling, sortRows, textConcat } from "../src/preprocessing/index";
import { SpinoML } from "../src/runtime/spinoml";

afterAll(() => SpinoML.close());
afterEach(() => void vi.unstubAllEnvs());

const csv = (column: readonly string[]) => `t,n\n${column.map((t, i) => `${t},${i}`).join("\n")}\n`;
const values = (d: Dataset, column: string) => d.rows().map((r) => r[column]);

describe("the decimals of a second", () => {
  const times = ["2024-03-01T01:00:00.900Z", "2024-03-01T01:00:00.100Z", "2024-03-01T01:00:00Z", "2024-03-01T01:00:00.900Z"];

  it("are read with any number of digits, with or without an offset, before and after 1970", async () => {
    for (const day of ["2024-03-01", "1965-03-01"]) for (const offset of ["", "Z", "+02:00", "-05:30"]) {
      const seconds = ["00", "00.5", "00.25", "00.007", "59.999"];
      const d = await Dataset.fromText(csv(seconds.map((s) => `${day} 01:00:${s}${offset}`)));
      expect(d.columns[0]!.type).toBe("Datetime");
      expect(values(d, "t")).toEqual(["00", "00.500", "00.250", "00.007", "59.999"].map((s) => `${day}T01:00:${s}${offset}`));
      expect(d.warnings).toEqual([]);
    }
  });

  it("stay in the CSV, and two times of the same second are two different times", async () => {
    const d = await Dataset.fromText(csv(times));
    expect(values(await Dataset.fromText(d.toCsvText()), "t")).toEqual(times);
    expect(values(await sortRows(d, { columns: ["t"] }), "n")).toEqual([2, 1, 0, 3]);
    expect(values(await dropDuplicates(d, { columns: ["t"] }), "n")).toEqual([0, 1, 2]);
    expect(values(await groupBy(d, { keys: ["t"], columns: ["n"], aggregations: ["count"] }), "n_count")).toEqual([2, 1, 1]);
    expect(values(await dateDifference(d, { columns: ["t"], reference: "2024-03-01T01:00:00Z", unit: "seconds" }), "t_minus_ref_seconds")).toEqual([0.9, 0.1, 0, 0.9]);
  });

  it("of a Date object are kept too, in the training data and in predict", async () => {
    expect(values(await Dataset.fromRows(times.map((t, n) => ({ t: new Date(t), n }))), "t")).toEqual(times);
    const at = (ms: number) => new Date(Date.UTC(2024, 2, 1, 1, 0, 0, ms));
    const script = new DataScript().add("date_difference", { columns: ["t"], reference: "2024-03-01T01:00:00Z", unit: "seconds" }).add("drop_columns", { columns: ["t"] });
    const data = await Dataset.fromRows(Array.from({ length: 20 }, (_, i) => ({ t: at(i * 50), y: i })));
    const { model } = await new LinearRegression().train("y", data, { script, protocol: { kind: "none" } });
    const { predictions } = await model.predict([{ t: at(325) }, { t: at(325).toISOString() }]);
    for (const p of predictions) expect(p).toBeCloseTo(6.5, 9);
  });

  it("after the third one are left out, with a warning", async () => {
    const d = await Dataset.fromText(csv(["2024-03-01 01:00:00.123456", "2024-03-01 01:00:00.5"]));
    expect(values(d, "t")).toEqual(["2024-03-01T01:00:00.123", "2024-03-01T01:00:00.500"]);
    expect(d.warnings).toEqual([expect.stringMatching(/Column "t".*more than three decimals/)]);
    expect((await Dataset.fromText(csv(["2024-03-01 01:00:00.123000"]))).warnings).toEqual([]);
  });
});

describe("the time zone of the computer", () => {
  it("doesn't change the reference of dateDifference", async () => {
    const d = await Dataset.fromText(csv(["2024-03-01T10:00:00", "2024-07-01T23:30:00"]));
    for (const zone of ["UTC", "Europe/Paris", "America/New_York"]) {
      vi.stubEnv("TZ", zone);
      for (const reference of ["2024-03-01", "2024-03-01T00:00:00", "2024-03-01 00:00:00", "2024-03-01T00:00", "2024-03-01T00:00:00Z", "2024-03-01T02:00:00+02:00"])
        expect(values(await dateDifference(d, { columns: ["t"], reference, unit: "hours" }), "t_minus_ref_hours"), `${zone}, ${reference}`).toEqual([10, 2951.5]);
    }
    expect(new Date(2024, 0, 1).getTimezoneOffset(), "the time zone was really changed").toBe(300);
    await expect(dateDifference(d, { columns: ["t"], reference: "yesterday", unit: "hours" })).rejects.toThrow(/is not a date/);
  });
});

describe("a column of dates with a time", () => {
  /** The same rows with groups written as letters, or as times. */
  const TIMES: Record<string, string> = { a: "2024-03-01T01:00:00+02:00", b: "2024-03-01T02:00:00+02:00", c: "2024-03-02T01:00:00+02:00" };
  const GROUPS = [..."bcabcaabab"];
  const asTime = (letter: string) => TIMES[letter]!;
  const table = (group: (letter: string) => string) => Dataset.fromText(`g,k,v,w\n${GROUPS.map((l, i) => `${group(l)},${i % 2 ? "x" : "y"},${i * i},${i % 3 ? i : ""}`).join("\n")}\n`);

  it("makes the same groups as a column of texts", async () => {
    const [letters, times] = [await table((l) => l), await table(asTime)];
    const others = (d: Dataset) => d.rows().map(({ g: _g, ...rest }) => rest);
    const operations: Record<string, (d: Dataset) => Promise<Dataset>> = {
      lag: (d) => lag(d, { columns: ["v"], periods: 1, groupBy: "g" }),
      diff: (d) => diff(d, { columns: ["v"], periods: 1, groupBy: "g" }),
      rolling: (d) => rolling(d, { columns: ["v"], window: 2, groupBy: "g" }),
      fillForward: (d) => fillForward(d, { columns: ["w"], groupBy: "g" }),
      groupStats: (d) => groupStats(d, { columns: ["v"], groupBy: "g", stat: "mean" }),
      imputeGroup: (d) => imputeGroup(d, { columns: ["w"], groupBy: "g", strategy: "mean" }),
      groupBy: (d) => groupBy(d, { keys: ["g"], columns: ["v"], aggregations: ["sum", "count"] }),
      dropDuplicates: (d) => dropDuplicates(d, { columns: ["g"] }),
    };
    for (const [name, run] of Object.entries(operations)) expect(others(await run(times)), name).toEqual(others(await run(letters)));
  });

  it("is counted in groupBy, which finds its most frequent value", async () => {
    const d = await groupBy(await table(asTime), { keys: ["k"], columns: ["g"], aggregations: ["nunique", "mode"] });
    expect(d.rows()).toEqual([{ k: "y", g_nunique: 3, g_mode: TIMES.a }, { k: "x", g_nunique: 3, g_mode: TIMES.b }]);
  });

  it("is compared as a time in a formula, however the time is written", async () => {
    const d = await table(asTime);
    const found = async (formula: string) => values(await expression(d, { formula, name: "found" }), "found").map(Number);
    const isA = GROUPS.map((l) => (l === "a" ? 1 : 0));
    for (const text of ["2024-03-01T01:00:00+02:00", "2024-02-29T23:00:00Z", "2024-03-01 01:00:00", "2024-03-01T01:00:00.000"]) expect(await found(`[g] == "${text}"`), text).toEqual(isA);
    expect(await found('[g] != "2024-03-01T01:00:00+02:00"')).toEqual(isA.map((x) => 1 - x));
    expect((await filterRows(d, { formula: '[g] == "2024-03-01T01:00:00+02:00"' })).nRows).toBe(4);
    await expect(found('[g] == "2024-03-01"')).rejects.toThrow(/\[g\] holds dates with a time.*"2024-12-31T18:30:00"/);
  });

  it("is shown as in the file: in the texts made from it, the charts and the names of classes", async () => {
    const d = await table(asTime);
    const shown = GROUPS.map(asTime);
    expect(values(await cast(d, { columns: ["g"], to: "Text" }), "g")).toEqual(shown);
    expect(values(await textConcat(d, { columns: ["k", "g"], separator: " ", name: "both" }), "both")).toEqual(shown.map((t, i) => `${i % 2 ? "x" : "y"} ${t}`));
    const bars = await Chart.create("categorical_bars", { dataset: d }, { columns: ["g"] });
    expect([...(bars.data as { categories: string[] }).categories].sort()).toEqual(Object.values(TIMES));
    const boxes = await Chart.create("box_grouped", { dataset: d }, { columns: ["v"], groupBy: "g" });
    expect((boxes.data as { groups: string[] }).groups).toEqual(Object.values(TIMES));
    const { model } = await new LogisticRegression().train("g", d, { task: "classification", features: { include: ["v"] }, protocol: { kind: "none" } });
    expect(model.labels).toEqual(Object.values(TIMES));
  });

  it("has one point for each of its values in a partial dependence chart", async () => {
    const hours = [0, 1, 2];
    const d = await Dataset.fromText(`t,y\n${Array.from({ length: 24 }, (_, i) => `2024-03-01T0${i % 3}:00:00Z,${(i % 3) * 10}`).join("\n")}\n`);
    const script = new DataScript().add("date_parts", { columns: ["t"], parts: ["hour"], dropOriginal: true });
    const result = await new LinearRegression().train("y", d, { script, protocol: { kind: "none" } });
    const { grid, average } = (await Chart.create("pdp_ice", { result, dataset: d }, { columns: ["t"] })).data as { grid: string[]; average: number[] };
    expect(grid).toEqual(hours.map((h) => `2024-03-01T0${h}:00:00Z`));
    hours.forEach((h) => expect(average[h]).toBeCloseTo(h * 10, 9));
  });

  it("keeps its offset when fixData repairs a prepared dataset", async () => {
    const times = ["2024-03-01T01:00:00+02:00", "2024-03-01T03:00:00+02:00"];
    for (const t of [times, times.map((x) => x.slice(0, 19))]) {
      const prepared = await sortRows(await Dataset.fromText(`t,price\n${t[0]},"1,5"\n${t[1]},2.5\n`), { columns: ["t"] });
      expect((await fixData(prepared)).dataset.rows()).toEqual([{ t: t[0], price: 1.5 }, { t: t[1], price: 2.5 }]);
    }
  });
});
