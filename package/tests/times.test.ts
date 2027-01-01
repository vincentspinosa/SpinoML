/**
 * Dates with a time: read to the millisecond from a file, a text or a Date object, and the same
 * results whatever the time zone of the computer.
 */
import { afterAll, afterEach, describe, expect, it, vi } from "vitest";
import { DataScript, Dataset } from "../src/data/index";
import { LinearRegression } from "../src/models/index";
import { dateDifference, dropDuplicates, groupBy, sortRows } from "../src/preprocessing/index";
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
