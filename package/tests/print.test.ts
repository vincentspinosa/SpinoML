/**
 * Terminal printing: snapshots at a fixed width, and the option checks.
 */
import { afterAll, describe, expect, it } from "vitest";
import { Dataset, formatDataset, formatProfile, printDataset, printProfile } from "../src/data/index";
import { ColumnNotFoundError, OptionError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";

afterAll(() => SpinoML.close());

const small = () => Dataset.fromText("id,name,score,ok,when\n1,Ann,12.5,true,2024-01-15\n2,Bob,,false,2024-02-20\n3,\"Carla, the long-named one who never ends\",7.25,true,\n4,Dan,100,false,2024-04-01\n5,Eve,-3,true,2024-05-30\n", { name: "people.csv" });

describe("formatDataset", () => {
  it("defaults", async () => {
    expect(formatDataset(await small(), { width: 100 })).toMatchSnapshot();
  });
  it("start, step, negative start, row count", async () => {
    const d = await small();
    expect(formatDataset(d, { width: 100, start: 1, step: 2 })).toMatchSnapshot();
    expect(formatDataset(d, { width: 100, start: -2, rows: 1 })).toMatchSnapshot();
  });
  it("include, exclude, types off, missing marker, column width", async () => {
    const d = await small();
    expect(formatDataset(d, { width: 100, include: ["score", 1] })).toMatchSnapshot();
    expect(formatDataset(d, { width: 100, exclude: ["when"], showTypes: false, na: "NA", maxColWidth: 8 })).toMatchSnapshot();
  });
  it("a wide dataset wraps into column groups", async () => {
    const d = await Dataset.tutorial();
    const text = formatDataset(d, { width: 80, rows: 2, include: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9] });
    expect(text).toMatchSnapshot();
    for (const line of text.split("\n")) expect([...line].length).toBeLessThanOrEqual(80);
  });
  it("option errors", async () => {
    const d = await small();
    expect(() => formatDataset(d, { include: ["id"], exclude: ["ok"] })).toThrow(/not both/);
    expect(() => formatDataset(d, { include: ["nmae"] })).toThrow(ColumnNotFoundError);
    expect(() => formatDataset(d, { include: ["nmae"] })).toThrow(/did you mean "name"/);
    expect(() => formatDataset(d, { start: 5 })).toThrow(/outside the dataset/);
    expect(() => formatDataset(d, { start: -6 })).toThrow(OptionError);
    expect(() => formatDataset(d, { step: 0 })).toThrow(OptionError);
    expect(() => formatDataset(d, { lines: 3 } as never)).toThrow(/unknown option "lines"/);
  });
  it("printDataset writes the same text", async () => {
    const d = await small();
    let out = "";
    printDataset(d, { width: 100, output: { write: (t: string) => (out += t) } });
    expect(out).toBe(`${formatDataset(d, { width: 100 })}\n`);
  });
});

describe("formatProfile", () => {
  it("summary, most frequent values, missing values", async () => {
    const d = await small();
    const text = formatProfile(d, { width: 140 });
    expect(text).toMatchSnapshot();
    expect(text.split("\n")[2]).toMatch(/^Column\s+\| Count \| Missing \| Mean\s+\| Std \(sample\) \| Min\s+\| Q1\s+\| Median\s+\| Q3\s+\| Max\s+\| Skewness$/);
    expect(text).toContain("Most frequent values");
    expect(text).toContain("Missing values: 2");
    expect(formatProfile(d, { sections: ["missing"] })).toBe("people.csv: profile of version 1 (5 rows × 5 columns)\n\nMissing values: 2 (score: 1, when: 1)");
    expect(() => formatProfile(d, { sections: ["all" as never] })).toThrow(OptionError);
    let out = "";
    printProfile(d, { width: 140, output: { write: (t: string) => (out += t) } });
    expect(out).toBe(`${text}\n`);
  });
});
