/**
 * Profile: the computations of the core, called directly, give the same figures; the files are the bytes of
 * the core's; the profile follows the dataset's version.
 */
import { afterAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { computeMissingBars } from "../../src/charts/compute";
import { computeProfileTable } from "../../src/profiling/table";
import { profileDataset } from "../../src/profiling/profile";
import { computeCorrelationMatrix } from "../../src/profiling/correlation";
import { classBalanceProfile, coMissingness } from "../../src/profiling/extended";
import { profileCsv, profileDocument } from "../../src/workflow/profile";
import { Dataset, fixData, saveProfile } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import { OptionError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { edgeDir, tmpDir, writeFile } from "./data-helpers";
import { unitTestEngine } from "./helpers";

afterAll(() => SpinoML.close());

async function cases(): Promise<Dataset[]> {
  return [(await Dataset.tutorial()).setTarget("diagnosis"), await Dataset.load(path.join(edgeDir, "16-na.csv")), await Dataset.load(path.join(edgeDir, "15-booleans.csv"))];
}

describe("dataset.profile = the computations of the core", () => {
  it("summary, frequencies, target balance, correlations, missing values, co-missingness", async () => {
    const { ex } = await unitTestEngine();
    for (const d of await cases()) {
      const ds = stateOf(d).ds;
      const p = d.profile;
      const { numeric, categorical } = profileDataset(ex, ds);
      const table = computeProfileTable(ex, ds);
      expect(p.summary.map((r) => r.column)).toEqual([...numeric.map((x) => x.columnName), ...categorical.map((x) => x.columnName)]);
      numeric.forEach((x, i) => {
        const r = p.summary[i]!;
        expect([r.count, r.missing, r.mean, r.stdSample, r.min, r.q1, r.median, r.q3, r.max, r.skewness, r.kurtosis, r.uniqueCount, r.mode, r.modeCount, r.cv, r.zeroCount, r.zeroFraction]).toEqual([
          x.count, x.missingCount, x.mean, x.sampleStd, x.min, x.q1, x.q2, x.q3, x.max, x.skewness, x.kurtosis, x.uniqueCount, x.mode, x.modeCount, x.cv, x.zeroCount, x.zeroFraction,
        ]);
        expect(r.mostFrequent).toBeNull();
      });
      categorical.forEach((x, i) => {
        const r = p.summary[numeric.length + i]!;
        expect([r.count, r.missing, r.mostFrequent, r.uniqueCount, r.mode, r.mean, r.median]).toEqual([x.count, x.missingCount, table.categoricalRows[i]!.topLevels, x.uniqueCount, x.mode, null, null]);
      });
      expect(p.frequencies.map((f) => [f.column, f.levels])).toEqual(categorical.map((x) => [x.columnName, [...x.levels].sort((a, b) => b.count - a.count)]));
      const bars = computeMissingBars(ds);
      expect(p.missingValues).toBe(bars.missingCounts.reduce((a, b) => a + b, 0));
      expect(Object.values(p.missingByColumn)).toEqual(bars.missingCounts);
      const m = computeCorrelationMatrix(ex, ds, { method: "pearson" });
      expect(p.correlations.columns).toEqual(m.columnNames);
      for (const c of m.cells) expect([p.correlations.matrix[c.i]![c.j], p.correlations.pValues[c.i]![c.j], p.correlations.pairwiseCounts[c.i]![c.j]]).toEqual([c.value, c.pValue, c.pairwiseCount]);
      expect(p.coMissingness.missingCount).toEqual(coMissingness(ex, ds).missingCount);
    }
  });

  it("mostFrequent holds the 8 most frequent categories, wherever they are in the file", async () => {
    const rare = Array.from({ length: 9 }, (_, i) => `rare${i}`);
    const d = await Dataset.fromText(`city,n\n${[...rare, "Lyon", "Lyon", "Paris", "Paris", "Paris", "Paris", "Paris"].map((c, i) => `${c},${i}`).join("\n")}\n`);
    const row = d.profile.summary.find((r) => r.column === "city")!;
    expect(row.mostFrequent).toBe(["Paris:5(31.3%)", "Lyon:2(12.5%)", ...rare.slice(0, 6).map((c) => `${c}:1(6.3%)`)].join("; "));
    expect([row.mode, row.modeCount, row.uniqueCount]).toEqual(["Paris", 5, 11]);
    // Equal ones: the first in the order of the texts, as in pandas, whatever the order of the rows.
    const equal = (await Dataset.fromText("city,n\nRome,1\nLyon,2\nRome,3\nLyon,4\n")).profile.summary.find((r) => r.column === "city")!;
    expect([equal.mode, equal.mostFrequent]).toEqual(["Lyon", "Lyon:2(50.0%); Rome:2(50.0%)"]);
  });

  it("the target's class balance only for a Categorical, Boolean or Integer target", async () => {
    const { ex } = await unitTestEngine();
    const t = (await Dataset.tutorial()).setTarget("diagnosis");
    const col = stateOf(t).ds.columns.find((c) => c.meta.name === "diagnosis")!;
    expect(t.profile.targetFrequencies).toMatchObject({ columnName: "diagnosis", majorityShare: classBalanceProfile(ex, col).majorityShare });
    expect(t.setTarget("radius_mean").profile.targetFrequencies).toBeNull();
    expect(t.setTarget(null).profile.targetFrequencies).toBeNull();
  });

  it("missing values on a file with known missing cells", async () => {
    const dir = tmpDir("miss");
    const d = await Dataset.load(writeFile(dir, "m.csv", "a,b,c\n1,,1.5\n,2,\nNA,3,2.5\n4,4,3.5\n"));
    expect(d.profile.missingValues).toBe(4);
    expect(d.profile.missingByColumn).toEqual({ a: 2, b: 1, c: 1 });
  });

  it("other correlation methods", async () => {
    const { ex } = await unitTestEngine();
    const d = await Dataset.tutorial();
    const k = d.correlations("spearman");
    const m = computeCorrelationMatrix(ex, stateOf(d).ds, { method: "spearman" });
    expect(k.matrix[0]![1]).toBe(m.cells.find((c) => c.i === 0 && c.j === 1)!.value);
    expect(() => d.correlations("cosine" as never)).toThrow(OptionError);
  });
});

describe("saveProfile", () => {
  it("writes the profile as CSV and as spinoml-profile JSON", async () => {
    const { ex } = await unitTestEngine();
    const dir = tmpDir("profile");
    const d = (await Dataset.tutorial()).setTarget("diagnosis");
    const ds = stateOf(d).ds;
    const table = computeProfileTable(ex, ds);
    await saveProfile(d, path.join(dir, "p.csv"));
    expect(fs.readFileSync(path.join(dir, "p.csv"), "utf8")).toBe(profileCsv(table));
    await saveProfile(d, path.join(dir, "p.json"));
    const col = ds.columns.find((c) => c.meta.name === "diagnosis")!;
    expect(fs.readFileSync(path.join(dir, "p.json"), "utf8")).toBe(JSON.stringify(profileDocument(d.name, ds, table, classBalanceProfile(ex, col), coMissingness(ex, ds)), null, 2));
    expect(JSON.parse(fs.readFileSync(path.join(dir, "p.json"), "utf8")).format).toBe("spinoml-profile");
    await expect(saveProfile(d, path.join(dir, "p.txt"))).rejects.toBeInstanceOf(OptionError);
  });
});

describe("freshness", () => {
  it("a new version has its own profile; a changed file makes the handle stale", async () => {
    const dir = tmpDir("fresh");
    const file = writeFile(dir, "f.csv", "a,b\n1,2\n3,4\n");
    const d = await Dataset.load(file);
    const before = d.profile;
    expect(d.profile).toBe(before);
    await fixData(d, null, { steps: [{ op: "editCell", row: 1, column: "a", value: "10" }] });
    expect(d.version).toBe(2);
    expect(d.profile).not.toBe(before);
    expect(d.profile.summary[0]!.max).toBe(10);
    expect(before.summary[0]!.max).toBe(3);
    expect(await d.isStale()).toBe(false);
    fs.writeFileSync(file, "a,b\n5,6\n7,8\n");
    expect(await d.isStale()).toBe(true);
    const r = await d.reload();
    expect(r.rows([0])[0]).toEqual({ a: 5, b: 6 });
  });
});
