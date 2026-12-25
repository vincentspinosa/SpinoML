/**
 * Profile (SDK Implementation, Step 5 C, O2): the No-Code Profile view's computations, called
 * directly, give the same figures; the downloads are the view's bytes; the profile follows the
 * dataset's version.
 */
import { afterAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { computeMissingBars, computeProfileTable } from "../../../src/charts/compute";
import { profileDataset } from "../../../src/profiling/profile";
import { computeCorrelationMatrix } from "../../../src/profiling/correlation";
import { classBalanceProfile, coMissingness } from "../../../src/profiling/extended";
import { profileCsv, profileDocument } from "../../../src/app-core/profile";
import { Dataset, saveProfile, setCell } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import { OptionError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { edgeDir, tmpDir, writeFile } from "./data-helpers";
import { unitTestEngine } from "./helpers";

afterAll(() => SpinoML.close());

async function cases(): Promise<Dataset[]> {
  return [(await Dataset.tutorial()).setTarget("diagnosis"), await Dataset.load(path.join(edgeDir, "16-na.csv")), await Dataset.load(path.join(edgeDir, "15-booleans.csv"))];
}

describe("dataset.profile = the Profile view's computations", () => {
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
        expect([r.count, r.missing, r.mean, r.std_sample, r.min, r.q1, r.median, r.q3, r.max, r.skewness, r.kurtosis, r.unique_count, r.mode, r.mode_count, r.cv, r.zero_count, r.zero_fraction]).toEqual([
          x.count, x.missingCount, x.mean, x.sampleStd, x.min, x.q1, x.q2, x.q3, x.max, x.skewness, x.kurtosis, x.uniqueCount, x.mode, x.modeCount, x.cv, x.zeroCount, x.zeroFraction,
        ]);
        expect(r.most_frequent).toBeNull();
      });
      categorical.forEach((x, i) => {
        const r = p.summary[numeric.length + i]!;
        expect([r.count, r.missing, r.most_frequent, r.unique_count, r.mode, r.mean, r.median]).toEqual([x.count, x.missingCount, table.categoricalRows[i]!.topLevels, x.uniqueCount, x.mode, null, null]);
      });
      expect(p.frequencies.map((f) => [f.column, f.levels])).toEqual(categorical.map((x) => [x.columnName, x.levels]));
      const bars = computeMissingBars(ds);
      expect(p.missing_values).toBe(bars.missingCounts.reduce((a, b) => a + b, 0));
      expect(Object.values(p.missing_by_column)).toEqual(bars.missingCounts);
      const m = computeCorrelationMatrix(ex, ds, { method: "pearson" });
      expect(p.correlations.columns).toEqual(m.columnNames);
      for (const c of m.cells) expect([p.correlations.matrix[c.i]![c.j], p.correlations.p_values[c.i]![c.j], p.correlations.pairwise_counts[c.i]![c.j]]).toEqual([c.value, c.pValue, c.pairwiseCount]);
      expect(p.co_missingness.missing_count).toEqual(coMissingness(ex, ds).missingCount);
    }
  });

  it("the target's class balance only for a Categorical, Boolean or Integer target", async () => {
    const { ex } = await unitTestEngine();
    const t = (await Dataset.tutorial()).setTarget("diagnosis");
    const col = stateOf(t).ds.columns.find((c) => c.meta.name === "diagnosis")!;
    expect(t.profile.target_frequencies).toMatchObject({ column_name: "diagnosis", majority_share: classBalanceProfile(ex, col).majorityShare });
    expect(t.setTarget("radius_mean").profile.target_frequencies).toBeNull();
    expect(t.setTarget(null).profile.target_frequencies).toBeNull();
  });

  it("missing values on a file with known missing cells", async () => {
    const dir = tmpDir("miss");
    const d = await Dataset.load(writeFile(dir, "m.csv", "a,b,c\n1,,1.5\n,2,\nNA,3,2.5\n4,4,3.5\n"));
    expect(d.profile.missing_values).toBe(4);
    expect(d.profile.missing_by_column).toEqual({ a: 2, b: 1, c: 1 });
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
  it("writes the Profile view's CSV and spinoml-profile JSON", async () => {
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
    await setCell(0, "a", "10", d);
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
