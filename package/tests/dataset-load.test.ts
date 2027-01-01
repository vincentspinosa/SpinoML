/**
 * Loading: Dataset.load reads a file exactly as the core does, with its effective defaults; fromText, loadMany, tutorial; the handle's fields; roles;
 * rows; the "Needs fixing" handle and its guards.
 */
import { afterAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { defaultReadingOptions } from "../../src/workflow/import";
import { FACTORY_IMPORT_SETTINGS } from "../../src/preprocessing/import/settings";
import { Dataset, describeDataset, formatDataset } from "../src/data/index";
import { mapLoadOptions } from "../src/data/load-options";
import { ColumnNotFoundError, DatasetNeedsFixingError, EncodingError, FileError, OptionError, RowSelectionError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { edgeDir, viaCore, tmpDir, tutorialFile, writeFile } from "./data-helpers";

afterAll(() => SpinoML.close());

describe("the core's default of each import option", () => {
  it("is the core's own default (not FACTORY_IMPORT_SETTINGS where they differ)", () => {
    const m = mapLoadOptions(undefined);
    expect(m).toEqual({ ...defaultReadingOptions(), roles: null, target: null, idColumn: null });
    expect(m.numeric.global).toEqual({ underflow: false, excess: true });
    expect(m.overrides).toEqual({});
    // Recorded differences between the engine's factory settings and what a file is read with:
    expect(FACTORY_IMPORT_SETTINGS.encoding).toBe("utf-8");
    expect(m.raggedPolicy).toBe("pad_missing"); // rows of unequal length padded with missing values
    // What is detected:
    for (const k of ["encoding", "separator", "header", "decimal", "thousands"] as const) expect(m.settings[k], k).toBe("auto");
    expect([m.settings.quoteChar, m.settings.escapeChar, m.settings.skipRows, m.settings.skipFooterRows, m.settings.commentPrefix, m.settings.trim, m.settings.dateFormat]).toEqual([
      FACTORY_IMPORT_SETTINGS.quoteChar, FACTORY_IMPORT_SETTINGS.escapeChar, 0, 0, null, true, FACTORY_IMPORT_SETTINGS.dateFormat,
    ]);
    expect(m.settings.missingTokens).toEqual(FACTORY_IMPORT_SETTINGS.missingTokens);
  });
});

describe("Dataset.load", () => {
  it("gives the dataset the core gives (same fingerprint)", async () => {
    const d = await Dataset.load(tutorialFile);
    const { out } = await viaCore(new Uint8Array(fs.readFileSync(tutorialFile)), "breast-cancer-dataset.csv");
    expect(out.final?.ok).toBe(true);
    expect(d.fingerprint).toBe(out.final!.ok ? out.final!.dataset.fingerprint : "");
    expect([d.name, d.fileName, d.version, d.nRows, d.nCols, d.path]).toEqual(["breast-cancer-dataset.csv", "breast-cancer-dataset.csv", 1, 569, 32, tutorialFile]);
    expect(d.columns[0]).toEqual({ name: "id", type: "Integer", role: "id", missing: 0 });
    expect(d.columns[1]).toEqual({ name: "diagnosis", type: "Categorical", role: "feature", missing: 0 });
    expect(Object.keys(d.scan!)).toEqual(["detections", "inferences", "warnings", "resolvedSettings"]);
    const rs = d.scan!.resolvedSettings as Record<string, unknown>;
    expect([rs.encoding, rs.separator, rs.header, rs.quoteChar, rs.skipRows]).toEqual(["utf-8", ",", "present", '"', 0]);
    expect((d.scan!.inferences as Array<Record<string, unknown>>)[0]).toMatchObject({ columnName: "id", storedType: "Integer", identifierLike: true });
    expect(d.needsFixing).toBeNull();
    expect(JSON.parse(JSON.stringify(d))).toMatchObject({ name: "breast-cancer-dataset.csv", nRows: 569 });
  });

  it("tutorial(), fromText() and loadMany()", async () => {
    const t = await Dataset.tutorial();
    const f = await Dataset.load(tutorialFile);
    expect([t.name, t.fileName, t.path, t.fingerprint]).toEqual(["breast-cancer-dataset.csv", "breast-cancer-dataset.csv", null, f.fingerprint]);
    const text = "a,b\n1,x\n2,y\n";
    const x = await Dataset.fromText(text, { name: "small.csv" });
    const { out } = await viaCore(new TextEncoder().encode(text), "small.csv");
    expect(x.fingerprint).toBe(out.final!.ok ? out.final!.dataset.fingerprint : "");
    expect([x.name, x.fileName, x.path]).toEqual(["small.csv", null, null]);
    expect((await Dataset.fromText(text)).name).toBe("dataset.csv");
    await expect(Dataset.fromText(text, { nme: "x" } as never)).rejects.toThrow(/did you mean "name"/);
    const many = await Dataset.loadMany([path.join(edgeDir, "04-crlf.csv"), path.join(edgeDir, "05-quoted.csv")], { trim: true });
    expect(many.map((d) => d.name)).toEqual(["04-crlf.csv", "05-quoted.csv"]);
  });

  it("reads the accents of a file of more than 1 MB, wherever its first megabyte ends", async () => {
    const dir = tmpDir("accents");
    const line = "Hélène,1\n"; // 11 bytes: with 11 names of column, each one letter longer, the megabyte ends at every place of the line
    for (let letters = 1; letters <= 11; letters++) {
      const name = "n".repeat(letters);
      const d = await Dataset.load(writeFile(dir, "accents.csv", `${name},x\n${line.repeat(96_000)}`));
      expect([d.nRows, d.rows([0, 95_999]).map((r) => r[name])], name).toEqual([96_000, ["Hélène", "Hélène"]]);
    }
  });

  it("refuses what cannot be read", async () => {
    await expect(Dataset.load(path.join(edgeDir, "no-such.csv"))).rejects.toBeInstanceOf(FileError);
    await expect(Dataset.load(path.join(edgeDir, "03e-latin1.csv"), { encoding: "utf-8" })).rejects.toBeInstanceOf(EncodingError);
    await expect(Dataset.load(tutorialFile, { separater: "," } as never)).rejects.toThrow(/unknown option "separater" \(did you mean "separator"/);
  });
});

describe("roles, target, duplicate", () => {
  it("setTarget and setRoles return new handles; the original keeps its roles", async () => {
    const d = await Dataset.tutorial();
    const t = d.setTarget("diagnosis");
    expect([d.target, t.target, t.fingerprint === d.fingerprint]).toEqual([null, "diagnosis", true]);
    expect(t.setTarget(2).target).toBe("radius_mean");
    expect(t.setTarget(null).target).toBeNull();
    expect(() => d.setTarget("diagnosys")).toThrow(/did you mean "diagnosis"/);
    expect(() => d.setTarget("nope")).toThrow(ColumnNotFoundError);
    const r = d.setRoles({ radius_mean: "exclude", diagnosis: "target", texture_mean: "group" });
    expect([r.roles.radius_mean, r.roles.diagnosis, r.roles.texture_mean, r.target]).toEqual(["exclude", "target", "group", "diagnosis"]);
    expect(() => d.setRoles({ radius_mean: "label" as never })).toThrow(/is not a role/);
    expect(() => d.setRoles({ radius_mean: "group", texture_mean: "group" })).toThrow(/only one column can be "group"/);
    expect((await Dataset.load(tutorialFile, { target: "diagnosis", roles: { radius_mean: "exclude" } })).roles.radius_mean).toBe("exclude");
    expect((await Dataset.load(tutorialFile, { idColumn: "radius_mean" })).roles.radius_mean).toBe("id");
    await expect(Dataset.load(tutorialFile, { target: "nope" })).rejects.toBeInstanceOf(ColumnNotFoundError);
    const c = d.duplicate("copy.csv");
    expect([c.name, c.fingerprint]).toEqual(["copy.csv", d.fingerprint]);
  });
});

describe("rows(selection)", () => {
  it("plain values; null for missing; Python slice semantics; invalid selections refused", async () => {
    const d = await Dataset.fromText("i,f,c,b\n1,1.5,x,true\n2,,y,false\n3,3.25,,true\n4,4,z,false\n");
    expect(d.rows([0])).toEqual([{ i: 1, f: 1.5, c: "x", b: true }]);
    expect(d.rows([1])[0]).toEqual({ i: 2, f: null, c: "y", b: false });
    expect(d.rows([-1, 0, 0]).map((r) => r.i)).toEqual([4, 1, 1]);
    expect(d.rows({ start: 1, stop: 3 }).map((r) => r.i)).toEqual([2, 3]);
    expect(d.rows({ step: -1 }).map((r) => r.i)).toEqual([4, 3, 2, 1]);
    expect(d.rows({ start: -2 }).map((r) => r.i)).toEqual([3, 4]);
    expect(d.rows({ start: 10, stop: -10, step: -2 }).map((r) => r.i)).toEqual([4, 2]);
    expect(d.rows().length).toBe(4);
    expect(() => d.rows([])).toThrow(RowSelectionError);
    expect(() => d.rows([4])).toThrow(/outside the dataset/);
    expect(() => d.rows({ step: 0 })).toThrow(/cannot be 0/);
    expect(() => d.rows({ start: 3, stop: 1 })).toThrow(/Empty selection/);
    expect(() => d.rows({ begin: 1 } as never)).toThrow(/Unknown row selection key/);
    const big = await Dataset.fromText("n\n9007199254740993\n1\n");
    expect(big.rows([0])[0]!.n).toBe("9007199254740993");
  });
});

describe("a dataset that needs fixing", () => {
  it("loads with its reasons; only fixData, describe and printing accept it", async () => {
    const file = path.join(edgeDir, "02b-ragged-long.csv");
    const d = await Dataset.load(file);
    const { out } = await viaCore(new Uint8Array(fs.readFileSync(file)), "02b-ragged-long.csv");
    expect(d.needsFixing).toEqual({ stage: "commit", reasons: out.base.ok ? [] : out.base.errors });
    for (const use of [() => d.profile, () => d.rows(), () => d.setTarget("a"), () => d.setRoles({}), () => d.duplicate(), () => d.correlations()]) expect(use).toThrow(DatasetNeedsFixingError);
    await expect(d.toCsv(path.join(tmpDir("nf"), "x.csv"))).rejects.toBeInstanceOf(DatasetNeedsFixingError);
    expect(await describeDataset(d)).toMatchObject({ rows: 4, cols: 4, needsFixing: [expect.any(String)] });
    expect(formatDataset(d, { width: 80 })).toMatch(/needs fixing: the fields as written/);
  });

  it("an empty or a header-only file needs fixing, as in the core", async () => {
    const dir = tmpDir("empty");
    const empty = await Dataset.load(writeFile(dir, "e.csv", ""));
    expect(empty.needsFixing?.reasons[0]).toMatch(/empty/);
    const header = await Dataset.load(writeFile(dir, "h.csv", "a,b,c\n"));
    expect(header.needsFixing?.reasons[0]).toMatch(/no data rows/);
    expect(await describeDataset(header)).toMatchObject({ rows: 0, cols: 3 });
  });

  it("an invalid option is refused before reading", async () => {
    await expect(Dataset.load(tutorialFile, { skipRows: -1 })).rejects.toBeInstanceOf(OptionError);
  });
});

// LoadedAt is when the data was read, in ISO 8601.
describe("loadedAt", () => {
  it("an ISO 8601 time between before and after the read", async () => {
    const before = Date.now();
    const d = await Dataset.fromText("a,b\n1,2\n", { name: "t.csv" });
    const after = Date.now();
    expect(d.loadedAt).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$/);
    const t = Date.parse(d.loadedAt);
    expect(t).toBeGreaterThanOrEqual(before - 1000);
    expect(t).toBeLessThanOrEqual(after + 1000);
  });
});
