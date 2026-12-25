/**
 * Loading (SDK Implementation, Step 5 A): Dataset.load reads a file exactly as the No-Code Import
 * page does, with its effective defaults; fromText, loadMany, tutorial; the handle's fields; roles;
 * rows; the "Needs fixing" handle and its guards.
 */
import { afterAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { defaultDraftSettings, DEFAULT_NUMERIC_CHOICES } from "../../../src/app-core/import";
import { FACTORY_IMPORT_SETTINGS } from "../../../src/preprocessing/import/settings";
import { Dataset, checkCell, describeDataset, formatDataset } from "../src/data/index";
import { mapLoadOptions } from "../src/data/load-options";
import { ColumnNotFoundError, DatasetNeedsFixingError, EncodingError, FileError, OptionError, RowSelectionError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { edgeDir, noCode, tmpDir, tutorialFile, writeFile } from "./data-helpers";

afterAll(() => SpinoML.close());

describe("the No-Code default of each import option", () => {
  it("is the Import page's draft default (not FACTORY_IMPORT_SETTINGS where they differ)", () => {
    const m = mapLoadOptions(undefined);
    expect(m.draft).toEqual(defaultDraftSettings());
    expect(m.numeric).toEqual(DEFAULT_NUMERIC_CHOICES);
    expect(m.overrides).toEqual({});
    // Recorded differences between the engine's factory settings and what the page uses:
    expect(FACTORY_IMPORT_SETTINGS.encoding).toBe("utf-8");
    expect(m.draft.encoding).toEqual({ mode: "auto", value: null }); // the page detects the encoding
    expect(m.draft.raggedPolicy).toBe("pad_missing"); // rows of unequal length padded with missing values
    for (const k of ["separator", "header", "decimal", "thousands"] as const) expect(m.draft[k], k).toEqual({ mode: "auto", value: null });
    expect([m.draft.quoteChar, m.draft.escapeChar, m.draft.skipRows, m.draft.skipFooterRows, m.draft.commentPrefix, m.draft.trim, m.draft.dateFormat]).toEqual([
      FACTORY_IMPORT_SETTINGS.quoteChar, FACTORY_IMPORT_SETTINGS.escapeChar, 0, 0, "", true, FACTORY_IMPORT_SETTINGS.dateFormat,
    ]);
    expect(m.draft.missingTokens).toEqual(FACTORY_IMPORT_SETTINGS.missingTokens);
  });
});

describe("Dataset.load", () => {
  it("gives the dataset No-Code's Import page gives (same fingerprint)", async () => {
    const d = await Dataset.load(tutorialFile);
    const { out } = await noCode(new Uint8Array(fs.readFileSync(tutorialFile)), "breast-cancer-dataset.csv");
    expect(out.final?.ok).toBe(true);
    expect(d.fingerprint).toBe(out.final!.ok ? out.final!.dataset.fingerprint : "");
    expect([d.name, d.file_name, d.version, d.n_rows, d.n_cols, d.path]).toEqual(["breast-cancer-dataset.csv", "breast-cancer-dataset.csv", 1, 569, 32, tutorialFile]);
    expect(d.columns[0]).toEqual({ name: "id", type: "Integer", role: "id", missing: 0 });
    expect(d.columns[1]).toEqual({ name: "diagnosis", type: "Categorical", role: "feature", missing: 0 });
    expect(Object.keys(d.scan!)).toEqual(["detections", "inferences", "warnings", "resolved_settings"]);
    const rs = d.scan!.resolved_settings as Record<string, unknown>;
    expect([rs.encoding, rs.separator, rs.header, rs.quote_char, rs.skip_rows]).toEqual(["utf-8", ",", "present", '"', 0]);
    expect((d.scan!.inferences as Array<Record<string, unknown>>)[0]).toMatchObject({ column_name: "id", stored_type: "Integer", identifier_like: true });
    expect(d.needs_fixing).toBeNull();
    expect(JSON.parse(JSON.stringify(d))).toMatchObject({ name: "breast-cancer-dataset.csv", n_rows: 569 });
  });

  it("tutorial(), fromText() and loadMany()", async () => {
    const t = await Dataset.tutorial();
    const f = await Dataset.load(tutorialFile);
    expect([t.name, t.file_name, t.path, t.fingerprint]).toEqual(["breast-cancer-dataset.csv", "breast-cancer-dataset.csv", null, f.fingerprint]);
    const text = "a,b\n1,x\n2,y\n";
    const x = await Dataset.fromText(text, { name: "small.csv" });
    const { out } = await noCode(new TextEncoder().encode(text), "small.csv");
    expect(x.fingerprint).toBe(out.final!.ok ? out.final!.dataset.fingerprint : "");
    expect([x.name, x.file_name, x.path]).toEqual(["small.csv", null, null]);
    expect((await Dataset.fromText(text)).name).toBe("dataset.csv");
    await expect(Dataset.fromText(text, { nme: "x" } as never)).rejects.toThrow(/did you mean "name"/);
    const many = await Dataset.loadMany([path.join(edgeDir, "04-crlf.csv"), path.join(edgeDir, "05-quoted.csv")], { trim: true });
    expect(many.map((d) => d.name)).toEqual(["04-crlf.csv", "05-quoted.csv"]);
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
    expect((await Dataset.load(tutorialFile, { id_column: "radius_mean" })).roles.radius_mean).toBe("id");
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
    expect(big.rows([0])[0]!.n).toBe(9007199254740993n);
  });
});

describe("a dataset that needs fixing", () => {
  it("loads with its reasons; only fixData, cells, describe and printing accept it", async () => {
    const file = path.join(edgeDir, "02b-ragged-long.csv");
    const d = await Dataset.load(file);
    const { out } = await noCode(new Uint8Array(fs.readFileSync(file)), "02b-ragged-long.csv");
    expect(d.needs_fixing).toEqual({ stage: "commit", reasons: out.base.ok ? [] : out.base.errors });
    for (const use of [() => d.profile, () => d.rows(), () => d.setTarget("a"), () => d.setRoles({}), () => d.duplicate(), () => d.correlations()]) expect(use).toThrow(DatasetNeedsFixingError);
    await expect(d.toCsv(path.join(tmpDir("nf"), "x.csv"))).rejects.toBeInstanceOf(DatasetNeedsFixingError);
    expect(await describeDataset(d)).toEqual({ rows: 4, cols: 4 });
    expect(await checkCell(3, 1, d)).toBe("9");
    expect(formatDataset(d, { width: 80 })).toMatch(/needs fixing: the fields as written/);
  });

  it("an empty or a header-only file needs fixing, as in No-Code", async () => {
    const dir = tmpDir("empty");
    const empty = await Dataset.load(writeFile(dir, "e.csv", ""));
    expect(empty.needs_fixing?.reasons[0]).toMatch(/empty/);
    const header = await Dataset.load(writeFile(dir, "h.csv", "a,b,c\n"));
    expect(header.needs_fixing?.reasons[0]).toMatch(/no data rows/);
    expect(await describeDataset(header)).toEqual({ rows: 0, cols: 3 });
  });

  it("an invalid option is refused before reading", async () => {
    await expect(Dataset.load(tutorialFile, { skip_rows: -1 })).rejects.toBeInstanceOf(OptionError);
  });
});

// Step 0 (Tests Completeness Scan), S1: loaded_at is when the data was read, in ISO 8601.
describe("loaded_at (S1)", () => {
  it("an ISO 8601 time between before and after the read", async () => {
    const before = Date.now();
    const d = await Dataset.fromText("a,b\n1,2\n", { name: "t.csv" });
    const after = Date.now();
    expect(d.loaded_at).toMatch(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$/);
    const t = Date.parse(d.loaded_at);
    expect(t).toBeGreaterThanOrEqual(before - 1000);
    expect(t).toBeLessThanOrEqual(after + 1000);
  });
});
