/**
 * fixData (SDK Implementation, Step 6, O3): the problems found become the No-Code Fix steps (all
 * but dropping empty rows and columns), options replace their values or turn them off, `steps`
 * replays a script exactly, and the result equals Fix Dataset's own steps and re-import.
 */
import { afterAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fixSourceOf, reimportFixed } from "../../../src/app-core/fix";
import { rawOf } from "../../../src/preprocessing/fix/raw-dataset";
import { proposeFixes, runFixSteps, tableToCsv, type FixStep, type RawTable } from "../../../src/preprocessing/fix/steps";
import { readArtifact } from "../../../src/registry/formats";
import { Dataset, checkCell, fixData } from "../src/data/index";
import { stateOf } from "../src/data/dataset";
import { FixFailedError, OptionError, OutputCollisionError, UnsupportedFormatError } from "../src/internal/errors";
import { sha256Hex } from "../src/runtime/fs";
import { SpinoML } from "../src/runtime/spinoml";
import { repoRoot } from "./helpers";
import { tmpDir, writeFile } from "./data-helpers";

afterAll(() => SpinoML.close());
const dir = tmpDir("fix");
const MESSY = "id,a,,a,when,flag,price,score,empty\n1,NA,x,1,2024-01-15,yes,\"1 234,5\",1.5,\n2,null,y,2,15/03/2024,no,\"2 000,25\",2.5,\n3,7,z,3,2024-04-01,True,\"300,75\",abc,\n,,,,,,,,\n4,8,w,4,03/04/2024,N,\"10,5\",4,\n5,9,v,5,2024-05-06,false,\"20,5\",5,\n6,10,u,6,2024-06-07,Y,\"30,5\",6,\n7,11\n";
/** Read as written (one short row: "Needs fixing"), as No-Code's Fix Dataset sees such a file. */
const messy = () => Dataset.fromText(MESSY, { name: "messy.csv", ragged_policy: "reject" });
const table = (d: Dataset): RawTable => {
  const s = stateOf(d);
  return s.needsFixing ? s.needsFixing.raw : rawOf(s.ds);
};

/** Fix Dataset's own path: the steps on the table, then the re-import. */
async function direct(d: Dataset, steps: FixStep[]) {
  const s = stateOf(d);
  const result = runFixSteps(table(d), steps, fixSourceOf(s.bytes ?? undefined));
  const imported = await reimportFixed(result, s.ds.id);
  if (!imported.ok) throw new Error(imported.errors.join(" "));
  return { result, ds: imported.commit.dataset };
}

describe("the problems found become steps", () => {
  it("default: every proposal except dropping empty rows and columns, in the proposals' order", async () => {
    const d = await messy();
    const proposals = proposeFixes(table(d));
    expect(proposals.map((p) => p.id)).toEqual(["ragged", "headers", "empty", "missing", "dates-when", "bool-flag", "number-price", "number-score"]);
    const r = await fixData(d, null, { into: "new" });
    expect(r.steps_applied).toEqual(proposals.filter((p) => p.id !== "empty").map((p) => p.step));
    expect(r.problems_found).toEqual(proposals.map((p) => ({ id: p.id, text: p.text })));
    const ref = await direct(d, r.steps_applied);
    expect(stateOf(r.dataset).ds.columns).toEqual(ref.ds.columns);
    expect(r.dataset.n_rows).toBe(ref.ds.rowIds.length);
    expect(r.dataset.columns.some((c) => c.name === "empty")).toBe(true);
    const withDrop = await fixData(d, null, { drop_empty: true, into: "new" });
    expect(withDrop.steps_applied).toEqual(proposals.map((p) => p.step));
    expect(withDrop.dataset.columns.some((c) => c.name === "empty")).toBe(false);
    expect(withDrop.notes.some((n) => /Empty row/.test(n.message))).toBe(true);
  });

  it("each fix can be turned off; several together", async () => {
    const d = await messy();
    const ops = async (o: object) => (await fixData(d, null, { ...o, into: "new" })).steps_applied.map((s) => s.op);
    const all = await ops({});
    expect(all).toEqual(["ragged", "renameHeaders", "unifyMissing", "unifyDates", "unifyBooleans", "normalizeNumbers", "toNumber"]);
    expect(await ops({ rename_headers: false })).not.toContain("renameHeaders");
    expect(await ops({ unify_missing: false })).not.toContain("unifyMissing");
    expect(await ops({ unify_dates: false })).not.toContain("unifyDates");
    expect(await ops({ unify_booleans: false })).not.toContain("unifyBooleans");
    expect(await ops({ numbers: false })).toEqual(["ragged", "renameHeaders", "unifyMissing", "unifyDates", "unifyBooleans"]);
    expect(await ops({ unify_dates: false, unify_booleans: false, numbers: false })).toEqual(["ragged", "renameHeaders", "unifyMissing"]);
    const ragged = await Dataset.fromText("a,b,c\n1,2,3\n4,5\n6,7,8,9\n", { name: "r.csv", ragged_policy: "reject" });
    expect((await fixData(ragged, null, { into: "new" })).steps_applied[0]).toEqual({ op: "ragged", mode: "join" });
    expect((await fixData(ragged, null, { ragged: "pad", into: "new" })).steps_applied[0]).toEqual({ op: "ragged", mode: "pad" });
    await expect(fixData(ragged, null, { ragged: false })).rejects.toBeInstanceOf(FixFailedError);
  });

  it("options replace the proposals' values", async () => {
    const d = await messy();
    const r = await fixData(d, null, { into: "new", unify_missing: ["NA"], unify_dates: { when: "DD/MM/YYYY" }, unify_booleans: { flag: { true_tokens: ["yes", "true", "y"], false_tokens: ["no", "false", "n"] } }, numbers: { price: { decimal: ",", thousands: " " } } });
    const by = (op: string) => r.steps_applied.find((s) => s.op === op) as Record<string, unknown>;
    expect(by("unifyMissing").tokens).toEqual(["NA"]);
    expect(by("unifyDates").format).toBe("DD/MM/YYYY");
    expect(by("unifyBooleans").trueTokens).toEqual(["yes", "true", "y"]);
    expect(r.steps_applied.find((s) => s.op === "normalizeNumbers")).toEqual({ op: "normalizeNumbers", column: "price", decimal: ",", thousands: " " });
    await expect(fixData(d, null, { unify_dates: { price: "YYYY-MM-DD" } })).rejects.toThrow(/no such problem was found/);
    await expect(fixData(d, null, { dropEmpty: true } as never)).rejects.toThrow(/did you mean "drop_empty"/);
    await expect(fixData(d, null, { steps: [], drop_empty: true })).rejects.toThrow(/cannot be combined/);
    for (const o of [{ ragged: "fill" }, { drop_empty: "yes" }, { unify_dates: { when: "D/M" } }, { numbers: { price: { decimal: ";" } } }, { redecode: "utf8" }, { into: "other" }, { date_decisions: { when: { x: "2024-01-01" } } }]) {
      await expect(fixData(d, null, o as never), JSON.stringify(o)).rejects.toBeInstanceOf(OptionError);
    }
  });

  it("the date format is the proposal's most frequent one; ambiguous dates without a decision become missing, with a note", async () => {
    const d = await Dataset.fromText("d,n\n15/03/2024,1\n20/04/2024,2\n21/05/2024,3\n03/04/2024,4\n", { name: "dates.csv" });
    const p = proposeFixes(table(d)).find((x) => x.id === "dates-d")!;
    const r = await fixData(d, null, { into: "new" });
    const step = r.steps_applied.find((s) => s.op === "unifyDates")!;
    expect(step).toEqual(p.step);
    // 03/04/2024 reads as DD/MM (main format) when it is the proposal's: decide a cell the format cannot read.
    const amb = await Dataset.fromText("d,n\n2024-01-15,1\n2024-02-16,2\n2024-03-17,3\n03/04/2024,4\n", { name: "amb.csv" });
    const a = await fixData(amb, null, { into: "new" });
    expect(a.notes).toEqual([expect.objectContaining({ column: "d", row: 3, value: "03/04/2024", message: expect.stringMatching(/choose one/) })]);
    expect(await checkCell(3, "d", a.dataset)).toBeNull();
    const decided = await fixData(amb, null, { into: "new", date_decisions: { d: { "3": "2024-04-03" } } });
    expect(await checkCell(3, "d", decided.dataset)).toBe("2024-04-03");
    expect(decided.notes).toEqual([]);
  });
});

describe("the 12 Fix steps, through `steps`, equal Fix Dataset's own run", () => {
  const cases: Array<[string, string, FixStep[]]> = [
    ["ragged", "a,b\n1,2\n3,4,5\n", [{ op: "ragged", mode: "join" }]],
    ["renameHeaders", "a,,a\n1,2,3\n", [{ op: "renameHeaders" }]],
    ["dropEmpty", "a,b,c\n1,,3\n,,\n4,,6\n", [{ op: "dropEmpty" }]],
    ["unifyMissing", "a,b\n1,NA\n2,?\n", [{ op: "unifyMissing", tokens: ["NA", "?"], column: null }]],
    ["normalizeNumbers", "p\n\"1 234,5\"\n\"2,5\"\n", [{ op: "normalizeNumbers", column: "p", decimal: ",", thousands: " " }]],
    ["toNumber", "p\n1.5\nabc\n3\n", [{ op: "toNumber", column: "p", decimal: ".", thousands: null }]],
    ["toDecimal", "p\n1\n2\n", [{ op: "toDecimal", column: "p" }]],
    ["toText", "p\n1\n2\n", [{ op: "toText", column: "p" }]],
    ["unifyDates", "d\n15/03/2024\n2024-04-01\n", [{ op: "unifyDates", column: "d", format: "DD/MM/YYYY", decisions: {} }]],
    ["unifyBooleans", "b\nyes\nNo\nTRUE\n", [{ op: "unifyBooleans", column: "b", trueTokens: ["yes", "true"], falseTokens: ["no", "false"] }]],
    ["redecode", "a,b\nGr\u00fcn,1\n", [{ op: "redecode", encoding: "utf-8" }]],
    ["editCell", "a,b\n1,2\n", [{ op: "editCell", row: 1, column: "b", value: "20" }]],
  ];
  for (const [op, text, steps] of cases) {
    it(op, async () => {
      const opts = op === "redecode" ? { encoding: "windows-1252" as const } : op === "ragged" ? { ragged_policy: "reject" as const } : {};
      const file = writeFile(dir, `${op}.csv`, text);
      const d = await Dataset.load(file, opts);
      const ref = await direct(d, steps);
      const r = await fixData(d, null, { steps, into: "new" });
      expect(stateOf(r.dataset).ds.columns).toEqual(ref.ds.columns);
      expect(stateOf(r.dataset).ds.rowIds).toEqual(ref.ds.rowIds);
      expect(r.notes.length).toBe(ref.result.notes.length);
      if (op === "redecode") expect(await checkCell(0, "a", r.dataset)).toBe("Grün");
    });
  }
});

describe("execution and output", () => {
  it("the same handle gets a new version (default); into: \"new\" leaves the input as it was; the profile follows", async () => {
    const d = await Dataset.fromText("a,b\n1,NA\n2,3\n", { name: "v.csv" });
    const before = d.profile;
    const fp = d.fingerprint;
    const r = await fixData(d);
    expect(r.dataset).toBe(d);
    expect([d.version, d.fingerprint !== fp, d.versions[1]!.made_by]).toEqual([2, true, r.fix_script.name]);
    expect(r.fix_script.name).toBe("Fix — v.csv 1");
    expect(d.profile).not.toBe(before);
    expect(d.profile.missing_by_column.b).toBe(1);
    const e = await Dataset.fromText("a,b\n1,NA\n2,3\n", { name: "v.csv" });
    const n = await fixData(e, null, { into: "new" });
    expect([n.dataset === e, e.version, n.dataset.version, n.dataset.parent === e]).toEqual([false, 1, 2, true]);
  });

  it("a dataset that needs fixing becomes version 1, imported", async () => {
    const d = await Dataset.fromText("a,b\n1,2\n3,4,5\n", { name: "nf.csv", ragged_policy: "reject" });
    expect(d.needs_fixing).not.toBeNull();
    await fixData(d);
    expect([d.needs_fixing, d.version, d.n_rows]).toEqual([null, 1, 2]);
  });

  it("output_file: the CSV No-Code imports again, written atomically; never the input; the input file is unchanged", async () => {
    const src = writeFile(dir, "in.csv", "a,b\n1,NA\n2,3\n");
    const sha = sha256Hex(fs.readFileSync(src));
    const r = await fixData(src, path.join(dir, "fixed"));
    expect(r.output_file).toBe(path.join(dir, "fixed.csv"));
    const ref = await direct(await Dataset.load(src), r.steps_applied);
    expect(fs.readFileSync(r.output_file!, "utf8")).toBe(tableToCsv(ref.result.table));
    expect(sha256Hex(fs.readFileSync(src))).toBe(sha);
    await expect(fixData(src, src)).rejects.toBeInstanceOf(OutputCollisionError);
    expect(sha256Hex(fs.readFileSync(src))).toBe(sha);
  });

  it("the Fix script: saved, opened by No-Code's reader, and replayed exactly", async () => {
    const d = await messy();
    const r = await fixData(d, null, { into: "new" });
    const f = await r.saveFixScript(path.join(dir, "fix-script"));
    expect(f).toBe(path.join(dir, "fix-script.json"));
    const read = readArtifact(fs.readFileSync(f, "utf8"), ["fixScript"]);
    expect(read.items[0]!.format).toBe("spinoml-fix-script");
    const again = await fixData(d, null, { steps: f, into: "new" });
    expect(again.dataset.fingerprint).toBe(r.dataset.fingerprint);
    await expect(fixData(d, null, { steps: writeFile(dir, "not.json", '{"format":"spinoml-model"}') })).rejects.toBeInstanceOf(UnsupportedFormatError);
    await expect(fixData(d, null, { steps: [{ op: "wipe" }] as never })).rejects.toThrow(/is not a Fix step/);
  });

  it("FixFailedError: catchable, with the report; nothing is written; a server loop goes on", async () => {
    const files = [writeFile(dir, "bad.csv", ""), writeFile(dir, "good.csv", "a\n1\n")];
    const done: string[] = [];
    const failed: Array<Record<string, unknown>> = [];
    for (const f of files) {
      try {
        const r = await fixData(f, `${f}.out.csv`);
        done.push(path.basename(r.output_file!));
      } catch (err) {
        expect(err).toBeInstanceOf(FixFailedError);
        failed.push((err as FixFailedError).report);
      }
    }
    expect(done).toEqual(["good.csv.out.csv"]);
    expect(failed[0]).toMatchObject({ reasons: [expect.stringMatching(/empty/)], steps_applied: [] });
    expect(fs.existsSync(`${files[0]}.out.csv`)).toBe(false);
    const stepFails = await fixData(await Dataset.fromText("a\n1\n"), null, { steps: [{ op: "toText", column: "nope" }] }).catch((e: unknown) => e as FixFailedError);
    expect(stepFails).toBeInstanceOf(FixFailedError);
    expect((stepFails as FixFailedError).report.reasons).toEqual([expect.stringMatching(/“nope” is not in the table/)]);
  });
});

describe("documentation", () => {
  it("drop_empty's documentation carries the mandatory sentence", () => {
    const src = fs.readFileSync(path.join(repoRoot, "sdk/node/src/data/fix.ts"), "utf8");
    const doc = src.slice(src.indexOf("/**", src.indexOf("rename_headers?:")), src.indexOf("drop_empty?:"));
    expect(doc).toContain("Missing values can be handled through the normal DataScript preprocessing workflow, which provides proper missing-value handling methods. Users should enable dropping empty rows/columns only when they are certain they do not want to use a mathematical imputation or other preprocessing method for those values.");
  });
});
