/**
 * Scan parity (SDK Implementation, Step 5 B, O1): every CSV fixture of the import tests reads as
 * No-Code reads it (same dataset fingerprint, or the same "Needs fixing" reasons); separators,
 * header modes, quotes, number formats, encodings, dates, missing tokens, empty and ragged files,
 * generated column names; options are authoritative (false, 0 and "" included) and checked.
 */
import { afterAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { defaultDraftSettings, runImport } from "../../../src/app-core/import";
import { Dataset } from "../src/data/index";
import { ColumnNotFoundError, ColumnTypeError, OptionError } from "../src/internal/errors";
import { SpinoML } from "../src/runtime/spinoml";
import { edgeDir, edgeFiles, noCode, tmpDir, writeFile } from "./data-helpers";

afterAll(() => SpinoML.close());
const fp = (out: Awaited<ReturnType<typeof noCode>>["out"]) => (out.final?.ok ? out.final.dataset.fingerprint : null);
const rs = (d: Dataset) => d.scan!.resolved_settings as Record<string, unknown>;

describe("every import fixture reads as in No-Code", () => {
  expect(edgeFiles.length).toBeGreaterThanOrEqual(30);
  for (const f of edgeFiles) {
    it(f, async () => {
      const bytes = new Uint8Array(fs.readFileSync(path.join(edgeDir, f)));
      const { out, breaking } = await noCode(bytes, f);
      const d = await Dataset.load(path.join(edgeDir, f)).catch((e: unknown) => e as Error);
      if (fp(out)) {
        expect(d).toBeInstanceOf(Dataset);
        expect((d as Dataset).fingerprint).toBe(fp(out));
        expect((d as Dataset).needs_fixing).toBeNull();
      } else if (breaking) {
        expect((d as Dataset).needs_fixing).toEqual({ stage: "commit", reasons: out.base.ok ? [] : out.base.errors });
      } else expect(d).toBeInstanceOf(Error);
    });
  }
});

describe("layout", () => {
  const rows = [["a", "b", "c"], ["1", "x y", "2.5"], ["2", "z", "3"]];
  for (const [label, sep] of [["comma", ","], ["semicolon", ";"], ["tab", "\t"], ["pipe", "|"]] as const) {
    it(`separator: ${label} (detected and explicit)`, async () => {
      const text = rows.map((r) => r.join(sep)).join("\n") + "\n";
      const auto = await Dataset.fromText(text, { name: "s.csv" });
      const explicit = await Dataset.fromText(text, { name: "s.csv", separator: sep });
      expect(rs(auto).separator).toBe(sep);
      expect(auto.fingerprint).toBe(explicit.fingerprint);
      const { out } = await noCode(new TextEncoder().encode(text), "s.csv");
      expect(auto.fingerprint).toBe(fp(out));
      expect(auto.columns.map((c) => c.name)).toEqual(["a", "b", "c"]);
    });
  }

  it("header present, absent and auto; generated names are the scan's", async () => {
    const text = "1,2\n3,4\n";
    const auto = await Dataset.fromText(text, { name: "h.csv" });
    const absent = await Dataset.fromText(text, { name: "h.csv", header: "absent" });
    const absentBool = await Dataset.fromText(text, { name: "h.csv", header: false });
    const present = await Dataset.fromText(text, { name: "h.csv", header: "present" });
    expect(absent.fingerprint).toBe(absentBool.fingerprint);
    expect([absent.n_rows, present.n_rows]).toEqual([2, 1]);
    expect(present.columns.map((c) => c.name)).toEqual(["1", "2"]);
    const draft = { ...defaultDraftSettings(), header: { mode: "manual" as const, value: false } };
    const out = await runImport(new TextEncoder().encode(text), draft, {}, "h");
    expect(absent.columns.map((c) => c.name)).toEqual(out.base.ok ? out.base.scan.columnNames : []);
    expect(auto.columns.map((c) => c.name)).toEqual(rs(auto).header === "absent" ? absent.columns.map((c) => c.name) : ["1", "2"]);
  });

  it("quotes, doubled quotes and line breaks inside quotes", async () => {
    const d = await Dataset.load(path.join(edgeDir, "05-quoted.csv"));
    expect(d.rows().map((r) => r.text)).toEqual(["hello, world", 'say "hi"', "two\nlines"]);
    const single = await Dataset.fromText("a,b\n'x,y',1\n", { name: "q.csv", quote_char: "'" });
    expect(single.rows()[0]!.a).toBe("x,y");
  });

  it("decimal comma, thousands separators, both", async () => {
    expect((await Dataset.load(path.join(edgeDir, "11-decimal-comma.csv"))).rows().map((r) => r.a)).toEqual([1.5, 3.25, 10.75]);
    const t = await Dataset.load(path.join(edgeDir, "11b-thousands.csv"));
    const asText = await Dataset.load(path.join(edgeDir, "11b-thousands.csv"), { thousands: null, decimal: "." });
    expect(t.fingerprint).not.toBe(asText.fingerprint);
    expect(rs(asText).thousands).toBeNull();
  });

  it("encodings: UTF-8 (with and without BOM), UTF-16 LE / BE, Latin-1 / Windows-1252", async () => {
    const enc = async (f: string, o = {}) => rs(await Dataset.load(path.join(edgeDir, f), o)).encoding;
    expect(await enc("03-utf8-bom.csv")).toBe("utf-8-bom");
    expect(await enc("03b-utf16le-bom.csv")).toBe("utf-16le");
    expect(await enc("03c-utf16be-bom.csv")).toBe("utf-16be");
    expect(await enc("03f-cp1252.csv")).toBe("windows-1252");
    expect(await enc("03e-latin1.csv", { encoding: "iso-8859-1" })).toBe("iso-8859-1");
    expect(await enc("04-crlf.csv")).toBe("utf-8");
  });

  it("date formats and missing tokens", async () => {
    const text = "d,n\n15/03/2024,1\n20/04/2024,2\n";
    const iso = await Dataset.fromText(text);
    const dmy = await Dataset.fromText(text, { date_format: "DD/MM/YYYY" });
    const perColumn = await Dataset.fromText(text, { column_date_formats: { d: "DD/MM/YYYY" } });
    expect([iso.columns[0]!.type, dmy.columns[0]!.type, perColumn.columns[0]!.type]).toEqual(["Text", "Date", "Date"]);
    expect(dmy.rows().map((r) => r.d)).toEqual(["2024-03-15", "2024-04-20"]);
    const mixed = await Dataset.load(path.join(edgeDir, "17-dates.csv"));
    expect(mixed.fingerprint).toBe(fp((await noCode(new Uint8Array(fs.readFileSync(path.join(edgeDir, "17-dates.csv"))), "17-dates.csv")).out));
    const na = await Dataset.load(path.join(edgeDir, "16-na.csv"));
    const none = await Dataset.load(path.join(edgeDir, "16-na.csv"), { missing_tokens: [] });
    const col = (d: Dataset) => d.columns.find((c) => c.name === "a")!;
    expect(col(na).missing).toBeGreaterThan(col(none).missing);
    const extra = await Dataset.load(path.join(edgeDir, "16-na.csv"), { column_missing_tokens: { b: ["x"] } });
    expect(extra.columns.find((c) => c.name === "b")!.missing).toBe(1);
  });

  it("ragged rows: padded with missing values (default) or refused", async () => {
    const f = path.join(edgeDir, "02-ragged-short.csv");
    const pad = await Dataset.load(f);
    expect(pad.needs_fixing).toBeNull();
    expect(pad.rows([1])[0]).toEqual({ a: 4, b: 5, c: null });
    const reject = await Dataset.load(f, { ragged_policy: "reject" });
    expect(reject.needs_fixing?.stage).toBe("commit");
  });
});

describe("options are authoritative and checked", () => {
  it("false, 0 and \"\" are values", async () => {
    const f = path.join(edgeDir, "10-whitespace.csv");
    const trimmed = await Dataset.load(f);
    const kept = await Dataset.load(f, { trim: false });
    expect(trimmed.fingerprint).not.toBe(kept.fingerprint);
    expect(rs(kept).trim).toBe(false);
    expect(rs(await Dataset.load(f, { skip_rows: 0 })).skip_rows).toBe(0);
    expect((await Dataset.load(f, { comment_prefix: "" })).fingerprint).toBe(trimmed.fingerprint);
    const dir = tmpDir("skip");
    const g = writeFile(dir, "g.csv", "title line\na,b\n1,2\n3,4\ntotal,9\n");
    const d = await Dataset.load(g, { skip_rows: 1, skip_footer_rows: 1 });
    expect([d.n_rows, d.columns.map((c) => c.name)]).toEqual([2, ["a", "b"]]);
  });

  it("invalid options throw OptionError", async () => {
    const f = path.join(edgeDir, "04-crlf.csv");
    for (const o of [{ header: "yes" }, { separator: "" }, { skip_rows: 1.5 }, { trim: "no" }, { encoding: "utf8" }, { decimal: ";" }, { date_format: "D/M/Y" }, { ragged_policy: "pad" }, { quote_char: "''" }, { missing_tokens: "NA" }, { columns: {} }, { columns: [{ name: "a" }] }, { columns: [{ name: "a", type: "Number" }] }, { columns: [{ name: "a", type: "Text", extra: 1 }] }, { numeric_policy: { big: true } }, { roles: { a: "label" } }]) {
      await expect(Dataset.load(f, o as never), JSON.stringify(o)).rejects.toBeInstanceOf(OptionError);
    }
    await expect(Dataset.load(f, { columns: [{ name: "nope", type: "Text" }] })).rejects.toBeInstanceOf(ColumnNotFoundError);
  });

  it("type overrides apply (across families too); failing conversions are reported, or made missing", async () => {
    const f = path.join(edgeDir, "14-leading-zeros.csv");
    const inferred = await Dataset.load(f);
    const text = await Dataset.load(f, { columns: [{ name: "code", type: "Text" }] });
    expect(text.columns[0]!.type).toBe("Text");
    expect(text.rows([0])[0]!.code).toBe("00123");
    expect(inferred.columns[0]!.type).not.toBe("Integer");
    const dir = tmpDir("types");
    const g = writeFile(dir, "t.csv", "a,b\n1,x\n2,y\nthree,z\n");
    const err = await Dataset.load(g, { columns: [{ name: "a", type: "Float" }] }).catch((e: unknown) => e as ColumnTypeError);
    expect(err).toBeInstanceOf(ColumnTypeError);
    expect((err as ColumnTypeError).message).toMatch(/invalid numeric token.*three.*convert_failures_to_missing/);
    expect((err as ColumnTypeError).details.failing_rows).toHaveProperty("a");
    const lossy = await Dataset.load(g, { columns: [{ name: "a", type: "Float", convert_failures_to_missing: true }] });
    expect(lossy.rows().map((r) => r.a)).toEqual([1, 2, null]);
    const bool = await Dataset.load(path.join(edgeDir, "15-booleans.csv"), { column_boolean_tokens: { z: { true: ["1"], false: ["0"] } } });
    expect(bool.columns.find((c) => c.name === "z")!.type).toBe("Boolean");
  });
});
