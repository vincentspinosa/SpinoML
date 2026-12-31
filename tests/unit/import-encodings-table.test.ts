/** Reading a file: encodings, dates, numbers. */

import { describe, expect, it } from "vitest";
import {
  decodeCsvBytes,
  IMPORT_ENCODINGS,
} from "../../src/preprocessing/import/encoding";
import {
  parseDateWithFormat,
  FACTORY_DATE_FORMAT,
} from "../../src/preprocessing/import/dates";
import {
  classifyFloatToken,
  gateFloatIssues,
  collectFloatIssues,
  DEFAULT_NUMERIC_COMMIT_POLICY,
} from "../../src/preprocessing/import/numeric-tokens";
import { inferColumnType } from "../../src/preprocessing/import/infer";
import { dateReadings } from "../../src/preprocessing/fix/steps";

describe("encodings", () => {
  it("lists the locked encoding catalogue", () => {
    expect([...IMPORT_ENCODINGS]).toEqual([
      "utf-8",
      "utf-8-bom",
      "utf-16le",
      "utf-16be",
      "iso-8859-1",
      "windows-1252",
    ]);
  });

  it("decodes UTF-8 with BOM and hints without auto-switching", () => {
    const bytes = new Uint8Array([0xef, 0xbb, 0xbf, 0x61, 0x2c, 0x62, 0x0a, 0x31, 0x2c, 0x32]);
    const asUtf8 = decodeCsvBytes(bytes, "utf-8");
    expect(asUtf8.ok).toBe(true);
    if (asUtf8.ok) expect(asUtf8.text.startsWith("a,b")).toBe(true);

    const asBom = decodeCsvBytes(bytes, "utf-8-bom");
    expect(asBom.ok).toBe(true);
  });

  it("decodes Windows-1252 and ISO-8859-1", () => {
    const euro = new Uint8Array([0x80, 0x0a]); // € in CP1252
    const cp = decodeCsvBytes(euro, "windows-1252");
    expect(cp.ok && cp.text.includes("€")).toBe(true);

    const latin = new Uint8Array([0xe9, 0x0a]); // é
    const iso = decodeCsvBytes(latin, "iso-8859-1");
    expect(iso.ok && iso.text.includes("é")).toBe(true);
  });

  it("decodes UTF-16 LE/BE with BOM", () => {
    // "a,b\n" as UTF-16 LE with BOM
    const le = new Uint8Array([
      0xff, 0xfe, 0x61, 0x00, 0x2c, 0x00, 0x62, 0x00, 0x0a, 0x00,
    ]);
    const r = decodeCsvBytes(le, "utf-16le");
    expect(r.ok && r.text.startsWith("a,b")).toBe(true);

    const be = new Uint8Array([
      0xfe, 0xff, 0x00, 0x61, 0x00, 0x2c, 0x00, 0x62, 0x00, 0x0a,
    ]);
    const r2 = decodeCsvBytes(be, "utf-16be");
    expect(r2.ok && r2.text.startsWith("a,b")).toBe(true);
  });

  it("fails UTF-8 on invalid bytes without guessing another encoding", () => {
    const bad = new Uint8Array([0x61, 0xff, 0x62]);
    const r = decodeCsvBytes(bad, "utf-8");
    expect(r.ok).toBe(false);
    if (!r.ok) {
      expect(r.reason).toMatch(/will not guess a second encoding/);
    }
  });
});

describe("date formats", () => {
  it("defaults to ISO only for Date inference", () => {
    expect(inferColumnType("d", ["2020-01-02", "2021-03-04"]).storedType).toBe(
      "Date",
    );
    expect(inferColumnType("d", ["02/01/2020", "03/04/2021"]).storedType).not.toBe(
      "Date",
    );
  });

  it("parses DD/MM and MM/DD when the format is given", () => {
    expect(parseDateWithFormat("02/01/2020", "DD/MM/YYYY")).toBe("2020-01-02");
    expect(parseDateWithFormat("02/01/2020", "MM/DD/YYYY")).toBe("2020-02-01");
    expect(
      inferColumnType("d", ["02/01/2020", "03/04/2021"], ".", "DD/MM/YYYY")
        .storedType,
    ).toBe("Date");
  });

  it("a day and a month that nothing tells apart read in two ways", () => {
    expect([...new Set(dateReadings("02/01/2020").values())].sort()).toEqual(["2020-01-02", "2020-02-01"]);
    expect([...new Set(dateReadings("31/12/2020").values())]).toEqual(["2020-12-31"]);
  });

  it("factory format constant is ISO", () => {
    expect(FACTORY_DATE_FORMAT).toBe("YYYY-MM-DD");
  });
});

describe("numeric tokens", () => {
  it("maps infinity spellings to Inf; other overflow is reported", () => {
    expect(classifyFloatToken("Inf").kind).toBe("infinity");
    expect(classifyFloatToken("1e309").kind).toBe("overflow");
  });

  it("reports underflow and excess precision", () => {
    expect(classifyFloatToken("1e-400").kind).toBe("underflow");
    expect(
      classifyFloatToken("1.234567890123456789012").kind,
    ).toBe("excess_precision");
  });

  it("allows invalid→missing via policy", () => {
    const issues = collectFloatIssues("x", ["1.5", "abc"], [""]);
    const blocked = gateFloatIssues(issues, DEFAULT_NUMERIC_COMMIT_POLICY);
    expect(blocked.ok).toBe(false);
    const ok = gateFloatIssues(issues, {
      ...DEFAULT_NUMERIC_COMMIT_POLICY,
      invalidToMissingColumns: ["x"],
    });
    expect(ok.ok).toBe(true);
  });
});
