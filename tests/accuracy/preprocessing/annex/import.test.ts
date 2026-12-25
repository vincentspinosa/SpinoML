/** CSV import against pandas.read_csv on the same bytes: stored types and every value, for types, number formats, dates, missing tokens and encodings; and the export → import round trip (Proving scientific accuracy §3.1). */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { datasetToCsv } from "../../../../src/dataset/csv-export";
import type { CanonicalDataset } from "../../../../src/dataset/types";
import { importCsvBytes } from "../../../../src/preprocessing/import/import-file";
import type { ImportSettings } from "../../../../src/preprocessing/import/settings";
import { annexSuite, type AnnexCase } from "../../annex.shared";
import { CORPUS_DIR } from "../../corpus";

const FIX = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../../fixtures/csv-edge");
const OPTS = { datasetId: "x", raggedPolicy: "reject" as const, idColumnPolicy: "do_not_delete" as const };
type Pandas = Record<string, unknown>;

function columns(ds: CanonicalDataset) {
  return ds.columns.map((c) => ({
    name: c.meta.name,
    type: c.meta.storedType,
    values: (c.values as unknown[]).map((v, i) => {
      if (!c.valid[i]) return null;
      if (typeof v === "bigint") return Number(v);
      if (typeof v === "number" && !Number.isFinite(v)) return Number.isNaN(v) ? "nan" : v > 0 ? "inf" : "-inf";
      if (v && typeof v === "object") return (v as { epochMs: number }).epochMs;
      return v;
    }),
  }));
}
async function imp(bytes: Uint8Array, settings: Partial<ImportSettings>) {
  const r = await importCsvBytes(bytes, settings, OPTS);
  if (!r.ok) throw new Error(`import refused: ${r.errors.join("; ")}`);
  return r.commit.dataset;
}
const corpusBytes = (c: string) => new Uint8Array(fs.readFileSync(path.join(CORPUS_DIR, `${c}.csv`)));
const fixture = (f: string) => new Uint8Array(fs.readFileSync(path.join(FIX, f)));
const utf8 = (t: string) => new TextEncoder().encode(t);
const latin1 = (t: string) => Uint8Array.from([...t].map((ch) => ch.charCodeAt(0)));
const utf16 = (t: string, be: boolean, bom: boolean) => { const out: number[] = bom ? (be ? [0xfe, 0xff] : [0xff, 0xfe]) : []; for (let i = 0; i < t.length; i++) { const u = t.charCodeAt(i); out.push(...(be ? [u >> 8, u & 255] : [u & 255, u >> 8])); } return Uint8Array.from(out); };

function icase(name: string, bytes: Uint8Array, settings: Partial<ImportSettings>, pandas: Pandas, corpus?: string): AnnexCase {
  let cols: ReturnType<typeof columns> = [];
  return {
    name, ...(corpus ? { corpus } : {}), tol: 0,
    get input() { return { bytes: Buffer.from(bytes).toString("base64"), pandas, columns: cols }; },
    spino: async () => { cols = columns(await imp(bytes, settings)); return cols.flatMap(() => [1, 1]); },
  } as AnnexCase;
}
function rcase(name: string, bytes: Uint8Array, settings: Partial<ImportSettings>, pandas: Pandas, exportOpts: Record<string, unknown> = {}, corpus?: string): AnnexCase {
  let exported = "", selfEqual = 0;
  let cols: ReturnType<typeof columns> = [];
  const exportPandas = { ...(exportOpts.separator ? { sep: exportOpts.separator } : {}), ...(exportOpts.decimal ? { decimal: exportOpts.decimal } : {}), ...(pandas.dates ? { dates: pandas.dates } : {}) };
  return {
    name, ...(corpus ? { corpus } : {}), tol: 0,
    get input() { return { bytes: Buffer.from(bytes).toString("base64"), exportPandas, columns: cols, exported, selfEqual }; },
    spino: async () => {
      const a = await imp(bytes, settings);
      cols = columns(a);
      exported = datasetToCsv(a, exportOpts);
      const b = await imp(utf8(exported), { separator: (exportOpts.separator as string) ?? ",", decimal: (exportOpts.decimal as "." | ",") ?? ".", ...(settings.dateFormat ? {} : {}) });
      selfEqual = JSON.stringify(columns(a)) === JSON.stringify(columns(b)) && a.columns.every((c, j) => c.meta.storedType === b.columns[j]!.meta.storedType) ? 1 : 0;
      return [...cols.flatMap(() => [1, 1]), 1];
    },
  } as AnnexCase;
}
const C = (c: string) => icase(c, corpusBytes(c), {}, {}, c);

/** Random tables for differential fuzzing: integers, floats (17 significant digits, exponents), words, booleans, missing tokens. */
const WORDS = ["alpha", "beta", "Gamma", "delta x", "é", "naïve", "z9", "100a", "a,b", "say \"hi\""];
const TOK = ["", "NA", "N/A", "NaN", "nan", "null", "-", "?"];
function cell(r: () => number, kind: number): string {
  if (r() < 0.12) return TOK[Math.floor(r() * TOK.length)]!;
  if (kind === 0) return String(Math.floor((r() - 0.5) * 2e6));
  if (kind === 1) return r() < 0.2 ? (Math.exp((r() - 0.5) * 80) * (r() < 0.5 ? -1 : 1)).toExponential(Math.floor(r() * 16)) : String((r() - 0.5) * 10 ** Math.floor(r() * 8));
  if (kind === 2) return r() < 0.5 ? "true" : "false";
  return WORDS[Math.floor(r() * WORDS.length)]!;
}
const q = (s: string) => (/[,"\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s);
function randomTable(r: () => number, kinds?: number[]): string {
  const k = kinds ?? Array.from({ length: 2 + Math.floor(r() * 4) }, () => Math.floor(r() * 4));
  const n = 3 + Math.floor(r() * 25);
  const rows = Array.from({ length: n }, () => k.map((kind) => q(cell(r, kind))));
  // Every column keeps at least one value (a column without any is Text by convention).
  rows[0] = k.map((kind) => q(String(cell(() => 0.5, kind))));
  return `${k.map((_, j) => `c${j}`).join(",")}\n${rows.map((x) => x.join(",")).join("\n")}\n`;
}
const FMT: Array<[ImportSettings["decimal"], ImportSettings["thousands"], string]> = [[".", ",", ";"], [",", ".", ";"], [",", " ", ";"], [".", "'", ","], [",", null, ";"], [".", null, ","]];
function fmtNumber(v: number, dec: string, th: string | null): string {
  const [ip, fp] = Math.abs(v).toFixed(Math.floor(Math.abs(v * 7) % 4)).split(".");
  const grouped = th ? ip!.replace(/\B(?=(\d{3})+(?!\d))/g, th) : ip!;
  return `${v < 0 ? "-" : ""}${grouped}${fp ? dec + fp : ""}`;
}

const TYPES = ["iris", "wine", "diabetes", "breast_cancer", "edge_missing", "edge_text", "edge_categories", "edge_magnitudes", "edge_duplicates", "edge_constant", "bin_small", "edge_dates"];
const NUM: Array<[string, string, Partial<ImportSettings>, Pandas]> = [
  ["decimal comma, ';'", "a;b\n1,5;2\n3,25;4\n-10,75;6\n", { separator: ";", decimal: "," }, { sep: ";", decimal: "," }],
  ["thousands ',' (quoted)", 'a,b\n"1,234",x\n"12,500",y\n"999",z\n"-1,000,000",w\n', { thousands: "," }, { thousands: "," }],
  ["thousands '.', decimal ','", "a;b\n1.234,5;x\n12.500,25;y\n7,5;z\n-3.000,125;w\n", { separator: ";", decimal: ",", thousands: "." }, { sep: ";", decimal: ",", thousands: "." }],
  ["thousands ' ', decimal ','", "a;b\n1 234,5;x\n12 500,25;y\n7,5;z\n", { separator: ";", decimal: ",", thousands: " " }, { sep: ";", decimal: ",", thousands: " " }],
  ["thousands \"'\"", "a,b\n1'234.5,x\n12'500.25,y\n7.5,z\n", { thousands: "'" }, { thousands: "'" }],
  ["scientific notation, mixed case", "x,y\n1e-3,1\n2.5E+4,2\n-3e2,3\n4.0e0,4\n", {}, {}],
  ["currency prefix and percent suffix", "item,price,rate\nA,$12.50,5%\nB,$3.00,12.5%\nC,$100.25,0.5%\n", {}, { affix: { price: ["$", ""], rate: ["", "%"] } }],
  ["euro suffix with decimal comma", "a;p\nx;12,50 €\ny;3,00 €\nz;100,25 €\n", { separator: ";", decimal: "," }, { sep: ";", decimal: ",", affix: { p: ["", " €"] } }],
  ["auto-detected decimal comma", "a;b\n1,5;2,25\n3,75;4,5\n10,125;6,5\n", { separator: ";" }, { sep: ";", decimal: "," }],
  ["auto-detected thousands ',' (';' separated)", "a;b\n1,234.5;1\n12,500.25;2\n1,000,000.75;3\n", {}, { sep: ";", thousands: "," }],
  ["17 significant digits and subnormals", "x\n0.1\n0.30000000000000004\n1.7976931348623157e308\n5e-324\n-2.2250738585072014e-308\n", {}, {}],
];
const DATES: Array<[string, string, string]> = [
  ["YYYY-MM-DD", "2024-01-15,2024-02-29,1999-12-31,2000-01-01", "%Y-%m-%d"],
  ["YYYY/MM/DD", "2024/01/15,2024/02/29,1999/12/31,2000/01/01", "%Y/%m/%d"],
  ["DD/MM/YYYY", "15/01/2024,29/02/2024,31/12/1999,01/01/2000", "%d/%m/%Y"],
  ["MM/DD/YYYY", "01/15/2024,02/29/2024,12/31/1999,01/01/2000", "%m/%d/%Y"],
  ["DD-MM-YYYY", "15-01-2024,29-02-2024,31-12-1999,01-01-2000", "%d-%m-%Y"],
  ["MM-DD-YYYY", "01-15-2024,02-29-2024,12-31-1999,01-01-2000", "%m-%d-%Y"],
];
const dcsv = (vals: string, missing = false) => `d,n\n${vals.split(",").map((v, i) => `${missing && i === 1 ? "NA" : v},${i}`).join("\n")}\n`;

annexSuite({
  url: import.meta.url,
  component: "import",
  script: "annex/csv_import.py",
  items: {
    types: {
      cases: () => TYPES.map(C),
      fuzz: { seed: 71, count: 25, make: (r, i) => icase(`fuzz ${i}`, utf8(randomTable(r)), {}, {}) },
      edge: () => [icase("13-sci-inf (inf, -inf, nan)", fixture("13-sci-inf.csv"), {}, {}), icase("18-single-column", fixture("18-single-column.csv"), {}, {})],
    },
    number_formats: {
      cases: () => NUM.map(([n, t, s, p]) => icase(n, utf8(t), s, p)),
      fuzz: {
        seed: 72, count: 25,
        make: (r, i) => {
          const [dec, th, sep] = FMT[i % FMT.length]!;
          const vals = Array.from({ length: 4 + Math.floor(r() * 12) }, () => (r() - 0.5) * 10 ** (1 + Math.floor(r() * 7)));
          const text = `v${sep}k\n${vals.map((v, j) => `${fmtNumber(v, dec as string, th)}${sep}${j}`).join("\n")}\n`;
          return icase(`fuzz ${i}: decimal '${dec}', thousands ${th === null ? "none" : `'${th}'`}`, utf8(text), { separator: sep, decimal: dec, thousands: th }, { sep, decimal: dec, ...(th ? { thousands: th } : {}) });
        },
      },
      edge: () => [icase("negative zero and signs", utf8("x\n-0.0\n+1.5\n-0\n"), {}, {})],
    },
    dates: {
      cases: () => [...DATES.map(([f, v, p]) => icase(`${f}`, utf8(dcsv(v)), { dateFormat: f as ImportSettings["dateFormat"] }, { dates: p })), ...DATES.slice(0, 4).map(([f, v, p]) => icase(`${f} with a missing value`, utf8(dcsv(v, true)), { dateFormat: f as ImportSettings["dateFormat"] }, { dates: p }))],
      fuzz: {
        seed: 73, count: 24,
        make: (r, i) => {
          const [f, , p] = DATES[i % DATES.length]!;
          const ds = Array.from({ length: 3 + Math.floor(r() * 10) }, () => new Date(Date.UTC(1900 + Math.floor(r() * 200), Math.floor(r() * 12), 1 + Math.floor(r() * 28))));
          const pad = (x: number, w = 2) => String(x).padStart(w, "0");
          const fmt = (d: Date) => { const Y = pad(d.getUTCFullYear(), 4), M = pad(d.getUTCMonth() + 1), D = pad(d.getUTCDate()); return f.replace("YYYY", Y).replace("MM", M).replace("DD", D); };
          const vals = ds.map((d, j) => (j > 0 && r() < 0.15 ? "NA" : fmt(d)));
          return icase(`fuzz ${i}: ${f}`, utf8(`d,n\n${vals.map((v, j) => `${v},${j}`).join("\n")}\n`), { dateFormat: f as ImportSettings["dateFormat"] }, { dates: p });
        },
      },
      edge: () => [icase("leap days (edge_dates)", corpusBytes("edge_dates"), {}, { dates: "%Y-%m-%d" }, "edge_dates"), icase("invalid 2023-02-29 stays text", utf8("d\n2024-02-29\n2023-02-29\n"), {}, { dates: "%Y-%m-%d" })],
    },
    missing_tokens: {
      cases: () => [
        icase("16-na: NA, N/A, null…", fixture("16-na.csv"), {}, {}),
        icase("default tokens in a numeric column", utf8("a,b\n1,x\nNA,y\nN/A,z\nnull,w\nNaN,v\nnan,u\n-,t\n?,s\n,r\n2.5,q\n"), {}, {}),
        icase("default tokens in a text column", utf8("a,b\nx,1\nNA,2\n?,3\n-,4\nnull,5\ny,6\n"), {}, {}),
        icase("custom global token -999", utf8("a,b\n1,-999\n-999,2\n3,4\n"), { missingTokens: ["", "-999"] }, { tokens: ["", "-999"] }),
        icase("per-column token", utf8("a,b\n1,-1\n-1,2\n3,-1\n"), { columnMissingTokens: { b: ["-1"] } }, { columnNa: { b: ["-1"] } }),
        icase("tokens with surrounding spaces", utf8("a,b\n1, NA \n  ?,2\n3,4\n"), {}, {}),
        icase("no tokens: everything is a value", utf8("a,b\nNA,1\nnull,2\nx,3\n"), { missingTokens: [] }, { tokens: [] }),
        icase("an all-missing column", utf8("a,b\n1,\n2,\n3,\n"), {}, {}),
        icase("edge_missing", corpusBytes("edge_missing"), {}, {}, "edge_missing"),
        icase("quoted empty field", utf8('a,b\n1,""\n2,"x"\n3,""\n'), {}, {}),
      ],
      fuzz: {
        seed: 74, count: 25,
        make: (r, i) => {
          const custom = r() < 0.5 ? ["", "-999", "missing"] : null;
          let text = randomTable(r, [0, 1, 3]);
          if (custom) text = text.replace(/\n(-?\d+),/g, (m, d) => (r() < 0.2 ? "\n-999," : r() < 0.1 ? "\nmissing," : m));
          return icase(`fuzz ${i}${custom ? ", custom tokens" : ""}`, utf8(text), custom ? { missingTokens: custom } : {}, custom ? { tokens: custom } : {});
        },
      },
      edge: () => [icase("only missing values", utf8("a\nNA\n?\n-\n"), {}, {})],
    },
    encodings: {
      cases: () => {
        const t = "name,ville,n\nAndré,Orléans,1\nZoë,Besançon,2\nJürgen,Köln,3\n";
        const t1252 = "name,price,n\n“quoted”,5 €,1\nœuvre,10 €,2\n";
        return [
          icase("03-utf8-bom", fixture("03-utf8-bom.csv"), { encoding: "auto" }, { encoding: "utf-8-sig" }),
          icase("03b-utf16le-bom", fixture("03b-utf16le-bom.csv"), { encoding: "auto" }, { encoding: "utf-16" }),
          icase("03c-utf16be-bom", fixture("03c-utf16be-bom.csv"), { encoding: "auto" }, { encoding: "utf-16" }),
          icase("03e-latin1 (explicit)", fixture("03e-latin1.csv"), { encoding: "iso-8859-1" }, { encoding: "latin-1" }),
          icase("03f-cp1252 (explicit)", fixture("03f-cp1252.csv"), { encoding: "windows-1252" }, { encoding: "cp1252", affix: { price: ["", "€"] } }),
          icase("UTF-8 accents", utf8(t), { encoding: "utf-8" }, { encoding: "utf-8" }),
          icase("UTF-8 CJK and emoji", utf8("t,n\n東京,1\n🙂 ok,2\nZürich,3\n"), { encoding: "auto" }, { encoding: "utf-8" }),
          icase("ISO-8859-1 accents", latin1(t), { encoding: "iso-8859-1" }, { encoding: "latin-1" }),
          icase("UTF-16LE without BOM (explicit)", utf16(t, false, false), { encoding: "utf-16le" }, { encoding: "utf-16-le" }),
          icase("UTF-16BE with BOM", utf16(t, true, true), { encoding: "auto" }, { encoding: "utf-16" }),
          icase("Windows-1252 quotes, euro and œ", Uint8Array.from([...t1252].map((ch) => ({ "“": 0x93, "”": 0x94, "€": 0x80, "œ": 0x9c } as Record<string, number>)[ch] ?? ch.charCodeAt(0))), { encoding: "windows-1252" }, { encoding: "cp1252", affix: { price: ["", " €"] } }),
        ];
      },
      fuzz: {
        seed: 75, count: 24,
        make: (r, i) => {
          const pool = "AaÉéèçÖöüßñÅøœ€Zz 09";
          const words = Array.from({ length: 3 + Math.floor(r() * 8) }, () => Array.from({ length: 1 + Math.floor(r() * 6) }, () => pool[Math.floor(r() * pool.length)]).join("").trim() || "x");
          const text = `w,n\n${words.map((w, j) => `${w},${j}`).join("\n")}\n`;
          const enc = (["utf-8", "utf-8-bom", "utf-16le", "utf-16be", "iso-8859-1", "windows-1252"] as const)[i % 6]!;
          const latinOk = !/[œ€]/.test(text);
          const e = enc === "iso-8859-1" && !latinOk ? "windows-1252" : enc;
          const bytes = e === "utf-8" ? utf8(text) : e === "utf-8-bom" ? utf8(`\ufeff${text}`) : e === "utf-16le" ? utf16(text, false, true) : e === "utf-16be" ? utf16(text, true, true) : Uint8Array.from([...text].map((ch) => ({ "€": 0x80, "œ": 0x9c } as Record<string, number>)[ch] ?? ch.charCodeAt(0)));
          const py: string = ({ "utf-8": "utf-8", "utf-8-bom": "utf-8-sig", "utf-16le": "utf-16", "utf-16be": "utf-16", "iso-8859-1": "latin-1", "windows-1252": "cp1252" } as Record<string, string>)[e]!;
          return icase(`fuzz ${i}: ${e}`, bytes, { encoding: e.startsWith("utf-16") || e === "utf-8-bom" ? ("auto" as const) : e }, { encoding: py });
        },
      },
      edge: () => [icase("UTF-8 BOM before a one-row file", utf8("\ufeffa,b\n1,é\n"), { encoding: "auto" }, { encoding: "utf-8-sig" })],
    },
    round_trip: {
      cases: () => [
        ...["iris", "wine", "diabetes", "edge_missing", "edge_text", "edge_categories", "edge_magnitudes", "edge_dates"].map((c) => rcase(c, corpusBytes(c), {}, c === "edge_dates" ? { dates: "%Y-%m-%d" } : {}, {}, c)),
        rcase("decimal comma export, ';'", utf8("a;b\n1,5;x\n3,25;y\n"), { separator: ";", decimal: "," }, { sep: ";", decimal: "," }, { separator: ";", decimal: "," }),
        rcase("missing values and quotes", utf8('a,b\n1,"x, y"\nNA,"he said ""hi"""\n3,\n'), {}, {}),
      ],
      fuzz: { seed: 76, count: 25, make: (r, i) => rcase(`fuzz ${i}`, utf8(randomTable(r)), {}, {}) },
      edge: () => [rcase("17 significant digits", utf8("x\n0.1\n0.30000000000000004\n1.7976931348623157e308\n5e-324\n"), {}, {})],
    },
  },
});
