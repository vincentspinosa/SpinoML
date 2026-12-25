// @vitest-environment jsdom
/**
 * Plan MVP Improvement M1: element taxonomy and names, the shared archive format (write, read, read
 * again after a hand re-zip, compressed ZIPs, lossless contents), recognition of imported files,
 * and the session registry.
 */
import { beforeEach, describe, expect, it } from "vitest";
import "fake-indexeddb/auto";
import { deflateRawSync } from "node:zlib";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { CATEGORY_OF_TYPE, ELEMENT_TYPES, ELEMENT_CATEGORIES, MAIN_TYPE, TYPES_OF_CATEGORY, isMainType } from "../../src/registry/formats";
import { defaultName, nextNumbered, uniqueName } from "../../src/registry/names";
import { addRecord, deleteRecord, sessionRecords, resetSessionForTests, getSlot } from "../../src/registry/store";
import { decode, encode } from "../../src/archive/codec";
import { ARCHIVE_NOTICE, readArchive, slug, writeArchive, type ArchiveElement } from "../../src/archive/archive";
import { elementsJsonText, recognizeFile } from "../../src/archive/recognize";
import { crc32, unzip, zipStore, type ZipEntry } from "../../src/project/zip";

const source = { page: "prepare", datasetName: "d.csv", datasetFingerprint: null };
const enc = new TextEncoder();

beforeEach(async () => {
  await resetSessionForTests();
});

/** A deflated ZIP, as an operating system writes it (method 8, data after local headers). */
function zipDeflated(entries: ZipEntry[]): Uint8Array {
  const parts: Uint8Array[] = [];
  const central: Uint8Array[] = [];
  let off = 0;
  const u16 = (n: number) => new Uint8Array([n & 255, (n >>> 8) & 255]);
  const u32 = (n: number) => new Uint8Array([n & 255, (n >>> 8) & 255, (n >>> 16) & 255, (n >>> 24) & 255]);
  const cat = (xs: Uint8Array[]) => {
    const out = new Uint8Array(xs.reduce((s, x) => s + x.length, 0));
    let o = 0;
    for (const x of xs) {
      out.set(x, o);
      o += x.length;
    }
    return out;
  };
  for (const e of entries) {
    const name = enc.encode(e.path);
    const comp = new Uint8Array(deflateRawSync(e.data));
    const head = cat([u32(0x04034b50), u16(20), u16(0x0800), u16(8), u16(0), u16(0), u32(crc32(e.data)), u32(comp.length), u32(e.data.length), u16(name.length), u16(0), name]);
    central.push(cat([u32(0x02014b50), u16(20), u16(20), u16(0x0800), u16(8), u16(0), u16(0), u32(crc32(e.data)), u32(comp.length), u32(e.data.length), u16(name.length), u16(0), u16(0), u16(0), u16(0), u32(0), u32(off), name]));
    parts.push(head, comp);
    off += head.length + comp.length;
  }
  const cd = cat(central);
  return cat([...parts, cd, u32(0x06054b50), u16(0), u16(0), u16(entries.length), u16(entries.length), u32(cd.length), u32(off), u16(0)]);
}

describe("taxonomy and names", () => {
  it("four categories; every type in exactly one; the main element first", () => {
    expect(ELEMENT_CATEGORIES).toEqual(["data", "train", "predict", "visualize"]);
    expect(new Set(ELEMENT_TYPES).size).toBe(ELEMENT_TYPES.length);
    expect(ELEMENT_TYPES.length).toBe(14);
    for (const c of ELEMENT_CATEGORIES) {
      expect(TYPES_OF_CATEGORY[c][0]).toBe(MAIN_TYPE[c]);
      for (const ty of TYPES_OF_CATEGORY[c]) expect(CATEGORY_OF_TYPE[ty]).toBe(c);
    }
    expect(isMainType("trainingRun")).toBe(true);
    expect(isMainType("model")).toBe(false);
  });

  it("unique names get the next free number; numbered names continue from the largest", () => {
    expect(uniqueName("sales.csv", [])).toBe("sales.csv");
    expect(uniqueName("sales.csv", ["sales.csv", "sales.csv 2"])).toBe("sales.csv 3");
    expect(nextNumbered("Script", ["Script 1", "Script 4", "Scripts 9", "x"])).toBe("Script 5");
    expect(nextNumbered("Fix — a (b).csv", ["Fix — a (b).csv 1"])).toBe("Fix — a (b).csv 2");
  });

  it("default names follow the plan, per type", () => {
    expect(defaultName("dataset", { fileName: "sales.csv" }, ["sales.csv"])).toBe("sales.csv 2");
    expect(defaultName("dataset", { source: "sales.csv", part: "training" }, [])).toBe("sales.csv — training");
    expect(defaultName("dataset", { source: "sales.csv", part: "training" }, ["sales.csv — training"])).toBe("sales.csv — training 2");
    expect(defaultName("script", {}, ["Script 1", "Script 2"])).toBe("Script 3");
    expect(defaultName("fixScript", { dataset: "raw.csv" }, [])).toBe("Fix — raw.csv 1");
    expect(defaultName("model", { algorithm: "Random forest" }, ["Random forest 1"])).toBe("Random forest 2");
    expect(defaultName("trainingConfig", {}, [])).toBe("Training config 1");
    expect(defaultName("trainingRun", { model: "Random forest 2", dataset: "sales.csv" }, [])).toBe("Random forest 2 on sales.csv");
    expect(defaultName("predictionConfig", {}, [])).toBe("Prediction config 1");
    expect(defaultName("prediction", {}, ["Predictions 1"])).toBe("Predictions 2");
    expect(defaultName("plot", { plotType: "Histogram", dataset: "sales.csv" }, [])).toBe("Histogram — sales.csv");
  });

  it("the session registry keeps names unique within a type", async () => {
    const a = await addRecord({ type: "script", source, title: "Script 1", slots: { script: { n: 1 } }, how: "manual" });
    const b = await addRecord({ type: "script", source, title: "Script 1", slots: { script: { n: 2 } }, how: "manual" });
    const c = await addRecord({ type: "model", source, title: "Script 1", slots: { config: { n: 3 } }, how: "manual" });
    expect([a.title, b.title, c.title]).toEqual(["Script 1", "Script 1 2", "Script 1"]);
    await deleteRecord(a.id);
    await deleteRecord(b.id);
    expect(sessionRecords.value.map((r) => r.id)).toEqual([c.id]);
  });

  it("datasets are stored once: an identical dataset returns the element already saved", async () => {
    const d1 = await addRecord({ type: "dataset", source, title: "a.csv", origin: "import", slots: { dataset: { x: [1, 2] } }, how: "auto", reuseIdentical: true });
    const d2 = await addRecord({ type: "dataset", source, title: "b.csv", origin: "import", slots: { dataset: { x: [1, 2] } }, how: "auto", reuseIdentical: true });
    expect(d2.id).toBe(d1.id);
    expect(sessionRecords.value.filter((r) => r.type === "dataset").length).toBe(1);
  });
});

describe("lossless contents", () => {
  it("bigint, NaN, ±Infinity, −0 and typed arrays come back exactly", () => {
    const v = { a: 12345678901234567890n, b: [NaN, Infinity, -Infinity, -0, 0.1 + 0.2], c: new Float64Array([Math.PI, -1e-310]), d: new BigInt64Array([-5n]), e: new Uint8Array([0, 255]), f: { g: undefined, h: null } };
    const back = decode<typeof v>(encode(v));
    expect(back.a).toBe(v.a);
    expect(Object.is(back.b[3], -0)).toBe(true);
    expect(back.b.slice(0, 3)).toEqual([NaN, Infinity, -Infinity]);
    expect(back.b[4]).toBe(0.1 + 0.2);
    expect(back.c).toBeInstanceOf(Float64Array);
    expect(Array.from(back.c)).toEqual(Array.from(v.c));
    expect(back.d[0]).toBe(-5n);
    expect(Array.from(back.e)).toEqual([0, 255]);
    expect(back.f).toEqual({ h: null });
  });
});

const el = (uid: string, type: ArchiveElement["type"], title: string, createdAt: string, slots: Record<string, unknown>, extra: Partial<ArchiveElement> = {}): ArchiveElement => ({ uid, type, title, createdAt, facts: [], source, how: "manual", slots, ...extra });

describe("archive format", () => {
  const els = [
    el("m", "trainingRun", "RF on sales", "2026-01-03T00:00:00Z", { report: { r2: 0.9 } }, { refs: { datasets: ["d"], model: ["mo"] } }),
    el("d", "dataset", "sales.csv", "2026-01-01T00:00:00Z", { dataset: { v: [1n, 2n] } }, { origin: "import" }),
    el("mo", "model", "Random forest 1", "2026-01-02T00:00:00Z", { config: { trees: 100 } }, { name: "My RF / v2" }),
  ];

  it("manifest, one folder per element under its category, oldest first, numbered", async () => {
    const zip = writeArchive(els, { contents: ["history"] });
    const paths = (await unzip(zip)).map((e) => e.path);
    expect(paths[0]).toBe("spinoml-archive.json");
    expect(paths).toContain("data/datasets/0001-sales.csv/element.json");
    expect(paths).toContain("train/models/0002-My RF v2/slot-config.json");
    expect(paths).toContain("train/trainings/0003-RF on sales/element.json");
    const back = await readArchive(zip);
    expect(back.manifest?.contents).toEqual(["history"]);
    expect(back.elements.map((e) => e.uid)).toEqual(["d", "mo", "m"]);
    expect(back.elements[0]!.slots.dataset).toEqual({ v: [1n, 2n] });
    expect(back.elements[1]!.name).toBe("My RF / v2");
    expect(back.elements[2]!.refs).toEqual({ datasets: ["d"], model: ["mo"] });
    expect(back.files).toEqual([]);
    expect(ARCHIVE_NOTICE).toMatch(/do not change the folder structure/);
  });

  it("unzipped and zipped again by hand (inside a folder, compressed, no manifest, other order): same elements, same order", async () => {
    const zip = writeArchive(els, { contents: ["history"], files: [{ path: "session/settings.json", data: enc.encode("{}") }] });
    const entries = (await unzip(zip)).filter((e) => e.path !== "spinoml-archive.json").reverse().map((e) => ({ path: `My export/${e.path}`, data: e.data }));
    entries.push({ path: "__MACOSX/My export/._x", data: new Uint8Array([1]) });
    const back = await readArchive(zipDeflated(entries));
    expect(back.manifest).toBeNull();
    expect(back.elements.map((e) => e.uid)).toEqual(["d", "mo", "m"]);
    expect(back.files.map((f) => f.path)).toEqual(["session/settings.json"]);
  });

  it("a missing content file is reported with the element's name", async () => {
    const entries = (await unzip(writeArchive(els, { contents: ["history"] }))).filter((e) => !e.path.endsWith("slot-config.json"));
    await expect(readArchive(zipStore(entries))).rejects.toThrow(/folder of "My RF \/ v2" was changed/);
  });

  it("file names people can read and every system accepts", () => {
    expect(slug('a/b:c*?"<>|.csv')).toBe("a b c .csv");
    expect(slug("..")).toBe("element");
    expect(slug("x..y")).toBe("x.y");
  });

});

describe("recognizing imported files", () => {
  it("ZIP, one element, several elements, first-version files, tables, other files", async () => {
    const zip = writeArchive([el("a", "script", "Script 1", "2026-01-01T00:00:00Z", { script: { s: 1 } })], { contents: ["history"] });
    expect((await recognizeFile("x.zip", zip)).kind).toBe("archive");
    const elements = [el("a", "script", "Script 1", "2026-01-01T00:00:00Z", { script: { s: 1n } })];
    const many = await recognizeFile("all.json", enc.encode(elementsJsonText(elements)));
    expect(many.kind).toBe("elements");
    expect(many.kind === "elements" && many.elements[0]!.slots.script).toEqual({ s: 1n });
    const v1 = await recognizeFile("s.json", enc.encode(JSON.stringify({ kind: "spinoml-script", schemaVersion: "2.1.0", steps: [] })));
    expect(v1).toMatchObject({ kind: "artifacts", items: [{ format: "spinoml-script" }] });
    expect((await recognizeFile("data.tsv", enc.encode("a\tb\n1\t2\n"))).kind).toBe("table");
    expect((await recognizeFile("data.csv", enc.encode("[1,2],3\n"))).kind).toBe("table");
    expect((await recognizeFile("x.json", enc.encode('{"a":1}'))).kind).toBe("unknown");
    expect((await recognizeFile("x.zip", zipStore([{ path: "readme.md", data: enc.encode("hi") }]))).kind).toBe("unknown");
    expect((await recognizeFile("x.bin", new Uint8Array([0, 1, 2, 0])))).toMatchObject({ kind: "unknown" });
  });
});

describe("compressed ZIPs and names", () => {
  it("deflated entries and UTF-8 names are read; damaged data is refused", async () => {
    const z = zipDeflated([{ path: "données/é.txt", data: enc.encode("x".repeat(1000)) }]);
    const back = await unzip(z);
    expect(back[0]!.path).toBe("données/é.txt");
    expect(new TextDecoder().decode(back[0]!.data)).toBe("x".repeat(1000));
    const bad = z.slice();
    const at = 30 + enc.encode("données/é.txt").length + 1; // inside the compressed data
    bad[at] = (bad[at]! ^ 0x5a) & 255;
    await expect(unzip(bad)).rejects.toThrow();
  });
});

