/** Large files: read in a thread of their own, exactly as the small ones, and an error instead of a stopped program. */
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import v8 from "node:v8";
import { Worker, type ResourceLimits } from "node:worker_threads";
import { Dataset, type DatasetLoadOptions } from "../src/data/index";
import { mapLoadOptions } from "../src/data/load-options";
import { readApart } from "../src/data/read-table";
import { MemoryLimitError, SpinoMLError } from "../src/internal/errors";
import { learnNewObjects, threadLimit } from "../../src/core/room";
import { isMemoryError, notEnoughMemory, readerMemory, textTooLong } from "../src/runtime/memory";
import { runtimeFiles } from "../src/runtime/engine";
import { SpinoML } from "../src/runtime/spinoml";
import { readTable } from "../../src/workflow/import";
import { memoryFiles, mixedCsv } from "./memory-files";
import { FILL_MEMORY, FOLLOW_THREADS, keptMB, runProgram } from "./memory-program";

const work = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-memory-limit-"));
const large = path.join(work, "customers.csv");
const small = path.join(work, "small.csv");

beforeAll(() => {
  const text = mixedCsv(150_000);
  fs.writeFileSync(large, text); // About 11 MB.
  fs.writeFileSync(small, text.split("\n").slice(0, 501).join("\n"));
});
afterAll(async () => {
  await SpinoML.close();
  fs.rmSync(work, { recursive: true, force: true, maxRetries: 5 });
});

interface Refusal { name: string; code: string; message: string; details: { dataset: string; requiredBytes: number; availableBytes: number }; known: boolean; tried: boolean; after: number }

/** Loads the large file in a program with little memory, then uses SpinoML again. */
const refused = (megabytes: number) => runProgram<Refusal>(large, `
  let e;
  try { await S.Dataset.load(file); } catch (err) { e = err; }
  const d = await S.Dataset.load(${JSON.stringify(small)});
  const r = await new S.LinearRegression().train("price", d, { features: { include: ["size", "age"] } });
  console.log(JSON.stringify({ name: e.name, code: e.code, message: e.message, details: e.details, known: e instanceof S.MemoryLimitError && e instanceof S.SpinoMLError, tried: !!e.cause, after: r.summary.test.mae.mean }));`, [`--max-old-space-size=${megabytes}`]);

describe("a file that needs more memory than there is", () => {
  it("an error that the program catches, with the numbers; then SpinoML still works", () => {
    const e = refused(64);
    // `tried`: the thread that reads did lack memory.
    expect([e.name, e.code, e.known, e.tried]).toEqual(["MemoryLimitError", "MEMORY_LIMIT", true, true]);
    expect(e.message).toMatch(/^The dataset 'customers\.csv' requires about \d+ MB of memory, exceeding the \d+ MB available\. Start Node\.js with more memory: node --max-old-space-size=\d+ app\.js$/);
    expect(e.details.dataset).toBe("customers.csv");
    // What the program was given, whatever this version of Node.js adds for itself.
    expect(e.details.availableBytes).toBe(64 * 1024 ** 2);
    expect(e.details.requiredBytes).toBeGreaterThan(e.details.availableBytes);
    expect(Number.isInteger(e.details.requiredBytes)).toBe(true);
    expect(e.after).toBeGreaterThan(0);
  });

  it("a file that is far too large is refused before it is read", async () => {
    const bytes = new TextEncoder().encode("a,b\n1,2\n");
    const e = (await readApart(bytes, mapLoadOptions(undefined), "d", "a.csv", 4 * readerMemory()).catch((err: unknown) => err)) as MemoryLimitError;
    expect(e).toBeInstanceOf(MemoryLimitError);
    expect([e.cause, e.details.requiredBytes, e.details.availableBytes]).toEqual([undefined, Math.round(4 * readerMemory()), Math.round(readerMemory())]);
  });

  it.each([
    [20, /^MemoryLimitError: The dataset 'customers\.csv' requires about/],
    [40, /^(MemoryLimitError: The dataset|read 150000$)/],
    [55, /^(MemoryLimitError: The dataset|read 150000$)/],
    [70, /^(MemoryLimitError: The dataset|read 150000$)/],
    [140, /^read 150000$/],
  ])("a program whose memory is full, except %i MB: an error or the data, and never a stop", (left, outcome) => {
    expect(runProgram<string>(large, `${FILL_MEMORY}
      await S.SpinoML.ready();
      await fillMemory(${left});
      const said = await S.Dataset.load(file).then((d) => "read " + d.nRows, (e) => e.name + ": " + e.message);
      console.log(JSON.stringify(kept.length ? said : "nothing kept"));`, ["--max-old-space-size=300"])).toMatch(outcome);
  });

  it("the same file with enough memory is read", () => {
    expect(runProgram<number>(large, "console.log((await S.Dataset.load(file)).nRows);", ["--max-old-space-size=600"])).toBe(150_000);
  });

  it("a program that is not allowed to start threads reads it all the same", () => {
    const noThread = process.allowedNodeEnvironmentFlags.has("--permission") ? "--permission" : "--experimental-permission";
    expect(runProgram<number>(large, "console.log((await S.Dataset.load(file)).nRows);", [noThread, "--allow-fs-read=*", "--no-warnings"])).toBe(150_000);
  });

  it("a file whose text is longer than a text of Node.js: refused without being opened", async () => {
    const huge = path.join(work, "huge.csv");
    fs.closeSync(fs.openSync(huge, "w"));
    fs.truncateSync(huge, 1_700_000_000); // An empty space: it takes nothing on the disk.
    const t = performance.now();
    const e = (await Dataset.load(huge).catch((err: unknown) => err)) as MemoryLimitError;
    expect(performance.now() - t).toBeLessThan(1000);
    expect(e).toBeInstanceOf(MemoryLimitError);
    expect(e.message).toBe("The dataset 'huge.csv' (1.6 GB) is too large: Node.js can't hold a text of more than 512 MB. Split the file into smaller ones.");
    fs.rmSync(huge);
  });
});

describe("the sentence of the error", () => {
  const GB = 1024 ** 3;
  afterEach(() => vi.restoreAllMocks());

  it("says what to do: more memory for Node.js if the computer has it, else another computer or smaller files", () => {
    vi.spyOn(process, "constrainedMemory").mockReturnValue(0);
    vi.spyOn(os, "totalmem").mockReturnValue(32 * GB);
    expect(notEnoughMemory("a.csv", 9.6 * GB, 4 * GB).message).toBe("The dataset 'a.csv' requires about 9.6 GB of memory, exceeding the 4.0 GB available. Start Node.js with more memory: node --max-old-space-size=12000 app.js");
    vi.spyOn(os, "totalmem").mockReturnValue(8 * GB);
    expect(notEnoughMemory("a.csv", 9.6 * GB, 4 * GB).message).toBe("The dataset 'a.csv' requires about 9.6 GB of memory, exceeding the 4.0 GB available. Use a computer with more memory, or split the file into smaller ones.");
    // In a container, the memory is the one of the container.
    vi.spyOn(os, "totalmem").mockReturnValue(64 * GB);
    vi.spyOn(process, "constrainedMemory").mockReturnValue(8 * GB);
    expect(notEnoughMemory("a.csv", 9.6 * GB, 4 * GB).message).toContain("Use a computer with more memory");
  });

  it("the two numbers are never the same, and the ones below 1 GB are in MB", () => {
    expect(notEnoughMemory("a.csv", 4.01 * GB, 4 * GB).message).toContain("requires about 4.2 GB of memory, exceeding the 4.0 GB available");
    expect(notEnoughMemory("a.csv", 0.05 * GB, 0.04 * GB).message).toContain("requires about 51 MB of memory, exceeding the 41 MB available");
    // An estimate below the limit, for a file that failed: it needed more than the limit.
    const e = notEnoughMemory("a.csv", 1 * GB, 4 * GB);
    expect(e.details.requiredBytes as number).toBeGreaterThan(4 * GB);
    expect(textTooLong("b.csv", 0.6 * GB).message).toBe("The dataset 'b.csv' (614 MB) is too large: Node.js can't hold a text of more than 512 MB. Split the file into smaller ones.");
  });

  it("which errors are a lack of memory", () => {
    const wrapped = new Error("The computation stopped unexpectedly", { cause: Object.assign(new Error("x"), { code: "ERR_WORKER_OUT_OF_MEMORY" }) });
    for (const e of [wrapped, new RangeError("Invalid array length"), new RangeError("Invalid string length"), new RangeError("Map maximum size exceeded"), new RangeError("Array buffer allocation failed")]) expect(isMemoryError(e), e.message).toBe(true);
    for (const e of [null, undefined, "memory", new Error("The column is missing"), new SpinoMLError("CSV", "Invalid file")]) expect(isMemoryError(e)).toBe(false);
  });
});

describe("the memory of the thread that reads", () => {
  afterEach(() => { vi.unstubAllEnvs(); vi.restoreAllMocks(); });
  /** What the data may take: the limit of Node.js, without the part that it keeps, which a running thread says. */
  let limit = 0;
  let node: ResourceLimits = {};
  beforeAll(async () => {
    const thread = new Worker("setTimeout(() => {}, 1000)", { eval: true });
    await new Promise((r) => thread.once("online", r));
    node = thread.resourceLimits!;
    learnNewObjects(node);
    limit = v8.getHeapStatistics().heap_size_limit - keptMB(node.maxYoungGenerationSizeMb!) * 1024 ** 2;
    await thread.terminate();
  });

  it("the part that Node.js keeps is never guessed below the truth, and -1 (a thread that starts) is not believed", () => {
    const before = readerMemory();
    learnNewObjects({ maxYoungGenerationSizeMb: -1 });
    learnNewObjects({});
    expect(readerMemory()).toBe(before);
    expect(limit).toBeGreaterThan(0);
    // What Node.js 22, 24 and 26 say, and what they really keep, on computers of 1 to 8 GB.
    const all = v8.getHeapStatistics().heap_size_limit;
    for (const [said, kept] of [[12, 12], [24, 24], [48, 48], [18, 24], [72, 96], [36, 48], [144, 192], [46.5, 48], [93, 96], [96, 96], [186, 192], [192, 192]] as const) {
      learnNewObjects({ maxYoungGenerationSizeMb: said });
      expect(threadLimit(), String(said)).toBe(all - kept * 1024 ** 2);
    }
    learnNewObjects(node);
  });

  it("the memory is cleaned twice at once at most, and never counts as one of the cleanings that make Node.js stop a program", async () => {
    vi.resetModules();
    const { memoryLeft } = await import("../../src/core/room");
    const set = vi.spyOn(v8, "setFlagsFromString");
    for (let i = 0; i < 5; i++) expect(memoryLeft(Number.POSITIVE_INFINITY)).toBeGreaterThan(0);
    const detect = "detect-ineffective-gcs-near-heap-limit";
    expect(set.mock.calls.map(([flag]) => flag)).toEqual([1, 2].flatMap(() => ["--expose-gc", `--no-${detect}`, `--${detect}`]));
  });

  it("half of the computer, and never less than the limit of Node.js", () => {
    vi.spyOn(process, "constrainedMemory").mockReturnValue(0);
    vi.spyOn(os, "totalmem").mockReturnValue(limit * 6);
    expect(readerMemory()).toBe(limit * 3);
    vi.spyOn(os, "totalmem").mockReturnValue(limit);
    expect(readerMemory()).toBe(limit);
  });

  it("the limit that the developer chose, when Node.js was started with one", () => {
    vi.spyOn(os, "totalmem").mockReturnValue(limit * 6);
    for (const flag of ["--max-old-space-size=900", "--max_old_space_size=900", "--inspect --max-old-space-size=900", "--max-heap-size=900"]) {
      vi.stubEnv("NODE_OPTIONS", flag);
      expect(readerMemory(), flag).toBe(limit);
    }
  });
});

describe("read in a thread, or not: the same", () => {
  const bytesOf = (text: string) => new TextEncoder().encode(text);
  const cases: Array<[string, Uint8Array, DatasetLoadOptions?]> = [
    ...Object.entries(memoryFiles()).map(([name, text]): [string, Uint8Array] => [name, bytesOf(text)]),
    ["types that are given", bytesOf("a,b,c\n1,2,x\n3,,y\n"), { columns: [{ name: "a", type: "Float" }, { name: "b", type: "Text" }] }],
    ["a type that some values refuse", bytesOf("a,b\n1,x\nz,y\n"), { columns: [{ name: "a", type: "Integer" }] }],
    ["a column that the file does not have", bytesOf("a,b\n1,x\n"), { columns: [{ name: "z", type: "Integer" }] }],
    ["no header, decimal commas, yes and no", bytesOf("1,5;oui;01/02/2026\n2,5;non;03/02/2026\n"), { header: false }],
    ["rows that are too long", bytesOf("a,b\n1,2,3,4\n5,6\n")],
    ["an empty file", bytesOf("")],
    ["a header only", bytesOf("a,b\n")],
    ["an encoding that does not fit", new Uint8Array([97, 44, 98, 10, 0xff, 0xfe, 0xfd, 44, 49, 10]), { encoding: "utf-8" }],
    ["Windows-1252", new Uint8Array([...bytesOf("name,x\nH"), 0xe9, ...bytesOf("l"), 0xe8, ...bytesOf("ne,1\n")])],
  ];

  it.each(cases)("%s", async (name, bytes, options) => {
    const mapped = mapLoadOptions(options);
    const here = await readTable(bytes, mapped, "d");
    const apart = await readApart(bytes, mapped, "d", name);
    expect(apart).toEqual(here);
  });

  it("where no thread can start, the file is read in the program", async () => {
    const before = runtimeFiles.workerPath;
    runtimeFiles.workerPath = path.join(work, "nothing.cjs");
    try {
      const bytes = bytesOf(memoryFiles()["mixed.csv"]!);
      expect(await readApart(bytes, mapLoadOptions(undefined), "d", "a.csv")).toEqual(await readTable(bytes, mapLoadOptions(undefined), "d"));
    } finally {
      runtimeFiles.workerPath = before;
    }
  });
});

describe("while a large file is read", () => {
  it("the program keeps answering", () => {
    const [blocked, total] = runProgram<[number, number]>(large, `
      await S.SpinoML.ready();
      let last = performance.now(), most = 0;
      const timer = setInterval(() => { const n = performance.now(); most = Math.max(most, n - last); last = n; }, 5);
      const t = performance.now();
      await S.Dataset.load(file);
      const total = performance.now() - t;
      await new Promise((r) => setTimeout(r, 20));
      clearInterval(timer);
      console.log(JSON.stringify([most, total]));`);
    // Blocked during nearly the whole reading with 1.0.1.
    expect(blocked).toBeLessThan(total / 3);
  });

  it("a long training does not make it wait, and the threads that read are closed: one at a time, after a success and after an error", () => {
    const r = runProgram<{ first: string; most: number; living: number; refused: string }>(large, `${FOLLOW_THREADS}
      S.SpinoML.configure({ workers: 1 });
      const d = await S.Dataset.load(${JSON.stringify(small)});
      const stop = new AbortController();
      const long = new S.MLP({ epochs: 1000000, earlyStopping: false }).train("price", d, { features: { include: ["size", "age"] }, signal: stop.signal }).then(() => "training", () => "training");
      const reading = Promise.all([S.Dataset.load(file), S.Dataset.load(file)]).then(() => "reading");
      const first = await Promise.race([long, reading]);
      await reading;
      stop.abort();
      const refused = await S.Dataset.load(file, { columns: [{ name: "city", type: "Integer" }] }).then(() => "read", (e) => e.name);
      await S.SpinoML.close();
      await new Promise((r) => setTimeout(r, 200));
      console.log(JSON.stringify({ first, most, living: living.size, refused }));`);
    expect(r).toEqual({ first: "reading", most: 2, living: 0, refused: "ColumnTypeError" }); // `most`: the training and one reading.
  });

  it("the program ends by itself after a reading", () => {
    const script = `const { Dataset } = await import(${JSON.stringify(new URL("../dist/index.js", import.meta.url).href)}); console.log((await Dataset.load(${JSON.stringify(large)})).nRows);`;
    const r = spawnSync(process.execPath, ["--input-type=module", "-e", script], { encoding: "utf8", timeout: 60_000 });
    expect([r.status, r.stdout.trim()]).toEqual([0, "150000"]);
  }, 90_000);
});
