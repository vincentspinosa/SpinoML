/**
 * Files (SDK Implementation, Step 4 D T3–T4): atomic writes, all-or-nothing multi-writes, stamps
 * and staleness, output names (no extension, multi-dot, hidden, nested, folder target) and
 * collisions with an input (through a symbolic link too).
 */
import { afterAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileStamp, isStale, outputPaths, readBytes, sha256Hex, splitName, writeAllAtomic, writeAtomic } from "../src/runtime/fs";
import { FileError, OutputCollisionError } from "../src/internal/errors";

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-sdk-fs-"));
afterAll(() => fs.rmSync(tmp, { recursive: true, force: true }));
const at = (...p: string[]) => path.join(tmp, ...p);
const leftovers = (dir: string) => fs.readdirSync(dir).filter((f) => f.endsWith(".tmp"));

describe("reading", () => {
  it("reads bytes, hashes, and reports a missing file as FileError (ENOENT)", async () => {
    fs.writeFileSync(at("a.csv"), "x\n1\n");
    expect(new TextDecoder().decode(await readBytes(at("a.csv")))).toBe("x\n1\n");
    expect(sha256Hex("abc")).toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const err = await readBytes(at("missing.csv")).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(FileError);
    expect((err as FileError).details.errno).toBe("ENOENT");
  });

  it("a stamp goes stale when the file changes or disappears, not when it is only touched", async () => {
    fs.writeFileSync(at("s.csv"), "x\n1\n");
    const st = await fileStamp(at("s.csv"));
    expect(await isStale(st)).toBe(false);
    const later = new Date(Date.now() + 5_000);
    fs.utimesSync(at("s.csv"), later, later);
    expect(await isStale(st)).toBe(false);
    fs.writeFileSync(at("s.csv"), "x\n2\n");
    expect(await isStale(st)).toBe(true);
    fs.rmSync(at("s.csv"));
    expect(await isStale(st)).toBe(true);
  });
});

describe("atomic writes", () => {
  it("writes, overwrites, and leaves no temporary file", async () => {
    await writeAtomic(at("w.csv"), "one");
    await writeAtomic(at("w.csv"), new TextEncoder().encode("two"));
    expect(fs.readFileSync(at("w.csv"), "utf8")).toBe("two");
    expect(leftovers(tmp)).toEqual([]);
  });

  it("several files: all or none", async () => {
    fs.writeFileSync(at("keep.csv"), "old");
    const err = await writeAllAtomic([
      { path: at("keep.csv"), data: "new" },
      { path: at("no-such-folder", "b.csv"), data: "b" },
    ]).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(FileError);
    expect(fs.readFileSync(at("keep.csv"), "utf8")).toBe("old");
    expect(leftovers(tmp)).toEqual([]);
    await writeAllAtomic([
      { path: at("p1.csv"), data: "1" },
      { path: at("p2.csv"), data: "2" },
    ]);
    expect([fs.readFileSync(at("p1.csv"), "utf8"), fs.readFileSync(at("p2.csv"), "utf8")]).toEqual(["1", "2"]);
  });
});

describe("output names", () => {
  it("stem and extension", () => {
    expect(splitName("a.b.csv")).toEqual({ stem: "a.b", ext: ".csv" });
    expect(splitName(".hidden")).toEqual({ stem: ".hidden", ext: "" });
    expect(splitName(".hidden.tsv")).toEqual({ stem: ".hidden", ext: ".tsv" });
    expect(splitName("plain")).toEqual({ stem: "plain", ext: "" });
  });

  it("one file, parts, no extension, multi-dot, hidden, nested", async () => {
    fs.mkdirSync(at("nested", "deep"), { recursive: true });
    expect(await outputPaths(at("out.csv"), null)).toEqual([at("out.csv")]);
    expect(await outputPaths(at("out"), null)).toEqual([at("out.csv")]);
    expect(await outputPaths(at("out.tsv"), ["train", "validation"])).toEqual([at("out_train.tsv"), at("out_validation.tsv")]);
    expect(await outputPaths(at("my.data.v2.csv"), ["test"])).toEqual([at("my.data.v2_test.csv")]);
    expect(await outputPaths(at(".hidden"), ["train"])).toEqual([at(".hidden_train.csv")]);
    expect(await outputPaths(at("nested", "deep", "r"), ["step2_scale_standard"])).toEqual([at("nested", "deep", "r_step2_scale_standard.csv")]);
    expect(await outputPaths(path.relative(process.cwd(), at("rel.csv")), null)).toEqual([at("rel.csv")]);
  });

  it("a folder target uses the input's stem", async () => {
    expect(await outputPaths(`${at("nested")}${path.sep}`, ["train"], { stem: "sales.2024.csv" })).toEqual([at("nested", "sales.2024_train.csv")]);
    expect(await outputPaths(at("nested"), null, { stem: "sales" })).toEqual([at("nested", "sales.csv")]);
    await expect(outputPaths(at("nested"), null)).rejects.toThrow(/is a folder/);
  });

  it("the folder must exist", async () => {
    await expect(outputPaths(at("absent", "x.csv"), null)).rejects.toBeInstanceOf(FileError);
    await expect(outputPaths("", null)).rejects.toBeInstanceOf(FileError);
  });

  it("refuses to overwrite an input (also through a symbolic link) and two outputs that are one file", async () => {
    fs.writeFileSync(at("input.csv"), "x\n1\n");
    await expect(outputPaths(at("input.csv"), null, { inputs: [at("input.csv")] })).rejects.toBeInstanceOf(OutputCollisionError);
    await expect(outputPaths(at("input"), null, { inputs: [at("input.csv")] })).rejects.toBeInstanceOf(OutputCollisionError);
    fs.symlinkSync(at("input.csv"), at("link.csv"));
    await expect(outputPaths(at("input.csv"), null, { inputs: [at("link.csv")] })).rejects.toThrow(/is the input file/);
    fs.mkdirSync(at("real"));
    fs.symlinkSync(at("real"), at("alias"));
    fs.writeFileSync(at("real", "in.csv"), "x\n");
    await expect(outputPaths(at("alias", "in.csv"), null, { inputs: [at("real", "in.csv")] })).rejects.toBeInstanceOf(OutputCollisionError);
    await expect(outputPaths(at("dup"), ["a", "a"])).rejects.toThrow(/Two outputs would be the same file/);
    expect(await outputPaths(at("other.csv"), null, { inputs: [at("input.csv")] })).toEqual([at("other.csv")]);
  });
});
