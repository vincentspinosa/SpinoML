/**
 * Files (SDK Implementation, Step 4 D T3–T4): reading, hashing, stale checks, atomic writes and
 * output names (§18.4).
 * - Writes go to a temporary file in the same folder, then a rename: a reader never sees half a file.
 * - Several outputs: every temporary file is written first, then all are renamed; on a failure
 *   the temporary files are removed and no output is written.
 * - Output names: `<stem>_<part><ext>` for parts; `.csv` when the name has no extension; hidden
 *   and multi-dot names keep everything before the last dot as the stem; a folder target (a path
 *   ending with a separator, or an existing folder) uses the input's stem. An output that is an
 *   input file, or two outputs that are the same file, throw OutputCollisionError.
 */
import { createHash, randomBytes } from "node:crypto";
import fs from "node:fs/promises";
import path from "node:path";
import { FileError, OutputCollisionError } from "../internal/errors";

function fileError(action: string, p: string, err: unknown): FileError {
  const code = (err as NodeJS.ErrnoException)?.code;
  const why = code === "ENOENT" ? "not found" : code === "EACCES" || code === "EPERM" ? "permission denied" : code === "EISDIR" ? "is a folder" : code === "ENOTDIR" ? "a parent is not a folder" : ((err as Error)?.message ?? String(err));
  return new FileError(`Cannot ${action} ${p}: ${why}.`, { path: p, ...(code ? { errno: code } : {}) }, { cause: err });
}

export async function readBytes(p: string): Promise<Uint8Array> {
  try {
    return new Uint8Array(await fs.readFile(p));
  } catch (err) {
    throw fileError("read", p, err);
  }
}

export function sha256Hex(data: Uint8Array | string): string {
  return createHash("sha256").update(data).digest("hex");
}

/** What a file was when it was read: a later change makes the dataset stale. */
export interface FileStamp {
  path: string;
  size: number;
  mtime_ms: number;
  sha256: string;
}

export async function fileStamp(p: string, bytes?: Uint8Array): Promise<FileStamp> {
  let st;
  try {
    st = await fs.stat(p);
  } catch (err) {
    throw fileError("read", p, err);
  }
  return { path: path.resolve(p), size: st.size, mtime_ms: st.mtimeMs, sha256: sha256Hex(bytes ?? (await readBytes(p))) };
}

/**
 * The file's content differs from its stamp, or the file no longer exists. A different size is
 * enough; otherwise the content is hashed (a same-size rewrite can keep the same time stamp).
 */
export async function isStale(stamp: FileStamp): Promise<boolean> {
  let st;
  try {
    st = await fs.stat(stamp.path);
  } catch {
    return true;
  }
  if (st.size !== stamp.size) return true;
  return sha256Hex(await readBytes(stamp.path)) !== stamp.sha256;
}

const tempOf = (p: string) => path.join(path.dirname(p), `.${path.basename(p)}.${process.pid}.${randomBytes(6).toString("hex")}.tmp`);

export async function writeAtomic(p: string, data: Uint8Array | string): Promise<void> {
  await writeAllAtomic([{ path: p, data }]);
}

/** All the files, or none of them. */
export async function writeAllAtomic(files: ReadonlyArray<{ path: string; data: Uint8Array | string }>): Promise<void> {
  const temps: Array<{ temp: string; final: string }> = [];
  try {
    for (const f of files) {
      const temp = tempOf(f.path);
      try {
        await fs.writeFile(temp, f.data, { flag: "wx" });
      } catch (err) {
        throw fileError("write", f.path, err);
      }
      temps.push({ temp, final: f.path });
    }
    for (const t of temps) {
      try {
        await fs.rename(t.temp, t.final);
      } catch (err) {
        throw fileError("write", t.final, err);
      }
    }
  } catch (err) {
    await Promise.all(temps.map((t) => fs.rm(t.temp, { force: true })));
    throw err;
  }
}

/** The real path of a file, or of its folder + its name when the file does not exist yet. */
async function realOf(p: string): Promise<string> {
  const abs = path.resolve(p);
  try {
    return await fs.realpath(abs);
  } catch {
    try {
      return path.join(await fs.realpath(path.dirname(abs)), path.basename(abs));
    } catch {
      return abs;
    }
  }
}

const isDirTarget = async (p: string) => /[\\/]$/.test(p) || (await fs.stat(p).then((s) => s.isDirectory(), () => false));

/** Stem and extension: "a.b.csv" → ["a.b", ".csv"]; ".hidden" → [".hidden", ""]; ".hidden.csv" → [".hidden", ".csv"]. */
export function splitName(name: string): { stem: string; ext: string } {
  const ext = path.extname(name);
  return { stem: ext ? name.slice(0, -ext.length) : name, ext };
}

export interface OutputPathOptions {
  /** Input files the outputs must not overwrite. */
  inputs?: readonly string[];
  /** Stem used for a folder target (the input file's stem); required then. */
  stem?: string;
  /** Extension added when the name has none (default ".csv"). */
  default_ext?: string;
}

/**
 * The output file(s) for `base`: `parts` null → one file (base itself, `.csv` added without an
 * extension); otherwise one file per part, `<stem>_<part><ext>`. Absolute paths; the folder must exist.
 */
export async function outputPaths(base: string, parts: readonly string[] | null, options: OutputPathOptions = {}): Promise<string[]> {
  if (typeof base !== "string" || !base.trim()) throw new FileError("The output path is empty.", { path: String(base) });
  const defaultExt = options.default_ext ?? ".csv";
  let dir: string;
  let stem: string;
  let ext: string;
  if (await isDirTarget(base)) {
    if (!options.stem) throw new FileError(`${base} is a folder: give a file name, or a dataset loaded from a file (its name is used).`, { path: base });
    dir = path.resolve(base);
    const s = splitName(options.stem);
    stem = s.stem;
    ext = defaultExt;
  } else {
    dir = path.dirname(path.resolve(base));
    const s = splitName(path.basename(base));
    stem = s.stem;
    ext = s.ext || defaultExt;
  }
  const st = await fs.stat(dir).catch((err: unknown) => {
    throw fileError("write into", dir, err);
  });
  if (!st.isDirectory()) throw new FileError(`Cannot write into ${dir}: it is not a folder.`, { path: dir, errno: "ENOTDIR" });
  const out = parts === null || parts.length === 0 ? [path.join(dir, `${stem}${ext}`)] : parts.map((p) => path.join(dir, `${stem}_${p}${ext}`));
  const reals = await Promise.all(out.map(realOf));
  const seen = new Map<string, string>();
  reals.forEach((r, i) => {
    const key = process.platform === "win32" || process.platform === "darwin" ? r.toLowerCase() : r;
    if (seen.has(key)) throw new OutputCollisionError(`Two outputs would be the same file: ${seen.get(key)} and ${out[i]}.`, { paths: [seen.get(key), out[i]] });
    seen.set(key, out[i]!);
  });
  const inputs = await Promise.all((options.inputs ?? []).map(realOf));
  for (let i = 0; i < reals.length; i++) {
    const r = reals[i]!;
    const clash = inputs.findIndex((x) => (process.platform === "win32" || process.platform === "darwin" ? x.toLowerCase() === r.toLowerCase() : x === r));
    if (clash >= 0) throw new OutputCollisionError(`The output ${out[i]} is the input file ${options.inputs![clash]}: choose another name (the input is never overwritten).`, { output: out[i], input: options.inputs![clash] });
  }
  return out;
}
