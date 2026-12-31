/**
 * SpinoML's files, read by path. A file is a JSON file
 * (a script, a model, a configuration…), or a ZIP of files side by side.
 * From a ZIP, the one entry of the format asked for is taken, so every reader goes on as with the
 * JSON file. The tables of a ZIP (CSV, TSV, TXT) are read by `Dataset.loadZip`.
 */
import path from "node:path";
import { isZipBytes, unzip } from "../../../src/project/zip";
import { imageKind, readChartImage } from "../../../src/registry/images";
import { formatOf, TYPE_LABEL, TYPE_OF_FORMAT, type ArtifactFormat } from "../../../src/registry/formats";
import { readBytes } from "../runtime/fs";
import { OptionError, UnsupportedFormatError } from "./errors";

export interface SpinomlFile {
  text: string;
  /** The bytes the text stands for: the file's, or (from a ZIP) the text's. */
  bytes: Uint8Array;
  /** From a ZIP: the file's name inside it; null for a JSON file. */
  zipEntry: string | null;
}

/**
 * Read `file`: its text, or, for a ZIP, the text of its one entry of one of `formats`. A ZIP with no
 * such entry throws `UnsupportedFormatError` (listing what it holds); with several, `OptionError`.
 */
export async function readSpinomlFile(file: string, formats: readonly ArtifactFormat[], where: string): Promise<SpinomlFile> {
  const abs = path.resolve(file);
  return fromBytes(await readBytes(abs), path.basename(abs), { path: abs }, formats, where);
}

/** The same, from memory: the JSON text, its object, or the file's bytes (a JSON file or a ZIP). */
export async function readSpinomlValue(value: unknown, formats: readonly ArtifactFormat[], where: string): Promise<SpinomlFile> {
  if (value instanceof Uint8Array || value instanceof ArrayBuffer) return fromBytes(value instanceof ArrayBuffer ? new Uint8Array(value) : value, "the content", {}, formats, where);
  let text: string;
  if (typeof value === "string") text = value;
  else if (value && typeof value === "object" && !Array.isArray(value)) text = JSON.stringify(value, (_k, x) => (typeof x === "bigint" ? x.toString() : x));
  else throw new OptionError(`${where}: give the JSON object, its text, or the file's bytes.`, {});
  return { text, bytes: new TextEncoder().encode(text), zipEntry: null };
}

async function fromBytes(bytes: Uint8Array, name: string, at: { path?: string }, formats: readonly ArtifactFormat[], where: string): Promise<SpinomlFile> {
  if (!isZipBytes(bytes)) return { text: new TextDecoder().decode(bytes), bytes, zipEntry: null };
  let entries;
  try {
    entries = await unzip(bytes);
  } catch (err) {
    throw new UnsupportedFormatError(`${where}: ${name} is a ZIP SpinoML cannot read: ${(err as Error).message}`, at);
  }
  const found: Array<{ name: string; text: string; bytes: Uint8Array | null }> = [];
  const held = new Set<string>();
  for (const e of entries) {
    const entry = e.path.split("/").pop() ?? e.path;
    if (formats.includes("spinoml-chart") && imageKind(e.data)) {
      try {
        found.push({ name: entry, text: JSON.stringify(readChartImage(e.data)), bytes: null });
        held.add("chart image");
      } catch {
        held.add("image");
      }
      continue;
    }
    if (!/\.json$/i.test(entry)) {
      held.add(entry.split(".").pop() ?? "file");
      continue;
    }
    const text = new TextDecoder().decode(e.data);
    let f: ArtifactFormat | null = null;
    try {
      f = formatOf(JSON.parse(text));
    } catch {
      f = null;
    }
    if (f) held.add(TYPE_LABEL[TYPE_OF_FORMAT[f]] ?? f);
    if (f && formats.includes(f)) found.push({ name: entry, text, bytes: e.data });
  }
  const want = [...new Set(formats.map((f) => TYPE_LABEL[TYPE_OF_FORMAT[f]] ?? f))].join(" or ");
  if (!found.length)
    throw new UnsupportedFormatError(`${where}: ${name} holds no ${want} (${held.size ? `it holds: ${[...held].join(", ")}` : "it holds no SpinoML file"}).`, { ...at, formats: [...formats] });
  if (found.length > 1)
    throw new OptionError(`${where}: ${name} holds ${found.length} files of this kind (${found.map((x) => `"${x.name}"`).join(", ")}): unzip it and give the one you want.`, { ...at, entries: found.map((x) => x.name) });
  const one = found[0]!;
  return { text: one.text, bytes: one.bytes ?? new TextEncoder().encode(one.text), zipEntry: one.name };
}

/** The tables (CSV, TSV, TXT) of a ZIP: each entry's name and bytes. */
export async function readZipTables(file: string, where: string): Promise<Array<{ name: string; bytes: Uint8Array }>> {
  const abs = path.resolve(file);
  const bytes = await readBytes(abs);
  if (!isZipBytes(bytes)) throw new UnsupportedFormatError(`${where}: ${path.basename(abs)} is not a ZIP.`, { path: abs });
  const tables = (await unzip(bytes)).filter((e) => /\.(csv|tsv|tab|txt)$/i.test(e.path)).map((e) => ({ name: e.path.split("/").pop() ?? e.path, bytes: e.data }));
  if (!tables.length) throw new UnsupportedFormatError(`${where}: ${path.basename(abs)} holds no CSV, TSV or TXT file.`, { path: abs });
  return tables;
}
