/**
 * SpinoML's files, read by path (SDK Implementation, Step 16 C T5). A file is the JSON file No-Code
 * downloads (a script, a model, a configuration…), or one of No-Code's two kinds of ZIP:
 * - an element's ZIP (the element and the elements it references: `src/archive/archive.ts`);
 * - several files downloaded "as one ZIP" (`downloadFiles`: the files side by side).
 * From a ZIP, the one entry of the format asked for is taken (from an element's ZIP, as the text
 * No-Code downloads for it), so every reader goes on as with the JSON file. The tables of a ZIP
 * (CSV, TSV, TXT) are read by `Dataset.loadZip`.
 */
import path from "node:path";
import { isZipBytes, unzip } from "../../../../src/project/zip";
import { imageKind, readChartImage } from "../../../../src/registry/images";
import { readArchive } from "../../../../src/archive/archive";
import { formatOf, modelJsonText, TYPE_LABEL, TYPE_OF_FORMAT, type ArtifactFormat } from "../../../../src/registry/formats";
import { serializeCheckpoint, type TrainingCheckpoint } from "../../../../src/engine/mlp-checkpoint";
import type { SpinomlModelFile } from "../../../../src/models/bundle";
import { readBytes } from "../runtime/fs";
import { OptionError, UnsupportedFormatError } from "./errors";

export interface SpinomlFile {
  text: string;
  /** The bytes the text stands for: the file's, or (from a ZIP) the text's. */
  bytes: Uint8Array;
  /** From a ZIP: the element's name inside it; null for a JSON file. */
  zip_entry: string | null;
}

const plainJson = (v: unknown) => `${JSON.stringify(v, (_k, x) => (typeof x === "bigint" ? x.toString() : x), 2)}\n`;

/** The text No-Code downloads for a value of this format. */
function fileText(format: ArtifactFormat, v: unknown): string {
  if (format === "spinoml-model") return modelJsonText(v as SpinomlModelFile);
  if (format === "spinoml-training-checkpoint") return serializeCheckpoint(v as TrainingCheckpoint);
  return plainJson(v);
}

/**
 * Read `file`: its text, or, for a ZIP, the text of its one entry of one of `formats`. A ZIP with no
 * such entry throws `UnsupportedFormatError` (listing what it holds); with several, `OptionError`.
 */
export async function readSpinomlFile(file: string, formats: readonly ArtifactFormat[], where: string): Promise<SpinomlFile> {
  const abs = path.resolve(file);
  const bytes = await readBytes(abs);
  if (!isZipBytes(bytes)) return { text: new TextDecoder().decode(bytes), bytes, zip_entry: null };
  let contents;
  try {
    contents = await readArchive(bytes);
  } catch (err) {
    throw new UnsupportedFormatError(`${where}: ${path.basename(abs)} is a ZIP SpinoML cannot read: ${(err as Error).message}`, { path: abs });
  }
  const found: Array<{ name: string; text: string; bytes: Uint8Array | null }> = [];
  const held = new Set<string>();
  for (const e of contents.elements) {
    held.add(TYPE_LABEL[e.type] ?? e.type);
    for (const v of Object.values(e.slots)) {
      const f = formatOf(v);
      if (f && formats.includes(f)) found.push({ name: e.name ?? e.title, text: fileText(f, v), bytes: null });
    }
  }
  if (!contents.elements.length) {
    // Files downloaded "as one ZIP": each JSON file is read as it is (its exact bytes).
    for (const e of await unzip(bytes)) {
      const name = e.path.split("/").pop() ?? e.path;
      if (formats.includes("spinoml-chart") && imageKind(e.data)) {
        try {
          found.push({ name, text: JSON.stringify(readChartImage(e.data)), bytes: null });
          held.add("chart image");
        } catch {
          held.add("image");
        }
        continue;
      }
      if (!/\.json$/i.test(name)) {
        held.add(name.split(".").pop() ?? "file");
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
      if (f && formats.includes(f)) found.push({ name, text, bytes: e.data });
    }
  }
  const want = [...new Set(formats.map((f) => TYPE_LABEL[TYPE_OF_FORMAT[f]] ?? f))].join(" or ");
  if (!found.length)
    throw new UnsupportedFormatError(`${where}: ${path.basename(abs)} holds no ${want} (${held.size ? `it holds: ${[...held].join(", ")}` : "it holds no SpinoML file"}).`, { path: abs, formats: [...formats] });
  if (found.length > 1)
    throw new OptionError(`${where}: ${path.basename(abs)} holds ${found.length} files of this kind (${found.map((x) => `"${x.name}"`).join(", ")}): unzip it and give the one you want.`, { path: abs, entries: found.map((x) => x.name) });
  const one = found[0]!;
  return { text: one.text, bytes: one.bytes ?? new TextEncoder().encode(one.text), zip_entry: one.name };
}

/** The tables (CSV, TSV, TXT) of a ZIP of files downloaded together: each entry's name and bytes. */
export async function readZipTables(file: string, where: string): Promise<Array<{ name: string; bytes: Uint8Array }>> {
  const abs = path.resolve(file);
  const bytes = await readBytes(abs);
  if (!isZipBytes(bytes)) throw new UnsupportedFormatError(`${where}: ${path.basename(abs)} is not a ZIP.`, { path: abs });
  const tables = (await unzip(bytes)).filter((e) => /\.(csv|tsv|tab|txt)$/i.test(e.path)).map((e) => ({ name: e.path.split("/").pop() ?? e.path, bytes: e.data }));
  if (!tables.length) throw new UnsupportedFormatError(`${where}: ${path.basename(abs)} holds no CSV, TSV or TXT file.`, { path: abs });
  return tables;
}
