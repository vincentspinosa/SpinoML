/**
 * What a file given to an import button holds (Plan MVP Improvement §2.4), recognized from its
 * content, never from its name alone:
 * - a ZIP: a SpinoML archive (manifest, or element folders);
 * - JSON: one session element of an archive, a list of them ({format: "spinoml-history"}), or a
 *   SpinoML file of an earlier version (single, or "Download all" collection);
 * - PNG / SVG / PDF: a plot, when SpinoML wrote its configuration inside;
 * - CSV / TSV / TXT: a table, whose place the user chooses (a dataset, a prediction output…).
 */
import { isZipBytes } from "../project/zip";
import { formatOf, isCollection, type ArtifactFormat } from "../registry/formats";
import { imageKind, readChartImage } from "../registry/images";
import type { ChartDocument } from "../charts/document";
import { decode, encode } from "./codec";
import { ARCHIVE_VERSION, ELEMENT_FORMAT, readArchive, type ArchiveContents, type ArchiveElement } from "./archive";

/** Several elements in one JSON file (a "Download all" of earlier versions, as JSON). */
export const ELEMENTS_JSON_FORMAT = "spinoml-history";

export type Recognized =
  | { kind: "archive"; contents: ArchiveContents }
  | { kind: "elements"; elements: ArchiveElement[] }
  | { kind: "artifacts"; items: Array<{ format: ArtifactFormat; value: unknown }> }
  | { kind: "plot"; document: ChartDocument; image: Uint8Array }
  | { kind: "table"; fileName: string; bytes: Uint8Array }
  | { kind: "unknown"; reason: string };

const TABLE_EXT = /\.(csv|tsv|tab|txt)$/i;

function elementFrom(v: unknown): ArchiveElement | null {
  if (!v || typeof v !== "object" || Array.isArray(v)) return null;
  const o = v as Record<string, unknown>;
  if (o.format !== ELEMENT_FORMAT || typeof o.type !== "string" || !o.slots || typeof o.slots !== "object") return null;
  const { format: _f, formatVersion: _v, slotFiles: _s, ...rest } = o;
  return rest as unknown as ArchiveElement;
}

/** The text of a JSON file holding several session elements (lossless, read back by `recognizeFile`). */
export function elementsJsonText(elements: readonly ArchiveElement[]): string {
  return `${encode({ format: ELEMENTS_JSON_FORMAT, formatVersion: ARCHIVE_VERSION, elements: elements.map((e) => ({ format: ELEMENT_FORMAT, formatVersion: ARCHIVE_VERSION, ...e })) })}\n`;
}

export async function recognizeFile(fileName: string, bytes: Uint8Array): Promise<Recognized> {
  if (isZipBytes(bytes)) {
    try {
      const contents = await readArchive(bytes);
      if (!contents.elements.length && !contents.manifest && !contents.files.some((f) => f.path.startsWith("session/")))
        return { kind: "unknown", reason: "This ZIP was not made by SpinoML (no element folder and no spinoml-archive.json inside)." };
      return { kind: "archive", contents };
    } catch (e) {
      return { kind: "unknown", reason: (e as Error).message };
    }
  }
  if (imageKind(bytes)) {
    try {
      return { kind: "plot", document: readChartImage(bytes), image: bytes };
    } catch (e) {
      return { kind: "unknown", reason: (e as Error).message };
    }
  }
  const head = new TextDecoder().decode(bytes.subarray(0, 64)).trimStart();
  if (head.startsWith("{") || head.startsWith("[")) {
    let v: unknown;
    try {
      v = decode(new TextDecoder().decode(bytes));
    } catch {
      if (TABLE_EXT.test(fileName)) return { kind: "table", fileName, bytes };
      return { kind: "unknown", reason: "This file looks like JSON but cannot be read: it was changed or damaged." };
    }
    const one = elementFrom(v);
    if (one) return { kind: "elements", elements: [one] };
    const o = v as Record<string, unknown> | unknown[];
    const list = Array.isArray(o) ? o : !Array.isArray(o) && o && o.format === ELEMENTS_JSON_FORMAT && Array.isArray(o.elements) ? (o.elements as unknown[]) : null;
    if (list) {
      const els = list.map(elementFrom);
      if (els.length && els.every((e) => e)) return { kind: "elements", elements: els as ArchiveElement[] };
      const arts = list.map((x) => ({ format: formatOf(x), value: x }));
      if (arts.length && arts.every((a) => a.format)) return { kind: "artifacts", items: arts as Array<{ format: ArtifactFormat; value: unknown }> };
      return { kind: "unknown", reason: "This JSON list holds elements SpinoML does not recognize." };
    }
    if (isCollection(v)) return { kind: "artifacts", items: (v.items ?? []).map((x) => ({ format: formatOf(x)!, value: x })).filter((a) => a.format) };
    const f = formatOf(v);
    if (f) return { kind: "artifacts", items: [{ format: f, value: v }] };
    return { kind: "unknown", reason: "This JSON file was not written by SpinoML (no known format)." };
  }
  if (TABLE_EXT.test(fileName) || !bytes.subarray(0, 4096).includes(0)) return { kind: "table", fileName, bytes };
  return { kind: "unknown", reason: "SpinoML cannot read this file: use a ZIP or JSON exported by SpinoML, a plot image exported by SpinoML, or a CSV / TSV / TXT table." };
}
