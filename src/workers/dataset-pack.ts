/**
 * The compact form of a dataset for its trip between the program and a worker thread. Copied as they are, the lists
 * of a dataset become several times larger: a number takes 24 bytes instead of 8, and each text is a new one. The
 * lists that arrive hold exactly the same values.
 */
import { allPresent, shareEqual } from "../dataset/compact";
import { formatRowId, type CanonicalDataset, type ColumnData } from "../dataset/types";
import { listBytes } from "../dataset/memory";
import type { RunResult } from "../pipeline/executor";
import type { TableRead } from "../workflow/import";

type PackedList =
  | { numbers: Float64Array }
  | { integers: BigInt64Array }
  | { booleans: Uint8Array }
  /** Each different text, and for each row the place of its text. */
  | { texts: string[]; places: Uint32Array }
  /** As many `true`, or as many row names r000000001, r000000002… */
  | { present: number }
  | { rows: number }
  /** A list that the receiver has: the one at this place in the datasets that both sides know. */
  | { known: number }
  | { list: unknown[] };

export type PackedDataset = Omit<CanonicalDataset, "rowIds" | "columns"> & {
  rowIds: PackedList;
  columns: Array<{ meta: ColumnData["meta"]; valid: PackedList; values: PackedList }>;
};

/** Above this number of different texts, a list is sent as it is: finding the equal ones would cost more than it gains. */
const MANY_TEXTS = 65_536;

function packTexts(list: readonly string[]): PackedList {
  const places = new Uint32Array(list.length);
  const at = new Map<string, number>();
  for (let i = 0; i < list.length; i++) {
    let place = at.get(list[i]!);
    if (place === undefined) {
      if (at.size === MANY_TEXTS) return { list: list as unknown[] };
      place = at.size;
      at.set(list[i]!, place);
    }
    places[i] = place;
  }
  return { texts: [...at.keys()], places };
}

function packList(list: readonly unknown[]): PackedList {
  const all = (type: string) => list.every((v) => typeof v === type);
  switch (typeof list[0]) {
    case "number":
      return all("number") ? { numbers: Float64Array.from(list as number[]) } : { list: list as unknown[] };
    case "bigint":
      return list.every((v) => typeof v === "bigint" && BigInt.asIntN(64, v) === v) ? { integers: BigInt64Array.from(list as bigint[]) } : { list: list as unknown[] };
    case "boolean":
      if (!all("boolean")) return { list: list as unknown[] };
      return list.includes(false) ? { booleans: Uint8Array.from(list as boolean[], Number) } : { present: list.length };
    case "string":
      if (!all("string")) return { list: list as unknown[] };
      return list.every((v, i) => v === formatRowId(i)) ? { rows: list.length } : packTexts(list as string[]);
    default:
      return { list: list as unknown[] };
  }
}

function unpackList(p: PackedList): unknown[] {
  if ("numbers" in p) return Array.from(p.numbers);
  if ("integers" in p) return shareEqual(Array.from(p.integers));
  if ("booleans" in p) return Array.from(p.booleans, (v) => v === 1);
  if ("texts" in p) return Array.from(p.places, (place) => p.texts[place]!);
  if ("present" in p) return allPresent(p.present);
  if ("rows" in p) return Array.from({ length: p.rows }, (_, i) => formatRowId(i));
  if ("known" in p) throw new Error("A list of a dataset that this side does not have.");
  return p.list;
}

/** The lists of the datasets that both sides know, in the same order on both sides. */
const listsOf = (datasets: readonly CanonicalDataset[]): unknown[][] => datasets.flatMap((d) => [d.rowIds, ...d.columns.flatMap((c) => [c.valid, c.values as unknown[]])]);

/** A function that packs datasets. A list that several of them share is packed, and will be unpacked, once. */
export function packer(known: readonly CanonicalDataset[] = []): (ds: CanonicalDataset) => PackedDataset {
  const done = new Map<unknown[], PackedList>();
  listsOf(known).forEach((list, k) => done.has(list) || done.set(list, { known: k }));
  const pack = (list: unknown[]): PackedList => {
    let p = done.get(list);
    if (!p) done.set(list, (p = packList(list)));
    return p;
  };
  return (ds) => ({ ...ds, rowIds: pack(ds.rowIds), columns: ds.columns.map((c) => ({ meta: c.meta, valid: pack(c.valid), values: pack(c.values as unknown[]) })) });
}

export function unpacker(known: readonly CanonicalDataset[] = []): (p: PackedDataset) => CanonicalDataset {
  const lists = listsOf(known);
  const done = new Map<PackedList, unknown[]>();
  const unpack = (p: PackedList): unknown[] => {
    if ("known" in p && p.known < lists.length) return lists[p.known]!;
    let list = done.get(p);
    if (!list) done.set(p, (list = unpackList(p)));
    return list;
  };
  return (p) => ({ ...p, rowIds: unpack(p.rowIds) as string[], columns: p.columns.map((c) => ({ meta: c.meta, valid: unpack(c.valid) as boolean[], values: unpack(c.values) as ColumnData["values"] })) });
}

/** The result of a script. `inputs`: its datasets, which the program has: the columns that did not change stay there. */
export type PackedRun = Omit<RunResult, "output" | "stepOutputs"> & { output: PackedDataset; stepOutputs: PackedDataset[] };

export function packRun(run: RunResult, inputs: readonly CanonicalDataset[]): PackedRun {
  const pack = packer(inputs);
  return { ...run, output: pack(run.output), stepOutputs: run.stepOutputs.map(pack) };
}

export function unpackRun(run: PackedRun, inputs: readonly CanonicalDataset[]): RunResult {
  const unpack = unpacker(inputs);
  return { ...run, output: unpack(run.output), stepOutputs: run.stepOutputs.map(unpack) };
}

/** A reading, or the bytes that its dataset needs when the program can't hold them. */
export type PackedRead = { needs: number } | { read: TableRead; dataset: PackedDataset | null };

export function packRead(read: TableRead, room: number): PackedRead {
  if (!read.final?.ok) return { read, dataset: null };
  const { dataset } = read.final;
  // A third more than the lists: what Node.js adds while they are made.
  const needs = Math.ceil(listBytes(dataset) * 1.3);
  return needs > room ? { needs } : { read: { ...read, final: { ...read.final, dataset: null as never } }, dataset: packer()(dataset) };
}

export function unpackRead({ read, dataset }: Extract<PackedRead, { read: TableRead }>): TableRead {
  return dataset && read.final?.ok ? { ...read, final: { ...read.final, dataset: unpacker()(dataset) } } : read;
}
