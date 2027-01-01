/**
 * The reading of a file. A large one is read in a thread of its own: the program keeps answering, and if the
 * memory is not enough, this thread stops and the program gets an error. In the program itself, Node.js would stop
 * everything, and nothing can prevent it.
 */
import { stat } from "node:fs/promises";
import path from "node:path";
import { unpackRead, type PackedRead } from "../../../src/workers/dataset-pack";
import { readTable, type ReadingOptions, type TableRead } from "../../../src/workflow/import";
import { MemoryLimitError } from "../internal/errors";
import { memoryLeft } from "../../../src/core/room";
import { LONGEST_TEXT, notEnoughMemory, readerMemory, textTooLong } from "../runtime/memory";
import { Pool } from "../runtime/pool";

/** Files of more bytes than this are read in a thread. */
const LARGE = 5_000_000;
/** The text at the start of a file that tells how many cells it has. */
const SAMPLE = 1_000_000;

/**
 * About the memory that a reading takes: measured on files of each type of column, 25 bytes for each cell and 6.2
 * for each byte of the file. Too high for long texts and repeated ones (up to 2.5 times).
 */
function readingBytes(bytes: Uint8Array): number {
  const counts = new Map([10, 44, 59, 9, 124].map((c) => [c, 0])); // A line break, then , ; tab |
  const sample = bytes.subarray(0, SAMPLE);
  for (const b of sample) if (counts.has(b)) counts.set(b, counts.get(b)! + 1);
  const [lines, ...separators] = [...counts.values()];
  const cells = ((lines! + Math.max(...separators)) / Math.max(1, sample.length)) * bytes.length;
  return 25 * cells + 6.2 * bytes.length;
}

/** A file so large that its text can't be held, whatever the encoding (3 bytes for a character at most): not even opened. */
export async function refuseTooLong(file: string): Promise<void> {
  const size = (await stat(file).catch(() => null))?.size ?? 0; // No file: the reading says it.
  if (size > 3 * LONGEST_TEXT) throw textTooLong(path.basename(file), size);
}

/** One large file at a time: two readings at once could take the memory of the whole computer. */
let last: Promise<unknown> = Promise.resolve();

export async function readFile(bytes: Uint8Array, options: ReadingOptions, id: string, name: string): Promise<TableRead> {
  const needs = readingBytes(bytes);
  if (bytes.length < LARGE && memoryLeft(needs) > needs) return readTable(bytes, options, id);
  const turn = last.then(() => readApart(bytes, options, id, name, needs));
  last = turn.catch(() => {});
  return turn;
}

/** In a thread of its own. `needs`: about the memory that it takes. */
export async function readApart(bytes: Uint8Array, { settings, raggedPolicy, overrides, numeric }: ReadingOptions, id: string, name: string, needs = readingBytes(bytes)): Promise<TableRead> {
  const options = { settings, raggedPolicy, overrides, numeric };
  const memory = readerMemory();
  // Three times less than the estimate would not be enough: refused at once, and not after minutes of work.
  if (needs / 3 > memory) throw notEnoughMemory(name, needs, memory);
  let reader: Pool | undefined;
  try {
    // Where no thread can start, or is allowed to, the file is read here, as a small one.
    try {
      reader = new Pool({ workers: 1, maxJobsPerWorker: null, memory });
      await reader.ready();
    } catch {
      return await readTable(bytes, options, id);
    }
    const read = unpackRead(await reader.submit<PackedRead>("table.read", { bytes, options, id }, { name }).promise);
    if (!read.ok && read.errors.some((e) => /longer than 0x1fffffe8 characters/.test(e))) throw textTooLong(name, bytes.length);
    return read;
  } catch (err) {
    // The thread itself lacked memory: the size of the file tells how much it needs.
    throw !(err instanceof MemoryLimitError) ? err : err.cause ? notEnoughMemory(name, needs, memory, { cause: err.cause }) : err;
  } finally {
    await reader?.close();
  }
}
