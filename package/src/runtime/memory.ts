/** The memory that SpinoML may use, and the error that says that the data need more. */
import os from "node:os";
import { memoryLeft, threadLimit } from "../../../src/core/room";
import { MemoryLimitError } from "../internal/errors";

const MB = 1024 ** 2;
const GB = 1024 ** 3;

/** The longest text that Node.js can hold, in characters. A file is read as one text. */
export const LONGEST_TEXT = 536_870_888;

/** The memory of the computer, or of its container. */
function computerMemory(): number {
  const all = os.totalmem();
  const limit = process.constrainedMemory();
  return limit > 0 && limit < all ? limit : all;
}

/** The developer chose the memory of Node.js: every thread then has this limit, whatever it asks for. */
const chosen = (): boolean => /--max[-_](old[-_]space|heap)[-_]size/.test([...process.execArgv, process.env.NODE_OPTIONS ?? ""].join(" "));

/** The limit of the thread that reads a large file: half of the memory of the computer, if Node.js allows less by default. */
export const readerMemory = (): number => (chosen() ? threadLimit() : Math.max(threadLimit(), computerMemory() / 2));

/** An error that says that there is not enough memory, in a worker thread or for one list or text. */
export function isMemoryError(err: unknown): boolean {
  const e = err as { code?: unknown; message?: unknown; cause?: unknown } | null | undefined;
  if (!e || typeof e !== "object") return false;
  return e.code === "ERR_WORKER_OUT_OF_MEMORY" || /^(Invalid (array|string) length|(Map|Set) maximum size exceeded|Array buffer allocation failed|.*(out of memory|memory limit))/i.test(String(e.message)) || isMemoryError(e.cause);
}

/** "9.6 GB", or "345 MB" below 1 GB: sizes with the decimals that tell them apart. */
function sizes(...bytes: number[]): string[] {
  const at = (digits: number) => bytes.map((b) => (b < GB ? `${Math.round(b / MB)} MB` : `${(b / GB).toFixed(digits)} GB`));
  return new Set(at(1)).size === bytes.length ? at(1) : at(2);
}

/** More memory for Node.js when the computer has it. */
function whatToDo(bytes: number, other: string): string {
  const megabytes = Math.ceil(bytes / MB / 1000) * 1000;
  return megabytes * MB < computerMemory() * 0.9 ? `Start Node.js with more memory: node --max-old-space-size=${megabytes} app.js` : `Use a computer with more memory, or ${other}.`;
}

/** A computation that stopped in its thread for lack of memory: how much it needs is not known, only that it is more. */
export function computationTooLarge(dataset: string, cause: unknown): MemoryLimitError {
  const available = threadLimit();
  const [y] = sizes(available);
  return new MemoryLimitError(`The computation on the dataset '${dataset}' requires more than the ${y} of memory available. ${whatToDo(available * 2, "use fewer rows or columns")}`, { dataset, requiredBytes: available, availableBytes: available }, { cause });
}

/** The engine's own message when its memory can't grow (src/engine/memory.ts). */
export const isEngineFull = (message: string | null): boolean => !!message?.startsWith("Wasm linear memory allocation failed");

/** The engine holds 4 GB at most (32-bit WebAssembly), whatever the computer. */
export function engineTooSmall(dataset: string, cause: unknown): MemoryLimitError {
  return new MemoryLimitError(`The computation on the dataset '${dataset}' requires more memory than the engine of SpinoML can have (4.0 GB at most). Use fewer rows or columns, or a smaller model: a forest takes less memory with fewer trees, or with maxDepth, minSamplesLeaf or maxLeafNodes.`, { dataset, requiredBytes: 4 * GB, availableBytes: 4 * GB }, { cause });
}

/**
 * About the memory that each work takes in the program, in bytes for each value (rows × columns), besides the
 * dataset: measured on 1 million values of every ordinary type.
 */
const WORK = {
  rows: [40, "Giving the rows of the dataset"],
  csv: [45, "Writing the dataset"],
  split: [45, "Splitting the dataset"],
  profile: [35, "The profile of the dataset"],
  fixData: [170, "Repairing the dataset"],
  asWritten: [85, "The dataset"],
  fromRows: [95, "The dataset"],
} as const;

/** Before such a work: an error if the memory is not there, because Node.js would stop the program. */
export function checkRoom(dataset: string, work: keyof typeof WORK, values: number): void {
  const [each, what] = WORK[work];
  const bytes = each * values;
  if (bytes < MB) return;
  const left = memoryLeft(bytes);
  if (left < bytes) throw notEnoughMemory(dataset, bytes, left, { what });
}

/** `what` (the dataset, or a work on it) needs about `required` bytes, more than the `available` ones. `cause`: the failure, when it was tried. */
export function notEnoughMemory(dataset: string, required: number, available: number, { what = "The dataset", cause }: { what?: string; cause?: unknown } = {}): MemoryLimitError {
  // What failed needs more than what there was, even if the estimate says less.
  const needs = Math.max(required, available * 1.05);
  const [x, y] = sizes(needs, available);
  // What the program uses already, and what it needs.
  const limit = threadLimit() - Math.min(available, threadLimit()) + needs * 1.2;
  return new MemoryLimitError(`${what} '${dataset}' requires about ${x} of memory, exceeding the ${y} available. ${whatToDo(limit, "split the file into smaller ones")}`, { dataset, requiredBytes: Math.round(needs), availableBytes: Math.round(available) }, cause === undefined ? undefined : { cause });
}

/** What `write` returns, or a clear error when it is longer than a text can be. */
export function writeText(what: string, dataset: string | null, advice: string, write: () => string): string {
  try {
    return write();
  } catch (cause) {
    if (!/^Invalid string length/.test(String((cause as Error | null)?.message))) throw cause;
    throw new MemoryLimitError(`${what} is too large for a file: Node.js can't hold a text of more than ${sizes(LONGEST_TEXT)[0]}. ${advice}`, { ...(dataset === null ? {} : { dataset }), requiredBytes: LONGEST_TEXT, availableBytes: LONGEST_TEXT }, { cause });
  }
}

/** More characters than a text can hold: more memory would not help. */
export function textTooLong(dataset: string, bytes: number): MemoryLimitError {
  const [x, y] = sizes(bytes, LONGEST_TEXT);
  return new MemoryLimitError(`The dataset '${dataset}' (${x}) is too large: Node.js can't hold a text of more than ${y}. Split the file into smaller ones.`, { dataset, requiredBytes: bytes, availableBytes: LONGEST_TEXT });
}
