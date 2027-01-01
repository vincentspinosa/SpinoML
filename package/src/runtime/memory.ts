/** The memory that SpinoML may use, and the error that says that the data need more. */
import os from "node:os";
import v8 from "node:v8";
import vm from "node:vm";
import type { ResourceLimits } from "node:worker_threads";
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

/**
 * The part of the limit of Node.js that is kept for the objects that were just made: the data can't have it. 48 MB
 * with Node.js 22, 192 MB with Node.js 24. Only a running worker thread says it: until one runs, what these versions have.
 */
let newObjects = (Number.parseInt(process.versions.node, 10) >= 23 ? 192 : 48) * MB;
export function learnNewObjects({ maxYoungGenerationSizeMb }: ResourceLimits): void {
  // Node.js says 46.5 for 48, and 186 for 192; -1 while the thread starts.
  if (maxYoungGenerationSizeMb && maxYoungGenerationSizeMb > 0) newObjects = Math.ceil((maxYoungGenerationSizeMb * 32) / 31) * MB;
}

/** What the lists of a thread may take, as Node.js was started. */
const nodeLimit = (): number => Math.max(0, v8.getHeapStatistics().heap_size_limit - newObjects);

/** The developer chose the memory of Node.js: every thread then has this limit, whatever it asks for. */
const chosen = (): boolean => /--max[-_](old[-_]space|heap)[-_]size/.test([...process.execArgv, process.env.NODE_OPTIONS ?? ""].join(" "));

/** The limit of the thread that reads a large file: half of the memory of the computer, if Node.js allows less by default. */
export const readerMemory = (): number => (chosen() ? nodeLimit() : Math.max(nodeLimit(), computerMemory() / 2));

/** Never filled completely: Node.js needs some room to work. */
const MARGIN = 16 * MB;

let cleaned = Number.NEGATIVE_INFINITY;

/**
 * The bytes that this thread can still hold. When `wanted` bytes do not fit, what is no longer used is freed first:
 * once per second at most, because Node.js stops a program that cleans its memory again and again near its limit.
 */
export function memoryLeft(wanted: number): number {
  const left = () => {
    return Math.max(0, nodeLimit() - MARGIN - v8.getHeapStatistics().used_heap_size);
  };
  if (left() < wanted && performance.now() - cleaned > 1000) {
    v8.setFlagsFromString("--expose-gc");
    (vm.runInNewContext("gc") as () => void)();
    cleaned = performance.now();
  }
  return left();
}

/** An error that says that there is not enough memory, in a worker thread or for one list or text. */
export function isMemoryError(err: unknown): boolean {
  const e = err as { code?: unknown; message?: unknown; cause?: unknown } | null | undefined;
  if (!e || typeof e !== "object") return false;
  return e.code === "ERR_WORKER_OUT_OF_MEMORY" || /^(Invalid (array|string) length|(Map|Set) maximum size exceeded|Array buffer allocation failed|.*(out of memory|memory limit))/i.test(String(e.message)) || isMemoryError(e.cause);
}

/** "9.6 GB" and "4.0 GB", or "33 MB" and "5 MB" for small ones: two sizes, with the decimals that tell them apart. */
function sizes(...bytes: number[]): string[] {
  if (Math.min(...bytes) < 0.1 * GB) return bytes.map((b) => `${Math.round(b / MB)} MB`);
  const at = (digits: number) => bytes.map((b) => `${(b / GB).toFixed(digits)} GB`);
  return new Set(at(1)).size === bytes.length ? at(1) : at(2);
}

/** `dataset` needs about `required` bytes, more than the `available` ones. `cause`: the failure, when it was tried. */
export function notEnoughMemory(dataset: string, required: number, available: number, cause?: unknown): MemoryLimitError {
  // What failed needs more than what there was, even if the estimate says less.
  const needs = Math.max(required, available * 1.05);
  const [x, y] = sizes(needs, available);
  const megabytes = Math.ceil((needs * 1.2) / 1048576 / 1000) * 1000;
  const how = megabytes * 1048576 < computerMemory() * 0.9 ? `Start Node.js with more memory: node --max-old-space-size=${megabytes} app.js` : "Use a computer with more memory, or split the file into smaller ones.";
  return new MemoryLimitError(`The dataset '${dataset}' requires about ${x} of memory, exceeding the ${y} available. ${how}`, { dataset, requiredBytes: Math.round(needs), availableBytes: Math.round(available) }, cause === undefined ? undefined : { cause });
}

/** More characters than a text can hold: more memory would not help. */
export function textTooLong(dataset: string, bytes: number): MemoryLimitError {
  const [x, y] = sizes(bytes, LONGEST_TEXT);
  return new MemoryLimitError(`The dataset '${dataset}' (${x}) is too large: Node.js can't hold a text of more than ${y}. Split the file into smaller ones.`, { dataset, requiredBytes: bytes, availableBytes: LONGEST_TEXT });
}
