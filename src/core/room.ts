/**
 * The memory that the lists of this thread can still take. A list that goes far over the limit of Node.js stops the
 * whole program, even when it is made in a worker thread: its room is checked before, and the lack of it is an
 * ordinary error. Outside Node.js, nothing is checked.
 */
const MB = 1024 ** 2;
const node = globalThis.process?.getBuiltinModule;
const v8 = node?.("node:v8");
const threads = node?.("node:worker_threads");

/**
 * The part of the limit of Node.js that is kept for the objects that were just made: the data can't have it. 48 MB
 * with Node.js 22 and 23, 192 MB with Node.js 24, and less on a computer that has little memory. Only a running worker
 * thread says it: until one runs, the most that these versions keep.
 */
let newObjects = (Number.parseInt(globalThis.process?.versions?.node ?? "0", 10) >= 24 ? 192 : 48) * MB;
export function learnNewObjects({ maxYoungGenerationSizeMb }: { maxYoungGenerationSizeMb?: number | undefined }): void {
  // Three equal parts, whose size Node.js rounds up to 1, 2, 4, 8… MB. It says the size before that, which is lower when
  // the computer has less than 4 GB (186 for 192), on every system; -1 while the thread starts.
  if (maxYoungGenerationSizeMb && maxYoungGenerationSizeMb > 0) newObjects = 3 * 2 ** Math.ceil(Math.log2(maxYoungGenerationSizeMb / 3)) * MB;
}
if (threads && !threads.isMainThread) learnNewObjects(threads.resourceLimits);

/** What the lists of this thread may take, as Node.js was started. */
export const threadLimit = (): number => (v8 ? Math.max(0, v8.getHeapStatistics().heap_size_limit - newObjects) : Number.POSITIVE_INFINITY);

/** Never filled completely: Node.js needs some room to work. */
const MARGIN = 16 * MB;

/** The last cleaning: when it ended, how long it took, and whether it came at once after another one. */
let cleaned = { at: Number.NEGATIVE_INFINITY, took: 0, again: false };

/**
 * The bytes that this thread can still hold. When `wanted` bytes do not fit, what is no longer used is freed first:
 * twice at once at most, and then after four times the duration of the last cleaning.
 */
export function memoryLeft(wanted: number): number {
  if (!v8) return Number.POSITIVE_INFINITY;
  const left = () => Math.max(0, threadLimit() - MARGIN - v8.getHeapStatistics().used_heap_size);
  const start = performance.now();
  const rested = start - cleaned.at > 4 * cleaned.took;
  if (left() < wanted && (rested || !cleaned.again)) {
    clean();
    const end = performance.now();
    cleaned = { at: end, took: end - start, again: !rested };
  }
  return left();
}

/** Node.js stops a program after four cleanings in a row that free too little: this one must not be the fourth. */
function clean(): void {
  v8!.setFlagsFromString("--expose-gc");
  v8!.setFlagsFromString("--no-detect-ineffective-gcs-near-heap-limit");
  (node!("node:vm").runInNewContext("gc") as () => void)();
  v8!.setFlagsFromString("--detect-ineffective-gcs-near-heap-limit");
}

/** Lists of fewer bytes than this can't go far over the limit. */
const LARGE_LIST = 8 * MB;

/** Before a list of `bytes`: an error if there is no room for it. */
export function needRoom(bytes: number): void {
  if (bytes > LARGE_LIST && memoryLeft(bytes) < bytes) throw new RangeError(`Out of memory: a list of ${Math.round(bytes / MB)} MB.`);
}
