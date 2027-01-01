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
 * The part of the limit of Node.js that is kept for the objects that were just made: the data can't have it. At most
 * 48 MB with Node.js 22 and 23, and 192 MB since Node.js 24; some versions keep less, and a computer that has little
 * memory too. Only a worker thread says the real size: one is asked when the number counts.
 */
let newObjects = (Number.parseInt(globalThis.process?.versions?.node ?? "0", 10) >= 24 ? 192 : 48) * MB;
let known = false;
export function learnNewObjects({ maxYoungGenerationSizeMb: said }: { maxYoungGenerationSizeMb?: number | undefined }): void {
  if (!said || said <= 0) return;
  // Three equal parts, whose size Node.js rounds up to 1, 2, 4, 8… MB. It says the size before that, which is lower when
  // the computer has less than 4 GB (186 for 192), on every system.
  newObjects = 3 * 2 ** Math.ceil(Math.log2(said / 3)) * MB;
  known = true;
}
if (threads && !threads.isMainThread) learnNewObjects(threads.resourceLimits);

/** Asks an empty thread, which has the same part as the program. Once, and the program waits for it: 10 to 30 ms. */
function askNewObjects(): void {
  if (known || !threads) return;
  known = true; // Without an answer, the most that Node.js keeps stays.
  const said = new Int32Array(new SharedArrayBuffer(4));
  try {
    const thread = new threads.Worker(
      `const t = require("node:worker_threads");
      Atomics.store(t.workerData, 0, t.resourceLimits.maxYoungGenerationSizeMb * 1000);
      Atomics.notify(t.workerData, 0);`,
      { eval: true, execArgv: [], workerData: said },
    );
    thread.on("error", () => {});
    thread.unref();
    Atomics.wait(said, 0, 0, 1000);
  } catch {
    // Node.js can be started without the right to make threads.
  }
  learnNewObjects({ maxYoungGenerationSizeMb: said[0]! / 1000 });
}

const dataLimit = (): number => Math.max(0, v8!.getHeapStatistics().heap_size_limit - newObjects);

/** What the lists of this thread may take, as Node.js was started. */
export function threadLimit(): number {
  if (!v8) return Number.POSITIVE_INFINITY;
  askNewObjects();
  return dataLimit();
}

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
  const left = () => Math.max(0, dataLimit() - MARGIN - v8.getHeapStatistics().used_heap_size);
  if (left() < wanted) askNewObjects();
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
