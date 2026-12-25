/**
 * Progress and cancellation for long engine work (engines plan 6.8). The engine stays
 * synchronous: long fits run in chunks (trees, boosting stages, epochs) and call back between
 * chunks; `isCancelled` is read there (in a Web Worker it can read a shared flag).
 */
/** Values a long fit can report between chunks (the MLP's loss history so far). */
export interface FitProgressDetail {
  loss?: number[];
}

export interface FitProgress {
  onProgress?: (done: number, total: number, detail?: FitProgressDetail) => void;
  isCancelled?: () => boolean;
  /** Pause / resume of long fits (MLP): see ResumeSession. */
  resume?: ResumeSession;
}

/**
 * Pause / resume of the long fits of one run (MLP training, engines plan F-50 / MVP D10). The run
 * numbers its long fits in order (folds, then the final fit); a checkpoint keeps the finished ones
 * (replayed, not retrained) and the full state of the one in progress at its last chunk boundary.
 */
export interface ResumeSession {
  /** Also stop at every multiple of this many epochs (0 or absent: only the usual boundaries). */
  every?: number;
  /** Number of the next long fit in this run (0, 1, …). */
  begin(): number;
  /** Result of fit `i` kept in the checkpoint, if it had finished. */
  finished(i: number): unknown;
  /** State of fit `i` at a chunk boundary, to continue from. */
  partial(i: number): unknown;
  /** Fit `i` reached a chunk boundary: its full state. */
  onChunk(i: number, state: unknown): void;
  /** Fit `i` finished. */
  onFinished(i: number, result: unknown): void;
}

export class CancelledError extends Error {
  constructor(message = "Cancelled.") {
    super(message);
    this.name = "CancelledError";
  }
}

/** Chunk end points 1..total in about `parts` equal chunks (at least one unit each). */
export function chunkEnds(total: number, parts = 20, every = 0): number[] {
  const size = Math.max(1, Math.ceil(total / parts));
  const ends = new Set<number>();
  for (let e = size; e < total; e += size) ends.add(e);
  // Extra boundaries at every multiple of `every` (checkpoint files at exact epochs).
  if (every > 0) for (let e = every; e < total; e += every) ends.add(e);
  ends.add(total);
  return [...ends].sort((a, b) => a - b);
}

/** Report progress, then throw CancelledError when cancellation was requested. */
export function checkpoint(p: FitProgress | undefined, done: number, total: number, detail?: FitProgressDetail): void {
  if (!p) return;
  p.onProgress?.(done, total, detail);
  if (p.isCancelled?.()) throw new CancelledError();
}
