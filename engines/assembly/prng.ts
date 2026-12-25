/**
 * xoshiro256** (Blackman and Vigna, 2018) with SplitMix64 seeding.
 * Decision register F-13 / F-14. Host Math.random is forbidden.
 *
 * Substreams: one published jump per named stream, in this order:
 * split, sample, model, fold, search, mlp_shuffle, mlp_dropout, mlp_init, bootstrap.
 */

export const STREAM_SPLIT: i32 = 0;
export const STREAM_SAMPLE: i32 = 1;
export const STREAM_MODEL: i32 = 2;
export const STREAM_FOLD: i32 = 3;
export const STREAM_SEARCH: i32 = 4;
export const STREAM_MLP_SHUFFLE: i32 = 5;
export const STREAM_MLP_DROPOUT: i32 = 6;
export const STREAM_MLP_INIT: i32 = 7;
export const STREAM_BOOTSTRAP: i32 = 8;
export const STREAM_COUNT: i32 = 9;

let s0: u64 = 0;
let s1: u64 = 0;
let s2: u64 = 0;
let s3: u64 = 0;
let seeded: bool = false;

// Last seed used so named streams can be re-derived independently.
let lastSeed: u64 = 0;

// Saved positions of the named streams, so that code alternating between two streams (MLP row
// shuffling and dropout) continues each one instead of restarting it (prngUseStream).
const gSaved = new StaticArray<u64>(36);
const gSavedOk = new StaticArray<i32>(9);
let gCurrent: i32 = -1;

function saveCurrent(): void {
  if (gCurrent < 0) return;
  unchecked((gSaved[gCurrent * 4] = s0));
  unchecked((gSaved[gCurrent * 4 + 1] = s1));
  unchecked((gSaved[gCurrent * 4 + 2] = s2));
  unchecked((gSaved[gCurrent * 4 + 3] = s3));
  unchecked((gSavedOk[gCurrent] = 1));
}

@inline
function rotl(x: u64, k: i32): u64 {
  return (x << k) | (x >> (64 - k));
}

/** Standard SplitMix64 step: mutate state, return mixed output. */
function splitmix64Next(state: u64): u64 {
  // Caller passes the already-incremented state value (post += golden ratio).
  let z = state;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
  z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
  return z ^ (z >> 31);
}

function expandSeed(seed: u64): void {
  let sm = seed;
  sm += 0x9e3779b97f4a7c15;
  s0 = splitmix64Next(sm);
  sm += 0x9e3779b97f4a7c15;
  s1 = splitmix64Next(sm);
  sm += 0x9e3779b97f4a7c15;
  s2 = splitmix64Next(sm);
  sm += 0x9e3779b97f4a7c15;
  s3 = splitmix64Next(sm);
  if ((s0 | s1 | s2 | s3) == 0) {
    s0 = 0x9e3779b97f4a7c15;
    s1 = 0xbf58476d1ce4e5b9;
    s2 = 0x94d049bb133111eb;
    s3 = 0x2545f4914f6cdd1d;
  }
}

/** Seed from an unsigned 64-bit integer. Null seeds are rejected by the host. */
export function prngSeed(seed: u64): void {
  lastSeed = seed;
  expandSeed(seed);
  seeded = true;
  for (let i = 0; i < 9; i++) unchecked((gSavedOk[i] = 0));
  gCurrent = -1;
}

export function prngIsSeeded(): bool {
  return seeded;
}

/** Published jump constants for 2^128 steps (Blackman & Vigna). */
const JUMP0: u64 = 0x180ec6d33cfd0aba;
const JUMP1: u64 = 0xd5a61266f0c9392c;
const JUMP2: u64 = 0xa9582618e03fc9aa;
const JUMP3: u64 = 0x39abdc4529b1661c;

export function prngJump(): void {
  let t0: u64 = 0;
  let t1: u64 = 0;
  let t2: u64 = 0;
  let t3: u64 = 0;

  // Unrolled over the four jump words to avoid managed arrays under stub runtime.
  for (let word = 0; word < 4; word++) {
    let mask: u64 = 0;
    if (word == 0) mask = JUMP0;
    else if (word == 1) mask = JUMP1;
    else if (word == 2) mask = JUMP2;
    else mask = JUMP3;

    let bit: u64 = 1;
    for (let b = 0; b < 64; b++) {
      if ((mask & bit) != 0) {
        t0 ^= s0;
        t1 ^= s1;
        t2 ^= s2;
        t3 ^= s3;
      }
      prngNextU64();
      bit <<= 1;
    }
  }
  s0 = t0;
  s1 = t1;
  s2 = t2;
  s3 = t3;
}

/**
 * Derive named substream `streamId` (0..8) from the last seed.
 * Applies `streamId` jumps after a fresh SplitMix64 expansion.
 */
export function prngSelectStream(streamId: i32): i32 {
  if (!seeded) return -1;
  if (streamId < 0 || streamId >= STREAM_COUNT) return -2;
  saveCurrent();
  expandSeed(lastSeed);
  for (let i = 0; i < streamId; i++) {
    prngJump();
  }
  gCurrent = streamId;
  unchecked((gSavedOk[streamId] = 0));
  return 0;
}

/**
 * Continue named stream `streamId` where it was left (start it when first used since the seed).
 * prngSelectStream restarts a stream; this one does not.
 */
export function prngUseStream(streamId: i32): i32 {
  if (!seeded) return -1;
  if (streamId < 0 || streamId >= STREAM_COUNT) return -2;
  if (streamId == gCurrent) return 0;
  saveCurrent();
  if (unchecked(gSavedOk[streamId]) != 0) {
    s0 = unchecked(gSaved[streamId * 4]);
    s1 = unchecked(gSaved[streamId * 4 + 1]);
    s2 = unchecked(gSaved[streamId * 4 + 2]);
    s3 = unchecked(gSaved[streamId * 4 + 3]);
  } else {
    expandSeed(lastSeed);
    for (let i = 0; i < streamId; i++) prngJump();
  }
  gCurrent = streamId;
  return 0;
}

export function prngNextU64(): u64 {
  const result = rotl(s1 * 5, 7) * 9;
  const t = s1 << 17;
  s2 ^= s0;
  s3 ^= s1;
  s1 ^= s2;
  s0 ^= s3;
  s2 ^= t;
  s3 = rotl(s3, 45);
  return result;
}

/** Uniform in [0, 1) using the top 53 bits → binary64. */
export function prngNextF64(): f64 {
  const x = prngNextU64() >> 11; // 53 bits
  return f64(x) * (1.0 / 9007199254740992.0); // 2^53
}

/**
 * Uniform integer in [0, n). Rejects n == 0.
 * Uses rejection sampling to avoid modulo bias.
 */
export function prngNextBounded(n: u64): u64 {
  if (n == 0) return 0;
  const limit = (~0 / n) * n;
  let x: u64 = 0;
  do {
    x = prngNextU64();
  } while (x >= limit);
  return x % n;
}

/** Fisher–Yates shuffle of i32 indices in linear memory (length `n`). */
export function fisherYatesShuffleI32(ptr: usize, n: i32): i32 {
  if (!seeded) return -1;
  if (n < 0) return -2;
  for (let i = n - 1; i > 0; i--) {
    const j = i32(prngNextBounded(u64(i + 1)));
    const a = load<i32>(ptr + usize(i) * 4);
    const b = load<i32>(ptr + usize(j) * 4);
    store<i32>(ptr + usize(i) * 4, b);
    store<i32>(ptr + usize(j) * 4, a);
  }
  return 0;
}

export function prngState0(): u64 {
  return s0;
}
export function prngState1(): u64 {
  return s1;
}
export function prngState2(): u64 {
  return s2;
}
export function prngState3(): u64 {
  return s3;
}

/**
 * Restore xoshiro256** state for pause/resume (F-50).
 * Marks the generator seeded; does not change lastSeed / stream derivation.
 */
export function prngSetState(a: u64, b: u64, c: u64, d: u64): i32 {
  s0 = a;
  s1 = b;
  s2 = c;
  s3 = d;
  seeded = true;
  return 0;
}

/** Words in a full PRNG snapshot: s0..s3, lastSeed, seeded, current stream, then per stream ok + 4 words. */
export const PRNG_SNAPSHOT_WORDS: i32 = 7 + STREAM_COUNT * 5;

export function prngSnapshotWords(): i32 {
  return PRNG_SNAPSHOT_WORDS;
}

/**
 * Write the whole generator (current state, seed, every named stream's saved position) to `out`
 * (u64 × prngSnapshotWords()): pause/resume of a long fit continues every stream exactly.
 */
export function prngSaveAll(out: usize): void {
  store<u64>(out, s0);
  store<u64>(out + 8, s1);
  store<u64>(out + 16, s2);
  store<u64>(out + 24, s3);
  store<u64>(out + 32, lastSeed);
  store<u64>(out + 40, seeded ? 1 : 0);
  store<u64>(out + 48, u64(i64(gCurrent)));
  for (let k = 0; k < STREAM_COUNT; k++) {
    const base = out + usize(7 + k * 5) * 8;
    store<u64>(base, u64(unchecked(gSavedOk[k])));
    for (let w = 0; w < 4; w++) store<u64>(base + usize(1 + w) * 8, unchecked(gSaved[k * 4 + w]));
  }
}

/** Restore a snapshot written by prngSaveAll. */
export function prngLoadAll(inp: usize): i32 {
  const cur = i32(i64(load<u64>(inp + 48)));
  if (cur < -1 || cur >= STREAM_COUNT) return -2;
  s0 = load<u64>(inp);
  s1 = load<u64>(inp + 8);
  s2 = load<u64>(inp + 16);
  s3 = load<u64>(inp + 24);
  lastSeed = load<u64>(inp + 32);
  seeded = load<u64>(inp + 40) != 0;
  gCurrent = cur;
  for (let k = 0; k < STREAM_COUNT; k++) {
    const base = inp + usize(7 + k * 5) * 8;
    unchecked((gSavedOk[k] = i32(load<u64>(base))));
    for (let w = 0; w < 4; w++) unchecked((gSaved[k * 4 + w] = load<u64>(base + usize(1 + w) * 8)));
  }
  return 0;
}
