/**
 * sklearn libsvm/liblinear newrand: std::mt19937 + tweaked Lemire bounded int.
 * Used only for Platt 5-fold CV shuffle (and matching sklearn SVC probability).
 * Reference: sklearn/svm/src/newrand/newrand.h
 */

const N: i32 = 624;
const M: i32 = 397;
const MATRIX_A: u32 = 0x9908b0df;
const UPPER_MASK: u32 = 0x80000000;
const LOWER_MASK: u32 = 0x7fffffff;

const mt = new StaticArray<u32>(N);
let mti: i32 = N + 1;

/** Seed mt19937 (std::mt19937::seed). */
export function newrandSetSeed(seed: u32): void {
  unchecked(mt[0] = seed);
  for (let i: i32 = 1; i < N; i++) {
    const prev = unchecked(mt[i - 1]);
    unchecked(mt[i] = u32(1812433253) * (prev ^ (prev >> 30)) + u32(i));
  }
  mti = N;
}

function mtRand(): u32 {
  let y: u32;
  if (mti >= N) {
    let kk: i32 = 0;
    for (; kk < N - M; kk++) {
      y =
        (unchecked(mt[kk]) & UPPER_MASK) | (unchecked(mt[kk + 1]) & LOWER_MASK);
      unchecked(
        mt[kk] = unchecked(mt[kk + M]) ^ (y >> 1) ^ (y & 1 ? MATRIX_A : 0),
      );
    }
    for (; kk < N - 1; kk++) {
      y =
        (unchecked(mt[kk]) & UPPER_MASK) | (unchecked(mt[kk + 1]) & LOWER_MASK);
      unchecked(
        mt[kk] =
          unchecked(mt[kk + (M - N)]) ^ (y >> 1) ^ (y & 1 ? MATRIX_A : 0),
      );
    }
    y = (unchecked(mt[N - 1]) & UPPER_MASK) | (unchecked(mt[0]) & LOWER_MASK);
    unchecked(
      mt[N - 1] = unchecked(mt[M - 1]) ^ (y >> 1) ^ (y & 1 ? MATRIX_A : 0),
    );
    mti = 0;
  }
  y = unchecked(mt[mti++]);
  y ^= y >> 11;
  y ^= (y << 7) & 0x9d2c5680;
  y ^= (y << 15) & 0xefc60000;
  y ^= y >> 18;
  return y;
}

/** Lemire post-processor: uniform in [0, range). */
export function newrandBounded(range: u32): u32 {
  if (range == 0) return 0;
  let x = mtRand();
  let m = u64(x) * u64(range);
  let l = u32(m);
  if (l < range) {
    let t: u32 = u32(0) - range; // uint32 -range
    if (t >= range) {
      t -= range;
      if (t >= range) t = t % range;
    }
    while (l < t) {
      x = mtRand();
      m = u64(x) * u64(range);
      l = u32(m);
    }
  }
  return u32(m >> 32);
}

/** Fisher–Yates on i32 indices using newrand (libsvm Platt CV shuffle). */
export function newrandShuffleI32(ptr: usize, n: i32): i32 {
  if (n < 0) return 1;
  for (let i: i32 = 0; i < n; i++) {
    const rem = u32(n - i);
    const j = i + i32(newrandBounded(rem));
    const a = load<i32>(ptr + usize(i) * 4);
    const b = load<i32>(ptr + usize(j) * 4);
    store<i32>(ptr + usize(i) * 4, b);
    store<i32>(ptr + usize(j) * 4, a);
  }
  return 0;
}
