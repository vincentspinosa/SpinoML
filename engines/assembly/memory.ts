/**
 * Linear-memory helpers for unmanaged f64 buffers.
 * Host allocates with __new / manual growth; kernels own their output buffers.
 */

@inline
export function f64Load(ptr: usize, index: i32): f64 {
  return load<f64>(ptr + usize(index) * 8);
}

@inline
export function f64Store(ptr: usize, index: i32, value: f64): void {
  store<f64>(ptr + usize(index) * 8, value);
}

@inline
export function i32Load(ptr: usize, index: i32): i32 {
  return load<i32>(ptr + usize(index) * 4);
}

@inline
export function i32Store(ptr: usize, index: i32, value: i32): void {
  store<i32>(ptr + usize(index) * 4, value);
}

/** Float32 load — used only for libsvm Qfloat Gram cache (A-SH SMO exception). */
@inline
export function f32Load(ptr: usize, index: i32): f32 {
  return load<f32>(ptr + usize(index) * 4);
}

/** Float32 store — used only for libsvm Qfloat Gram cache (A-SH SMO exception). */
@inline
export function f32Store(ptr: usize, index: i32, value: f32): void {
  store<f32>(ptr + usize(index) * 4, value);
}

// Host arena: a bump allocator above the memory in use when the host first allocates (the stub
// runtime allocates only at start, so the regions never overlap). Allocations are 16-byte
// aligned and packed; memory grows only when the arena is full. heapMark / heapReset release
// temporary buffers (the host resets after work whose results it has copied out).
let gArenaBase: usize = 0;
let gArenaTop: usize = 0;

function arenaInit(): void {
  if (gArenaBase == 0) {
    gArenaBase = usize(memory.size()) << 16;
    gArenaTop = gArenaBase;
  }
}

/** Allocate `byteLength` bytes of zeroed linear memory; returns pointer or 0. */
export function allocBytes(byteLength: i32): usize {
  if (byteLength <= 0) return 0;
  arenaInit();
  const ptr = (gArenaTop + 15) & ~usize(15);
  const end = ptr + usize(byteLength);
  const have = usize(memory.size()) << 16;
  if (end > have) {
    const pages = i32((end - have + 0xffff) >>> 16);
    if (memory.grow(pages) < 0) return 0;
  }
  memory.fill(ptr, 0, byteLength);
  gArenaTop = end;
  return ptr;
}

/** Current arena top: pass it to heapReset to free every allocation made after this call. */
export function heapMark(): usize {
  arenaInit();
  return gArenaTop;
}

/** Free every host allocation made after `mark` (from heapMark). */
export function heapReset(mark: usize): void {
  if (mark >= gArenaBase && mark <= gArenaTop) gArenaTop = mark;
}
