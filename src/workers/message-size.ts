/** About the memory that a message takes in the thread that receives it, once its datasets are unpacked (dataset-pack.ts). */

/** What one element of a compact list becomes: a place in a list, and the whole numbers that it points to. */
const ELEMENT = (v: ArrayBufferView): number => (v instanceof BigInt64Array ? 32 : 8);
/** How many elements of a long list are looked at. */
const LOOKED_AT = 200;

export function messageBytes(message: unknown): number {
  const counted = new Set<object>();
  const size = (v: unknown): number => {
    if (typeof v === "string") return 24 + v.length;
    if (typeof v === "number" || typeof v === "bigint") return 16;
    if (typeof v !== "object" || v === null || counted.has(v)) return 0;
    counted.add(v);
    if (ArrayBuffer.isView(v)) return "length" in v ? (v.length as number) * ELEMENT(v) : v.byteLength;
    if (Array.isArray(v)) {
      const step = Math.max(1, Math.floor(v.length / LOOKED_AT));
      let bytes = 0;
      let seen = 0;
      for (let i = 0; i < v.length; i += step, seen++) bytes += size(v[i]);
      return 8 * v.length + (seen ? (bytes / seen) * v.length : 0);
    }
    const o = v as Record<string, unknown>;
    const keys = Object.keys(o);
    // Two forms of dataset-pack.ts: a number of `true`, and a number of row names.
    if (keys.length === 1 && typeof o.present === "number") return 8 * o.present;
    if (keys.length === 1 && typeof o.rows === "number") return 48 * o.rows;
    return keys.reduce((sum, k) => sum + 8 + size(o[k]), 24);
  };
  // A third more: what Node.js adds while the lists are made.
  return Math.ceil(size(message) * 1.3);
}
