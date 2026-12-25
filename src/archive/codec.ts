/**
 * Lossless JSON for archived elements (Plan MVP Improvement §2.4). The session keeps live values
 * (bigint columns, typed arrays in checkpoints, NaN in metrics); plain JSON would change them.
 * Tagged forms: {"$bigint":"12"}, {"$num":"NaN" | "Infinity" | "-Infinity" | "-0"},
 * {"$typed":"Float64Array","base64":"…"} (little-endian bytes), {"$bytes":"…"} for ArrayBuffer.
 */

const TYPED = {
  Int8Array,
  Uint8Array,
  Uint8ClampedArray,
  Int16Array,
  Uint16Array,
  Int32Array,
  Uint32Array,
  Float32Array,
  Float64Array,
  BigInt64Array,
  BigUint64Array,
} as const;
type TypedName = keyof typeof TYPED;

function toBase64(bytes: Uint8Array): string {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}
function fromBase64(b64: string): Uint8Array {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

function encodeValue(v: unknown): unknown {
  if (typeof v === "bigint") return { $bigint: v.toString() };
  if (typeof v === "number") {
    if (Number.isNaN(v)) return { $num: "NaN" };
    if (v === Infinity) return { $num: "Infinity" };
    if (v === -Infinity) return { $num: "-Infinity" };
    if (Object.is(v, -0)) return { $num: "-0" };
    return v;
  }
  if (v instanceof ArrayBuffer) return { $bytes: toBase64(new Uint8Array(v)) };
  if (ArrayBuffer.isView(v) && !(v instanceof DataView)) {
    // By tag, not instanceof: a typed array cloned from another realm (a worker, IndexedDB) is still one.
    const tag = Object.prototype.toString.call(v).slice(8, -1);
    const name = tag in TYPED ? (tag as TypedName) : undefined;
    if (name) return { $typed: name, base64: toBase64(new Uint8Array(v.buffer, v.byteOffset, v.byteLength)) };
  }
  if (Array.isArray(v)) return v.map(encodeValue);
  if (v && typeof v === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, x] of Object.entries(v as Record<string, unknown>)) if (x !== undefined) out[k] = encodeValue(x);
    return out;
  }
  return v;
}

function decodeValue(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(decodeValue);
  if (v && typeof v === "object") {
    const o = v as Record<string, unknown>;
    const keys = Object.keys(o);
    if (keys.length === 1 && typeof o.$bigint === "string") return BigInt(o.$bigint);
    if (keys.length === 1 && typeof o.$num === "string") return o.$num === "-0" ? -0 : Number(o.$num);
    if (keys.length === 1 && typeof o.$bytes === "string") return fromBase64(o.$bytes).buffer;
    if (keys.length === 2 && typeof o.$typed === "string" && typeof o.base64 === "string" && o.$typed in TYPED) {
      const bytes = fromBase64(o.base64);
      const Ctor = TYPED[o.$typed as TypedName];
      return new Ctor(bytes.buffer as ArrayBuffer, 0, bytes.byteLength / Ctor.BYTES_PER_ELEMENT);
    }
    const out: Record<string, unknown> = {};
    for (const [k, x] of Object.entries(o)) out[k] = decodeValue(x);
    return out;
  }
  return v;
}

/** JSON text that restores exactly the same value with `decode`. */
export function encode(v: unknown, pretty = false): string {
  return JSON.stringify(encodeValue(v), null, pretty ? 1 : undefined);
}

export function decode<T = unknown>(text: string): T {
  return decodeValue(JSON.parse(text)) as T;
}
