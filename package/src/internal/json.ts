/**
 * Results as plain JSON: typed arrays become arrays, 64-bit integers texts of digits, and the
 * numbers JSON does not have (NaN, Infinity) null.
 */
export function plainJson<T>(v: unknown): T {
  return (v === undefined ? null : JSON.parse(JSON.stringify(v, (_k, x: unknown) => (typeof x === "bigint" ? x.toString() : ArrayBuffer.isView(x) ? Array.from(x as unknown as ArrayLike<number>) : x)))) as T;
}

/** The version of the shapes given by the `toJSON` methods: it changes when a field is renamed or removed. */
export const JSON_FORMAT_VERSION = "1.0.0";
