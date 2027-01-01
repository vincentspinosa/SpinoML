/** Equal values kept once: the whole numbers, the texts and the days of a column. */

/** How many different values of a column are remembered. */
const SHARED_VALUES = 65_536;

/** The same list, where equal values are one object in memory. */
export function shareEqual<T>(values: readonly T[]): T[] {
  const known = new Map<T, T>();
  return values.map((v) => {
    const same = known.get(v);
    if (same !== undefined) return same;
    if (known.size < SHARED_VALUES) known.set(v, v);
    return v;
  });
}

/** The list "this cell is present" of the columns without a missing value. Several columns share it, so it is locked. */
export const allPresent = (rows: number): boolean[] => Object.freeze(new Array<boolean>(rows).fill(true)) as boolean[];
