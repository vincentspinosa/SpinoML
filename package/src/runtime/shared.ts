/**
 * Models and datasets the worker threads keep: each is sent to a worker once, then named by a key (a dataset: by its
 * fingerprint). One that the program no longer uses is freed in the workers too.
 */
const KEYS = new WeakMap<object, string>();
/** The name that the program gave to each dataset, for the messages. */
export const datasetNames = new WeakMap<object, string>();

const onFree = new Set<(key: string) => void>();
const registry = new FinalizationRegistry<string>((key) => {
  for (const f of onFree) f(key);
});
let next = 1;

/** The key of an object sent to the workers (always the same for the same object). */
export function sharedKey(v: object): string {
  let k = KEYS.get(v);
  if (!k) {
    k = `m${next++}`;
    KEYS.set(v, k);
    registry.register(v, k);
  }
  return k;
}

/** Called with the key of each object the program no longer uses; returns how to stop. */
export function whenFreed(f: (key: string) => void): () => void {
  onFree.add(f);
  return () => onFree.delete(f);
}
