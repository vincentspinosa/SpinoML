/** split_group against whole groups by exact largest-remainder group counts (Proving scientific accuracy §3.5): no group on both sides; unshuffled, the first groups (order of appearance) train; shuffled, the group counts (which groups depends on the generator). Harness: ./splits.shared.ts; reference: reference/preprocessing/splits.py. */
import { splitSuite } from "./splits.shared";
import { corpusData } from "../ops.shared";

const P = (groupColumn: string, test: number, shuffle: boolean) => ({ groupColumn, test, shuffle, seed: "3" });

splitSuite({
  op: "split_group",
  reference: "sklearn.model_selection.GroupShuffleSplit semantics: whole groups, group counts by largest remainder (exact)",
  corpus: [
    ...[["iris", "target"], ["wine", "target"], ["edge_categories", "cat"], ["diabetes", "sex"]].flatMap(([corpus, g]) => [0.2, 0.5].flatMap((t) => [false, true].map((shuffle) => ({ name: `${corpus} by ${g}, test ${t}${shuffle ? ", shuffled" : ""}`, corpus: corpus!, params: P(g!, t, shuffle), compare: (shuffle ? "groups" : "groups+membership") as "groups" | "groups+membership" })))).filter((c) => Object.values(corpusData(c.corpus)).length > 0),
  ],
  edge: [
    { name: "a missing group key → refused", data: { g: ["a", "a", "b", null, "c", "c", null, "d"] }, params: P("g", 0.25, false), compare: "groups", refuse: /missing/i },
    { name: "one row per group", data: { g: ["a", "b", "c", "d", "e"] }, params: P("g", 0.4, false), compare: "groups+membership" },
    { name: "interleaved groups", data: { g: ["a", "b", "a", "c", "b", "a", "c", "d"] }, params: P("g", 0.25, false), compare: "groups+membership" },
  ],
  fuzz: { seed: 9343, count: 150, make: (r) => { const n = 2 + Math.floor(r() * 80); const k = 2 + Math.floor(r() * 12); return { name: "", data: { g: Array.from({ length: n }, () => `g${Math.floor(r() * k)}`) }, params: P("g", 0.1 + Math.round(r() * 70) / 100, r() < 0.5), compare: "groups" }; } },
});
