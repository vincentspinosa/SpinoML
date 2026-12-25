/** Inline text tables for the text-operation suites (the corpus has few text columns). */
import type { Data } from "./ops.shared";

export const TEXT_SETS: Record<string, Data> = {
  words: { w: ["alpha", "Beta", "gamma-delta", "  padded  ", "x", null, "Ωmega", "straße", "東京-大阪", "a,b,c"], n: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] },
  codes: { w: ["ID-001", "ID-042", "XY-7", "id-1000", "ID-", "-42", "", "ID-3-B", null, "Z-99"], n: [10, 20, 30, null, 50, 60, 70, 80, 90, 100] },
  sentences: { w: ["The cat sat.", "Two  spaces", "trailing ", " leading", "MiXeD CaSe", "tab\there", "line\nbreak", "émoji 🎉 ok", "1, 2, 3", null], n: [0.5, -1.25, 3, 4e-7, 5e21, 6, 7, 8, 9, 10] },
};
