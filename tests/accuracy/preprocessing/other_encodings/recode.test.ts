/** recode against dict mapping (unmapped values kept) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops.py. */
import { opSuite, randomTexts } from "../ops.shared";
import { TEXT_SETS } from "../text.fixtures";

opSuite({
  op: "recode",
  reference: "dict mapping (unmapped values kept)",
  corpus: [
    { name: "merge rare levels", corpus: "edge_categories", columns: ["cat"], params: { mapping: ["rare_a=>rare", "rare_b=>rare", "rare_c=>rare"] } },
    { name: "rename every level", corpus: "edge_categories", columns: ["cat"], params: { mapping: ["common=>C", "frequent=>F", "rare_a=>R", "rare_b=>R", "rare_c=>R"] } },
    { name: "unseen levels kept", corpus: "edge_categories_unseen", columns: ["cat"], params: { mapping: ["common=>C"] } },
    { name: "empty mapping", corpus: "edge_categories", columns: ["cat"], params: { mapping: [] } },
    ...Object.keys(TEXT_SETS).flatMap((k) => [
      { name: `${k}: map two values`, data: TEXT_SETS[k]!, columns: ["w"], params: { mapping: [`${TEXT_SETS[k]!.w![0]}=>first`, `${TEXT_SETS[k]!.w![1]}=>second`] } },
      { name: `${k}: map to an existing value`, data: TEXT_SETS[k]!, columns: ["w"], params: { mapping: [`${TEXT_SETS[k]!.w![2]}=>${TEXT_SETS[k]!.w![0]}`] } },
    ]),
  ],
  edge: [
    { name: "missing values stay missing", data: { c: ["a", null, "b", null] }, columns: ["c"], params: { mapping: ["a=>x"] } },
    { name: "Unicode keys", data: { w: ["東京", "straße", null] }, columns: ["w"], params: { mapping: ["東京=>Tokyo", "straße=>Strasse"] } },
  ],
  fuzz: { seed: 45360, count: 150, make: (r) => { const n = 1 + Math.floor(r() * 20); const w = randomTexts(r, n, { maxLen: 2 }); const vals = [...new Set(w.filter((x): x is string => typeof x === "string" && !x.includes("=>")))]; return { name: "", data: { w }, columns: ["w"], params: { mapping: vals.filter(() => r() < 0.5).map((v) => `${v}=>m${Math.floor(r() * 3)}`) } }; } },
});
