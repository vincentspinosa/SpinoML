/** Target encoding with out-of-fold fitting inside the training partition. */
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import { targetEncodeFit } from "../../engine/prep2-api";
import { fisherYatesIndices } from "../../preprocessing/splits/prng-shuffle";
import { seedOf } from "../../core/params";
import type { OperationSpec, OpContext } from "../spec";
import { floatColumn, numericOf, pyList, rebuild, schemaReplaceType, stringsOf } from "./util";

const NA = "\u0000NA";

interface TeState {
  categories: string[];
  encodings: number[];
  targetMean: number;
  /** Out-of-fold encodings of the training rows, by row id, valid for `fitFingerprint` only. */
  oof: Record<string, number>;
  fitFingerprint: string;
}

/** Target as a numeric vector: continuous as is, binary → 1 for the second sorted class. */
function targetVector(ds: CanonicalDataset, ctx: OpContext): { y: (number | null)[]; type: "continuous" | "binary"; positive?: string } {
  const t = ds.columns.filter((c) => ctx.roles[c.meta.id] === "target");
  if (t.length !== 1) throw new Error(`Target encoding needs exactly one target column (role); found ${t.length}.`);
  const c = t[0]!;
  const s = stringsOf(c);
  const classes = [...new Set(s.filter((_, i) => c.valid[i]))].sort();
  const numeric = c.meta.storedType === "Float" || c.meta.storedType === "Integer";
  if (numeric && classes.length > 2) {
    const n = numericOf(c);
    return { y: n.values.map((v, i) => (n.valid[i] ? v : null)), type: "continuous" };
  }
  if (classes.length > 2) throw new Error("Multiclass targets are not supported by target encoding yet: use one-hot or ordinal encoding.");
  const pos = classes[classes.length - 1]!;
  return { y: s.map((v, i) => (c.valid[i] ? (v === pos ? 1 : 0) : null)), type: "binary", positive: pos };
}

const targetEncode: OperationSpec = {
  id: "target_encode",
  version: 1,
  family: "encode",
  label: "Target encode",
  doc: {
    summary: "Replace each category by a smoothed mean of the target (continuous, or binary probability) learned on training rows. Training rows get OUT-OF-FOLD values (k-fold inside the training partition), so a row never sees its own target.",
    formula: "auto: λ = σ²·n_c / (σ²·n_c + SS_c / n_c), enc = λ·ȳ_c + (1 − λ)·ȳ; m: (Σy + m·ȳ)/(n_c + m); unknown → ȳ",
    reference: "sklearn.preprocessing.TargetEncoder(smooth, cv, shuffle, random_state)",
    notes: "Fold assignment uses SpinoML's seeded stream (same scheme as KFold, different shuffle than numpy).",
  },
  params: [
    { name: "smooth", type: "number", default: null, nullable: true, min: 0, basic: true, doc: "Empty = automatic (empirical Bayes)." },
    { name: "folds", type: "int", default: 5, min: 2, max: 20 },
    { name: "seed", type: "seed", default: "0" },
  ],
  columns: { min: 1, types: ["Categorical", "Text", "Boolean", "Integer"] },
  kind: "fitted",
  fit(ds, cols, p, ctx): TeState[] {
    const { y } = targetVector(ds, ctx);
    const rows = ctx.fitRows.filter((i) => y[i] !== null);
    if (rows.length < (p.folds as number)) throw new Error("Fewer training rows with a target than folds.");
    const smooth = (p.smooth as number | null) ?? "auto";
    // KFold over the permuted training rows: first n % k folds get one extra row.
    const perm = fisherYatesIndices(ctx.exports, rows.length, seedOf(p.seed), "fold").map((r) => rows[r]!);
    const k = p.folds as number;
    const fold = new Map<number, number>();
    let start = 0;
    for (let f = 0; f < k; f++) {
      const size = Math.floor(rows.length / k) + (f < rows.length % k ? 1 : 0);
      for (let t = start; t < start + size; t++) fold.set(perm[t]!, f);
      start += size;
    }
    return cols.map((c) => {
      const s = stringsOf(c).map((v, i) => (c.valid[i] ? v : NA));
      const cats = [...new Set(rows.map((i) => s[i]!))].sort();
      const code = new Map(cats.map((v, j) => [v, j]));
      const full = targetEncodeFit(ctx.exports, rows.map((i) => code.get(s[i]!)!), rows.map((i) => y[i]!), cats.length, smooth);
      const oof: Record<string, number> = {};
      for (let f = 0; f < k; f++) {
        const inF = rows.filter((i) => fold.get(i) === f);
        const outF = rows.filter((i) => fold.get(i) !== f);
        const e = targetEncodeFit(ctx.exports, outF.map((i) => code.get(s[i]!)!), outF.map((i) => y[i]!), cats.length, smooth);
        // A category absent from the other folds gets that fold's training mean (sklearn: y_mean of the fit part).
        const seen = new Set(outF.map((i) => s[i]!));
        for (const i of inF) oof[ds.rowIds[i]!] = seen.has(s[i]!) ? e.encodings[code.get(s[i]!)!]! : e.mean;
      }
      return { categories: cats, encodings: full.encodings, targetMean: full.mean, oof, fitFingerprint: ds.fingerprint };
    });
  },
  async apply(ds, cols, _p, state) {
    const st = state as TeState[];
    const replace = new Map<string, ColumnData>();
    const warnings: string[] = [];
    cols.forEach((c, j) => {
      const e = st[j]!;
      const code = new Map(e.categories.map((v, k) => [v, k]));
      const sameData = ds.fingerprint === e.fitFingerprint;
      const s = stringsOf(c).map((v, i) => (c.valid[i] ? v : NA));
      let unknown = 0;
      const values = s.map((v, i) => {
        const id = ds.rowIds[i]!;
        if (sameData && e.oof[id] !== undefined) return e.oof[id]!;
        const k = code.get(v);
        if (k === undefined) {
          unknown++;
          return e.targetMean;
        }
        return e.encodings[k]!;
      });
      if (unknown) warnings.push(`"${c.meta.name}": ${unknown} value(s) of unseen categories encoded with the training target mean.`);
      replace.set(c.meta.id, floatColumn(c.meta, values, values.map(() => true)));
    });
    return { dataset: await rebuild(ds, { replace }), warnings };
  },
  schemaEffect: (schema, cols) => ({ schema: schemaReplaceType(schema, cols.map((c) => c.id), "Float") }),
  codegen: (cols, p) => [
    "from sklearn.preprocessing import TargetEncoder",
    `_cols = ${pyList(cols)}`,
    `_t = TargetEncoder(smooth=${p.smooth ?? '"auto"'}, cv=${p.folds}, shuffle=True, random_state=${p.seed})`,
    "df.loc[is_train, _cols] = _t.fit_transform(df.loc[is_train, _cols], df.loc[is_train, TARGET])  # out-of-fold",
    "df.loc[~is_train, _cols] = _t.transform(df.loc[~is_train, _cols])",
  ],
};

export const encodeOps2: OperationSpec[] = [targetEncode];
