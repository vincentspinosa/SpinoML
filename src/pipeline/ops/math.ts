/** Math features (Audit 01 FE-*). P-D6: one multi-column polynomial_features. */
import type { ColumnData } from "../../dataset/types";
import { monomialFeatures } from "../../engine/feature-eng-api";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import { newColumn, numericOf, pyList, rebuild, uniqueName } from "./util";

/** sklearn PolynomialFeatures term order for degrees 2…d (combinations [with replacement]). */
export function polynomialTerms(k: number, degree: number, interactionOnly: boolean): number[][] {
  const out: number[][] = [];
  const rec = (start: number, left: number, acc: number[]) => {
    if (left === 0) {
      const e = new Array<number>(k).fill(0);
      for (const j of acc) e[j]!++;
      out.push(e);
      return;
    }
    for (let j = start; j < k; j++) rec(interactionOnly ? j + 1 : j, left - 1, [...acc, j]);
  };
  for (let d = 2; d <= degree; d++) rec(0, d, []);
  return out;
}

function termName(names: string[], e: number[]): string {
  return e.map((p, j) => (p === 0 ? null : p === 1 ? names[j] : `${names[j]}^${p}`)).filter(Boolean).join("*");
}

const polynomial: OperationSpec = {
  id: "polynomial_features",
  version: 1,
  family: "math",
  label: "Polynomial and interaction features",
  doc: {
    summary: "Add products of the selected columns up to a degree (x², x·y, x²·y…), or only interactions between different columns.",
    formula: "Terms in scikit-learn order; originals kept; a term is missing if one of its inputs is missing.",
    reference: "sklearn.preprocessing.PolynomialFeatures(degree, interaction_only, include_bias=False)",
    notes: "Replaces the former single-column powers and pairwise interactions (P-D6).",
  },
  params: [
    { name: "degree", type: "int", default: 2, min: 2, max: 5, basic: true },
    { name: "interactionOnly", type: "bool", default: false, basic: true },
  ],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "stateless",
  async apply(ds, cols, p, _s, ctx) {
    const k = cols.length;
    const terms = polynomialTerms(k, p.degree as number, !!p.interactionOnly);
    if (terms.length > 500) throw new Error(`${terms.length} terms: reduce the degree or the number of columns.`);
    const n = ds.rowIds.length;
    const num = cols.map(numericOf);
    const X: number[] = new Array(n * k);
    const ok: boolean[] = new Array(n * k);
    for (let i = 0; i < n; i++) for (let j = 0; j < k; j++) {
      X[i * k + j] = num[j]!.values[i]!;
      ok[i * k + j] = num[j]!.valid[i]!;
    }
    const r = monomialFeatures(ctx.exports, X, ok, n, k, terms);
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const names = cols.map((c) => c.meta.name);
    const added: ColumnData[] = terms.map((e, t) => {
      const nm = uniqueName(termName(names, e), taken);
      taken.add(nm);
      return newColumn(`poly:${cols.map((c) => c.meta.id).join(",")}:${e.join("")}`, nm, "Float", r.columns[t]!, r.valid[t]!);
    });
    return { dataset: await rebuild(ds, { insertAfter: new Map([[cols[k - 1]!.meta.id, added]]) }) };
  },
  schemaEffect(schema, cols, p) {
    const terms = polynomialTerms(cols.length, p.degree as number, !!p.interactionOnly);
    const taken = new Set(schema.columns.map((c) => c.name));
    const names = cols.map((c) => c.name);
    const added = terms.map((e) => {
      const nm = uniqueName(termName(names, e), taken);
      taken.add(nm);
      return { id: `poly:${cols.map((c) => c.id).join(",")}:${e.join("")}`, name: nm, type: "Float" as const };
    });
    const at = schema.columns.findIndex((c) => c.id === cols[cols.length - 1]!.id);
    const columns = [...schema.columns.slice(0, at + 1), ...added, ...schema.columns.slice(at + 1)];
    return { schema: { ...schema, columns }, ...(terms.length > 500 ? { errors: [`${terms.length} terms: too many.`] } : {}) };
  },
  codegen: (cols, p) => [
    "from sklearn.preprocessing import PolynomialFeatures",
    `_cols = ${pyList(cols)}`,
    `_t = PolynomialFeatures(degree=${p.degree}, interaction_only=${p.interactionOnly ? "True" : "False"}, include_bias=False).fit(df[_cols])`,
    "_new = pd.DataFrame(_t.transform(df[_cols])[:, len(_cols):], index=df.index, columns=_t.get_feature_names_out()[len(_cols):])",
    "df = pd.concat([df, _new], axis=1)",
  ],
};

export const mathOps: OperationSpec[] = [polynomial];
