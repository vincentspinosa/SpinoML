/** Value transforms. Numerics in Wasm. */
import type { ColumnData } from "../../dataset/types";
import * as pre from "../../engine/preprocess-api";
import * as tr from "../../engine/transforms-api";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import type { ColumnSchema, DatasetSchema } from "../schema";
import { columnwise } from "./columnwise";
import { derivedId, floatColumn, gather, newColumn, numericOf, rebuild, schemaInsertAfter, schemaRemove, schemaReplaceType, uniqueName } from "./util";

interface PowerState {
  lambda: number;
  mean: number;
  std: number;
}

const yeoJohnson = columnwise<PowerState>({
  id: "yeo_johnson",
  label: "Yeo-Johnson transform",
  family: "transform",
  doc: {
    summary: "Power transform towards normality; λ by maximum likelihood on training rows (or fixed), optionally standardized.",
    formula: "Yeo-Johnson (2000) piecewise power, defined for all real x",
    reference: 'sklearn.preprocessing.PowerTransformer(method="yeo-johnson")',
  },
  params: [
    { name: "lambda", type: "number", default: null, nullable: true, doc: "The power. null: the best one for the training rows." },
    { name: "standardize", type: "bool", default: true, basic: true, doc: "Then scale to a mean of 0 and a standard deviation of 1." },
  ],
  fit: (ex, v, ok, p) => {
    const lambda = (p.lambda as number | null) ?? tr.fitYeoJohnsonLambda(ex, v, ok);
    const t = tr.transformYeoJohnson(ex, v, ok, lambda);
    const s = pre.fitStandard(ex, t.values, t.valid);
    return { lambda, mean: s.params[0]!, std: s.params[1]! };
  },
  apply: (ex, v, ok, p, s) => {
    const t = tr.transformYeoJohnson(ex, v, ok, s!.lambda);
    return p.standardize ? pre.transformCenterScale(ex, t.values, t.valid, s!.mean, s!.std) : t;
  },
});

const binning: OperationSpec = {
  id: "binning",
  version: 1,
  family: "transform",
  label: "Bin values",
  doc: {
    summary: "Discretize into bins: equal width, equal frequency (quantile) or explicit edges, learned on training rows. Output the bin number or one 0/1 column per bin.",
    formula: "Duplicate quantile edges are removed (fewer bins, reported); a constant column → one bin.",
    reference: "sklearn.preprocessing.KBinsDiscretizer",
  },
  params: [
    { name: "strategy", type: "enum", default: "quantile", choices: ["uniform", "quantile", "explicit"], basic: true },
    { name: "nBins", type: "int", default: tr.FACTORY_TRANSFORM.nBins, min: 2, max: 1000, dependsOn: { name: "strategy", values: ["uniform", "quantile"] }, basic: true },
    { name: "edges", type: "list", items: "number", default: [], dependsOn: { name: "strategy", values: ["explicit"] }, doc: "The limits between the bins, from the smallest to the largest: [18, 65] makes three bins." },
    { name: "output", type: "enum", default: "ordinal", choices: ["ordinal", "onehot"], basic: true },
  ],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "fitted",
  fit(_ds, cols, p, ctx) {
    return cols.map((c) => {
      if (p.strategy === "explicit") {
        const e = p.edges as number[];
        if (e.length < 2 || e.some((x, i) => i > 0 && !(x > e[i - 1]!))) throw new Error("Explicit edges must be at least two increasing numbers.");
        return [-Infinity, ...e.slice(1, -1), Infinity];
      }
      const { values, valid } = numericOf(c);
      return tr.fitBinEdges(ctx.exports, gather(values, ctx.fitRows), gather(valid, ctx.fitRows), {
        nBins: p.nBins as number,
        strategy: p.strategy as "uniform" | "quantile",
      });
    });
  },
  async apply(ds, cols, p, state, ctx) {
    const edges = state as number[][];
    const replace = new Map<string, ColumnData>();
    const insertAfter = new Map<string, ColumnData[]>();
    const remove = new Set<string>();
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const warnings: string[] = [];
    cols.forEach((c, k) => {
      const e = edges[k]!;
      const nb = e.length - 1;
      if (p.strategy !== "explicit" && nb < (p.nBins as number)) warnings.push(`"${c.meta.name}": ${nb} bin(s) instead of ${p.nBins} (tied values).`);
      const { values, valid } = numericOf(c);
      const b = tr.transformBin(ctx.exports, values, valid, e);
      if (p.output === "ordinal") {
        replace.set(c.meta.id, floatColumn(c.meta, b.values, b.valid));
      } else {
        remove.add(c.meta.id);
        const extra: ColumnData[] = [];
        for (let j = 0; j < nb; j++) {
          const name = uniqueName(`${c.meta.name}_bin${j}`, taken);
          taken.add(name);
          extra.push(newColumn(derivedId(c.meta.id, `bin${j}`), name, "Float", b.values.map((v) => (v === j ? 1 : 0)), b.valid));
        }
        insertAfter.set(c.meta.id, extra);
      }
    });
    return { dataset: await rebuild(ds, { replace, insertAfter, remove }), warnings, diagnostics: { edges: Object.fromEntries(cols.map((c, k) => [c.meta.name, edges[k]])) } };
  },
  schemaEffect(schema, cols, p) {
    if (p.output === "ordinal") return { schema: schemaReplaceType(schema, cols.map((c) => c.id), "Float") };
    const taken = new Set(schema.columns.map((c) => c.name));
    let next: DatasetSchema = schema;
    const nb = p.strategy === "explicit" ? Math.max(0, (p.edges as number[]).length - 1) : (p.nBins as number);
    for (const c of cols) {
      const extra: ColumnSchema[] = [];
      for (let j = 0; j < nb; j++) {
        const name = uniqueName(`${c.name}_bin${j}`, taken);
        taken.add(name);
        extra.push({ id: derivedId(c.id, `bin${j}`), name, type: "Float" });
      }
      next = schemaInsertAfter(next, c.id, extra);
    }
    return {
      schema: schemaRemove(next, cols.map((c) => c.id)),
      warnings: p.strategy === "quantile" ? ["Quantile bins can merge on tied values: fewer one-hot columns may appear."] : [],
    };
  },
};

export const transformOps: OperationSpec[] = [
  columnwise({
    id: "log",
    label: "Logarithm",
    family: "transform",
    doc: {
      summary: "Logarithm of x + shift (natural, base 2 or base 10), or log(1 + x). Non-positive arguments become missing.",
      formula: "y = log_b(x + shift); log1p: y = ln(1 + x)",
      reference: "numpy.log / log2 / log10 / log1p",
    },
    params: [
      { name: "base", type: "enum", default: "e", choices: ["e", "2", "10", "log1p"], basic: true },
      { name: "shift", type: "number", default: 0, dependsOn: { name: "base", values: ["e", "2", "10"] }, doc: "Added to the value before the logarithm." },
    ],
    missing: "may_add",
    apply: (ex, v, ok, p) => {
      if (p.base === "log1p") return pre.transformUnary(ex, v, ok, "log1p");
      if (p.base === "2") return pre.transformUnary(ex, v, ok, "log2", p.shift as number);
      return pre.transformUnary(ex, v, ok, p.base === "10" ? "log10" : "log", p.shift as number);
    },
  }),
  yeoJohnson,
  binning,
];
