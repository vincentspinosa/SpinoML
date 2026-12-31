/** Builder for per-column numeric operations (in place, output Float). */
import type { CanonicalDataset, ColumnData } from "../../dataset/types";
import type { EngineExports } from "../../engine/types";
import type { ParamSpec, ParamValues } from "../../core/params";
import type { OperationSpec, OpDoc, OpFamily } from "../spec";
import { NUMERIC_TYPES } from "../schema";
import { floatColumn, gather, numericOf, rebuild, schemaReplaceType } from "./util";

export interface ColumnwiseDef<S> {
  id: string;
  label: string;
  family: OpFamily;
  doc: OpDoc;
  params: ParamSpec[];
  /** Present → fitted operation: learn S from the training values of one column. */
  fit?: (exports: EngineExports, values: number[], valid: boolean[], p: ParamValues) => S;
  apply: (
    exports: EngineExports,
    values: number[],
    valid: boolean[],
    p: ParamValues,
    state: S | null,
  ) => { values: number[]; valid: boolean[] };
  /** Missing-value effect for validation: "keep" (default), "none" (fills), "may_add". */
  missing?: "keep" | "none" | "may_add";
  /** Parameter problems shown before running (validation). */
  check?: (p: ParamValues) => string[];
}

export function columnwise<S>(def: ColumnwiseDef<S>): OperationSpec {
  const fitted = !!def.fit;
  return {
    id: def.id,
    version: 1,
    family: def.family,
    label: def.label,
    doc: def.doc,
    params: def.params,
    columns: { min: 1, types: NUMERIC_TYPES },
    kind: fitted ? "fitted" : "stateless",
    ...(fitted
      ? {
          fit(_ds: CanonicalDataset, cols: ColumnData[], p: ParamValues, ctx) {
            return cols.map((c) => {
              const { values, valid } = numericOf(c);
              return def.fit!(ctx.exports, gather(values, ctx.fitRows), gather(valid, ctx.fitRows), p);
            });
          },
        }
      : {}),
    async apply(ds, cols, p, state, ctx) {
      const replace = new Map<string, ColumnData>();
      const warnings: string[] = [];
      cols.forEach((c, k) => {
        const { values, valid } = numericOf(c);
        const s = fitted ? ((state as S[])[k] ?? null) : null;
        const out = def.apply(ctx.exports, values, valid, p, s);
        replace.set(c.meta.id, floatColumn(c.meta, out.values, out.valid));
        let lost = 0;
        for (let i = 0; i < valid.length; i++) if (valid[i] && !out.valid[i]) lost++;
        if (lost) warnings.push(`"${c.meta.name}": ${lost} value(s) have no result and became missing.`);
      });
      return { dataset: await rebuild(ds, { replace }), warnings };
    },
    schemaEffect(schema, cols, p) {
      const problems = def.check ? def.check(p) : [];
      if (problems.length) return { schema, errors: problems };
      let next = schemaReplaceType(schema, cols.map((c) => c.id), "Float");
      if (def.missing === "none" || def.missing === "may_add") {
        const ids = new Set(cols.map((c) => c.id));
        next = {
          ...next,
          columns: next.columns.map((c) => {
            if (!ids.has(c.id)) return c;
            if (def.missing === "none") return { ...c, missingPct: 0 };
            const { missingPct: _m, ...rest } = c;
            return rest;
          }),
        };
      }
      return { schema: next };
    },
  };
}
