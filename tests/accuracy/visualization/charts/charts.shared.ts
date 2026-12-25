/** Datasets and case builders for the chart suites (Proving scientific accuracy §3.7). */
import fs from "node:fs";
import path from "node:path";
import { computeChartAsync } from "../../../../src/charts/registry";
import "../../../../src/charts/specs";
import type { CanonicalDataset, ColumnData } from "../../../../src/dataset/types";
import type { EngineExports } from "../../../../src/engine/types";
import { importCsvBytes } from "../../../../src/preprocessing/import/import-file";
import type { AnnexCase } from "../../annex.shared";
import { CORPUS_DIR } from "../../corpus";
import { setPaletteFromCssText } from "../../../../src/styles/palette";

setPaletteFromCssText(fs.readFileSync(path.resolve(CORPUS_DIR, "../../../src/styles/palette.css"), "utf8"));

/** A corpus file, optionally its first `rows` rows, optionally with every `miss`-th cell of numeric columns made missing. */
export interface Src { corpus: string; rows?: number; miss?: number; /** Inline CSV instead of the corpus file (corpus is then only a label). */ text?: string }
const cache = new Map<string, CanonicalDataset>();
export async function dataset(src: Src): Promise<CanonicalDataset> {
  const key = JSON.stringify(src);
  if (cache.has(key)) return cache.get(key)!;
  let text = src.text ?? fs.readFileSync(path.join(CORPUS_DIR, `${src.corpus}.csv`), "utf8");
  if (src.rows) text = text.split("\n").slice(0, src.rows + 1).join("\n") + "\n";
  const r = await importCsvBytes(new TextEncoder().encode(text), {}, { datasetId: src.corpus, raggedPolicy: "reject", idColumnPolicy: "do_not_delete" });
  if (!r.ok) throw new Error(r.errors.join("; "));
  const ds = r.commit.dataset;
  if (src.miss) ds.columns.forEach((c, j) => { if (c.meta.storedType === "Float") c.valid.forEach((_, i) => { if ((i + 3 * j) % src.miss! === 0) c.valid[i] = false; }); });
  cache.set(key, ds);
  return ds;
}
export const column = (ds: CanonicalDataset, name: string): ColumnData => { const c = ds.columns.find((x) => x.meta.name === name); if (!c) throw new Error(`no column ${name}`); return c; };
/** Values sent to the reference: numbers (Integer as Number), strings, null for missing. */
export const values = (c: ColumnData) => (c.values as unknown[]).map((v, i) => (!c.valid[i] ? null : typeof v === "bigint" ? Number(v) : typeof v === "boolean" ? (v ? 1 : 0) : typeof v === "object" && v ? (v as { epochMs: number }).epochMs : v));
/** Group keys as SpinoML forms them (String of the value), null for missing. */
export const keys = (c: ColumnData) => (c.values as unknown[]).map((v, i) => (!c.valid[i] ? null : typeof v === "object" && v ? String((v as { epochMs: number }).epochMs) : String(v)));
export const nn = (v: unknown) => (v === null || v === undefined ? NaN : (v as number));

export interface ChartReq { columns?: string[]; groupBy?: string | null; options?: Record<string, unknown> }
/**
 * A chart case: the chart computed by SpinoML (computeChartAsync, as the app draws it), the numbers picked from
 * its data, and the columns it used sent to the reference.
 */
export function chartCase<D>(kind: string, name: string, src: Src, req: ChartReq, pick: (d: D) => number[], extra: (d: D, ds: CanonicalDataset, ex: EngineExports, req: ChartReq) => Record<string, unknown> = () => ({}), tol?: number, allColumns = false): AnnexCase {
  let inp: Record<string, unknown> = {};
  return {
    name: `${name} (${src.corpus}${src.rows ? `, ${src.rows} rows` : ""}${src.miss ? `, every ${src.miss}th cell missing` : ""})`,
    ...(src.text ? {} : { corpus: src.corpus }),
    ...(tol !== undefined ? { tol } : {}),
    get input() { return inp; },
    spino: async (ex: EngineExports) => {
      const ds = await dataset(src);
      const d = (await computeChartAsync(kind, { exports: ex, dataset: ds }, { columns: req.columns ?? [], groupBy: req.groupBy ?? null, options: req.options ?? {} })).data as D;
      const used = allColumns ? ds.columns.map((c) => c.meta.name) : [...(req.columns ?? []), ...["xColumn", "colorBy", "sizeBy"].map((k) => req.options?.[k] as string).filter(Boolean)];
      inp = {
        cols: Object.fromEntries([...new Set(used)].map((n) => [n, values(column(ds, n))])),
        req: { columns: req.columns ?? [], groupBy: req.groupBy ?? null },
        options: req.options ?? {},
        extra: { ...(req.groupBy ? { groupKeys: keys(column(ds, req.groupBy)) } : {}), ...extra(d, ds, ex, req) },
      };
      return pick(d).map(nn);
    },
  } as AnnexCase;
}
