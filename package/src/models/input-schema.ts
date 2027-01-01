/**
 * What a trained model reads: the columns of the data as they were before the model's own
 * preprocessing, with their types, whether a value may be missing, the categories and the ranges
 * seen in training. The same as a standard JSON Schema, to check a request or build a form.
 */
import type { StoredColumnType } from "../../../src/dataset/types";
import type { SpinomlModelFile } from "../../../src/models/bundle";
import type { TrainingProfile } from "../../../src/engine/profile-api";
import { preprocessingOfFile, withoutTarget } from "../../../src/workflow/predict";
import { predictNewData } from "../../../src/predictions/predict";
import { neededInputs, type FittedPipeline } from "../../../src/pipeline/fitted";
import { withArenaScope } from "../../../src/engine/memory";
import { rowsForModel, type ModelColumn, type Row, type RowValue } from "../data/rows";
import { loadEngine } from "../runtime/engine";

export interface InputColumn {
  name: string;
  type: StoredColumnType;
  /** A missing value is accepted (the model's preprocessing fills or encodes it). */
  nullable: boolean;
  /** Text columns: the values seen in training (null: not a category, or not recorded). */
  categories: string[] | null;
  /** Numeric columns the model reads as they are: the range seen in training (null: unknown). */
  min: number | null;
  max: number | null;
}

export interface ModelInputSchema {
  formatVersion: "1.0.0";
  algorithmId: string;
  task: string | null;
  target: string | null;
  columns: InputColumn[];
}

const NUMERIC: ReadonlySet<StoredColumnType> = new Set(["Integer", "Float", "Boolean"]);

/**
 * The columns a model reads, in the order of its training data. Those it does not need (the target:
 * with it, the metrics are computed; an identifier) are marked: a step may still count positions.
 */
export function modelColumns(file: SpinomlModelFile): ModelColumn[] {
  const fp = preprocessingOfFile(file);
  const target = file.targetName || null;
  const labelType = file.details?.labelType;
  if (fp) {
    const needed = neededInputs(fp, target);
    return fp.inputSchema.map((c) => ({ name: c.name, type: c.type, needed: needed.has(c.name), ...(c.offsets ? { offsets: c.offsets } : {}) }));
  }
  const types = new Map((file.details?.inputSchema ?? []).map((c) => [c.name, c.type as StoredColumnType]));
  return [
    // The model itself reads numbers: a column that was a text before the preparation is one no longer.
    ...file.featureNames.map((name) => ({ name, type: ["Integer", "Float", "Boolean"].includes(types.get(name) ?? "") ? types.get(name)! : ("Float" as const), needed: true })),
    ...(target ? [{ name: target, type: (labelType === "string" ? "Categorical" : labelType === "boolean" ? "Boolean" : file.details?.labels?.every((l) => /^-?\d+$/.test(l)) ? "Integer" : "Float") as StoredColumnType, needed: false }] : []),
  ];
}

/** The columns whose missing values a step fills or encodes. */
function filledColumns(fp: FittedPipeline): Set<string> {
  return new Set(fp.steps.flatMap((s) => {
    if (/^impute_|^fill_forward$|^interpolate_linear$/.test(s.opId)) return s.columnNames;
    if (s.opId !== "one_hot") return [];
    const seen = s.state as Array<{ hasMissing?: boolean }>;
    return s.columnNames.filter((_, i) => s.params.missing === "ignore" || (s.params.missing !== "error" && (seen[i]?.hasMissing || s.params.handleUnknown !== "error")));
  }));
}

/** Which columns accept a missing value: the engine is asked, with one ordinary row and one cell removed at a time. */
async function nullableColumns(file: SpinomlModelFile, columns: readonly ModelColumn[], categories: ReadonlyMap<string, string[]>): Promise<Set<string>> {
  const out = new Set<string>();
  if (!preprocessingOfFile(file)) return out;
  const ex = await loadEngine();
  const needed = columns.filter((c) => c.needed);
  const ordinary = (c: ModelColumn): RowValue => (c.type === "Boolean" ? true : NUMERIC.has(c.type) ? 1 : c.type === "Date" ? "2024-01-15" : c.type === "Datetime" ? "2024-01-15T12:00:00Z" : (categories.get(c.name)?.[0] ?? "text"));
  const base: Record<string, RowValue> = Object.fromEntries(needed.map((c) => [c.name, ordinary(c)]));
  const bare: SpinomlModelFile = { ...file, details: { ...file.details!, trainingProfile: null } };
  const accepts = async (row: Row): Promise<boolean> => {
    try {
      const data = await rowsForModel([row], columns, "inputSchema");
      const r = await withArenaScope(ex, () => predictNewData(ex, withoutTarget(bare, data), data, { metrics: false }));
      return r.rowIds.length === 1;
    } catch {
      return false;
    }
  };
  // When even the ordinary row fails (a text that a step cannot read), the steps say which columns they fill.
  const known = await accepts(base);
  const filled = known ? new Set<string>() : filledColumns(preprocessingOfFile(file)!);
  for (const c of needed) if (known ? await accepts({ ...base, [c.name]: null }) : filled.has(c.name)) out.add(c.name);
  return out;
}

export async function inputSchemaOf(file: SpinomlModelFile): Promise<ModelInputSchema> {
  const fp = preprocessingOfFile(file);
  const all = modelColumns(file);
  const columns = all.filter((c) => c.needed);
  const recorded = (fp?.inputSchema ?? file.details?.inputSchema ?? []) as Array<{ name: string; categories?: string[] }>;
  const categories = new Map(recorded.filter((c) => c.categories).map((c) => [c.name, c.categories!]));
  const nullable = await nullableColumns(file, all, categories);
  const profile = file.details?.trainingProfile as unknown as TrainingProfile | null | undefined;
  const changed = new Set(fp?.steps.flatMap((s) => s.columnNames) ?? []);
  return {
    formatVersion: "1.0.0",
    algorithmId: file.algorithmState.algorithmId,
    task: (file.details?.task as string | undefined) ?? null,
    target: file.targetName || null,
    columns: columns.map((c) => {
      const j = profile && !changed.has(c.name) ? profile.featureNames.indexOf(c.name) : -1;
      return { name: c.name, type: c.type, nullable: nullable.has(c.name), categories: categories.has(c.name) ? [...categories.get(c.name)!] : null, min: j >= 0 ? profile!.min[j]! : null, max: j >= 0 ? profile!.max[j]! : null };
    }),
  };
}

const JSON_TYPE: Record<StoredColumnType, Record<string, unknown>> = {
  Integer: { type: "number" },
  Float: { type: "number" },
  Boolean: { type: "boolean" },
  Categorical: { type: "string" },
  Text: { type: "string" },
  Date: { type: "string", format: "date" },
  Datetime: { type: "string", format: "date-time" },
};

/** One row as a JSON Schema (draft 2020-12). Other keys are allowed: `predict` ignores them. */
export function jsonSchemaOf(s: ModelInputSchema): Record<string, unknown> {
  const properties = Object.fromEntries(
    s.columns.map((c) => {
      const { type: usual, ...rest } = JSON_TYPE[c.type];
      // Categories that are all numbers (1, 2, 3): `predict` reads 3 as "3".
      const types = c.categories?.length && c.categories.every((v) => v.trim() !== "" && String(Number(v)) === v) ? [usual, "number"] : [usual];
      const seen = c.min !== null && c.max !== null ? `Seen in training: ${c.min} to ${c.max}.` : c.categories ? "The examples are the values seen in training." : null;
      return [c.name, { type: c.nullable || types.length > 1 ? [...types, ...(c.nullable ? ["null"] : [])] : usual, ...rest, ...(seen ? { description: seen } : {}), ...(c.categories ? { examples: [...c.categories] } : {}) }];
    }),
  );
  return {
    $schema: "https://json-schema.org/draft/2020-12/schema",
    title: `One row for the ${s.algorithmId} model${s.target ? ` of "${s.target}"` : ""}`,
    type: "object",
    properties,
    required: s.columns.filter((c) => !c.nullable).map((c) => c.name),
    additionalProperties: true,
  };
}
