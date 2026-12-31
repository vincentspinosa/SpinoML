/**
 * Operation registry contract and pipeline (script) types. One OperationSpec per operation is the single
 * source of truth: the functions of the package, validation, execution, the application to new data and the
 * Documentation all read it.
 */
import type { CanonicalDataset, ColumnData, StoredColumnType } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import type { ParamSpec, ParamValues } from "../core/params";
import type { Role, RoleMap } from "../dataset/roles";
import type { ColumnSchema, DatasetSchema } from "./schema";
import type { ColumnSelector } from "./selector";

export type OpFamily =
  | "structure"
  | "window"
  | "missing"
  | "outliers"
  | "scale"
  | "transform"
  | "encode"
  | "text"
  | "date"
  | "math"
  | "select"
  | "imbalance"
  | "combine"
  | "split";

/** stateless: apply only; fitted: fit on training rows then apply; split: defines partitions. */
export type OpKind = "stateless" | "fitted" | "split";

export interface OpDoc {
  summary: string;
  formula?: string;
  /** Reference implementation this operation matches (e.g. "sklearn.preprocessing.StandardScaler"). */
  reference?: string;
  notes?: string;
}

export interface ColumnRequirement {
  min: number;
  max?: number;
  /** Accepted stored types; undefined = any. */
  types?: readonly StoredColumnType[];
  /** No column given: the operation applies to all of them (pandas' dropna and drop_duplicates). */
  noneIsAll?: boolean;
}

/** Named row partitions (by stable row id). */
export interface Partitions {
  kind: string;
  names: string[];
  rowIds: Record<string, string[]>;
  /** Partition used for fitting ("train"). */
  fitPartition: string;
  seed: string;
  stratified: boolean;
  details?: Record<string, unknown>;
}

export interface OpContext {
  exports: EngineExports;
  roles: RoleMap;
  /** Seed of the run (each step may derive from it). */
  seed: bigint;
  /** Row indices (into `ds`) the step may learn from. */
  fitRows: number[];
  /** True when a split step precedes this step. */
  hasSplit: boolean;
  partitions: Partitions | null;
  /** The other datasets by id, for combine operations. */
  datasets: ReadonlyMap<string, CanonicalDataset>;
  /** The datasets' names by id ("": the dataset the step works on), when the caller knows them. */
  names?: ReadonlyMap<string, string>;
  /** The column roles of the other datasets, by dataset id: a weight stays a weight after a join. */
  otherRoles?: ReadonlyMap<string, RoleMap>;
}

export interface OpResult {
  dataset: CanonicalDataset;
  warnings?: string[];
  diagnostics?: Record<string, unknown>;
  /** Roles of NEW columns when not "feature" (e.g. a transformed target stays target). */
  roles?: Record<string, Role>;
  /** Source column ids of each NEW column when not the step's selected columns (lineage). */
  derivedFrom?: Record<string, string[]>;
}

export interface SchemaEffect {
  schema: DatasetSchema;
  errors?: string[];
  warnings?: string[];
  roles?: Record<string, Role>;
}

export interface OperationSpec {
  id: string;
  /** Bumped when parameters or behaviour change incompatibly. */
  version: number;
  family: OpFamily;
  label: string;
  doc: OpDoc;
  params: readonly ParamSpec[];
  /** null: the operation takes no column selection (e.g. split, sort by params). */
  columns: ColumnRequirement | null;
  kind: OpKind;
  /**
   * Training-only row operations (row filters, resampling): applied while the
   * pipeline runs, skipped when a fitted pipeline is applied to new data
   * (prediction must keep every input row).
   */
  trainingOnly?: boolean;
  /** Not applied to new data: each row gets its prediction. (Unlike trainingOnly, the validation and test rows go through it.) */
  notOnNewData?: boolean;
  /**
   * The operation mixes rows (aggregation, reshaping, row concatenation):
   * refused after a split, where it would merge training and test rows.
   */
  beforeSplitOnly?: boolean;
  /** Learn state from ds rows ctx.fitRows (fitted ops). Must be JSON-serializable. */
  fit?(ds: CanonicalDataset, cols: ColumnData[], params: ParamValues, ctx: OpContext): unknown;
  /** Apply with a fitted state (or null). Never learns from data. */
  apply(
    ds: CanonicalDataset,
    cols: ColumnData[],
    params: ParamValues,
    state: unknown,
    ctx: OpContext,
  ): Promise<OpResult>;
  /** Split operations: partitions of the current rows. */
  split?(ds: CanonicalDataset, cols: ColumnData[], params: ParamValues, ctx: OpContext): Promise<Partitions>;
  /** Column-level effect, without data (validation). */
  schemaEffect(schema: DatasetSchema, cols: ColumnSchema[], params: ParamValues, roles: RoleMap): SchemaEffect;
}

/** The format of a script file: the steps, and how the result is divided (`output`; without it, the full dataset). */
export const SCRIPT_FORMAT_VERSION = "1.0.0" as const;

export interface PipelineStep {
  id: string;
  opId: string;
  opVersion: number;
  columns: ColumnSelector;
  params: ParamValues;
  /** "train": learn on the training partition (required after a split). "all": exploration only. */
  fitOn: "train" | "all";
  enabled: boolean;
  /** Also give the dataset after this step. */
  keepOutput: boolean;
  note?: string;
  /**
   * Multi-dataset scripts: the script inputs (A, B, C…) this step
   * uses; it writes its result into the first, a combining step consumes the others. Absent: A.
   */
  inputs?: string[];
}

/** A preprocessing script: ordered steps. */
export interface Pipeline {
  format: "spinoml-script";
  formatVersion: typeof SCRIPT_FORMAT_VERSION;
  id: string;
  name: string;
  steps: PipelineStep[];
}
