/**
 * Batch predict on a new CSV / committed dataset.
 * Schema mismatch refusal when certain; prediction never refits.
 */

import type { CanonicalDataset } from "../dataset/types";
import type { EngineExports } from "../engine/types";
import type { SpinomlModelFile } from "../models/bundle";
import { buildX } from "../training/matrix";
import { predictFromBundle } from "../training/session";
import { catalogEntry } from "../training/catalog";
import { checkPredictSchema } from "./schema";
import {
  buildPredictionTable,
  predictionTableToCsv,
  type PredictTaskKind,
  type PredictionTable,
} from "./table";
import { predictProbaFromSavedState } from "./proba";

export interface BatchPredictOk {
  ok: true;
  table: PredictionTable;
  csv: string;
  nRows: number;
  extraColumns: string[];
}

export interface BatchPredictRefuse {
  ok: false;
  reason: string;
}

export type BatchPredictResult = BatchPredictOk | BatchPredictRefuse;

function taskKindFor(algorithmId: string): PredictTaskKind {
  try {
    const fam = catalogEntry(algorithmId).taskFamily;
    if (fam === "regression") return "regression";
    if (fam === "classification") return "classification";
    if (fam === "clustering") return "clustering";
    if (fam === "anomaly") return "anomaly";
    return "other";
  } catch {
    return "other";
  }
}

function unwrapState(file: SpinomlModelFile): {
  algorithmId: string;
  payload: Record<string, unknown>;
} {
  const st = file.algorithmState as unknown as Record<string, unknown>;
  if (st.kind === "generic") {
    return {
      algorithmId: String(st.algorithmId ?? file.manifest.algorithmId),
      payload: st.payload as Record<string, unknown>,
    };
  }
  return {
    algorithmId: file.manifest.algorithmId,
    payload: st,
  };
}

/**
 * Predict every row of `dataset` with a loaded native model.
 * Refuses when feature schema mismatch is certain.
 */
export function batchPredictDataset(
  exports: EngineExports,
  file: SpinomlModelFile,
  dataset: CanonicalDataset,
  options: {
    /** Optional truth column name for residual columns. */
    truthColumn?: string | null;
  } = {},
): BatchPredictResult {
  const schema = checkPredictSchema(dataset, file.featureNames);
  if (!schema.ok) {
    return { ok: false, reason: schema.reason };
  }

  const rowIndices = Array.from({ length: dataset.rowIds.length }, (_, i) => i);
  let mat;
  try {
    mat = buildX(dataset, schema.featureNames, rowIndices);
  } catch (e) {
    return {
      ok: false,
      reason: `Schema mismatch (certain): ${e instanceof Error ? e.message : String(e)}`,
    };
  }

  const predictions = predictFromBundle(exports, file, mat.X);
  const { algorithmId, payload } = unwrapState(file);
  const kind = taskKindFor(algorithmId);

  let truth: Array<number | null> | null = null;
  if (options.truthColumn) {
    const col =
      dataset.columns.find((c) => c.meta.name === options.truthColumn) ??
      dataset.columns.find((c) => c.meta.id === options.truthColumn);
    if (col) {
      truth = rowIndices.map((r) => {
        if (!col.valid[r]) return null;
        const v = col.values[r];
        if (typeof v === "number") return v;
        if (typeof v === "bigint") return Number(v);
        if (typeof v === "boolean") return v ? 1 : 0;
        return null;
      });
    }
  }

  const proba = predictProbaFromSavedState(exports, algorithmId, payload, mat.X);

  const table = buildPredictionTable({
    rowIds: [...dataset.rowIds],
    predictions,
    truth,
    classLabels: proba?.labels ?? null,
    probabilities: proba?.proba ?? null,
    anomalyScores: kind === "anomaly" ? predictions : null,
    taskKind: kind,
  });

  return {
    ok: true,
    table,
    csv: predictionTableToCsv(table),
    nRows: dataset.rowIds.length,
    extraColumns: schema.extraColumns,
  };
}
