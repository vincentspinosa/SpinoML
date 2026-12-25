/**
 * MET-15 prediction table export. F-28: row ids always included.
 *
 * residual = truth − prediction; abs / squared error as usual.
 * Class probability columns follow label order.
 * Confidence = max class probability when probs exist, else omitted.
 * Anomaly score uses A-IF-02 direction (higher = more abnormal).
 * Cluster assignments include noise −1.
 */

export type PredictTaskKind =
  | "regression"
  | "classification"
  | "clustering"
  | "anomaly"
  | "other";

export interface PredictionTableInput {
  /** Stable F-28 row ids — always exported. */
  rowIds: string[];
  predictions: number[];
  /** Ground truth when available (same length); omit / null cells when absent. */
  truth?: Array<number | null> | null;
  /** Class labels in probability column order. */
  classLabels?: number[] | null;
  /** Row-major n × nClasses; omit when probabilities do not exist. */
  probabilities?: number[] | null;
  /** Anomaly scores (A-IF-02); omit when not anomaly. */
  anomalyScores?: number[] | null;
  taskKind: PredictTaskKind;
}

export interface PredictionTable {
  /** Column headers; first is always `row_id`. */
  headers: string[];
  /** Parallel to headers; string cells for CSV. */
  rows: string[][];
}

function fmt(v: number): string {
  if (!Number.isFinite(v)) {
    if (Number.isNaN(v)) return "undefined";
    return v > 0 ? "Inf" : "-Inf";
  }
  return String(v);
}

function cell(v: number | null | undefined): string {
  if (v == null || (typeof v === "number" && Number.isNaN(v))) return "";
  return fmt(v);
}

/**
 * Build a MET-15 prediction table. `row_id` is always the first column (F-28).
 */
export function buildPredictionTable(input: PredictionTableInput): PredictionTable {
  const n = input.rowIds.length;
  if (input.predictions.length !== n) {
    throw new Error("predictions length must match rowIds");
  }
  if (input.truth && input.truth.length !== n) {
    throw new Error("truth length must match rowIds");
  }
  if (input.anomalyScores && input.anomalyScores.length !== n) {
    throw new Error("anomalyScores length must match rowIds");
  }

  const headers: string[] = ["row_id", "prediction"];
  const hasTruth = Boolean(input.truth?.some((t) => t != null && !Number.isNaN(t)));
  if (hasTruth) {
    headers.push("truth", "residual", "abs_error", "squared_error");
  }

  const labels = input.classLabels ?? null;
  const proba = input.probabilities ?? null;
  const nClasses = labels?.length ?? 0;
  const hasProba =
    proba != null &&
    nClasses >= 2 &&
    proba.length === n * nClasses;

  if (hasProba && labels) {
    for (const lab of labels) {
      headers.push(`proba_${lab}`);
    }
    headers.push("confidence");
  }

  if (input.taskKind === "anomaly" && input.anomalyScores) {
    headers.push("anomaly_score");
  }
  if (input.taskKind === "clustering") {
    // prediction already holds cluster id including noise −1
  }

  const rows: string[][] = [];
  for (let i = 0; i < n; i++) {
    const row: string[] = [input.rowIds[i]!, fmt(input.predictions[i]!)];
    if (hasTruth) {
      const t = input.truth![i];
      if (t == null || Number.isNaN(t)) {
        row.push("", "", "", "");
      } else {
        const p = input.predictions[i]!;
        const residual = t - p;
        row.push(fmt(t), fmt(residual), fmt(Math.abs(residual)), fmt(residual * residual));
      }
    }
    if (hasProba && labels) {
      let maxP = -Infinity;
      for (let c = 0; c < nClasses; c++) {
        const p = proba![i * nClasses + c]!;
        row.push(fmt(p));
        if (p > maxP) maxP = p;
      }
      row.push(fmt(maxP));
    }
    if (input.taskKind === "anomaly" && input.anomalyScores) {
      row.push(fmt(input.anomalyScores[i]!));
    }
    rows.push(row);
  }

  return { headers, rows };
}

/** CSV text for MET-15 export (row_id always present). */
export function predictionTableToCsv(table: PredictionTable): string {
  const esc = (s: string): string => {
    if (/[",\n\r]/.test(s)) return `"${s.replaceAll('"', '""')}"`;
    return s;
  };
  const lines = [table.headers.map(esc).join(",")];
  for (const row of table.rows) {
    lines.push(row.map(esc).join(","));
  }
  return lines.join("\n") + "\n";
}
