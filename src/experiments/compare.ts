/**
 * MET-13 comparison compatibility.
 * Comparable only when evaluation row ids, target definition, label mapping,
 * metric settings, and positive label match exactly.
 */

import type { CompareDifference, CompareResult, ExperimentSnapshot } from "./types";

function sameStringList(a: readonly string[], b: readonly string[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function targetDefinition(e: ExperimentSnapshot): string {
  return `${e.targetName}|${e.metricKind}`;
}

/**
 * Block comparison when eval row ids or label mappings differ.
 * Other differences (train data, split, seed, preprocessing, algorithm) are
 * allowed but must be displayed — never hidden.
 */
export function compareExperiments(
  left: ExperimentSnapshot,
  right: ExperimentSnapshot,
): CompareResult {
  if (!sameStringList(left.evalRowIds, right.evalRowIds)) {
    return {
      ok: false,
      reason:
        "Comparison blocked (MET-13): evaluation row ids differ. Silent alignment is forbidden.",
    };
  }
  if (targetDefinition(left) !== targetDefinition(right)) {
    return {
      ok: false,
      reason:
        "Comparison blocked (MET-13): target definition differs.",
    };
  }
  const leftMap = left.labelMapping ?? [];
  const rightMap = right.labelMapping ?? [];
  if (
    (left.labelMapping == null) !== (right.labelMapping == null) ||
    !sameStringList(leftMap, rightMap)
  ) {
    return {
      ok: false,
      reason:
        "Comparison blocked (MET-13): label mapping differs.",
    };
  }
  if (
    left.metricSettings.primary !== right.metricSettings.primary ||
    left.metricSettings.higherBetter !== right.metricSettings.higherBetter
  ) {
    return {
      ok: false,
      reason:
        "Comparison blocked (MET-13): metric settings differ.",
    };
  }
  if (left.positiveLabel !== right.positiveLabel) {
    return {
      ok: false,
      reason:
        "Comparison blocked (MET-13): positive label differs.",
    };
  }

  const differences: CompareDifference[] = [];
  const maybeDiff = (field: string, a: string, b: string) => {
    if (a !== b) differences.push({ field, left: a, right: b });
  };
  maybeDiff("algorithmId", left.algorithmId, right.algorithmId);
  maybeDiff("seed", left.seed, right.seed);
  maybeDiff("splitKind", left.splitKind, right.splitKind);
  maybeDiff("datasetFingerprint", left.datasetFingerprint, right.datasetFingerprint);
  maybeDiff("nTrain", String(left.nTrain), String(right.nTrain));
  maybeDiff(
    "features",
    left.featureNames.join(","),
    right.featureNames.join(","),
  );
  maybeDiff("notes", left.notes, right.notes);

  const lv = left.metrics.primaryValue;
  const rv = right.metrics.primaryValue;
  const tie = lv === rv;
  const higher = left.metricSettings.higherBetter;
  let leftRankNote: string;
  if (tie) {
    leftRankNote =
      "Equal primary metric — shared rank; display order follows experiment creation order (MET-12)";
  } else if (higher) {
    leftRankNote =
      lv > rv ? "left ranks higher (higher-better metric)" : "right ranks higher (higher-better metric)";
  } else {
    leftRankNote =
      lv < rv ? "left ranks higher (lower-better metric)" : "right ranks higher (lower-better metric)";
  }

  return { ok: true, differences, tie, leftRankNote };
}
