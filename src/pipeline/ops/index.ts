/** Registers every operation family once (the single list — engines plan §2). */
import { hasOperation, registerOperation } from "../registry";
import type { OperationSpec } from "../spec";
import { combineOps } from "./combine";
import { dateOps } from "./dates";
import { encodeOps } from "./encode";
import { encodeOps2 } from "./encode2";
import { featureOps } from "./features";
import { imbalanceOps } from "./imbalance";
import { mathOps } from "./math";
import { missingOps } from "./missing";
import { missingOps2 } from "./missing2";
import { outlierOps } from "./outliers";
import { outlierOps2 } from "./outliers2";
import { reshapeOps } from "./reshape";
import { scaleOps } from "./scale";
import { selectOps } from "./select";
import { selectModelOps } from "./select-model";
import { splitOps } from "./split";
import { structureOps } from "./structure";
import { textOps } from "./text";
import { transformOps } from "./transform";
import { windowOps } from "./window";
import { extendedOps } from "./extended";

export const ALL_OPERATIONS: readonly OperationSpec[] = [
  ...structureOps,
  ...combineOps,
  ...reshapeOps,
  ...missingOps,
  ...missingOps2,
  ...outlierOps,
  ...outlierOps2,
  ...scaleOps,
  ...transformOps,
  ...encodeOps,
  ...encodeOps2,
  ...textOps,
  ...dateOps,
  ...windowOps,
  ...mathOps,
  ...featureOps,
  ...selectOps,
  ...selectModelOps,
  ...imbalanceOps,
  ...splitOps,
  ...extendedOps,
];

export function registerAllOperations(): void {
  for (const op of ALL_OPERATIONS) if (!hasOperation(op.id)) registerOperation(op);
}

registerAllOperations();
