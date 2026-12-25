export type {
  ForeignFormat,
  ForeignAlgorithmId,
  LinearForeignPayload,
  ForeignOffer,
  ForeignExportResult,
} from "./types";
export {
  PROVEN_LINEAR_FORMATS,
  PROVEN_LINEAR_ALGORITHMS,
  listForeignOffers,
  isForeignExportOffered,
} from "./catalog";
export {
  ForeignExportError,
  extractLinearState,
  buildLinearForeignPayload,
} from "./payload";

/**
 * Node-only materialize lives in `./materialize` — do **not** re-export it here.
 * The browser `file://` bundle imports this barrel; pulling `node:fs` / `child_process`
 * breaks `npm run build`. Owner/CLI tests import materialize directly.
 */

/** Browser-safe: JSON text of the foreign payload (research interchange). */
export function foreignPayloadToJson(payload: import("./types").LinearForeignPayload): string {
  return `${JSON.stringify(payload, null, 2)}\n`;
}
