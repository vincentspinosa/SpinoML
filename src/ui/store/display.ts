/**
 * Fixed display values and size warnings: SpinoML has no preferences to set, these are the values it uses.
 */
import { signal } from "@preact/signals";
import { FACTORY_CELL_WARN_PRODUCT, FACTORY_MEMORY_WARN_BYTES } from "../../settings/defaults";

/** Above these sizes, Create & Train warns that the computation may be slow or run out of memory (F-32). */
export const sizeWarnings = signal({ memoryWarnBytes: FACTORY_MEMORY_WARN_BYTES, cellWarnProduct: FACTORY_CELL_WARN_PRODUCT });

/** Significant digits shown in tables and chart axes (results tables show two fewer). */
export const PRECISION = 6;
export const digits = (): number => PRECISION;

/** The one theme, dark (palette.css: the dark values apply on <body>). Charts and exports stay light. */
export function applyAppearance(): void {
  if (typeof document === "undefined" || !document.body) return;
  document.body.dataset.theme = "dark";
}
applyAppearance();
