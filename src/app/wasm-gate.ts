/**
 * Wasm-unavailable gate (no JS numerical fallback).
 * Blocks computation pages; landing / settings / system / privacy stay open.
 * Shows cause list and a known fix when one is available.
 */

import { t } from "../i18n/translate";

export type ComputationPage =
  | "import"
  | "preprocess"
  | "train"
  | "visualize"
  | "predict"
  | "data";

export const COMPUTATION_PAGES: readonly ComputationPage[] = [
  "import",
  "preprocess",
  "train",
  "visualize",
  "predict",
  "data",
] as const;

export function isComputationPage(page: string): page is ComputationPage {
  return (COMPUTATION_PAGES as readonly string[]).includes(page);
}

/** Pages that remain usable when Wasm failed to start. */
export function isWasmAllowedPage(page: string): boolean {
  return (
    page === "home" ||
    page === "privacy" ||
    page === "docs" ||
    page === "history"
  );
}

/**
 * Map a known cause string to a concrete fix hint (only when known).
 * Does not invent telemetry or remote diagnostics.
 */
export function knownFixForCause(cause: string): string | null {
  const c = cause.toLowerCase();
  if (c.includes("webassembly global is undefined") || c.includes("wasm is missing")) {
    return t("wasm.fix.enable");
  }
  if (c.includes("too old") || c.includes("browser is too old")) {
    return t("wasm.fix.upgrade");
  }
  if (c.includes("content blocker") || c.includes("enterprise policy") || c.includes("disabled by policy")) {
    return t("wasm.fix.policy");
  }
  if (c.includes("corrupt") || c.includes("incomplete")) {
    return t("wasm.fix.redownload");
  }
  if (c.includes("missing exports") || c.includes("smoke check failed")) {
    return t("wasm.fix.redownload");
  }
  return null;
}
