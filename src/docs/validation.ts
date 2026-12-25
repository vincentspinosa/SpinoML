/** Accuracy against reference libraries [D18]: validation/summary.json, trimmed and embedded by the build. */
import { VALIDATION_SUMMARY } from "../distribution/embedded";

export interface ValidationRow {
  id: string;
  label: string;
  reference: string | null;
  status: "verified" | "compared" | "named" | "reference_unavailable" | "failing" | "untested" | string;
  tests: { passed: number; failed: number; referenceUnavailable: number; skipped: number };
  parity: { cases: number; worst: { maxError: number; tolerance: number } | null };
  divergences: number;
}
export interface ValidationSummary {
  generatedAt: string;
  appVersion: string;
  totals: { suites: number; tests: number; passed: number; failed: number; referenceUnavailable: number; skipped: number; parityCases: number };
  algorithms: ValidationRow[];
  operations: ValidationRow[];
  metrics: ValidationRow[];
  charts?: ValidationRow[];
  annex?: ValidationRow[];
  /** Mutation score, engine hash and reference versions (Proving scientific accuracy §5, §6.3). */
  proof?: {
    mutation: { killed: number; total: number; equivalent: number; date: string } | null;
    engineSha256: string | null;
    python: string | null;
    libraries: Record<string, string | null> | null;
  };
}

let current = VALIDATION_SUMMARY as ValidationSummary | null;
export function validationSummary(): ValidationSummary | null {
  return current;
}
/** Tests: the summary read from the repository (the build embeds it). */
export function setValidationSummary(s: ValidationSummary | null): void {
  current = s;
}
