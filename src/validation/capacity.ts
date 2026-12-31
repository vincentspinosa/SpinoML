/**
 * The measured capacity: the time and the engine's memory of each algorithm and operation, by number of rows
 * (`npm run capacity`, which writes capacity-data.ts). The Documentation shows it.
 */

export interface CapacityPoint {
  rows: number;
  ms: number;
  /** Wasm linear memory after the job (it never shrinks: the job's peak). */
  engineBytes: number;
}
export interface CapacityEntry {
  label: string;
  points: CapacityPoint[];
  /** Smallest size that failed or exceeded the time budget, with the reason. */
  stoppedAt: { rows: number; reason: string } | null;
  /** ln ms = timeLogA + timeExponent · ln rows (null with fewer than two points). */
  fit: { timeLogA: number; timeExponent: number; memLogA: number; memExponent: number } | null;
}
export interface CapacityData {
  generatedAt: string | null;
  environment: string | null;
  benchFeatures: number;
  algorithm: Record<string, CapacityEntry>;
  operation: Record<string, CapacityEntry>;
}
