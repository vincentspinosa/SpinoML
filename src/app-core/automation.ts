/** An option that follows the detection ("auto") or holds the user's value ("manual"). Shared with the Node.js SDK. */
export interface AutomationValue<T> {
  /** "auto": follows the detection; "manual": the user's value. */
  mode: "auto" | "manual";
  value: T | null;
}

/** What a detection found: its value, how sure it is, why (and whether the user must choose). */
export interface Detected<T> {
  value: T;
  confidence: number;
  evidence: string;
  ambiguous?: boolean;
}
