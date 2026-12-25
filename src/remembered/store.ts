/**
 * Remembered values: every configurable element starts from the software's values until the user
 * uses a configuration of it (a script run, a model created or trained, a prediction, a plot
 * drawn); from then on it starts from the last configuration used. "Reset to default" on the form
 * forgets it and goes back to the software's values.
 *
 * Keys: `model:<algorithm>`, `training:<algorithm>`, `data:script`, `data:fix`, `prediction:config`,
 * `plot:<chart kind>`. Values are stored as plain JSON (bigint as decimal text) and checked against
 * the element's parameters when read: a value no longer valid is ignored. Only configurations are
 * kept in the browser, never data, models or results.
 */
import { effect, signal } from "@preact/signals";
import { defaultsOf, validateParams, type ParamSpec, type ParamValues } from "../core/params";
import { canonicalJson, plainValue } from "../registry/canonical";
import { openConvenienceStore, type ConvenienceStore } from "../settings/convenience-storage";

export type DefaultKey = string;
export const SCRIPT_DEFAULT_KEY = "data:script";
export const FIX_DEFAULT_KEY = "data:fix";
export const PREDICTION_DEFAULT_KEY = "prediction:config";
export const modelDefaultKey = (algorithmId: string): DefaultKey => `model:${algorithmId}`;
export const trainingDefaultKey = (algorithmId: string): DefaultKey => `training:${algorithmId}`;
export const plotDefaultKey = (kind: string): DefaultKey => `plot:${kind}`;
const KEY_PATTERN = /^(model|training|plot):[\w.-]+$|^data:(script|fix)$|^prediction:config$/;

/** The last configuration used, per element. */
export const rememberedValues = signal<Record<DefaultKey, Record<string, unknown>>>({});

const isObj = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const same = (a: Record<string, unknown> | null | undefined, b: Record<string, unknown> | null | undefined) => canonicalJson(a ?? null) === canonicalJson(b ?? null);

// ── Parameters (model, training, plot) ───────────────────────────────────

/** Parameter types tied to one dataset: never part of a default. */
const DATA_BOUND = new Set(["columns", "column", "dataset", "datasets"]);
export const defaultable = (s: ParamSpec): boolean => !DATA_BOUND.has(s.type);

function revive(spec: ParamSpec, v: unknown): unknown {
  if (spec.type === "seed" && typeof v === "string" && /^\d+$/.test(v)) return BigInt(v);
  return v;
}

/** The stored values still valid for these parameters (each checked alone), revived. */
export function validValues(stored: Record<string, unknown>, specs: readonly ParamSpec[]): ParamValues {
  const out: ParamValues = {};
  for (const [name, raw] of Object.entries(stored)) {
    const spec = specs.find((s) => s.name === name);
    if (!spec || !defaultable(spec)) continue;
    const v = revive(spec, raw);
    const { dependsOn: _d, ...alone } = spec;
    if (!validateParams([alone], { [name]: v }).length) out[name] = v;
  }
  return out;
}

/** The software's values of these parameters (dataset-bound ones left out). */
export function softwareValues(specs: readonly ParamSpec[]): ParamValues {
  const d = defaultsOf(specs);
  return Object.fromEntries(specs.filter(defaultable).map((s) => [s.name, d[s.name]]));
}

/** Full values: the software's, then the given ones (only defaultable, valid parameters). */
export function normalizeValues(values: Record<string, unknown>, specs: readonly ParamSpec[]): ParamValues {
  return { ...softwareValues(specs), ...validValues(plainValue(values) as Record<string, unknown>, specs) };
}

/**
 * The remembered parameters that differ from the software's, for ParamForm (`personalDefaults`):
 * forms start from them.
 */
export function paramDefaults(key: DefaultKey, specs: readonly ParamSpec[]): ParamValues {
  const cur = rememberedValues.value[key];
  if (!cur) return {};
  const soft = softwareValues(specs);
  const valid = validValues(cur, specs);
  return Object.fromEntries(Object.entries(valid).filter(([k, v]) => !same({ v }, { v: soft[k] })));
}

// ── Changes ──────────────────────────────────────────────────────────────

/** A configuration was used: it becomes the starting point next time. */
export function recordUse(key: DefaultKey, values: Record<string, unknown>, _opts: { coalesce?: string } = {}): void {
  const plain = plainValue(values) as Record<string, unknown>;
  if (same(rememberedValues.value[key], plain)) return;
  rememberedValues.value = { ...rememberedValues.value, [key]: plain };
}

/** "Reset to default": forget what was remembered for this element. */
export function resetToSoftware(key: DefaultKey): void {
  if (!(key in rememberedValues.value)) return;
  const next = { ...rememberedValues.value };
  delete next[key];
  rememberedValues.value = next;
}

// ── Storage ──────────────────────────────────────────────────────────────

export const REMEMBERED_STORAGE_KEY = "spinoml.rememberedValues.v1";
let store: ConvenienceStore | null = null;
let loaded = false;

function parseRemembered(text: string): Record<DefaultKey, Record<string, unknown>> {
  const raw: unknown = JSON.parse(text);
  const out: Record<DefaultKey, Record<string, unknown>> = {};
  if (!isObj(raw)) return out;
  for (const [k, v] of Object.entries(raw)) if (KEY_PATTERN.test(k) && isObj(v)) out[k] = v;
  return out;
}

/** Load the remembered values (boot). Then every change is saved. A damaged value is ignored. */
export async function loadRememberedValues(force?: ConvenienceStore): Promise<void> {
  store = openConvenienceStore(force);
  try {
    const text = await store.get(REMEMBERED_STORAGE_KEY);
    if (text) rememberedValues.value = parseRemembered(text);
  } catch {
    rememberedValues.value = {};
  }
  loaded = true;
}

/** Test hook. */
export function resetRememberedForTests(): void {
  rememberedValues.value = {};
}

let timer: ReturnType<typeof setTimeout> | null = null;
effect(() => {
  const doc = rememberedValues.value;
  if (!loaded || !store) return;
  if (timer) clearTimeout(timer);
  const s = store;
  timer = setTimeout(() => void s.set(REMEMBERED_STORAGE_KEY, JSON.stringify(doc)).catch(() => undefined), 400);
});
