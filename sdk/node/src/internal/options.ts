/**
 * Option validation (SDK Implementation, Step 4 D T2). Options are given with SDK names
 * (snake_case); they are checked against the engine's ParamSpec — the same checks and wording as
 * `validateParams` — and returned with engine names (camelCase), only those the caller gave.
 * - Unknown keys are refused (with the closest names).
 * - `undefined` means "omitted" (the No-Code default applies); `false`, `0` and `""` are values.
 * - A parameter given while its `dependsOn` condition is false is refused (owner decision).
 */
import { defaultsOf, isActive, validateParams, type ParamSpec, type ParamValues } from "../../../../src/core/params";
import { OptionError } from "./errors";
import { snakeOf, type NameMap } from "./names";

/** Closest names (edit distance ≤ 2, or a prefix / contained name), best first. */
export function closest(name: string, known: readonly string[], max = 3): string[] {
  const d = (a: string, b: string) => {
    const row = Array.from({ length: b.length + 1 }, (_, j) => j);
    for (let i = 1; i <= a.length; i++) {
      let prev = row[0]!;
      row[0] = i;
      for (let j = 1; j <= b.length; j++) {
        const cur = row[j]!;
        row[j] = Math.min(row[j]! + 1, row[j - 1]! + 1, prev + (a[i - 1] === b[j - 1] ? 0 : 1));
        prev = cur;
      }
    }
    return row[b.length]!;
  };
  const lower = name.toLowerCase();
  return known
    .map((k) => ({ k, score: k.toLowerCase().includes(lower) || lower.includes(k.toLowerCase()) ? 0.5 : d(lower, k.toLowerCase()) }))
    .filter((x) => x.score <= 2)
    .sort((a, b) => a.score - b.score || a.k.localeCompare(b.k))
    .slice(0, max)
    .map((x) => x.k);
}

function isPlainObject(v: unknown): v is Record<string, unknown> {
  return !!v && typeof v === "object" && !Array.isArray(v) && (Object.getPrototypeOf(v) === Object.prototype || Object.getPrototypeOf(v) === null);
}

/**
 * Check `input` (SDK names) against `specs` (engine names); `names` maps the two (default: snakeOf).
 * Returns the given values under their engine names. `where` names the place in messages.
 */
export function validateOptions(specs: readonly ParamSpec[], input: unknown, where: string, names?: NameMap): ParamValues {
  if (input === undefined || input === null) return {};
  if (!isPlainObject(input)) throw new OptionError(`${where}: options must be an object.`, { where });
  const sdkOf = (engine: string) => names?.toSdk[engine] ?? snakeOf(engine);
  const bySdk = new Map(specs.map((s) => [sdkOf(s.name), s]));
  const out: ParamValues = {};
  const unknown: string[] = [];
  for (const [k, v] of Object.entries(input)) {
    const spec = bySdk.get(k);
    if (!spec) unknown.push(k);
    else if (v !== undefined) out[spec.name] = v;
  }
  if (unknown.length) {
    const known = [...bySdk.keys()];
    const hints = unknown.map((k) => {
      const c = closest(k, known);
      return `"${k}"${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}`;
    });
    throw new OptionError(`${where}: unknown option${unknown.length > 1 ? "s" : ""} ${hints.join(", ")}. Known options: ${known.length ? known.join(", ") : "none"}.`, { where, unknown, known });
  }
  // dependsOn: judged on the effective values (defaults filled in), as validateParams does.
  const effective: ParamValues = { ...defaultsOf(specs), ...out };
  for (const s of specs) {
    if (s.name in out && !isActive(s, effective)) {
      const dep = s.dependsOn!;
      throw new OptionError(
        `${where}: "${sdkOf(s.name)}" applies only when "${sdkOf(dep.name)}" is ${dep.values.map((v) => JSON.stringify(v)).join(" or ")} (it is ${JSON.stringify(effective[dep.name])}).`,
        { where, option: sdkOf(s.name), depends_on: sdkOf(dep.name), values: [...dep.values] },
      );
    }
  }
  const errors = validateParams(specs, out);
  if (errors.length) {
    // The engine's messages quote engine names: show the SDK names.
    const rename = (m: string) => m.replace(/"([A-Za-z0-9]+)"/g, (all, n: string) => (specs.some((s) => s.name === n) ? `"${sdkOf(n)}"` : all));
    throw new OptionError(`${where}: ${errors.map(rename).join(" ")}`, { where, problems: errors.map(rename) });
  }
  return out;
}
