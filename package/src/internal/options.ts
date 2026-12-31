/**
 * Option validation: the options are checked against the engine's ParamSpec — the same names,
 * checks and wording as `validateParams` — and only those the caller gave are returned.
 * - Unknown keys are refused (with the closest names).
 * - `undefined` means "omitted" (the default applies); `false`, `0` and `""` are values.
 * - A parameter given while its `dependsOn` condition is false is refused.
 */
import { defaultsOf, isActive, validateParams, type ParamSpec, type ParamValues } from "../../../src/core/params";
import { OptionError } from "./errors";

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

/** The unknown names of a message, each with what to write instead: `"validation_data": use "validationData"`. */
export function unknownNames(names: readonly string[], known: readonly string[]): string {
  return names
    .map((k) => {
      const plain = k.replace(/_/g, "").toLowerCase();
      const same = known.find((x) => x.toLowerCase() === plain);
      if (same) return `"${k}": use "${same}"`;
      const c = closest(k, known);
      return `"${k}"${c.length ? ` (did you mean ${c.map((x) => `"${x}"`).join(" or ")}?)` : ""}`;
    })
    .join(", ");
}

/**
 * Check `input` against `specs`; returns the given values. `where` names the place in messages;
 * `elsewhere`: names the caller has already read, to suggest for a misspelled one.
 */
export function validateOptions(specs: readonly ParamSpec[], input: unknown, where: string, elsewhere: readonly string[] = []): ParamValues {
  if (input === undefined || input === null) return {};
  if (!isPlainObject(input)) throw new OptionError(`${where}: options must be an object.`, { where });
  const known = specs.map((s) => s.name);
  const unknown = Object.keys(input).filter((k) => !known.includes(k));
  if (unknown.length) {
    throw new OptionError(`${where}: unknown option${unknown.length > 1 ? "s" : ""} ${unknownNames(unknown, [...known, ...elsewhere])}. Known options: ${known.length ? known.join(", ") : "none"}.`, { where, unknown, known });
  }
  const out: ParamValues = Object.fromEntries(Object.entries(input).filter(([, v]) => v !== undefined)) as ParamValues;
  // dependsOn: judged on the effective values (defaults filled in), as validateParams does.
  const effective: ParamValues = { ...defaultsOf(specs), ...out };
  for (const s of specs) {
    if (s.name in out && !isActive(s, effective)) {
      const dep = s.dependsOn!;
      throw new OptionError(
        `${where}: "${s.name}" applies only when "${dep.name}" is ${dep.values.map((v) => JSON.stringify(v)).join(" or ")} (it is ${JSON.stringify(effective[dep.name])}).`,
        { where, option: s.name, dependsOn: dep.name, values: [...dep.values] },
      );
    }
  }
  const problems = validateParams(specs, out);
  if (problems.length) throw new OptionError(`${where}: ${problems.join(" ")}`, { where, problems });
  return out;
}
