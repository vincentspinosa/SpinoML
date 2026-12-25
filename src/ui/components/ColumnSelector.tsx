/**
 * Column selector (UI plan U4.2, audit 4.3): bound to the engine `ColumnSelector`.
 * - Include / Exclude mode;
 * - explicit pick list with search, select all / none / invert, sort by name, type or missing %;
 * - rule builder (type, role, name pattern, missing %, cardinality; any / all);
 * - live "resolves to N columns" with type, missing % and role badges (resolution by the engine's
 *   `resolveSelector`, so target / ID / excluded columns are never matched by rules — 4.3.3);
 * - columns an operation cannot take are greyed with the reason, and a one-click fix inserts a
 *   cast step (4.3.6).
 */
import { useMemo, useState } from "preact/hooks";
import { resolveSelector, PROTECTED_ROLES, type ColumnSelector as Selector, type SelectorRule, type TypeGroup } from "../../pipeline/selector";
import type { ColumnSchema, DatasetSchema } from "../../pipeline/schema";
import type { Role, RoleMap } from "../../workspace/roles";
import { ROLES } from "../../workspace/roles";
import type { StoredColumnType } from "../../dataset/types";
import { t } from "../../i18n/translate";

export interface ColumnRequirementLike {
  min: number;
  max?: number;
  types?: readonly StoredColumnType[];
}

export interface ColumnSelectorProps {
  schema: DatasetSchema;
  roles: RoleMap;
  value: Selector;
  onChange(next: Selector): void;
  requirement?: ColumnRequirementLike | null;
  /** Wording: a preparation step (default) or the model's features (Train). */
  context?: "step" | "features";
  /** One-click fix for a column of the wrong type: insert a cast step before this one. */
  onInsertCast?: (columnId: string, to: StoredColumnType) => void;
  testId?: string;
}

const TYPE_GROUPS: TypeGroup[] = ["numeric", "categorical", "text", "temporal", "Integer", "Float", "Boolean", "Categorical", "Text", "Date", "Datetime"];
const OPS = ["<", "<=", ">", ">=", "=="] as const;

/** Columns added / removed between two resolutions (shown before a run, 4.3.3 safeguard). */
export function selectionDiff(previous: readonly string[], next: readonly string[]): { added: string[]; removed: string[] } {
  const p = new Set(previous);
  const n = new Set(next);
  return { added: next.filter((id) => !p.has(id)), removed: previous.filter((id) => !n.has(id)) };
}

/** Why a column cannot be used by the operation (null when it can). */
export function columnProblem(c: ColumnSchema, req: ColumnRequirementLike | null | undefined): string | null {
  if (!req?.types || req.types.includes(c.type)) return null;
  return t("colsel.wrongType", { type: c.type, accepted: req.types.join(", ") });
}

/** Cast target that would make a column acceptable (numeric first). */
export function castTarget(req: ColumnRequirementLike | null | undefined): StoredColumnType | null {
  if (!req?.types?.length) return null;
  if (req.types.includes("Float")) return "Float";
  if (req.types.includes("Categorical")) return "Categorical";
  return req.types[0]!;
}

function defaultRule(by: SelectorRule["by"]): SelectorRule {
  switch (by) {
    case "type":
      return { by: "type", types: ["numeric"] };
    case "role":
      return { by: "role", roles: ["feature"] };
    case "name":
      return { by: "name", match: "contains", value: "" };
    default:
      return { by, op: "<=", value: by === "missingPct" ? 10 : 20 };
  }
}

/** Messages worded for the model's features instead of a step. */
const FEATURE_KEYS = new Set(["colsel.rulesProtect", "colsel.tooFew", "colsel.tooMany", "colsel.invalidChosen"]);

export function ColumnSelector({ schema, roles, value, onChange, requirement, onInsertCast, context = "step", testId = "colsel" }: ColumnSelectorProps) {
  const k = (key: string) => (context === "features" && FEATURE_KEYS.has(key) ? `${key}.features` : key);
  const [search, setSearch] = useState("");
  const [sortBy, setSortBy] = useState<"order" | "name" | "type" | "missing">("order");
  const resolved = useMemo(() => resolveSelector(value, schema, roles), [JSON.stringify(value), schema, roles]);
  const chosen = new Set(resolved.columns.map((c) => c.id));
  const explicit = new Set(value.explicit);
  const listed = schema.columns
    .filter((c) => !search.trim() || c.name.toLowerCase().includes(search.trim().toLowerCase()))
    .slice()
    .sort((a, b) =>
      sortBy === "name" ? a.name.localeCompare(b.name) : sortBy === "type" ? a.type.localeCompare(b.type) : sortBy === "missing" ? (b.missingPct ?? 0) - (a.missingPct ?? 0) : 0,
    );
  const setExplicit = (ids: Set<string>) => onChange({ ...value, explicit: schema.columns.map((c) => c.id).filter((id) => ids.has(id)) });
  const setRules = (rules: SelectorRule[]) => onChange({ ...value, rules });
  const role = (id: string): Role => roles[id] ?? "feature";
  const tooFew = requirement && resolved.columns.length < requirement.min;
  const tooMany = requirement && requirement.max !== undefined && resolved.columns.length > requirement.max;
  const invalid = resolved.columns.filter((c) => columnProblem(c, requirement));

  return (
    <div class="column-selector" data-testid={testId}>
      <div class="colsel-mode" role="radiogroup" aria-label={t("colsel.mode")}>
        {(["include", "exclude"] as const).map((m) => (
          <label key={m} class="param-check">
            <input type="radio" name={`${testId}-mode`} checked={value.mode === m} data-testid={`${testId}-mode-${m}`} onChange={() => onChange({ ...value, mode: m })} />
            {t(`colsel.mode.${m}`)}
          </label>
        ))}
      </div>
      <p class="hint">{value.mode === "include" ? t("colsel.mode.includeHelp") : t("colsel.mode.excludeHelp")}</p>

      <div class="colsel-tools">
        <input type="search" placeholder={t("colsel.search")} aria-label={t("colsel.search")} value={search} data-testid={`${testId}-search`} onInput={(e) => setSearch((e.currentTarget as HTMLInputElement).value)} />
        <select aria-label={t("colsel.sort")} value={sortBy} onChange={(e) => setSortBy((e.currentTarget as HTMLSelectElement).value as typeof sortBy)}>
          <option value="order">{t("colsel.sort.order")}</option>
          <option value="name">{t("colsel.sort.name")}</option>
          <option value="type">{t("colsel.sort.type")}</option>
          <option value="missing">{t("colsel.sort.missing")}</option>
        </select>
        <button type="button" class="link-btn" data-testid={`${testId}-all`} onClick={() => setExplicit(new Set([...explicit, ...listed.map((c) => c.id)]))}>
          {t("colsel.all")}
        </button>
        <button type="button" class="link-btn" data-testid={`${testId}-none`} onClick={() => setExplicit(new Set([...explicit].filter((id) => !listed.some((c) => c.id === id))))}>
          {t("colsel.none")}
        </button>
        <button type="button" class="link-btn" data-testid={`${testId}-invert`} onClick={() => setExplicit(new Set([...[...explicit].filter((id) => !listed.some((c) => c.id === id)), ...listed.filter((c) => !explicit.has(c.id)).map((c) => c.id)]))}>
          {t("colsel.invert")}
        </button>
      </div>

      <ul class="colsel-list" data-testid={`${testId}-list`}>
        {listed.map((c) => {
          const problem = columnProblem(c, requirement);
          const r = role(c.id);
          return (
            <li key={c.id} class={`${problem ? "is-invalid" : ""}${chosen.has(c.id) ? " is-chosen" : ""}`}>
              <label class="param-check">
                <input type="checkbox" checked={explicit.has(c.id)} data-testid={`${testId}-c-${c.id}`} onChange={() => {
                  const n = new Set(explicit);
                  if (n.has(c.id)) n.delete(c.id);
                  else n.add(c.id);
                  setExplicit(n);
                }} />
                <span>{c.name}</span>
              </label>
              <span class="badge">{c.type}</span>
              {c.missingPct !== undefined && c.missingPct > 0 ? <span class="badge badge-warn">{t("colsel.missing", { pct: Math.round(c.missingPct * 10) / 10 })}</span> : null}
              {r !== "feature" ? <span class={`badge${PROTECTED_ROLES.has(r) ? " badge-warn" : ""}`}>{t(`role.${r}`)}</span> : null}
              {problem ? (
                <span class="hint colsel-problem">
                  {problem}
                  {onInsertCast && castTarget(requirement) ? (
                    <>
                      {" "}
                      <button type="button" class="link-btn" data-testid={`${testId}-cast-${c.id}`} onClick={() => onInsertCast(c.id, castTarget(requirement)!)}>
                        {t("colsel.castFix", { to: castTarget(requirement)! })}
                      </button>
                    </>
                  ) : null}
                </span>
              ) : null}
            </li>
          );
        })}
      </ul>

      <fieldset class="colsel-rules">
        <legend>{t("colsel.rules")}</legend>
        {value.rules.length > 1 ? (
          <label class="param-check">
            {t("colsel.combine")}{" "}
            <select value={value.combine ?? "any"} onChange={(e) => onChange({ ...value, combine: (e.currentTarget as HTMLSelectElement).value as "any" | "all" })}>
              <option value="any">{t("colsel.combine.any")}</option>
              <option value="all">{t("colsel.combine.all")}</option>
            </select>
          </label>
        ) : null}
        {value.rules.map((rule, i) => (
          <div key={i} class="colsel-rule" data-testid={`${testId}-rule-${i}`}>
            <RuleEditor rule={rule} onChange={(r) => setRules(value.rules.map((x, j) => (j === i ? r : x)))} />
            <button type="button" class="link-btn" aria-label={t("colsel.removeRule")} onClick={() => setRules(value.rules.filter((_, j) => j !== i))}>
              {t("colsel.removeRule")}
            </button>
          </div>
        ))}
        <label class="param-check">
          {t("colsel.addRule")}{" "}
          <select
            value=""
            data-testid={`${testId}-add-rule`}
            onChange={(e) => {
              const by = (e.currentTarget as HTMLSelectElement).value as SelectorRule["by"];
              if (by) setRules([...value.rules, defaultRule(by)]);
              (e.currentTarget as HTMLSelectElement).value = "";
            }}
          >
            <option value="">{t("auto.choose")}</option>
            {(["type", "role", "name", "missingPct", "cardinality"] as const).map((b) => (
              <option key={b} value={b}>
                {t(`colsel.rule.${b}`)}
              </option>
            ))}
          </select>
        </label>
        <p class="hint">{t(k("colsel.rulesProtect"))}</p>
      </fieldset>

      <div class={`colsel-result${tooFew || tooMany || invalid.length ? " has-error" : ""}`} data-testid={`${testId}-result`}>
        <strong>{t("colsel.resolves", { n: resolved.columns.length })}</strong>
        {resolved.columns.length ? (
          <span class="colsel-chips">
            {resolved.columns.map((c) => (
              <span key={c.id} class="badge">
                {c.name}
              </span>
            ))}
          </span>
        ) : null}
        {tooFew ? <p class="status-err">{t(k("colsel.tooFew"), { min: requirement!.min })}</p> : null}
        {tooMany ? <p class="status-err">{t(k("colsel.tooMany"), { max: requirement!.max! })}</p> : null}
        {invalid.length ? <p class="status-err">{t(k("colsel.invalidChosen"), { names: invalid.map((c) => c.name).join(", ") })}</p> : null}
        {resolved.protectedByRole.length ? (
          <p class="hint" data-testid={`${testId}-protected`}>
            {t("colsel.protected", { names: resolved.protectedByRole.map((id) => schema.columns.find((c) => c.id === id)?.name ?? id).join(", ") })}
          </p>
        ) : null}
        {resolved.unknownExplicit.length ? <p class="status-err">{t("colsel.unknown", { ids: resolved.unknownExplicit.join(", ") })}</p> : null}
        {resolved.unresolvedRules.length ? <p class="hint">{t("colsel.unresolved", { rules: resolved.unresolvedRules.join(", ") })}</p> : null}
      </div>
    </div>
  );
}

function RuleEditor({ rule, onChange }: { rule: SelectorRule; onChange(r: SelectorRule): void }) {
  if (rule.by === "type") {
    return (
      <span class="colsel-rule-body">
        {t("colsel.rule.type")}:{" "}
        {TYPE_GROUPS.map((g) => (
          <label key={g} class="param-check">
            <input type="checkbox" checked={rule.types.includes(g)} onChange={() => onChange({ ...rule, types: rule.types.includes(g) ? rule.types.filter((x) => x !== g) : [...rule.types, g] })} />
            {g}
          </label>
        ))}
      </span>
    );
  }
  if (rule.by === "role") {
    return (
      <span class="colsel-rule-body">
        {t("colsel.rule.role")}:{" "}
        {ROLES.map((r) => (
          <label key={r} class="param-check">
            <input type="checkbox" checked={rule.roles.includes(r)} onChange={() => onChange({ ...rule, roles: rule.roles.includes(r) ? rule.roles.filter((x) => x !== r) : [...rule.roles, r] })} />
            {t(`role.${r}`)}
          </label>
        ))}
      </span>
    );
  }
  if (rule.by === "name") {
    return (
      <span class="colsel-rule-body">
        {t("colsel.rule.name")}{" "}
        <select value={rule.match} onChange={(e) => onChange({ ...rule, match: (e.currentTarget as HTMLSelectElement).value as typeof rule.match })}>
          {(["contains", "prefix", "suffix", "equals", "regex"] as const).map((m) => (
            <option key={m} value={m}>
              {t(`colsel.match.${m}`)}
            </option>
          ))}
        </select>{" "}
        <input type="text" value={rule.value} aria-label={t("colsel.rule.name")} onInput={(e) => onChange({ ...rule, value: (e.currentTarget as HTMLInputElement).value })} />{" "}
        <label class="param-check">
          <input type="checkbox" checked={!!rule.caseSensitive} onChange={(e) => onChange({ ...rule, caseSensitive: (e.currentTarget as HTMLInputElement).checked })} />
          {t("colsel.caseSensitive")}
        </label>
      </span>
    );
  }
  return (
    <span class="colsel-rule-body">
      {t(`colsel.rule.${rule.by}`)}{" "}
      <select value={rule.op} onChange={(e) => onChange({ ...rule, op: (e.currentTarget as HTMLSelectElement).value as typeof rule.op })}>
        {OPS.map((o) => (
          <option key={o} value={o}>
            {o}
          </option>
        ))}
      </select>{" "}
      <input type="number" value={String(rule.value)} aria-label={t(`colsel.rule.${rule.by}`)} onInput={(e) => onChange({ ...rule, value: Number((e.currentTarget as HTMLInputElement).value) })} />
    </span>
  );
}

/** Before a run: the selection changed since the last run → show what changed and ask (4.3.3). */
export function ResolutionDiff({ previous, next, names, onConfirm, onCancel }: { previous: string[]; next: string[]; names: Record<string, string>; onConfirm(): void; onCancel(): void }) {
  const d = selectionDiff(previous, next);
  if (!d.added.length && !d.removed.length) return null;
  const n = (ids: string[]) => ids.map((id) => names[id] ?? id).join(", ");
  return (
    <div class="result-card result-warning" data-testid="resolution-diff">
      <h3>{t("colsel.diff.title")}</h3>
      {d.added.length ? <p>{t("colsel.diff.added", { names: n(d.added) })}</p> : null}
      {d.removed.length ? <p>{t("colsel.diff.removed", { names: n(d.removed) })}</p> : null}
      <div class="result-actions">
        <button type="button" class="primary" data-testid="resolution-diff-confirm" onClick={onConfirm}>
          {t("colsel.diff.confirm")}
        </button>{" "}
        <button type="button" onClick={onCancel}>
          {t("common.cancel")}
        </button>
      </div>
    </div>
  );
}
