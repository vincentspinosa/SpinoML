/**
 * Parameter form (UI plan U4.1), generated from the shared parameter schema (`core/params.ts`) for
 * operations, algorithms, search spaces and chart options. Basic / Full views (`basic` flag);
 * every field shows inline validation (bounds, choices, dependsOn) and its help text. Forms start
 * from the values remembered from the last use (`personalDefaults`); the element's one "Reset to
 * default" (ResetToDefault, under the form) goes back to the software's values.
 */
import { useState } from "preact/hooks";
import { defaultsOf, isActive, validateParams, type ParamSpec, type ParamValues } from "../../core/params";
import { t } from "../../i18n/translate";

export interface ParamFormProps {
  specs: readonly ParamSpec[];
  /** Values set so far (missing names use the default). */
  values: ParamValues;
  onChange(next: ParamValues): void;
  /** Column / dataset choices for `column(s)` and `dataset(s)` parameters. */
  columns?: Array<{ id: string; name: string }> | undefined;
  datasets?: Array<{ id: string; name: string }> | undefined;
  /** The values remembered from the last use that differ from the software's: the form starts from them. */
  personalDefaults?: ParamValues | undefined;
  /** Documentation page of what these parameters belong to (each "?" links to its parameter there). */
  docsHref?: string | undefined;
  view?: "basic" | "full" | undefined;
  onViewChange?: ((v: "basic" | "full") => void) | undefined;
  testId?: string;
}

/** Readable label from a camelCase name. */
export function labelOf(s: ParamSpec): string {
  if (s.label) return s.label;
  const words = s.name.replace(/([a-z0-9])([A-Z])/g, "$1 $2").replace(/_/g, " ").toLowerCase();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function displayValue(v: unknown): string {
  if (v === null) return t("param.none");
  if (v === undefined) return "—";
  if (typeof v === "bigint") return v.toString();
  if (Array.isArray(v)) return v.length ? v.join(", ") : t("param.emptyList");
  if (typeof v === "boolean") return v ? t("param.yes") : t("param.no");
  return String(v);
}

/** Errors of the form, by parameter name. */
export function fieldErrors(specs: readonly ParamSpec[], values: ParamValues): Record<string, string> {
  const out: Record<string, string> = {};
  for (const e of validateParams(specs, values)) {
    const m = /^"([^"]+)"/.exec(e) ?? /parameter "([^"]+)"/.exec(e);
    const key = m?.[1] ?? "_";
    out[key] = out[key] ? `${out[key]} ${e}` : e;
  }
  return out;
}

/** Which specs the view shows: Basic shows `basic: true` ones (all when none is flagged). */
export function visibleSpecs(specs: readonly ParamSpec[], values: ParamValues, view: "basic" | "full"): ParamSpec[] {
  const effective = { ...defaultsOf(specs), ...values };
  const anyBasic = specs.some((s) => s.basic);
  return specs.filter((s) => isActive(s, effective) && (view === "full" || !anyBasic || s.basic));
}

function sameValue(a: unknown, b: unknown): boolean {
  return JSON.stringify(a, (_k, v) => (typeof v === "bigint" ? v.toString() : v)) === JSON.stringify(b, (_k, v) => (typeof v === "bigint" ? v.toString() : v));
}

export function ParamForm({ specs, values, onChange, columns = [], datasets = [], personalDefaults = {}, docsHref, view = "basic", onViewChange, testId = "param-form" }: ParamFormProps) {
  const [help, setHelp] = useState<string | null>(null);
  const [drafts, setDrafts] = useState<Record<string, string>>({});
  const factory = defaultsOf(specs);
  const defaultFor = (s: ParamSpec) => (s.name in personalDefaults ? personalDefaults[s.name] : factory[s.name]);
  const effective = (s: ParamSpec) => (s.name in values && values[s.name] !== undefined ? values[s.name] : defaultFor(s));
  const errors = fieldErrors(specs, values);
  // Visibility follows the values in force (personal defaults included).
  const inForce = { ...personalDefaults, ...values };
  const shown = visibleSpecs(specs, inForce, view);
  // Parameters the full view adds (the link under the basic ones says how many).
  const more = visibleSpecs(specs, inForce, "full").length - shown.length;
  const set = (name: string, v: unknown) => onChange({ ...values, [name]: v });
  // A text being typed is shown as typed while it still gives the form's value; once the value
  // changed elsewhere (Reset to default), the value is shown.
  const draftOf = (s: ParamSpec, parse: (raw: string) => unknown): string | undefined => {
    const d = drafts[s.name];
    return d !== undefined && sameValue(parse(d), values[s.name]) ? d : undefined;
  };

  const field = (s: ParamSpec) => {
    const v = effective(s);
    const id = `${testId}-${s.name}`;
    const common = { id, "data-testid": id, "aria-invalid": !!errors[s.name], "aria-describedby": errors[s.name] ? `${id}-err` : undefined };
    switch (s.type) {
      case "bool":
        return <input type="checkbox" {...common} checked={v === true} onChange={(e) => set(s.name, (e.currentTarget as HTMLInputElement).checked)} />;
      case "enum":
        return (
          <select {...common} value={String((s.choices ?? []).indexOf(v as never))} onChange={(e) => set(s.name, (s.choices ?? [])[Number((e.currentTarget as HTMLSelectElement).value)])}>
            {(s.choices ?? []).map((c, i) => (
              <option key={i} value={String(i)}>
                {displayValue(c)}
              </option>
            ))}
          </select>
        );
      case "column":
        return (
          <select {...common} value={typeof v === "string" ? v : ""} onChange={(e) => set(s.name, (e.currentTarget as HTMLSelectElement).value || (s.nullable ? null : ""))}>
            <option value="">{s.nullable ? t("param.none") : t("auto.choose")}</option>
            {columns.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        );
      case "dataset":
        return (
          <select {...common} value={typeof v === "string" ? v : ""} onChange={(e) => set(s.name, (e.currentTarget as HTMLSelectElement).value)}>
            <option value="">{t("auto.choose")}</option>
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name}
              </option>
            ))}
          </select>
        );
      case "columns":
      case "datasets": {
        const opts = s.type === "columns" ? columns : datasets;
        const chosen = new Set(Array.isArray(v) ? (v as string[]) : []);
        return (
          <div class="param-multi" {...common} role="group">
            {opts.map((o) => (
              <label key={o.id} class="param-check">
                <input
                  type="checkbox"
                  checked={chosen.has(o.id)}
                  onChange={() => {
                    const n = new Set(chosen);
                    if (n.has(o.id)) n.delete(o.id);
                    else n.add(o.id);
                    set(s.name, opts.map((x) => x.id).filter((x) => n.has(x)));
                  }}
                />
                {o.name}
              </label>
            ))}
          </div>
        );
      }
      case "number":
      case "int": {
        const isNull = v === null;
        const text = draftOf(s, (raw) => (raw.trim() === "" ? undefined : Number.isFinite(Number(raw)) ? Number(raw) : NaN)) ?? (isNull ? "" : String(v ?? ""));
        return (
          <span class="param-number">
            <input
              type="number"
              {...common}
              step={s.type === "int" ? 1 : "any"}
              {...(s.min !== undefined ? { min: s.min } : {})}
              {...(s.max !== undefined ? { max: s.max } : {})}
              disabled={isNull}
              value={text}
              onInput={(e) => {
                const raw = (e.currentTarget as HTMLInputElement).value;
                setDrafts((d) => ({ ...d, [s.name]: raw }));
                const n = raw.trim() === "" ? NaN : Number(raw);
                set(s.name, Number.isFinite(n) ? n : raw === "" ? undefined : NaN);
              }}
            />
            {s.nullable ? (
              <label class="param-check">
                <input type="checkbox" checked={isNull} data-testid={`${id}-null`} onChange={(e) => set(s.name, (e.currentTarget as HTMLInputElement).checked ? null : (factory[s.name] ?? s.min ?? 0))} />
                {t("param.noLimit")}
              </label>
            ) : null}
          </span>
        );
      }
      case "list": {
        const text = draftOf(s, (raw) => { const parts = raw.split(",").map((x) => x.trim()).filter(Boolean); return s.items === "number" ? parts.map(Number) : parts; }) ?? (Array.isArray(v) ? (v as unknown[]).join(", ") : "");
        return (
          <input
            type="text"
            {...common}
            value={text}
            placeholder={s.items === "number" ? "1, 2.5, 10" : "a, b, c"}
            onInput={(e) => {
              const raw = (e.currentTarget as HTMLInputElement).value;
              setDrafts((d) => ({ ...d, [s.name]: raw }));
              const parts = raw.split(",").map((x) => x.trim()).filter(Boolean);
              set(s.name, s.items === "number" ? parts.map(Number) : parts);
            }}
          />
        );
      }
      case "seed":
        return <input type="text" inputMode="numeric" {...common} value={v === undefined || v === null ? "" : String(v)} onInput={(e) => set(s.name, (e.currentTarget as HTMLInputElement).value.trim())} />;
      default:
        return <input type="text" {...common} value={typeof v === "string" ? v : ""} onInput={(e) => set(s.name, (e.currentTarget as HTMLInputElement).value)} />;
    }
  };

  return (
    <div class="param-form" data-testid={testId}>
      {shown.map((s) => {
        const v = effective(s);
        const err = errors[s.name];
        return (
          <div key={s.name} class={`param-field${err ? " has-error" : ""}`}>
            <div class="param-head">
              <label for={`${testId}-${s.name}`}>{labelOf(s)}</label>
              {s.doc || docsHref ? (
                <button type="button" class="param-help" aria-expanded={help === s.name} aria-label={t("param.help", { name: labelOf(s) })} title={s.doc} onClick={() => setHelp(help === s.name ? null : s.name)}>
                  ?
                </button>
              ) : null}
            </div>
            {field(s)}
            {help === s.name && (s.doc || docsHref) ? (
              <p class="param-doc">
                {s.doc ?? ""}
                {docsHref ? (
                  <>
                    {s.doc ? " " : ""}
                    <a href={`${docsHref}#param-${s.name}`} data-testid={`${testId}-${s.name}-docs`}>
                      {t("docs.more")}
                    </a>
                  </>
                ) : null}
              </p>
            ) : null}
            {err ? (
              <p class="status-err param-error" id={`${testId}-${s.name}-err`} role="alert">
                {err}
              </p>
            ) : null}
          </div>
        );
      })}
      {onViewChange && specs.some((s) => s.basic) && (view === "full" || more > 0) ? (
        <button
          type="button"
          class="link-btn param-more"
          aria-expanded={view === "full"}
          data-testid={`${testId}-${view === "basic" ? "full" : "basic"}`}
          onClick={() => onViewChange(view === "basic" ? "full" : "basic")}
        >
          {view === "basic" ? t(more === 1 ? "param.showOneMore" : "param.showMore", { n: more }) : t("param.showFewer")}
        </button>
      ) : null}
      {errors._ ? <p class="status-err">{errors._}</p> : null}
    </div>
  );
}
