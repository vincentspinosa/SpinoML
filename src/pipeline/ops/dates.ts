/**
 * Calendar features (Audit 01 DATE-*): parts of a date / datetime, differences,
 * cyclical encoding. Calendar fields are read on the WALL CLOCK the value was
 * written in (naive → as written; with an offset → local time at that offset),
 * which is what pandas' .dt accessors return for tz-aware data.
 */
import type { ColumnData } from "../../dataset/types";
import * as p2 from "../../engine/prep2-api";
import type { OperationSpec } from "../spec";
import { NUMERIC_TYPES, TEMPORAL_TYPES } from "../schema";
import type { ColumnSchema, DatasetSchema } from "../schema";
import { derivedId, newColumn, numericOf, py, pyList, rebuild, schemaInsertAfter, uniqueName } from "./util";

const DAY_MS = 86_400_000;

/** Wall-clock milliseconds (as if UTC) and absolute instant, or null when missing. */
export function wallClock(col: ColumnData, i: number): { wall: number; instant: number } | null {
  if (!col.valid[i]) return null;
  const v = col.values[i];
  if (typeof v === "string") {
    const t = Date.parse(`${v.slice(0, 10)}T00:00:00Z`);
    return Number.isFinite(t) ? { wall: t, instant: t } : null;
  }
  if (v && typeof v === "object" && "epochMs" in v) {
    const off = v.naive || v.offsetMinutes === null ? 0 : v.offsetMinutes * 60_000;
    return { wall: v.epochMs + off, instant: v.epochMs };
  }
  return null;
}

const PARTS = [
  "year",
  "quarter",
  "month",
  "day",
  "dayofweek",
  "dayofyear",
  "weekofyear",
  "hour",
  "minute",
  "second",
  "is_weekend",
  "is_month_start",
  "is_month_end",
  "is_quarter_start",
  "is_quarter_end",
  "is_year_start",
  "is_year_end",
  "day_name",
  "month_name",
] as const;
type Part = (typeof PARTS)[number];

function isoWeek(d: Date): number {
  const t = new Date(Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate()));
  const dow = (t.getUTCDay() + 6) % 7; // Monday = 0
  t.setUTCDate(t.getUTCDate() - dow + 3); // Thursday of this week
  const yearStart = Date.UTC(t.getUTCFullYear(), 0, 1);
  return 1 + Math.floor((t.getTime() - yearStart) / DAY_MS / 7);
}

const DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"];
const MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const TEXT_PARTS = new Set<string>(["day_name", "month_name"]);

/** Day or month name in English (pandas' default locale). */
export function nameOfPart(wall: number, part: "day_name" | "month_name"): string {
  const d = new Date(wall);
  return part === "day_name" ? DAY_NAMES[(d.getUTCDay() + 6) % 7]! : MONTH_NAMES[d.getUTCMonth()]!;
}

/** Integer calendar field (pandas conventions: dayofweek Monday = 0, ISO week). */
export function datePart(wall: number, part: Exclude<Part, "day_name" | "month_name">): number {
  const d = new Date(wall);
  const y = d.getUTCFullYear();
  const m = d.getUTCMonth();
  const day = d.getUTCDate();
  switch (part) {
    case "year":
      return y;
    case "quarter":
      return Math.floor(m / 3) + 1;
    case "month":
      return m + 1;
    case "day":
      return day;
    case "dayofweek":
      return (d.getUTCDay() + 6) % 7;
    case "dayofyear":
      return Math.round((Date.UTC(y, m, day) - Date.UTC(y, 0, 1)) / DAY_MS) + 1;
    case "weekofyear":
      return isoWeek(d);
    case "hour":
      return d.getUTCHours();
    case "minute":
      return d.getUTCMinutes();
    case "second":
      return d.getUTCSeconds();
    case "is_weekend":
      return (d.getUTCDay() + 6) % 7 >= 5 ? 1 : 0;
    case "is_month_start":
      return day === 1 ? 1 : 0;
    case "is_month_end":
      return new Date(Date.UTC(y, m + 1, 0)).getUTCDate() === day ? 1 : 0;
    case "is_quarter_start":
      return day === 1 && m % 3 === 0 ? 1 : 0;
    case "is_quarter_end":
      return m % 3 === 2 && new Date(Date.UTC(y, m + 1, 0)).getUTCDate() === day ? 1 : 0;
    case "is_year_start":
      return m === 0 && day === 1 ? 1 : 0;
    case "is_year_end":
      return m === 11 && day === 31 ? 1 : 0;
  }
}

const PANDAS: Record<Part, string> = {
  year: "dt.year",
  quarter: "dt.quarter",
  month: "dt.month",
  day: "dt.day",
  dayofweek: "dt.dayofweek",
  dayofyear: "dt.dayofyear",
  weekofyear: "dt.isocalendar().week",
  hour: "dt.hour",
  minute: "dt.minute",
  second: "dt.second",
  is_weekend: "dt.dayofweek.ge(5)",
  is_month_start: "dt.is_month_start",
  is_month_end: "dt.is_month_end",
  is_quarter_start: "dt.is_quarter_start",
  is_quarter_end: "dt.is_quarter_end",
  is_year_start: "dt.is_year_start",
  is_year_end: "dt.is_year_end",
  day_name: "dt.day_name()",
  month_name: "dt.month_name()",
};

const dateParts: OperationSpec = {
  id: "date_parts",
  version: 1,
  family: "date",
  label: "Date parts",
  doc: {
    summary: "Extract calendar fields from date / datetime columns: year, quarter, month, day, day of week (Monday = 0), day of year, ISO week, hour, minute, second, weekend / month / quarter / year start and end flags, and the day and month names (English).",
    reference: "pandas Series.dt accessors",
    notes: "Values with a UTC offset are read in their own local time.",
  },
  params: [
    { name: "parts", type: "list", items: "string", default: ["year", "month", "day", "dayofweek"], basic: true },
    { name: "dropOriginal", type: "bool", default: false },
  ],
  columns: { min: 1, types: TEMPORAL_TYPES },
  kind: "stateless",
  async apply(ds, cols, p) {
    const parts = p.parts as Part[];
    if (parts.length === 0) throw new Error("Choose at least one date part.");
    for (const x of parts) if (!PARTS.includes(x)) throw new Error(`Unknown date part "${x}" (${PARTS.join(", ")}).`);
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const insertAfter = new Map<string, ColumnData[]>();
    for (const c of cols) {
      const w = ds.rowIds.map((_, i) => wallClock(c, i));
      insertAfter.set(
        c.meta.id,
        parts.map((part) => {
          const name = uniqueName(`${c.meta.name}_${part}`, taken);
          taken.add(name);
          if (TEXT_PARTS.has(part)) return newColumn(derivedId(c.meta.id, part), name, "Text", w.map((x) => (x ? nameOfPart(x.wall, part as "day_name") : "")), w.map((x) => x !== null));
          return newColumn(derivedId(c.meta.id, part), name, "Integer", w.map((x) => BigInt(x ? datePart(x.wall, part as "year") : 0)), w.map((x) => x !== null));
        }),
      );
    }
    return { dataset: await rebuild(ds, { insertAfter, ...(p.dropOriginal ? { remove: new Set(cols.map((c) => c.meta.id)) } : {}) }) };
  },
  schemaEffect(schema, cols, p) {
    const taken = new Set(schema.columns.map((c) => c.name));
    let next: DatasetSchema = schema;
    for (const c of cols) {
      const add: ColumnSchema[] = (p.parts as string[]).map((part) => {
        const name = uniqueName(`${c.name}_${part}`, taken);
        taken.add(name);
        return { id: derivedId(c.id, part), name, type: TEXT_PARTS.has(part) ? "Text" : "Integer" };
      });
      next = schemaInsertAfter(next, c.id, add);
    }
    if (p.dropOriginal) next = { ...next, columns: next.columns.filter((x) => !cols.some((c) => c.id === x.id)) };
    return { schema: next };
  },
  codegen: (cols, p) => [
    ...cols.flatMap((c) => (p.parts as Part[]).map((part) => `df[${py(`${c}_${part}`)}] = pd.to_datetime(df[${py(c)}]).${PANDAS[part]}${TEXT_PARTS.has(part) ? "" : '.astype("Int64")'}`)),
    ...(p.dropOriginal ? [`df = df.drop(columns=${pyList(cols)})`] : []),
  ],
};

const UNIT_MS = { days: DAY_MS, hours: 3_600_000, minutes: 60_000, seconds: 1000 } as const;

const dateDiff: OperationSpec = {
  id: "date_difference",
  version: 1,
  family: "date",
  label: "Date difference",
  doc: {
    summary: "Elapsed time between two date / datetime columns (selected minus 'other'), or since a fixed reference date, in days, hours, minutes or seconds (fractional).",
    reference: "(df[a] - df[b]).dt.total_seconds() / unit",
    notes: "Uses absolute instants: values with different UTC offsets are compared correctly.",
  },
  params: [
    { name: "other", type: "column", default: null, nullable: true, basic: true },
    { name: "reference", type: "string", default: null, nullable: true, doc: "ISO date used when no other column is chosen." },
    { name: "unit", type: "enum", default: "days", choices: ["days", "hours", "minutes", "seconds"], basic: true },
  ],
  columns: { min: 1, types: TEMPORAL_TYPES },
  kind: "stateless",
  async apply(ds, cols, p) {
    const o = p.other ? ds.columns.find((c) => c.meta.id === p.other || c.meta.name === p.other) : null;
    if (p.other && !o) throw new Error("Other date column not found.");
    let ref: number | null = null;
    if (!o) {
      if (!p.reference) throw new Error("Choose another date column or a reference date.");
      ref = Date.parse(/T/.test(p.reference as string) ? (p.reference as string) : `${p.reference}T00:00:00Z`);
      if (!Number.isFinite(ref)) throw new Error(`Reference "${p.reference}" is not a date.`);
    }
    const unit = UNIT_MS[p.unit as keyof typeof UNIT_MS];
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const insertAfter = new Map<string, ColumnData[]>();
    for (const c of cols) {
      const vals: number[] = [];
      const ok: boolean[] = [];
      ds.rowIds.forEach((_, i) => {
        const a = wallClock(c, i);
        const b = o ? wallClock(o, i) : { instant: ref!, wall: ref! };
        ok.push(!!a && !!b);
        vals.push(a && b ? (a.instant - b.instant) / unit : 0);
      });
      const name = uniqueName(`${c.meta.name}_minus_${o ? o.meta.name : "ref"}_${p.unit}`, taken);
      taken.add(name);
      insertAfter.set(c.meta.id, [newColumn(derivedId(c.meta.id, `diff_${p.unit}`), name, "Float", vals, ok)]);
    }
    return { dataset: await rebuild(ds, { insertAfter }) };
  },
  schemaEffect(schema, cols, p) {
    const oname = p.other ? (schema.columns.find((c) => c.id === p.other || c.name === p.other)?.name ?? String(p.other)) : "ref";
    const taken = new Set(schema.columns.map((c) => c.name));
    let next = schema;
    for (const c of cols) {
      const name = uniqueName(`${c.name}_minus_${oname}_${p.unit}`, taken);
      taken.add(name);
      next = schemaInsertAfter(next, c.id, [{ id: derivedId(c.id, `diff_${p.unit}`), name, type: "Float" }]);
    }
    return { schema: next };
  },
  codegen: (cols, p) =>
    cols.map(
      (c) =>
        `df[${py(`${c}_minus_${p.other ?? "ref"}_${p.unit}`)}] = (pd.to_datetime(df[${py(c)}], utc=True) - ${p.other ? `pd.to_datetime(df[${py(String(p.other))}], utc=True)` : `pd.Timestamp(${py(String(p.reference))}, tz="UTC")`}).dt.total_seconds() / ${UNIT_MS[p.unit as keyof typeof UNIT_MS] / 1000}`,
    ),
};

const cyclical: OperationSpec = {
  id: "cyclical_encode",
  version: 1,
  family: "date",
  label: "Cyclical encoding",
  doc: {
    summary: "Map a periodic numeric value (hour, month, day of week, angle…) to two columns sin(2πx/period) and cos(2πx/period), so that the end of the cycle is close to its start.",
    formula: "x_sin = sin(2πx / P), x_cos = cos(2πx / P)",
  },
  params: [
    { name: "period", type: "number", default: 24, min: 0, basic: true, doc: "24 for hours, 12 for months (1–12), 7 for days of week…" },
    { name: "dropOriginal", type: "bool", default: false },
  ],
  columns: { min: 1, types: NUMERIC_TYPES },
  kind: "stateless",
  async apply(ds, cols, p, _s, ctx) {
    if (!((p.period as number) > 0)) throw new Error("The period must be positive.");
    const taken = new Set(ds.columns.map((c) => c.meta.name));
    const insertAfter = new Map<string, ColumnData[]>();
    for (const c of cols) {
      const { values, valid } = numericOf(c);
      const r = p2.cyclicalEncode(ctx.exports, values, valid, p.period as number);
      const s = uniqueName(`${c.meta.name}_sin`, taken);
      taken.add(s);
      const k = uniqueName(`${c.meta.name}_cos`, taken);
      taken.add(k);
      insertAfter.set(c.meta.id, [newColumn(derivedId(c.meta.id, "sin"), s, "Float", r.sin, r.valid), newColumn(derivedId(c.meta.id, "cos"), k, "Float", r.cos, [...r.valid])]);
    }
    return { dataset: await rebuild(ds, { insertAfter, ...(p.dropOriginal ? { remove: new Set(cols.map((c) => c.meta.id)) } : {}) }) };
  },
  schemaEffect(schema, cols, p) {
    const taken = new Set(schema.columns.map((c) => c.name));
    let next = schema;
    for (const c of cols) {
      const s = uniqueName(`${c.name}_sin`, taken);
      taken.add(s);
      const k = uniqueName(`${c.name}_cos`, taken);
      taken.add(k);
      next = schemaInsertAfter(next, c.id, [
        { id: derivedId(c.id, "sin"), name: s, type: "Float" },
        { id: derivedId(c.id, "cos"), name: k, type: "Float" },
      ]);
    }
    if (p.dropOriginal) next = { ...next, columns: next.columns.filter((x) => !cols.some((c) => c.id === x.id)) };
    return { schema: next };
  },
  codegen: (cols, p) => [
    ...cols.flatMap((c) => [
      `df[${py(`${c}_sin`)}] = np.sin(2 * np.pi * df[${py(c)}] / ${p.period})`,
      `df[${py(`${c}_cos`)}] = np.cos(2 * np.pi * df[${py(c)}] / ${p.period})`,
    ]),
    ...(p.dropOriginal ? [`df = df.drop(columns=${pyList(cols)})`] : []),
  ],
};

export const dateOps: OperationSpec[] = [dateParts, dateDiff, cyclical];
