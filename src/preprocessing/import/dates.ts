/**
 * P-03 date / datetime parse formats.
 * Default accepts only ISO-8601. Ambiguous day/month requires an explicit pick.
 */

export const DATE_FORMATS = [
  "YYYY-MM-DD",
  "YYYY/MM/DD",
  "DD/MM/YYYY",
  "MM/DD/YYYY",
  "DD-MM-YYYY",
  "MM-DD-YYYY",
] as const;

export type DateFormatId = (typeof DATE_FORMATS)[number];

/** Factory / default: ISO date only. */
export const FACTORY_DATE_FORMAT: DateFormatId = "YYYY-MM-DD";

const SEP: Record<DateFormatId, string> = {
  "YYYY-MM-DD": "-",
  "YYYY/MM/DD": "/",
  "DD/MM/YYYY": "/",
  "MM/DD/YYYY": "/",
  "DD-MM-YYYY": "-",
  "MM-DD-YYYY": "-",
};

export interface AmbiguityReport {
  /** True when the user must pick a format before Date inference. */
  ambiguous: boolean;
  matchingFormats: DateFormatId[];
  reason?: string;
}

function partsFor(
  format: DateFormatId,
  a: number,
  b: number,
  c: number,
): { y: number; m: number; d: number } | null {
  switch (format) {
    case "YYYY-MM-DD":
    case "YYYY/MM/DD":
      return { y: a, m: b, d: c };
    case "DD/MM/YYYY":
    case "DD-MM-YYYY":
      return { y: c, m: b, d: a };
    case "MM/DD/YYYY":
    case "MM-DD-YYYY":
      return { y: c, m: a, d: b };
  }
}

function isValidYmd(y: number, m: number, d: number): boolean {
  if (m < 1 || m > 12 || d < 1 || d > 31 || y < 1) return false;
  const dt = new Date(Date.UTC(y, m - 1, d));
  return (
    dt.getUTCFullYear() === y &&
    dt.getUTCMonth() === m - 1 &&
    dt.getUTCDate() === d
  );
}

function escapeRe(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Parse a date token with an explicit format → ISO YYYY-MM-DD or null. */
export function parseDateWithFormat(
  tok: string,
  format: DateFormatId,
): string | null {
  const t = tok.trim();
  const sep = SEP[format];
  const re = new RegExp(
    `^(\\d{1,4})${escapeRe(sep)}(\\d{1,2})${escapeRe(sep)}(\\d{1,4})$`,
  );
  const m = re.exec(t);
  if (!m) return null;
  const a = Number(m[1]);
  const b = Number(m[2]);
  const c = Number(m[3]);
  const p = partsFor(format, a, b, c);
  if (!p || !isValidYmd(p.y, p.m, p.d)) return null;
  if (
    (format === "YYYY-MM-DD" || format === "YYYY/MM/DD") &&
    !/^\d{4}$/.test(m[1]!)
  ) {
    return null;
  }
  return `${String(p.y).padStart(4, "0")}-${String(p.m).padStart(2, "0")}-${String(p.d).padStart(2, "0")}`;
}

const TIME_RE =
  /^(\d{2}):(\d{2}):(\d{2})(?:\.\d+)?(Z|[+-]\d{2}:?\d{2})?$/;

/** Parse datetime with an explicit date format. */
export function parseDatetimeToken(
  tok: string,
  dateFormat: DateFormatId,
): {
  epochMs: number;
  offsetMinutes: number | null;
  naive: boolean;
} | null {
  const t = tok.trim();
  const splitIdx = t.search(/[T ]/);
  if (splitIdx < 0) return null;
  const datePart = t.slice(0, splitIdx);
  const timePart = t.slice(splitIdx + 1);
  const isoDate = parseDateWithFormat(datePart, dateFormat);
  if (!isoDate) return null;
  const tm = TIME_RE.exec(timePart);
  if (!tm) return null;
  const offsetRaw = tm[4] ?? null;
  const clock = `${tm[1]}:${tm[2]}:${tm[3]}`;
  const ms = Date.parse(
    offsetRaw ? `${isoDate}T${clock}${offsetRaw}` : `${isoDate}T${clock}Z`,
  );
  if (Number.isNaN(ms)) return null;
  let offsetMinutes: number | null = null;
  if (offsetRaw && offsetRaw !== "Z") {
    const om = /^([+-])(\d{2}):?(\d{2})$/.exec(offsetRaw);
    if (om) {
      const sign = om[1] === "-" ? -1 : 1;
      offsetMinutes = sign * (Number(om[2]) * 60 + Number(om[3]));
    }
  } else if (offsetRaw === "Z") {
    offsetMinutes = 0;
  }
  return {
    epochMs: ms,
    offsetMinutes,
    naive: offsetRaw === null,
  };
}

export function matchesDateFormat(
  tokens: string[],
  format: DateFormatId,
): boolean {
  if (tokens.length === 0) return false;
  return tokens.every((t) => parseDateWithFormat(t, format) !== null);
}

/**
 * Detect when a date format must be picked (non-ISO or DMY/MDY ambiguity).
 */
export function analyzeDateAmbiguity(tokens: string[]): AmbiguityReport {
  const nonEmpty = tokens.map((t) => t.trim()).filter((t) => t.length > 0);
  if (nonEmpty.length === 0) {
    return { ambiguous: false, matchingFormats: [] };
  }

  if (nonEmpty.every((t) => parseDateWithFormat(t, "YYYY-MM-DD") !== null)) {
    return { ambiguous: false, matchingFormats: ["YYYY-MM-DD"] };
  }

  const matching = DATE_FORMATS.filter((f) => matchesDateFormat(nonEmpty, f));
  const dmy =
    matching.includes("DD/MM/YYYY") || matching.includes("DD-MM-YYYY");
  const mdy =
    matching.includes("MM/DD/YYYY") || matching.includes("MM-DD-YYYY");

  if (dmy && mdy) {
    return {
      ambiguous: true,
      matchingFormats: matching,
      reason:
        "Day/month order is ambiguous. Pick an explicit date format before committing Date columns (P-03).",
    };
  }

  if (matching.length === 0) {
    return { ambiguous: false, matchingFormats: [] };
  }

  const needsPick = matching.some((f) => f !== "YYYY-MM-DD");
  if (needsPick) {
    return {
      ambiguous: true,
      matchingFormats: matching,
      reason:
        "Non-ISO date tokens detected. Select a date format explicitly (P-03); locale guessing is refused.",
    };
  }
  return { ambiguous: false, matchingFormats: matching };
}

export function isIsoDateToken(tok: string): boolean {
  return parseDateWithFormat(tok.trim(), "YYYY-MM-DD") !== null;
}

export function isIsoDatetimeToken(tok: string): boolean {
  return (
    parseDatetimeToken(tok, "YYYY-MM-DD") !== null &&
    /^\d{4}-\d{2}-\d{2}[T ]/.test(tok.trim())
  );
}
