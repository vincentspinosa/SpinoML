/**
 * Locale-aware number tokens.
 *
 * - Decimal mark "." or ",", thousands separator none / "," / "." / " " / "'"
 *   (" " also matches NBSP U+00A0 and narrow NBSP U+202F).
 * - Consistent prefix / suffix per column (currency, %, units) stripped before
 *   parsing: "€1 200,50", "12 %", "3.5 kg".
 *
 * Detection never guesses on ambiguous evidence: "1,234" alone can be 1234 or
 * 1.234, so it yields confidence < 1 and an explanation instead of a silent pick.
 */

export type DecimalMark = "." | ",";
export type ThousandsSeparator = null | "," | "." | " " | "'";

/** Result of an automatic detection, with its reason. */
export interface Detection<T> {
  value: T;
  /** 0 … 1. Below 1 means the evidence is incomplete or conflicting. */
  confidence: number;
  /** Plain-language reason, with example tokens. */
  evidence: string;
}

export interface NumberFormat {
  decimal: DecimalMark;
  thousands: ThousandsSeparator;
}

export interface NumericAffix {
  prefix: string;
  suffix: string;
}

const SPACE_LIKE = /[ \u00a0\u202f]/g;
const PLAIN_NUMBER = /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;
const INF = new Set(["inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"]);

function escapeRe(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/**
 * Canonical "." decimal string for a token under `fmt` (and `affix`), or null
 * when the token is not a number in that format. Thousands groups must be
 * well-formed (1–3 leading digits, then groups of exactly 3).
 */
export function normalizeNumberToken(
  token: string,
  fmt: NumberFormat,
  affix: NumericAffix | null = null,
): string | null {
  let t = token.trim();
  if (affix) {
    if (!t.startsWith(affix.prefix) || !t.endsWith(affix.suffix)) return null;
    t = t.slice(affix.prefix.length, t.length - affix.suffix.length).trim();
  }
  if (INF.has(t.toLowerCase())) return t;
  if (fmt.thousands !== null) {
    const th = fmt.thousands === " " ? "[ \\u00a0\\u202f]" : escapeRe(fmt.thousands);
    const dec = escapeRe(fmt.decimal);
    const grouped = new RegExp(`^[+-]?\\d{1,3}(?:${th}\\d{3})+(?:${dec}\\d*)?(?:[eE][+-]?\\d+)?$`);
    if (grouped.test(t)) {
      t = fmt.thousands === " " ? t.replace(SPACE_LIKE, "") : t.split(fmt.thousands).join("");
    }
  }
  if (fmt.decimal === ",") {
    if (t.includes(".")) return null; // "." is not a decimal mark here
    t = t.replace(",", ".");
  } else if (t.includes(",")) {
    return null;
  }
  return PLAIN_NUMBER.test(t) ? t : null;
}

/**
 * Number-like core of a token for evidence counting. Only bare numbers or
 * numbers with an accepted affix count ("€1.234,5", "12,5 %"); free text such
 * as "Room 3,5" or "v1.2.3" is ignored.
 */
function core(token: string): string | null {
  const m = /^([^\d+\-.,]*?)\s*([+-]?\d[\d.,' \u00a0\u202f]*?)([^\d]*)$/.exec(token.trim());
  if (!m) return null;
  if (!isAutoAffix(m[1]!, m[3]!)) return null;
  return m[2]!.trim();
}

/**
 * Detect decimal mark and thousands separator from all cell tokens of a file.
 * `fieldSeparator` is excluded as a thousands candidate.
 */
export function detectNumberFormat(
  tokens: Iterable<string>,
  fieldSeparator: string,
): { decimal: Detection<DecimalMark>; thousands: Detection<ThousandsSeparator> } {
  let commaDec = 0;
  let dotDec = 0;
  const thousandsSeen = new Map<string, number>();
  let ambiguous = 0;
  const ambiguousBy: Record<string, number> = { ",": 0, ".": 0 };
  const ex: Record<string, string> = {};
  for (const raw of tokens) {
    const c = core(raw);
    if (!c || !/\d/.test(c)) continue;
    const hasDot = c.includes(".");
    const hasComma = c.includes(",");
    if (hasDot && hasComma) {
      // The mark that comes last is the decimal mark; the other groups thousands.
      const dec = c.lastIndexOf(",") > c.lastIndexOf(".") ? "," : ".";
      if (dec === ",") commaDec++;
      else dotDec++;
      const th = dec === "," ? "." : ",";
      thousandsSeen.set(th, (thousandsSeen.get(th) ?? 0) + 1);
      ex[`both${dec}`] ??= raw.trim();
      continue;
    }
    const sp = /[ \u00a0\u202f']/.exec(c);
    if (sp && /^[+-]?\d{1,3}(?:[ \u00a0\u202f']\d{3})+(?:[.,]\d+)?$/.test(c)) {
      const th = sp[0] === "'" ? "'" : " ";
      thousandsSeen.set(th, (thousandsSeen.get(th) ?? 0) + 1);
      ex[`th${th}`] ??= raw.trim();
      if (/,\d+$/.test(c)) commaDec++;
      if (/\.\d+$/.test(c)) dotDec++;
      continue;
    }
    for (const [mark, other] of [[",", "."], [".", ","]] as const) {
      if (!c.includes(mark) || c.includes(other)) continue;
      const n = c.split(mark).length - 1;
      if (n >= 2) {
        // 1.234.567 → the mark groups thousands, so the decimal is the other one.
        if (/^[+-]?\d{1,3}(?:[.,]\d{3})+$/.test(c)) {
          thousandsSeen.set(mark, (thousandsSeen.get(mark) ?? 0) + 1);
          if (other === ",") commaDec++;
          else dotDec++;
          ex[`multi${mark}`] ??= raw.trim();
        }
      } else if (/^[+-]?\d{1,3}[.,]\d{3}$/.test(c)) {
        ambiguous++; // 1,234 / 1.234: thousands or decimal?
        ambiguousBy[mark] = (ambiguousBy[mark] ?? 0) + 1;
        ex[`amb${mark}`] ??= raw.trim();
      } else if (mark === ",") {
        commaDec++;
        ex.dec_comma ??= raw.trim();
      } else {
        dotDec++;
        ex.dec_dot ??= raw.trim();
      }
    }
  }
  // Decimal mark
  let decimal: Detection<DecimalMark>;
  if (commaDec === 0 && dotDec === 0) {
    decimal = {
      value: ".",
      confidence: ambiguous ? 0.5 : 1,
      evidence: ambiguous
        ? `No unambiguous decimal value; "." assumed. Values like "${ex["amb,"] ?? ex["amb."]}" could be thousands or decimals: choose explicitly if needed.`
        : 'No decimal values with a "," mark; "." used.',
    };
  } else {
    const value: DecimalMark = commaDec > dotDec ? "," : ".";
    const win = Math.max(commaDec, dotDec);
    const lose = Math.min(commaDec, dotDec);
    const example = value === "," ? (ex.dec_comma ?? ex["both,"] ?? ex["multi."]) : (ex.dec_dot ?? ex["both."] ?? ex["multi,"]);
    decimal = {
      value,
      confidence: win / (win + lose),
      evidence:
        `${win} value(s) use "${value}" as the decimal mark (e.g. "${example}")` +
        (lose ? `; ${lose} value(s) suggest the other mark: check the file.` : "."),
    };
  }
  // Thousands separator: only an unambiguous grouping counts.
  const candidates = [...thousandsSeen.entries()].filter(
    ([t]) => t !== decimal.value && t !== fieldSeparator,
  );
  candidates.sort((a, b) => b[1] - a[1]);
  let thousands: Detection<ThousandsSeparator>;
  // Best guess for values like "1,234" only:
  // the mark that is not the decimal mark groups thousands. Confidence 0.5 = shown as ambiguous.
  const guess = decimal.value === "." ? "," : ".";
  if (candidates.length === 0 && (ambiguousBy[guess] ?? 0) > 0 && (ambiguousBy[decimal.value] ?? 0) === 0) {
    return {
      decimal,
      thousands: {
        value: guess as ThousandsSeparator,
        confidence: 0.5,
        evidence: `Ambiguous: values like "${ex[`amb${guess}`]}" read as thousands grouped with "${guess}" (${(ambiguousBy[guess] ?? 0)} value(s)). If they are decimals, choose "${guess}" as the decimal mark instead.`,
      },
    };
  }
  if (candidates.length === 0) {
    thousands = {
      value: null,
      confidence: ambiguous && decimal.value === "." ? 0.5 : 1,
      evidence:
        ambiguous && decimal.value === "."
          ? `Values like "${ex["amb,"] ?? ex["amb."]}" may use a thousands separator; none applied automatically.`
          : "No thousands grouping found.",
    };
  } else {
    const [t, k] = candidates[0]!;
    const total = candidates.reduce((s, c) => s + c[1], 0);
    const label = t === " " ? "space" : `"${t}"`;
    thousands = {
      value: t as ThousandsSeparator,
      confidence: k / total,
      evidence: `${k} value(s) group thousands with ${label} (e.g. "${ex[`th${t}`] ?? ex[`multi${t}`] ?? ex[`both${decimal.value}`]}").`,
    };
  }
  return { decimal, thousands };
}

const CURRENCY = "€$£¥₹₩₽₺₪₫฿¢";
const UNITS = new Set([
  "kg", "g", "mg", "µg", "t", "lb", "lbs", "oz", "km", "m", "cm", "mm", "µm", "nm", "mi", "ft", "in",
  "l", "L", "ml", "mL", "cl", "dl", "s", "ms", "µs", "min", "h", "hr", "d", "yr", "°C", "°F", "°", "K",
  "W", "kW", "MW", "kWh", "Wh", "V", "mV", "A", "mA", "Hz", "kHz", "MHz", "GHz", "Pa", "kPa", "hPa",
  "bar", "mbar", "B", "KB", "kB", "MB", "GB", "TB", "px", "dB", "mol", "mmol", "ppm", "ppb",
  "m²", "km²", "m2", "m³", "m3", "km/h", "m/s", "mph",
]);

/**
 * Affixes accepted automatically: currency signs or 3-letter codes ("USD ")
 * as prefix; %, ‰, currency, codes or known units as suffix. Anything else
 * ("A12", "Q1") is not stripped unless it is asked for — codes must
 * not silently become numbers.
 */
function isAutoAffix(prefix: string, suffix: string): boolean {
  const p = prefix.trim();
  const s = suffix.trim();
  const okP = p === "" || [...p].every((ch) => CURRENCY.includes(ch)) || /^[A-Z]{3}$/.test(p);
  const okS =
    s === "" ||
    s === "%" ||
    s === "‰" ||
    [...s].every((ch) => CURRENCY.includes(ch)) ||
    (/^[A-Z]{3}$/.test(s) && suffix.startsWith(" ")) ||
    UNITS.has(s);
  return okP && okS;
}

/** A number with an accepted currency, percent sign, code or unit: "€ 12,50" → the number and what surrounds it. */
export function splitAffix(token: string): { prefix: string; core: string; suffix: string } | null {
  const m = /^([^\d+\-.,]*?)\s*([+-]?\s*[^\d+\-.,\s]?\s*[\d.,](?:[\d.,'\u2019 \u00a0\u202f]*[\d.,])?(?:[eE][+-]?\d+)?)([^\d]*)$/.exec(token.trim());
  if (!m) return null;
  const signed = /^([+-]?)\s*([^\d+\-.,\s]?)\s*(.*)$/.exec(m[2]!)!; // "-$5"
  const prefix = `${m[1]!}${signed[2]!}`;
  return isAutoAffix(prefix, m[3]!) ? { prefix, core: `${signed[1]!}${signed[3]!.trim()}`, suffix: m[3]! } : null;
}

/**
 * Consistent prefix/suffix of a numeric column ("€", "$", "%", " kg"): every
 * non-missing token must share them and be a number once they are stripped.
 * Returns null when there is none or when tokens disagree (e.g. "kg" and "g").
 */
export function detectNumericAffix(
  tokens: string[],
  fmt: NumberFormat,
): Detection<NumericAffix> | null {
  let prefix: string | null = null;
  let suffix: string | null = null;
  let n = 0;
  for (const raw of tokens) {
    const t = raw.trim();
    if (t === "") continue;
    const m = /^([^\d+\-.,]*?)\s*([+-]?[\d.,' \u00a0\u202f]*\d(?:[eE][+-]?\d+)?)([^\d]*)$/.exec(t); // suffix keeps its leading space
    if (!m) return null;
    const p = m[1]!;
    const s = m[3]!;
    if (prefix === null) {
      prefix = p;
      suffix = s;
    } else if (p !== prefix || s !== suffix) {
      return null;
    }
    n++;
  }
  if (n === 0 || prefix === null || (prefix === "" && suffix === "")) return null;
  if (!isAutoAffix(prefix, suffix!)) return null;
  const affix: NumericAffix = { prefix, suffix: suffix! };
  for (const raw of tokens) {
    if (raw.trim() === "") continue;
    if (normalizeNumberToken(raw, fmt, affix) === null) return null;
  }
  const shown = `${affix.prefix ? `prefix "${affix.prefix}"` : ""}${affix.prefix && affix.suffix ? " and " : ""}${affix.suffix ? `suffix "${affix.suffix.trim()}"` : ""}`;
  return {
    value: affix,
    confidence: 1,
    evidence: `All ${n} values share ${shown}; it is stripped and kept as column metadata.`,
  };
}
