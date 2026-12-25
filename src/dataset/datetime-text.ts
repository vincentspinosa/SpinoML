/** Datetime as text: shared by the data table and the CSV export (pure: no UI). */
import type { DatetimeValue } from "./types";

function pad(n: number, w = 2): string {
  return String(n).padStart(w, "0");
}

/** Datetime as ISO 8601 text: with its offset when known, without one when naive (audit 2.8). */
export function datetimeText(v: DatetimeValue): string {
  const shift = v.naive || v.offsetMinutes === null ? 0 : v.offsetMinutes;
  const d = new Date(v.epochMs + shift * 60000);
  const base = `${d.getUTCFullYear()}-${pad(d.getUTCMonth() + 1)}-${pad(d.getUTCDate())}T${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())}:${pad(d.getUTCSeconds())}${d.getUTCMilliseconds() ? `.${pad(d.getUTCMilliseconds(), 3)}` : ""}`;
  if (v.naive || v.offsetMinutes === null) return base;
  if (v.offsetMinutes === 0) return `${base}Z`;
  const sign = v.offsetMinutes < 0 ? "-" : "+";
  const a = Math.abs(v.offsetMinutes);
  return `${base}${sign}${pad(Math.floor(a / 60))}:${pad(a % 60)}`;
}

