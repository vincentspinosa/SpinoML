/** date_parts against Python datetime (ISO week; Monday = 0), values with an offset read in their own local time (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
import { opSuite } from "../ops.shared";
const DATES = ["2020-01-31", "2020-02-29", null, "2021-01-04", "2019-12-31", "2020-06-01", "1999-12-31", "2000-02-29", "2024-12-30", "1970-01-01", "2038-01-19", "2016-03-27"];
const TIMES = ["2020-01-31T10:30:15+02:00", "2020-02-29T23:59:59Z", "2021-03-15T00:00:00", null, "2019-12-31T12:00:00-05:00", "2020-06-01T06:07:08+05:30", "2000-01-01T00:00:00+14:00", "1999-12-31T23:59:59-12:00", "2024-12-30T12:34:56", "2016-03-27T02:30:00+01:00", "2038-01-19T03:14:07Z", "2020-10-25T01:59:59+02:00"];
function randomDate(r: () => number, time: boolean): string | null {
  if (r() < 0.1) return null;
  const ms = Date.UTC(1990, 0, 1) + Math.floor(r() * 40 * 365.25 * 86400000);
  const iso = new Date(ms).toISOString();
  if (!time) return iso.slice(0, 10);
  const off = [null, 0, 120, -300, 330, 840, -720][Math.floor(r() * 7)] ?? null;
  return off === null ? iso.slice(0, 19) : iso.slice(0, 19) + (off === 0 ? "Z" : `${off < 0 ? "-" : "+"}${String(Math.floor(Math.abs(off) / 60)).padStart(2, "0")}:${String(Math.abs(off) % 60).padStart(2, "0")}`);
}

opSuite({
  op: "date_parts",
  reference: "Python datetime (ISO week; Monday = 0), values with an offset read in their own local time",
  script: "preprocessing/ops2.py",
  corpus: [
    { name: "dates, every part", data: { d: DATES }, types: { d: "Date" }, columns: ["d"], params: { parts: ["year", "quarter", "month", "day", "dayofweek", "dayofyear", "weekofyear", "hour", "minute", "second", "is_weekend", "is_month_start", "is_month_end", "is_quarter_start", "is_quarter_end", "is_year_start", "is_year_end", "day_name", "month_name"], dropOriginal: false } },
    { name: "datetimes with offsets, every part", data: { t: TIMES }, types: { t: "Datetime" }, columns: ["t"], params: { parts: ["year", "quarter", "month", "day", "dayofweek", "dayofyear", "weekofyear", "hour", "minute", "second", "is_weekend", "is_month_start", "is_month_end", "is_quarter_start", "is_quarter_end", "is_year_start", "is_year_end", "day_name", "month_name"], dropOriginal: false } },
    { name: "both, drop original", data: { d: DATES, t: TIMES }, types: { d: "Date", t: "Datetime" }, columns: ["d", "t"], params: { parts: ["year", "weekofyear", "dayofweek"], dropOriginal: true } },
    ...[["year", "month"], ["day", "dayofyear"], ["weekofyear"], ["hour", "minute", "second"], ["is_weekend", "is_month_start", "is_month_end", "is_quarter_start", "is_quarter_end", "is_year_start", "is_year_end", "day_name", "month_name"], ["quarter", "dayofweek"], ["dayofyear", "weekofyear", "is_month_end"]].map((parts) => ({ name: `datetimes: ${parts.join(", ")}`, data: { t: TIMES }, types: { t: "Datetime" as const }, columns: ["t"], params: { parts, dropOriginal: false } })),
  ],
  edge: [
    { name: "no part → refused", data: { d: ["2020-01-31", "2021-06-15"] }, types: { d: "Date" }, columns: ["d"], params: { parts: [], dropOriginal: false }, refuse: /part/i },
    { name: "missing dates stay missing", data: { d: ["2020-01-31", null, "2021-06-15", null] }, types: { d: "Date" }, columns: ["d"], params: { parts: ["year", "month", "dayofweek", "is_weekend", "month_name"], dropOriginal: false } },
    { name: "quarter and year boundaries, names", data: { d: ["2020-01-01", "2020-03-31", "2020-04-01", "2020-06-30", "2020-12-31", "2021-07-01", "2021-09-30", "2021-10-01"] }, types: { d: "Date" }, columns: ["d"], params: { parts: ["is_quarter_start", "is_quarter_end", "is_year_start", "is_year_end", "day_name", "month_name"], dropOriginal: false } },
    { name: "ISO week across year ends", data: { d: ["2018-12-31", "2019-12-30", "2020-12-31", "2021-01-03", "2026-01-01", "2027-01-01"] }, types: { d: "Date" }, columns: ["d"], params: { parts: ["year", "weekofyear", "dayofweek"], dropOriginal: false } },
  ],
  fuzz: { seed: 57250, count: 80, make: (r) => { const n = 1 + Math.floor(r() * 15); const time = r() < 0.5; return { name: "", data: { d: Array.from({ length: n }, () => randomDate(r, time)) }, types: { d: time ? "Datetime" : "Date" }, columns: ["d"], params: { parts: ["year", "quarter", "month", "day", "dayofweek", "dayofyear", "weekofyear", "hour", "minute", "second", "is_weekend", "is_month_start", "is_month_end", "is_quarter_start", "is_quarter_end", "is_year_start", "is_year_end", "day_name", "month_name"], dropOriginal: false } }; } },
});
