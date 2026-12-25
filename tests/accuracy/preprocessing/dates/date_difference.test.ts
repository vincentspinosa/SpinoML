/** date_difference against (a − b) in absolute instants / unit, exact (a date is midnight UTC; no offset → UTC) (Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops2.py. */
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
  op: "date_difference",
  reference: "(a − b) in absolute instants / unit, exact (a date is midnight UTC; no offset → UTC)",
  script: "preprocessing/ops2.py",
  corpus: [
    ...(["days", "hours", "minutes", "seconds"] as const).flatMap((unit) => [
      { name: `datetime − date, ${unit}`, data: { t: TIMES, d: DATES }, types: { t: "Datetime" as const, d: "Date" as const }, columns: ["t"], params: { other: "d", reference: null, unit } },
      { name: `date since 2000-01-01, ${unit}`, data: { d: DATES }, types: { d: "Date" as const }, columns: ["d"], params: { other: null, reference: "2000-01-01", unit } },
      { name: `datetime since 2020-03-01T12:00:00+01:00, ${unit}`, data: { t: TIMES }, types: { t: "Datetime" as const }, columns: ["t"], params: { other: null, reference: "2020-03-01T12:00:00+01:00", unit } },
    ]),
  ],
  edge: [
    { name: "same instant, different offsets → 0", data: { a: ["2020-01-01T12:00:00+02:00"], b: ["2020-01-01T10:00:00Z"] }, types: { a: "Datetime", b: "Datetime" }, columns: ["a"], params: { other: "b", reference: null, unit: "seconds" } },
  ],
  fuzz: { seed: 50616, count: 80, make: (r) => { const n = 1 + Math.floor(r() * 15); return { name: "", data: { a: Array.from({ length: n }, () => randomDate(r, true)), b: Array.from({ length: n }, () => randomDate(r, r() < 0.5)) }, types: { a: "Datetime", b: r() < 2 ? "Datetime" : "Date" }, columns: ["a"], params: { other: "b", reference: null, unit: ["days", "hours", "minutes", "seconds"][Math.floor(r() * 4)]! } }; } },
});
