/** date_shift against pandas Series + pd.DateOffset(unit = n), on the wall clock (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
import { opSuite, corpusData, randomNumbers, randomTexts, type OpCase } from "../ops.shared";
function randomDate(r: () => number, time: boolean): string | null {
  if (r() < 0.1) return null;
  const ms = Date.UTC(1990, 0, 1) + Math.floor(r() * 40 * 365.25 * 86400000);
  const iso = new Date(ms).toISOString();
  if (!time) return iso.slice(0, 10);
  const off = [null, 0, 120, -300, 330, 840, -720][Math.floor(r() * 7)] ?? null;
  return off === null ? iso.slice(0, 19) : iso.slice(0, 19) + (off === 0 ? "Z" : `${off < 0 ? "-" : "+"}${String(Math.floor(Math.abs(off) / 60)).padStart(2, "0")}:${String(Math.abs(off) % 60).padStart(2, "0")}`);
}
const DATES = ["2020-01-31", "2020-02-29", null, "2021-01-04", "2019-12-31", "2020-06-01", "1999-12-31", "2000-02-29", "2024-12-30", "1970-01-01", "2038-01-19", "2016-03-27"];
const TIMES = ["2020-01-31T10:30:15+02:00", "2020-02-29T23:59:59Z", "2021-03-15T00:00:00", null, "2019-12-31T12:00:00-05:00", "2020-06-01T06:07:08+05:30", "2000-01-01T00:00:00+14:00", "1999-12-31T23:59:59-12:00", "2024-12-30T12:34:56", "2016-03-27T02:30:00+01:00", "2038-01-19T03:14:07Z", "2020-10-25T01:59:59+02:00"];

const SHIFTS: Array<[number, string]> = [[1, "months"], [-1, "months"], [13, "months"], [1, "years"], [-4, "years"], [3, "weeks"], [-10, "days"], [400, "days"]];
opSuite({
  op: "date_shift",
  reference: "pandas Series + pd.DateOffset(unit = n), on the wall clock",
  script: "preprocessing/ops3.py",
  corpus: [
    ...SHIFTS.map(([amount, unit]) => ({ name: `dates, ${amount} ${unit}`, data: { d: DATES }, types: { d: "Date" as const }, columns: ["d"], params: { amount, unit } })),
    ...[...SHIFTS, [5, "hours"], [-90, "minutes"], [3601, "seconds"]].map(([amount, unit]) => ({ name: `datetimes, ${amount} ${unit}`, data: { t: TIMES }, types: { t: "Datetime" as const }, columns: ["t"], params: { amount, unit } })),
  ],
  edge: [
    { name: "amount 0: the dates themselves", data: { d: ["2020-01-31", "2020-02-29", null] }, types: { d: "Date" }, columns: ["d"], params: { amount: 0, unit: "months" } },
    { name: "missing dates stay missing", data: { d: [null, "2020-02-29", null] }, types: { d: "Date" }, columns: ["d"], params: { amount: 3, unit: "days" } },
    { name: "month ends and leap days", data: { d: ["2020-01-31", "2020-02-29", "2019-03-31", "2020-08-31", "2021-12-31"] }, types: { d: "Date" }, columns: ["d"], params: { amount: 1, unit: "months" } }],
  fuzz: { seed: 61015, count: 100, make: (r) => { const n = 1 + Math.floor(r() * 12); const time = r() < 0.5; const units = time ? ["years", "months", "weeks", "days", "hours", "minutes", "seconds"] : ["years", "months", "weeks", "days"]; return { name: "", data: { d: Array.from({ length: n }, () => randomDate(r, time)) }, types: { d: time ? "Datetime" : "Date" }, columns: ["d"], params: { amount: Math.floor((r() - 0.5) * 40), unit: units[Math.floor(r() * units.length)]! } }; } },
});
