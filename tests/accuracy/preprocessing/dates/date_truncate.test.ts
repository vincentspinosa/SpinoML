/** date_truncate against pandas dt.to_period(freq).dt.start_time / dt.floor(freq), on the wall clock (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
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

opSuite({
  op: "date_truncate",
  reference: "pandas dt.to_period(freq).dt.start_time / dt.floor(freq), on the wall clock",
  script: "preprocessing/ops3.py",
  corpus: [
    ...(["year", "quarter", "month", "week", "day"] as const).map((unit) => ({ name: `dates, ${unit}`, data: { d: DATES }, types: { d: "Date" as const }, columns: ["d"], params: { unit } })),
    ...(["year", "quarter", "month", "week", "day", "hour", "minute"] as const).map((unit) => ({ name: `datetimes with offsets, ${unit}`, data: { t: TIMES }, types: { t: "Datetime" as const }, columns: ["t"], params: { unit } })),
  ],
  edge: [{ name: "weeks across year ends", data: { d: ["2018-12-31", "2019-12-29", "2021-01-03", "2027-01-01"] }, types: { d: "Date" }, columns: ["d"], params: { unit: "week" } }],
  fuzz: { seed: 61014, count: 100, make: (r) => { const n = 1 + Math.floor(r() * 12); const time = r() < 0.5; const units = time ? ["year", "quarter", "month", "week", "day", "hour", "minute"] : ["year", "quarter", "month", "week", "day"]; return { name: "", data: { d: Array.from({ length: n }, () => randomDate(r, time)) }, types: { d: time ? "Datetime" : "Date" }, columns: ["d"], params: { unit: units[Math.floor(r() * units.length)]! } }; } },
});
