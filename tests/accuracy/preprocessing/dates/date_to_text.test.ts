/** date_to_text against pandas Series.dt.strftime(format) (C locale), on the wall clock (Plan MVP Improvement M5.2; Proving scientific accuracy §3.5). Harness: ../ops.shared.ts; reference: reference/preprocessing/ops3.py. */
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

const FORMATS = ["%Y-%m-%d", "%d/%m/%y", "%B %d, %Y", "%a %b %j", "%A", "%H:%M:%S", "%I %p", "%Y%m%d %%", "week day %A of %B", "%y-%j"];
opSuite({
  op: "date_to_text",
  reference: "pandas Series.dt.strftime(format) (C locale), on the wall clock",
  script: "preprocessing/ops3.py",
  corpus: [
    ...FORMATS.map((format) => ({ name: `dates, ${format}`, data: { d: DATES }, types: { d: "Date" as const }, columns: ["d"], params: { format } })),
    ...FORMATS.map((format) => ({ name: `datetimes, ${format}`, data: { t: TIMES }, types: { t: "Datetime" as const }, columns: ["t"], params: { format } })),
  ],
  edge: [{ name: "noon and midnight in 12-hour time", data: { t: ["2020-01-01T00:00:00", "2020-01-01T12:00:00", "2020-01-01T23:59:00"] }, types: { t: "Datetime" }, columns: ["t"], params: { format: "%I:%M %p" } }],
  fuzz: { seed: 61016, count: 100, make: (r) => { const n = 1 + Math.floor(r() * 12); const time = r() < 0.5; return { name: "", data: { d: Array.from({ length: n }, () => randomDate(r, time)) }, types: { d: time ? "Datetime" : "Date" }, columns: ["d"], params: { format: FORMATS[Math.floor(r() * FORMATS.length)]! } }; } },
});
