/** What the page shows for this tutorial: the answers of the server to the requests of the text. */
import { spawn } from "node:child_process";
import { copyFile, readFile } from "node:fs/promises";
import path from "node:path";

/** JSON as people write it: a list of simple values on one line. */
const pretty = (value) => JSON.stringify(value, null, 2).replace(/\[\n\s+([^[\]{}]*?)\n\s+\]/g, (_m, items) => `[${items.replace(/\n\s+/g, " ")}]`);

export async function run({ source, cwd }) {
  for (const f of ["server.mjs", "districts.json"]) await copyFile(path.join(source, f), path.join(cwd, f));
  const port = 34581;
  const server = spawn(process.execPath, ["server.mjs"], { cwd, env: { ...process.env, PORT: String(port) }, stdio: ["ignore", "pipe", "inherit"] });
  const ended = new Promise((resolve) => server.once("exit", (code, signal) => resolve(code ?? signal)));
  try {
    const started = await Promise.race([new Promise((resolve) => server.stdout.once("data", (x) => resolve(String(x).trim()))), ended]);
    if (!String(started).startsWith("Ready")) throw new Error(`the server did not start: ${started}`);
    const url = `http://localhost:${port}`;
    const post = async (rows) => {
      const answer = await fetch(`${url}/predict`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(rows) });
      return { status: answer.status, text: pretty(await answer.json()) };
    };
    const districts = JSON.parse(await readFile(path.join(cwd, "districts.json"), "utf8"));
    const good = await post(districts);
    const { median_income: _left, ...incomplete } = districts[0];
    const bad = await post([incomplete]);
    if (good.status !== 200 || bad.status !== 400) throw new Error(`status ${good.status} and ${bad.status}`);
    const schema = await (await fetch(`${url}/schema`)).json();
    return {
      start: String(started).replace(String(port), "3000"),
      predict: good.text,
      refused: bad.text,
      schema: pretty({ required: schema.required, properties: { total_bedrooms: schema.properties.total_bedrooms, ocean_proximity: schema.properties.ocean_proximity } }),
    };
  } finally {
    server.kill("SIGTERM");
    const code = await ended;
    if (process.platform !== "win32" && code !== 0) throw new Error(`the server did not stop by itself: ${code}`);
  }
}
