/** Builds and starts the application, sends the request of the text, then uses the page in a real browser, as a visitor does. */
import { execFileSync, spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright";

/** Uses the page as a visitor does: the form, its answers and the chart. `picture`: the file where the page is drawn. */
async function visit(url, person, picture) {
  const browser = await chromium.launch();
  const errors = [];
  try {
    const page = await browser.newPage({ viewport: { width: 720, height: 1020 } });
    page.on("pageerror", (error) => errors.push(error.message));
    page.on("console", (message) => message.type() === "error" && errors.push(message.text()));
    await page.goto(url);
    const chart = page.locator("canvas").first();
    await chart.waitFor(); // drawn in the browser: from now on, the form answers too

    const shown = async (place, text) => {
      await page.locator(place, { hasText: text }).waitFor().catch(async () => {
        throw new Error(`"${(await page.locator(place).allTextContents()).join(" ")}" instead of "${text}"`);
      });
    };
    const predict = async (values, place, text) => {
      for (const [name, value] of Object.entries(values)) {
        const field = page.locator(`[name="${name}"]`);
        if (await field.evaluate((element) => element.tagName === "SELECT")) await field.selectOption(value);
        else await field.fill(String(value));
      }
      await page.getByRole("button", { name: "Predict" }).click();
      await shown(`form [role="${place}"]`, text);
    };
    await predict(person, "status", ">50K (probability of more than 50K: 84%)"); // what the text says
    if (picture) await page.screenshot({ path: picture, type: "jpeg", quality: 80 });
    await chart.hover();
    await shown("main", /precision0\.\d{3}recall0\.\d{3}F1/); // the values under the pointer
    await predict({ hours_per_week: 150 }, "status", "This person is unlike those of the training.");
    if (errors.length) throw new Error("errors in the console");
    await predict({ age: "" }, "alert", "no value for “age”");
  } catch (error) {
    throw new Error(`in the browser: ${[error.message, ...errors].join(" | ")}`);
  } finally {
    await browser.close();
  }
}

export async function run({ source, cwd, work, record }) {
  fs.cpSync(path.join(source, "app"), path.join(cwd, "app"), { recursive: true });
  // The package.json of a reader: the commands of the page, since what npm writes there depends on its version.
  const text = fs.readFileSync(path.join(source, "../../../website/tutorials/en/nextjs.md"), "utf8");
  const shell = process.platform === "win32";
  for (const [, command] of text.matchAll(/^npm ((?:init|pkg) .+)$/gm)) execFileSync(shell ? "npm.cmd" : "npm", command.split(" "), { cwd, shell, stdio: "ignore" });
  const next = path.join(work, "node_modules/next/dist/bin/next");
  const env = { ...process.env, NEXT_TELEMETRY_DISABLED: "1" };
  execFileSync(process.execPath, [next, "build"], { cwd, env, stdio: ["ignore", "pipe", "pipe"], timeout: 300_000 });
  const port = 34582;
  const server = spawn(process.execPath, [next, "start", "-p", String(port)], { cwd, env, stdio: ["ignore", "pipe", "inherit"] });
  const ended = new Promise((resolve) => server.once("exit", resolve));
  const url = `http://localhost:${port}`;
  try {
    for (let i = 0; !(await fetch(url).then((r) => r.ok, () => false)); i++) {
      if (server.exitCode !== null || i > 100) throw new Error("the application did not start");
      await new Promise((r) => setTimeout(r, 200));
    }
    const post = async (body) => {
      const answer = await fetch(`${url}/api/predict`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
      return { status: answer.status, body: await answer.json() };
    };
    const person = { age: 47, work_class: "Private", education_years: 14, marital_status: "Married-civ-spouse", occupation: "Exec-managerial", relationship: "Husband", capital_gain: 0, capital_loss: 0, hours_per_week: 45, country: "United-States" };
    const good = await post(person);
    const bad = await post({ ...person, age: "old" });
    if (good.status !== 200 || bad.status !== 400) throw new Error(`status ${good.status} and ${bad.status}`);
    const page = await (await fetch(url)).text();
    for (const text of ["Is this income above 50K?", 'name="hours_per_week"', "Exec-managerial", "recall"]) if (!page.includes(text)) throw new Error(`the page does not hold ${text}`);
    await visit(url, person, record && path.join(source, "screen.jpg"));
    return { answer: JSON.stringify({ ...good.body, probability: Number(good.body.probability.toFixed(4)) }, null, 2), refused: JSON.stringify(bad.body, null, 2) };
  } finally {
    server.kill();
    await ended;
  }
}
