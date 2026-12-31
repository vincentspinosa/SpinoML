// A task run by a scheduler (cron, a queue…): it trains, saves the model and a report, and exits.
import { Dataset, DataScript, GradientBoostingClassifier } from "spinoml";

const dataset = await Dataset.tutorial();
const script = new DataScript("Prepare")
  .add("drop_columns", { columns: ["id"] })
  .add("scale_standard", { columns: { rules: [{ by: "type", types: ["numeric"] }] } });

// Ctrl+C, or the scheduler's stop signal, ends the training cleanly.
const stop = new AbortController();
for (const name of ["SIGINT", "SIGTERM"]) process.once(name, () => stop.abort());

const run = new GradientBoostingClassifier({ nEstimators: 50 }).train("diagnosis", dataset, { script, signal: stop.signal });
for await (const progress of run) console.error(progress.stage, `${progress.done}/${progress.total}`);
const result = await run;

await result.model.save("model.json");
await result.saveReport("report.html");
console.log(JSON.stringify({ accuracy: result.summary.test.accuracy.mean, files: ["model.json", "report.html"] }));
