// F. Train on processed data, without leakage, then predict.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Dataset, DataScript, MLP, SpinoML } from "spinoml";

const out = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-example-f-"));
const train = await Dataset.tutorial();
const script = await DataScript.load(path.join(import.meta.dirname, "data", "tutorial_script.json")); // fitted steps refit inside each training part
const run = new MLP({ hiddenLayers: [64, 32], epochs: 30 }).train("diagnosis", train, {
  script, checkpoint: { everyEpochs: 10, directory: path.join(out, "checkpoints") },
});
const saved = [];
run.on("checkpoint", (c) => saved.push(c.epoch));
const result = await run;
console.log(result.task, result.summary.test.accuracy.mean > 0.9, result.history.loss.length, saved.join(" "));
await result.model.save(path.join(out, "model.json"));
// Raw data: the script is replayed. (Scaling keeps the column names, so SpinoML cannot tell raw from scaled rows: dataState says.)
const prediction = await result.model.predict(train, { start: 0, stop: 50 }, { dataState: "raw" });
console.log(prediction.predictions.length, prediction.metrics.status, prediction.rowIndexes[49], prediction.embeddedPreprocessing);
await SpinoML.close();
