// A. Run a script file.
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Data, SpinoML } from "spinoml";

process.chdir(path.join(import.meta.dirname, "data"));
const out = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-example-a-"));

const processed = await Data.run("data_script.json", "dataset.csv"); // in memory
console.log(Object.keys(processed), processed.train.nRows, processed.test.nRows);
await Data.run("data_script.json", "dataset.csv", path.join(out, "dataset_processed.csv")); // written (and returned)
console.log(fs.readdirSync(out).sort().join(" "));
await SpinoML.close();
