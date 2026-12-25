// A. Run a No-Code script (SDK docs §18.10 A).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Data, SpinoML } from "spinoml";

process.chdir(path.join(import.meta.dirname, "data"));
const out = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-example-a-"));

const processed = await Data.run("data_script.json", "dataset.csv"); // in memory
console.log(Object.keys(processed), processed.train.n_rows, processed.test.n_rows);
await Data.run("data_script.json", "dataset.csv", path.join(out, "dataset_processed.csv")); // written (and returned)
console.log(fs.readdirSync(out).sort().join(" "));
await SpinoML.close();
