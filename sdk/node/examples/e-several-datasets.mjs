// E. Several datasets (SDK docs §18.10 E).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { Data, Dataset, SpinoML } from "spinoml";

process.chdir(path.join(import.meta.dirname, "data"));
const out = fs.mkdtempSync(path.join(os.tmpdir(), "spinoml-example-e-"));

const [a, b] = await Dataset.loadMany(["customers.csv", "orders.csv"]);
const joined = await Data.run("join_script.json", [a, b], path.join(out, "joined.csv")); // script inputs A, B
const each = await Data.run("clean.json", ["jan.csv", "feb.csv"], `${path.join(out, "out")}/`); // same script, each file → out/jan.csv, out/feb.csv
console.log(joined.n_rows, joined.columns.map((c) => c.name).join(" "), each.map((d) => d.name).join(" "), fs.readdirSync(path.join(out, "out")).sort().join(" "));
await SpinoML.close();
