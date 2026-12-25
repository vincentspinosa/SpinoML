// B. Load and inspect (SDK docs §18.10 B).
import path from "node:path";
import { Dataset, SpinoML } from "spinoml";

const dataset = await Dataset.load(path.join(import.meta.dirname, "data", "dataset.csv"));
console.table(dataset.profile.summary);
console.log(dataset.profile.missing_values);
console.log(dataset.profile.correlations);
await SpinoML.close();
