// B. Load and inspect.
import path from "node:path";
import { Dataset, SpinoML } from "spinoml";

const dataset = await Dataset.load(path.join(import.meta.dirname, "data", "dataset.csv"));
console.table(dataset.profile.summary);
console.log(dataset.profile.missingValues);
console.log(dataset.profile.correlations);
await SpinoML.close();
