// C. Print.
import path from "node:path";
import { Dataset, printDataset, printProfile, SpinoML } from "spinoml";

const dataset = await Dataset.load(path.join(import.meta.dirname, "data", "dataset_semicolon.csv"), { separator: ";", columns: [{ name: "age", type: "Integer" }] });
printDataset(dataset); // rows 0–19, all columns
printDataset(dataset, { rows: 10, start: 100, step: 5 }); // rows 100, 105, … 145
printDataset(dataset, { include: ["age", "income"] });
printDataset(dataset, { exclude: ["id"] });
printProfile(dataset);
await SpinoML.close();
