// C. Print (SDK docs §18.10 C).
import path from "node:path";
import { Dataset, printDataset, printProfile, SpinoML } from "spinoml";

const dataset = await Dataset.load(path.join(import.meta.dirname, "data", "dataset_semicolon.csv"), { separator: ";", columns: [{ name: "age", type: "Integer" }] });
printDataset(dataset); // rows 0–19, all columns
printDataset(dataset, { nb_rows_to_print: 10, start_with_row: 100, step: 5 }); // rows 100, 105, … 145
printDataset(dataset, { cols_to_include: ["age", "income"] });
printDataset(dataset, { cols_to_exclude: ["id"] });
printProfile(dataset);
await SpinoML.close();
