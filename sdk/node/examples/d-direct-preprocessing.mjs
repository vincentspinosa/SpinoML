// D. Direct preprocessing (SDK docs §18.10 D).
import path from "node:path";
import { Dataset, SpinoML } from "spinoml";
import * as pre from "spinoml/preprocessing"; // all 108 operations
import { scaling, missing } from "spinoml/preprocessing"; // category namespaces
import { scaleStandard } from "spinoml/preprocessing/scaling"; // one operation
import { scaleMinmax } from "spinoml/preprocessing/normalization"; // min-max is under normalization, not scaling
import { oneHot, expression } from "spinoml/preprocessing"; // single-operation categories

let ds = await Dataset.load(path.join(import.meta.dirname, "data", "dataset.csv"));
ds = await missing.imputeSimple(ds, { columns: ["age"], strategy: "median" });
ds = await scaleStandard(ds, { columns: ["age", "income"] });
ds = await oneHot(ds, { columns: ["city"] });
ds = await expression(ds, { name: "age_x_income", formula: "[age] * [income]" }); // parameter `formula`; columns in brackets
console.log(Object.keys(pre).length > 108, typeof scaling.scaleRobust === typeof scaleMinmax, ds.version, ds.columns.map((c) => c.name).join(" "));
await SpinoML.close();
