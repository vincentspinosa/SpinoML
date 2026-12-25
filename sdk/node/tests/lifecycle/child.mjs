// A training in its own process (lifecycle tests): node child.mjs <csv> <out.json> [resume_from | --checkpoints <dir>]
// Prints nothing; writes the model's state and the outputs to <out.json>.
import fs from "node:fs";
import { Dataset, MLP, SpinoML } from "spinoml";

const [csv, out, mode, arg] = process.argv.slice(2);
const d = await Dataset.load(csv);
const options = { features: { include: ["x1", "x2"] }, protocol: { kind: "none" } };
if (mode === "--checkpoints") options.checkpoint = { every_epochs: 1, directory: arg };
else if (mode) options.resume_from = mode;
const r = await new MLP({ epochs: 400, hidden_layers: [32, 16] }).train("y", d, options);
fs.writeFileSync(out, JSON.stringify({ state: r.model.toJSON().algorithmState, outputs: r.outputs }));
await SpinoML.close();
