// SpinoML with require(): npm start (Node.js 22.12 or later)
const { Dataset, LogisticRegression } = require("spinoml");

async function main() {
  const dataset = await Dataset.fromRows([
    { hours: 1, slept: 5, result: "failed" },
    { hours: 2, slept: 8, result: "failed" },
    { hours: 3, slept: 6, result: "failed" },
    { hours: 4, slept: 7, result: "failed" },
    { hours: 6, slept: 6, result: "passed" },
    { hours: 7, slept: 8, result: "passed" },
    { hours: 8, slept: 5, result: "passed" },
    { hours: 9, slept: 7, result: "passed" },
  ]);
  const result = await new LogisticRegression().train("result", dataset, { protocol: { kind: "none" } });
  const output = await result.model.predict({ hours: 8, slept: 7 });
  console.log(output.predictions[0]);
}

main();
