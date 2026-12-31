// #region load
import { Dataset } from "spinoml";

const asItIs = await Dataset.load("orders.csv");
// Cuts a long text into lines of 80 characters.
const lines = (text) => text.replace(/(.{1,80})( |$)/g, "  $1\n").trimEnd();
console.log(lines(asItIs.needsFixing.reasons[0]));
// #endregion

// #region default
import { fixData } from "spinoml";

const first = await fixData("orders.csv", "orders_fixed.csv");
console.table(first.dataset.rows(), [
  "order",
  "customer",
  "customer_2",
  "ordered",
  "weight",
  "price",
  "gift",
]);
// #endregion

// #region report
for (const problem of first.problemsFound) {
  const { error, fixed, toCheck } = problem;
  console.log(`[${error}]`, toCheck ? "to check" : fixed ? "fixed" : "NOT FIXED");
  console.log(lines(problem.text));
}
for (const note of first.notes) {
  console.log(note.row === null ? "Note" : `Note, row ${note.row}`);
  console.log(lines(note.message));
}
// #endregion

// #region choose
const second = await fixData("orders.csv", "orders_fixed.csv", {
  dates: "DD/MM/YYYY",
  units: { weight: { kg: 1, lb: 0.4536 } },
});
console.table(second.dataset.rows(), ["order", "ordered", "weight", "price"]);
console.table(second.dataset.columns, ["name", "type"]);
console.log("All fixed:", second.problemsFound.every((problem) => problem.fixed));
// #endregion

// #region detail
const third = await fixData("orders.csv", null, {
  ignore: ["missing"],
  title: 1,
  rows: "drop",
  numbers: { price: { decimal: ".", thousands: "," } },
  units: { weight: { kg: 1, lb: 0.4536 } },
  dates: { ordered: "DD/MM/YYYY" },
});
console.table(third.dataset.rows(), [
  "order",
  "customer_2",
  "ordered",
  "weight",
  "price",
]);
// #endregion

// #region replay
import { writeFile } from "node:fs/promises";

await second.saveFixScript("orders_fix.json");

await writeFile(
  "orders_may.csv",
  `Online shop: orders of May 2024
order,customer,customer,ordered,weight,price,gift,note
1006,Fay,Nice,02/05/2024,10 lb,"2,300 €",no,
1007,Gus,Metz,04/05/2024,1 kg,"15.50 €",Yes,
`,
);
const may = await fixData("orders_may.csv", "orders_may_fixed.csv", {
  steps: "orders_fix.json",
});
console.table(may.dataset.rows());
// #endregion

// #region next
import { DataScript } from "spinoml";

const orders = await Dataset.load("orders_fixed.csv");
const script = new DataScript("Orders").add("impute_simple", {
  columns: ["price"],
  strategy: "median",
});
const ready = await script.run(orders);
console.log(ready.rows().map((row) => row.price));
// #endregion
