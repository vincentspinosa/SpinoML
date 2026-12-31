// #region load
import { Dataset } from "spinoml";

const penguins = await Dataset.load("penguins.csv");
console.log(penguins.nRows, "penguins");
console.table(penguins.rows({ start: 0, stop: 4 }), [
  "species",
  "bill_length_mm",
  "bill_depth_mm",
  "flipper_length_mm",
  "body_mass_g",
]);
// #endregion

// #region prepare
import { DataScript } from "spinoml";

const measures = [
  "bill_length_mm",
  "bill_depth_mm",
  "flipper_length_mm",
  "body_mass_g",
];
const script = new DataScript("Four measures, same scale")
  .add("keep_columns", { columns: measures })
  .add("drop_rows_missing", { columns: measures, how: "any" })
  .add("scale_standard", { columns: measures });
// #endregion

// #region silhouette
import { KMeans } from "spinoml";

for (const nClusters of [2, 3, 4, 5, 6]) {
  const model = new KMeans({ nClusters, seed: 42 });
  const { summary } = await model.train(null, penguins, { script });
  console.log(nClusters, "groups:", summary.train.silhouette.mean.toFixed(3));
}
// #endregion

// #region species
function bySpecies(dataset) {
  const table = {};
  for (const { species, cluster } of dataset.rows()) {
    const name = `group ${cluster}`;
    table[species] ??= {};
    table[species][name] = (table[species][name] ?? 0) + 1;
  }
  return table;
}

const three = new KMeans({ nClusters: 3, seed: 42 });
const result = await three.train(null, penguins, { script });
console.table(bySpecies(await result.toDataset()));
// #endregion

// #region scale
const unscaled = new DataScript("Four measures, as they are")
  .add("keep_columns", { columns: measures })
  .add("drop_rows_missing", { columns: measures, how: "any" });

const mixed = await three.train(null, penguins, { script: unscaled });
console.table(bySpecies(await mixed.toDataset()));
console.log(mixed.warnings[0]);
// #endregion

// #region chart
import { Chart } from "spinoml";

const chart = await Chart.create(
  "cluster_scatter",
  { result },
  {
    columns: ["bill_length_mm", "flipper_length_mm"],
    title: "Three groups of penguins",
  },
);
await chart.save("groups.svg", { widthMm: 150, heightMm: 95 });
// #endregion

// #region use
const { predictions } = await result.model.predict({
  bill_length_mm: 47,
  bill_depth_mm: 15,
  flipper_length_mm: 215,
  body_mass_g: 5100,
});
console.log("Group:", predictions[0]);
// #endregion
