// #region load
import { readFile } from "node:fs/promises";
import { Dataset } from "spinoml";

const pixels = Array.from({ length: 64 }, (_, i) => `pixel_${i}`);
const names = [...pixels, "digit"];
const columns = names.map((name) => ({
  name,
  type: name === "digit" ? "Categorical" : "Integer",
}));

async function load(file) {
  const rows = await readFile(file, "utf8");
  return Dataset.fromText(`${names.join(",")}\n${rows}`, {
    name: file,
    columns,
    target: "digit",
  });
}
const train = await load("optdigits.tra");
const test = await load("optdigits.tes");
console.log(train.nRows, "digits to learn,", test.nRows, "to test");
// #endregion

// #region look
function draw(row) {
  const shades = " .:-=+*#@";
  for (let line = 0; line < 8; line++) {
    const values = pixels.slice(line * 8, line * 8 + 8).map((p) => row[p]);
    console.log(values.map((v) => shades[v >> 1].repeat(2)).join(""));
  }
}
const [example] = test.rows([1]);
draw(example);
console.log("This is a", example.digit);
// #endregion

// #region network
import { DataScript, MLP } from "spinoml";

const network = () =>
  new MLP({
    hiddenLayers: [128, 64],
    dropout: 0.2,
    epochs: 300,
    earlyStopping: true,
    patience: 15,
    seed: 42,
  });
const options = {
  script: new DataScript("From 0 to 1").add("scale_minmax", {
    columns: pixels,
  }),
  validationData: test,
};
// #endregion

// #region train
const run = network().train("digit", train, options);
run.on("epoch", ({ epoch, loss }) => {
  console.log(`epoch ${epoch}, loss ${loss.toFixed(4)}`);
});
const result = await run;

console.log("Accuracy:", result.summary.test.accuracy.mean.toFixed(4));
// #endregion

// #region loss
import { Chart } from "spinoml";

const loss = await Chart.create("loss_curve", { result });
await loss.save("loss.svg", { widthMm: 150, heightMm: 95 });
// #endregion

// #region pause
const interrupted = network().train("digit", train, {
  ...options,
  checkpoint: { everyEpochs: 10, directory: ".", fileName: "digits-state.json" },
});
interrupted.on("epoch", ({ epoch }) => {
  if (epoch === 20) interrupted.cancel();
});
try {
  await interrupted;
} catch (error) {
  console.log(error.name, "after epoch", interrupted.checkpoint.epoch);
}
// #endregion

// #region resume
const resumed = await network().train("digit", train, {
  ...options,
  resumeFrom: "digits-state.json",
});
const weights = ({ model }) => JSON.stringify(model.toJSON().algorithmState);
const same = weights(resumed) === weights(result);
console.log("Epochs in all:", resumed.history.loss.length);
console.log("Exactly the same network:", same);
// #endregion

// #region confusion
const matrix = await Chart.create(
  "confusion",
  { result },
  { title: "True and predicted digits, test part" },
);
await matrix.save("confusion.svg", { widthMm: 130, heightMm: 110 });
// #endregion

// #region mistakes
const output = await result.model.predict(test);
const truth = test.rows().map((row) => row.digit);
const wrong = output.rowIndexes.filter(
  (row, i) => output.predictions[i] !== truth[row],
);
console.log(wrong.length, "mistakes of", truth.length);

const [first] = wrong;
draw(test.rows([first])[0]);
console.log("It is a", truth[first], "and the network says");
console.log(output.predictions[first], Math.max(...output.proba[first]).toFixed(2));
// #endregion

// #region use
await result.model.save("digits.json");
// #endregion
