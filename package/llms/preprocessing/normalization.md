# Preprocessing: Normalization

Each operation is a step of a script, `script.add("<id>", { columns, …settings })`, given to a training (llms/data/scripts.md), or a function called on a dataset, `await fn(dataset, { columns, …settings })`. The settings are the same.

## scale_minmax (function scaleMinmax)

Min-max scale: Map the training range [min, max] onto [low, high].

Formula: `x' = low + (x − min)(high − low) / (max − min); constant column → low`.

Matches `sklearn.preprocessing.MinMaxScaler`.

The step learns from the data (a mean, a list of categories…). The function learns from every row: fine to explore, not to measure a model. In a `DataScript` given to a training, it learns from the training rows only.

Settings:
- **columns** (`ColumnSelectorInput`; optional): The columns the step works on: 1 or more, of type `Integer`, `Float`, `Boolean`. Without it, no column is chosen: give the columns. A list of names, or a choice by rules: see llms/preprocessing.md.
- **low** (`number`; optional, default `0`): The smallest value of the training rows becomes this. A number.
- **high** (`number`; optional, default `1`): The largest value of the training rows becomes this. A number.
- **clip** (`boolean`; optional, default `false`): New values outside the range seen in training are brought back to its limits.

### Differences from the reference

- Very small ranges: scikit-learn treats a feature whose range is below 10·ε (about 2.2e-15, an absolute threshold) as constant; SpinoML scales every non-zero range, so features measured in very small units keep their spread. Verified against exact rational arithmetic (tests/accuracy/preprocessing/normalization/scale_minmax.test.ts).
- Rounding: SpinoML computes low + (x − min)·(high − low)/(max − min); scikit-learn computes x·scale + min_, which loses precision when |x| is much larger than the range. Where the two differ by more than 1e-12, SpinoML is the one within 1e-12 of the exact rational result (2 816 of the fuzzing values).

Example:
```ts
import { scaleMinmax } from "spinoml/preprocessing";
import { Dataset } from "spinoml/data";

const rawDataset = await Dataset.load("customers.csv");
const newDataset = await scaleMinmax(rawDataset, { columns: ["age", "income"], low: 0, high: 1 });
console.log(newDataset.columns);
```
