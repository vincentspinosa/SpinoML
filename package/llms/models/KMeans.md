# KMeans

Part of the Documentation of SpinoML; llms.txt says what the other files hold.

`KMeans` is the model `kmeans`: partition rows into k clusters minimizing within-cluster squared distances (Lloyd iterations, k-means++ seeding, best of n_init runs).

To make a given number of groups of similar rows, without a target.

Matches `sklearn.cluster.KMeans(algorithm='lloyd')`.

Task: Clustering.

The methods that every model shares are in llms/models/train.md (`train`), llms/models/search.md (`search`) and llms/models/model.md (the others), the result of a training in llms/models/result.md, and the predictions in llms/models/predict.md.

## Parameters

`new KMeans(params?: KMeansParams);`. Every parameter is optional: an omitted one takes its default. Unknown names, wrong types and out-of-range values throw an `OptionError` at once.

- **nClusters** (`number`; optional, default `8`): Number of groups. A search compares several numbers by their silhouette, and the elbow chart shows them. A whole number ≥ 1. In scikit-learn: `n_clusters`.
- **init** (`"k-means++" | "random"`; optional, default `"k-means++"`): Where the centres start. In scikit-learn: `init`.
  - `"k-means++"`: Centres far from each other. Better, and the usual choice.
  - `"random"`: Rows drawn at random.
- **nInit** (`number | null`; optional, default `null`): Number of starts: the best result is kept. By default 1 (10 with init: "random"), as in scikit-learn. 10 is slower, and finds better groups on some data. A whole number ≥ 1. `null` is accepted. In scikit-learn: `n_init`.
- **maxIter** (`number`; optional, default `300`): Largest number of iterations. A whole number ≥ 1. In scikit-learn: `max_iter`.
- **tol** (`number`; optional, default `0.0001`): The search stops when the centres move less than this. A number ≥ 0. In scikit-learn: `tol`.
- **seed** (`string | number | bigint`; optional, default `"0"`): Random seed (results are reproducible for a given seed). Digits only: a text such as `"42"`, a whole number or a bigint. In scikit-learn: `random_state`.

## What it learns

The fields of **introspection**, in the [TrainingResult](llms/models/result.md).

- **centers** (`Array<Record<string, number>>`): The centre of each cluster: its value in each column.
- **inertia** (`number`): The sum of the squared distances to the centres.
- **nIter** (`number`): The iterations done.

## Differences from the reference

- Random numbers: k-means++ seeding use SpinoML's xoshiro generator, not NumPy's / scikit-learn's: the same seed gives a reproducible result in SpinoML, but not the same draws as the reference. Deterministic paths match the reference.
- Sample weights (not offered): Weighted k-means is not offered.

## Example

```ts
import { KMeans } from "spinoml/models";
import { Dataset } from "spinoml/data";

const trainingDataset = await Dataset.load("customers.csv");
const features = { include: ["age", "visits", "purchases"] };
const model = new KMeans({ nClusters: 3 });
const result = await model.train(null, trainingDataset, { features });
console.log(result.summary);
await result.model.save("kmeans.json");
```
