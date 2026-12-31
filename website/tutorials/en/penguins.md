In the first tutorial, the file held the answer: the price to predict. Here, nobody gives the answer. You have measures of 344 penguins, and one question: **are there natural groups among them, and how many?**

This is called *clustering*. It is used to find types of customers, of machines, or of documents. The penguins have an advantage: we know their species. We hide it from the model, and use it at the end to see if it was right.

## What you will build {#result}

A model that finds three groups by itself. They match the three species for 313 of the 342 penguins measured, more than nine out of ten.

![The three groups found by the model, by bill length and flipper length](img:groups)

**Time:** about 15 minutes. The script itself runs in a few seconds.

## Before you start {#before}

You need Node.js 22.12 or later. Create a folder, and install SpinoML in it:

```bash
mkdir penguins
cd penguins
npm init -y
npm install spinoml
```

Then create an empty file, `tutorial.mjs`. There is nothing to run yet: at each step below, add the code at the end of this file, save it, and run the whole file with `node tutorial.mjs`.

## The dataset {#dataset}

{{dataset}}

Put the file in your folder, next to `tutorial.mjs`:

{{download}}

Each row is a penguin, measured in Antarctica between 2007 and 2009:

| Column | Meaning |
|---|---|
| `species` | Adelie, Gentoo or Chinstrap. **Hidden from the model** |
| `island` | Where it lives |
| `bill_length_mm`, `bill_depth_mm` | The length and the height of its beak |
| `flipper_length_mm` | The length of its wing |
| `body_mass_g` | Its weight |
| `sex`, `year` | Its sex, and the year of the measure |

## 1. Load the data {#step-1}

{{code load}}

{{output load}}

The fourth penguin has no measure at all. In this file, a missing value is written `NA`: SpinoML knows this word.

There is no `target` this time: there is nothing to predict.

## 2. Choose the measures, and scale them {#step-2}

{{code prepare}}

- **`keep_columns`** keeps the four measures, and only them. The species would give the answer. The island would almost give it, because some species live on one island only.
- **`drop_rows_missing`** removes the two penguins without measures.
- **`scale_standard`** gives each measure a mean of 0 and a standard deviation of 1. This step is essential, and step 5 shows what happens without it.

## 3. How many groups? {#step-3}

**K-Means** is the best-known method. You give it a number of groups. It places that many centres, and gives each penguin to the nearest one, until nothing moves.

But which number? One way is to try several, and compare them with a score. The **silhouette** says if each penguin is closer to its own group than to the next one. It goes from −1 to 1, and higher is better.

{{code silhouette}}

{{output silhouette}}

`null` says that there is no target. With no target, all the penguins are used, and the results are in `summary.train`.

The silhouette prefers **two** groups. It is not wrong: one species, the Gentoo, is much bigger than the two others, and these two look alike. The silhouette sees the largest gap in the data.

But **three** groups come next, and nothing says that the largest gap is the only one. A score never knows what you are looking for. Try several numbers, look at the groups, and ask someone who knows the subject.

## 4. Look at three groups {#step-4}

Here, we have someone to ask: the species. `toDataset` gives the rows with a new column, `cluster`, and the code counts the penguins of each species in each group:

{{code species}}

{{output species}}

The model has found the three species, without ever seeing them. The Gentoo are all together. The Adelie and the Chinstrap look alike, so 29 of them are in the group of the other species.

> [!NOTE]
> The number of a group means nothing: group 0 is not "before" group 1.

## 5. What if you forget the scaling? {#step-5}

The same K-Means, on the measures as they are:

{{code scale}}

{{output scale}}

The groups are a mix of everything. The weight is in thousands of grams, and the beak in tens of millimetres. K-Means computes distances: a difference of 100 g counts as much as a difference of 100 mm, so only the weight matters.

SpinoML warns you: read `result.warnings` after a training.

## 6. Draw the groups {#step-6}

{{code chart}}

`groups.svg` is the chart at the top of this page. It shows two measures of the four. The groups that seem to touch here can be apart on the two others.

## 7. Give a new penguin to a group {#step-7}

{{code use}}

{{output use}}

Give the measures as they are: the model scales them by itself. A penguin of 5.1 kg with long flippers goes to group 1, the Gentoo.

`result.model.save("groups.json")` keeps the model, as in the first tutorial.

## Check your result {#check}

| | Expected |
|---|---|
| Silhouette with 2 and 3 groups | 0.532 and 0.447 |
| Penguins in the group of their species | 127 + 123 + 63 = 313, of 342 |

## The complete script {#script}

{{script}}

## Going further {#further}

- **See what a group looks like:** `result.introspection.centers` gives its centre, on the scaled measures.
- **Draw the silhouette** of each penguin: `Chart.create("silhouette", { result })`.
- **Change the settings:** all of them are on the page of [KMeans](#/docs/models/KMeans).
- **Find strange rows rather than groups:** [IsolationForest](#/docs/models/IsolationForest).
- **Every score explained:** [Metrics](#/docs/models/metrics).
