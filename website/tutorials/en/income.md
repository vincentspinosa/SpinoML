In many projects, the interesting cases are the minority: a fraud, a fault, a customer who leaves. A model can then look excellent and find almost none of them. In this tutorial, you learn to see the trap, and to get out of it.

The example: find the people who earn more than 50,000 dollars a year, from the answers of a census. They are one person in four.

## What you will build {#result}

A model that finds 79 % of the high incomes, instead of 62 % with the usual settings, with the same training. Only one number changes: the **decision threshold**.

![Precision and recall of the model for each decision threshold](img:threshold)

**Time:** about 25 minutes. The script itself runs in less than a minute.

## Before you start {#before}

You need Node.js 22.12 or later. Create a folder, and install SpinoML in it:

```bash
mkdir income
cd income
npm init -y
npm install spinoml
```

Then create an empty file, `tutorial.mjs`. There is nothing to run yet: at each step below, add the code at the end of this file, save it, and run the whole file with `node tutorial.mjs`.

## The dataset {#dataset}

{{dataset}}

{{download}}

Open the ZIP file, and put `adult.data` in your folder, next to `tutorial.mjs`. Each row is a person, in 1994:

| Column | Meaning |
|---|---|
| `age`, `education_years`, `hours_per_week` | Age, years of study, hours worked per week |
| `work_class`, `occupation` | Private, public, self-employed…, and the job |
| `marital_status`, `relationship` | Married or not, and the place in the family |
| `capital_gain`, `capital_loss` | Money won or lost on investments |
| `country` | The country of birth |
| `weight`, `education`, `race`, `sex` | Not used: step 4 says why |
| `income` | `<=50K` or `>50K`. **This is what the model predicts** |

## 1. Load a file without column names {#step-1}

The file starts directly with the data. Write the names yourself, and put them in front of the text:

{{code load}}

{{output load}}

The classes are **unbalanced**: 24 % of the people earn more than 50K.

## 2. Look for missing values {#step-2}

{{code missing}}

{{output missing}}

In this file, a missing value is written `?`. SpinoML knows this sign.

## 3. Split, and keep the balance {#step-3}

{{code split}}

{{output split}}

`stratify: "target"` keeps the same share of high incomes in the three parts. With a rare class, a simple random split could give very few of them to one part.

## 4. Prepare the data {#step-4}

{{code prepare}}

- **`impute_simple`** replaces a missing answer with the word `Unknown`. Not answering can be information.
- **`one_hot`** makes one column per value. It suits a category with a few values.
- **`target_encode`** suits a category with many values, such as 41 countries. It replaces each country with one number: the share of high incomes among its people, in the training part. SpinoML computes it so that a person's own income does not count in their own number.

`features.exclude` leaves four columns out: `education` says the same thing as `education_years`, `weight` is about the census and not the person, and `race` and `sex` should not decide such an answer. Removing them does not make a model fair by itself: other columns can still reveal them.

`prepare` is a function because you will need two versions of this script.

## 5. The trap {#step-5}

{{code first}}

{{output first}}

Look at the first line. A model that always answers "less than 50K" is right 76 % of the time, and useless. **With unbalanced classes, do not trust the accuracy alone.** Two other numbers say more:

- **Precision:** among those the model calls high incomes, how many are? Here, 80 %.
- **Recall:** among the real high incomes, how many does the model find? Here, 62 %. It misses 38 % of them.

If you were looking for frauds, missing 38 % could be too many.

## 6. A popular remedy: create more rare cases {#step-6}

**SMOTE** invents people of the rare class, halfway between two real ones, until the classes are equal. SpinoML does it in the training rows only: the validation part stays real.

{{code smote}}

{{output smote}}

The recall jumps to 93 %, but the precision falls to 52 %: nearly half of the alarms are false. There is also a hidden cost. The next step shows it.

## 7. Can you believe the probabilities? {#step-7}

The model gives a probability for each person. If it says 70 % for 100 people, about 70 of them should have a high income. A model that keeps this promise is *calibrated*. The reliability chart checks it: the closer to the diagonal, the better.

{{code reliability}}

![Reliability of the model trained on the real data](img:reliability-first)

![Reliability of the model trained with SMOTE](img:reliability-balanced)

Without SMOTE, the probabilities are right. With SMOTE, they are far too high: when the model says 80 %, the truth is around 40 %. This is no surprise: it learned in an invented world where one person in two earns more than 50K.

## 8. A better remedy: move the threshold {#step-8}

The first model has good probabilities. It is only too strict: it answers "more than 50K" when the probability is above 0.5. **Nothing forces you to keep 0.5.**

{{code threshold}}

{{output threshold}}

There is no training here: it is the same model, read in another way. A lower threshold finds more cases, and gives more false alarms. The chart at the top of this page shows every choice.

Which one is right? This is not a question for the model but for your project: **what does a missed case cost, compared with a false alarm?** Here, let us say that we want to find about 80 % of the cases: 0.3 does it on the validation part.

## 9. The final score {#step-9}

{{code test}}

{{output test}}

![Predictions and truth on the test part](img:confusion)

The recall is 79 % on the test part, a little under the 82 % of the validation part. This is normal: the threshold was chosen on the validation part, which was a bit lucky. The interval says how much the number could change with other people. Keep a margin if you must reach a target.

## 10. Save the model and use it {#step-10}

{{code use}}

{{output use}}

The person is described as in the file: an age, the name of a job. The model holds the preparation of the training, and applies it itself. The threshold is not in the model: give it at each prediction. `inputSchema` lists the ten answers the model needs. `income-outputs.json` keeps the predictions of the validation part, to draw charts later: you will need these two files in [Add predictions and charts to a Next.js app](#/tutorials/nextjs).

## Check your result {#check}

| | Expected |
|---|---|
| Accuracy without a model | 0.759 |
| First model: precision and recall | 0.801 and 0.621 |
| With SMOTE: precision and recall | 0.517 and 0.929 |
| Threshold 0.3, test part: precision and recall | 0.654 and 0.788 |

## The complete script {#script}

{{script}}

## Going further {#further}

- **Repair bad probabilities** with [CalibratedClassifier](#/docs/models/CalibratedClassifier), when a model has them.
- **Give more weight to the rare class** instead of inventing cases: the `classWeight` parameter of [LogisticRegression](#/docs/models/LogisticRegression).
- **Compare models without a threshold**, with the ROC AUC or the average precision: [Metrics](#/docs/models/metrics).
- **All the ways to encode a category:** [otherEncodings](#/docs/preprocessing/otherEncodings).
