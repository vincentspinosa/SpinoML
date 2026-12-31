Data in time is special. Tomorrow depends on today, and a model must never see the future. Most mistakes in this field are the same one: letting the future slip in. In this tutorial, you forecast the air pollution of a city 12 hours before, and you see how to avoid this mistake.

## What you will build {#result}

A model that forecasts the fine particles in the air of Beijing 12 hours ahead, from the pollution and the weather now. It is wrong by 46 µg/m³ on average. Answering "the same as now" is wrong by 52.

![Measured and predicted pollution during ten days](img:ten-days)

It is an honest result, not a miracle: forecasting is hard. The model sees the high and low periods coming, but not the sudden falls, when the wind turns.

**Time:** about 25 minutes. The script itself runs in less than a minute.

## Before you start {#before}

You need Node.js 22.12 or later. Create a folder, and install SpinoML in it:

```bash
mkdir air
cd air
npm init -y
npm install spinoml
```

Then create an empty file, `tutorial.mjs`. There is nothing to run yet: at each step below, add the code at the end of this file, save it, and run the whole file with `node tutorial.mjs`.

## The dataset {#dataset}

{{dataset}}

Put the ZIP file in your folder, next to `tutorial.mjs`:

{{download}}

Each row is one hour, from 2010 to 2014:

| Column | Meaning |
|---|---|
| `No` | The number of the row, in the order of time |
| `year`, `month`, `day`, `hour` | The date |
| `pm2.5` | Fine particles, in µg/m³. **This is what the model predicts** |
| `DEWP`, `TEMP`, `PRES` | Dew point (the humidity), temperature, pressure |
| `cbwd` | The direction of the wind: NE, NW, SE, or calm and variable (`cv`) |
| `Iws` | The speed of the wind, added up since it last turned |
| `Is`, `Ir` | Hours of snow and rain. Not used here |

## 1. Load the data {#step-1}

`Dataset.loadZip` reads the tables inside a ZIP file. You do not need to open it.

{{code load}}

{{output load}}

Before you model a series, check that its rows are **in the order of time, with no hole**: a missing hour would shift everything that follows. Here, there is one row per hour, even when the pollution was not measured.

## 2. Only use what is known {#step-2}

You want a forecast 12 hours ahead. So for each hour, the model can only use what was known **12 hours before**. The temperature of the same hour would help, but nobody knows it 12 hours before.

`lag` does exactly this: it copies the value of 12 rows above.

{{code features}}

{{output features}}

- **`lag`** gives the pollution and the weather, as they were 12 hours before.
- **`rolling`** gives the average pollution of the 24 hours before that: is it a polluted period, or a short peak? `minPeriods: 12` accepts up to 12 missing hours in the average.
- **`diff`** says if the pressure was going up or down. A change of pressure announces a change of weather.
- **`drop_columns`** removes the weather of the hour to predict. **Forget this step, and the model cheats.**

The new columns have the name of their source, and what was done to it.

## 3. Split by time {#step-3}

{{code complete}}

{{output complete}}

`splitTemporal` gives the oldest hours to the training, the next ones to the validation, and the latest to the test. This is the situation of real life: you learn from the past, and predict what comes after.

`dropRowsMissing` removes the hours without a measure, or without a measure 12 hours before.

## 4. The forecast to beat {#step-4}

The simplest forecast says: "in 12 hours, it will be the same as now". It needs no model, and it is often hard to beat.

{{code naive}}

{{output naive}}

Always compute it. A model that does not beat it is useless, however good its other numbers look.

## 5. Train two models {#step-5}

{{code models}}

{{output models}}

Both beat the simple forecast. The gradient boosting is a little better: it can learn that a north wind cleans the air, except when it is weak.

`year` and `day` are left out. The model would learn that "2011 was like this", which says nothing about 2015. `month` and `hour` come back every year and every day: they are useful.

## 6. The mistake to avoid {#step-6}

What happens with a random split, as in the other tutorials?

{{code trap}}

{{output trap}}

It is the same model, on the same data. With a random split, the error looks much smaller, and **this number is false**. The hour to predict at 3 p.m. has 2 p.m. and 4 p.m. in the training part, and the pollution changes slowly: the model just reads the answer next to it. On the hours that really come later, the error is the second one.

If a forecast looks too good, look for the future in the data.

## 7. The final score {#step-7}

{{code test}}

{{output test}}

Both numbers are lower than on the validation part: each year has its own difficulty. What counts is the difference: the model gains 10 % on the simple forecast.

## 8. Draw it {#step-8}

{{code chart}}

The chart is at the top of this page. `predict` takes the rows to use in second place: here, 240 hours in the middle of the test part.

## 9. Forecast hours that do not exist yet {#step-9}

The file ends on 31 December 2014, at 11 p.m. What about the next 12 hours?

{{code forecast}}

{{output forecast}}

The idea: add 12 rows to the last two days, with the date and nothing else. Give them to `predict` as they are: the model keeps the steps of the script, and fills the columns from what is known. The rest of the added rows does not matter, because the script removes it. The model predicts the last 12 rows: the pollution goes down during the first night of 2015.

In a real service, a scheduled task would do this every hour, with the latest measures.

## Check your result {#check}

| | Expected |
|---|---|
| "Same as now", validation part | 57.5 |
| Linear regression, gradient boosting | 50.7 and 48.6 |
| Test part: "same as now", gradient boosting | 51.6 and 46.4 |
| First and last forecast hours | 37 and 14 µg/m³ |

## The complete script {#script}

{{script}}

## Going further {#further}

- **Change the horizon:** set `HOURS` to 6 or 24. The further you look, the closer the model gets to the simple forecast.
- **Give the model a weather forecast.** If you have one for the hours to come, you can use the weather of the hour itself: it is then known in advance.
- **Measure on several periods**, not only one, with the protocol `"time_series_cv"`: [How a model is measured](#/docs/models/evaluation).
- **All the steps for data in time:** [dates](#/docs/preprocessing/dates).
