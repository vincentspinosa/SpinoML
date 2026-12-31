Your model works in a script. Now people must use it. In this tutorial, you build a small web application: a form that asks the right questions, a prediction, and a chart of the model's quality.

## What you will build {#result}

![The application: a form, its answer, and the chart](img:screen)

The form is **not written by hand**: it comes from the model. If you train another one with other columns, the page changes by itself.

**Time:** about 20 minutes. You need to know a little React.

## Before you start {#before}

You need two files made by the tutorial [Find the rare cases](#/tutorials/income): `income.json` and `income-outputs.json`.

Create a folder, and install the packages:

```bash
mkdir income-app
cd income-app
npm init -y
npm pkg set type=module
npm install next react react-dom echarts spinoml
```

The fourth line says that your files use `import`. Without it, Next.js stops with an error, because recent versions of npm write the opposite in `package.json`.

Copy the two files in this folder, and create a folder `app`, where all the code goes.

## 1. Load the model once {#step-1}

`app/model.js`:

{{file app/model.js}}

Every request uses the same model. `loading` keeps the promise, so two visitors arriving together do not load it twice.

## 2. Answer a prediction {#step-2}

`app/api/predict/route.js`:

{{file app/api/predict/route.js}}

- **`runtime = "nodejs"`:** SpinoML needs Node.js. The Edge runtime of Next.js has no worker threads.
- **The answers of the form go to the model as they are:** an age in years, the name of a job. The model holds the preparation of its training, and applies it itself.
- **`threshold: 0.3`** is the choice made in the other tutorial: it finds more of the high incomes.
- **The errors:** a mistake in the request gives a clear message. Any other error is left to Next.js, which logs it.

For the person of the other tutorial, this address answers:

{{output answer}}

And with a text instead of the age:

{{output refused}}

## 3. Build the form from the model {#step-3}

`app/form.jsx`:

{{file app/form.jsx}}

`columns` comes from `model.inputSchema()`. For each column, it says what the form needs:

- **`categories`**: the values seen in the training. They become a list.
- **`min` and `max`**: the range seen in the training. They are a hint, not a limit: outside it, the answer comes with `unusual: true`, and the page says so.

A form gives texts, so the code turns the numbers into real numbers before it sends them.

This file starts with `"use client"`: it runs in the browser. **Never import `spinoml` here.** It only receives `columns`, which is plain JSON.

## 4. Draw a chart in the browser {#step-4}

`app/chart.jsx`:

{{file app/chart.jsx}}

SpinoML computes the chart on the server, and describes it in the format of [Apache ECharts](https://echarts.apache.org). The browser draws it, so the visitor can point at a curve and read the values.

## 5. Put the page together {#step-5}

`app/page.jsx`:

{{file app/page.jsx}}

This is a *server component*: it runs in Node.js, so it can use SpinoML directly. `Chart.create` draws the precision and the recall from the predictions saved in `income-outputs.json`, without training anything again.

`dynamic = "force-dynamic"` computes the page when a visitor asks for it, not once when you build the application.

`app/layout.jsx` is the frame that Next.js asks for:

{{file app/layout.jsx}}

## 6. Start it {#step-6}

```bash
npx next dev
```

Open `http://localhost:3000`, choose the answers, and click **Predict**. For the real version:

```bash
npx next build
npx next start
```

## Check your result {#check}

With these answers, the page shows `>50K` and 84 %: 47 years old, `Private`, 14 years of education, `Married-civ-spouse`, `Exec-managerial`, `Husband`, no capital gain or loss, 45 hours per week, `United-States`.

If the page says that a file cannot be found, check that `income.json` is in the folder where you run `npx next`, not in `app`.

## The complete application {#script}

The files are all on this page. They are also in the [examples/tutorials/nextjs](https://github.com/vincentspinosa/SpinoML/tree/main/examples/tutorials/nextjs) folder of the source code.

## Going further {#further}

- **Show the unusual cases better:** `output.extrapolation.outOfRange` gives the columns outside the range.
- **Write the labels in your own words:** a small table from the column names to your texts is enough.
- **Other ways to show results:** [Display results and charts](#/docs/integrate/display).
- **Put it online:** [Deploy](#/docs/integrate/deploy).
- **More about Next.js:** [Next.js](#/docs/integrate/nextjs), in the Documentation.
