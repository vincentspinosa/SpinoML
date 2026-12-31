/**
 * The tutorials: what each one is, its text (`en/<id>.md`), and its files in `examples/tutorials/<id>/`:
 * the code the page shows, what it prints and draws (recorded by `npm run test:tutorials -- --record`,
 * and checked by the same command), and the address of its dataset.
 */
import housePricesText from "./en/house-prices.md";
import housePricesScript from "../../examples/tutorials/house-prices/tutorial.mjs";
import housePricesOutput from "../../examples/tutorials/house-prices/output.json";
import housePrices from "../../examples/tutorials/house-prices/tutorial.json";
import housePricesImportances from "../../examples/tutorials/house-prices/importances.svg";
import housePricesPredicted from "../../examples/tutorials/house-prices/predicted-vs-actual.svg";
import penguinsText from "./en/penguins.md";
import penguinsScript from "../../examples/tutorials/penguins/tutorial.mjs";
import penguinsOutput from "../../examples/tutorials/penguins/output.json";
import penguins from "../../examples/tutorials/penguins/tutorial.json";
import penguinsGroups from "../../examples/tutorials/penguins/groups.svg";
import httpApiText from "./en/http-api.md";
import httpApiServer from "../../examples/tutorials/http-api/server.mjs";
import httpApiDockerfile from "../../examples/tutorials/http-api/Dockerfile";
import httpApiDistricts from "../../examples/tutorials/http-api/districts.json";
import httpApiOutput from "../../examples/tutorials/http-api/output.json";
import incomeText from "./en/income.md";
import incomeScript from "../../examples/tutorials/income/tutorial.mjs";
import incomeOutput from "../../examples/tutorials/income/output.json";
import income from "../../examples/tutorials/income/tutorial.json";
import incomeThreshold from "../../examples/tutorials/income/threshold.svg";
import incomeReliabilityFirst from "../../examples/tutorials/income/reliability-first.svg";
import incomeReliabilityBalanced from "../../examples/tutorials/income/reliability-balanced.svg";
import incomeConfusion from "../../examples/tutorials/income/confusion.svg";
import digitsText from "./en/digits.md";
import digitsScript from "../../examples/tutorials/digits/tutorial.mjs";
import digitsOutput from "../../examples/tutorials/digits/output.json";
import digits from "../../examples/tutorials/digits/tutorial.json";
import digitsConfusion from "../../examples/tutorials/digits/confusion.svg";
import digitsLoss from "../../examples/tutorials/digits/loss.svg";
import airText from "./en/air.md";
import airScript from "../../examples/tutorials/air/tutorial.mjs";
import airOutput from "../../examples/tutorials/air/output.json";
import air from "../../examples/tutorials/air/tutorial.json";
import airTenDays from "../../examples/tutorials/air/ten-days.svg";
import customersText from "./en/customers.md";
import customersScript from "../../examples/tutorials/customers/tutorial.mjs";
import customersOutput from "../../examples/tutorials/customers/output.json";
import customers from "../../examples/tutorials/customers/tutorial.json";
import customersScores from "../../examples/tutorials/customers/scores.svg";
import fixDataText from "./en/fix-data.md";
import fixDataScript from "../../examples/tutorials/fix-data/tutorial.mjs";
import fixDataOutput from "../../examples/tutorials/fix-data/output.json";
import fixDataOrders from "../../examples/tutorials/fix-data/orders.csv";
import nextjsText from "./en/nextjs.md";
import nextjsOutput from "../../examples/tutorials/nextjs/output.json";
import nextjsScreen from "../../examples/tutorials/nextjs/screen.jpg";
import nextjsModel from "../../examples/tutorials/nextjs/app/model.js";
import nextjsRoute from "../../examples/tutorials/nextjs/app/api/predict/route.js";
import nextjsForm from "../../examples/tutorials/nextjs/app/form.jsx";
import nextjsChart from "../../examples/tutorials/nextjs/app/chart.jsx";
import nextjsPage from "../../examples/tutorials/nextjs/app/page.jsx";
import nextjsLayout from "../../examples/tutorials/nextjs/app/layout.jsx";

export interface Tutorial {
  id: string;
  title: string;
  /** What the reader builds. */
  builds: string;
  problem: string;
  /** The main functions used. */
  functions: string[];
  /** null: it uses the result of another tutorial. */
  dataset: { name: string; rows: string; file: string; url: string; bytes: number; licence: string; credit: string; page: string } | null;
  /** Shown in the list instead of the dataset. */
  uses?: string;
  text: string;
  /** The main file, in parts (`// #region <name>`); "" when the tutorial shows several files. */
  script: string;
  /** Other files the text shows whole, by name. */
  files?: Record<string, string>;
  /** What each part of the script prints. */
  output: Record<string, string>;
  images: Record<string, string>;
}

const svg = (text: string) => `data:image/svg+xml,${encodeURIComponent(text)}`;

export const TUTORIALS: readonly Tutorial[] = [
  {
    id: "house-prices",
    title: "Predict house prices",
    builds: "A model that estimates the price of houses from a description of their district, compared with simpler ones and measured on districts it has never seen",
    problem: "Regression: predict a number",
    functions: ["Dataset.load", "splitTrainValTest", "DataScript", "LinearRegression", "GradientBoostingRegressor", "Chart", "Model.load"],
    dataset: {
      ...housePrices.dataset,
      name: "California Housing Prices",
      rows: "20,640 districts, 10 columns",
      licence: "Apache License 2.0",
      credit: "R. Kelley Pace and Ronald Barry, Sparse Spatial Autoregressions, Statistics and Probability Letters, 1997, from the 1990 census. This version, with a few missing values and the category of the place, was made by Aurélien Géron for his book Hands-On Machine Learning.",
      page: "https://github.com/ageron/handson-ml2/tree/master/datasets/housing",
    },
    text: housePricesText,
    script: housePricesScript,
    output: housePricesOutput,
    images: { importances: svg(housePricesImportances), "predicted-vs-actual": svg(housePricesPredicted) },
  },
  {
    id: "fix-data",
    title: "Using our fixData() module",
    builds: "A clean file from a badly written one, with one line of code, then with your own choices, and the same repair replayed on the file of the next month",
    problem: "Repair a file before its preprocessing",
    functions: ["fixData", "problemsFound", "saveFixScript", "Dataset.load", "DataScript"],
    dataset: null,
    uses: "A small file of orders, given in the tutorial",
    text: fixDataText,
    script: fixDataScript,
    files: { "orders.csv": fixDataOrders },
    output: fixDataOutput,
    images: {},
  },
  {
    id: "income",
    title: "Find the rare cases",
    builds: "A model that finds people with a high income, who are one in four, and a way to choose between missed cases and false alarms",
    problem: "Classification with unbalanced classes",
    functions: ["Dataset.fromText", "target_encode", "smote", "GradientBoostingClassifier", "Chart (reliability, threshold)", "predict (threshold)"],
    dataset: {
      ...income.dataset,
      name: "Adult (Census Income)",
      rows: "32,561 people, 15 columns",
      licence: "CC BY 4.0",
      credit: "Barry Becker and Ronny Kohavi, Adult, UCI Machine Learning Repository, 1996, https://doi.org/10.24432/C5XW20",
      page: "https://archive.ics.uci.edu/dataset/2/adult",
    },
    text: incomeText,
    script: incomeScript,
    output: incomeOutput,
    images: { threshold: svg(incomeThreshold), "reliability-first": svg(incomeReliabilityFirst), "reliability-balanced": svg(incomeReliabilityBalanced), confusion: svg(incomeConfusion) },
  },
  {
    id: "digits",
    title: "Train a neural network, stop it, resume it",
    builds: "A network that reads handwritten digits, whose training can be interrupted and continued without changing its result",
    problem: "Classification of images",
    functions: ["MLP", "run.on", "checkpoint", "resumeFrom", "Chart (loss_curve, confusion)"],
    dataset: {
      ...digits.dataset,
      name: "Optical Recognition of Handwritten Digits",
      rows: "5,620 images of 64 pixels",
      licence: "CC BY 4.0",
      credit: "Ethem Alpaydin and Cenk Kaynak, Optical Recognition of Handwritten Digits, UCI Machine Learning Repository, 1998, https://doi.org/10.24432/C50P49",
      page: "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
    },
    text: digitsText,
    script: digitsScript,
    output: digitsOutput,
    images: { confusion: svg(digitsConfusion), loss: svg(digitsLoss) },
  },
  {
    id: "air",
    title: "Forecast air pollution",
    builds: "A model that forecasts the fine particles in the air of Beijing 12 hours ahead, without using the future by mistake",
    problem: "Regression on data in time",
    functions: ["Dataset.loadZip", "lag", "rolling", "diff", "splitTemporal", "GradientBoostingRegressor"],
    dataset: {
      ...air.dataset,
      name: "Beijing PM2.5",
      rows: "43,824 hours, 13 columns",
      licence: "CC BY 4.0",
      credit: "Song Chen, Beijing PM2.5, UCI Machine Learning Repository, 2015, https://doi.org/10.24432/C5JS49",
      page: "https://archive.ics.uci.edu/dataset/381/beijing+pm2+5+data",
    },
    text: airText,
    script: airScript,
    output: airOutput,
    images: { "ten-days": svg(airTenDays) },
  },
  {
    id: "penguins",
    title: "Find groups without knowing the answer",
    builds: "A model that finds three groups among penguins from four measures, without being told that there are three species",
    problem: "Clustering: find groups",
    functions: ["DataScript", "KMeans", "result.toDataset", "Chart"],
    dataset: {
      ...penguins.dataset,
      name: "Palmer Penguins",
      rows: "344 penguins, 8 columns",
      licence: "CC0 (public domain)",
      credit: "Allison Horst, Alison Hill and Kristen Gorman, palmerpenguins, 2020. Data collected by Kristen Gorman and the Palmer Station, Antarctica LTER.",
      page: "https://allisonhorst.github.io/palmerpenguins/",
    },
    text: penguinsText,
    script: penguinsScript,
    output: penguinsOutput,
    images: { groups: svg(penguinsGroups) },
  },
  {
    id: "customers",
    title: "Detect unusual customers",
    builds: "A model that scores the customers of a wholesaler, from usual to unusual, and scores new ones",
    problem: "Anomaly detection",
    functions: ["Dataset.loadZip", "dataset.profile", "log", "IsolationForest", "result.toDataset", "Chart (anomaly_scores)"],
    dataset: {
      ...customers.dataset,
      name: "Wholesale customers",
      rows: "440 customers, 8 columns",
      licence: "CC BY 4.0",
      credit: "Margarida Cardoso, Wholesale customers, UCI Machine Learning Repository, 2013, https://doi.org/10.24432/C5030X",
      page: "https://archive.ics.uci.edu/dataset/292/wholesale+customers",
    },
    text: customersText,
    script: customersScript,
    output: customersOutput,
    images: { scores: svg(customersScores) },
  },
  {
    id: "http-api",
    title: "Serve a model with an HTTP API",
    builds: "A server that answers predictions to any program, refuses wrong requests clearly, and is ready for Docker",
    problem: "Put a model in production",
    functions: ["Model.fromJSON", "model.warmUp", "model.toJsonSchema", "model.predict", "SpinoMLError", "SpinoML.close"],
    dataset: null,
    uses: "The model of “Predict house prices”",
    text: httpApiText,
    script: httpApiServer,
    files: { Dockerfile: httpApiDockerfile, "districts.json": JSON.stringify(httpApiDistricts, null, 2) },
    output: httpApiOutput,
    images: {},
  },
  {
    id: "nextjs",
    title: "Add predictions and charts to a Next.js app",
    builds: "A web page with a form made from the model, its prediction, and a chart drawn in the browser",
    problem: "Show a model to its users",
    functions: ["Model.load", "model.inputSchema", "model.predict", "Chart.create", "chart.toJSON"],
    dataset: null,
    uses: "The model of “Find the rare cases”",
    text: nextjsText,
    script: "",
    files: { "app/model.js": nextjsModel, "app/api/predict/route.js": nextjsRoute, "app/form.jsx": nextjsForm, "app/chart.jsx": nextjsChart, "app/page.jsx": nextjsPage, "app/layout.jsx": nextjsLayout },
    output: nextjsOutput,
    images: { screen: nextjsScreen },
  },
];

/** The script without its marks: what the reader copies. */
export const wholeScript = (t: Tutorial): string => t.script.replace(/^\/\/ #(region|endregion).*\n/gm, "").replace(/\n{3,}/g, "\n\n").trim();

/** One part of the script (`// #region <name>` … `// #endregion`); null when it does not exist. */
export function partOfScript(t: Tutorial, name: string): string | null {
  return new RegExp(`^// #region ${name}\\n([\\s\\S]*?)^// #endregion`, "m").exec(t.script)?.[1]?.trim() ?? null;
}
