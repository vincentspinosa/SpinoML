/** The tutorial dataset, a CSV text (see engine.ts). */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const tutorialCsv = (): string => fs.readFileSync(path.join(path.dirname(fileURLToPath(import.meta.url)), "../../../src/assets/breast-cancer-dataset.csv"), "utf8");
