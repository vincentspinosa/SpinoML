import { mergeConfig } from "vitest/config";
import base from "./vitest.config";

/** What vitest runs that is not a test: the summary of the accuracy results, and the measure of the speed. */
const config = mergeConfig(base, {});
config.test.include = ["tests/validation/summary.gen.ts", "tests/validation/capacity.bench.ts"];
export default config;
