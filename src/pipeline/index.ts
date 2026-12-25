/** Pipeline engine (engines plan, Phase 5). Importing this module registers every operation. */
import "./ops";
export * from "./spec";
export * from "./schema";
export * from "./selector";
export * from "./registry";
export * from "./executor";
export * from "./validate";
export * from "./fitted";
export * from "./checks";
export * from "./serialize";
export { generatePandasScript } from "./codegen/pandas";
export { ALL_OPERATIONS } from "./ops";
