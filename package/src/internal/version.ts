/** The package's version (package/package.json, inlined by the build) and the engine's id. */
import pkg from "../../package.json" with { type: "json" };
import { ENGINE_ID } from "../../../src/engine/types";

export const PACKAGE_VERSION: string = pkg.version;
export { ENGINE_ID };
