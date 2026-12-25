/** The SDK's version (sdk/node/package.json, inlined by the build) and the engine's id. */
import pkg from "../../package.json" with { type: "json" };
import { ENGINE_ID } from "../../../../src/engine/types";

export const SDK_VERSION: string = pkg.version;
export { ENGINE_ID };
