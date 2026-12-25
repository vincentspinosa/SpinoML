/** Bootstrap (UI plan U1): mount the shell, start the router, load remembered values and the engine. */
import { WASM_BASE64 } from "./distribution/embedded";
import { render } from "preact";
import { App } from "./ui/shell/App";
import { startRouter } from "./ui/router";
import { wasm } from "./ui/store";
import { instantiateEngine } from "./engine/load";
import { applyAppearance } from "./ui/store/display";
import { loadRememberedValues } from "./remembered/store";
import { setEngineStarter } from "./ui/store/engine";
import { removeOldStorage } from "./ui/store/cleanup";
import "./models/register-implemented";


async function boot(): Promise<void> {
  const root = document.querySelector("#app");
  if (!root) throw new Error("#app missing");
  startRouter(window);
  applyAppearance();
  render(<App />, root);
  // Storage of earlier versions (session, History, Default Values) is removed; then the remembered values.
  void removeOldStorage();
  await loadRememberedValues();
  const bytes = Uint8Array.from(atob(WASM_BASE64), (c) => c.charCodeAt(0));
  // Retry from a blocked page (audit 1.5) runs the same start again.
  setEngineStarter(async () => {
    wasm.value = await instantiateEngine(bytes);
  });
  wasm.value = await instantiateEngine(bytes);
}

void boot();
