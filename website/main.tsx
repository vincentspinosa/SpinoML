/** Start of the website: the router, then the page. */
import { render } from "preact";
import { App } from "./shell/App";
import { startRouter } from "./router";

const root = document.querySelector("#app");
if (!root) throw new Error("#app missing");
startRouter(window);
render(<App />, root);
