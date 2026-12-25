// @vitest-environment jsdom
/** MVP plan M2 (4.1–4.3): Data view switching, the tutorial dataset, Import never unticks ID columns. */
import { beforeAll, beforeEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { h } from "preact";
import { mount } from "../helpers/mount";
import { instantiateEngine } from "../../src/engine/load";
import { wasm } from "../../src/ui/store";
import { adoptWorkspace, workspace, defaultDatasetId } from "../../src/ui/store/workspace";
import { createWorkspace, activeDataset } from "../../src/workspace/workspace";
import { parseHash, route } from "../../src/ui/router";
import { DataTabs, dataEntry, lastDataView } from "../../src/ui/shell/DataTabs";
import * as imp from "../../src/ui/pages/import/state";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const TUTORIAL = fs.readFileSync(path.join(root, "src/assets/breast-cancer-dataset.csv"), "utf8");
window.scrollTo = () => undefined;
Element.prototype.scrollTo = function () {} as never;

beforeAll(async () => {
  const s = await instantiateEngine(fs.readFileSync(path.join(root, "build/spinoml-engine.wasm")));
  if (!s.ok) throw new Error("engine");
  wasm.value = s;
});
beforeEach(() => {
  imp.resetImport();
  adoptWorkspace(createWorkspace());
});

describe("Data view switching (4.1)", () => {
  it("Data leads to Import while the session is empty, then to the last view (Preprocessing by default)", async () => {
    lastDataView.value = null;
    expect(dataEntry.value).toBe("import");
    await imp.importTutorial(TUTORIAL);
    expect(dataEntry.value).toBe("prepare");
    route.value = parseHash("#/data/datasets");
    await new Promise((r) => setTimeout(r, 0));
    expect(lastDataView.value).toBe("data");
    expect(dataEntry.value).toBe("data");
  });

  it("the views are always all shown as tabs, the current one marked (M4.1)", () => {
    for (const [hash, cur] of [["#/data/import", "data-tab-import"], ["#/data/prepare", "data-tab-prepare"], ["#/data/fix", "data-tab-fix"], ["#/data/datasets", "data-tab-datasets"]] as const) {
      route.value = parseHash(hash);
      const m = mount(h(DataTabs, {}));
      const tabs = [...m.el.querySelectorAll('[data-testid="data-tabs"] a')];
      expect(tabs.map((a) => a.textContent)).toEqual(["Import", "Preprocessing", "Fix Dataset", "Datasets"]);
      expect(tabs.filter((a) => a.getAttribute("aria-current") === "page").map((a) => a.getAttribute("data-testid"))).toEqual([cur]);
      m.unmount();
    }
  });
});

describe("tutorial dataset [D20]", () => {
  it("imports through the normal path: 569 rows, the trailing empty header column dropped and reported", async () => {
    const id = await imp.importTutorial(TUTORIAL);
    const ds = activeDataset(workspace.value, id);
    expect(defaultDatasetId(workspace.value)).toBe(id);
    expect(ds.rowIds.length).toBe(569);
    expect(ds.columns.length).toBe(32);
    expect(ds.columns[0]!.meta.name).toBe("id");
    expect(ds.columns.some((c) => c.meta.name === "" || /^col_/.test(c.meta.name))).toBe(false);
    const c = imp.lastCommitted.value!;
    expect(c.likelyIds).toContain("id");
    expect(c.warnings.join(" ")).toMatch(/header ends with 1 extra separator/);
  });
});
