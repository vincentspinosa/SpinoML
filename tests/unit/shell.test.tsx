// @vitest-environment jsdom
/** Application shell (UI plan U1): navigation, legacy islands, toasts, file routing. */
import { afterEach, beforeAll, describe, expect, it } from "vitest";
import { h } from "preact";
import { useState } from "preact/hooks";
import { until, mount, type Mounted } from "../helpers/mount";

(globalThis as Record<string, unknown>).__SPINOM_WASM_BASE64__ = "";
(globalThis as Record<string, unknown>).__SPINOM_WORKER_SOURCE__ = "";
window.scrollTo = () => undefined; // not implemented by jsdom

let App: typeof import("../../src/ui/shell/App").App;
let router: typeof import("../../src/ui/router");
let notes: typeof import("../../src/ui/store/notifications");
let files: typeof import("../../src/ui/shell/files");

beforeAll(async () => {
  router = await import("../../src/ui/router");
  notes = await import("../../src/ui/store/notifications");
  files = await import("../../src/ui/shell/files");
  App = (await import("../../src/ui/shell/App")).App;
  router.startRouter(window);
});

let m: Mounted | null = null;
afterEach(() => {
  m?.unmount();
  m = null;
  notes.toasts.value = [];
});

const go = async (hash: string) => {
  await m!.act(() => {
    window.location.hash = hash;
    window.dispatchEvent(new HashChangeEvent("hashchange"));
  });
};

describe("application shell", () => {
  it("renders the landing with the start panel, and the header links mark the current page", async () => {
    m = mount(h(App, {}));
    await go("#/");
    expect(m.el.querySelector('[data-testid="landing-hero"]')).not.toBeNull();
    expect(m.el.querySelector('[data-testid="start-panel"]')).not.toBeNull();
    await go("#/data/import");
    expect(m.el.querySelector('[data-testid="csv-file"]')).not.toBeNull();
    expect(m.el.querySelector('[data-testid="nav-data"]')!.getAttribute("aria-current")).toBe("page");
    expect(m.el.querySelector('[data-testid="data-tab-prepare"]')!.textContent).toBe("Preprocessing");
    expect(m.el.querySelector('[data-testid="nav-train"]')!.getAttribute("aria-current")).toBeNull();
    await go("#/nowhere");
    expect(m.el.querySelector('[data-testid="route-not-found"]')).not.toBeNull();
  });

  it("landing buttons navigate; in-page anchors do not change the page", async () => {
    m = mount(h(App, {}));
    await go("#/");
    await m.act(() => {
      (m!.el.querySelector('[data-testid="landing-build"]') as HTMLElement).click();
    });
    await go(window.location.hash);
    expect(router.route.value.name).toBe("model_create");
    await m.act(() => {
      window.location.hash = "#docs-data-preprocessing";
      window.dispatchEvent(new HashChangeEvent("hashchange"));
    });
    expect(router.route.value.name).toBe("model_create");
  });

  it("toasts show, close, and stay in the notification list", async () => {
    m = mount(h(App, {}));
    await m.act(() => {
      notes.toast("saved", "success");
      notes.toast("broken", "error");
    });
    expect(m.el.querySelectorAll(".toast").length).toBe(2);
    await m.act(() => (m!.el.querySelector(".toast-error .toast-close") as HTMLElement).click());
    expect(m.el.querySelectorAll(".toast").length).toBe(1);
    expect(notes.notifications.value.slice(0, 2).map((n) => n.message)).toEqual(["broken", "saved"]);
  });

  it("files are routed by type: tables to Import, models to Train, others refused", async () => {
    expect(files.kindOfFile("data.CSV")).toBe("table");
    expect(files.kindOfFile("m.spinoml")).toBe("model");
    expect(files.kindOfFile("x.png")).toBe("unknown");
    m = mount(h(App, {}));
    await go("#/");
    await m.act(() => files.openFile(new File(["a,b\n1,2\n"], "t.csv", { type: "text/csv" })));
    await go(window.location.hash);
    expect(router.route.value.name).toBe("import");
    // The rebuilt Import page takes the dropped file itself (no DataTransfer needed) and scans it.
    await m.act(() => undefined);
    expect(files.pendingFile.value).toBeNull();
    await until(() => notes.toasts.value.some((n) => /Opened/.test(n.message)));
    await m.act(() => files.openFile(new File(["x"], "x.png")));
    expect(notes.toasts.value.some((n) => n.kind === "warning" && /cannot open/.test(n.message))).toBe(true);
  });
});
