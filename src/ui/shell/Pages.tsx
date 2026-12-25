/**
 * The page for the current route (MVP plan, section 1). The engine gate blocks computation pages
 * when the engine failed.
 */
import { route, legacyPageOf, DATA_ROUTES } from "../router";
import { wasm } from "../store";
import { isComputationPage } from "../../app/wasm-gate";
import { LandingPage } from "../pages/landing/LandingPage";
import { LegalPage } from "../pages/legal/LegalPage";
import { EngineGate } from "./EngineGate";
import { DataTabs } from "./DataTabs";
import { DataPage } from "../pages/data/DataPage";
import { ImportPage } from "../pages/import/ImportPage";
import { FixPage } from "../pages/fix/FixPage";
import { PreparePage } from "../pages/prepare/PreparePage";
import { TrainPage } from "../pages/train/TrainPage";
import { PredictPage } from "../pages/predict/PredictPage";
import { ChartsPage } from "../pages/charts/ChartsPage";
import { DocsPage } from "../pages/docs/DocsPage";

export function CurrentPage() {
  const r = route.value;
  const w = wasm.value;
  if (r.name === "home") {
    return <LandingPage />;
  }
  if (w && !w.ok && isComputationPage(legacyPageOf(r.name))) {
    return (
      <>
        {DATA_ROUTES.includes(r.name) ? <DataTabs /> : null}
        <EngineGate causes={w.causes} />
      </>
    );
  }
  if (DATA_ROUTES.includes(r.name)) {
    return (
      <>
        <DataTabs />
        {r.name === "import" ? <ImportPage /> : r.name === "prepare" ? <PreparePage /> : r.name === "fix" ? <FixPage /> : <DataPage />}
      </>
    );
  }
  if (r.name === "train" || r.name === "model_create" || r.name === "train_config") return <TrainPage />;
  if (r.name === "predict") return <PredictPage />;
  if (r.name === "visualize") return <ChartsPage />;
  if (r.name === "docs") return <DocsPage />;
  if (r.name === "mentions" || r.name === "cookies") return <LegalPage id={r.name} />;
  return <LegalPage id="privacy" />;
}
