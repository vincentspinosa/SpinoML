/** The page of the current route. */
import { route } from "../router";
import { LandingPage } from "../pages/landing/LandingPage";
import { LegalPage } from "../pages/legal/LegalPage";
import { DocsPage } from "../pages/docs/DocsPage";
import { TutorialPage } from "../pages/tutorial/TutorialPage";

export function CurrentPage() {
  const { name } = route.value;
  if (name === "home") return <LandingPage />;
  if (name === "tutorial") return <TutorialPage />;
  if (name === "docs") return <DocsPage />;
  return <LegalPage id={name} />;
}
