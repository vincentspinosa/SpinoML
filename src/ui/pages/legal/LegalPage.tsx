/**
 * Legal pages `#/legal/mentions | privacy | cookies` (MVP plan M8.1, D22): short sections with
 * `[placeholders]` for the legal details, to be filled in before launch. They need no engine.
 */
import { useMemo } from "preact/hooks";
import { legalText, type LegalPageId } from "../../../legal/content";
import { renderMarkdown } from "../../../docs/markdown";
import { getLocale, t } from "../../../i18n/translate";
import { hrefOf } from "../../router";

export function LegalPage({ id }: { id: LegalPageId }) {
  const body = useMemo(() => renderMarkdown(legalText(id, getLocale()), { anchorHref: (a) => `${hrefOf(id)}#${a}` }), [id]);
  return (
    <section class="page legal-page" data-testid={`legal-${id}`}>
      <h1>{t(`legal.${id}.title`)}</h1>
      <div class="docs-content legal-content">{body}</div>
    </section>
  );
}
