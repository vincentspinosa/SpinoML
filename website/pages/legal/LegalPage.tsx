/** Legal pages `#/legal/mentions | privacy | cookies`: short sections, written in website/legal/en. */
import { useMemo } from "preact/hooks";
import { legalText, type LegalPageId } from "../../legal/content";
import { renderMarkdown } from "../../docs/markdown";
import { t } from "../../i18n";
import { hrefOf } from "../../router";

export function LegalPage({ id }: { id: LegalPageId }) {
  const body = useMemo(() => renderMarkdown(legalText(id), { anchorHref: (a) => `${hrefOf(id)}#${a}` }), [id]);
  return (
    <section class="page legal-page" data-testid={`legal-${id}`}>
      <h1>{t(`legal.${id}.title`)}</h1>
      <div class="docs-content legal-content">{body}</div>
    </section>
  );
}
