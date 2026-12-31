/** "For scikit-learn users": the tables of names, from the registries. */
import { getOperation } from "../../../src/pipeline/registry";
import { API, categoryPath } from "../../docs/reference/generated";
import { sklearnClass, sklearnName } from "../../docs/reference/sklearn";
import { inline } from "../../docs/markdown";
import { t } from "../../i18n";
import { docHref } from "./reference";

/** One line per model class: scikit-learn's class, and the parameters whose name differs by more than its case. */
export function SklearnModels() {
  const models = API.models.flatMap((m) => {
    const cls = sklearnClass(m.id);
    return cls ? [{ ...m, sklearn: cls }] : [];
  });
  return (
    <div class="table-scroll" data-testid="docs-sklearn-models">
      <table class="profile-table docs-table">
        <thead>
          <tr>
            <th>scikit-learn</th>
            <th>SpinoML</th>
            <th>{t("docs.sklearn.params")}</th>
          </tr>
        </thead>
        <tbody>
          {models.map((m) => {
            const others = m.params.flatMap((p) => {
              const name = sklearnName(m.id, p.name);
              // `seed` is in every model that draws random numbers: the text says it once.
              const same = name === null || p.name === "seed" || name.replace(/[`_]/g, "").toLowerCase() === p.name.toLowerCase();
              return same ? [] : [`${name} → \`${p.name}\``];
            });
            return (
              <tr key={m.id}>
                <td title={m.sklearn}>
                  <code>{m.sklearn.split(".").pop()}</code>
                </td>
                <td>
                  <a href={docHref(`models/${m.cls}`)}>{m.cls}</a>
                </td>
                <td>{others.length ? others.map((o, i) => <div key={i}>{inline(o)}</div>) : "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

/** One line per preprocessing step that has a counterpart in a Python library. */
export function SklearnFunctions() {
  const rows = API.categories.flatMap((c) => c.ops.flatMap((o) => (getOperation(o.id).doc.reference ? [{ c, o, reference: getOperation(o.id).doc.reference! }] : [])));
  return (
    <div class="table-scroll" data-testid="docs-sklearn-functions">
      <table class="profile-table docs-table">
        <thead>
          <tr>
            <th>{t("docs.sklearn.python")}</th>
            <th>{t("docs.sklearn.function")}</th>
            <th>{t("docs.sklearn.operation")}</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ c, o, reference }) => (
            <tr key={o.id}>
              <td>
                <code>{reference}</code>
              </td>
              <td>
                <a href={docHref([...categoryPath(c), o.fn].join("/"))}>{o.fn}</a>
              </td>
              <td>
                <code>{o.id}</code>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
