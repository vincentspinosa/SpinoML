/**
 * Site header (UI plan U1.2): brand and the main navigation, as real links (hash routes), on one
 * line. When one line does not fit (narrow window, large text), everything but the brand goes behind
 * the menu button: the header measures what it needs instead of guessing a breakpoint.
 */
import { route, hrefOf, DATA_ROUTES, MODEL_ROUTES } from "../router";
import { HEADER_LINKS, MAIN_NAV } from "./nav";
import { dataEntry } from "./DataTabs";
import { t } from "../../i18n/translate";
import { useEffect, useLayoutEffect, useRef, useState } from "preact/hooks";

/** Small screens: everything but the brand sits behind this button (three lines ↔ an X). */
function MenuIcon({ open }: { open: boolean }) {
  return (
    <svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
      {open ? (
        <path d="M6 6l12 12M18 6L6 18" />
      ) : (
        <path d="M4 7h16M4 12h16M4 17h16" />
      )}
    </svg>
  );
}

export function Header() {
  const current = route.value.name;
  const [open, setOpen] = useState(false);
  const [compact, setCompact] = useState(false);
  const headerRef = useRef<HTMLElement>(null);
  const innerRef = useRef<HTMLDivElement>(null);
  const brandRef = useRef<HTMLAnchorElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  // A new page closes the menu.
  useEffect(() => setOpen(false), [route.value]);
  // One line when it fits: measured in the one-line layout, then the layout that fits is kept.
  useLayoutEffect(() => {
    const header = headerRef.current;
    const inner = innerRef.current;
    const brand = brandRef.current;
    const menu = menuRef.current;
    if (!header || !inner || !brand || !menu || typeof getComputedStyle !== "function") return;
    const check = () => {
      const was = header.dataset.compact;
      header.dataset.compact = "false";
      const cs = getComputedStyle(inner);
      const avail = inner.clientWidth - (parseFloat(cs.paddingLeft) || 0) - (parseFloat(cs.paddingRight) || 0);
      const need = brand.offsetWidth + menu.scrollWidth + (parseFloat(cs.columnGap) || 0);
      const c = avail > 0 && need > avail + 0.5;
      header.dataset.compact = was ?? "false";
      setCompact(c);
    };
    check();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(check);
    ro.observe(inner);
    ro.observe(menu);
    return () => ro.disconnect();
  }, []);
  return (
    <header class="site-header" ref={headerRef} data-compact={compact ? "true" : "false"}>
      <div class="site-header-inner" ref={innerRef}>
        <a href={hrefOf("home")} class="brand-link" data-testid="brand-home" ref={brandRef}>
          {t("app.name")}
        </a>
        <button
          type="button"
          class="menu-toggle"
          aria-controls="site-menu"
          aria-expanded={open}
          aria-label={t(open ? "nav.menuClose" : "nav.menuOpen")}
          data-testid="menu-toggle"
          onClick={() => setOpen(!open)}
        >
          <MenuIcon open={open} />
        </button>
        <div id="site-menu" class="site-header-menu" data-open={open ? "true" : "false"} data-testid="site-menu" ref={menuRef}>
        <nav aria-label={t("nav.primary")} class="site-nav" onClick={(e) => ((e.target as HTMLElement).closest("a") ? setOpen(false) : undefined)}>
          {MAIN_NAV.map((n) => {
            // "Data" is current on any of its three views.
            const on = n.route === "import" ? DATA_ROUTES.includes(current) : n.route === "train" ? MODEL_ROUTES.includes(current) : current === n.route;
            return (
              <a key={n.route} href={hrefOf(n.route === "import" ? dataEntry.value : n.route)} data-testid={n.testId} {...(on ? { "aria-current": "page" } : {})}>
                {t(n.labelKey)}
              </a>
            );
          })}
          <span class="nav-sep" aria-hidden="true" />
          {HEADER_LINKS.map((n) => (
            <a key={n.route} href={hrefOf(n.route)} data-testid={n.testId} class="nav-secondary" {...(current === n.route ? { "aria-current": "page" } : {})}>
              {t(n.labelKey)}
            </a>
          ))}
        </nav>
        </div>
      </div>
    </header>
  );
}
