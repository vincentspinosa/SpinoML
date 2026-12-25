/**
 * Information banner logic (MVP plan M8.2, D23): shown once per browser session. On startup,
 * `sessionStorage.rgpd_shown` is read; when it is not "true", the banner is shown and the flag is
 * set at once, so it is shown once per session whether or not it is dismissed. Route changes are
 * hash changes in one document, so it never comes back while navigating; a reload in the same
 * tab keeps sessionStorage. When sessionStorage throws (privacy modes), an in-memory flag is used:
 * at most once per page load.
 */
import { signal } from "@preact/signals";

export const BANNER_KEY = "rgpd_shown";
export const bannerVisible = signal(false);
let shownInMemory = false;

/** Whether the banner is due now (and remember that it was shown). */
export function takeBannerTurn(getStorage: () => Storage | null | undefined = () => globalThis.sessionStorage): boolean {
  try {
    const s = getStorage();
    if (!s) throw new Error("no sessionStorage");
    if (s.getItem(BANNER_KEY) === "true") return false;
    s.setItem(BANNER_KEY, "true");
    return true;
  } catch {
    if (shownInMemory) return false;
    shownInMemory = true;
    return true;
  }
}

export function initBanner(getStorage?: () => Storage | null | undefined): void {
  bannerVisible.value = takeBannerTurn(getStorage);
}

export function dismissBanner(): void {
  bannerVisible.value = false;
}

/** Tests: a new page load. */
export function resetBannerForTests(): void {
  shownInMemory = false;
  bannerVisible.value = false;
}
