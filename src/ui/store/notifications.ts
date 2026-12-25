/**
 * Toasts and notifications (UI plan U1.6). A toast is a short message that disappears; every
 * toast is also kept in the notification list (read later, e.g. a job that ended on another page).
 */
import { signal } from "@preact/signals";

export type NoticeKind = "info" | "success" | "warning" | "error";

export interface Notice {
  id: number;
  kind: NoticeKind;
  message: string;
  at: number;
  read: boolean;
  /** Optional action shown on the toast. */
  action?: { label: string; run: () => void };
}

export const toasts = signal<Notice[]>([]);
export const notifications = signal<Notice[]>([]);

let next = 1;
const MAX_NOTIFICATIONS = 100;
const TIMEOUT: Record<NoticeKind, number> = { info: 4000, success: 4000, warning: 8000, error: 0 };

/** Show a toast (errors stay until closed) and record it. Returns its id. */
export function toast(message: string, kind: NoticeKind = "info", action?: Notice["action"]): number {
  const n: Notice = { id: next++, kind, message, at: Date.now(), read: false, ...(action ? { action } : {}) };
  toasts.value = [...toasts.value, n];
  notifications.value = [n, ...notifications.value].slice(0, MAX_NOTIFICATIONS);
  const ms = TIMEOUT[kind];
  if (ms > 0 && typeof setTimeout !== "undefined") setTimeout(() => dismissToast(n.id), ms);
  return n.id;
}

export function dismissToast(id: number): void {
  toasts.value = toasts.value.filter((t) => t.id !== id);
}

export function markAllRead(): void {
  notifications.value = notifications.value.map((n) => ({ ...n, read: true }));
}

export function unreadCount(): number {
  return notifications.value.filter((n) => !n.read).length;
}
