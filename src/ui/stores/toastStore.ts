import { create } from 'zustand';

export type ToastKind = 'info' | 'success' | 'warn' | 'error';

/**
 * 12.2a: a popup is only for what went wrong or needs attention ('warn', 'error'). What went well
 * ('success', 'info') is one line in the status bar: the result itself is on screen, and the console
 * keeps the details.
 */
export const MAX_VISIBLE_TOASTS = 2;
export const DEFAULT_TOAST_DURATION_MS = 5000;
export const ERROR_TOAST_DURATION_MS = 7000;
/** 11.8: a notification with a button stays long enough to be read and clicked. */
export const ACTION_TOAST_DURATION_MS = 7000;
export const LINE_DURATION_MS = 8000;
export const ACTION_LINE_DURATION_MS = 12_000;

const isPopup = (kind: ToastKind): boolean => kind === 'warn' || kind === 'error';

export interface ToastAction {
  label: string;
  onClick: () => void;
}

/** 11.8: what a log entry's notification should say or offer beyond its text (see feedback.ts). */
export interface LogNote {
  title?: string;
  message?: string;
  action?: ToastAction;
  /** Offer `action` only for errors where trying again can work (a locked or moved file). */
  retryOnly?: boolean;
  key?: string;
  /** For text that takes longer to read than usual. */
  durationMs?: number;
  /** Console only: no notification. */
  quiet?: boolean;
}

export interface ToastInput {
  kind: ToastKind;
  title: string;
  message?: string;
  action?: ToastAction;
  secondaryAction?: ToastAction;
  /** A new notification replaces the visible one with the same key (repeated undo, same warning). */
  key?: string;
  durationMs?: number;
}

export interface ToastItem {
  id: string;
  kind: ToastKind;
  title: string;
  message?: string;
  action?: ToastAction;
  secondaryAction?: ToastAction;
  key?: string;
  durationMs: number;
  createdAt: number;
}

interface ToastState {
  /** Popups next to the 3D view, oldest first. */
  toasts: ToastItem[];
  /** The last thing that went well, shown in the status bar until its time is up. */
  line: ToastItem | null;
  pushToast: (input: ToastInput) => string;
  dismissToast: (id: string) => void;
  clearToasts: () => void;
}

let nextToastSeq = 1;

export const useToastStore = create<ToastState>((set) => ({
  toasts: [],
  line: null,

  pushToast: (input) => {
    const id = `toast-${nextToastSeq++}`;
    const popup = isPopup(input.kind);
    const durationMs =
      input.durationMs ??
      (!popup
        ? input.action
          ? ACTION_LINE_DURATION_MS
          : LINE_DURATION_MS
        : input.kind === 'error'
          ? ERROR_TOAST_DURATION_MS
          : input.action
            ? ACTION_TOAST_DURATION_MS
            : DEFAULT_TOAST_DURATION_MS);
    const item: ToastItem = {
      id,
      kind: input.kind,
      title: input.title,
      message: input.message,
      action: input.action,
      secondaryAction: input.secondaryAction,
      key: input.key,
      durationMs,
      createdAt: Date.now(),
    };
    set((s) => {
      const others = s.toasts.filter((t) => !item.key || t.key !== item.key);
      if (!popup) return { line: item, toasts: others };
      return {
        toasts: [...others, item].slice(-MAX_VISIBLE_TOASTS),
        ...(item.key && s.line?.key === item.key ? { line: null } : {}),
      };
    });
    return id;
  },

  dismissToast: (id) =>
    set((s) => ({
      toasts: s.toasts.filter((t) => t.id !== id),
      ...(s.line?.id === id ? { line: null } : {}),
    })),

  clearToasts: () => set({ toasts: [], line: null }),
}));

/** Shows a popup or the status bar line, by `kind`. */
export function notify(input: ToastInput): string {
  return useToastStore.getState().pushToast(input);
}
