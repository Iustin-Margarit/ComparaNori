import { create } from 'zustand';

export type ToastKind = 'info' | 'success' | 'warn' | 'error';

export const MAX_VISIBLE_TOASTS = 4;
export const DEFAULT_TOAST_DURATION_MS = 4000;
export const ERROR_TOAST_DURATION_MS = 7000;
/** 11.8: a notification with a button stays long enough to be read and clicked. */
export const ACTION_TOAST_DURATION_MS = 7000;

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
  toasts: ToastItem[];
  pushToast: (input: ToastInput) => string;
  dismissToast: (id: string) => void;
  clearToasts: () => void;
}

let nextToastSeq = 1;

export const useToastStore = create<ToastState>((set) => ({
  toasts: [],

  pushToast: (input) => {
    const id = `toast-${nextToastSeq++}`;
    const durationMs =
      input.durationMs ??
      (input.kind === 'error'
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
    set((s) => ({
      toasts: [...s.toasts.filter((t) => !item.key || t.key !== item.key), item].slice(-MAX_VISIBLE_TOASTS),
    }));
    return id;
  },

  dismissToast: (id) =>
    set((s) => ({
      toasts: s.toasts.filter((t) => t.id !== id),
    })),

  clearToasts: () => set({ toasts: [] }),
}));

export function notifyToast(input: ToastInput): string {
  return useToastStore.getState().pushToast(input);
}
