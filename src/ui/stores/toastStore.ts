import { create } from 'zustand';

export type ToastKind = 'info' | 'success' | 'warn' | 'error';

export const MAX_VISIBLE_TOASTS = 4;
export const DEFAULT_TOAST_DURATION_MS = 4000;
export const ERROR_TOAST_DURATION_MS = 7000;

export interface ToastAction {
  label: string;
  onClick: () => void;
}

export interface ToastInput {
  kind: ToastKind;
  title: string;
  message?: string;
  action?: ToastAction;
  durationMs?: number;
}

export interface ToastItem {
  id: string;
  kind: ToastKind;
  title: string;
  message?: string;
  action?: ToastAction;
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
      (input.kind === 'error' ? ERROR_TOAST_DURATION_MS : DEFAULT_TOAST_DURATION_MS);
    const item: ToastItem = {
      id,
      kind: input.kind,
      title: input.title,
      message: input.message,
      action: input.action,
      durationMs,
      createdAt: Date.now(),
    };
    set((s) => ({
      toasts: [...s.toasts, item].slice(-MAX_VISIBLE_TOASTS),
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
