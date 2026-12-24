import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { beforeEach, describe, expect, it } from 'vitest';
import { computeScrubValue } from '../src/ui/components/ui/NumberScrubber';
import { clampMenuPosition } from '../src/ui/components/ui/ContextMenu';
import {
  ACTION_LINE_DURATION_MS,
  DEFAULT_TOAST_DURATION_MS,
  ERROR_TOAST_DURATION_MS,
  LINE_DURATION_MS,
  MAX_VISIBLE_TOASTS,
  useToastStore,
} from '../src/ui/stores/toastStore';

describe('Phase 10.2 — Tactile UI Primitives', () => {
  describe('NumberScrubber computeScrubValue', () => {
    it('applies step, Shift (0.1x), and Alt (10x) modifiers accurately', () => {
      expect(computeScrubValue(10, 40, 0.5, {}, undefined, undefined, 4)).toBe(15);
      expect(computeScrubValue(10, 40, 0.5, { shiftKey: true }, undefined, undefined, 4)).toBe(10.5);
      expect(computeScrubValue(10, 40, 0.5, { altKey: true }, undefined, undefined, 4)).toBe(60);
      expect(computeScrubValue(10, -20, 1, {}, undefined, undefined, 4)).toBe(5);
    });

    it('clamps to [min, max] and avoids -0', () => {
      expect(computeScrubValue(0, -100, 1, {}, -5, 5, 4)).toBe(-5);
      expect(computeScrubValue(0, 100, 1, {}, -5, 5, 4)).toBe(5);
      const zero = computeScrubValue(0, -0.0001, 0.1, { shiftKey: true }, -1, 1, 4, 2);
      expect(Object.is(zero, -0)).toBe(false);
      expect(zero).toBe(0);
    });
  });

  describe('ContextMenu clampMenuPosition', () => {
    it('keeps menu at pointer when it fits inside the viewport', () => {
      expect(clampMenuPosition(120, 150, 200, 180, 1280, 720)).toEqual({ left: 120, top: 150 });
    });

    it('auto-flips horizontally and vertically near right/bottom edges', () => {
      const pos = clampMenuPosition(1200, 680, 200, 180, 1280, 720, 8);
      expect(pos.left).toBe(1000);
      expect(pos.top).toBe(500);
    });

    it('clamps inside viewport margins even on tiny screens', () => {
      const pos = clampMenuPosition(5, 5, 220, 200, 230, 210, 8);
      expect(pos.left).toBe(8);
      expect(pos.top).toBe(8);
    });

    it('portals to document.body so Dockview transforms cannot offset fixed coordinates', () => {
      const src = readFileSync(
        resolve(__dirname, '../src/ui/components/ui/ContextMenu.tsx'),
        'utf8'
      );
      expect(src).toMatch(/createPortal\s*\(\s*menu\s*,\s*document\.body\s*\)/);
    });
  });

  describe('toastStore queue cap & durations', () => {
    beforeEach(() => {
      useToastStore.getState().clearToasts();
    });

    it('caps visible popups at MAX_VISIBLE_TOASTS by evicting the oldest', () => {
      const store = useToastStore.getState();
      const ids: string[] = [];
      for (let i = 1; i <= 6; i++) {
        ids.push(store.pushToast({ kind: 'warn', title: `Toast ${i}` }));
      }
      const list = useToastStore.getState().toasts;
      expect(list).toHaveLength(MAX_VISIBLE_TOASTS);
      expect(list.map((t) => t.title)).toEqual(['Toast 5', 'Toast 6']);

      store.dismissToast(ids[4]);
      expect(useToastStore.getState().toasts.map((t) => t.title)).toEqual(['Toast 6']);
    });

    it('12.2a: only warnings and errors pop up; what went well is one line, replaced by the next', () => {
      const store = useToastStore.getState();
      const get = () => useToastStore.getState();
      store.pushToast({ kind: 'warn', title: 'Look out', key: 'k' });
      store.pushToast({ kind: 'success', title: 'Saved' });
      const id = store.pushToast({ kind: 'info', title: 'Undid', action: { label: 'Redo', onClick: () => {} } });
      expect(get().toasts.map((t) => t.title)).toEqual(['Look out']);
      expect(get().line).toMatchObject({ title: 'Undid', durationMs: ACTION_LINE_DURATION_MS });
      store.dismissToast(id);
      expect(get().line).toBeNull();
      store.pushToast({ kind: 'success', title: 'Fixed', key: 'k' }); // the news replaces the warning it answers
      expect(get().toasts).toEqual([]);
      expect(get().line).toMatchObject({ title: 'Fixed', durationMs: LINE_DURATION_MS });
    });

    it('uses longer duration for errors than for warnings', () => {
      const store = useToastStore.getState();
      store.pushToast({ kind: 'warn', title: 'Hidden' });
      store.pushToast({ kind: 'error', title: 'Failed' });
      const list = useToastStore.getState().toasts;
      expect(list[0].durationMs).toBe(DEFAULT_TOAST_DURATION_MS);
      expect(list[1].durationMs).toBe(ERROR_TOAST_DURATION_MS);
      expect(ERROR_TOAST_DURATION_MS).toBeGreaterThan(DEFAULT_TOAST_DURATION_MS);
    });
  });
});
