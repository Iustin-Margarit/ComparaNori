import { describe, expect, it } from 'vitest';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  DEFAULT_WINDOW_STATE,
  isRectVisibleOnAnyDisplay,
  loadWindowState,
  MIN_WINDOW_HEIGHT,
  MIN_WINDOW_WIDTH,
  parseWindowState,
  saveWindowState,
} from '../src/main/windowState';

describe('Main window startup & persistent bounds (windowState)', () => {
  const primary = { x: 0, y: 0, width: 1920, height: 1040 };

  it('defaults to maximized on first launch or corrupt JSON', () => {
    expect(parseWindowState(null, [primary])).toEqual(DEFAULT_WINDOW_STATE);
    expect(parseWindowState(null, [primary]).isMaximized).toBe(true);
    expect(parseWindowState('{bad json', [primary])).toEqual(DEFAULT_WINDOW_STATE);
  });

  it('restores saved normal bounds and maximized flag when visible on an attached display', () => {
    const raw = JSON.stringify({ width: 1360, height: 820, x: 100, y: 80, isMaximized: false });
    expect(parseWindowState(raw, [primary])).toEqual({
      width: 1360,
      height: 820,
      x: 100,
      y: 80,
      isMaximized: false,
    });
  });

  it('clamps undersized bounds to minimum window dimensions and drops off-screen monitor coordinates', () => {
    const raw = JSON.stringify({ width: 400, height: 300, x: 3500, y: 100, isMaximized: false });
    expect(parseWindowState(raw, [primary])).toEqual({
      width: MIN_WINDOW_WIDTH,
      height: MIN_WINDOW_HEIGHT,
      isMaximized: false,
    });
    expect(isRectVisibleOnAnyDisplay({ x: 3500, y: 100, width: 1200, height: 800 }, [primary])).toBe(false);
  });

  it('round-trips cleanly to disk via saveWindowState / loadWindowState', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'cnori-winstate-'));
    try {
      const file = path.join(dir, 'window-state.json');
      expect(loadWindowState(file, [primary]).isMaximized).toBe(true);
      saveWindowState(file, { width: 1400, height: 860, x: 40, y: 30, isMaximized: false });
      expect(loadWindowState(file, [primary])).toEqual({
        width: 1400,
        height: 860,
        x: 40,
        y: 30,
        isMaximized: false,
      });
    } finally {
      fs.rmSync(dir, { recursive: true, force: true });
    }
  });
});
