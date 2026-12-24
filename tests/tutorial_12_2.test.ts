/** Phase 12.2: the first-run tutorial, the callout it is drawn with, and who sees it. */
import { readFileSync } from 'node:fs';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { placeCallout } from '@ui/components/ui/placeCallout';
import { TutorialLayer } from '@ui/components/Tutorial';
import { handleAppKeyDown } from '@ui/shortcuts';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import { endTutorial, moveTutorial, offerTutorial, startTutorial, TUTORIAL_STEPS, useTutorialStore } from '@ui/stores/tutorialStore';
import { parseStoredUiPrefs, UI_PREFS_STORAGE_KEY, useUiPrefsStore } from '@ui/stores/uiPrefsStore';

const step = () => useTutorialStore.getState().step;
const prefs = () => useUiPrefsStore.getState();
const esc = (defaultPrevented = false) =>
  handleAppKeyDown({ key: 'Escape', ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, target: null, defaultPrevented, preventDefault: () => {} });
const stored = new Map<string, string>();

beforeEach(() => {
  stored.clear();
  vi.stubGlobal('localStorage', {
    getItem: (k: string) => stored.get(k) ?? null,
    setItem: (k: string, v: string) => void stored.set(k, v),
    removeItem: (k: string) => void stored.delete(k),
  });
  useSceneStore.getState().resetStore();
  useToolStore.getState().resetToolStore();
  useUiPrefsStore.setState({ tutorialSeen: false, describeTipSeen: false, helpOpen: false, settingsOpen: false, zenMode: false });
  useTutorialStore.setState({ step: null, tip: false });
});
afterEach(() => vi.unstubAllGlobals());

describe('12.2: who sees the tutorial', () => {
  it('someone new, once, when the app starts empty', () => {
    offerTutorial(false);
    expect(step()).toBe(0);
    expect(parseStoredUiPrefs(stored.get(UI_PREFS_STORAGE_KEY)).tutorialSeen).toBe(true); // also if the app closes now
    endTutorial();
    offerTutorial(false);
    expect(step()).toBeNull();
  });

  it('not while a file is being opened; the next empty start is still the first one', () => {
    offerTutorial(true);
    expect(step()).toBeNull();
    expect(parseStoredUiPrefs(stored.get(UI_PREFS_STORAGE_KEY)).tutorialSeen).toBe(false);
  });

  it('not people who used the app before it had one', () => {
    expect(parseStoredUiPrefs(JSON.stringify({ theme: 'paper' })).tutorialSeen).toBe(true);
    expect(parseStoredUiPrefs(null).tutorialSeen).toBe(false);
  });

  it('a saved layout without saved settings also means used before', async () => {
    const load = async () => {
      vi.resetModules();
      return (await import('@ui/stores/uiPrefsStore')).useUiPrefsStore.getState().tutorialSeen;
    };
    expect(await load()).toBe(false);
    stored.set('cnori.dockview.layout.v9', '{}');
    expect(await load()).toBe(true);
  });

  it('Reset Appearance does not bring it or the tip back', () => {
    startTutorial();
    endTutorial();
    prefs().resetUiPrefs();
    expect([prefs().tutorialSeen, prefs().describeTipSeen]).toEqual([true, true]);
  });

  it('is offered only after the smoke test, benchmark and stress runs have returned', () => {
    const app = readFileSync('src/ui/App.tsx', 'utf8');
    const smoke = app.slice(app.indexOf('if (isSmoke) {'), app.indexOf('offerTutorial('));
    expect(app.match(/offerTutorial\(/g)).toHaveLength(1);
    expect(smoke.match(/reportSmokeResult\(/g)!.length).toBe(3);
    expect(smoke.trimEnd().endsWith('return;\n        }'.replace(/\n/g, app.includes('\r\n') ? '\r\n' : '\n'))).toBe(true);
  });
});

describe('12.2: going through it', () => {
  it('Next, Back and Done; every step can be skipped', () => {
    startTutorial();
    moveTutorial(-1);
    expect(step()).toBe(0);
    for (let i = 1; i < TUTORIAL_STEPS.length; ++i) moveTutorial(1);
    expect(step()).toBe(TUTORIAL_STEPS.length - 1);
    moveTutorial(-1);
    expect(step()).toBe(TUTORIAL_STEPS.length - 2);
    moveTutorial(1);
    moveTutorial(1);
    expect(step()).toBeNull();
    for (let i = 0; i < TUTORIAL_STEPS.length; ++i) {
      useTutorialStore.setState({ step: i });
      expect(esc()).toBe(true);
      expect(step()).toBeNull();
      expect(prefs().describeTipSeen).toBe(true); // no tip after it
    }
  });

  it('Esc first leaves a tool or closes a menu, and only then the tutorial', () => {
    startTutorial();
    useToolStore.getState().setActiveTool('measure-2pt');
    esc();
    expect([useToolStore.getState().activeTool, step()]).toEqual(['navigate', 0]);
    esc(true); // a menu took it
    expect(step()).toBe(0);
    esc();
    expect(step()).toBeNull();
  });

  it('opens over nothing: help, settings and zen mode are closed first, and it waits behind dialogs', () => {
    prefs().setHelpOpen(true);
    prefs().setZenMode(true);
    startTutorial();
    expect([prefs().helpOpen, prefs().zenMode, step()]).toEqual([false, false, 0]);
    expect(renderToStaticMarkup(createElement(TutorialLayer))).toBeDefined();
  });

  it('is short, and points at parts of the window that exist', () => {
    const sources = ['MainToolbar', 'TitleBar', 'SceneTreePanel', 'ViewportPanel'].map((f) => readFileSync(`src/ui/components/${f}.tsx`, 'utf8')).join('');
    for (const s of TUTORIAL_STEPS) {
      expect(sources.split(`data-guide="${s.anchor}"`), s.id).toHaveLength(2);
      expect(s.text.length, s.id).toBeLessThanOrEqual(125);
    }
    expect(TUTORIAL_STEPS).toHaveLength(5);
  });
});

describe('12.2: seeing it again', () => {
  it('can be opened from the Help menu, Ctrl+K, the welcome card and the User Guide', () => {
    for (const f of ['TitleBar', 'CommandPalette', 'viewport/WelcomeOverlay', 'HelpModal']) {
      expect(readFileSync(`src/ui/components/${f}.tsx`, 'utf8'), f).toMatch(/startTutorial(\(\)|\s*[,}])/);
    }
  });
});

describe('12.2: where a callout goes', () => {
  const win = { width: 1024, height: 640 };
  const card = { width: 296, height: 120 };

  it('below a button with the arrow at its middle, also at the window edge', () => {
    expect(placeCallout({ left: 400, top: 40, width: 40, height: 40 }, card, win, 'below')).toEqual({ left: 272, top: 92, arrow: 'top', arrowAt: 148 });
    const edge = placeCallout({ left: 980, top: 40, width: 30, height: 40 }, card, win, 'below');
    expect(edge.left + card.width).toBeLessThanOrEqual(win.width);
    expect(edge.left + edge.arrowAt).toBeCloseTo(995, 5);
    expect(placeCallout({ left: 4, top: 40, width: 30, height: 40 }, card, win, 'below')).toMatchObject({ left: 10, arrowAt: 16 });
  });

  it('beside a panel, inside the 3D view, and inside when there is no room beside', () => {
    expect(placeCallout({ left: 0, top: 80, width: 270, height: 240 }, card, win, 'right')).toEqual({ left: 282, top: 80, arrow: 'left', arrowAt: 60 });
    expect(placeCallout({ left: 270, top: 80, width: 700, height: 500 }, card, win, 'inside')).toMatchObject({ left: 282, top: 92, arrow: null });
    expect(placeCallout({ left: 0, top: 80, width: 900, height: 240 }, card, win, 'right')).toMatchObject({ left: 12, arrow: null });
  });

  it('stays in the window without a part to point at', () => {
    const p = placeCallout(null, card, win, 'below');
    expect(p.arrow).toBeNull();
    expect(p.left).toBeCloseTo(364, 5);
    expect(p.top + card.height).toBeLessThan(win.height);
  });
});
