import { beforeEach, describe, expect, it } from 'vitest';
import {
  ACCENT_LIST,
  DEFAULT_UI_PREFS,
  THEME_LIST,
  UI_PREFS_STORAGE_KEY,
  VIEWPORT_BG_LIST,
  applyUiPrefsToDom,
  getTitleBarOverlayColors,
  isLightTheme,
  isViewportBgLight,
  parseStoredUiPrefs,
  resolveViewportBackground,
  useUiPrefsStore,
  type ThemeId,
} from '../src/ui/stores/uiPrefsStore';

function createMemoryStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() {
      return map.size;
    },
    clear() {
      map.clear();
    },
    getItem(key: string) {
      return map.get(key) ?? null;
    },
    key(index: number) {
      return Array.from(map.keys())[index] ?? null;
    },
    removeItem(key: string) {
      map.delete(key);
    },
    setItem(key: string, value: string) {
      map.set(key, String(value));
    },
  };
}

describe('Phase 10.1 — uiPrefsStore & multi-theme engine', () => {
  beforeEach(() => {
    Object.defineProperty(globalThis, 'localStorage', {
      value: createMemoryStorage(),
      configurable: true,
      writable: true,
    });
    useUiPrefsStore.getState().resetUiPrefs();
  });

  it('recovers gracefully from missing, corrupt, or invalid stored JSON', () => {
    expect(parseStoredUiPrefs(null)).toEqual(DEFAULT_UI_PREFS);
    expect(parseStoredUiPrefs('')).toEqual(DEFAULT_UI_PREFS);
    expect(parseStoredUiPrefs('{not-valid-json')).toEqual(DEFAULT_UI_PREFS);
    expect(parseStoredUiPrefs('123')).toEqual(DEFAULT_UI_PREFS);

    const sanitized = parseStoredUiPrefs(
      JSON.stringify({
        theme: 'nonexistent-theme',
        accent: 'neon-pink',
        density: 'giant',
        viewportBgPreset: 'mars',
        activeWorkbench: 'unknown',
        consoleHeight: 9999,
        showTelemetryHud: 'yes',
      })
    );
    expect(sanitized.theme).toBe('graphite');
    expect(sanitized.accent).toBe('sky');
    expect(sanitized.density).toBe('comfortable');
    expect(sanitized.viewportBgPreset).toBe('classic-cad');
    expect(sanitized.activeWorkbench).toBe('inspect');
    expect(sanitized.consoleHeight).toBe(420); // clamped
    expect(sanitized.showTelemetryHud).toBe(false);
    expect(sanitized.showColorLegend).toBe(false);
  });

  it('persists preferences to localStorage and round-trips through parseStoredUiPrefs', () => {
    const store = useUiPrefsStore.getState();
    store.setTheme('paper');
    store.setAccent('emerald');
    store.setDensity('compact');
    store.setViewportBgPreset('pure-white');
    store.setActiveWorkbench('gis');
    store.setConsoleHeight(280);
    store.setShowTelemetryHud(false);
    store.setShowColorLegend(true);
    store.setLoadSampleOnStartup(true);

    const raw = globalThis.localStorage.getItem(UI_PREFS_STORAGE_KEY);
    expect(raw).toBeTruthy();
    const parsed = parseStoredUiPrefs(raw);
    expect(parsed).toMatchObject({
      theme: 'paper',
      lastLightTheme: 'paper',
      lastDarkTheme: 'graphite',
      accent: 'emerald',
      density: 'compact',
      viewportBgPreset: 'pure-white',
      activeWorkbench: 'gis',
      consoleHeight: 280,
      showTelemetryHud: false,
      showColorLegend: true,
      loadSampleOnStartup: true,
    });
  });

  it('toggleDarkLight remembers the last chosen dark and light themes', () => {
    const s = useUiPrefsStore.getState();
    s.setTheme('graphite');
    expect(useUiPrefsStore.getState().theme).toBe('graphite');
    expect(isLightTheme('graphite')).toBe(false);

    s.toggleDarkLight();
    expect(useUiPrefsStore.getState().theme).toBe('studio-light');
    expect(isLightTheme(useUiPrefsStore.getState().theme)).toBe(true);

    s.setTheme('paper');
    s.toggleDarkLight();
    expect(useUiPrefsStore.getState().theme).toBe('graphite');

    s.toggleDarkLight();
    expect(useUiPrefsStore.getState().theme).toBe('paper');
  });

  it('resolves valid 0..1 RGB viewport backgrounds for all 9 themes and all 9 presets', () => {
    expect(THEME_LIST).toHaveLength(9);
    expect(ACCENT_LIST).toHaveLength(6);
    expect(VIEWPORT_BG_LIST).toHaveLength(9);

    for (const t of THEME_LIST) {
      const matched = resolveViewportBackground('match-theme', t.id);
      expect(matched.bgTop).toEqual([...t.bgTop]);
      expect(matched.bgBottom).toEqual([...t.bgBottom]);
      for (const c of [...matched.bgTop, ...matched.bgBottom]) {
        expect(Number.isFinite(c)).toBe(true);
        expect(c).toBeGreaterThanOrEqual(0);
        expect(c).toBeLessThanOrEqual(1);
      }

      // Light themes have bright backgrounds; dark themes have dark backgrounds.
      const avg = (matched.bgTop[0] + matched.bgTop[1] + matched.bgTop[2]) / 3;
      if (t.isLight) expect(avg).toBeGreaterThan(0.75);
      else expect(avg).toBeLessThan(0.25);
    }

    // Explicit overrides ignore the active theme.
    const pureWhite = resolveViewportBackground('pure-white', 'obsidian');
    expect(pureWhite.bgTop).toEqual([1.0, 1.0, 1.0]);
    const pureBlack = resolveViewportBackground('pure-black', 'studio-light');
    expect(pureBlack.bgTop).toEqual([0.0, 0.0, 0.0]);

    // Default Deep Horizon ('classic-cad') stays dark regardless of UI chrome theme for scan contrast.
    expect(isViewportBgLight('classic-cad', 'studio-light')).toBe(false);
    expect(isViewportBgLight('classic-cad', 'obsidian')).toBe(false);
    expect(isViewportBgLight('pure-white', 'obsidian')).toBe(true);
    expect(isViewportBgLight('sky-daylight', 'graphite')).toBe(true);
    expect(isViewportBgLight('steel-mist', 'studio-light')).toBe(false);
    expect(isViewportBgLight('nordic-dusk', 'studio-light')).toBe(false);
    expect(isViewportBgLight('match-theme', 'studio-light')).toBe(true);
    expect(isViewportBgLight('match-theme', 'obsidian')).toBe(false);
  });

  it('provides valid #RRGGBB Windows titlebar overlay colors and applies DOM dataset attributes', () => {
    const hexRe = /^#[0-9A-Fa-f]{6}$/;
    for (const t of THEME_LIST) {
      const colors = getTitleBarOverlayColors(t.id);
      expect(colors.color).toMatch(hexRe);
      expect(colors.symbolColor).toMatch(hexRe);
    }

    const fakeRoot = { dataset: {}, style: { removeProperty: () => {} } } as unknown as HTMLElement;
    const overlay = applyUiPrefsToDom(
      { theme: 'studio-light' as ThemeId, accent: 'indigo', customAccent: '#a855f7', density: 'compact' },
      fakeRoot
    );
    expect(fakeRoot.dataset.theme).toBe('studio-light');
    expect(fakeRoot.dataset.accent).toBe('indigo');
    expect(fakeRoot.dataset.density).toBe('compact');
    expect(fakeRoot.dataset.colorScheme).toBe('light');
    expect(overlay).toEqual({ color: '#E4E9F0', symbolColor: '#0F172A' });
  });
});
