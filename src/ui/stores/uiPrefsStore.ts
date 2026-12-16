import { create } from 'zustand';

export const UI_PREFS_STORAGE_KEY = 'cnori.ui.prefs.v2';
const LEGACY_UI_PREFS_STORAGE_KEY = 'cnori.ui.prefs.v1';

export type ThemeId =
  | 'obsidian'
  | 'studio-light'
  | 'graphite'
  | 'midnight'
  | 'paper'
  | 'high-contrast';

export type AccentId = 'sky' | 'indigo' | 'emerald' | 'amber' | 'coral' | 'mono';

export type DensityMode = 'comfortable' | 'compact';

export type ViewportBgPreset =
  | 'match-theme'
  | 'obsidian-studio'
  | 'studio-light'
  | 'pure-black'
  | 'pure-white'
  | 'classic-cad';

export type WorkbenchId = 'inspect' | 'process' | 'compare' | 'gis';
export type ProcessSubTab = 'clean' | 'normals' | 'regions' | 'sfcalc';
export type CompareSubTab = 'align' | 'icp' | 'compare';
export type GisSubTab = 'csf' | 'raster' | 'volume' | 'reconstruct' | 'analytics';
export type SettingsTabId = 'appearance' | 'rendering' | 'memory' | 'shortcuts';
export type HelpTopicId =
  | 'quickstart'
  | 'viewing'
  | 'measure'
  | 'segment'
  | 'process'
  | 'compare'
  | 'gis'
  | 'formats'
  | 'about';

export interface ThemeMeta {
  id: ThemeId;
  name: string;
  shortName: string;
  description: string;
  isLight: boolean;
  /** Preview swatch hexes for Settings Theme Gallery */
  swatchApp: string;
  swatchPanel: string;
  swatchSurface: string;
  swatchText: string;
  /** Native Windows titleBarOverlay colors (#RRGGBB) */
  titleBarBg: string;
  titleBarSymbol: string;
  /** Default 3D viewport gradient (linear RGB 0..1) */
  bgTop: readonly [number, number, number];
  bgBottom: readonly [number, number, number];
}

export interface AccentMeta {
  id: AccentId;
  name: string;
  darkHex: string;
  lightHex: string;
  description: string;
}

export interface ViewportBgMeta {
  id: ViewportBgPreset;
  name: string;
  description: string;
  cssTop: string;
  cssBottom: string;
  bgTop?: readonly [number, number, number];
  bgBottom?: readonly [number, number, number];
}

export const THEME_LIST: readonly ThemeMeta[] = [
  {
    id: 'obsidian',
    name: 'Obsidian Dark',
    shortName: 'Obsidian',
    description: 'Deep carbon-slate studio dark (default)',
    isLight: false,
    swatchApp: '#090B0E',
    swatchPanel: '#0E1116',
    swatchSurface: '#13171F',
    swatchText: '#EEF2F7',
    titleBarBg: '#090B0E',
    titleBarSymbol: '#C8D2E0',
    bgTop: [0.036, 0.044, 0.056],
    bgBottom: [0.068, 0.080, 0.102],
  },
  {
    id: 'studio-light',
    name: 'Studio Light',
    shortName: 'Light',
    description: 'Crisp drafting-table daylight workspace',
    isLight: true,
    swatchApp: '#E4E9F0',
    swatchPanel: '#F7F9FC',
    swatchSurface: '#EDF1F6',
    swatchText: '#0F172A',
    titleBarBg: '#E4E9F0',
    titleBarSymbol: '#0F172A',
    bgTop: [0.85, 0.88, 0.92],
    bgBottom: [0.94, 0.96, 0.98],
  },
  {
    id: 'graphite',
    name: 'Graphite',
    shortName: 'Graphite',
    description: 'Neutral brushed gunmetal CAD dark',
    isLight: false,
    swatchApp: '#14161A',
    swatchPanel: '#1B1E24',
    swatchSurface: '#22262E',
    swatchText: '#ECEFF4',
    titleBarBg: '#14161A',
    titleBarSymbol: '#D0D5DE',
    bgTop: [0.095, 0.102, 0.114],
    bgBottom: [0.145, 0.155, 0.172],
  },
  {
    id: 'midnight',
    name: 'Midnight Navy',
    shortName: 'Midnight',
    description: 'Deep slate navy for high-contrast LiDAR',
    isLight: false,
    swatchApp: '#070B12',
    swatchPanel: '#0C121E',
    swatchSurface: '#111A2B',
    swatchText: '#E8F0FA',
    titleBarBg: '#070B12',
    titleBarSymbol: '#C6D6EC',
    bgTop: [0.032, 0.048, 0.078],
    bgBottom: [0.068, 0.096, 0.142],
  },
  {
    id: 'paper',
    name: 'Warm Paper',
    shortName: 'Paper',
    description: 'Soft warm archival light palette',
    isLight: true,
    swatchApp: '#E9E4D9',
    swatchPanel: '#F7F4EC',
    swatchSurface: '#EEEAE0',
    swatchText: '#1A1814',
    titleBarBg: '#E9E4D9',
    titleBarSymbol: '#1A1814',
    bgTop: [0.90, 0.885, 0.85],
    bgBottom: [0.96, 0.948, 0.925],
  },
  {
    id: 'high-contrast',
    name: 'High Contrast',
    shortName: 'Contrast',
    description: 'Maximum legibility & WCAG AAA outlines',
    isLight: false,
    swatchApp: '#000000',
    swatchPanel: '#000000',
    swatchSurface: '#080808',
    swatchText: '#FFFFFF',
    titleBarBg: '#000000',
    titleBarSymbol: '#FFFFFF',
    bgTop: [0.0, 0.0, 0.0],
    bgBottom: [0.025, 0.025, 0.025],
  },
];

export const THEME_BY_ID: Record<ThemeId, ThemeMeta> = Object.fromEntries(
  THEME_LIST.map((t) => [t.id, t])
) as Record<ThemeId, ThemeMeta>;

export const ACCENT_LIST: readonly AccentMeta[] = [
  { id: 'sky', name: 'Cyan', darkHex: '#00D8FF', lightHex: '#0284C7', description: 'Crisp high-contrast cyan (default)' },
  { id: 'amber', name: 'Amber', darkHex: '#F59E0B', lightHex: '#B45309', description: 'Warm studio amber highlight' },
  { id: 'emerald', name: 'Emerald', darkHex: '#22C55E', lightHex: '#047857', description: 'GIS & terrain emerald green' },
  { id: 'coral', name: 'Coral Red', darkHex: '#EF4444', lightHex: '#DC2626', description: 'Vivid highlight crimson' },
  { id: 'indigo', name: 'Cobalt Blue', darkHex: '#60A5FA', lightHex: '#2563EB', description: 'Classic CAD steel blue' },
  { id: 'mono', name: 'Monochrome', darkHex: '#F1F5F9', lightHex: '#111827', description: 'Neutral zero-tint accent' },
];

export const VIEWPORT_BG_LIST: readonly ViewportBgMeta[] = [
  {
    id: 'classic-cad',
    name: 'Deep Horizon',
    description: 'Atmospheric steel-blue to midnight CAD stage (default)',
    cssTop: '#0E3A5C',
    cssBottom: '#050911',
    bgTop: [0.055, 0.227, 0.360],
    bgBottom: [0.020, 0.035, 0.067],
  },
  {
    id: 'obsidian-studio',
    name: 'Studio Charcoal',
    description: 'Neutral slate-to-obsidian studio vignette for color-critical RGB',
    cssTop: '#1E242E',
    cssBottom: '#0A0D12',
    bgTop: [0.118, 0.141, 0.180],
    bgBottom: [0.039, 0.051, 0.071],
  },
  {
    id: 'pure-black',
    name: 'Pure Black',
    description: 'Maximum laser / LiDAR contrast',
    cssTop: '#000000',
    cssBottom: '#05070A',
    bgTop: [0.0, 0.0, 0.0],
    bgBottom: [0.02, 0.027, 0.039],
  },
  {
    id: 'studio-light',
    name: 'Studio Light',
    description: 'Clean bright drafting gradient',
    cssTop: '#D5DDE8',
    cssBottom: '#F4F7FA',
    bgTop: [0.835, 0.867, 0.910],
    bgBottom: [0.957, 0.969, 0.980],
  },
  {
    id: 'pure-white',
    name: 'Pure White',
    description: 'Publication & report screenshots',
    cssTop: '#FFFFFF',
    cssBottom: '#FAFAFA',
    bgTop: [1.0, 1.0, 1.0],
    bgBottom: [0.98, 0.98, 0.98],
  },
  {
    id: 'match-theme',
    name: 'Match UI Theme',
    description: 'Syncs 3D viewport background to the active UI chrome theme',
    cssTop: '#13161C',
    cssBottom: '#262C38',
  },
];

const VIEWPORT_BG_BY_ID: Record<ViewportBgPreset, ViewportBgMeta> = Object.fromEntries(
  VIEWPORT_BG_LIST.map((b) => [b.id, b])
) as Record<ViewportBgPreset, ViewportBgMeta>;

const VALID_THEMES = new Set<string>(THEME_LIST.map((t) => t.id));
const VALID_ACCENTS = new Set<string>(ACCENT_LIST.map((a) => a.id));
const VALID_DENSITIES = new Set<string>(['comfortable', 'compact']);
const VALID_VP_BGS = new Set<string>(VIEWPORT_BG_LIST.map((b) => b.id));
const VALID_WORKBENCHES = new Set<string>(['inspect', 'process', 'compare', 'gis']);

export interface PersistedUiPrefs {
  theme: ThemeId;
  lastDarkTheme: ThemeId;
  lastLightTheme: ThemeId;
  accent: AccentId;
  density: DensityMode;
  viewportBgPreset: ViewportBgPreset;
  activeWorkbench: WorkbenchId;
  consoleHeight: number;
  showTelemetryHud: boolean;
  /**
   * True once the user has switched the viewport readout pill on or off themselves. Before that the
   * stored value is only the old default (on), which repeated the status bar, so it is not kept.
   */
  telemetryPillChosen: boolean;
  /** Opt-in floating scalar / distance color bar inside the 3D viewport (off by default). */
  showColorLegend: boolean;
  showControlsHint: boolean;
  loadSampleOnStartup: boolean;
}

export const DEFAULT_UI_PREFS: Readonly<PersistedUiPrefs> = {
  theme: 'obsidian',
  lastDarkTheme: 'obsidian',
  lastLightTheme: 'studio-light',
  accent: 'sky',
  density: 'comfortable',
  viewportBgPreset: 'classic-cad',
  activeWorkbench: 'inspect',
  consoleHeight: 200,
  // The status bar already shows the same readout; the pill is opt-in (Display panel).
  showTelemetryHud: false,
  telemetryPillChosen: false,
  showColorLegend: false,
  showControlsHint: true,
  loadSampleOnStartup: false,
};

export function isLightTheme(theme: ThemeId): boolean {
  return THEME_BY_ID[theme]?.isLight ?? false;
}

export function resolveViewportBackground(
  preset: ViewportBgPreset,
  theme: ThemeId
): { bgTop: [number, number, number]; bgBottom: [number, number, number] } {
  if (preset !== 'match-theme') {
    const meta = VIEWPORT_BG_BY_ID[preset];
    if (meta?.bgTop && meta?.bgBottom) {
      return {
        bgTop: [meta.bgTop[0], meta.bgTop[1], meta.bgTop[2]],
        bgBottom: [meta.bgBottom[0], meta.bgBottom[1], meta.bgBottom[2]],
      };
    }
  }
  const t = THEME_BY_ID[theme] ?? THEME_BY_ID.obsidian;
  return {
    bgTop: [t.bgTop[0], t.bgTop[1], t.bgTop[2]],
    bgBottom: [t.bgBottom[0], t.bgBottom[1], t.bgBottom[2]],
  };
}

/** Returns true when the resolved 3D viewport background is visually light (for adaptive HUD/overlay ink). */
export function isViewportBgLight(preset: ViewportBgPreset, theme: ThemeId): boolean {
  const { bgTop, bgBottom } = resolveViewportBackground(preset, theme);
  const lumTop = 0.2126 * bgTop[0] + 0.7152 * bgTop[1] + 0.0722 * bgTop[2];
  const lumBot = 0.2126 * bgBottom[0] + 0.7152 * bgBottom[1] + 0.0722 * bgBottom[2];
  return 0.5 * (lumTop + lumBot) > 0.45;
}

export function getTitleBarOverlayColors(theme: ThemeId): { color: string; symbolColor: string } {
  const t = THEME_BY_ID[theme] ?? THEME_BY_ID.obsidian;
  return { color: t.titleBarBg, symbolColor: t.titleBarSymbol };
}

export function parseStoredUiPrefs(raw: string | null | undefined): PersistedUiPrefs {
  if (!raw) return { ...DEFAULT_UI_PREFS };
  try {
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    if (!parsed || typeof parsed !== 'object') return { ...DEFAULT_UI_PREFS };
    const theme: ThemeId =
      typeof parsed.theme === 'string' && VALID_THEMES.has(parsed.theme)
        ? (parsed.theme as ThemeId)
        : DEFAULT_UI_PREFS.theme;
    const lastDarkTheme: ThemeId =
      typeof parsed.lastDarkTheme === 'string' &&
      VALID_THEMES.has(parsed.lastDarkTheme) &&
      !isLightTheme(parsed.lastDarkTheme as ThemeId)
        ? (parsed.lastDarkTheme as ThemeId)
        : !isLightTheme(theme)
          ? theme
          : DEFAULT_UI_PREFS.lastDarkTheme;
    const lastLightTheme: ThemeId =
      typeof parsed.lastLightTheme === 'string' &&
      VALID_THEMES.has(parsed.lastLightTheme) &&
      isLightTheme(parsed.lastLightTheme as ThemeId)
        ? (parsed.lastLightTheme as ThemeId)
        : isLightTheme(theme)
          ? theme
          : DEFAULT_UI_PREFS.lastLightTheme;
    const accent: AccentId =
      typeof parsed.accent === 'string' && VALID_ACCENTS.has(parsed.accent)
        ? (parsed.accent as AccentId)
        : DEFAULT_UI_PREFS.accent;
    const density: DensityMode =
      typeof parsed.density === 'string' && VALID_DENSITIES.has(parsed.density)
        ? (parsed.density as DensityMode)
        : DEFAULT_UI_PREFS.density;
    const viewportBgPreset: ViewportBgPreset =
      typeof parsed.viewportBgPreset === 'string' && VALID_VP_BGS.has(parsed.viewportBgPreset)
        ? (parsed.viewportBgPreset as ViewportBgPreset)
        : DEFAULT_UI_PREFS.viewportBgPreset;
    const activeWorkbench: WorkbenchId =
      typeof parsed.activeWorkbench === 'string' && VALID_WORKBENCHES.has(parsed.activeWorkbench)
        ? (parsed.activeWorkbench as WorkbenchId)
        : DEFAULT_UI_PREFS.activeWorkbench;
    const consoleHeight =
      typeof parsed.consoleHeight === 'number' && Number.isFinite(parsed.consoleHeight)
        ? Math.max(140, Math.min(420, Math.round(parsed.consoleHeight)))
        : DEFAULT_UI_PREFS.consoleHeight;
    return {
      theme,
      lastDarkTheme,
      lastLightTheme,
      accent,
      density,
      viewportBgPreset,
      activeWorkbench,
      consoleHeight,
      showTelemetryHud:
        parsed.telemetryPillChosen === true && typeof parsed.showTelemetryHud === 'boolean'
          ? parsed.showTelemetryHud
          : DEFAULT_UI_PREFS.showTelemetryHud,
      telemetryPillChosen: parsed.telemetryPillChosen === true,
      showColorLegend:
        typeof parsed.showColorLegend === 'boolean'
          ? parsed.showColorLegend
          : DEFAULT_UI_PREFS.showColorLegend,
      showControlsHint:
        typeof parsed.showControlsHint === 'boolean'
          ? parsed.showControlsHint
          : DEFAULT_UI_PREFS.showControlsHint,
      loadSampleOnStartup:
        typeof parsed.loadSampleOnStartup === 'boolean'
          ? parsed.loadSampleOnStartup
          : DEFAULT_UI_PREFS.loadSampleOnStartup,
    };
  } catch {
    return { ...DEFAULT_UI_PREFS };
  }
}

function readStorage(): PersistedUiPrefs {
  try {
    if (typeof globalThis.localStorage === 'undefined') return { ...DEFAULT_UI_PREFS };
    const v2 = globalThis.localStorage.getItem(UI_PREFS_STORAGE_KEY);
    if (v2) return parseStoredUiPrefs(v2);
    const v1 = globalThis.localStorage.getItem(LEGACY_UI_PREFS_STORAGE_KEY);
    if (v1) {
      const migrated = parseStoredUiPrefs(v1);
      // Decouple 3D viewport stage from UI chrome when migrating from legacy v1 default
      if (migrated.viewportBgPreset === 'match-theme') {
        migrated.viewportBgPreset = DEFAULT_UI_PREFS.viewportBgPreset;
      }
      return migrated;
    }
    return { ...DEFAULT_UI_PREFS };
  } catch {
    return { ...DEFAULT_UI_PREFS };
  }
}

function writeStorage(prefs: PersistedUiPrefs): void {
  try {
    if (typeof globalThis.localStorage === 'undefined') return;
    globalThis.localStorage.setItem(UI_PREFS_STORAGE_KEY, JSON.stringify(prefs));
  } catch {
    // Ignore storage quota/security errors.
  }
}

export function applyUiPrefsToDom(
  prefs: Pick<PersistedUiPrefs, 'theme' | 'accent' | 'density'>,
  rootEl?: HTMLElement | null
): { color: string; symbolColor: string } {
  const target = rootEl ?? (typeof document !== 'undefined' ? document.documentElement : null);
  if (target) {
    target.dataset.theme = prefs.theme;
    target.dataset.accent = prefs.accent;
    target.dataset.density = prefs.density;
    target.dataset.colorScheme = isLightTheme(prefs.theme) ? 'light' : 'dark';
  }
  return getTitleBarOverlayColors(prefs.theme);
}

export interface UiPrefsState extends PersistedUiPrefs {
  zenMode: boolean;
  consoleOpen: boolean;
  consoleActiveTab: 'console' | 'jobs';
  settingsOpen: boolean;
  settingsTab: SettingsTabId;
  helpOpen: boolean;
  helpTopic: HelpTopicId;
  controlsHintDismissed: boolean;
  processTab: ProcessSubTab;
  compareTab: CompareSubTab;
  gisTab: GisSubTab;
  showPivotReticle: boolean;
  showSelectionBBox: boolean;
  /** 10.13 L2: draw a marker and the ID next to each labeled target point. */
  showTargetLabels: boolean;
  viewportIdle: boolean;

  setTheme: (theme: ThemeId) => void;
  toggleDarkLight: () => void;
  setAccent: (accent: AccentId) => void;
  setDensity: (density: DensityMode) => void;
  setViewportBgPreset: (preset: ViewportBgPreset) => void;
  setActiveWorkbench: (wb: WorkbenchId) => void;
  setProcessTab: (tab: ProcessSubTab) => void;
  setCompareTab: (tab: CompareSubTab) => void;
  setGisTab: (tab: GisSubTab) => void;
  setShowPivotReticle: (show: boolean) => void;
  togglePivotReticle: () => void;
  setShowSelectionBBox: (show: boolean) => void;
  toggleSelectionBBox: () => void;
  setShowTargetLabels: (show: boolean) => void;
  setViewportIdle: (idle: boolean) => void;
  setZenMode: (zen: boolean) => void;
  toggleZenMode: () => void;
  setConsoleOpen: (open: boolean, tab?: 'console' | 'jobs') => void;
  toggleConsoleOpen: () => void;
  setConsoleHeight: (height: number) => void;
  setSettingsOpen: (open: boolean) => void;
  setSettingsTab: (tab: SettingsTabId) => void;
  openSettingsTab: (tab: SettingsTabId) => void;
  setHelpOpen: (open: boolean) => void;
  setHelpTopic: (topic: HelpTopicId) => void;
  openHelp: (topic?: HelpTopicId) => void;
  setShowTelemetryHud: (show: boolean) => void;
  setShowColorLegend: (show: boolean) => void;
  setShowControlsHint: (show: boolean) => void;
  dismissControlsHint: () => void;
  setLoadSampleOnStartup: (load: boolean) => void;
  resetUiPrefs: () => void;
}

function extractPersisted(s: UiPrefsState): PersistedUiPrefs {
  return {
    theme: s.theme,
    lastDarkTheme: s.lastDarkTheme,
    lastLightTheme: s.lastLightTheme,
    accent: s.accent,
    density: s.density,
    viewportBgPreset: s.viewportBgPreset,
    activeWorkbench: s.activeWorkbench,
    consoleHeight: s.consoleHeight,
    showTelemetryHud: s.showTelemetryHud,
    telemetryPillChosen: s.telemetryPillChosen,
    showColorLegend: s.showColorLegend,
    showControlsHint: s.showControlsHint,
    loadSampleOnStartup: s.loadSampleOnStartup,
  };
}

const initialPrefs = readStorage();

export const useUiPrefsStore = create<UiPrefsState>((set, get) => {
  const persist = () => writeStorage(extractPersisted(get()));
  return {
    ...initialPrefs,
    zenMode: false,
    consoleOpen: false,
    consoleActiveTab: 'console',
    settingsOpen: false,
    settingsTab: 'appearance',
    helpOpen: false,
    helpTopic: 'quickstart',
    controlsHintDismissed: false,
    processTab: 'clean',
    compareTab: 'align',
    gisTab: 'csf',
    showPivotReticle: true,
    showSelectionBBox: true,
    showTargetLabels: true,
    viewportIdle: true,

    setTheme: (theme) => {
      if (!VALID_THEMES.has(theme)) return;
      set((s) => ({
        theme,
        lastDarkTheme: isLightTheme(theme) ? s.lastDarkTheme : theme,
        lastLightTheme: isLightTheme(theme) ? theme : s.lastLightTheme,
      }));
      applyUiPrefsToDom(get());
      persist();
    },

    toggleDarkLight: () => {
      const s = get();
      const next = isLightTheme(s.theme) ? s.lastDarkTheme : s.lastLightTheme;
      set({ theme: next });
      applyUiPrefsToDom(get());
      persist();
    },

    setAccent: (accent) => {
      if (!VALID_ACCENTS.has(accent)) return;
      set({ accent });
      applyUiPrefsToDom(get());
      persist();
    },

    setDensity: (density) => {
      if (!VALID_DENSITIES.has(density)) return;
      set({ density });
      applyUiPrefsToDom(get());
      persist();
    },

    setViewportBgPreset: (viewportBgPreset) => {
      if (!VALID_VP_BGS.has(viewportBgPreset)) return;
      set({ viewportBgPreset });
      persist();
    },

    setActiveWorkbench: (activeWorkbench) => {
      if (!VALID_WORKBENCHES.has(activeWorkbench)) return;
      set({ activeWorkbench });
      persist();
    },

    setProcessTab: (processTab) => set({ processTab }),
    setCompareTab: (compareTab) => set({ compareTab }),
    setGisTab: (gisTab) => set({ gisTab }),
    setShowPivotReticle: (showPivotReticle) => set({ showPivotReticle }),
    togglePivotReticle: () => set((s) => ({ showPivotReticle: !s.showPivotReticle })),
    setShowSelectionBBox: (showSelectionBBox) => set({ showSelectionBBox }),
    toggleSelectionBBox: () => set((s) => ({ showSelectionBBox: !s.showSelectionBBox })),
    setShowTargetLabels: (showTargetLabels) => set({ showTargetLabels }),
    setViewportIdle: (viewportIdle) => set({ viewportIdle }),

    setZenMode: (zenMode) => set({ zenMode }),
    toggleZenMode: () => set((s) => ({ zenMode: !s.zenMode })),

    setConsoleOpen: (consoleOpen, tab) =>
      set((s) => ({
        consoleOpen,
        consoleActiveTab: tab ?? s.consoleActiveTab,
      })),

    toggleConsoleOpen: () => set((s) => ({ consoleOpen: !s.consoleOpen })),

    setConsoleHeight: (height) => {
      const clamped = Math.max(140, Math.min(420, Math.round(height)));
      set({ consoleHeight: clamped });
      persist();
    },

    setSettingsOpen: (settingsOpen) => set({ settingsOpen }),
    setSettingsTab: (settingsTab) => set({ settingsTab }),
    openSettingsTab: (settingsTab) => set({ settingsOpen: true, settingsTab }),
    setHelpOpen: (helpOpen) => set({ helpOpen }),
    setHelpTopic: (helpTopic) => set({ helpTopic }),
    openHelp: (topic) =>
      set((s) => ({
        helpOpen: true,
        helpTopic: topic ?? s.helpTopic,
      })),

    setShowTelemetryHud: (showTelemetryHud) => {
      set({ showTelemetryHud, telemetryPillChosen: true });
      persist();
    },

    setShowColorLegend: (showColorLegend) => {
      set({ showColorLegend });
      persist();
    },

    setShowControlsHint: (showControlsHint) => {
      set({ showControlsHint, controlsHintDismissed: false });
      persist();
    },

    dismissControlsHint: () => set({ controlsHintDismissed: true }),

    setLoadSampleOnStartup: (loadSampleOnStartup) => {
      set({ loadSampleOnStartup });
      persist();
    },

    resetUiPrefs: () => {
      set({
        ...DEFAULT_UI_PREFS,
        zenMode: false,
        consoleOpen: false,
        controlsHintDismissed: false,
      });
      applyUiPrefsToDom(get());
      persist();
    },
  };
});
