import { create } from 'zustand';
import { ACCENT_VARS, accentVars, isHexColor, readableAccent } from '@ui/accent';

export const UI_PREFS_STORAGE_KEY = 'cnori.ui.prefs.v2';
const LEGACY_UI_PREFS_STORAGE_KEY = 'cnori.ui.prefs.v1';

export type ThemeId =
  | 'graphite'
  | 'studio-light'
  | 'midnight'
  | 'warm-dark'
  | 'obsidian'
  | 'paper'
  | 'blueprint'
  | 'forest'
  | 'high-contrast';

export type AccentId = 'sky' | 'indigo' | 'emerald' | 'amber' | 'coral' | 'mono' | 'custom';

export type DensityMode = 'comfortable' | 'compact';

export type ViewportBgPreset =
  | 'classic-cad'
  | 'obsidian-studio'
  | 'steel-mist'
  | 'nordic-dusk'
  | 'sky-daylight'
  | 'pure-black'
  | 'studio-light'
  | 'pure-white'
  | 'match-theme';

export type WorkbenchId = 'inspect' | 'process' | 'compare' | 'gis';
export type ProcessSubTab = 'clean' | 'normals' | 'regions' | 'sfcalc';
export type CompareSubTab = 'align' | 'icp' | 'compare';
export type GisSubTab = 'csf' | 'raster' | 'volume' | 'reconstruct' | 'analytics';
export type SettingsTabId = 'appearance' | 'rendering' | 'memory' | 'assistant' | 'shortcuts';
export type HelpTopicId =
  | 'quickstart'
  | 'saving'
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
    id: 'graphite',
    name: 'Graphite',
    shortName: 'Graphite',
    description: 'Neutral brushed studio gunmetal (default)',
    isLight: false,
    swatchApp: '#16191F',
    swatchPanel: '#1E222A',
    swatchSurface: '#262B35',
    swatchText: '#EEF1F6',
    titleBarBg: '#16191F',
    titleBarSymbol: '#C8D0DC',
    bgTop: [0.115, 0.130, 0.158],
    bgBottom: [0.062, 0.070, 0.086],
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
    id: 'midnight',
    name: 'Nordic Slate',
    shortName: 'Nordic',
    description: 'Rich cool steel-blue dark for LiDAR contrast',
    isLight: false,
    swatchApp: '#131B29',
    swatchPanel: '#1B2638',
    swatchSurface: '#233147',
    swatchText: '#E8F0FA',
    titleBarBg: '#131B29',
    titleBarSymbol: '#BDD0E8',
    bgTop: [0.075, 0.115, 0.195],
    bgBottom: [0.036, 0.056, 0.098],
  },
  {
    id: 'warm-dark',
    name: 'Warm Charcoal',
    shortName: 'Charcoal',
    description: 'Low-blue-light warm espresso studio dark',
    isLight: false,
    swatchApp: '#1B1917',
    swatchPanel: '#24211E',
    swatchSurface: '#2E2A26',
    swatchText: '#F2EFEA',
    titleBarBg: '#1B1917',
    titleBarSymbol: '#D6CFC6',
    bgTop: [0.132, 0.118, 0.106],
    bgBottom: [0.066, 0.058, 0.052],
  },
  {
    id: 'obsidian',
    name: 'Obsidian OLED',
    shortName: 'Obsidian',
    description: 'Deep carbon-black for dark-room contrast',
    isLight: false,
    swatchApp: '#090B0E',
    swatchPanel: '#0E1116',
    swatchSurface: '#13171F',
    swatchText: '#EEF2F7',
    titleBarBg: '#090B0E',
    titleBarSymbol: '#C8D2E0',
    bgTop: [0.036, 0.044, 0.056],
    bgBottom: [0.016, 0.020, 0.028],
  },
  {
    id: 'paper',
    name: 'Warm Paper',
    shortName: 'Paper',
    description: 'Soft warm archival daylight palette',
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
    id: 'blueprint',
    name: 'CAD Blueprint',
    shortName: 'Blueprint',
    description: 'Architectural cobalt-navy drafting theme',
    isLight: false,
    swatchApp: '#0D1E38',
    swatchPanel: '#13294B',
    swatchSurface: '#1A3662',
    swatchText: '#EAF3FF',
    titleBarBg: '#0D1E38',
    titleBarSymbol: '#C6DDF8',
    bgTop: [0.062, 0.145, 0.280],
    bgBottom: [0.028, 0.068, 0.145],
  },
  {
    id: 'forest',
    name: 'Forest GIS',
    shortName: 'Forest',
    description: 'Deep pine-slate dark for terrain & forestry',
    isLight: false,
    swatchApp: '#101A17',
    swatchPanel: '#162420',
    swatchSurface: '#1E302A',
    swatchText: '#E9F4F0',
    titleBarBg: '#101A17',
    titleBarSymbol: '#BDD6CC',
    bgTop: [0.065, 0.118, 0.102],
    bgBottom: [0.030, 0.055, 0.048],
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
  { id: 'sky', name: 'Cyan', darkHex: '#00D8FF', lightHex: '#0369A1', description: 'Crisp high-contrast cyan (default)' },
  { id: 'amber', name: 'Amber', darkHex: '#F59E0B', lightHex: '#B45309', description: 'Warm studio amber highlight' },
  { id: 'emerald', name: 'Emerald', darkHex: '#22C55E', lightHex: '#047857', description: 'GIS & terrain emerald green' },
  { id: 'coral', name: 'Coral Red', darkHex: '#EF4444', lightHex: '#DC2626', description: 'Vivid highlight crimson' },
  { id: 'indigo', name: 'Cobalt Blue', darkHex: '#60A5FA', lightHex: '#2563EB', description: 'Classic CAD steel blue' },
  { id: 'mono', name: 'Monochrome', darkHex: '#F1F5F9', lightHex: '#111827', description: 'Neutral zero-tint accent' },
];

/** The accent people pick themselves, next to the built-in ones. */
export const customAccentMeta = (hex: string): AccentMeta => ({
  id: 'custom',
  name: 'Custom',
  darkHex: hex,
  lightHex: hex,
  description: 'A color of your own',
});

/** The accent as it looks in a theme. */
export function accentHexIn(accent: AccentMeta, theme: ThemeMeta): string {
  if (accent.id === 'custom') return readableAccent(accent.darkHex, theme.swatchPanel);
  return theme.isLight ? accent.lightHex : accent.darkHex;
}

export const VIEWPORT_BG_LIST: readonly ViewportBgMeta[] = [
  {
    id: 'classic-cad',
    name: 'Deep Horizon',
    description: 'Classic steel-blue to midnight CAD stage (default)',
    cssTop: '#15466E',
    cssBottom: '#07111E',
    bgTop: [0.082, 0.275, 0.431],
    bgBottom: [0.027, 0.067, 0.118],
  },
  {
    id: 'obsidian-studio',
    name: 'Studio Charcoal',
    description: 'Neutral slate studio vignette for color-true RGB',
    cssTop: '#2C3340',
    cssBottom: '#12151B',
    bgTop: [0.173, 0.200, 0.251],
    bgBottom: [0.071, 0.082, 0.106],
  },
  {
    id: 'steel-mist',
    name: 'Steel Mist',
    description: 'Balanced mid-gray 3D inspection backdrop',
    cssTop: '#4B5563',
    cssBottom: '#1F2937',
    bgTop: [0.294, 0.333, 0.388],
    bgBottom: [0.122, 0.161, 0.216],
  },
  {
    id: 'nordic-dusk',
    name: 'Nordic Dusk',
    description: 'Atmospheric indigo-slate twilight stage',
    cssTop: '#263452',
    cssBottom: '#0E1422',
    bgTop: [0.149, 0.204, 0.322],
    bgBottom: [0.055, 0.078, 0.133],
  },
  {
    id: 'sky-daylight',
    name: 'Sky Daylight',
    description: 'Natural outdoor sky-to-horizon gradient',
    cssTop: '#4A8FD4',
    cssBottom: '#CBE2F6',
    bgTop: [0.290, 0.561, 0.831],
    bgBottom: [0.796, 0.886, 0.965],
  },
  {
    id: 'pure-black',
    name: 'Pure Black',
    description: 'Maximum laser / LiDAR & scalar contrast',
    cssTop: '#000000',
    cssBottom: '#05070A',
    bgTop: [0.0, 0.0, 0.0],
    bgBottom: [0.02, 0.027, 0.039],
  },
  {
    id: 'studio-light',
    name: 'Drafting Light',
    description: 'Clean bright daylight drafting gradient',
    cssTop: '#CFD9E6',
    cssBottom: '#F5F8FB',
    bgTop: [0.812, 0.851, 0.902],
    bgBottom: [0.961, 0.973, 0.984],
  },
  {
    id: 'pure-white',
    name: 'Pure White',
    description: 'Publication & report screenshots',
    cssTop: '#FFFFFF',
    cssBottom: '#F8FAFC',
    bgTop: [1.0, 1.0, 1.0],
    bgBottom: [0.973, 0.980, 0.988],
  },
  {
    id: 'match-theme',
    name: 'Match UI Theme',
    description: 'Syncs 3D viewport background to the active UI chrome theme',
    cssTop: '#1E222A',
    cssBottom: '#101318',
  },
];

const VIEWPORT_BG_BY_ID: Record<ViewportBgPreset, ViewportBgMeta> = Object.fromEntries(
  VIEWPORT_BG_LIST.map((b) => [b.id, b])
) as Record<ViewportBgPreset, ViewportBgMeta>;

const VALID_THEMES = new Set<string>(THEME_LIST.map((t) => t.id));
const VALID_ACCENTS = new Set<string>([...ACCENT_LIST.map((a) => a.id), 'custom']);
const VALID_DENSITIES = new Set<string>(['comfortable', 'compact']);
const VALID_VP_BGS = new Set<string>(VIEWPORT_BG_LIST.map((b) => b.id));
const VALID_WORKBENCHES = new Set<string>(['inspect', 'process', 'compare', 'gis']);

export interface PersistedUiPrefs {
  theme: ThemeId;
  lastDarkTheme: ThemeId;
  lastLightTheme: ThemeId;
  accent: AccentId;
  /** #rrggbb as picked; kept while a built-in accent is in use. */
  customAccent: string;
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
  /** 8.2: the one-time tip about describing steps in words was shown, or is not needed any more. */
  describeTipSeen: boolean;
  /** 12.2: the tutorial has started once, or this person used the app before there was one. */
  tutorialSeen: boolean;
  loadSampleOnStartup: boolean;
}

export const DEFAULT_UI_PREFS: Readonly<PersistedUiPrefs> = {
  theme: 'graphite',
  lastDarkTheme: 'graphite',
  lastLightTheme: 'studio-light',
  accent: 'sky',
  customAccent: '#a855f7',
  density: 'comfortable',
  viewportBgPreset: 'classic-cad',
  activeWorkbench: 'inspect',
  consoleHeight: 200,
  // The status bar already shows the same readout; the pill is opt-in (Display panel).
  showTelemetryHud: false,
  telemetryPillChosen: false,
  showColorLegend: false,
  showControlsHint: true,
  describeTipSeen: false,
  tutorialSeen: false,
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
  const t = THEME_BY_ID[theme] ?? THEME_BY_ID.graphite;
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
  const t = THEME_BY_ID[theme] ?? THEME_BY_ID.graphite;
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
    const customAccent = isHexColor(parsed.customAccent) ? parsed.customAccent.toLowerCase() : DEFAULT_UI_PREFS.customAccent;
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
      customAccent,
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
      describeTipSeen: parsed.describeTipSeen === true,
      tutorialSeen: parsed.tutorialSeen !== false, // settings from before the tutorial: not new here
      loadSampleOnStartup:
        typeof parsed.loadSampleOnStartup === 'boolean'
          ? parsed.loadSampleOnStartup
          : DEFAULT_UI_PREFS.loadSampleOnStartup,
    };
  } catch {
    return { ...DEFAULT_UI_PREFS };
  }
}

export const LAYOUT_STORAGE_KEY = 'cnori.dockview.layout.v9';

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
    // No settings were ever changed, but a saved layout means the app was used before.
    return { ...DEFAULT_UI_PREFS, tutorialSeen: globalThis.localStorage.getItem(LAYOUT_STORAGE_KEY) !== null };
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
  prefs: Pick<PersistedUiPrefs, 'theme' | 'accent' | 'customAccent' | 'density'>,
  rootEl?: HTMLElement | null
): { color: string; symbolColor: string } {
  const target = rootEl ?? (typeof document !== 'undefined' ? document.documentElement : null);
  if (target) {
    target.dataset.theme = prefs.theme;
    target.dataset.accent = prefs.accent;
    target.dataset.density = prefs.density;
    target.dataset.colorScheme = isLightTheme(prefs.theme) ? 'light' : 'dark';
    for (const name of ACCENT_VARS) target.style.removeProperty(name);
    if (prefs.accent === 'custom') {
      const theme = THEME_BY_ID[prefs.theme] ?? THEME_BY_ID.graphite;
      const vars = accentVars(accentHexIn(customAccentMeta(prefs.customAccent), theme), theme.isLight);
      for (const name of ACCENT_VARS) target.style.setProperty(name, vars[name]);
    }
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
  /** Takes a colour of one's own into use. */
  setCustomAccent: (hex: string) => void;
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
  setDescribeTipSeen: () => void;
  setTutorialSeen: (seen: boolean) => void;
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
    customAccent: s.customAccent,
    density: s.density,
    viewportBgPreset: s.viewportBgPreset,
    activeWorkbench: s.activeWorkbench,
    consoleHeight: s.consoleHeight,
    showTelemetryHud: s.showTelemetryHud,
    telemetryPillChosen: s.telemetryPillChosen,
    showColorLegend: s.showColorLegend,
    showControlsHint: s.showControlsHint,
    describeTipSeen: s.describeTipSeen,
    tutorialSeen: s.tutorialSeen,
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

    setCustomAccent: (hex) => {
      if (!isHexColor(hex)) return;
      set({ accent: 'custom', customAccent: hex.toLowerCase() });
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

    setDescribeTipSeen: () => {
      if (get().describeTipSeen) return;
      set({ describeTipSeen: true });
      persist();
    },

    setTutorialSeen: (tutorialSeen) => {
      set({ tutorialSeen });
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
      // "Reset Appearance": the open tool panel and the console are the user's work, not looks, and
      // someone who has seen the tutorial and the tip does not become new here.
      const { activeWorkbench, consoleHeight, describeTipSeen, tutorialSeen } = get();
      set({ ...DEFAULT_UI_PREFS, activeWorkbench, consoleHeight, describeTipSeen, tutorialSeen, controlsHintDismissed: false });
      applyUiPrefsToDom(get());
      persist();
    },
  };
});
