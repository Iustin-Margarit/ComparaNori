import type { DockviewApi } from 'dockview';
import { create } from 'zustand';
import {
  useUiPrefsStore,
  type CompareSubTab,
  type GisSubTab,
  type ProcessSubTab,
  type WorkbenchId,
} from '@ui/stores/uiPrefsStore';
import { useToolStore, type ToolsTab } from '@ui/stores/toolStore';

export const WORKBENCH_TITLES: Record<WorkbenchId, string> = {
  inspect: 'Properties',
  process: 'Process & DNA',
  compare: 'Align & Compare',
  gis: 'GIS & Mesh',
};

export const PANEL_TITLES: Record<string, string> = {
  viewport: '3D Viewport',
  sceneTree: 'DB Tree',
  workbench: 'Operator',
  inspector: 'Properties',
  processing: 'Process & DNA',
  registrationCompare: 'Align & Compare',
  geoRecon: 'GIS & Mesh',
  tools: 'Tools',
  scalarHistogram: 'Histogram',
  pipeline: 'Pipeline',
  video: 'Video',
  console: 'Console & Jobs',
};

export const DEFAULT_LEFT_SIDEBAR_WIDTH = 272;
export const MIN_LEFT_SIDEBAR_WIDTH = 200;
export const MAX_LEFT_SIDEBAR_WIDTH = 480;
/** 10.12 P2-6: the DB Tree and Properties never collapse below a usable height. */
/** Right Operator Dock (Histogram / Tools / workbench) default and kept-on-resize range. */
export const DEFAULT_RIGHT_DOCK_WIDTH = 316;
/** BL-098: with room to spare, wide enough for the titles of all five panels. */
const WIDE_RIGHT_DOCK_WIDTH = 392;
const MIN_RIGHT_DOCK_WIDTH = 240;
const MAX_RIGHT_DOCK_WIDTH = 720;
const RIGHT_DOCK_PANEL_IDS = ['workbench', 'tools', 'scalarHistogram', 'pipeline', 'video'] as const;

export const MIN_DB_TREE_HEIGHT = 120;
export const MIN_PROPERTIES_HEIGHT = 160;

export interface DockGroupApiLike {
  width?: number;
  setSize?: (size: { width?: number; height?: number }) => void;
  setConstraints?: (c: {
    minimumWidth?: number;
    maximumWidth?: number;
    minimumHeight?: number;
    maximumHeight?: number;
  }) => void;
}

export interface DockPanelLike {
  api: { setActive(): void; setTitle(title: string): void; isVisible?: boolean };
  group?: { api?: DockGroupApiLike };
}

/** Minimal Dockview surface required by `dockApi` (keeps unit tests lightweight). */
export interface DockApiLike {
  getPanel(id: string): DockPanelLike | undefined;
  addPanel(options: {
    id: string;
    component: string;
    title?: string;
    position?: { referencePanel: unknown; direction: 'within' | 'right' | 'left' | 'above' | 'below' };
    initialWidth?: number;
  }): DockPanelLike;
}

let activeDockApi: DockApiLike | null = null;
let pinnedLeftWidth = DEFAULT_LEFT_SIDEBAR_WIDTH;
let suppressingWidthSync = false;
let pinnedRightWidth =
  typeof window !== 'undefined' && window.innerWidth >= 1600 ? WIDE_RIGHT_DOCK_WIDTH : DEFAULT_RIGHT_DOCK_WIDTH;

function rightDockGroupApi(api: DockApiLike | null): DockGroupApiLike | undefined {
  if (!api) return undefined;
  for (const id of RIGHT_DOCK_PANEL_IDS) {
    const g = api.getPanel(id)?.group?.api;
    if (g) return g;
  }
  return undefined;
}

function readRightWidth(api: DockApiLike | null): number | null {
  const w = rightDockGroupApi(api)?.width;
  return typeof w === 'number' && Number.isFinite(w) && w > 0 ? w : null;
}

function clampLeftWidth(w: number): number {
  if (!Number.isFinite(w) || w <= 0) return DEFAULT_LEFT_SIDEBAR_WIDTH;
  return Math.max(MIN_LEFT_SIDEBAR_WIDTH, Math.min(MAX_LEFT_SIDEBAR_WIDTH, Math.round(w)));
}

function readLeftWidth(api: DockApiLike | null): number | null {
  if (!api) return null;
  const leftPanel = api.getPanel('sceneTree') ?? api.getPanel('inspector');
  const w = leftPanel?.group?.api?.width;
  return typeof w === 'number' && Number.isFinite(w) && w > 0 ? w : null;
}

function applyLeftWidth(api: DockApiLike | null, width: number): void {
  if (!api) return;
  const clamped = clampLeftWidth(width);
  const leftPanel = api.getPanel('sceneTree') ?? api.getPanel('inspector');
  leftPanel?.group?.api?.setSize?.({ width: clamped });
}

export function setPinnedLeftSidebarWidth(width: number): void {
  pinnedLeftWidth = clampLeftWidth(width);
}

export function getPinnedLeftSidebarWidth(): number {
  return pinnedLeftWidth;
}

/**
 * Syncs `pinnedLeftWidth` from manual user splitter drags, ignoring transient Dockview
 * redistributions while a right-side panel is being added or removed.
 */
export function syncPinnedLeftWidthFromLayout(api: DockApiLike | null): void {
  if (suppressingWidthSync) return;
  const live = readLeftWidth(api);
  const right = readRightWidth(api);
  if (right !== null && right >= MIN_RIGHT_DOCK_WIDTH && right <= MAX_RIGHT_DOCK_WIDTH) {
    pinnedRightWidth = Math.round(right);
  }
  // Unchanged from the width we applied (pin, or the narrow-window cap): keep the pin.
  if (live !== null && lastContainerWidth !== null && Math.abs(live - leftWidthForContainer(lastContainerWidth)) < 0.5) {
    return;
  }
  if (live !== null && live >= MIN_LEFT_SIDEBAR_WIDTH && live <= MAX_LEFT_SIDEBAR_WIDTH) {
    pinnedLeftWidth = Math.round(live);
  }
}

/**
 * Restores the left `DB Tree` / `Properties` column width whenever a right-side panel
 * (e.g. Scalar Histogram, Tools, Process/Compare/GIS Operator) is closed, so Dockview
 * returns 100% of the freed width to the 3D Viewport instead of expanding the left sidebar.
 */
export function handleDockPanelRemoved(api: DockApiLike | null, removedPanelId: string): void {
  if (!api) return;
  if (removedPanelId === 'sceneTree' || removedPanelId === 'inspector') return;
  const targetWidth = lastContainerWidth !== null ? leftWidthForContainer(lastContainerWidth) : pinnedLeftWidth;
  suppressingWidthSync = true;
  applyLeftWidth(api, targetWidth);
  queueMicrotask(() => {
    applyLeftWidth(api, targetWidth);
    if (typeof requestAnimationFrame === 'function') {
      requestAnimationFrame(() => {
        applyLeftWidth(api, targetWidth);
        suppressingWidthSync = false;
      });
    } else {
      suppressingWidthSync = false;
    }
  });
}

/**
 * 10.12 P2-4 / P2-6: real Dockview constraints on the left column, so the splitter itself cannot
 * leave 200..480 px (before, it accepted 141..901 px and the next dock open snapped it back) and
 * the DB Tree / Properties keep a minimum height when the Console drawer takes vertical space.
 * Call after every layout build or restore (constraints are not part of Dockview's JSON).
 */
export function applyLeftColumnConstraints(api: DockApiLike | null): void {
  if (!api) return;
  api.getPanel('sceneTree')?.group?.api?.setConstraints?.({
    minimumWidth: MIN_LEFT_SIDEBAR_WIDTH,
    maximumWidth: MAX_LEFT_SIDEBAR_WIDTH,
    minimumHeight: MIN_DB_TREE_HEIGHT,
  });
  api.getPanel('inspector')?.group?.api?.setConstraints?.({
    minimumWidth: MIN_LEFT_SIDEBAR_WIDTH,
    maximumWidth: MAX_LEFT_SIDEBAR_WIDTH,
    minimumHeight: MIN_PROPERTIES_HEIGHT,
  });
}

let lastContainerWidth: number | null = null;

/**
 * 10.12 P2-4: Dockview lays out proportionally, so a window resize scaled the left column
 * (272 px -> 183 px at 1024, 344 px at 1920). When the dock container's width changes, give the
 * left column its pinned width back so the 3D viewport absorbs the whole change.
 * Returns true when it re-applied the width (a resize), false for an ordinary layout change.
 */
export function handleDockContainerLayout(api: DockApiLike | null, containerWidth: number): boolean {
  if (!api || !Number.isFinite(containerWidth) || containerWidth <= 0) return false;
  const prev = lastContainerWidth;
  lastContainerWidth = containerWidth;
  if (prev === null || Math.abs(prev - containerWidth) < 0.5) return false;
  const targetWidth = leftWidthForContainer(containerWidth);
  // The right Operator Dock keeps its width too (capped at 35% of the container).
  const rightTarget = Math.min(pinnedRightWidth, Math.max(MIN_RIGHT_DOCK_WIDTH, Math.round(containerWidth * 0.35)));
  const apply = () => {
    applyLeftWidth(api, targetWidth);
    const rightApi = rightDockGroupApi(api);
    if (rightApi && Math.abs((rightApi.width ?? rightTarget) - rightTarget) >= 0.5) {
      rightApi.setSize?.({ width: rightTarget });
    }
  };
  suppressingWidthSync = true;
  apply();
  queueMicrotask(() => {
    apply();
    suppressingWidthSync = false;
  });
  return true;
}

/**
 * The width the left column gets in a dock container this wide: the pinned width, but never more
 * than 40% of the container, so a wide pin from a big monitor still leaves a usable 3D viewport at
 * 1024 px. The pin itself is kept, so widening the window gives the column its width back.
 */
export function leftWidthForContainer(containerWidth: number): number {
  const cap = Math.max(MIN_LEFT_SIDEBAR_WIDTH, Math.round(containerWidth * 0.4));
  return Math.min(pinnedLeftWidth, cap);
}

/**
 * 10.12 P3: which right-dock panels show their content right now (their tab is the active one in
 * its group). The toolbar highlights an operator only while its panel is really on screen; before,
 * it followed the stored workbench, so a hidden Process tab kept "Filter" lit next to Histogram.
 */
export const useDockVisibilityStore = create<{ visible: Record<string, boolean> }>(() => ({ visible: {} }));

const TRACKED_VISIBILITY_IDS = RIGHT_DOCK_PANEL_IDS;

export function refreshDockVisibility(api: DockApiLike | null): void {
  const next: Record<string, boolean> = {};
  for (const id of TRACKED_VISIBILITY_IDS) {
    const panel = api?.getPanel(id);
    next[id] = !!panel && panel.api.isVisible !== false;
  }
  const prev = useDockVisibilityStore.getState().visible;
  if (TRACKED_VISIBILITY_IDS.some((id) => prev[id] !== next[id])) {
    useDockVisibilityStore.setState({ visible: next });
  }
}

export function registerDockApi(api: DockviewApi | DockApiLike | null): void {
  activeDockApi = api;
  lastContainerWidth = null;
  if (!api) {
    pinnedLeftWidth = DEFAULT_LEFT_SIDEBAR_WIDTH;
    suppressingWidthSync = false;
  }
}

export function getRegisteredDockApi(): DockApiLike | null {
  return activeDockApi;
}

function activateRightDockPanel(api: DockApiLike | null, panelId: string): void {
  if (!api) return;
  const existing = api.getPanel(panelId);
  if (existing) {
    existing.api.setActive();
    return;
  }
  syncPinnedLeftWidthFromLayout(api);
  const targetLeft = lastContainerWidth !== null ? leftWidthForContainer(lastContainerWidth) : pinnedLeftWidth;

  // Never group right-side operator panels into bottom-left Properties ('inspector').
  const sibling = RIGHT_DOCK_PANEL_IDS.map((id) => api.getPanel(id)).find(Boolean);
  const viewport = api.getPanel('viewport');
  suppressingWidthSync = true;
  try {
    const added = api.addPanel({
      id: panelId,
      component: panelId,
      title: PANEL_TITLES[panelId] ?? panelId,
      position: sibling
        ? { referencePanel: sibling, direction: 'within' }
        : viewport
          ? { referencePanel: viewport, direction: 'right' }
          : undefined,
      initialWidth: sibling ? undefined : pinnedRightWidth,
    });
    added.api.setActive();
    applyLeftWidth(api, targetLeft);
  } finally {
    queueMicrotask(() => {
      applyLeftWidth(api, targetLeft);
      suppressingWidthSync = false;
    });
  }
}

/**
 * Focuses (or opens) an auxiliary right-side Dockview panel (e.g. `'tools'`, `'scalarHistogram'`).
 * Exits Zen Mode if active so the panel is immediately visible.
 */
export function focusDockPanel(panelId: string): void {
  const prefs = useUiPrefsStore.getState();
  if (prefs.zenMode) {
    prefs.setZenMode(false);
  }
  activateRightDockPanel(activeDockApi, panelId);
}

/** Opens the Tools panel on the tab the caller is about, not on the one used last. */
export function openToolsTab(tab: ToolsTab): void {
  useToolStore.getState().setToolsTab(tab);
  focusDockPanel('tools');
}

/**
 * Single authoritative workbench switcher (10.5 review #11): updates store state, exits Zen Mode,
 * ensures the right-side `'workbench'` Dockview panel is active, and syncs its tab title.
 */
export function selectWorkbench(wb: WorkbenchId): void {
  const prefs = useUiPrefsStore.getState();
  prefs.setActiveWorkbench(wb);
  if (prefs.zenMode) {
    prefs.setZenMode(false);
  }
  activateRightDockPanel(activeDockApi, 'workbench');
  activeDockApi?.getPanel('workbench')?.api.setTitle(WORKBENCH_TITLES[wb]);
}

/** Opens the right-side Operator Dock directly to a specific algorithm module and sub-tab. */
export function openProcessOperator(tab: ProcessSubTab): void {
  useUiPrefsStore.getState().setProcessTab(tab);
  selectWorkbench('process');
}

export function openCompareOperator(tab: CompareSubTab): void {
  useUiPrefsStore.getState().setCompareTab(tab);
  selectWorkbench('compare');
}

export function openGisOperator(tab: GisSubTab): void {
  useUiPrefsStore.getState().setGisTab(tab);
  selectWorkbench('gis');
}
