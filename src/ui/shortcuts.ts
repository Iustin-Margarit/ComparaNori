import { useSceneStore } from '@ui/stores/sceneStore';
import { deleteWithFeedback, redoWithFeedback, undoWithFeedback } from '@ui/feedback';
import { useToolStore } from '@ui/stores/toolStore';
import { endTutorial, hideTip, useTutorialStore } from '@ui/stores/tutorialStore';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import { cancelDrag } from '@ui/viewportDrag';
import {
  fitCameraToSelectionOrAll,
  openFilesAction,
  saveSelectedAction,
  setCameraStandardView,
  toggleCameraProjection,
} from '@ui/actions/workspaceActions';
import { stopPreviewAction } from '@ui/actions/flythroughActions';
import { useFlythroughStore } from '@ui/stores/flythroughStore';
import { newSceneAction, saveProjectAction } from '@ui/actions/projectActions';

export const ZEN_SHORTCUT_LABEL = 'F11';

const STANDARD_VIEW_KEYS = {
  '1': 'iso',
  '2': 'top',
  '3': 'front',
  '4': 'right',
  '5': 'left',
  '6': 'back',
} as const;

export interface KeyEventLike {
  key: string;
  ctrlKey: boolean;
  metaKey: boolean;
  shiftKey: boolean;
  altKey: boolean;
  target: EventTarget | null;
  defaultPrevented?: boolean;
  preventDefault(): void;
}

/**
 * Single owner for global application & camera shortcuts (10.8 review #1 & #3).
 * ViewportEngine handles only continuous WASD/QE fly keys; Tab is never intercepted so keyboard
 * focus traversal works everywhere.
 */
export function handleAppKeyDown(e: KeyEventLike): boolean {
  const ctrl = e.ctrlKey || e.metaKey;
  const key = e.key.toLowerCase();

  if (ctrl && key === 'k') {
    e.preventDefault();
    const s = useSceneStore.getState();
    s.setCommandPaletteOpen(!s.commandPaletteOpen);
    return true;
  }

  if (ctrl && key === 't') {
    e.preventDefault();
    const s = useSceneStore.getState();
    s.setTransformModalOpen(!s.transformModalOpen);
    return true;
  }

  if (e.key === 'F1' && !ctrl && !e.altKey) {
    e.preventDefault();
    const ui = useUiPrefsStore.getState();
    ui.setHelpOpen(!ui.helpOpen);
    return true;
  }

  if (ctrl && key === ',') {
    e.preventDefault();
    const ui = useUiPrefsStore.getState();
    ui.setSettingsOpen(!ui.settingsOpen);
    return true;
  }

  const targetEl = e.target as { tagName?: string; isContentEditable?: boolean } | null;
  const tag = targetEl?.tagName?.toUpperCase();
  const inEditable =
    tag === 'INPUT' ||
    tag === 'TEXTAREA' ||
    tag === 'SELECT' ||
    Boolean(targetEl?.isContentEditable);
  if (inEditable) return false;

  const modalOpen =
    useSceneStore.getState().commandPaletteOpen ||
    useSceneStore.getState().transformModalOpen ||
    useUiPrefsStore.getState().settingsOpen ||
    useUiPrefsStore.getState().helpOpen;

  // 10.8 review #3: Zen Mode uses F11 or Ctrl+Shift+F (never steals Tab focus navigation).
  if (((e.key === 'F11' && !ctrl && !e.altKey) || (ctrl && e.shiftKey && key === 'f')) && !modalOpen) {
    e.preventDefault();
    useUiPrefsStore.getState().toggleZenMode();
    return true;
  }

  if (ctrl && key === 'z' && !e.shiftKey) {
    e.preventDefault();
    if (!cancelDrag()) undoWithFeedback(); // the newest change is the one still under the mouse
    return true;
  }
  if ((ctrl && key === 'y') || (ctrl && key === 'z' && e.shiftKey)) {
    e.preventDefault();
    redoWithFeedback();
    return true;
  }
  if (ctrl && key === 'n' && !e.shiftKey && !modalOpen) {
    e.preventDefault();
    newSceneAction();
    return true;
  }
  if (ctrl && key === 'o') {
    e.preventDefault();
    void openFilesAction();
    return true;
  }
  // Ctrl+Shift+S saves the whole workspace as a single .cnoriproj file.
  if (ctrl && key === 's' && e.shiftKey && !modalOpen) {
    e.preventDefault();
    void saveProjectAction();
    return true;
  }
  // 11.0a: Ctrl+S saves/exports the selection in standard industry formats (LAS/LAZ, E57, PLY, XYZ, PCD / OBJ, STL, GLB).
  if (ctrl && key === 's' && !e.shiftKey && !modalOpen) {
    e.preventDefault();
    void saveSelectedAction();
    return true;
  }
  if (e.key === 'Escape') {
    if (e.defaultPrevented) return false; // it just closed a menu or a popover
    const ui = useUiPrefsStore.getState();
    if (ui.helpOpen) {
      e.preventDefault();
      ui.setHelpOpen(false);
      return true;
    }
    if (ui.settingsOpen) {
      e.preventDefault();
      ui.setSettingsOpen(false);
      return true;
    }
    if (useFlythroughStore.getState().playing) {
      e.preventDefault();
      stopPreviewAction();
      return true;
    }
    if (cancelDrag()) {
      e.preventDefault();
      return true;
    }
    const ts = useToolStore.getState();
    if (ts.segPolyNdc.length > 0 || ts.brushStrokes.length > 0) {
      e.preventDefault();
      ts.clearSegSelection();
      return true;
    }
    if (ts.activeTool !== 'navigate') {
      e.preventDefault();
      ts.setActiveTool('navigate');
      return true;
    }
    // Last: everything else that Esc can close comes first.
    const guide = useTutorialStore.getState();
    if (!modalOpen && (guide.step !== null || guide.tip)) {
      e.preventDefault();
      if (guide.step !== null) endTutorial();
      else hideTip();
      return true;
    }
    return false;
  }

  if (modalOpen) return false;

  if (!ctrl && !e.altKey && !e.shiftKey && key === 'f') {
    e.preventDefault();
    fitCameraToSelectionOrAll();
    return true;
  }
  if (!ctrl && !e.altKey && !e.shiftKey && key === 'p') {
    e.preventDefault();
    toggleCameraProjection();
    return true;
  }
  if (!ctrl && !e.altKey && !e.shiftKey && key === 'h') {
    const s = useSceneStore.getState();
    if (s.selectedIds.length > 0) {
      e.preventDefault();
      for (const id of s.selectedIds) s.toggleVisibility(id);
      return true;
    }
    return false;
  }
  if (e.key === 'F2' && !ctrl && !e.altKey) {
    e.preventDefault();
    if (typeof window !== 'undefined') {
      window.dispatchEvent(new CustomEvent('cnori:rename-selected'));
    }
    return true;
  }
  if (!ctrl && !e.altKey && !e.shiftKey && key in STANDARD_VIEW_KEYS) {
    e.preventDefault();
    setCameraStandardView(STANDARD_VIEW_KEYS[key as keyof typeof STANDARD_VIEW_KEYS]);
    return true;
  }
  if (!ctrl && useToolStore.getState().activeTool === 'gizmo') {
    if (key === 'g') {
      useToolStore.getState().setGizmoMode('translate');
      return true;
    }
    if (key === 'r') {
      useToolStore.getState().setGizmoMode('rotate');
      return true;
    }
    if (key === 's') {
      useToolStore.getState().setGizmoMode('scale');
      return true;
    }
  }
  if (e.key === 'Delete') {
    const s = useSceneStore.getState();
    if (s.selectedIds.length > 0) {
      e.preventDefault();
      deleteWithFeedback(s.selectedIds);
      return true;
    }
  }
  return false;
}
