import './bootstrap';
import { installCspViolationRecorder } from './securityProbe';
import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from './App';
import { installNativeResourceGc } from './stores/nativeResources';
import { installPipeline } from './actions/pipelineActions';
import { loadServerSettings } from './actions/assistantActions';
import {
  applyUiPrefsToDom,
  resolveViewportBackground,
  useUiPrefsStore,
} from './stores/uiPrefsStore';
import { useSceneStore } from './stores/sceneStore';
import './styles/tokens.css';
import './styles/themes.css';
import './styles/primitives.css';
import './styles/workspace.css';
import './styles/pipeline.css';
import './styles/flythrough.css';
import './styles/viewport-hud.css';
import './styles/dockview.css';

// H-23: record CSP violations from the first render on (the smoke test requires none).
installCspViolationRecorder();

// Phase 10.1: apply persisted theme/accent/density synchronously before first React paint.
const initialPrefs = useUiPrefsStore.getState();
const initialOverlay = applyUiPrefsToDom(initialPrefs);
const initialBg = resolveViewportBackground(initialPrefs.viewportBgPreset, initialPrefs.theme);
useSceneStore.getState().updateRenderSettings(initialBg);
void window.cnori.setWindowTheme(initialOverlay.color, initialOverlay.symbolColor).catch(() => {});

// Keep 3D viewport background gradient and native Windows titlebar overlay synced with UI prefs.
useUiPrefsStore.subscribe((state, prev) => {
  if (state.theme !== prev.theme) {
    const overlay = applyUiPrefsToDom(state);
    void window.cnori.setWindowTheme(overlay.color, overlay.symbolColor).catch(() => {});
  }
  if (state.theme !== prev.theme || state.viewportBgPreset !== prev.viewportBgPreset) {
    const bg = resolveViewportBackground(state.viewportBgPreset, state.theme);
    useSceneStore.getState().updateRenderSettings(bg);
  }
});

// H-07: deleted entities (once out of the undo history) and replaced octrees free their native data.
installNativeResourceGc(window.cnori);
// 8.1: results of pipeline steps are kept for the next run through the same collector.
installPipeline();
void loadServerSettings();

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
