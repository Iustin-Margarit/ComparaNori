/**
 * Preload (sandboxed, context-isolated). Exposes only the *shell* API (dialogs, smoke harness,
 * dropped-file resolution, engine lifecycle events) as `window.cnoriShell`, and hands the direct
 * native-engine MessagePort to the renderer main world (ADR-0001), where src/ui/engineClient.ts
 * builds the full `window.cnori` API. Engine data never passes through this preload or main.
 */
import { contextBridge, ipcRenderer, webUtils } from 'electron';
import { IPC_CHANNELS, type SmokeTestReport } from '@shared/ipc';
import {
  ENGINE_IPC,
  ENGINE_PORT_WINDOW_MESSAGE,
  type EngineEvent,
  type EnginePortMessage,
  type ShellApi,
} from '@shared/engineProtocol';

ipcRenderer.on(ENGINE_IPC.PORT, (event, msg: { generation?: number } | null) => {
  // Documented Electron pattern: forward the port into the main world without exposing ipcRenderer.
  const data: EnginePortMessage = { type: ENGINE_PORT_WINDOW_MESSAGE, generation: msg?.generation ?? 0 };
  window.postMessage(data, '*', event.ports);
});

const shell: ShellApi = {
  openFileDialog: () => ipcRenderer.invoke(IPC_CHANNELS.OPEN_FILE_DIALOG),
  saveCnoriDialog: (defaultName: string) => ipcRenderer.invoke(IPC_CHANNELS.SAVE_CNORI_DIALOG, defaultName),
  saveMeshDialog: (defaultName: string) => ipcRenderer.invoke(IPC_CHANNELS.SAVE_MESH_DIALOG, defaultName),
  saveGisDialog: (defaultName: string, kind: 'geotiff' | 'contours' | 'cloud' | 'e57') =>
    ipcRenderer.invoke(IPC_CHANNELS.SAVE_GIS_DIALOG, defaultName, kind),
  saveTextFile: (defaultName: string, extension: string, content: string) =>
    ipcRenderer.invoke(IPC_CHANNELS.SAVE_TEXT_FILE, defaultName, extension, content),
  savePngFile: (defaultName: string, pngBytes: Uint8Array) =>
    ipcRenderer.invoke(IPC_CHANNELS.SAVE_PNG_FILE, defaultName, pngBytes),
  beginFilmExport: (format, defaultName) => ipcRenderer.invoke(IPC_CHANNELS.BEGIN_FILM_EXPORT, format, defaultName),
  writeFilm: (token, at, bytes) => ipcRenderer.invoke(IPC_CHANNELS.WRITE_FILM, token, at, bytes),
  commitFilm: (token) => ipcRenderer.invoke(IPC_CHANNELS.COMMIT_FILM, token),
  abortFilm: (token) => ipcRenderer.invoke(IPC_CHANNELS.ABORT_FILM, token),

  // H-23: File.path was removed in Electron 32. Only real dropped/picked files resolve to a path
  // here (synthetic File objects yield ''), and main grants them read access for the engine.
  getPathsForDroppedFiles: async (files: File[]) => {
    const paths: string[] = [];
    for (const f of files) {
      try {
        const p = webUtils.getPathForFile(f);
        if (p) paths.push(p);
      } catch {
        // not a filesystem-backed File
      }
    }
    if (paths.length === 0) return [];
    return ipcRenderer.invoke(ENGINE_IPC.GRANT_DROPPED, paths);
  },

  onEngineEvent: (cb: (ev: EngineEvent) => void) => {
    const listener = (_e: Electron.IpcRendererEvent, ev: EngineEvent) => cb(ev);
    ipcRenderer.on(ENGINE_IPC.EVENT, listener);
    return () => {
      ipcRenderer.removeListener(ENGINE_IPC.EVENT, listener);
    };
  },

  setWindowTheme: (color: string, symbolColor: string) =>
    ipcRenderer.invoke(IPC_CHANNELS.SET_WINDOW_THEME, color, symbolColor),
  getRecentFiles: () => ipcRenderer.invoke(IPC_CHANNELS.GET_RECENT_FILES),
  openRecentFile: (filePath: string) => ipcRenderer.invoke(IPC_CHANNELS.OPEN_RECENT_FILE, filePath),
  clearRecentFiles: () => ipcRenderer.invoke(IPC_CHANNELS.CLEAR_RECENT_FILES),
  forgetRecentFile: (filePath: string) => ipcRenderer.invoke(IPC_CHANNELS.FORGET_RECENT_FILE, filePath),

  beginProjectSave: (defaultName, assets) =>
    ipcRenderer.invoke(IPC_CHANNELS.BEGIN_PROJECT_SAVE, defaultName, assets),
  commitProjectSave: (token, manifestJson) =>
    ipcRenderer.invoke(IPC_CHANNELS.COMMIT_PROJECT_SAVE, token, manifestJson),
  abortProjectSave: (token) => ipcRenderer.invoke(IPC_CHANNELS.ABORT_PROJECT_SAVE, token),
  openProjectDialog: () => ipcRenderer.invoke(IPC_CHANNELS.OPEN_PROJECT_DIALOG),
  savePipelineFile: (defaultName, content) => ipcRenderer.invoke(IPC_CHANNELS.SAVE_PIPELINE_FILE, defaultName, content),
  openPipelineFile: () => ipcRenderer.invoke(IPC_CHANNELS.OPEN_PIPELINE_FILE),
  extractProject: (projectPath) => ipcRenderer.invoke(IPC_CHANNELS.EXTRACT_PROJECT, projectPath),
  cleanupProjectSession: (token) => ipcRenderer.invoke(IPC_CHANNELS.CLEANUP_PROJECT_SESSION, token),
  chooseBatchExportPaths: (items) => ipcRenderer.invoke(IPC_CHANNELS.CHOOSE_BATCH_EXPORT_PATHS, items),
  setDirtyState: (dirty) => ipcRenderer.invoke(IPC_CHANNELS.SET_DIRTY_STATE, dirty),
  onCloseSaveRequested: (cb) => {
    const listener = () => cb();
    ipcRenderer.on(IPC_CHANNELS.CLOSE_SAVE_REQUESTED, listener);
    return () => {
      ipcRenderer.removeListener(IPC_CHANNELS.CLOSE_SAVE_REQUESTED, listener);
    };
  },
  confirmCloseNow: () => ipcRenderer.invoke(IPC_CHANNELS.CONFIRM_CLOSE_NOW),
  consumeLaunchFiles: () => ipcRenderer.invoke(IPC_CHANNELS.CONSUME_LAUNCH_FILES),
  onLaunchFiles: (cb) => {
    const listener = () => cb();
    ipcRenderer.on(IPC_CHANNELS.LAUNCH_FILES, listener);
    return () => {
      ipcRenderer.removeListener(IPC_CHANNELS.LAUNCH_FILES, listener);
    };
  },
  setTaskProgress: (progress, attention) => ipcRenderer.invoke(IPC_CHANNELS.SET_TASK_PROGRESS, progress, attention),
  showInFolder: (filePath) => ipcRenderer.invoke(IPC_CHANNELS.SHOW_IN_FOLDER, filePath),
  getAssistantSettings: () => ipcRenderer.invoke(IPC_CHANNELS.GET_ASSISTANT_SETTINGS),
  setAssistantSettings: (change) => ipcRenderer.invoke(IPC_CHANNELS.SET_ASSISTANT_SETTINGS, change),
  askAssistant: (messages) => ipcRenderer.invoke(IPC_CHANNELS.ASK_ASSISTANT, messages),
  cancelAssistant: () => ipcRenderer.invoke(IPC_CHANNELS.CANCEL_ASSISTANT),

  isSmokeTest: () => ipcRenderer.invoke(IPC_CHANNELS.IS_SMOKE_TEST),
  reportSmokeResult: (report: SmokeTestReport) => ipcRenderer.invoke(IPC_CHANNELS.REPORT_SMOKE_RESULT, report),
};

contextBridge.exposeInMainWorld('cnoriShell', shell);
