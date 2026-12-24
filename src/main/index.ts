import { app, BrowserWindow, dialog, ipcMain, net, powerSaveBlocker, safeStorage, screen, session, shell, type IpcMainInvokeEvent } from 'electron';
import { APP_NAME, CACHE_EXT, PROJECT_EXT, PROJECT_OPEN_DIR, PROJECT_SAVE_DIR, cloudExportFiltersFor } from '@shared/appIdentity';
import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import { existsSync, mkdirSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import {
  IPC_CHANNELS,
  type BatchExportItemSpec,
  type ProjectAssetSpec,
  type SmokeTestReport,
} from '@shared/ipc';
import { ENGINE_IPC } from '@shared/engineProtocol';
import {
  extractLaunchFileArgs,
  IpcArgumentError,
  isAppUrl,
  isGrantableDropPath,
  isPermissionAllowed,
  isTrustedIpcSender,
  LOADABLE_EXTENSIONS,
  requireBytes,
  requireExtension,
  requireGisKind,
  requireHexColor,
  requireString,
  sanitizeDefaultFileName,
  taskProgressValue,
  type AppRoot,
} from '@shared/security';
import { MAX_PIPE_BYTES, PIPE_EXT } from '@shared/pipeline/recipe';
import { MAX_FILM_WRITE_BYTES } from '@shared/film';
import { EngineHost } from './engineHost';
import { prepareCacheDir } from './cnoriCache';
import { CloseGuard } from './closeGuard';
import { projectDirPrefix, removeStaleProjectDirs } from './leftovers';
import { planBatchExportNames } from './batchExport';
import { MAX_PROJECT_ASSETS, assetsInManifest, extractProjectArchive, writeProjectArchive } from './projectArchive';
import { parseSmokeArgs } from './smokeArgs';
import {
  DEFAULT_WINDOW_STATE,
  loadWindowState,
  MIN_WINDOW_HEIGHT,
  MIN_WINDOW_WIDTH,
  saveWindowState,
  type WindowState,
} from './windowState';
import { gpuPreferenceSwitch } from './gpuPreference';
import { createOpenRecentFileHandler, RecentFilesStore } from './recentFiles';
import { writeFileSafely } from './safeWrite';
import { AssistantService } from './assistant';
import { FilmExportService } from './filmExport';

// ADR-0001: the main process never loads cnori_native.node. All native work runs in the
// utilityProcess supervised by EngineHost; renderers talk to it over a direct MessagePort.
// Main keeps control-plane duties: dialogs (which grant file access), writing renderer-produced
// bytes, the smoke-test harness, and engine supervision.

const isSmokeTest = process.argv.includes('--smoke-test');
/** 9.3b: when this process started (epoch ms), for the cold-start SLA (`startupMs`). */
const mainStartEpochMs = Date.now() - process.uptime() * 1000;
/**
 * BL-042: `--gpu-bench=10000000,50000000` runs the GPU frame bench inside the smoke harness.
 * 9.2: `--stress-file=<absolute path>` (smoke test only) opens that file through the normal open
 * action and benches it; main grants it as a dialog pick would. `--ram-budget-mb=N` sets the
 * engine's RAM budget first (old-PC profile).
 */
const { gpuBenchSizes, stressFile, stressRamBudgetMb, benchPointBudget, benchRasterMode, benchBackend } =
  parseSmokeArgs(process.argv);

// H-21: no unsafe-WebGPU switch. WebGPU is on by default in Electron 35 on supported drivers;
// where Chromium blocklists the driver, the viewport falls back to WebGL 2.
// BL-088: on a hybrid laptop, ask for the discrete GPU (see gpuPreference.ts).
const gpuSwitch = gpuPreferenceSwitch(process.argv);
if (gpuSwitch) app.commandLine.appendSwitch(gpuSwitch);

let mainWindow: BrowserWindow | null = null;
let smokeTimeout: NodeJS.Timeout | null = null;

const devServerUrl = process.env.CNORI_DEV_SERVER_URL;
const rendererIndexPath = path.join(__dirname, '..', 'renderer', 'index.html');
/** H-23: the only page that may run in our windows, send IPC or get permissions. */
const appRoot: AppRoot = devServerUrl
  ? { kind: 'dev', origin: new URL(devServerUrl).origin }
  : { kind: 'file', indexUrl: pathToFileURL(rendererIndexPath).href, caseInsensitive: process.platform === 'win32' };

/**
 * H-23: every IPC handler goes through here. The sender must be the app page in a top-level frame
 * (Electron security checklist: validate the sender of all IPC messages); argument validation is
 * the handler's job (`requireString`, `sanitizeDefaultFileName`, ...).
 */
function handle(channel: string, fn: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown): void {
  ipcMain.handle(channel, (event, ...args) => {
    if (!isTrustedIpcSender(event.senderFrame, appRoot)) {
      console.warn(`[ComparaNori] Rejected IPC '${channel}' from untrusted frame ${event.senderFrame?.url ?? '(gone)'}`);
      throw new Error(`[ipc] '${channel}' rejected: untrusted sender`);
    }
    return fn(event, ...args);
  });
}

/**
 * H-23: window hardening for every WebContents the app ever creates. Navigating away from the app
 * page, opening windows and attaching <webview>s are refused; the app has no external links.
 */
app.on('web-contents-created', (_event, contents) => {
  contents.setWindowOpenHandler(({ url }) => {
    console.warn(`[ComparaNori] Blocked window.open(${url})`);
    return { action: 'deny' };
  });
  const blockForeign = (e: Electron.Event, url: string): void => {
    if (isAppUrl(url, appRoot)) return;
    e.preventDefault();
    console.warn(`[ComparaNori] Blocked navigation to ${url}`);
  };
  contents.on('will-navigate', blockForeign);
  contents.on('will-redirect', blockForeign);
  // H-23 review: subframe navigations do not fire 'will-navigate'. CSP frame-src 'none' blocks
  // frames today; this keeps a frame from leaving the app even if that ever changes.
  contents.on('will-frame-navigate', (details) => {
    if (details.isMainFrame || isAppUrl(details.url, appRoot)) return;
    details.preventDefault();
    console.warn(`[ComparaNori] Blocked frame navigation to ${details.url}`);
  });
  contents.on('will-attach-webview', (e) => e.preventDefault());
});

/** app.exit() skips 'before-quit', so stop the engine explicitly (an expected exit, not a crash). */
function exitApp(code: number): void {
  engine.stop();
  app.exit(code);
}

/** H-27b3: streaming-ingest output; only the engine writes here, under names it makes up itself. */
const cacheDir = path.join(app.getPath('userData'), 'cnori-cache');
/** Phase 10.3: H-23-safe recent files allowlist persisted in userData. */
const recentFiles = new RecentFilesStore(path.join(app.getPath('userData'), 'recent-files.json'));

/** Paths authorized by user action (dialog, drop, recent, OS launch) for `.cnoriproj` extraction. */
const grantedProjectReadPaths = new Set<string>();
/**
 * 11.8: files the user chose to write this session. "Show in Folder" reveals only these, so the page
 * cannot use it to probe or open other places.
 */
const writtenPaths = new Set<string>();
function recordWritten(filePath: string): string {
  writtenPaths.add(path.resolve(filePath));
  return filePath;
}
/** Phase 8.7: flythroughs being written. */
const films = new FilmExportService();
let filmAwakeId: number | null = null;
/** A video can take a while: Windows must not go to sleep in the middle of it. */
function keepAwakeForFilms(): void {
  if (films.active > 0 && filmAwakeId === null) filmAwakeId = powerSaveBlocker.start('prevent-app-suspension');
  if (films.active === 0 && filmAwakeId !== null) {
    powerSaveBlocker.stop(filmAwakeId);
    filmAwakeId = null;
  }
}
function dropUnfinishedFilms(): void {
  films.abortAllNow();
  keepAwakeForFilms();
}

interface ProjectSaveSession {
  projectPath: string;
  stageDir: string;
  entries: Array<{ id: string; archiveName: string; filePath: string }>;
}
const projectSaveSessions = new Map<string, ProjectSaveSession>();
const projectOpenSessions = new Map<string, string>();

/** 12.1b: project files being packed (their session is no longer in `projectSaveSessions`). */
const projectPacks = new Set<Promise<unknown>>();
const closing = new AbortController();

let workspaceDirty = false;
/** How long the app waits, once told to close, for writers to stop and clean up. */
const STOP_SAVING_LIMIT_MS = 5000;

const closeGuard = new CloseGuard({
  isSaving: () => engine.isWriting || projectSaveSessions.size > 0 || projectPacks.size > 0 || films.active > 0,
  hasUnsavedChanges: () => workspaceDirty,
  askSaving: async () => {
    const video = films.active > 0;
    const { response } = await dialog.showMessageBox(mainWindow ?? undefined!, {
      type: 'warning',
      buttons: ['Keep Open', 'Close Anyway'],
      defaultId: 0,
      cancelId: 0,
      noLink: true,
      title: video ? 'A Video Is Still Being Saved' : 'A File Is Still Being Saved',
      message: `A ${video ? 'video' : 'file'} is still being saved. Close anyway?`,
      detail: `If you close now, the new ${video ? 'video' : 'file'} is lost. An older file it was going to replace stays as it is.`,
    });
    return response === 1;
  },
  askUnsaved: async () => {
    const { response } = await dialog.showMessageBox(mainWindow ?? undefined!, {
      type: 'warning',
      buttons: ['Save Project…', "Don't Save", 'Cancel'],
      defaultId: 0,
      cancelId: 2,
      noLink: true,
      title: 'Unsaved Changes',
      message: 'You have unsaved changes in your workspace.',
      detail:
        'Save your whole workspace as a ComparaNori Project (.cnoriproj) before closing, or discard changes?',
    });
    return response === 0 ? 'save' : response === 1 ? 'discard' : 'cancel';
  },
  stopSaving: async () => {
    closing.abort(new Error('ComparaNori is closing'));
    let timer: ReturnType<typeof setTimeout> | undefined;
    await Promise.all([
      engine.stopWriting(STOP_SAVING_LIMIT_MS),
      Promise.race([
        Promise.allSettled([...projectPacks]),
        new Promise((resolve) => (timer = setTimeout(resolve, STOP_SAVING_LIMIT_MS))),
      ]),
    ]);
    clearTimeout(timer);
  },
  requestProjectSave: () => mainWindow?.webContents.send(IPC_CHANNELS.CLOSE_SAVE_REQUESTED),
  close: () => {
    if (mainWindow && !mainWindow.isDestroyed()) mainWindow.close();
  },
});
const pendingLaunchFiles: string[] = [];
/** Done once the files on the command line are in `pendingLaunchFiles`. */
let launchFilesReady: Promise<void> = Promise.resolve();

function recordProjectReadGrants(paths: readonly string[]): void {
  const suffix = `.${PROJECT_EXT}`;
  for (const p of paths) {
    if (p.toLowerCase().endsWith(suffix)) {
      grantedProjectReadPaths.add(path.resolve(p));
    }
  }
}

async function resolveAndGrantLaunchFiles(argv: readonly string[]): Promise<string[]> {
  const candidates = extractLaunchFileArgs(argv, app.isPackaged);
  const existing: string[] = [];
  for (const c of candidates) {
    const abs = path.resolve(c);
    try {
      if ((await fs.stat(abs)).isFile()) existing.push(abs);
    } catch {
      // missing or unreadable launch argument
    }
  }
  if (existing.length > 0) {
    await engine.grant(existing, 'read');
    recordProjectReadGrants(existing);
    if (!isSmokeTest) void recentFiles.record(existing);
  }
  return existing;
}

/**
 * Queues files for the page and tells it to fetch them. The files never travel with the event: one
 * sent after the page loaded but before React subscribed was lost, and the double-clicked file
 * never opened. The page also fetches once when it subscribes, so each file is taken exactly once.
 */
function queueLaunchFiles(files: string[]): void {
  if (files.length === 0) return;
  pendingLaunchFiles.push(...files);
  if (mainWindow && !mainWindow.isDestroyed()) mainWindow.webContents.send(IPC_CHANNELS.LAUNCH_FILES);
}

/** While quitting there is no time for promises: a project's working folder can hold hundreds of MB. */
function cleanupAllProjectSessions(): void {
  for (const dir of [...[...projectSaveSessions.values()].map((s) => s.stageDir), ...projectOpenSessions.values()]) {
    try {
      rmSync(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 30 });
    } catch (err) {
      console.warn(`[ComparaNori] Could not remove ${dir}; the next start will:`, err);
    }
  }
  projectSaveSessions.clear();
  projectOpenSessions.clear();
}

// Single-instance lock so Windows "Open With" / double-clicking files opens in the existing window.
const hasSingleInstanceLock = isSmokeTest ? true : app.requestSingleInstanceLock();
if (!hasSingleInstanceLock) {
  app.quit();
} else if (!isSmokeTest) {
  app.on('second-instance', (_event, commandLine) => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
    void resolveAndGrantLaunchFiles(commandLine).then(queueLaunchFiles);
  });
}

const engine = new EngineHost(path.join(__dirname, '..', 'native-host', 'index.js'), (error) => {
  console.error(`[ComparaNori] Fatal native engine error: ${error}`);
  if (isSmokeTest) {
    console.error(`[SMOKE_RESULT] ${JSON.stringify({ ok: false, error })}`);
    exitApp(1);
    return;
  }
  dialog.showErrorBox('ComparaNori — native engine failed to start', error);
  exitApp(1);
}, { CNORI_CACHE_DIR: cacheDir });

function registerIpcHandlers(): void {
  handle(IPC_CHANNELS.OPEN_FILE_DIALOG, async () => {
    const res = await dialog.showOpenDialog(mainWindow ?? undefined!, {
      title: `Open Point Cloud, Mesh, Vector, or ${APP_NAME} Project`,
      properties: ['openFile', 'multiSelections'],
      filters: [
        {
          name: 'All Supported 3D Files & Projects',
          extensions: [...LOADABLE_EXTENSIONS],
        },
        { name: `${APP_NAME} Project (.${PROJECT_EXT})`, extensions: [PROJECT_EXT] },
        { name: 'Terrestrial & LiDAR Scans (E57, PTX, LAS/LAZ, PCD, PLY)', extensions: ['e57', 'ptx', 'las', 'laz', 'pcd', 'ply'] },
        { name: 'Triangle Meshes (OBJ, STL, PLY, glTF/GLB)', extensions: ['obj', 'stl', 'ply', 'gltf', 'glb'] },
        { name: 'GIS Vectors / Contours (DXF, Shapefile)', extensions: ['dxf', 'shp'] },
        { name: 'All Files', extensions: ['*'] },
      ],
    });
    if (res.canceled) return [];
    await engine.grant(res.filePaths, 'read');
    recordProjectReadGrants(res.filePaths);
    if (!isSmokeTest) void recentFiles.record(res.filePaths);
    return res.filePaths;
  });

  handle(IPC_CHANNELS.SAVE_CNORI_DIALOG, async (_event, nameArg) => {
    const defaultName = sanitizeDefaultFileName(nameArg, 'cloud');
    const res = await dialog.showSaveDialog(mainWindow ?? undefined!, {
      title: `Save ${APP_NAME} Fast Cache (.${CACHE_EXT})`,
      defaultPath: defaultName.endsWith(`.${CACHE_EXT}`) ? defaultName : `${defaultName}.${CACHE_EXT}`,
      filters: [{ name: `${APP_NAME} fast-reopen cache (.${CACHE_EXT})`, extensions: [CACHE_EXT] }],
    });
    if (res.canceled || !res.filePath) return null;
    await engine.grant([res.filePath], 'write');
    return recordWritten(res.filePath);
  });

  // Phase 3: Histogram, Scalar Filter/Split, Clone, Merge, Transform
  // Phase 4: Picking, Elevation Profile, Clipping, Repeat-Slicing, SIMD Segmentation, Export
  handle(
    IPC_CHANNELS.SAVE_TEXT_FILE,
    async (_event, nameArg, extArg, contentArg) => {
      const defaultName = sanitizeDefaultFileName(nameArg, 'export');
      const ext = requireExtension(extArg);
      const content = requireString(contentArg, 'content', 512 * 1024 * 1024);
      const res = await dialog.showSaveDialog(mainWindow ?? undefined!, {
        title: `Export ${ext.toUpperCase()} File`,
        defaultPath: defaultName.endsWith(`.${ext}`) ? defaultName : `${defaultName}.${ext}`,
        filters: [{ name: `${ext.toUpperCase()} File (.${ext})`, extensions: [ext] }],
      });
      if (res.canceled || !res.filePath) return null;
      await writeFileSafely(res.filePath, content);
      return recordWritten(res.filePath);
    }
  );

  handle(
    IPC_CHANNELS.SAVE_PNG_FILE,
    async (_event, nameArg, bytesArg) => {
      const defaultName = sanitizeDefaultFileName(nameArg, 'render');
      const pngBytes = requireBytes(bytesArg, 'pngBytes');
      const res = await dialog.showSaveDialog(mainWindow ?? undefined!, {
        title: 'Save High-Res Viewport Render (PNG)',
        defaultPath: defaultName.endsWith('.png') ? defaultName : `${defaultName}.png`,
        filters: [{ name: 'PNG Image (.png)', extensions: ['png'] }],
      });
      if (res.canceled || !res.filePath) return null;
      await writeFileSafely(res.filePath, pngBytes);
      return recordWritten(res.filePath);
    }
  );

  // Phase 8.7: flythroughs. The user picks the file or folder here; the renderer only gets a token.
  handle(IPC_CHANNELS.BEGIN_FILM_EXPORT, async (_event, formatArg, nameArg) => {
    if (formatArg !== 'webm' && formatArg !== 'png') throw new IpcArgumentError('invalid video format');
    const name = sanitizeDefaultFileName(nameArg, 'flythrough');
    const token = await films.start(async () => {
      if (formatArg === 'webm') {
        const res = await dialog.showSaveDialog(mainWindow ?? undefined!, {
          title: 'Save Video',
          defaultPath: `${name}.webm`,
          filters: [{ name: 'WebM Video (.webm)', extensions: ['webm'] }],
        });
        if (res.canceled || !res.filePath) return null;
        const named = /\.webm$/i.test(res.filePath);
        return films.beginVideo(named ? res.filePath : `${res.filePath}.webm`, named);
      }
      const res = await dialog.showOpenDialog(mainWindow ?? undefined!, {
        title: `Choose Where to Put the Images (a new folder “${name}” is made there)`,
        buttonLabel: 'Put Images Here',
        properties: ['openDirectory', 'createDirectory'],
      });
      if (res.canceled || res.filePaths.length === 0) return null;
      return films.beginFrames(res.filePaths[0], name);
    });
    keepAwakeForFilms();
    return token;
  });
  handle(IPC_CHANNELS.WRITE_FILM, (_event, token, at, bytes) => {
    if (typeof at !== 'number') throw new IpcArgumentError('invalid position');
    return films.write(requireString(token, 'token', 64), at, requireBytes(bytes, 'bytes', MAX_FILM_WRITE_BYTES));
  });
  handle(IPC_CHANNELS.COMMIT_FILM, async (_event, token) => {
    const written = await films.commit(requireString(token, 'token', 64));
    keepAwakeForFilms();
    return recordWritten(written);
  });
  handle(IPC_CHANNELS.ABORT_FILM, async (_event, token) => {
    await films.abort(requireString(token, 'token', 64));
    keepAwakeForFilms();
  });

  // Phase 6: Triangle Mesh Engine, Registration (Point-Pair, TargetID, ICP) & Comparison (C2C, C2M, M3C2)
  handle(IPC_CHANNELS.SAVE_MESH_DIALOG, async (_event, nameArg) => {
    const defaultName = sanitizeDefaultFileName(nameArg, 'mesh');
    const res = await dialog.showSaveDialog(mainWindow ?? undefined!, {
      title: 'Export Triangle Mesh',
      defaultPath: defaultName,
      filters: [
        { name: 'Wavefront OBJ (.obj)', extensions: ['obj'] },
        { name: 'Binary STL (.stl)', extensions: ['stl'] },
        { name: 'Binary PLY Mesh (.ply)', extensions: ['ply'] },
        { name: 'glTF Binary (.glb)', extensions: ['glb'] },
      ],
    });
    if (res.canceled || !res.filePath) return null;
    await engine.grant([res.filePath], 'write');
    return recordWritten(res.filePath);
  });

  // Phase 7: Reconstruction, GIS / LiDAR & Advanced Analytics
  handle(
    IPC_CHANNELS.SAVE_GIS_DIALOG,
    async (_event, nameArg, kindArg) => {
      const defaultName = sanitizeDefaultFileName(nameArg, 'export');
      const kind = requireGisKind(kindArg);
      const filters =
        kind === 'geotiff'
          ? [{ name: 'GeoTIFF Raster (.tif)', extensions: ['tif', 'tiff'] }]
          : kind === 'contours'
            ? [
                { name: 'AutoCAD DXF (.dxf)', extensions: ['dxf'] },
                { name: 'ESRI Shapefile (.shp)', extensions: ['shp'] },
                { name: 'CSV Contours (.csv)', extensions: ['csv'] },
              ]
            : kind === 'e57'
              ? [{ name: 'ASTM E57 Scan (.e57)', extensions: ['e57'] }]
              : cloudExportFiltersFor(defaultName);
      const res = await dialog.showSaveDialog(mainWindow ?? undefined!, {
        title: `Export ${kind.toUpperCase()}`,
        defaultPath: defaultName,
        filters,
      });
      if (res.canceled || !res.filePath) return null;
      await engine.grant([res.filePath], 'write');
      return recordWritten(res.filePath);
    }
  );

  // H-23: paths resolved by the preload from real dropped File objects (webUtils.getPathForFile).
  // Granted for reading only if absolute, of a loadable type and an existing regular file.
  handle(ENGINE_IPC.GRANT_DROPPED, async (_event, paths) => {
    const list = Array.isArray(paths) ? paths.slice(0, 1024).filter(isGrantableDropPath) : [];
    const existing: string[] = [];
    for (const p of list) {
      if (!path.isAbsolute(p)) continue;
      try {
        if ((await fs.stat(p)).isFile()) existing.push(p);
      } catch {
        // dropped item vanished or is not a regular file
      }
    }
    await engine.grant(existing, 'read');
    recordProjectReadGrants(existing);
    if (!isSmokeTest && existing.length > 0) void recentFiles.record(existing);
    return existing;
  });

  // Phase 10.3: window titlebar overlay & background theme sync (validated #RRGGBB hex only).
  handle(IPC_CHANNELS.SET_WINDOW_THEME, (_event, colorArg, symbolColorArg) => {
    const color = requireHexColor(colorArg, 'color');
    const symbolColor = requireHexColor(symbolColorArg, 'symbolColor');
    if (!mainWindow || mainWindow.isDestroyed()) return;
    try {
      mainWindow.setBackgroundColor(color);
      if (process.platform === 'win32' && typeof mainWindow.setTitleBarOverlay === 'function') {
        mainWindow.setTitleBarOverlay({ color, symbolColor, height: 32 });
      }
    } catch {
      // Non-overlay window or platform without titleBarOverlay support.
    }
  });

  // 11.8: long jobs show on the taskbar button, and flash it once when they end in the background.
  handle(IPC_CHANNELS.SET_TASK_PROGRESS, (_event, progressArg, attentionArg) => {
    const value = taskProgressValue(progressArg);
    if (!mainWindow || mainWindow.isDestroyed()) return;
    mainWindow.setProgressBar(value);
    if (attentionArg === true && !mainWindow.isFocused()) {
      const win = mainWindow;
      win.flashFrame(true);
      win.once('focus', () => win.flashFrame(false));
    }
  });

  handle(IPC_CHANNELS.SHOW_IN_FOLDER, (_event, filePathArg) => {
    const abs = path.resolve(requireString(filePathArg, 'filePath', 32_767));
    if (!writtenPaths.has(abs) || !existsSync(abs)) return false;
    shell.showItemInFolder(abs);
    return true;
  });

  // Phase 8.2: the optional AI server; its key stays in this process (see assistant.ts).
  const assistant = new AssistantService(
    path.join(app.getPath('userData'), 'assistant.json'),
    {
      available: () => safeStorage.isEncryptionAvailable(),
      encrypt: (text) => safeStorage.encryptString(text),
      decrypt: (data) => safeStorage.decryptString(data),
    },
    (url, init) => net.fetch(url, init)
  );
  handle(IPC_CHANNELS.GET_ASSISTANT_SETTINGS, () => assistant.settings());
  handle(IPC_CHANNELS.SET_ASSISTANT_SETTINGS, (_event, change) => assistant.change(change));
  handle(IPC_CHANNELS.ASK_ASSISTANT, (_event, messages) => assistant.ask(messages));
  handle(IPC_CHANNELS.CANCEL_ASSISTANT, () => assistant.cancel());

  // Phase 10.3: H-23-safe Recent Files IPC (main owns the allowlist).
  handle(IPC_CHANNELS.GET_RECENT_FILES, () => recentFiles.list());

  const openRecentFileHandler = createOpenRecentFileHandler(
    recentFiles,
    async (paths) => {
      await engine.grant([...paths], 'read');
      recordProjectReadGrants(paths);
    },
    isSmokeTest
  );
  handle(IPC_CHANNELS.OPEN_RECENT_FILE, (_event, filePathArg) =>
    openRecentFileHandler(filePathArg)
  );

  handle(IPC_CHANNELS.CLEAR_RECENT_FILES, () => recentFiles.clear());
  handle(IPC_CHANNELS.FORGET_RECENT_FILE, (_event, filePathArg) =>
    recentFiles.forget(requireString(filePathArg, 'filePath', 32_767))
  );

  // Single-file project save/open (.cnoriproj) — main owns all staging paths & grants.
  handle(IPC_CHANNELS.BEGIN_PROJECT_SAVE, async (_event, defaultNameArg, assetsArg) => {
    const defaultName = sanitizeDefaultFileName(defaultNameArg, 'workspace');
    if (!Array.isArray(assetsArg) || assetsArg.length > MAX_PROJECT_ASSETS) {
      throw new IpcArgumentError(`assets must be an array of at most ${MAX_PROJECT_ASSETS} items`);
    }
    const specs: ProjectAssetSpec[] = [];
    const seenIds = new Set<string>();
    for (const raw of assetsArg as unknown[]) {
      if (!raw || typeof raw !== 'object') throw new IpcArgumentError('invalid project asset spec');
      const id = requireString((raw as { id?: unknown }).id, 'asset.id', 64);
      const ext = requireString((raw as { ext?: unknown }).ext, 'asset.ext', 16);
      if (!/^[A-Za-z0-9_-]{1,64}$/.test(id) || seenIds.has(id)) {
        throw new IpcArgumentError(`invalid or duplicate asset id '${id}'`);
      }
      if (ext !== 'cnori' && ext !== 'ply' && ext !== 'glb' && ext !== 'json') {
        throw new IpcArgumentError(`invalid asset ext '${ext}'`);
      }
      seenIds.add(id);
      specs.push({ id, ext });
    }

    const res = await dialog.showSaveDialog(mainWindow ?? undefined!, {
      title: `Save ${APP_NAME} Project (.${PROJECT_EXT})`,
      defaultPath: defaultName.endsWith(`.${PROJECT_EXT}`) ? defaultName : `${defaultName}.${PROJECT_EXT}`,
      filters: [{ name: `${APP_NAME} Project (.${PROJECT_EXT})`, extensions: [PROJECT_EXT] }],
    });
    if (res.canceled || !res.filePath) return null;

    const stageDir = await fs.mkdtemp(path.join(os.tmpdir(), projectDirPrefix(PROJECT_SAVE_DIR)));
    const token = crypto.randomBytes(16).toString('hex');
    const assetPaths: Record<string, string> = {};
    const entries: ProjectSaveSession['entries'] = [];
    const writeGrantPaths: string[] = [];

    for (let i = 0; i < specs.length; i++) {
      const s = specs[i];
      const fileName = `a_${i}_${s.id}.${s.ext}`;
      const filePath = path.join(stageDir, fileName);
      assetPaths[s.id] = filePath;
      entries.push({ id: s.id, archiveName: `assets/${fileName}`, filePath });
      writeGrantPaths.push(filePath);
    }

    if (writeGrantPaths.length > 0) {
      await engine.grant(writeGrantPaths, 'write');
    }
    projectSaveSessions.set(token, { projectPath: res.filePath, stageDir, entries });
    return { token, projectPath: res.filePath, assetPaths };
  });

  handle(IPC_CHANNELS.COMMIT_PROJECT_SAVE, async (_event, tokenArg, manifestJsonArg) => {
    const token = requireString(tokenArg, 'token', 64);
    const manifestJson = requireString(manifestJsonArg, 'manifestJson', 32 * 1024 * 1024);
    const session = projectSaveSessions.get(token);
    if (!session) throw new IpcArgumentError('unknown or expired project save session');
    projectSaveSessions.delete(token);

    const pack = async (): Promise<{ projectPath: string; fileBytes: number }> => {
      try {
        const named = assetsInManifest(manifestJson);
        const archiveEntries = [
          { name: 'manifest.json', data: Buffer.from(manifestJson, 'utf8') },
          // BL-139: an item deleted while the save ran is not in the manifest, and may have no file.
          ...session.entries
            .filter((e) => named.has(e.archiveName))
            .map((e) => ({ name: e.archiveName, filePath: e.filePath })),
        ];
        const result = await writeProjectArchive(session.projectPath, archiveEntries, closing.signal);
        recordProjectReadGrants([session.projectPath]);
        if (!isSmokeTest) void recentFiles.record([session.projectPath]);
        return { projectPath: recordWritten(session.projectPath), fileBytes: result.fileBytes };
      } finally {
        await fs.rm(session.stageDir, { recursive: true, force: true }).catch(() => {});
      }
    };
    const packing = pack();
    projectPacks.add(packing);
    try {
      return await packing;
    } finally {
      projectPacks.delete(packing);
    }
  });

  handle(IPC_CHANNELS.ABORT_PROJECT_SAVE, async (_event, tokenArg) => {
    const token = requireString(tokenArg, 'token', 64);
    const session = projectSaveSessions.get(token);
    if (!session) return;
    projectSaveSessions.delete(token);
    await fs.rm(session.stageDir, { recursive: true, force: true }).catch(() => {});
  });

  handle(IPC_CHANNELS.OPEN_PROJECT_DIALOG, async () => {
    const res = await dialog.showOpenDialog(mainWindow ?? undefined!, {
      title: `Open ${APP_NAME} Project (.${PROJECT_EXT})`,
      properties: ['openFile'],
      filters: [{ name: `${APP_NAME} Project (.${PROJECT_EXT})`, extensions: [PROJECT_EXT] }],
    });
    if (res.canceled || res.filePaths.length === 0) return null;
    const picked = res.filePaths[0];
    recordProjectReadGrants([picked]);
    if (!isSmokeTest) void recentFiles.record([picked]);
    return picked;
  });

  // Phase 8.1: recipes. Only the renderer reads their contents (`parseRecipe` checks them); main
  // hands over the text of the one file the user picked, and never a file too large to be one.
  const pipelineFilters = [{ name: `${APP_NAME} Recipe (.${PIPE_EXT})`, extensions: [PIPE_EXT] }];
  handle(IPC_CHANNELS.SAVE_PIPELINE_FILE, async (_event, nameArg, contentArg) => {
    const name = sanitizeDefaultFileName(nameArg, 'recipe');
    const content = requireString(contentArg, 'content', MAX_PIPE_BYTES);
    const res = await dialog.showSaveDialog(mainWindow ?? undefined!, {
      title: 'Save Recipe',
      defaultPath: name.endsWith(`.${PIPE_EXT}`) ? name : `${name}.${PIPE_EXT}`,
      filters: pipelineFilters,
    });
    if (res.canceled || !res.filePath) return null;
    await writeFileSafely(res.filePath, content);
    return recordWritten(res.filePath);
  });

  handle(IPC_CHANNELS.OPEN_PIPELINE_FILE, async () => {
    const res = await dialog.showOpenDialog(mainWindow ?? undefined!, {
      title: 'Open Recipe',
      properties: ['openFile'],
      filters: pipelineFilters,
    });
    if (res.canceled || res.filePaths.length === 0) return null;
    const filePath = res.filePaths[0];
    const tooLarge = (await fs.stat(filePath)).size > MAX_PIPE_BYTES;
    return { filePath, text: tooLarge ? null : await fs.readFile(filePath, 'utf8') };
  });

  handle(IPC_CHANNELS.EXTRACT_PROJECT, async (_event, projectPathArg) => {
    const rawPath = requireString(projectPathArg, 'projectPath', 4096);
    const resolved = path.resolve(rawPath);
    if (!grantedProjectReadPaths.has(resolved)) {
      throw new IpcArgumentError('project path was not authorized by user dialog or drop');
    }
    const stageDir = await fs.mkdtemp(path.join(os.tmpdir(), projectDirPrefix(PROJECT_OPEN_DIR)));
    try {
      const extracted = await extractProjectArchive(resolved, stageDir);
      const readPaths = Object.values(extracted.extractedPaths);
      if (readPaths.length > 0) {
        await engine.grant(readPaths, 'read');
      }
      const token = crypto.randomBytes(16).toString('hex');
      projectOpenSessions.set(token, stageDir);
      return {
        token,
        projectPath: resolved,
        manifestJson: extracted.manifestJson,
        extractedPaths: extracted.extractedPaths,
      };
    } catch (err) {
      await fs.rm(stageDir, { recursive: true, force: true }).catch(() => {});
      throw err;
    }
  });

  handle(IPC_CHANNELS.CLEANUP_PROJECT_SESSION, async (_event, tokenArg) => {
    const token = requireString(tokenArg, 'token', 64);
    const stageDir = projectOpenSessions.get(token);
    if (!stageDir) return;
    projectOpenSessions.delete(token);
    await fs.rm(stageDir, { recursive: true, force: true }).catch(() => {});
  });

  // Folder / multi-selection batch export in standard formats (LAZ, E57, PLY, XYZ, PCD, OBJ, STL, GLB).
  const ALLOWED_BATCH_EXTS = new Set(['las', 'laz', 'e57', 'ply', 'xyz', 'pcd', 'obj', 'stl', 'glb']);
  handle(IPC_CHANNELS.CHOOSE_BATCH_EXPORT_PATHS, async (_event, itemsArg) => {
    if (!Array.isArray(itemsArg) || itemsArg.length === 0 || itemsArg.length > 512) {
      throw new IpcArgumentError('items must be a non-empty array of at most 512 entries');
    }
    const specs: BatchExportItemSpec[] = [];
    for (const raw of itemsArg as unknown[]) {
      if (!raw || typeof raw !== 'object') throw new IpcArgumentError('invalid batch export item');
      const id = requireString((raw as { id?: unknown }).id, 'item.id', 128);
      const name = sanitizeDefaultFileName((raw as { name?: unknown }).name, 'item');
      const kind = (raw as { kind?: unknown }).kind;
      const ext = requireExtension((raw as { ext?: unknown }).ext);
      if (kind !== 'pointcloud' && kind !== 'mesh') {
        throw new IpcArgumentError('item.kind must be pointcloud or mesh');
      }
      if (!ALLOWED_BATCH_EXTS.has(ext)) {
        throw new IpcArgumentError(`unsupported batch export extension '.${ext}'`);
      }
      specs.push({ id, name, kind, ext });
    }

    const res = await dialog.showOpenDialog(mainWindow ?? undefined!, {
      title: `Choose Folder to Export ${specs.length} Item(s) in Standard Formats`,
      buttonLabel: 'Export Here',
      properties: ['openDirectory', 'createDirectory'],
    });
    if (res.canceled || res.filePaths.length === 0) return null;
    const directory = res.filePaths[0];

    // BL-113: a folder dialog, unlike a save dialog, never warns about files it would replace.
    const existing = await fs.readdir(directory);
    let plan = planBatchExportNames(specs, existing, 'replace');
    if (plan.conflicts.length > 0) {
      const shown = plan.conflicts.slice(0, 8).join('\n');
      const more = plan.conflicts.length > 8 ? `\n… and ${plan.conflicts.length - 8} more` : '';
      const { response } = await dialog.showMessageBox(mainWindow ?? undefined!, {
        type: 'warning',
        buttons: ['Keep Both', 'Replace', 'Cancel'],
        defaultId: 0,
        cancelId: 2,
        noLink: true,
        title: 'Files Already Exist',
        message:
          plan.conflicts.length === 1
            ? 'This folder already has a file with the same name.'
            : `This folder already has ${plan.conflicts.length} files with the same names.`,
        detail: `${shown}${more}\n\nKeep Both adds a number to the new files.`,
      });
      if (response === 2) return null;
      if (response === 0) plan = planBatchExportNames(specs, existing, 'keep-both');
    }
    const targets = specs.map((s, i) => ({ id: s.id, filePath: path.join(directory, plan.names[i]) }));

    await engine.grant(
      targets.map((t) => t.filePath),
      'write'
    );
    for (const t of targets) recordWritten(t.filePath);
    return { directory, targets };
  });

  handle(IPC_CHANNELS.SET_DIRTY_STATE, (_event, dirtyArg) => {
    workspaceDirty = Boolean(dirtyArg);
  });

  handle(IPC_CHANNELS.CONFIRM_CLOSE_NOW, () => {
    void closeGuard.closeNow();
  });

  handle(IPC_CHANNELS.CONSUME_LAUNCH_FILES, async () => {
    // The page can ask before the command line has been read: an empty answer then would start the
    // first-run tutorial over the file that is about to open.
    await launchFilesReady;
    return pendingLaunchFiles.splice(0, pendingLaunchFiles.length);
  });

  handle(IPC_CHANNELS.IS_SMOKE_TEST, () => isSmokeTest);

  handle(IPC_CHANNELS.REPORT_SMOKE_RESULT, (_event, reportArg) => {
    // H-23: outside the smoke harness the renderer must not be able to exit the app.
    if (!isSmokeTest) throw new Error('[ipc] smoke results are only accepted with --smoke-test');
    const report = reportArg as SmokeTestReport;
    if (typeof report.viewportReadyEpochMs === 'number') {
      report.startupMs = Math.round(report.viewportReadyEpochMs - mainStartEpochMs);
    }
    if (smokeTimeout) {
      clearTimeout(smokeTimeout);
      smokeTimeout = null;
    }
    console.log(`[SMOKE_RESULT] ${JSON.stringify(report)}`);
    exitApp(report.ok ? 0 : 1);
  });
}

function resolveAppIconPath(): string | undefined {
  const filename = process.platform === 'win32' ? 'icon.ico' : 'icon.png';
  const candidate = app.isPackaged
    ? path.join(process.resourcesPath, filename)
    : path.resolve(__dirname, '..', '..', 'assets', filename);
  return existsSync(candidate) ? candidate : undefined;
}

function createMainWindow(): void {
  const windowStatePath = path.join(app.getPath('userData'), 'window-state.json');
  const displays = isSmokeTest ? [] : screen.getAllDisplays().map((d) => d.workArea);
  const initialState: WindowState = isSmokeTest
    ? { width: DEFAULT_WINDOW_STATE.width, height: DEFAULT_WINDOW_STATE.height, isMaximized: false }
    : loadWindowState(windowStatePath, displays);
  const iconPath = resolveAppIconPath();

  mainWindow = new BrowserWindow({
    width: initialState.width,
    height: initialState.height,
    ...(initialState.x !== undefined && initialState.y !== undefined
      ? { x: initialState.x, y: initialState.y }
      : {}),
    minWidth: MIN_WINDOW_WIDTH,
    minHeight: MIN_WINDOW_HEIGHT,
    ...(iconPath ? { icon: iconPath } : {}),
    backgroundColor: '#16191F',
    title: `${APP_NAME} — 3D Point Cloud & Mesh Studio`,
    titleBarStyle: 'hidden',
    ...(process.platform === 'win32'
      ? { titleBarOverlay: { color: '#16191F', symbolColor: '#C8D0DC', height: 32 } }
      : {}),
    show: false,
    webPreferences: {
      preload: path.join(__dirname, '..', 'preload', 'index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  if (!isSmokeTest) {
    // Remember normal (unmaximized) bounds + maximized state across launches, starting maximized on first run.
    let savedNormal = {
      width: initialState.width,
      height: initialState.height,
      x: initialState.x,
      y: initialState.y,
    };
    let persistTimer: NodeJS.Timeout | null = null;
    const captureAndSave = (immediate = false): void => {
      if (!mainWindow || mainWindow.isDestroyed()) return;
      const maximized = mainWindow.isMaximized();
      if (!maximized && !mainWindow.isMinimized()) {
        const b = mainWindow.getNormalBounds();
        savedNormal = { width: b.width, height: b.height, x: b.x, y: b.y };
      }
      const next: WindowState = { ...savedNormal, isMaximized: maximized };
      if (persistTimer) {
        clearTimeout(persistTimer);
        persistTimer = null;
      }
      if (immediate) {
        saveWindowState(windowStatePath, next);
      } else {
        persistTimer = setTimeout(() => {
          persistTimer = null;
          saveWindowState(windowStatePath, next);
        }, 250);
      }
    };

    mainWindow.on('resize', () => captureAndSave(false));
    mainWindow.on('move', () => captureAndSave(false));
    mainWindow.on('maximize', () => captureAndSave(false));
    mainWindow.on('unmaximize', () => captureAndSave(false));
    mainWindow.on('close', (e) => {
      captureAndSave(true);
      if (!closeGuard.mayClose()) e.preventDefault();
    });

    if (initialState.isMaximized) {
      mainWindow.maximize();
    }
    mainWindow.show();
  }

  // Each (re)load gets a fresh direct MessagePort to the native host.
  const wc = mainWindow.webContents;
  // H-23: the engine port goes only to the app page, never to whatever else might have loaded.
  wc.on('did-finish-load', () => {
    if (isAppUrl(wc.getURL(), appRoot)) engine.attachRenderer(wc);
    else console.warn(`[ComparaNori] Not attaching the engine to foreign page ${wc.getURL()}`);
  });

  if (devServerUrl) {
    void mainWindow.loadURL(devServerUrl);
  } else {
    const query: Record<string, string> = {};
    if (gpuBenchSizes) query.gpuBench = gpuBenchSizes;
    if (benchPointBudget !== '0') query.pointBudget = benchPointBudget;
    if (benchRasterMode) query.rasterMode = benchRasterMode;
    if (benchBackend) query.backend = benchBackend;
    if (stressFile) {
      query.stressFile = stressFile;
      query.ramBudgetMb = stressRamBudgetMb;
    }
    const win = mainWindow;
    const load = (): void => void win.loadFile(rendererIndexPath, Object.keys(query).length ? { query } : undefined);
    if (stressFile) {
      // Granted before the page loads, so the renderer's open cannot overtake the grant.
      engine.grant([stressFile], 'read').then(load, (err: unknown) => {
        console.error(`[SMOKE_RESULT] {"ok":false,"error":"stress-file grant failed: ${String(err)}"}`);
        exitApp(1);
      });
    } else {
      load();
    }
  }

  // The page is what makes a video: when it goes, the unfinished file goes too.
  mainWindow.webContents.on('render-process-gone', dropUnfinishedFilms);
  mainWindow.webContents.on('did-start-loading', dropUnfinishedFilms);
  mainWindow.on('closed', () => {
    dropUnfinishedFilms();
    mainWindow = null;
  });

  if (isSmokeTest) {
    // BL-107: the watchdog catches hangs; speed is `startupMs`. A full WebGPU smoke run takes 20-22 s
    // end to end on the RTX 3050 laptop (WebGL 2: 9 s; measured 2026-12-10), so 20 s cut it off.
    const limitMs = stressFile ? 3_600_000 : gpuBenchSizes ? 900_000 : 45_000;
    smokeTimeout = setTimeout(() => {
      console.error(`[SMOKE_RESULT] {"ok":false,"error":"Smoke test timed out after ${limitMs / 1000}s"}`);
      exitApp(1);
    }, limitMs);
  }
}

app.whenReady().then(() => {
  try {
    // H-23: deny every permission request except clipboard access from the app page.
    session.defaultSession.setPermissionRequestHandler((wc, permission, callback, details) => {
      const url = details.requestingUrl || wc?.getURL() || '';
      const ok = isPermissionAllowed(permission, url, appRoot);
      if (!ok) console.warn(`[ComparaNori] Denied permission '${permission}' for ${url}`);
      callback(ok);
    });
    // H-23 review: synchronous permission *checks* (navigator.permissions.query, Chromium's own
    // checks) default to allow without a handler. Same policy as requests; an origin alone (no
    // page URL) is never enough.
    session.defaultSession.setPermissionCheckHandler((wc, permission, _origin, details) =>
      isPermissionAllowed(permission, details.requestingUrl || wc?.getURL() || '', appRoot)
    );
    // The folder exists before the engine can be asked to ingest; the sweep of files left by dead
    // engines runs alongside startup (a live engine's files are never touched).
    mkdirSync(cacheDir, { recursive: true });
    void prepareCacheDir(cacheDir)
      .then((r) => {
        if (r.removed.length > 0) console.log(`[ComparaNori] Removed ${r.removed.length} stale ingest cache file(s)`);
      })
      .catch((err: unknown) => console.warn('[ComparaNori] Ingest cache sweep failed:', err));
    void removeStaleProjectDirs(os.tmpdir());
    engine.start();
    registerIpcHandlers();
    if (!isSmokeTest) {
      launchFilesReady = resolveAndGrantLaunchFiles(process.argv)
        .then(queueLaunchFiles)
        .catch((err: unknown) => console.error('[ComparaNori] Reading the start-up files failed:', err));
    }
    createMainWindow();
    void engine
      .whenReady()
      .then((info) => {
        const sys = info.systemInfo;
        console.log(
          `[ComparaNori] Native engine ready in ${info.startupMs.toFixed(0)} ms (pid ${info.pid}) | addon v${sys.addonVersion} (${info.addonPath}) | CPU: ${sys.cpuBrand} | SIMD: ${sys.simdLevel} | Cores: ${sys.logicalCores}`
        );
      })
      .catch(() => {
        /* reported through onFatal */
      });
  } catch (err) {
    console.error('[ComparaNori] Fatal startup error:', err);
    exitApp(1);
  }
});

app.on('before-quit', () => {
  dropUnfinishedFilms();
  engine.stop(); // first: it may still hold files in the project folders
  cleanupAllProjectSessions();
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});
