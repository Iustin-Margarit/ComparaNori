import { app, BrowserWindow, dialog, ipcMain, screen, session, type IpcMainInvokeEvent } from 'electron';
import { APP_NAME, CACHE_EXT, cloudExportFiltersFor } from '@shared/appIdentity';
import fs from 'node:fs/promises';
import { existsSync, mkdirSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { IPC_CHANNELS, type SmokeTestReport } from '@shared/ipc';
import { ENGINE_IPC } from '@shared/engineProtocol';
import {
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
  type AppRoot,
} from '@shared/security';
import { EngineHost } from './engineHost';
import { prepareCacheDir } from './cnoriCache';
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
      title: 'Open Point Cloud, Triangle Mesh, or .cnori Cache',
      properties: ['openFile', 'multiSelections'],
      filters: [
        {
          name: '3D Point Clouds, Meshes & GIS Vectors',
          extensions: [...LOADABLE_EXTENSIONS],
        },
        { name: 'Terrestrial & LiDAR Scans (E57, PTX, LAS/LAZ, PCD, PLY)', extensions: ['e57', 'ptx', 'las', 'laz', 'pcd', 'ply'] },
        { name: 'Triangle Meshes (OBJ, STL, PLY, glTF/GLB)', extensions: ['obj', 'stl', 'ply', 'gltf', 'glb'] },
        { name: 'GIS Vectors / Contours (DXF, Shapefile)', extensions: ['dxf', 'shp'] },
        { name: 'All Files', extensions: ['*'] },
      ],
    });
    if (res.canceled) return [];
    await engine.grant(res.filePaths, 'read');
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
    return res.filePath;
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
      await fs.writeFile(res.filePath, content, 'utf8');
      return res.filePath;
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
      await fs.writeFile(res.filePath, Buffer.from(pngBytes.buffer, pngBytes.byteOffset, pngBytes.byteLength));
      return res.filePath;
    }
  );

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
    return res.filePath;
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
      return res.filePath;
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

  // Phase 10.3: H-23-safe Recent Files IPC (main owns the allowlist).
  handle(IPC_CHANNELS.GET_RECENT_FILES, () => recentFiles.list());

  const openRecentFileHandler = createOpenRecentFileHandler(
    recentFiles,
    (paths) => engine.grant([...paths], 'read'),
    isSmokeTest
  );
  handle(IPC_CHANNELS.OPEN_RECENT_FILE, (_event, filePathArg) =>
    openRecentFileHandler(filePathArg)
  );

  handle(IPC_CHANNELS.CLEAR_RECENT_FILES, () => recentFiles.clear());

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
    mainWindow.on('close', () => captureAndSave(true));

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

  mainWindow.on('closed', () => {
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
    engine.start();
    registerIpcHandlers();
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

app.on('before-quit', () => engine.stop());

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit();
  }
});
