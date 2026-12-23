/**
 * H-23: Electron hardening policy. Pure functions with no Electron or Node imports, so vitest can
 * test them and vite.config.ts injects the same Content-Security-Policy that the smoke test checks.
 *
 * Main applies them in src/main/index.ts:
 *  - CSP: a <meta> in the renderer's index.html (file:// responses carry no headers to rewrite);
 *  - every navigation away from the app page is cancelled, every window.open denied, <webview> refused;
 *  - only clipboard permissions are granted, and only to the app page;
 *  - every IPC handler checks that the sender is the app's top-level frame and validates its arguments.
 */

export type CspMode = 'production' | 'development';

/**
 * Production: scripts and styles only from the app bundle (no inline script, no eval), nothing
 * framed, no plugins, no forms, no <base>. Development adds what the Vite dev server needs:
 * the inline React-refresh preamble, injected <style> elements and the HMR websocket.
 */
export function contentSecurityPolicy(mode: CspMode, devOrigin?: string): string {
  const d: Record<string, string[]> = {
    'default-src': ["'none'"],
    'script-src': ["'self'"],
    'style-src': ["'self'"],
    'img-src': ["'self'", 'data:', 'blob:'],
    'font-src': ["'self'", 'data:'],
    'connect-src': ["'self'"],
    'worker-src': ["'self'"],
    'object-src': ["'none'"],
    'frame-src': ["'none'"],
    'base-uri': ["'none'"],
    'form-action': ["'none'"],
  };
  if (mode === 'development') {
    d['script-src'].push("'unsafe-inline'");
    d['style-src'].push("'unsafe-inline'");
    if (devOrigin) {
      const u = new URL(devOrigin);
      d['connect-src'].push(u.origin, `${u.protocol === 'https:' ? 'wss' : 'ws'}://${u.host}`);
    }
  }
  return Object.entries(d)
    .map(([k, v]) => `${k} ${v.join(' ')}`)
    .join('; ');
}

/** Where the app page lives: the built index.html (file:) or the Vite dev server (http:). */
export type AppRoot =
  | { kind: 'file'; indexUrl: string; caseInsensitive: boolean }
  | { kind: 'dev'; origin: string };

function parse(url: string): URL | null {
  try {
    return new URL(url);
  } catch {
    return null;
  }
}

/** True only for the app page itself (any query / hash), never for another file or origin. */
export function isAppUrl(url: string, root: AppRoot): boolean {
  const u = parse(url);
  if (!u) return false;
  if (root.kind === 'dev') {
    const r = parse(root.origin);
    return !!r && (u.protocol === 'http:' || u.protocol === 'https:') && u.origin === r.origin;
  }
  const r = parse(root.indexUrl);
  if (!r || u.protocol !== 'file:' || r.protocol !== 'file:') return false;
  if (u.host !== r.host) return false;
  let a: string;
  let b: string;
  try {
    a = decodeURIComponent(u.pathname);
    b = decodeURIComponent(r.pathname);
  } catch {
    return false;
  }
  return root.caseInsensitive ? a.toLowerCase() === b.toLowerCase() : a === b;
}

/** Permissions the renderer may obtain: clipboard copy (matrices, reports) and paste (TransformModal). */
const ALLOWED_PERMISSIONS = new Set(['clipboard-read', 'clipboard-sanitized-write']);

export function isPermissionAllowed(permission: string, requestingUrl: string, root: AppRoot): boolean {
  return ALLOWED_PERMISSIONS.has(permission) && isAppUrl(requestingUrl, root);
}

/** IPC is accepted only from the app page loaded in a top-level frame. */
export function isTrustedIpcSender(
  frame: { url: string; parent: unknown } | null | undefined,
  root: AppRoot
): boolean {
  return !!frame && frame.parent === null && isAppUrl(frame.url, root);
}

// ---------------------------------------------------------------------------------------------
// IPC argument validation. A compromised renderer can send anything; main never trusts the shape.
// ---------------------------------------------------------------------------------------------

export class IpcArgumentError extends Error {
  constructor(message: string) {
    super(`[ipc] ${message}`);
    this.name = 'IpcArgumentError';
  }
}

export function requireString(v: unknown, name: string, maxLength = 4096): string {
  if (typeof v !== 'string') throw new IpcArgumentError(`${name} must be a string`);
  if (v.length > maxLength) throw new IpcArgumentError(`${name} is longer than ${maxLength} characters`);
  return v;
}

/**
 * A suggested file NAME for a save dialog. Never a path: the renderer must not choose a folder
 * (path components are dropped) and characters Windows forbids in names become '_'.
 */
export function sanitizeDefaultFileName(v: unknown, fallback = 'untitled'): string {
  const raw = requireString(v, 'defaultName', 1024);
  const base = raw.split(/[\\/]/).pop() ?? '';
  // eslint-disable-next-line no-control-regex
  const clean = base.replace(/[<>:"|?*\u0000-\u001f]/g, '_').replace(/^[.\s]+|[.\s]+$/g, '');
  return clean.length > 0 ? clean.slice(0, 200) : fallback;
}

/** A file extension for SAVE_TEXT_FILE: 1–8 lowercase alphanumerics, leading dot ignored. */
export function requireExtension(v: unknown): string {
  const ext = requireString(v, 'extension', 16).replace(/^\./, '').toLowerCase();
  if (!/^[a-z0-9]{1,8}$/.test(ext)) throw new IpcArgumentError(`invalid extension '${ext}'`);
  return ext;
}

export const GIS_SAVE_KINDS = ['geotiff', 'contours', 'cloud', 'e57'] as const;
export type GisSaveKind = (typeof GIS_SAVE_KINDS)[number];

export function requireGisKind(v: unknown): GisSaveKind {
  if (typeof v === 'string' && (GIS_SAVE_KINDS as readonly string[]).includes(v)) return v as GisSaveKind;
  throw new IpcArgumentError(`invalid export kind ${JSON.stringify(v)}`);
}

export function requireBytes(v: unknown, name: string, maxBytes = 1 << 30): Uint8Array {
  if (!(v instanceof Uint8Array)) throw new IpcArgumentError(`${name} must be a Uint8Array`);
  if (v.byteLength > maxBytes) throw new IpcArgumentError(`${name} exceeds ${maxBytes} bytes`);
  return v;
}

/** Extensions the app can open; the open dialog filter and the drop grant share this list. */
export const LOADABLE_EXTENSIONS = [
  'cnoriproj', 'cnori', 'ply', 'las', 'laz', 'e57', 'pcd', 'ptx', 'xyz', 'txt', 'csv', 'pts', 'asc',
  'obj', 'stl', 'gltf', 'glb', 'dxf', 'shp',
] as const;

/** Safe archive entry name inside a `.cnoriproj` container (no path traversal, no backslashes). */
export function isSafeArchiveEntryName(name: string): boolean {
  if (!name || name.length > 200) return false;
  if (name.startsWith('/') || name.includes('\\') || name.includes('..')) return false;
  return /^[A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+)*$/.test(name);
}

/**
 * Extracts candidate file paths passed on the OS command line (Windows "Open With", double-click
 * associated file, or drag onto .exe). Flags (`--*`, `-*`) and Electron/app entry args are skipped.
 */
export function extractLaunchFileArgs(argv: readonly string[], isPackaged: boolean): string[] {
  const start = isPackaged ? 1 : 2;
  const out: string[] = [];
  for (let i = start; i < argv.length; i++) {
    const arg = argv[i];
    if (!arg || arg.startsWith('-')) continue;
    if (isGrantableDropPath(arg)) out.push(arg);
  }
  return out;
}

/** 11.8: taskbar progress argument → `BrowserWindow.setProgressBar` value (-1 none, 2 indeterminate). */
export function taskProgressValue(v: unknown): number {
  if (v === null) return -1;
  if (v === 'busy') return 2;
  if (typeof v !== 'number' || !Number.isFinite(v)) throw new IpcArgumentError('invalid task progress');
  return Math.min(1, Math.max(0, v));
}

/** Phase 10.3: strictly validates a 6-digit #RRGGBB hex color for window/titlebar overlay IPC. */
export function requireHexColor(v: unknown, name: string): string {
  const s = requireString(v, name, 16);
  if (!/^#[0-9A-Fa-f]{6}$/.test(s)) {
    throw new IpcArgumentError(`${name} must be a #RRGGBB hex color`);
  }
  return s;
}

/** A dropped path main may grant for reading: absolute and with a loadable extension. */
export function isGrantableDropPath(p: unknown): p is string {
  if (typeof p !== 'string' || p.length === 0 || p.length > 32_767 || p.includes('\u0000')) return false;
  const absolute = /^[a-zA-Z]:[\\/]/.test(p) || p.startsWith('\\\\') || p.startsWith('/');
  // H-23 review: no Win32 device or NT namespace in any slash mix (\\.\ \\?\ //./ \/.\ ...).
  if (!absolute || /^[\\/]{2}[.?][\\/]/.test(p)) return false;
  const m = /\.([^.\\/]+)$/.exec(p);
  return !!m && (LOADABLE_EXTENSIONS as readonly string[]).includes(m[1].toLowerCase());
}
