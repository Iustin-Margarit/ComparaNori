import { describe, it, expect } from 'vitest';
import type { Plugin } from 'vite';
import {
  contentSecurityPolicy,
  isAppUrl,
  isGrantableDropPath,
  isPermissionAllowed,
  isTrustedIpcSender,
  requireBytes,
  requireExtension,
  requireGisKind,
  requireString,
  sanitizeDefaultFileName,
  type AppRoot,
} from '@shared/security';
import viteConfig from '../vite.config';

// H-23: Electron hardening policy (src/shared/security.ts), applied by src/main/index.ts and
// observed at runtime by the smoke test (src/ui/securityProbe.ts).

const fileRoot: AppRoot = {
  kind: 'file',
  indexUrl: 'file:///C:/Apps/Compara%20Nori/dist/renderer/index.html',
  caseInsensitive: true,
};
const devRoot: AppRoot = { kind: 'dev', origin: 'http://localhost:5173' };

function directive(csp: string, name: string): string[] | undefined {
  for (const part of csp.split(';')) {
    const [k, ...v] = part.trim().split(/\s+/);
    if (k === name) return v;
  }
  return undefined;
}

describe('H-23 content security policy', () => {
  it('production: scripts only from the bundle, no inline / eval, nothing framed', () => {
    const csp = contentSecurityPolicy('production');
    expect(directive(csp, 'default-src')).toEqual(["'none'"]);
    expect(directive(csp, 'script-src')).toEqual(["'self'"]);
    expect(directive(csp, 'style-src')).toEqual(["'self'"]);
    expect(directive(csp, 'object-src')).toEqual(["'none'"]);
    expect(directive(csp, 'frame-src')).toEqual(["'none'"]);
    expect(directive(csp, 'base-uri')).toEqual(["'none'"]);
    expect(directive(csp, 'form-action')).toEqual(["'none'"]);
    expect(csp).not.toMatch(/unsafe-|\*/);
  });

  it('development adds only what the Vite dev server needs', () => {
    const csp = contentSecurityPolicy('development', 'http://localhost:5173/');
    expect(directive(csp, 'script-src')).toEqual(["'self'", "'unsafe-inline'"]);
    expect(directive(csp, 'connect-src')).toEqual(["'self'", 'http://localhost:5173', 'ws://localhost:5173']);
    expect(csp).not.toMatch(/unsafe-eval|\*/);
  });

  it('the renderer build injects the production policy as the first <head> element', async () => {
    const plugins = (viteConfig as { plugins: unknown[] }).plugins.flat(3) as Plugin[];
    const csp = plugins.find((p) => p?.name === 'cnori-csp-meta');
    expect(csp).toBeDefined();
    const hook = csp!.transformIndexHtml as (html: string, ctx: object) => unknown;
    const tags = (await hook('<html></html>', { path: '/index.html', filename: 'index.html' })) as Array<{
      tag: string;
      attrs: Record<string, string>;
      injectTo: string;
    }>;
    expect(tags).toEqual([
      {
        tag: 'meta',
        attrs: { 'http-equiv': 'Content-Security-Policy', content: contentSecurityPolicy('production') },
        injectTo: 'head-prepend',
      },
    ]);
    const devTags = (await hook('<html></html>', { path: '/', filename: 'index.html', server: {} })) as typeof tags;
    expect(devTags[0].attrs.content).toBe(contentSecurityPolicy('development', 'http://localhost:5173'));
    // H-23 review: the dev policy follows CNORI_DEV_SERVER_URL, as main's appRoot does.
    const prev = process.env.CNORI_DEV_SERVER_URL;
    process.env.CNORI_DEV_SERVER_URL = 'http://127.0.0.1:5199';
    try {
      const t = (await hook('<html></html>', { path: '/', filename: 'index.html', server: {} })) as typeof tags;
      expect(t[0].attrs.content).toContain('ws://127.0.0.1:5199');
    } finally {
      if (prev === undefined) delete process.env.CNORI_DEV_SERVER_URL;
      else process.env.CNORI_DEV_SERVER_URL = prev;
    }
  });
});

describe('H-23 navigation, IPC sender and permission policy', () => {
  it('only the app page itself is an app URL', () => {
    const idx = 'file:///C:/Apps/Compara%20Nori/dist/renderer/index.html';
    expect(isAppUrl(idx, fileRoot)).toBe(true);
    expect(isAppUrl(`${idx}?gpuBench=10#x`, fileRoot)).toBe(true);
    expect(isAppUrl('file:///c:/apps/compara nori/DIST/renderer/index.html', fileRoot)).toBe(true);
    expect(isAppUrl('file:///C:/Apps/Compara%20Nori/dist/renderer/other.html', fileRoot)).toBe(false);
    expect(isAppUrl('file:///C:/Users/me/Downloads/evil.html', fileRoot)).toBe(false);
    expect(isAppUrl('file://evilhost/C:/Apps/Compara%20Nori/dist/renderer/index.html', fileRoot)).toBe(false);
    expect(isAppUrl('https://example.com/', fileRoot)).toBe(false);
    expect(isAppUrl('about:blank', fileRoot)).toBe(false);
    expect(isAppUrl('not a url', fileRoot)).toBe(false);
    expect(isAppUrl('file:///C:/Apps/Compara%E0%A4%A/dist/renderer/index.html', fileRoot)).toBe(false);
    expect(
      isAppUrl('file:///c:/apps/compara nori/DIST/renderer/index.html', { ...fileRoot, caseInsensitive: false } as AppRoot)
    ).toBe(false);

    expect(isAppUrl('http://localhost:5173/', devRoot)).toBe(true);
    expect(isAppUrl('http://localhost:5173/src/main.tsx?t=1', devRoot)).toBe(true);
    expect(isAppUrl('http://localhost:5174/', devRoot)).toBe(false);
    expect(isAppUrl('http://localhost.evil.com:5173/', devRoot)).toBe(false);
    expect(isAppUrl('file:///C:/x/index.html', devRoot)).toBe(false);
  });

  it('IPC is trusted only from the app page in a top-level frame', () => {
    const url = 'file:///C:/Apps/Compara%20Nori/dist/renderer/index.html';
    expect(isTrustedIpcSender({ url, parent: null }, fileRoot)).toBe(true);
    expect(isTrustedIpcSender({ url, parent: {} }, fileRoot)).toBe(false);
    expect(isTrustedIpcSender({ url: 'https://example.com/', parent: null }, fileRoot)).toBe(false);
    expect(isTrustedIpcSender(null, fileRoot)).toBe(false);
    expect(isTrustedIpcSender(undefined, fileRoot)).toBe(false);
  });

  it('only clipboard permissions, only for the app page', () => {
    const url = 'file:///C:/Apps/Compara%20Nori/dist/renderer/index.html';
    expect(isPermissionAllowed('clipboard-read', url, fileRoot)).toBe(true);
    expect(isPermissionAllowed('clipboard-sanitized-write', url, fileRoot)).toBe(true);
    for (const p of ['media', 'geolocation', 'notifications', 'openExternal', 'fullscreen', 'hid', 'serial', 'usb']) {
      expect(isPermissionAllowed(p, url, fileRoot)).toBe(false);
    }
    expect(isPermissionAllowed('clipboard-read', 'https://example.com/', fileRoot)).toBe(false);
    // H-23 review: an origin alone (what a permission check may carry) is not the app page.
    expect(isPermissionAllowed('clipboard-read', 'file:///', fileRoot)).toBe(false);
    expect(isPermissionAllowed('clipboard-read', '', fileRoot)).toBe(false);
  });
});

describe('H-23 IPC argument validation', () => {
  it('save dialogs get a file name, never a renderer-chosen folder', () => {
    expect(sanitizeDefaultFileName('scan.cnori')).toBe('scan.cnori');
    expect(sanitizeDefaultFileName('../../Windows/System32/evil.dll')).toBe('evil.dll');
    expect(sanitizeDefaultFileName('C:\\Users\\victim\\AppData\\x.cnori')).toBe('x.cnori');
    expect(sanitizeDefaultFileName('\\\\server\\share\\x.obj')).toBe('x.obj');
    expect(sanitizeDefaultFileName('scan: v2 <final>?.e57')).toBe('scan_ v2 _final__.e57');
    expect(sanitizeDefaultFileName('nori\u0000.ply')).toBe('nori_.ply');
    expect(sanitizeDefaultFileName('Cloud ășț 日本.las')).toBe('Cloud ășț 日本.las');
    expect(sanitizeDefaultFileName('..', 'fallback')).toBe('fallback');
    expect(sanitizeDefaultFileName('dir/', 'fallback')).toBe('fallback');
    expect(sanitizeDefaultFileName('x'.repeat(500)).length).toBe(200);
    expect(() => sanitizeDefaultFileName(42)).toThrow(/\[ipc\]/);
    expect(() => sanitizeDefaultFileName({ toString: () => 'a' })).toThrow(/\[ipc\]/);
  });

  it('extensions, export kinds, strings and byte buffers are checked', () => {
    expect(requireExtension('.CSV')).toBe('csv');
    expect(requireExtension('txt')).toBe('txt');
    for (const bad of ['', '.', 'c/sv', 'exe\\', 'a.b', 'toolongext', 5]) expect(() => requireExtension(bad)).toThrow(/\[ipc\]/);
    expect(requireGisKind('geotiff')).toBe('geotiff');
    expect(() => requireGisKind('exe')).toThrow(/\[ipc\]/);
    expect(() => requireGisKind(undefined)).toThrow(/\[ipc\]/);
    expect(requireString('ok', 'x')).toBe('ok');
    expect(() => requireString('abcd', 'x', 3)).toThrow(/longer/);
    expect(() => requireString(['a'], 'x')).toThrow(/\[ipc\]/);
    const b = new Uint8Array(4);
    expect(requireBytes(b, 'png')).toBe(b);
    expect(() => requireBytes([1, 2], 'png')).toThrow(/\[ipc\]/);
    expect(() => requireBytes(new Uint8Array(9), 'png', 8)).toThrow(/exceeds/);
  });

  it('dropped paths are granted only when absolute and of a loadable type', () => {
    expect(isGrantableDropPath('C:\\scans\\site.e57')).toBe(true);
    expect(isGrantableDropPath('D:/data/Tile.LAZ')).toBe(true);
    expect(isGrantableDropPath('\\\\nas\\survey\\a.ply')).toBe(true);
    expect(isGrantableDropPath('/home/u/a.las')).toBe(true);
    expect(isGrantableDropPath('C:\\Users\\me\\.ssh\\id_rsa')).toBe(false);
    expect(isGrantableDropPath('C:\\Windows\\System32\\config\\SAM')).toBe(false);
    expect(isGrantableDropPath('C:\\x\\evil.exe')).toBe(false);
    expect(isGrantableDropPath('relative\\a.ply')).toBe(false);
    expect(isGrantableDropPath('\\\\.\\pipe\\cnori.ply')).toBe(false);
    // H-23 review: NT / extended namespaces and mixed slashes.
    for (const dev of [
      '\\\\?\\GLOBALROOT\\Device\\Harddisk0\\Partition0.ply',
      '\\\\./COM1.txt',
      '//?/C:/a.las',
      '//./C:/a.las',
      '\\/.\\a.ply',
      '/\\?\\C:\\a.e57',
    ]) {
      expect(isGrantableDropPath(dev), dev).toBe(false);
    }
    expect(isGrantableDropPath('C:\\a.ply\u0000.exe')).toBe(false);
    expect(isGrantableDropPath(42)).toBe(false);
    expect(isGrantableDropPath('')).toBe(false);
  });
});
