/** Phase 12.3b: the known small bugs, the welcome card and the tools that let the mouse through. */
import { readFileSync } from 'node:fs';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { CloudDisplaySettings, OctreeMeta } from '@shared/ipc';
import { RecentFilesStore } from '../src/main/recentFiles';
import { writeFileSafely } from '../src/main/safeWrite';
import { contrastRatio } from '@ui/accent';
import { colorBarRange, colorModePatch, displayAfterEdit, displayFromProject, rampOffsetOf } from '@ui/components/colorRange';
import { folderName } from '@ui/components/viewport/WelcomeOverlay';
import { openToolsTab } from '@ui/dockApi';
import { useToolStore } from '@ui/stores/toolStore';
import { ACCENT_LIST } from '@ui/stores/uiPrefsStore';

const src = (p: string) => readFileSync(new URL(`../src/${p}`, import.meta.url), 'utf8').replace(/\r\n/g, '\n');

describe('files', () => {
  let dir = '';
  beforeEach(async () => {
    dir = await fs.mkdtemp(path.join(os.tmpdir(), 'cnori-fixes-'));
  });
  afterEach(() => fs.rm(dir, { recursive: true, force: true }));

  it('BL-138: a small file is complete or not there, and a failure keeps the old one', async () => {
    const file = path.join(dir, 'report.csv');
    await writeFileSafely(file, 'a,b\n');
    await writeFileSafely(file, new Uint8Array([49, 50]));
    expect(await fs.readFile(file, 'utf8')).toBe('12');

    const taken = path.join(dir, 'folder.csv');
    await fs.mkdir(path.join(taken, 'inside'), { recursive: true });
    await expect(writeFileSafely(taken, 'x')).rejects.toThrow();
    expect((await fs.readdir(dir)).sort()).toEqual(['folder.csv', 'report.csv']); // no leftover
  });

  it('BL-138: main writes nothing the user named in any other way', () => {
    expect(src('main/index.ts')).not.toMatch(/fs\.writeFile\(res\.filePath/);
  });

  it('BL-143: a file that could not be opened leaves Recent Files, the others stay', async () => {
    const [a, b] = ['a.las', 'b.las'].map((n) => path.join(dir, n));
    await Promise.all([a, b].map((f) => fs.writeFile(f, 'x')));
    const store = new RecentFilesStore(path.join(dir, 'recent.json'));
    await store.record([a, b]);
    await store.forget(process.platform === 'win32' ? a.toUpperCase() : a);
    expect((await store.list()).map((r) => r.path)).toEqual([b]);
    await store.forget(path.join(dir, 'never.las'));
    expect(await store.list()).toHaveLength(1);
  });
});

describe('BL-140: the colour scale shows real heights', () => {
  const meta = (over: Partial<OctreeMeta> = {}) =>
    ({
      scalarName: 'Intensity',
      hasIntensity: true,
      hasRgb: false,
      scalarMin: 0,
      scalarMax: 255,
      globalShift: [637000, 849000, 400],
      localBounds: { minX: 0, minY: 0, minZ: 6.26, maxX: 1, maxY: 1, maxZ: 120.51, valid: true },
      ...over,
    }) as OctreeMeta;
  const cloud = (colorMode: CloudDisplaySettings['colorMode'], octreeMeta = meta(), lo = 10, hi = 20) => ({
    display: { colorMode, scalarDisplayMin: lo, scalarDisplayMax: hi },
    octreeMeta,
  });

  it('adds the height part of the Global Shift, and only to heights', () => {
    expect(colorBarRange(cloud('elevation'))).toEqual({ min: 410, max: 420 }); // BL-144: Min / Max count here too
    expect(colorBarRange(cloud('scalar'))).toEqual({ min: 10, max: 20 });
    expect(colorBarRange(cloud('auto', meta({ scalarName: 'Z' })))).toEqual({ min: 410, max: 420 });
    expect(rampOffsetOf(cloud('rgb', meta({ hasRgb: true })))).toBe(0);
  });

  it('another field starts with its own range; the same field keeps the one that was set', () => {
    expect(colorModePatch(cloud('scalar'), 'elevation')).toEqual({ colorMode: 'elevation', scalarDisplayMin: 6.26, scalarDisplayMax: 120.51 });
    expect(colorModePatch(cloud('elevation'), 'scalar')).toEqual({ colorMode: 'scalar', scalarDisplayMin: 0, scalarDisplayMax: 255 });
    expect(colorModePatch(cloud('auto'), 'scalar')).toEqual({ colorMode: 'scalar' });
    expect(colorModePatch(cloud('scalar'), 'uniform')).toEqual({ colorMode: 'uniform' });
  });

  it('BL-147: the Histogram panel shows and takes real heights too', () => {
    const panel = src('ui/components/ScalarHistogramPanel.tsx');
    const shown = [...panel.matchAll(/(?:value|min|max)=\{(.*(?:rangeMin|rangeMax|curMin|curMax).*)\}\n/g)].map((m) => m[1]);
    expect(shown).toHaveLength(12);
    for (const s of shown) expect(s).toMatch(/ \+ off$/);
    for (const s of panel.match(/hist\.\w+\)?(?: \+ off\))?\.toFixed/g)!) expect(s, s).toMatch(/ \+ off\)\.toFixed|stdDev/);
    expect(panel.match(/v - off/g)).toHaveLength(4);
  });

  describe('BL-144: Min / Max colour the heights', () => {
    const shown = (colorMode: CloudDisplaySettings['colorMode'], lo: number, hi: number, hide = false) =>
      ({ colorMode, scalarDisplayMin: lo, scalarDisplayMax: hi, hideOutsideScalarRange: hide }) as CloudDisplaySettings;
    const moved = meta({ globalShift: [637000, 849000, 380], localBounds: { ...meta().localBounds, minZ: 1, maxZ: 90 } });

    it('in both renderers', () => {
      expect(src('engine/webgpu/computeRasterizer.ts')).toMatch(/select\(pt\.scalar, pt\.z, mode == 3u\);[^\n]*\n\s*return evalColorRamp\(\(value - u\.renderParams\.z\) \* u\.renderParams\.w/);
      expect(src('engine/webgl2/webgl2PointRenderer.ts')).toMatch(/\? a_pos\.z : a_scalar;[^\n]*\n\s*col = evalRamp\(\(val - u_scalarMin\) \* u_scalarInv/);
    });

    it('after an edit a full range is full again, and a narrow one stays at the same real heights', () => {
      expect(displayAfterEdit(shown('elevation', 6.26, 120.51), meta(), moved)).toMatchObject({ scalarDisplayMin: 1, scalarDisplayMax: 90 });
      const narrow = displayAfterEdit(shown('elevation', 10, 20), meta(), moved);
      expect(narrow).toMatchObject({ scalarDisplayMin: 30, scalarDisplayMax: 40 }); // 410 to 420 before and after
      expect(displayAfterEdit(narrow, moved, meta())).toMatchObject({ scalarDisplayMin: 10, scalarDisplayMax: 20 }); // Undo
      expect(displayAfterEdit(shown('scalar', 10, 20), meta(), moved)).toMatchObject({ scalarDisplayMin: 10, scalarDisplayMax: 20 });
      const same = shown('uniform', 10, 20);
      expect(displayAfterEdit(same, meta(), moved)).toBe(same);
    });

    it('an old project keeps the colours it had: its range may be another field\'s', () => {
      expect(displayFromProject(shown('elevation', 0, 255), meta(), false)).toMatchObject({ scalarDisplayMin: 6.26, scalarDisplayMax: 120.51 });
      expect(displayFromProject(shown('elevation', 10, 20), meta(), true)).toMatchObject({ scalarDisplayMin: 10, scalarDisplayMax: 20 });
      expect(displayFromProject(shown('elevation', 10, 20, true), meta(), false)).toMatchObject({ scalarDisplayMin: 10, scalarDisplayMax: 20 });
      expect(displayFromProject(shown('scalar', 10, 20), meta(), false)).toMatchObject({ scalarDisplayMin: 10, scalarDisplayMax: 20 });
    });
  });
});

describe('the 3D view and its tools', () => {
  it('BL-141: the drawing on top never takes the mouse from the camera', () => {
    const css = src('ui/styles/viewport-hud.css');
    for (const rule of css.match(/\.viewport-overlay-canvas[^{]*\{[^}]*\}/g) ?? []) {
      expect(rule).not.toMatch(/pointer-events:\s*auto/);
    }
    expect(css).toMatch(/\.viewport-overlay-canvas \{[^}]*pointer-events: none/);
  });

  it('BL-143: Details… opens the tab of the tool in use', () => {
    useToolStore.getState().resetToolStore();
    openToolsTab('clip');
    expect(useToolStore.getState().toolsTab).toBe('clip');
    openToolsTab('measure');
    expect(useToolStore.getState().toolsTab).toBe('measure');
    expect(src('ui/components/viewport/ActiveToolBar.tsx')).not.toContain("focusDockPanel('tools')");
  });

  it('dragging an object changes the store once, at the end', () => {
    const overlay = src('ui/components/ViewportOverlay.tsx');
    expect(overlay).not.toContain('setEntityTransformRaw');
    // Also when the release was never reported: the store would keep the old place.
    expect(overlay).toContain('!stillDragging(e.buttons)');
  });
});

describe('look', () => {
  it('BL-142: white text on every accent of the light themes reads at 4.5:1', () => {
    const themes = src('ui/styles/themes.css');
    for (const a of ACCENT_LIST) {
      const rule = themes.match(new RegExp(`\\[data-theme='paper'\\]\\[data-accent='${a.id}'\\] \\{[^}]*?--accent: (#[0-9a-f]{6})`))?.[1];
      expect(rule, a.id).toBe(a.lightHex.toLowerCase());
      expect(contrastRatio('#ffffff', rule!), a.id).toBeGreaterThanOrEqual(4.5);
    }
  });

  it('the welcome card has one place for samples', () => {
    const card = src('ui/components/viewport/WelcomeOverlay.tsx');
    expect(card.match(/<span>[^<]*Sample[^<]*<\/span>/g)).toEqual(['<span>Open a Sample</span>']);
    expect(folderName('C:\\scans\\site 4\\roof.e57')).toBe('site 4');
    expect(folderName('/home/me/roof.e57')).toBe('me');
    expect(folderName('roof.e57')).toBe('');
  });
});
