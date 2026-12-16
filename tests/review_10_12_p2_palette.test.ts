import { readFileSync } from 'node:fs';
import path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { buildOperatorPaletteActions, filterPaletteActions } from '@ui/components/CommandPalette';
import { registerDockApi, type DockApiLike } from '@ui/dockApi';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';

function mockDock(): DockApiLike {
  const panels = new Map<string, ReturnType<DockApiLike['addPanel']>>();
  const make = () => ({ api: { setActive: vi.fn(), setTitle: vi.fn() } });
  panels.set('viewport', make());
  return {
    getPanel: (id) => panels.get(id),
    addPanel: (o) => {
      const p = make();
      panels.set(o.id, p);
      return p;
    },
  };
}

describe('10.12 P2-10: Command Palette reaches every toolbar operator', () => {
  afterEach(() => registerDockApi(null));

  it('every openXOperator(tab) the toolbar uses has a palette entry that opens the same tab', () => {
    const src = readFileSync(path.resolve(process.cwd(), 'src/ui/components/MainToolbar.tsx'), 'utf8');
    const toolbarPairs = new Set(
      [...src.matchAll(/open(Process|Compare|Gis)Operator\('([a-z]+)'\)/g)].map((m) => `${m[1].toLowerCase()}:${m[2]}`)
    );
    expect(toolbarPairs.size).toBeGreaterThanOrEqual(12);

    registerDockApi(mockDock());
    const reached = new Set<string>();
    for (const action of buildOperatorPaletteActions()) {
      action.run();
      const s = useUiPrefsStore.getState();
      const wb = s.activeWorkbench;
      const tab = wb === 'process' ? s.processTab : wb === 'compare' ? s.compareTab : wb === 'gis' ? s.gisTab : null;
      reached.add(`${wb}:${tab}`);
    }
    for (const pair of toolbarPairs) expect(reached).toContain(pair);
  });

  it.each([
    ['icp', 'op-icp'],
    ['registration', 'op-icp'],
    ['m3c2', 'op-compare'],
    ['c2m', 'op-compare'],
    ['dem', 'op-raster'],
    ['cut fill', 'op-volume'],
    ['sf calc', 'op-sfcalc'],
    ['ransac', 'op-shapes'],
    ['poisson', 'op-mesh'],
    ['csf', 'op-csf'],
  ])('typing "%s" finds %s', (query, id) => {
    const hits = filterPaletteActions(buildOperatorPaletteActions(), query).map((a) => a.id);
    expect(hits).toContain(id);
  });
});
