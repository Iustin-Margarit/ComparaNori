import { beforeEach, describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { OctreeMeta } from '@shared/ipc';
import { isEntityEffectivelyVisible, useSceneStore } from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import { handleAppKeyDown } from '@ui/shortcuts';

const read = (p: string) => readFileSync(resolve(__dirname, '..', p), 'utf-8');

function mockOctreeMeta(id: number, name: string): OctreeMeta {
  return {
    octreeId: id,
    name,
    sourcePath: '',
    totalPoints: 1000,
    nodeCount: 1,
    maxDepth: 0,
    payloadBytes: 20_000,
    localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 10, maxY: 10, maxZ: 10, valid: true },
    rootSize: 10,
    scalarMin: 0.1,
    scalarMax: 0.9,
    hasRgb: true,
    hasIntensity: true,
    isMmapBacked: false,
    globalShift: [0, 0, 0],
    nodes: [],
  };
}

describe('11.4a / BL-108: one-click Show button for hidden clouds', () => {
  beforeEach(() => {
    useSceneStore.getState().resetStore();
    useHistoryStore.getState().clear();
  });

  it('showEntity reveals a hidden cloud and any hidden ancestor group in one undoable step', () => {
    const store = useSceneStore.getState();
    const cloudId = store.addPointCloudEntity({
      name: 'Scan_A',
      cloudId: 1,
      octreeMeta: mockOctreeMeta(1, 'Scan_A'),
      recordUndo: false,
    });
    const grpId = useSceneStore.getState().createGroup('Folder', [cloudId]);

    // Hide both the cloud and its parent group, then clear history so we isolate showEntity's undo step
    useSceneStore.getState().toggleVisibility(cloudId);
    useSceneStore.getState().toggleVisibility(grpId);
    useHistoryStore.getState().clear();

    expect(isEntityEffectivelyVisible(useSceneStore.getState().entities, cloudId)).toBe(false);
    expect(useSceneStore.getState().entities[grpId].visible).toBe(false);

    // One-click Show reveals both in one undo step
    useSceneStore.getState().showEntity(cloudId);
    expect(useSceneStore.getState().entities[cloudId].visible).toBe(true);
    expect(useSceneStore.getState().entities[grpId].visible).toBe(true);
    expect(isEntityEffectivelyVisible(useSceneStore.getState().entities, cloudId)).toBe(true);
    expect(useHistoryStore.getState().undoStack.length).toBe(1);

    // Undo restores both back to hidden
    useHistoryStore.getState().undo();
    expect(useSceneStore.getState().entities[cloudId].visible).toBe(false);
    expect(useSceneStore.getState().entities[grpId].visible).toBe(false);
  });

  it('WorkbenchHeader, ProcessingPanel, GeoReconPanel, and ScalarHistogramPanel wire the Show action', () => {
    const header = read('src/ui/components/ui/WorkbenchHeader.tsx');
    expect(header).toContain('targetEntityId');
    expect(header).toContain('wb-show-btn');
    expect(header).toContain('showEntity(targetEntityId)');

    const proc = read('src/ui/components/ProcessingPanel.tsx');
    expect(proc).toContain('targetEntityId={selectedCloud?.id}');

    const geo = read('src/ui/components/GeoReconPanel.tsx');
    expect(geo).toContain('targetEntityId={target.entity?.id}');

    const hist = read('src/ui/components/ScalarHistogramPanel.tsx');
    expect(hist).toContain('wb-show-btn');
    expect(hist).toContain('showEntity(selectedCloud.id)');
  });
});

describe('11.4a / BL-111 & BL-101: modern CAD polish, icons, and taller default DB Tree', () => {
  it('Segment sub-toolbar pairs clear visual icons with every label', () => {
    const bar = read('src/ui/components/viewport/ActiveToolBar.tsx');
    for (const sym of ['Pentagon', 'SquareDashed', 'Lasso', 'Highlighter', 'Crop', 'Scissors', 'Columns2']) {
      expect(bar).toContain(sym);
    }
    for (const label of ['Polygon', 'Rect', 'Lasso', 'Highlight', 'Keep In', 'Keep Out', 'Split']) {
      expect(bar).toContain(label);
    }
  });

  it('removes tactical chamfer clip-paths and COMPARA//NORI branding from UI styles/components', () => {
    for (const cssPath of [
      'src/ui/styles/tokens.css',
      'src/ui/styles/primitives.css',
      'src/ui/styles/dockview.css',
      'src/ui/styles/viewport-hud.css',
      'src/ui/styles/workspace.css',
    ]) {
      expect(read(cssPath)).not.toMatch(/clip-path\s*:/);
    }
    expect(read('src/ui/components/TitleBar.tsx')).not.toContain('COMPARA//NORI');
    expect(read('src/ui/components/viewport/WelcomeOverlay.tsx')).not.toContain('SYS // STANDING BY');
  });

  it('gives the DB Tree a taller default initial height (>= 280 px)', () => {
    const app = read('src/ui/App.tsx');
    expect(app).toMatch(/Math\.max\(280,/);
  });

  it('prevents SegmentedControl from wrapping internally and prevents ActiveToolBar clipping', () => {
    const prim = read('src/ui/styles/primitives.css');
    expect(prim).toMatch(/\.ui-segmented\s*\{[^}]*flex-wrap:\s*nowrap;[^}]*flex-shrink:\s*0;/s);

    const hud = read('src/ui/styles/viewport-hud.css');
    expect(hud).toMatch(/\.vp-tool-strip\s*\{[^}]*flex-wrap:\s*wrap;/s);
    expect(hud).toMatch(/\.vp-tool-strip\s*>\s*\*\s*\{[^}]*flex-shrink:\s*0;/s);

    const ws = read('src/ui/styles/workspace.css');
    expect(ws).toMatch(/\.tab-strip\s*\{[^}]*flex-wrap:\s*wrap;/s);

    const tools = read('src/ui/components/ToolsPanel.tsx');
    expect(tools).toContain('<SegmentedControl');
  });

  it('removes remaining tactical FUI copy from Settings, DisplayPopover, ViewportPanel, and themes', () => {
    expect(read('src/ui/components/SettingsModal.tsx')).not.toContain('Settings //');
    expect(read('src/ui/components/viewport/DisplayPopover.tsx')).not.toContain('Display //');
    expect(read('src/ui/components/ViewportPanel.tsx')).not.toContain('LMB ORBIT');
    const prefs = read('src/ui/stores/uiPrefsStore.ts');
    expect(prefs).not.toContain('Tactical Carbon');
    expect(prefs).not.toContain('Night Ops AAA');
    expect(prefs).not.toContain('Tactical Amber');
  });

  it('wires the offline in-app User Guide (F1, Help menu, APP_NAME identity)', () => {
    useUiPrefsStore.getState().setHelpOpen(false);
    let prevented = false;
    const handled = handleAppKeyDown({
      key: 'F1',
      ctrlKey: false,
      metaKey: false,
      shiftKey: false,
      altKey: false,
      target: null,
      preventDefault: () => { prevented = true; },
    });
    expect(handled).toBe(true);
    expect(prevented).toBe(true);
    expect(useUiPrefsStore.getState().helpOpen).toBe(true);

    // Escape closes the User Guide
    handleAppKeyDown({
      key: 'Escape',
      ctrlKey: false,
      metaKey: false,
      shiftKey: false,
      altKey: false,
      target: null,
      preventDefault: () => {},
    });
    expect(useUiPrefsStore.getState().helpOpen).toBe(false);

    expect(read('src/ui/components/TitleBar.tsx')).toContain('APP_NAME');
    expect(read('src/ui/components/TitleBar.tsx')).toContain('User Guide');
    expect(read('src/ui/components/viewport/WelcomeOverlay.tsx')).toContain('APP_NAME');
    expect(read('src/ui/components/HelpModal.tsx')).toContain('APP_NAME');
  });
});
