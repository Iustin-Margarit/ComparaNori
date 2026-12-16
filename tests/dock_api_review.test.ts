import { readFileSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import {
  applyLeftColumnConstraints,
  focusDockPanel,
  handleDockContainerLayout,
  MAX_LEFT_SIDEBAR_WIDTH,
  MIN_DB_TREE_HEIGHT,
  MIN_LEFT_SIDEBAR_WIDTH,
  MIN_PROPERTIES_HEIGHT,
  setPinnedLeftSidebarWidth,
  syncPinnedLeftWidthFromLayout,
  getPinnedLeftSidebarWidth,
  leftWidthForContainer,
  handleDockPanelRemoved,
  openCompareOperator,
  openGisOperator,
  openProcessOperator,
  registerDockApi,
  selectWorkbench,
  type DockApiLike,
} from '@ui/dockApi';

interface MockPanel {
  id: string;
  title: string;
  setActive: ReturnType<typeof vi.fn>;
  setTitle: ReturnType<typeof vi.fn>;
  api: { setActive(): void; setTitle(title: string): void };
}

function createMockDockApi(initialIds: string[] = ['viewport', 'workbench']): {
  dock: DockApiLike;
  panels: Map<string, MockPanel>;
  added: string[];
} {
  const panels = new Map<string, MockPanel>();
  const added: string[] = [];

  const makePanel = (id: string, title = id): MockPanel => {
    const setActive = vi.fn();
    const setTitle = vi.fn((next: string) => {
      p.title = next;
    });
    const p: MockPanel = {
      id,
      title,
      setActive,
      setTitle,
      api: { setActive, setTitle },
    };
    return p;
  };

  for (const id of initialIds) panels.set(id, makePanel(id));

  const dock: DockApiLike = {
    getPanel: (id) => panels.get(id),
    addPanel: (opts) => {
      added.push(opts.id);
      const p = makePanel(opts.id, opts.title ?? opts.id);
      panels.set(opts.id, p);
      return p;
    },
  };

  return { dock, panels, added };
}

describe('10.5 review (#7, #11, #13): dockApi workbench routing & circular-import elimination', () => {
  beforeEach(() => {
    useUiPrefsStore.setState({ activeWorkbench: 'inspect', zenMode: false });
  });

  afterEach(() => {
    registerDockApi(null);
    useUiPrefsStore.setState({ activeWorkbench: 'inspect', zenMode: false });
  });

  it('selectWorkbench updates activeWorkbench, exits Zen Mode, activates workbench panel, and updates its Dockview title (#11)', () => {
    const { dock, panels } = createMockDockApi(['viewport', 'workbench']);
    registerDockApi(dock);
    useUiPrefsStore.setState({ activeWorkbench: 'inspect', zenMode: true });

    selectWorkbench('compare');

    expect(useUiPrefsStore.getState().activeWorkbench).toBe('compare');
    expect(useUiPrefsStore.getState().zenMode).toBe(false);
    const wbPanel = panels.get('workbench')!;
    expect(wbPanel.setActive).toHaveBeenCalledTimes(1);
    expect(wbPanel.setTitle).toHaveBeenCalledWith('Align & Compare');
    expect(wbPanel.title).toBe('Align & Compare');
  });

  it('focusDockPanel opens Interactive Tools and Scalar Histogram panels and exits Zen Mode (#7)', () => {
    const { dock, panels, added } = createMockDockApi(['viewport', 'workbench']);
    registerDockApi(dock);
    useUiPrefsStore.setState({ zenMode: true });

    focusDockPanel('tools');
    focusDockPanel('scalarHistogram');

    expect(useUiPrefsStore.getState().zenMode).toBe(false);
    expect(added).toEqual(['tools', 'scalarHistogram']);
    expect(panels.get('tools')?.title).toBe('Tools');
    expect(panels.get('scalarHistogram')?.title).toBe('Histogram');
    expect(panels.get('tools')?.setActive).toHaveBeenCalledTimes(1);
    expect(panels.get('scalarHistogram')?.setActive).toHaveBeenCalledTimes(1);
  });

  it('ActiveToolBar, ScalarRampHud, and InspectorPanel do not import from @ui/App (no circular import, #13)', () => {
    const files = [
      'src/ui/components/viewport/ActiveToolBar.tsx',
      'src/ui/components/viewport/ScalarRampHud.tsx',
      'src/ui/components/InspectorPanel.tsx',
    ];
    for (const rel of files) {
      const src = readFileSync(path.resolve(process.cwd(), rel), 'utf8');
      expect(src).not.toMatch(/from\s+['"]@ui\/App['"]/);
    }
  });

  it('openProcessOperator / openCompareOperator / openGisOperator route to right Operator Dock and select the exact sub-tab', () => {
    const { dock, panels, added } = createMockDockApi(['viewport', 'sceneTree', 'inspector']);
    registerDockApi(dock);

    openProcessOperator('sfcalc');
    expect(useUiPrefsStore.getState().activeWorkbench).toBe('process');
    expect(useUiPrefsStore.getState().processTab).toBe('sfcalc');
    expect(added).toEqual(['workbench']);
    expect(panels.get('workbench')?.title).toBe('Process & DNA');

    openCompareOperator('icp');
    expect(useUiPrefsStore.getState().activeWorkbench).toBe('compare');
    expect(useUiPrefsStore.getState().compareTab).toBe('icp');
    expect(panels.get('workbench')?.title).toBe('Align & Compare');

    openGisOperator('raster');
    expect(useUiPrefsStore.getState().activeWorkbench).toBe('gis');
    expect(useUiPrefsStore.getState().gisTab).toBe('raster');
    expect(panels.get('workbench')?.title).toBe('GIS & Mesh');
  });

  it('opening and closing Scalar Histogram preserves the left DB Tree sidebar width', async () => {
    let leftWidth = 272;
    const setLeftSize = vi.fn(({ width }: { width?: number }) => {
      if (typeof width === 'number') leftWidth = width;
    });
    const panels = new Map<string, ReturnType<DockApiLike['addPanel']>>();
    const make = (_id: string, isLeft = false) => ({
      api: { setActive: vi.fn(), setTitle: vi.fn() },
      group: isLeft
        ? {
            api: {
              get width() {
                return leftWidth;
              },
              setSize: setLeftSize,
            },
          }
        : undefined,
    });
    panels.set('viewport', make('viewport'));
    panels.set('sceneTree', make('sceneTree', true));
    panels.set('inspector', make('inspector', true));

    const dock: DockApiLike = {
      getPanel: (id) => panels.get(id),
      addPanel: (opts) => {
        // Simulate Dockview shrinking left sidebar slightly on add
        leftWidth = 240;
        const p = make(opts.id);
        panels.set(opts.id, p);
        return p;
      },
    };
    registerDockApi(dock);

    focusDockPanel('scalarHistogram');
    await Promise.resolve();
    expect(leftWidth).toBe(272);

    // Simulate Dockview closing Scalar Histogram and redistributing freed space into the left sidebar
    panels.delete('scalarHistogram');
    leftWidth = 680;
    handleDockPanelRemoved(dock, 'scalarHistogram');
    await Promise.resolve();
    expect(leftWidth).toBe(272);
    expect(setLeftSize).toHaveBeenCalledWith({ width: 272 });
  });

  it('10.12 P2-4/P2-6: left column gets real min/max width and min heights', () => {
    const treeConstraints = vi.fn();
    const propsConstraints = vi.fn();
    const dock: DockApiLike = {
      getPanel: (id) =>
        id === 'sceneTree'
          ? { api: { setActive: vi.fn(), setTitle: vi.fn() }, group: { api: { setConstraints: treeConstraints } } }
          : id === 'inspector'
            ? { api: { setActive: vi.fn(), setTitle: vi.fn() }, group: { api: { setConstraints: propsConstraints } } }
            : undefined,
      addPanel: () => {
        throw new Error('unused');
      },
    };
    applyLeftColumnConstraints(dock);
    expect(treeConstraints).toHaveBeenCalledWith({
      minimumWidth: MIN_LEFT_SIDEBAR_WIDTH,
      maximumWidth: MAX_LEFT_SIDEBAR_WIDTH,
      minimumHeight: MIN_DB_TREE_HEIGHT,
    });
    expect(propsConstraints).toHaveBeenCalledWith({
      minimumWidth: MIN_LEFT_SIDEBAR_WIDTH,
      maximumWidth: MAX_LEFT_SIDEBAR_WIDTH,
      minimumHeight: MIN_PROPERTIES_HEIGHT,
    });
  });

  it('10.12 P2-4: a window resize gives the left column its pinned width back, a splitter drag re-pins', async () => {
    let leftWidth = 272;
    const setSize = vi.fn(({ width }: { width?: number }) => {
      if (typeof width === 'number') leftWidth = width;
    });
    const left = {
      api: { setActive: vi.fn(), setTitle: vi.fn() },
      group: {
        api: {
          get width() {
            return leftWidth;
          },
          setSize,
        },
      },
    };
    const dock: DockApiLike = {
      getPanel: (id) => (id === 'sceneTree' ? left : undefined),
      addPanel: () => {
        throw new Error('unused');
      },
    };
    registerDockApi(dock);
    setPinnedLeftSidebarWidth(272);

    // First layout only records the container width.
    expect(handleDockContainerLayout(dock, 1600)).toBe(false);

    // Window narrows to 1024: Dockview scaled the column proportionally to 183 px.
    leftWidth = 183;
    expect(handleDockContainerLayout(dock, 1024)).toBe(true);
    expect(leftWidth).toBe(272);
    // The transient width must not re-pin while the fix-up is in flight.
    leftWidth = 183;
    syncPinnedLeftWidthFromLayout(dock);
    expect(getPinnedLeftSidebarWidth()).toBe(272);
    await Promise.resolve();
    expect(leftWidth).toBe(272);

    // Same container width = an ordinary layout change (user drag): it re-pins.
    leftWidth = 330;
    expect(handleDockContainerLayout(dock, 1024)).toBe(false);
    syncPinnedLeftWidthFromLayout(dock);
    expect(getPinnedLeftSidebarWidth()).toBe(330);
    setPinnedLeftSidebarWidth(272);
  });

  it('10.12 P2-4: a wide pin is capped at 40% of a narrow window but kept for wider windows', async () => {
    let leftWidth = 470;
    const left = {
      api: { setActive: vi.fn(), setTitle: vi.fn() },
      group: {
        api: {
          get width() {
            return leftWidth;
          },
          setSize: ({ width }: { width?: number }) => {
            if (typeof width === 'number') leftWidth = width;
          },
        },
      },
    };
    const dock: DockApiLike = {
      getPanel: (id) => (id === 'sceneTree' ? left : undefined),
      addPanel: () => {
        throw new Error('unused');
      },
    };
    registerDockApi(dock);
    setPinnedLeftSidebarWidth(470);
    expect(leftWidthForContainer(1024)).toBe(410);
    expect(leftWidthForContainer(400)).toBe(MIN_LEFT_SIDEBAR_WIDTH);

    handleDockContainerLayout(dock, 1600);
    expect(handleDockContainerLayout(dock, 1024)).toBe(true);
    await Promise.resolve();
    expect(leftWidth).toBe(410);
    // An unrelated layout change at the capped width must not overwrite the 470 px pin.
    syncPinnedLeftWidthFromLayout(dock);
    expect(getPinnedLeftSidebarWidth()).toBe(470);

    expect(handleDockContainerLayout(dock, 1600)).toBe(true);
    await Promise.resolve();
    expect(leftWidth).toBe(470);
    setPinnedLeftSidebarWidth(272);
  });
});
