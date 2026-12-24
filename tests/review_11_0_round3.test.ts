/**
 * 11.0 review round 3: S-01..S-03 on the Align swap, and the
 * hands-on findings U-01..U-10.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { readFileSync } from 'node:fs';
import { useHistoryStore } from '../src/ui/stores/historyStore';
import { resolveVolumePair } from '../src/ui/components/pairPicker';
import { useSceneStore } from '../src/ui/stores/sceneStore';
import {
  isAlignApplied,
  restoreAlignResult,
  snapshotAlignResult,
  useAlignResultStore,
} from '../src/ui/stores/alignResultStore';
import {
  carriedScalarField,
  displayModeForField,
  displayedHistogramField,
  scalarHudTitle,
} from '../src/ui/components/histogramBinding';

const src = (p: string) => readFileSync(p, 'utf8');

describe('S-02: undo groups', () => {
  afterEach(() => useHistoryStore.getState().clear());

  it('folds the steps of one action into one undo step, undone in reverse and redone in order', () => {
    const h = useHistoryStore.getState();
    const log: string[] = [];
    const step = (n: string) => ({ label: n, execute: () => log.push(`do ${n}`), undo: () => log.push(`undo ${n}`) });
    h.executeCommand(step('before'));
    const start = h.beginGroup();
    h.executeCommand(step('a'));
    const inner = h.beginGroup(); // nested groups fold only once, at the outermost end
    h.executeCommand(step('b'));
    h.endGroup(inner, 'inner');
    h.executeCommand(step('c'));
    h.endGroup(start, 'Align');
    const st = useHistoryStore.getState();
    expect(st.undoStack.map((c) => c.label)).toEqual(['before', 'Align']);
    log.length = 0;
    st.undo();
    expect(log).toEqual(['undo c', 'undo b', 'undo a']);
    log.length = 0;
    useHistoryStore.getState().redo();
    expect(log).toEqual(['do a', 'do b', 'do c']);
  });

  it('a group with one step or none leaves the history as it is', () => {
    const h = useHistoryStore.getState();
    let start = h.beginGroup();
    h.endGroup(start, 'empty');
    expect(useHistoryStore.getState().undoStack).toHaveLength(0);
    start = h.beginGroup();
    h.executeCommand({ label: 'only', execute: () => {}, undo: () => {} });
    h.endGroup(start, 'one');
    expect(useHistoryStore.getState().undoStack.map((c) => c.label)).toEqual(['only']);
  });

  it('keeps every child native object and version retained', () => {
    const h = useHistoryStore.getState();
    const start = h.beginGroup();
    h.executeCommand({ label: 'x', execute: () => {}, undo: () => {}, retains: () => [{ id: 'e1', cloudId: 1, octreeMeta: null }] });
    h.executeCommand({ label: 'y', execute: () => {}, undo: () => {}, retainsVersions: () => [{ id: 'e2', cloudId: 2, version: 3 }] });
    h.endGroup(start, 'g');
    const cmd = useHistoryStore.getState().undoStack[0];
    expect(cmd.retains?.().map((r) => r.id)).toEqual(['e1']);
    expect(cmd.retainsVersions?.().map((r) => r.version)).toEqual([3]);
  });

  it('the Align panel groups each action and records the result state in the same step', () => {
    const panel = src('src/ui/components/RegistrationComparePanel.tsx');
    expect(panel).toMatch(/const runTargetIdAutoAlign = \(\) => withAlignUndoGroup\(/);
    expect(panel).toMatch(/withAlignUndoGroup\(`Apply alignment to/);
    expect(panel).toMatch(/undo: \(\) => restoreAlignResult\(before\)/);
  });

  it('the alignment result state round-trips through a snapshot', () => {
    const res = { ok: true, error: '', transform: [], scale: 1, rms: 1, pairCount: 3, residuals: [], report: '', elapsedMs: 1 };
    useAlignResultStore.getState().setResult(res, { refTargetId: 'r', aliTargetId: 'a' }, { a: 2 });
    const snap = snapshotAlignResult();
    useAlignResultStore.getState().setResult(null);
    restoreAlignResult(snap);
    const st = useAlignResultStore.getState();
    expect(st.result?.rms).toBe(1);
    expect(isAlignApplied(st.applied, 'a', 2)).toBe(true);
  });
});

describe('S-01 / S-03 / U-03: align edge cases', () => {
  it('S-01: swapping to the aligned-side scan after the other scan moved also moves back first', () => {
    expect(src('src/ui/components/RegistrationComparePanel.tsx')).toMatch(
      /if \(scanEnt && !isApplied\(scanEnt\.id\) && \(isRefSide\(scanEnt\.id\) \|\| scanAlreadyMoved\)\)/
    );
  });

  it('S-03: moving a cloud back with Ctrl+T forgets the move instead of recording the other direction', () => {
    useAlignResultStore.getState().markApplied('e9', 4, false);
    useAlignResultStore.getState().forgetApplied('e9');
    const st = useAlignResultStore.getState();
    expect('e9' in st.applied).toBe(false);
    expect('e9' in st.inverted).toBe(false);
    const modal = src('src/ui/components/TransformModal.tsx');
    expect(modal).toMatch(/Boolean\(st\.inverted\[ent\.id\]\) !== applyInverse/);
    expect(modal).toMatch(/if \(undoesMove\) alignStore\.forgetApplied\(ent\.id\)/);
  });

  it('U-03: a result whose target clouds are both gone is not offered', () => {
    expect(src('src/ui/components/RegistrationComparePanel.tsx')).toMatch(
      /storedAlignResult && \(entities\[alignRefTargetId\] \|\| entities\[alignAliTargetId\]\) \? storedAlignResult : null/
    );
  });
});

describe('U-01 / U-05: the cloud is coloured by the field the user computed', () => {
  const cloud = (colorMode: 'scalar' | 'elevation' | 'auto' | 'rgb', scalarName?: string) => ({
    id: 'c',
    display: { colorMode, scalarDisplayMin: 0, scalarDisplayMax: 1 },
    octreeMeta: { hasIntensity: true, hasRgb: false, scalarName },
  });

  it('names what the tiles carry, and the HUD says it', () => {
    expect(carriedScalarField(cloud('scalar').octreeMeta)).toBe('Intensity');
    expect(carriedScalarField({ hasIntensity: false, hasRgb: false })).toBe('Z');
    expect(displayedHistogramField(cloud('scalar', 'C2C_Distance'))).toBe('C2C_Distance');
    expect(scalarHudTitle(cloud('scalar', 'C2C_Distance'))).toBe('C2C_DISTANCE');
    expect(scalarHudTitle(cloud('scalar', 'Intensity'))).toBe('INTENSITY');
    expect(scalarHudTitle(cloud('elevation', 'C2C_Distance'))).toBe('Z (M)');
    expect(displayModeForField('C2C_Distance', cloud('scalar', 'C2C_Distance'))).toBe('scalar');
    expect(displayModeForField('Intensity', cloud('scalar', 'C2C_Distance'))).toBe(null);
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    useSceneStore.setState({ entities: {}, rootOrder: [], selectedIds: [], logs: [] });
  });

  const baseMeta = {
    octreeId: 1, name: 'o', sourcePath: '', totalPoints: 10, nodeCount: 1, maxDepth: 1, payloadBytes: 0,
    localBounds: { minX: 0, minY: 0, minZ: 2, maxX: 1, maxY: 1, maxZ: 5, valid: true }, rootSize: 1,
    scalarMin: 100, scalarMax: 900, hasRgb: true, hasIntensity: true, scalarName: 'Intensity',
    isMmapBacked: false, globalShift: [0, 0, 0] as [number, number, number], nodes: [],
  };
  const summary = { scalarFieldNames: ['C2C_Distance'], hasIntensity: true, version: 2 };

  function mountCloud() {
    useSceneStore.setState({
      entities: {
        c: {
          id: 'c', kind: 'pointcloud', name: 'scan', parentId: null, visible: true, expanded: true, cloudId: 5,
          octreeMeta: baseMeta, cloudSummary: summary, labels: [],
          transform: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
          display: { colorMode: 'rgb', colorRamp: 'bgyr', scalarDisplayMin: 0, scalarDisplayMax: 1, hideOutsideScalarRange: false, uniformColor: [1, 1, 1] },
        },
      } as never,
      rootOrder: ['c'],
      selectedIds: ['c'],
    });
  }

  it('showing a field the tiles do not carry rebuilds them with it and colours by its range', async () => {
    const buildOctree = vi.fn(async () => ({ meta: { ...baseMeta, octreeId: 2, scalarName: 'C2C_Distance', scalarMin: 0, scalarMax: 0.5 }, elapsedMs: 3 }));
    vi.stubGlobal('window', { cnori: { buildOctree, bindNextCall: vi.fn() } });
    mountCloud();
    const { showScalarFieldAction, showableScalarFields } = await import('../src/ui/actions/workspaceActions');
    expect(showableScalarFields(summary as never)).toEqual(['Intensity', 'C2C_Distance', 'Z']);
    expect(await showScalarFieldAction('c', 'C2C_Distance')).toBe(true);
    expect(buildOctree).toHaveBeenCalledWith(5, { scalarField: 'C2C_Distance' });
    const e = useSceneStore.getState().entities.c;
    expect(e.octreeMeta?.scalarName).toBe('C2C_Distance');
    expect(e.display.colorMode).toBe('scalar');
    expect(e.display.scalarDisplayMax).toBe(0.5);
    // Z needs no rebuild; a field the cloud lacks is refused.
    buildOctree.mockClear();
    expect(await showScalarFieldAction('c', 'Z')).toBe(true);
    expect(useSceneStore.getState().entities.c.display.colorMode).toBe('elevation');
    expect(await showScalarFieldAction('c', 'Nope')).toBe(false);
    expect(buildOctree).not.toHaveBeenCalled();
  });

  it('C2C / C2M / M3C2 build the new octree with the computed field; later edits keep the shown field', () => {
    const ws = src('src/ui/actions/workspaceActions.ts');
    // The kept field and the rebuild itself are covered by tests/field_edits_bl112.test.ts.
    expect(ws).toMatch(/activateScalarField \?\? keptScalarField\(ent, updatedSummary\)/);
    expect(src('src/ui/actions/compareActions.ts').match(/res\.primaryScalarField/g)?.length).toBe(3);
  });

  it('Properties has a scalar field picker; Hide Outside Range shows the field first (U-05)', () => {
    expect(src('src/ui/components/InspectorPanel.tsx')).toMatch(/aria-label="Scalar field shown on the cloud"/);
    const hist = src('src/ui/components/ScalarHistogramPanel.tsx');
    expect(hist).toMatch(/await showScalarFieldAction\(selectedCloud\.id, activeField/);
    expect(hist).not.toMatch(/disabled=\{!linked\}/);
  });
});

describe('U-02 / U-06 / U-07 / U-09 / U-10', () => {
  it('U-02: every rendered frame can publish its counts', () => {
    expect(src('src/engine/viewportEngine.ts')).toMatch(/this\.onFrameStats\?\.\(this\.lastStats\)/);
    expect(src('src/ui/components/ViewportPanel.tsx')).toMatch(/engine\.onFrameStats = /);
  });

  it('U-06: the DB Tree scrolls a newly selected row into view', () => {
    const tree = src('src/ui/components/SceneTreePanel.tsx');
    expect(tree).toMatch(/data-entity-id=\{ent\.id\}/);
    expect(tree).toMatch(/scrollIntoView\?\.\(\{ block: 'nearest' \}\)/);
  });

  it('U-07: RANSAC shapes go into one group, in one undo step, with the source still selected', () => {
    const r = src('src/ui/actions/reconActions.ts');
    expect(r).toMatch(/createGroup\(`\$\{src\.name\}_RANSAC_Shapes`, shapeIds\)/);
    expect(r).toMatch(/runInUndoGroup\(`RANSAC \$\{src\.name\}`/);
    expect(r).toMatch(/selectEntity\(src\.id, false\)/);
  });

  it('U-09: operators that add a result and hide the source are one undo step', () => {
    const ws = src('src/ui/actions/workspaceActions.ts');
    for (const label of [
      'Filter by scalar', 'Clip box', 'Segment', 'Subsample',
      'Outlier filter', 'Connected components', 'Region growing',
    ]) {
      expect(ws).toMatch(new RegExp(`runInUndoGroup\\('${label}'`));
    }
  });

  it('U-10: wording, welcome formats, ICP matrix, volume defaults', () => {
    for (const f of ['src/ui/stores/activeTarget.ts', 'src/ui/components/InspectorPanel.tsx', 'src/ui/actions/reconActions.ts']) {
      expect(src(f)).not.toMatch(/in the Scene Tree/);
    }
    const welcome = src('src/ui/components/viewport/WelcomeOverlay.tsx');
    expect(welcome).toMatch(/XYZ\/CSV/);
    expect(welcome).toMatch(/STL/);
    expect(src('src/ui/components/RegistrationComparePanel.tsx')).toMatch(/formatMatrix4Text\(icpResult\.transform\)/);
    const clouds = [{ id: 'a', name: 'site' }, { id: 'b', name: 'site_Ground' }];
    expect(resolveVolumePair(clouds, { ground: '', ceil: '' })).toEqual({ ground: 'b', ceil: 'a' });
  });
});
