/**
 * 10.13: Lab 1 parity with CloudCompare (target .txt files + two scans).
 * L1 distinct cloud colours, L2 target markers, L3 labels follow a baked alignment (and undo),
 * L4 the colour-ramp HUD names the field it shows.
 */
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { targetMarkersOf, useSceneStore } from '@ui/stores/sceneStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { commitCloudEdit, setRestoreCloudVersion } from '@ui/actions/cloudEdits';
import { DISTINCT_CLOUD_COLORS, toggleDistinctCloudColorsAction } from '@ui/actions/workspaceActions';
import { scalarHudTitle } from '@ui/components/histogramBinding';
import type { CloudSummary, LabeledPoint, OctreeMeta } from '@shared/ipc';

function meta(octreeId: number, opts: Partial<OctreeMeta> = {}): OctreeMeta {
  return {
    octreeId,
    name: `oct${octreeId}`,
    sourcePath: '',
    totalPoints: 5,
    nodeCount: 1,
    maxDepth: 0,
    payloadBytes: 100,
    localBounds: { minX: 0, minY: 0, minZ: 0, maxX: 1, maxY: 1, maxZ: 1, valid: true },
    rootSize: 1,
    scalarMin: 0,
    scalarMax: 1,
    hasRgb: false,
    hasIntensity: false,
    isMmapBacked: false,
    globalShift: [0, 0, 0],
    nodes: [],
    ...opts,
  };
}

function summary(id: number, version: number): CloudSummary {
  return { id, version, name: `c${id}`, scalarFieldNames: [], pointCount: 5, hasLabels: true } as unknown as CloudSummary;
}

const sw1Labels: LabeledPoint[] = [
  { label: '7', x: 1.29, y: 1.569, z: 0.654 },
  { label: '8', x: 2.305, y: -4.036, z: 1.217 },
];

const scene = () => useSceneStore.getState();
const history = () => useHistoryStore.getState();
const flush = () => new Promise((r) => setTimeout(r, 0));

beforeEach(() => {
  scene().resetStore();
  history().clear();
  setRestoreCloudVersion(async (cloudId, version) => summary(cloudId, version));
});
afterEach(() => {
  setRestoreCloudVersion(null);
  scene().resetStore();
});

function addCloud(name: string, cloudId: number, labels: LabeledPoint[] = [], m: OctreeMeta = meta(cloudId * 10)) {
  return scene().addPointCloudEntity({
    name,
    cloudId,
    octreeMeta: m,
    cloudSummary: summary(cloudId, 1),
    labels,
    recordUndo: false,
  });
}

describe('10.13 L4: the colour-ramp HUD names the field it shows', () => {
  it('scalar on a cloud without intensity is Z; with intensity it is INTENSITY', () => {
    const base = { id: 'a', display: { colorMode: 'scalar' as const, scalarDisplayMin: 0, scalarDisplayMax: 1 } };
    expect(scalarHudTitle({ ...base, octreeMeta: { hasIntensity: false, hasRgb: false } })).toBe('Z (M)');
    expect(scalarHudTitle({ ...base, octreeMeta: { hasIntensity: true, hasRgb: false } })).toBe('INTENSITY');
    expect(
      scalarHudTitle({ ...base, display: { ...base.display, colorMode: 'auto' }, octreeMeta: { hasIntensity: false, hasRgb: false } })
    ).toBe('Z (M)');
    expect(
      scalarHudTitle({ ...base, display: { ...base.display, colorMode: 'elevation' }, octreeMeta: { hasIntensity: true, hasRgb: false } })
    ).toBe('Z (M)');
  });
});

describe('10.13 L2: target markers', () => {
  it('places labels in the scene frame (global − shift, then the entity transform)', () => {
    const id = addCloud('sw1-pc', 1, [{ label: 'T1', x: 1000.5, y: 2000, z: 3 }], meta(10, { globalShift: [1000, 2000, 0] }));
    scene().applyMatrixTransform(id, [1, 0, 0, 10, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    const [mk] = targetMarkersOf(scene().entities, [1000, 2000, 0]);
    expect(mk.label).toBe('T1');
    // local (0.5, 0, 3), moved +10 in x, scene origin equals the shift.
    expect(mk.world[0]).toBeCloseTo(10.5, 9);
    expect(mk.world[1]).toBeCloseTo(0, 9);
    expect(mk.world[2]).toBeCloseTo(3, 9);
  });

  it('skips hidden clouds and clouds with too many labels, and uses a solid colour when shown', () => {
    const a = addCloud('a', 1, sw1Labels);
    const b = addCloud('b', 2, sw1Labels);
    scene().toggleVisibility(b);
    expect(targetMarkersOf(scene().entities, null).map((m) => m.entityId)).toEqual([a, a]);
    expect(targetMarkersOf(scene().entities, null, 1)).toEqual([]);
    scene().updateCloudDisplay(a, { colorMode: 'uniform', uniformColor: [1, 0, 0] });
    expect(targetMarkersOf(scene().entities, null)[0].color).toEqual([1, 0, 0]);
  });
});

describe('10.13 L3: labels follow a baked alignment and its undo', () => {
  it('commitCloudEdit swaps the labels with the version, undo / redo swap them back', async () => {
    const id = addCloud('sw2-pc', 2, sw1Labels);
    const moved = sw1Labels.map((l) => ({ ...l, x: l.x + 5 }));
    expect(commitCloudEdit(id, 'Align sw2-pc', { cloudSummary: summary(2, 2), labels: moved })).toBe(true);
    expect(scene().entities[id].labels[0].x).toBeCloseTo(6.29, 9);
    history().undo();
    await flush();
    expect(scene().entities[id].labels[0].x).toBeCloseTo(1.29, 9);
    history().redo();
    await flush();
    expect(scene().entities[id].labels[0].x).toBeCloseTo(6.29, 9);
  });
});

describe('10.13 L1: colour clouds differently', () => {
  it('gives each visible cloud its own solid colour in one undo step, and the next click restores', () => {
    const a = addCloud('sw1', 1);
    const b = addCloud('sw2', 2);
    const before = scene().entities[a].display.colorMode;
    toggleDistinctCloudColorsAction();
    const da = scene().entities[a].display;
    const db = scene().entities[b].display;
    expect(da.colorMode).toBe('uniform');
    expect(db.colorMode).toBe('uniform');
    expect(da.uniformColor).toEqual([...DISTINCT_CLOUD_COLORS[0]]);
    expect(db.uniformColor).toEqual([...DISTINCT_CLOUD_COLORS[1]]);
    expect(history().undoStack.length).toBe(1);

    toggleDistinctCloudColorsAction(); // restore
    expect(scene().entities[a].display.colorMode).toBe(before);
    expect(history().undoStack.length).toBe(2);
  });

  it('after an undo of the colouring, the next click colours again instead of "restoring"', () => {
    const a = addCloud('sw1', 1);
    addCloud('sw2', 2);
    toggleDistinctCloudColorsAction();
    history().undo();
    expect(scene().entities[a].display.colorMode).not.toBe('uniform');
    toggleDistinctCloudColorsAction();
    expect(scene().entities[a].display.colorMode).toBe('uniform');
  });
});

describe('10.13 L3 follow-up: the alignment result outlives the Align panel', () => {
  it('lives in a store; a cloud counts as moved only while it shows the version the move made', async () => {
    const { useAlignResultStore, isAlignApplied } = await import('@ui/stores/alignResultStore');
    const res = { ok: true, error: '', transform: [], scale: 1, rms: 0.000571, pairCount: 5, residuals: [], report: '', elapsedMs: 1 };
    useAlignResultStore.getState().setResult(res, { refTargetId: 'e1', aliTargetId: 'e2' }, { e2: 4 });
    useAlignResultStore.getState().markApplied('e4', 7);
    const st = useAlignResultStore.getState();
    expect(st.result?.rms).toBe(0.000571);
    expect(st.refTargetId).toBe('e1');
    expect(isAlignApplied(st.applied, 'e4', 7)).toBe(true);
    // Undo shows the version before the move: the cloud is offered again. Redo hides it again.
    expect(isAlignApplied(st.applied, 'e4', 6)).toBe(false);
    expect(isAlignApplied(st.applied, 'e3', 7)).toBe(false);
    // The panel source reads it from the store, not from component state.
    const { readFileSync } = await import('node:fs');
    const src = readFileSync('src/ui/components/RegistrationComparePanel.tsx', 'utf8');
    expect(src).not.toMatch(/useState<PointPairAlignResult/);
    expect(src).toMatch(/useAlignResultStore\(\(s\) => s\.result\)/);
  });

  it('matches a target file to its scan by name, never to the other scan', async () => {
    const { scanForTargets } = await import('@ui/stores/alignResultStore');
    const clouds = [
      { id: 'a', name: 'sw1' },
      { id: 'b', name: 'sw2' },
      { id: 'c', name: 'sw2-pc' },
      { id: 'd', name: 'sw12' },
    ];
    expect(scanForTargets('sw2-pc', clouds, 'c')).toBe('b');
    expect(scanForTargets('sw1-pc', clouds)).toBe('a');
    expect(scanForTargets('SW1_targets.txt', clouds)).toBe('a');
    expect(scanForTargets('sw12 pc', clouds)).toBe('d');
    expect(scanForTargets('targets', clouds)).toBe('');
    expect(scanForTargets('sw2', clouds)).toBe('');
  });
});

describe('10.13 follow-up: a modal closes only on a press-and-release outside it', () => {
  it('ignores a text selection that ends over the backdrop', async () => {
    const { backdropDismissProps } = await import('@ui/components/ui/backdropDismiss');
    let closed = 0;
    const p = backdropDismissProps(() => closed++);
    const backdrop = {};
    const field = {};
    const ev = (target: object) => ({ target, currentTarget: backdrop }) as unknown as React.MouseEvent;
    // Drag-select in the matrix field, release over the backdrop: the browser fires click on the backdrop.
    p.onMouseDown(ev(field));
    p.onClick(ev(backdrop));
    expect(closed).toBe(0);
    // A real click outside closes.
    p.onMouseDown(ev(backdrop));
    p.onClick(ev(backdrop));
    expect(closed).toBe(1);
    // Press outside, release inside: no close.
    p.onMouseDown(ev(backdrop));
    p.onClick(ev(field));
    expect(closed).toBe(1);
    const { readFileSync } = await import('node:fs');
    for (const f of ['TransformModal', 'SettingsModal', 'CommandPalette']) {
      expect(readFileSync(`src/ui/components/${f}.tsx`, 'utf8')).toMatch(/backdropDismissProps\(/);
    }
  });
});

describe('10.13 follow-up 3: any cloud can take the result, either direction', () => {
  it('the inverse of the lab result moves the reference side back onto the aligned side', async () => {
    const { invertAffineMat4 } = await import('@ui/stores/sceneStore');
    // sw2 -> sw1 result of the lab (numpy reference).
    const T = [
      0.003423, -0.999856, 0.016635, -1.183884, 0.99999, 0.003472, 0.002889, -5.55467, -0.002946, 0.016625,
      0.999857, 0.046837, 0, 0, 0, 1,
    ];
    const inv = invertAffineMat4(T)!;
    const apply = (m: number[], p: number[]) => [0, 1, 2].map((r) => m[r * 4] * p[0] + m[r * 4 + 1] * p[1] + m[r * 4 + 2] * p[2] + m[r * 4 + 3]);
    const p = [12.5, -3.25, 1.75];
    const back = apply(inv, apply(T, p));
    back.forEach((v, i) => expect(v).toBeCloseTo(p[i], 5));
  });

  it('the panel offers every unmoved cloud, defaults the reference side to the inverse, and can swap roles', async () => {
    const { readFileSync } = await import('node:fs');
    const src = readFileSync('src/ui/components/RegistrationComparePanel.tsx', 'utf8');
    expect(src).toMatch(/const applyChoices = cloudEntities\.filter\(\(c\) => !isApplied\(c\.id\)\)/);
    expect(src).not.toMatch(/reference: stays put/);
    expect(src).toMatch(/applyInverse \?\? isRefSide\(effectiveApplyTo\)/);
    expect(src).toMatch(/invertAffineMat4\(alignResult\.transform\)/);
    expect(src).toMatch(/Swap Ref \/ Aligned/);
    // Once a scan moved, the other one is never pre-selected (that would undo the alignment).
    expect(src).toMatch(/!scanAlreadyMoved && isApplyChoice\(resultAliScan\)/);
    expect(src).toMatch(/entities\[swap \? effectiveAliTarget : effectiveRefTarget\]/);
  });
});

describe('10.13 follow-up 4: a second Auto-Match keeps the real result', () => {
  it('reuses the stored result when the same targets are already aligned, and Ctrl+T can load it', async () => {
    const { readFileSync } = await import('node:fs');
    const panel = readFileSync('src/ui/components/RegistrationComparePanel.tsx', 'utf8');
    // The guard runs before the solve, and hands a newly chosen scan the stored result.
    const guard = panel.indexOf('isApplied(alignAliTargetId) &&');
    const solve = panel.indexOf('alignByTargetLabels(');
    expect(guard).toBeGreaterThan(0);
    expect(guard).toBeLessThan(solve);
    expect(panel).toMatch(/await applyAlignResultTo\(scanEnt\.id, isRefSide\(scanEnt\.id\)\)/);
    const modal = readFileSync('src/ui/components/TransformModal.tsx', 'utf8');
    expect(modal).toMatch(/setMatrixText\(formatMatrix4Text\(lastAlign\.transform\)\)/);
  });
});

describe('10.13 follow-up 5: Ctrl+T with the alignment matrix counts as applying it', () => {
  it('recognises the result after a 6-decimal text round trip, and nothing else', async () => {
    const { isAlignTransform } = await import('@ui/stores/alignResultStore');
    const { formatMatrix4Text, parseMatrix4Text } = await import('@ui/stores/sceneStore');
    const T = [
      0.0034231234, -0.9998561234, 0.016635, -1.1838841, 0.99999, 0.003472, 0.002889, -5.5546701, -0.002946, 0.016625,
      0.999857, 0.046837, 0, 0, 0, 1,
    ];
    const res = { ok: true, error: '', transform: T, scale: 1, rms: 0.000571, pairCount: 5, residuals: [], report: '', elapsedMs: 1 };
    expect(isAlignTransform(parseMatrix4Text(formatMatrix4Text(T)), res)).toBe(true);
    const ident = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    expect(isAlignTransform(ident, res)).toBe(false);
    expect(isAlignTransform(parseMatrix4Text(formatMatrix4Text(T)), { ...res, ok: false })).toBe(false);
    const { readFileSync } = await import('node:fs');
    expect(readFileSync('src/ui/components/TransformModal.tsx', 'utf8')).toMatch(/if \(isAlignResult && v !== undefined\) alignStore\.markApplied/);
  });
});

describe('10.13 follow-up 6: Swap Ref / Aligned after an alignment aligns the other way', () => {
  it('records the direction of every move, and a new result forgets the old directions', async () => {
    const { useAlignResultStore } = await import('@ui/stores/alignResultStore');
    const res = { ok: true, error: '', transform: [], scale: 1, rms: 0.000571, pairCount: 5, residuals: [], report: '', elapsedMs: 1 };
    useAlignResultStore.getState().setResult(res, { refTargetId: 'e1', aliTargetId: 'e2' }, { e2: 4 });
    useAlignResultStore.getState().markApplied('e4', 7, true);
    useAlignResultStore.getState().markApplied('e5', 3);
    let st = useAlignResultStore.getState();
    expect(st.inverted.e4).toBe(true);
    expect(st.inverted.e5).toBe(false);
    expect(st.inverted.e2).toBeUndefined(); // moved by the solve itself: forward
    useAlignResultStore.getState().setResult(res, { refTargetId: 'e2', aliTargetId: 'e1' });
    st = useAlignResultStore.getState();
    expect(st.inverted).toEqual({});
    const { readFileSync } = await import('node:fs');
    expect(readFileSync('src/ui/components/TransformModal.tsx', 'utf8')).toMatch(
      /alignStore\.markApplied\(ent\.id, v, applyInverse\)/
    );
  });

  it('moves the previous result back before solving with the swapped roles, instead of applying the inverse', async () => {
    const { readFileSync } = await import('node:fs');
    const panel = readFileSync('src/ui/components/RegistrationComparePanel.tsx', 'utf8');
    const swapBranch = panel.indexOf('if (scanEnt && !isApplied(scanEnt.id) && (isRefSide(scanEnt.id) || scanAlreadyMoved))');
    const applyBranch = panel.indexOf('await applyAlignResultTo(scanEnt.id, isRefSide(scanEnt.id))');
    expect(swapBranch).toBeGreaterThan(0);
    expect(swapBranch).toBeLessThan(applyBranch);
    const branch = panel.slice(swapBranch, applyBranch);
    expect(branch.indexOf('await revertAlignResult()')).toBeLessThan(branch.indexOf('await solveTargetIdAlign(scanEnt)'));
    // The move back is the opposite of each recorded move: forward -> inverse matrix, inverse -> forward.
    expect(panel).toMatch(/const mat = st\.inverted\[id\] \? st\.result\.transform : inverseMat;/);
    // And it is an ordinary undoable edit per cloud.
    expect(panel).toMatch(/refreshCloudAfterNativeEdit\(id, updated, undefined, `Align \$\{ent\.name\} \(move back\)`\)/);
  });
});
