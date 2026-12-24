/** Phase 8.2: from text to steps, advice on settings, and what an AI server is told and allowed to answer. */
import { describe, expect, it } from 'vitest';
import { adviseRecipe, alignmentAdvice, applyAdvice, type CloudFacts } from '@shared/assistant/advice';
import { compileRequest, labelNames, type RequestScene } from '@shared/assistant/compile';
import { correctionRequest, modelRequest, parseModelAnswer } from '@shared/assistant/model';
import { PIPE_OPS, makeStep, parseRecipe, serializeRecipe, stepProblem } from '@shared/pipeline/recipe';

const scene: RequestScene = {
  clouds: [
    { id: 'A', name: 'Scan A.laz', fields: ['Z', 'Intensity'] },
    { id: 'B', name: 'Scan B', fields: ['Z'] },
  ],
  meshes: [{ id: 'M', name: 'dam.obj' }],
};
const compile = (text: string) => compileRequest(text, scene);
const ops = (text: string) => compile(text).steps.map((s) => s.op).join(' ');

describe('8.2 text to steps', () => {
  it.each([
    ['Clean noise, classify ground, align Scan B to Scan A via ICP, compute C2C distance', 'noise ground icp c2c'],
    ['Curăță zgomotul, clasifică solul, aliniază Scan B la Scan A prin ICP și calculează distanța C2C', 'noise ground icp c2c'],
    ['curata zgomotul si calculeaza normalele', 'noise normals'],
    ['Rărește la 5 cm, elimină zgomotul și salvează ca LAZ', 'subsample noise export'],
    ['save as xyz, but first remove outliers', 'noise export'],
    ['Compute normals but do not remove noise', 'normals'],
    ['Compara B cu A folosind M3C2', 'm3c2'],
    ['Distance from Scan A to dam', 'c2m'],
  ])('%s', (text, expected) => {
    const res = compile(text);
    expect(res.steps.map((s) => s.op).join(' ')).toBe(expected);
    expect(res.notUnderstood).toEqual([]);
    // Always a recipe the panel can show, save and open again.
    for (const s of res.steps) expect(stepProblem(s, { cloud: true, mesh: true })).toBeNull();
    expect(parseRecipe(serializeRecipe({ name: 'x', description: '', steps: res.steps })).steps.map((s) => s.params)).toEqual(res.steps.map((s) => s.params));
  });

  it('the order the steps run in is the order that was meant, not always the order written', () => {
    expect(ops('First remove noise, then align B to A')).toBe('noise icp');
    expect(ops('align B to A after removing noise')).toBe('noise icp');
  });

  it('finds which cloud is changed and which is the reference, in both languages', () => {
    for (const text of ['align Scan B to Scan A', 'aliniază Scan B la Scan A', 'align B to A']) {
      expect(compile(text)).toMatchObject({ inputId: 'B', refCloudId: 'A', refMeshId: null });
    }
    expect(compile('Distance from Scan A to dam')).toMatchObject({ inputId: 'A', refCloudId: null, refMeshId: 'M' });
  });

  it('an item called just "scan" is meant when the sentence can only mean the item', () => {
    const s: RequestScene = { clouds: [{ id: 'S', name: 'scan.xyz' }, { id: 'R', name: 'reference' }], meshes: [] };
    for (const text of ['align scan to reference', 'aliniază scan la reference', 'compare scan with reference', 'distance from scan to reference']) {
      expect(compileRequest(text, s)).toMatchObject({ inputId: 'S', refCloudId: 'R', notUnderstood: [] });
    }
    expect(compileRequest('clean every scan', s).inputId).toBeNull();
    expect(compileRequest('align scan B to reference', s).inputId).toBeNull();
  });

  it('reads lengths in any unit and with a decimal comma, and remembers which settings were given', () => {
    const r = compile('Clasifică solul cu celula de 2 m și pragul 0,3 m pe teren abrupt');
    expect(r.steps[0].params).toMatchObject({ preset: 'steepSlope', clothResolution: 2, classThreshold: 0.3 });
    expect(r.given[r.steps[0].id]).toEqual(expect.arrayContaining(['clothResolution', 'classThreshold']));
    const s = compile('subsample to 50 mm');
    expect(s.steps[0].params).toMatchObject({ mode: 'spatial', minDistance: 0.05 });
    expect(s.given[s.steps[0].id]).toContain('minDistance'); // also when it equals the default
  });

  it('filters by the field that was named, or by the distance just computed', () => {
    expect(compile('keep only points with intensity between 10 and 200').steps[0].params).toMatchObject({ field: 'Intensity', min: 10, max: 200 });
    expect(compile('compare Scan B to Scan A and keep distances above 5 cm').steps[1].params).toMatchObject({ field: 'C2C_Distance', min: 0.05 });
  });

  // Everyday words, as people type them without knowing the names of the tools.
  const site: RequestScene = {
    clouds: [
      { id: '1', name: 'sw1', points: 504_433, fields: ['Z', 'Intensity', 'Classification'] },
      { id: '2', name: 'sw2', points: 665_000, fields: ['Z', 'Intensity'] },
      { id: 'T', name: 'autzen-classified', points: 10_653_336, fields: ['Z', 'Classification'] },
    ],
    meshes: [{ id: 'M', name: 'ArmadilloMesh' }],
    currentId: '1',
  };
  it.each<[string, string, object?, object?]>([
    ['get rid of the noise', 'noise'],
    ['sterge punctele aiurea', 'noise'],
    ['remove outliers and make it lighter', 'noise subsample'],
    ['micsoreaza norul la 1 milion de puncte', 'subsample', { mode: 'random', targetCount: 1_000_000 }],
    ['keep 10% of the points', 'subsample', { mode: 'random', targetCount: 50_443 }],
    ['pune un punct la fiecare 10 cm', 'subsample', { minDistance: 0.1 }],
    ['I want just the ground without buildings and trees', 'ground'],
    ['vreau doar solul fara cladiri', 'ground', { keep: 'ground' }],
    ['scapa de copaci', 'ground', { keep: 'ground' }],
    ['keep only class 2', 'scalarFilter', { field: 'Classification', min: 2, max: 2 }],
    ['delete everything above 5 m', 'scalarFilter', { max: 5 }],
    ['sterge punctele sub cota 100', 'scalarFilter', { min: 100 }],
    ['compute volume above 100 m', 'volume', { base: 'plane', planeZ: 100 }],
    ['line up sw2 with sw1', 'icp', {}, { inputId: '2', refCloudId: '1' }],
    ['move sw2 to sw1', 'icp', {}, { inputId: '2', refCloudId: '1' }],
    ['suprapune sw2 peste sw1', 'icp', {}, { inputId: '2', refCloudId: '1' }],
    ['what changed between sw1 and sw2?', 'm3c2', {}, { inputId: '2', refCloudId: '1' }],
    ['what moved between sw1 and sw2', 'm3c2', {}, { inputId: '2', refCloudId: '1' }],
    ['put sw1 and sw2 together', 'merge', {}, { inputId: '1', refCloudId: '2' }],
    ['how much earth was moved between sw1 and sw2', 'volume', {}, { inputId: '2', refCloudId: '1' }],
    ['compare autzen with the mesh', 'c2m', {}, { inputId: 'T' }],
    ['compare sw2 to sw1 and keep those under 5 cm', 'c2c scalarFilter', {}, { inputId: '2', refCloudId: '1' }],
    ['convert to laz', 'export', { format: 'laz' }],
  ])('everyday words: %s', (text, expected, params = {}, chosen = {}) => {
    const r = compileRequest(text, site);
    expect(r.steps.map((s) => s.op).join(' ')).toBe(expected);
    expect(r.notUnderstood).toEqual([]);
    expect(r.steps[0].params).toMatchObject(params);
    expect(r).toMatchObject(chosen);
  });

  it('says when a step does more than its words', () => {
    expect(compileRequest('remove the trees', site).notes).toEqual([expect.stringContaining('everything that stands on it is removed')]);
    expect(compileRequest('keep only the ground', site).notes).toEqual([]);
    expect(compileRequest('merge everything into one cloud', site).notes).toEqual([expect.stringContaining('two clouds')]);
    // Not a volume over a flat base with the second cloud dropped.
    expect(compileRequest('volume between sw1 and sw2 above 10 m', site)).toMatchObject({ notUnderstood: [expect.stringContaining('above 10 m')] });
  });

  it('says what it did not use instead of guessing', () => {
    expect(compile('remove noise and make coffee')).toMatchObject({ notUnderstood: ['make coffee'] });
    expect(compile('align Scan B to Scan C')).toMatchObject({ refCloudId: null, notUnderstood: ['C (no item has this name)'] });
    expect(compile('save as dxf')).toMatchObject({ steps: [], notUnderstood: [expect.stringContaining('DXF')] });
    for (const text of ['make it nice', 'remove everything', '', '   ', '!!!', 'a'.repeat(5000)]) expect(compile(text).steps).toEqual([]);
  });
});

const facts = (over: Partial<CloudFacts> = {}): CloudFacts => ({ pointCount: 1e6, bounds: [0, 0, 0, 100, 100, 10], spacing: 0.1, ...over });
const advise = (step: ReturnType<typeof makeStep>, cloud = facts(), ref: CloudFacts | null = null) => adviseRecipe([step], cloud, ref)[step.id] ?? [];

describe('8.2 advice on settings', () => {
  it('a radius that holds no neighbors, with a value that does', () => {
    const [a] = advise(makeStep('normals', { radius: 0.05 }));
    expect(a.text).toContain('5 cm');
    expect(a.text).toContain('10 cm apart');
    expect(a.fix).toEqual({ label: 'Set to 1.2 m', params: { radius: 1.2 } });
    expect(advise(makeStep('normals', { radius: 1.2 }))).toEqual([]);
  });

  it('what a fix sets needs no second fix', () => {
    for (const spacing of [0.0004, 0.013, 0.1, 0.77, 4, 38]) {
      const cloud = facts({ spacing });
      const steps = PIPE_OPS.flatMap((o) => (o.id === 'noise' ? ['sor', 'ror', 'noise', 'duplicates'].map((method) => makeStep('noise', { method })) : ['subsample', 'scalarFilter'].includes(o.id) ? [] : [makeStep(o.id)]));
      const fixed = applyAdvice(steps, cloud, cloud, {});
      expect(Object.values(adviseRecipe(fixed, cloud, cloud))).toEqual([]);
      for (const s of fixed) expect(stepProblem(s, { cloud: true, mesh: true })).toBeNull();
    }
  });

  it('judges a step by the cloud as it reaches it: after thinning, the points are farther apart', () => {
    const steps = [makeStep('subsample', { minDistance: 1 }), makeStep('normals', { radius: 0.6 })];
    expect(Object.keys(adviseRecipe(steps, facts(), null))).toEqual([steps[1].id]);
    expect(applyAdvice(steps, facts(), null, {})[1].params.radius).toBe(12);
  });

  it('never changes a setting the user gave', () => {
    const step = makeStep('normals', { radius: 0.05 });
    expect(applyAdvice([step], facts(), null, { [step.id]: ['radius'] })[0]).toBe(step);
    expect(applyAdvice([step], facts(), null, {})[0].params.radius).toBe(1.2);
  });

  it('clouds that do not touch, have other units, or overlap only in part', () => {
    const far = facts({ bounds: [5000, 0, 0, 5100, 100, 10] });
    expect(advise(makeStep('icp'), facts(), far)[0].text).toContain('4.9 km apart');
    const mm = facts({ bounds: [0, 0, 0, 100_000, 100_000, 10_000], spacing: 100 });
    expect(advise(makeStep('c2c'), facts(), mm)[0].text).toContain('millimetres');
    const half = facts({ bounds: [50, 0, 0, 150, 100, 10] });
    expect(advise(makeStep('icp'), facts(), half)[0].fix!.params).toEqual({ overlap: 50 });
    expect(advise(makeStep('icp'), facts(), facts())).toEqual([]);
  });

  it('an alignment whose surfaces do not lie on each other', () => {
    // Two real scans: aligned with their targets, and where ICP left them with an error of 4 mm.
    expect(alignmentAdvice({ onSurface: 0.46, near: 0.6, within: 0.02 })).toBeNull();
    expect(alignmentAdvice({ onSurface: 0.25, near: 0.6, within: 0.02 })!.text).toContain('only 25% of the surfaces near each other are within 2 cm');
    expect(alignmentAdvice({ onSurface: 0.9, near: 0.1, within: 0.02 })!.text).toContain('only 10% of this cloud lies near the reference');
  });

  it('heights the cloud does not have', () => {
    const hill = facts({ bounds: [0, 0, 306, 100, 100, 328] });
    const above = (min: number, max: number) => advise(makeStep('scalarFilter', { field: 'Z', min, max }), hill).map((a) => a.text);
    expect(above(-100_000, 5)).toEqual([expect.stringMatching(/306\.00 to 328\.00 m, so nothing is left/)]);
    expect(above(100, 100_000)).toEqual([expect.stringContaining('all points are kept')]);
    expect(above(-100_000, 315)).toEqual([]);
    expect(advise(makeStep('volume', { base: 'plane', planeZ: 2 }), hill).map((a) => a.text)).toEqual([expect.stringContaining('far outside')]);
    expect(advise(makeStep('volume', { base: 'plane', planeZ: 300 }), hill)).toEqual([]);
  });

  it('M3C2 diameters too large for a small object', () => {
    const bunny = facts({ bounds: [0, 0, 0, 0.1, 0.1, 0.08], spacing: 0.0007 });
    const step = makeStep('m3c2');
    const [a] = advise(step, bunny, bunny);
    expect(a.fix!.params).toEqual({ normalScale: 0.015, projScale: 0.015 });
    expect(advise(applyAdvice([step], bunny, bunny, {})[0], bunny, bunny)).toEqual([]);
    expect(advise(step, facts({ spacing: 0.02 }), facts({ spacing: 0.02 }))).toEqual([]);
  });
});

describe('8.2 the AI server', () => {
  const numbers = { A: { pointCount: 1000, size: [10, 20, 3] as const, spacing: 0.05 }, B: { pointCount: 5, size: [1, 1, 1] as const } };

  it('is told labels and sizes, never the names of open items', () => {
    const { messages, labels } = modelRequest('Align Scan B to Scan A.laz, then compare with dam', scene, numbers);
    expect(labels).toEqual({ c1: 'A', c2: 'B', m1: 'M' });
    const user = messages[1].content;
    expect(user).toContain('Align c2 to c1, then compare with m1');
    expect(user).toContain('c1: cloud, 1000 points, 10 m x 20 m x 3 m, points 0.05 m apart, fields: Z, Intensity');
    for (const m of messages) expect(m.content).not.toMatch(/scan [ab]\b|\bdam\b|\.laz|\.obj/i);
    for (const o of PIPE_OPS) for (const p of o.params) expect(messages[0].content).toContain(`${p.id}: `);
    expect(messages[0].content.length).toBeLessThan(40_000);
  });

  it('labels do not swallow longer names or parts of words', () => {
    const s: RequestScene = { clouds: [{ id: '1', name: 'dam' }, { id: '2', name: 'dam old' }], meshes: [] };
    expect(labelNames('compare dam old with dam, no damage', s, (id) => `c${id}`)).toBe('compare c2 with c1, no damage');
  });

  const labels = { c1: 'A', c2: 'B', m1: 'M' };
  const good = { name: 'Compare', input: 'c2', reference: 'c1', mesh: null, steps: [{ op: 'icp', params: { overlap: 60 } }, { op: 'c2c' }], note: 'Done.' };

  it('reads an answer with thoughts, prose or a code fence around it', () => {
    const json = JSON.stringify(good);
    for (const answer of [json, `Sure!\n\`\`\`json\n${json}\n\`\`\`\nHope {this} helps`, `<think>{"op": 1}</think>${json}`]) {
      const r = parseModelAnswer(answer, labels);
      expect(r).toMatchObject({ inputId: 'B', refCloudId: 'A', refMeshId: null, note: 'Done.' });
      expect(r.recipe.steps.map((s) => [s.op, s.params.overlap])).toEqual([['icp', 60], ['c2c', undefined]]);
    }
  });

  it.each([
    ['prose only', 'I cannot do that.'],
    ['an unknown operation', JSON.stringify({ ...good, steps: [{ op: 'deleteAll' }] })],
    ['an unknown setting', JSON.stringify({ ...good, steps: [{ op: 'icp', params: { path: 'C:/x' } }] })],
    ['a value out of range', JSON.stringify({ ...good, steps: [{ op: 'icp', params: { overlap: 5000 } }] })],
    ['text for a number', JSON.stringify({ ...good, steps: [{ op: 'icp', params: { overlap: '60' } }] })],
    ['a cloud that is not open', JSON.stringify({ ...good, input: 'c9' })],
    ['a label that is an object property', JSON.stringify({ ...good, input: 'constructor' })],
    ['a mesh as a cloud', JSON.stringify({ ...good, input: 'm1' })],
    ['one cloud as both', JSON.stringify({ ...good, input: 'c1' })],
    ['too many steps', JSON.stringify({ ...good, steps: Array(500).fill({ op: 'c2c' }) })],
  ])('refuses %s', (_what, answer) => {
    expect(() => parseModelAnswer(answer, labels)).toThrow();
  });

  it('an answer without steps is allowed when it says why', () => {
    expect(parseModelAnswer(JSON.stringify({ steps: [], note: 'Not possible.' }), labels)).toMatchObject({ recipe: { steps: [] }, note: 'Not possible.' });
  });

  it('a refused answer goes back with the reason, within the size limit', () => {
    const [a, b] = correctionRequest('x'.repeat(1e6), 'bad overlap.');
    expect(a.content.length).toBeLessThanOrEqual(40_000);
    expect(b.content).toContain('bad overlap.');
  });
});
