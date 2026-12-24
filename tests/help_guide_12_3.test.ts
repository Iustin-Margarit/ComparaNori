/** 12.3: the User Guide names buttons and settings the way the app does, and covers saving and projects. */
import { readdirSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';

const DIR = 'src/ui';
const read = (f: string): string => readFileSync(`${DIR}/${f}`, 'utf8').replace(/&amp;/g, '&');
const guide = read('components/HelpModal.tsx');
const app = readdirSync(DIR, { recursive: true, encoding: 'utf8' })
  .map((f) => f.replace(/\\/g, '/'))
  .filter((f) => /\.tsx?$/.test(f) && !f.endsWith('HelpModal.tsx'))
  .map(read)
  .join('\n');

/** Every name the guide tells people to look for, as it is written on the screen. */
const NAMES = [
  'Open recent', 'DB Tree', 'Build Steps', 'Run Recipe', 'AI Server', 'Show in Folder', 'Save project…', 'Bake to Global Coordinates',
  'Apply Transformation', 'Apply Inverse', 'Display & Color', '3D Renderer & GPU', 'LOD Point Budget', 'Hide Outside Range', 'Auto-Otsu',
  'Extract Inside', 'Split (In + Out)', 'Add This View', 'Turn Around the Scene', 'Export Video', '+ Pin', 'Export Points CSV',
  'Sample Profile', 'Export CSV', 'Export SVG', 'Details…', 'Extract In', 'Split In/Out', 'Slice…', 'Keep In', 'Keep Out',
  'Merge selected', 'Duplicate', 'Process & DNA', 'Auto-Tune', 'Spatial Min-Distance', 'Random Target Count', 'Octree Level',
  'SOR (Statistical Outlier)', 'ROR (Radius Outlier)', 'Plane / Quadric Noise Filter', 'Remove Duplicate Points', 'Local Plane (PCA)',
  'Quadric Height Fit', '2D Tangent Triangulation', 'Connected Components', 'Smooth Surface Region Growing', 'Scalar Field Calculator',
  'Add Step', 'Ready-made', 'Check Settings', 'Reference cloud', 'Reference mesh', 'Ref Targets', 'Aligned Targets', 'Apply To Scan',
  'Auto-Match TargetIDs & Align', 'Swap Ref / Aligned', '+ Add Pair', 'Preview RMS', 'Run ICP & Align Cloud', 'Steep Slope',
  'Relief / Hills', 'Flat Terrain', 'Cloth Resolution', 'Class Threshold', 'Cell Statistic', 'Empty Cell Fill', 'Max Edge',
  'Screened Poisson', 'Octree Depth', '3D Facets', 'Virtual Broom', 'Save fast-reopen cache…', 'Memory & Data', 'B-G-Y-R', 'Viridis', 'Turbo', 'Grayscale',
];

describe('12.3: User Guide', () => {
  it('uses the names that are on the screen', () => {
    expect(NAMES.filter((n) => !guide.includes(n))).toEqual([]);
    expect(NAMES.filter((n) => !app.includes(n))).toEqual([]);
  });

  it('explains saving, projects, moved and lost items, units and where messages appear', () => {
    for (const heading of ['Saving a File', 'Saving Something You Moved', 'Projects', 'Saving a Picture', 'If Items Are Marked “Lost”', 'Meters or Feet', 'Where Messages Appear', 'Joining & Copying']) {
      expect(guide).toContain(`heading: '${heading}'`);
    }
  });

  it('no longer says what the app does not do', () => {
    expect(guide).not.toMatch(/clear cached|orbit or zoom while drawing|Reference Targets|Scalar Calc:|Quadric Fit,|Remove Duplicates:/);
  });
});
