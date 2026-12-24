/** Phase 8.1: ready-made recipes. Settings that depend on the scan's size are named in the description. */
import { makeStep, type PipeStep, type Recipe } from './recipe';

export interface RecipePreset {
  id: string;
  name: string;
  description: string;
  steps: () => PipeStep[];
}

export const RECIPE_PRESETS: readonly RecipePreset[] = [
  {
    id: 'clean',
    name: 'Clean a scan',
    description: 'Removes duplicate points, then stray points far from their neighbors.',
    steps: () => [makeStep('noise', { method: 'duplicates' }), makeStep('noise', { method: 'sor' })],
  },
  {
    id: 'ground',
    name: 'Keep the ground',
    description: 'Removes stray points, then everything that stands on the ground. Pick the terrain that fits in step 2.',
    steps: () => [makeStep('noise', { method: 'sor' }), makeStep('ground')],
  },
  {
    id: 'compare',
    name: 'Compare two scans',
    description: 'Aligns the cloud to the reference and colors it by its distance to it. The two must already lie close together.',
    steps: () => [makeStep('noise', { method: 'sor' }), makeStep('icp'), makeStep('c2c')],
  },
  {
    id: 'change',
    name: 'Change between surveys',
    description:
      'Signed change from this cloud to the reference, along the surface normals. Both must share coordinates. Set the diameters in step 1 to about 20 times the point spacing.',
    steps: () => [makeStep('m3c2')],
  },
];

export const presetRecipe = (p: RecipePreset): Recipe => ({ name: p.name, description: p.description, steps: p.steps() });
