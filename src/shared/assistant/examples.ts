/**
 * Phase 8.2: sentences to click on, so that nobody has to guess what can be typed. They use the names
 * of the open clouds, and only sentences the compiler understands completely are offered.
 */
import { compileRequest, type NamedItem, type RequestScene } from './compile';

/** Longer names make a sentence nobody would type. */
const MAX_NAME = 30;

const FOR_ONE = ['clean the noise and keep only the ground', 'compute normals and roughness', 'make the cloud lighter and save as LAZ'];

const forTwo = (ref: NamedItem, moved: NamedItem): string[] => [
  `align ${moved.name} to ${ref.name} and compare them`,
  `what changed between ${ref.name} and ${moved.name}`,
];

export function exampleRequests(scene: RequestScene, max = 3): string[] {
  // A result is named after its cloud: comparing the two is not what anyone means.
  const related = (a: NamedItem, b: NamedItem): boolean => a.name.startsWith(b.name) || b.name.startsWith(a.name);
  const short = scene.clouds.filter((c) => c.name.length <= MAX_NAME);
  const first = short.find((a) => short.some((b) => b !== a && !related(a, b)));
  const second = first && short.find((b) => b !== first && !related(first, b));
  const pair = first && second ? forTwo(first, second) : [];
  const works = (text: string): boolean => {
    const r = compileRequest(text, scene);
    if (r.steps.length === 0 || r.notUnderstood.length > 0) return false;
    return !pair.includes(text) || (r.inputId === second?.id && r.refCloudId === first?.id);
  };
  return [...pair.slice(0, 1), ...FOR_ONE.slice(0, 2), ...pair.slice(1), ...FOR_ONE.slice(2)].filter(works).slice(0, max);
}
