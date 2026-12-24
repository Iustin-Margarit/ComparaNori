/**
 * Phase 8.2: what the optional AI server is told, and how its answer is checked.
 *
 * It is told the user's sentence, the list of operations and a few measured numbers per cloud. It is
 * never told points, coordinates, file paths or item names (clouds are "c1", "c2"; meshes "m1").
 * Its answer is only a list of steps and settings, and passes the same checks as a recipe file: an
 * operation, setting or value the app does not have is refused, so it cannot do anything a user
 * could not click together, and nothing runs before the user presses Run.
 */
import { PIPE_FORMAT, PIPE_OPS, PIPE_VERSION, RecipeError, parseRecipe, type ParamDef, type Recipe } from '../pipeline/recipe';
import { currentUnit, settingUnit, type LengthUnit } from '../units';
import { labelNames, type RequestScene } from './compile';
import type { ChatMessage } from './settings';

export interface CloudNumbers {
  pointCount: number;
  /** Size along x, y, z in the scene's unit. */
  size: readonly [number, number, number];
  /** Median point spacing in the scene's unit, when measured. */
  spacing?: number;
}

export interface ModelRequest {
  messages: ChatMessage[];
  /** label → scene id */
  labels: Record<string, string>;
}

export interface ModelRecipe {
  recipe: Recipe;
  inputId: string | null;
  refCloudId: string | null;
  refMeshId: string | null;
  /** One or two sentences of the model for the user. */
  note: string;
}

const MAX_NOTE = 600;

function describeParam(p: ParamDef): string {
  const when = p.when ? ` (only when ${p.when.param} is ${p.when.in.join(' or ')})` : '';
  const kind =
    p.type === 'number'
      ? `${p.integer ? 'whole number' : 'number'} ${p.min}..${p.max}${p.unit ? ` ${settingUnit(p.unit)}` : ''}`
      : p.type === 'select'
        ? p.options.map((o) => JSON.stringify(o.value)).join(' | ')
        : p.type === 'flags'
          ? `list of ${p.options.map((o) => JSON.stringify(o.value)).join(' | ')}`
          : p.type === 'bool'
            ? 'true | false'
            : 'text';
  return `    ${p.id}: ${kind}, default ${JSON.stringify(p.default)}. ${p.label}${when}.${p.title ? ` ${p.title}` : ''}`;
}

const UNIT_WORDS: Record<LengthUnit, string> = { m: 'metres', ft: 'feet', units: 'the unit of the files' };

const systemPrompt = (): string => `You turn a request about 3D point clouds into a recipe for a desktop app. The request can be in any language.
Answer with one JSON object and nothing else:
{"name": short recipe name, "input": "c1" or null, "reference": "c2" or null, "mesh": "m1" or null, "steps": [{"op": "...", "params": {...}}], "note": "..."}

Rules:
- Use only the operations and settings below. All lengths are in ${UNIT_WORDS[currentUnit()]}. Leave out settings that should keep their default.
- "input" is the cloud the steps change; "reference" is the cloud it is aligned to, compared with or merged. Use null when the request does not say.
- Steps run in order, each on the result of the one before. Align before comparing. Radii should be several times the point spacing.
- If the request, or a part of it, cannot be done with these operations, leave that part out and say so in "note". If nothing can be done, give an empty "steps".
- "note": at most two short sentences for the user, in the language of the request. Do not repeat the steps.

Operations:
${PIPE_OPS.map((o) => {
  const need = o.needs?.(Object.fromEntries(o.params.map((p) => [p.id, p.default as never])));
  return `- ${o.id}: ${o.label}. ${o.hint}.${need ? ` Needs a reference ${need}.` : ''}\n${o.params.map(describeParam).join('\n')}`;
}).join('\n')}

Scalar fields that steps add: c2c adds C2C_Distance; c2m adds C2M_SignedDistance (or C2M_UnsignedDistance); m3c2 adds M3C2_Distance; features adds Roughness, Planarity and so on. Z in scalarFilter is the real height.`;

const lengthText = (v: number): string => `${Number(v.toPrecision(3))} ${currentUnit()}`;

/** The conversation for one request. `numbers` is keyed by scene id. */
export function modelRequest(text: string, scene: RequestScene, numbers: Readonly<Record<string, CloudNumbers>>): ModelRequest {
  const labels: Record<string, string> = {};
  const labelOf = new Map<string, string>();
  scene.clouds.forEach((c, i) => labelOf.set(c.id, `c${i + 1}`));
  scene.meshes.forEach((m, i) => labelOf.set(m.id, `m${i + 1}`));
  for (const [id, label] of labelOf) labels[label] = id;
  const items = [
    ...scene.clouds.map((c) => {
      const n = numbers[c.id];
      const facts = n
        ? `${n.pointCount} points, ${n.size.map(lengthText).join(' x ')}${n.spacing ? `, points ${lengthText(n.spacing)} apart` : ''}`
        : 'not measured';
      return `${labelOf.get(c.id)}: cloud, ${facts}, fields: ${(c.fields ?? ['Z']).join(', ')}`;
    }),
    ...scene.meshes.map((m) => `${labelOf.get(m.id)}: mesh`),
  ];
  const request = labelNames(text, scene, (id) => labelOf.get(id) ?? '');
  return {
    labels,
    messages: [
      { role: 'system', content: systemPrompt() },
      { role: 'user', content: `Open items:\n${items.join('\n') || 'none'}\n\nRequest:\n${request}` },
    ],
  };
}

/** The JSON object in an answer that may have thoughts, prose or a code fence around it. */
function findJson(answer: string): unknown {
  const text = answer.replace(/<think>[\s\S]*?<\/think>/gi, '');
  const fenced = /```(?:json)?\s*([\s\S]*?)```/i.exec(text)?.[1];
  for (const part of [fenced, text]) {
    if (!part) continue;
    const [from, to] = [part.indexOf('{'), part.lastIndexOf('}')];
    if (from < 0 || to < from) continue;
    try {
      return JSON.parse(part.slice(from, to + 1));
    } catch {
      // try the whole text
    }
  }
  throw new RecipeError('The answer holds no recipe.');
}

/** Checks an answer completely. Throws `RecipeError`; the message can be sent back to the model. */
export function parseModelAnswer(answer: string, labels: Readonly<Record<string, string>>): ModelRecipe {
  const raw = findJson(answer);
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new RecipeError('The answer holds no recipe.');
  const o = raw as Record<string, unknown>;
  const pick = (key: 'input' | 'reference' | 'mesh', kind: 'c' | 'm'): string | null => {
    const v = o[key];
    if (v === null || v === undefined || v === '') return null;
    if (typeof v !== 'string' || !v.startsWith(kind) || !Object.hasOwn(labels, v)) {
      throw new RecipeError(`"${key}" names ${JSON.stringify(v)?.slice(0, 40)}, which is not an open ${kind === 'c' ? 'cloud' : 'mesh'}.`);
    }
    return labels[v];
  };
  const inputId = pick('input', 'c');
  const refCloudId = pick('reference', 'c');
  if (inputId !== null && inputId === refCloudId) throw new RecipeError('"input" and "reference" are the same cloud.');
  const recipe = parseRecipe(
    JSON.stringify({
      format: PIPE_FORMAT,
      version: PIPE_VERSION,
      name: typeof o.name === 'string' ? o.name.slice(0, 80) : 'Recipe',
      steps: Array.isArray(o.steps)
        ? o.steps.map((s: unknown) => (typeof s === 'object' && s !== null ? { op: (s as { op?: unknown }).op, params: (s as { params?: unknown }).params ?? {} } : s))
        : [],
    })
  );
  return { recipe, inputId, refCloudId, refMeshId: pick('mesh', 'm'), note: typeof o.note === 'string' ? o.note.trim().slice(0, MAX_NOTE) : '' };
}

/** What to send when an answer did not pass, so the model can correct it once. */
export const correctionRequest = (answer: string, problem: string): ChatMessage[] => [
  { role: 'assistant', content: answer.slice(0, 20_000) },
  { role: 'user', content: `The app refused this: ${problem} Send the corrected JSON object only.` },
];
