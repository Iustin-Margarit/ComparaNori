/**
 * Phase 8.2: turns a sentence ("Clean noise, classify ground, align Scan B to Scan A, compute C2C")
 * into the steps of a recipe. English and Romanian, with or without diacritics.
 *
 * Fixed rules, no model and no network: the same text always gives the same steps. It only fills in
 * operations and settings of `PIPE_OPS`; it never touches points and never runs anything.
 *
 * What it cannot place is reported in `notUnderstood`, never guessed or dropped silently: a wrong
 * step gives a wrong measurement, a missing one is easy to add.
 *
 * Free of UI, Node and engine imports.
 */
import { METRES_PER_UNIT, currentUnit } from '../units';
import { makeStep, paramProblem, pipeOp, type ParamValue, type PipeOpId, type PipeStep, type StepParams } from '../pipeline/recipe';

export interface NamedItem {
  id: string;
  name: string;
  /** Scalar fields a filter can use. */
  fields?: readonly string[];
  /** Number of points, for "keep 10%". */
  points?: number;
}

export interface RequestScene {
  clouds: readonly NamedItem[];
  meshes: readonly NamedItem[];
  /** The cloud a sentence without a name works on. */
  currentId?: string | null;
}

export interface CompiledRequest {
  steps: PipeStep[];
  /** Settings the text gave, per step id: measured suggestions must not replace these. */
  given: Record<string, string[]>;
  /** Items the text named; null = not named. */
  inputId: string | null;
  refCloudId: string | null;
  refMeshId: string | null;
  /** Parts of the text that have no effect on the recipe, in the user's words. */
  notUnderstood: string[];
  /** What a step does beyond the words that asked for it. */
  notes: string[];
}

export const MAX_REQUEST_LENGTH = 2000;

// -------------------------------------------------------------------------------------------------
// Text
// -------------------------------------------------------------------------------------------------

/** Lower case without diacritics, one character for one, so positions match the original text. */
export function foldText(text: string): string {
  let out = '';
  for (let i = 0; i < text.length; ++i) out += (text[i].normalize('NFD')[0] ?? ' ').toLowerCase()[0] ?? ' ';
  return out;
}

interface Span {
  start: number;
  end: number;
}

const overlaps = (a: Span, b: Span): boolean => a.start < b.end && b.start < a.end;

const NUM = String.raw`[-−]?\d+(?:[ \u00a0]\d{3}(?!\d))*(?:[.,]\d+)*`;
const LEN_UNIT = String.raw`(?:mm|cm|km|m|milimetr[iu]\w*|centimetr[iu]\w*|metr[iu]\w*|millimet(?:er|re)s?|centimet(?:er|re)s?|met(?:er|re)s?|ft|feet|foot|picioare|picior)\b`;

/** "0,5" and "0.5" are both a half. `counting`: "100,000" and "100.000" are a hundred thousand. */
function parseNumber(raw: string, counting = false): number {
  let s = raw.replace(/[ \u00a0]/g, '').replace('−', '-');
  if (counting && /^-?[1-9]\d{0,2}([.,]\d{3})+$/.test(s)) s = s.replace(/[.,]/g, '');
  return Number(s.replace(',', '.'));
}

/** A typed length in the scene's unit: "50 cm" on a cloud in feet is 1.64. A bare number is taken as it is. */
function sceneLength(raw: string, unit: string | undefined): number {
  const v = parseNumber(raw);
  if (!unit) return v;
  const inMetres = /^(mm|mil)/.test(unit) ? 0.001 : /^(cm|cent)/.test(unit) ? 0.01 : unit === 'km' ? 1000 : /^(f|pic)/.test(unit) ? METRES_PER_UNIT.ft : 1;
  const factor = inMetres / METRES_PER_UNIT[currentUnit()];
  return Number((v * factor).toPrecision(factor === inMetres ? 12 : 6));
}

// -------------------------------------------------------------------------------------------------
// Words of each operation
// -------------------------------------------------------------------------------------------------

interface OpWords {
  op: PipeOpId;
  re: RegExp;
  params?: StepParams;
  /** General words ("compare", "distance"): give way to a precise one in the same clause. */
  weak?: boolean;
}

const w = (source: string): RegExp => new RegExp(String.raw`\b(?:${source})`, 'g');

const GROUND = String.raw`ground|sol|solul|solului|pamant\w*|teren\w*|terrain`;
const THING = String.raw`vegetati\w*|vegetation|trees?|buildings?|copaci\w*|cladiri\w*|objects?|obiecte\w*|cars?|masini\w*`;
const OBJECTS = String.raw`(?:${THING})(?:\s+(?:and|or|si|sau)\s+(?:the )?(?:${THING}))*`;
const REMOVE = String.raw`remov(?:e|es|ing)|delet(?:e|ing)|drop(?:ping)?|discard|erase|get(?:ting)? rid of|cut(?: off| away| out)?(?![ /-]*(?:and|&)?[ /-]*fill)|elimin\w*|sterg\w*|scoate\w*|scot|taie\w*|scap\w* de`;
const KEEP = String.raw`keep(?:ing)?|filter(?:ing)?|only|just|select|pastr\w*|pastreaz\w*|filtr\w*|doar|numai|retine\w*`;

const FORMATS = 'laz|las|e57|ply|xyz|txt|text|ascii|pcd';
const OTHER_FORMATS = 'dxf|dwg|obj|stl|glb|gltf|csv|shp|tiff?|geotiff|ptx|pts|rcp|rcs|pdf|png|cnori';

const OP_WORDS: readonly OpWords[] = [
  { op: 'noise', re: w(String.raw`duplicate[sd]?\b|duplicat\w*|dublur\w*|dubluri\b|puncte(?:le)? duble\b`), params: { method: 'duplicates' } },
  { op: 'noise', re: w(String.raw`ror\b|radius outliers?\b`), params: { method: 'ror' } },
  { op: 'noise', re: w(String.raw`sor\b|statistical outliers?\b`), params: { method: 'sor' } },
  { op: 'noise', re: w(String.raw`nois[ey]\w*|denois\w*|outliers?\b|stray\b|zgomot\w*|(?:floating|flying|ghost) points?\b|puncte(?:le)? (?:izolate|straine|aberante|aiurea|ratacit\w*|razlet\w*|in plus)\b`) },
  { op: 'noise', re: w(String.raw`clean\w*|curat\w*`), weak: true },
  {
    op: 'ground',
    re: w(
      String.raw`(?:${REMOVE}|without|fara)\b[^,.;]{0,12}\b(?:${GROUND})\b|off[- ]?ground\b|non[- ]?ground\b|above[- ]ground\b|deasupra solului\b|(?:${KEEP})\b(?:(?!\b(?:without|no|not|fara|${GROUND})\b)[^,.;]){0,12}\b(?:${OBJECTS})\b`
    ),
    params: { keep: 'offGround' },
  },
  { op: 'ground', re: w(String.raw`(?:${REMOVE}|without|fara)\b[^,.;]{0,12}\b(?:${OBJECTS})\b|bare[- ]?earth\b|csf\b|ground\b|sol(?:ul|ului)?\b|pamant\w*`), params: { keep: 'ground' } },
  { op: 'ground', re: w(String.raw`(?:find|extract|classif\w*|separat\w*|${KEEP}|gas\w*|extra(?:ge|gi|s)\w*|clasific\w*|separ\w*)\b[^,.;]{0,12}\b(?:terrain|teren\w*)`), params: { keep: 'ground' } },
  { op: 'ground', re: w(String.raw`terrain\b|teren\w*`), weak: true, params: { keep: 'ground' } },
  { op: 'normals', re: /(?<!along (?:the )?|de-a lungul )\bnormal(?:s|e|ele|elor)\b|\bnormal (?:vectors?|estimation)\b/g },
  { op: 'subsample', re: w(String.raw`sub-?sampl\w*|down-?sampl\w*|decimat\w*|decimeaz\w*|thin(?:ning)?(?: out)?\b|subesantion\w*|esantion\w*|rar(?:este|efiaza|efiere|ire)\w*|micsor\w*|subti\w*|(?:make|making|fa|faceti)\b[^,;.]{0,24}\b(?:lighter|smaller|mai (?:mic[ai]?|usor|usoara))\b|(?:(?:one|a|1|un) (?:point|punct)) (?:every|per|la(?: fiecare)?)\b|(?:${KEEP}|reduc\w*)\b[^,;.\d]{0,12}\d+(?:[.,]\d+)?\s*(?:%|percent\b|la suta\b)|reduc\w*[^,;.]{0,25}\b(?:points?|puncte\w*|density|densitat\w*|size)\b`) },
  { op: 'c2m', re: w(String.raw`c2m\b|cloud[- ]to[- ]mesh\b|(?:distan[ct]\w*|compar\w*|deviation\w*|abater\w*)[^,;.]{0,40}\b(?:mesh\w*|cad|model|modelul|modelului)\b`) },
  { op: 'c2c', re: w(String.raw`c2c\b|cloud[- ]to[- ]cloud\b`) },
  { op: 'm3c2', re: w(String.raw`m3c2\b`) },
  { op: 'c2c', re: w(String.raw`compar\w*|(?<!\b(?:max|maximum|min|minimum|maxima) )distan[ct]\w*(?!\s*(?:maxim\w*|to cloth|of|de|=|:)?\s*\d)|deviation\w*|abater\w*|difference\w*|diferent\w*`), weak: true },
  { op: 'm3c2', re: w(String.raw`chang(?:es?|ed)\b|schimba[rt]\w*|moved\b|move\b(?![^,;.]{1,40}\b(?:to|onto)\b)|movements?\b|shifted\b|misca[rt]\w*|mutat\w*|deform\w*|displacement\w*|deplasar\w*`), weak: true },
  { op: 'icp', re: w(String.raw`icp\b|align\w*|regist(?:er|ration)\b(?! error)|alin(?:iaz|ier|iat)\w*|inregistr\w*|suprapu\w*|lin(?:e|es|ing) up\b|mov(?:e|ing)\b(?=[^,;.]{1,40}\b(?:to|onto)\b)|line\b(?=[^,;.]{1,40}\bup\b)`) },
  { op: 'merge', re: w(String.raw`merg(?:e|ed|ing)\b|join\b|combin\w*|fuse\b|unes(?:te|c)\b|unifica\w*|uniti?\b|imbin\w*|contop\w*|put\b[^,;.]{0,40}\btogether\b|pune\w*[^,;.]{0,40}\b(?:impreuna|la un loc)\b`) },
  { op: 'volume', re: w(String.raw`volum\w*|cut[ /-]*(?:and|&)?[ /-]*fill\b|cubaj\w*|sapatur\w*|umplutur\w*|excavat\w*|how much (?:earth|soil|dirt|material|rock)\b|cat(?:a)? (?:pamant|material|roca)\b`) },
  { op: 'export', re: w(String.raw`sav(?:e|ing)\b|export\w*|write\b|salv\w*|scrie\w*|(?:convert\w*|transforma\w*)\b(?=[^,;.]{0,24}\b(?:${FORMATS}|${OTHER_FORMATS})\b)`) },
];

const FEATURE_WORDS: ReadonlyArray<[string, RegExp]> = [
  ['ROUGHNESS', w(String.raw`rough\w*|rugozit\w*`)],
  ['PLANARITY', w(String.raw`planarit\w*`)],
  ['LINEARITY', w(String.raw`linearit\w*|liniarit\w*`)],
  ['SPHERICITY', w(String.raw`sphericit\w*|sfericit\w*`)],
  ['VERTICALITY', w(String.raw`verticalit\w*`)],
  ['GAUSSIAN_CURVATURE', w(String.raw`gauss\w* curv\w*|curbur\w* gauss\w*`)],
  ['MEAN_CURVATURE', w(String.raw`(?:mean )?curvatur\w*|curbur\w*(?: medi[ei])?`)],
  ['ANISOTROPY', w(String.raw`anisotrop\w*|anizotrop\w*`)],
  ['SURFACE_VARIATION', w(String.raw`surface variation|variati\w* (?:de )?suprafat\w*`)],
  ['VOLUME_DENSITY', w(String.raw`volume density|densitat\w* volum\w*`)],
  ['SURFACE_DENSITY', w(String.raw`(?:surface |point )?densit(?:y|ies)\b|densitat\w*`)],
];

/** "Above 2" has no upper end: these stand for it. Heights stay readable. */
const NO_LIMIT = 1e9;
const NO_HEIGHT = 100_000;
const NOT_NEGATIVE = /^(?:Intensity|Classification|Roughness|Planarity|Linearity|Sphericity|Verticality|C2C_Distance)$/i;

/** Between "above" and its number. */
const AT = String.raw`(?:(?:cota|cotei|height|elevation|altitudinea|inaltimea|nivelul|de)\s+)?`;
/** Words that compare heights when no field is named. */
const HEIGHT_SIDE = /^(?:above|over|below|under|higher|lower|peste|sub|mai sus|mai jos|deasupra)\b/;
const EVERYTHING = /^\s*(?:(?:the|all|any|of|only|just|doar|numai|toate|cele)\s+)*(?:everything|anything|all|points?|what|tot|toate|puncte\w*|ce)?\s*(?:(?:that|which|is|are|with|lying|ce|care|e|este|sunt|se afla|aflate)\s+)*$/;

const COMPARE_OPS: readonly PipeOpId[] = ['c2c', 'c2m', 'm3c2'];
const TWO_CLOUD_OPS: readonly PipeOpId[] = ['icp', 'c2c', 'm3c2', 'merge', 'volume'];

/** Where one order ends and the next starts. A comma inside a number is not one. */
const CLAUSE_END = /[;\n→]|->|,(?!\d)|[.!?](?=\s|$)|\b(?:and then|then|after that|apoi|dupa aceea|pe urma)\b/g;

/** Words that need no answer when nothing else is left of a clause. */
const FILLER = new Set(
  (
    'the a an of to with please for me my in on it its them all both each point points cloud clouds scan scans result results data ' +
    'from and or this that then first second finally last next now use using by via as at is are be so into onto want i would like ' +
    'can you could need do make run start whole entire file files new also survey surveys between against ' +
    'how much did has have what show see display it\'s there everything ' +
    'cat cata ce s a arata vezi afiseaza este tot ' +
    'si sa de la cu pe din in un o unui unei al ale lui te rog norul norului nor nori norii puncte punctele punctelor scanare scanarea scanari ' +
    'scanarile apoi prima primul doua data intai sfarsit final rezultat rezultatul foloseste folosind prin ca cele cei toate tot va imi mi as vrea ' +
    'vreau fa ruleaza porneste intreg fisier fisierul nou noua sunt este fata dintre intre calculeaza calculati compute calculate'
  ).split(' ')
);

/** Around the first cloud of an order on two: "align scan to", "distance between scan and". */
const OBJECT_BEFORE = /\b(?:align|register|compare|merge|aliniaz\w*|aliniati|alinieri\w*|inregistr\w*|compar\w*|uneste|uniti|combin\w*|from|between|de la|dintre|intre)\s+$/;
const OBJECT_AFTER = /^\s*(?:$|[,;.]|(?:to|with|against|onto|and|la|cu|fata|si|pe|versus|vs)\b)/;

// -------------------------------------------------------------------------------------------------
// Compiler
// -------------------------------------------------------------------------------------------------

interface Mention extends Span {
  kind: 'cloud' | 'mesh';
  id: string;
}

interface Found extends Span {
  op: PipeOpId;
  params: StepParams;
  weak: boolean;
  given: Set<string>;
  /** Where its settings are looked for. */
  from: number;
  to: number;
  clause: number;
  /** Share of the points to keep: a number of points once the cloud is known. */
  percent?: { value: number; said: string };
  /** Understood, but not possible in a recipe; reported instead. */
  dropped?: boolean;
}

const letterOrDigit = /[\p{L}\p{N}_]/u;
const MENTION = '\u0001';

class Compiler {
  private readonly text: string;
  /** Folded text; names of scene items and parts already read are blanked out, one for one. */
  private folded: string;
  private readonly clauses: Span[] = [];
  private readonly used: Span[] = [];
  private readonly mentions: Mention[] = [];
  private readonly problems: Array<{ at: number; text: string }> = [];
  private readonly filters: Found[] = [];
  private readonly notes: string[] = [];

  constructor(
    text: string,
    private readonly scene: RequestScene
  ) {
    this.text = text.normalize('NFC').slice(0, MAX_REQUEST_LENGTH);
    this.folded = foldText(this.text);
  }

  run(): CompiledRequest {
    this.findMentions();
    this.findClauses();
    this.findCalculators();
    this.findFilters();
    const ops = this.order(this.findOps());
    ops.forEach((f) => this.readSettings(f));
    const refs = this.findInputs(ops);
    this.countPercent(ops, refs.inputId);
    this.explain(ops);
    const steps: PipeStep[] = [];
    const given: Record<string, string[]> = {};
    for (const f of ops.filter((o) => !o.dropped)) {
      const step = makeStep(f.op, f.params);
      steps.push(step);
      given[step.id] = [...f.given];
    }
    this.reportLeftovers(ops);
    return {
      steps,
      given,
      ...refs,
      notes: this.notes,
      notUnderstood: [...new Set(this.problems.sort((a, b) => a.at - b.at).map((p) => p.text))],
    };
  }

  /** The text with every item's name replaced by `label(id)`. */
  labelled(label: (id: string) => string): string {
    this.findMentions();
    let out = '';
    let at = 0;
    for (const m of this.mentions) {
      out += this.text.slice(at, m.start) + label(m.id);
      at = m.end;
    }
    return out + this.text.slice(at);
  }

  private original(s: Span): string {
    return this.text.slice(s.start, s.end).trim().replace(/^[,;.\s]+|[,;.\s]+$/g, '');
  }

  private report(s: Span): void {
    const text = this.original(s);
    if (text) this.problems.push({ at: s.start, text });
    this.used.push(s);
  }

  private blank(s: Span, filler = ' '): void {
    this.folded = this.folded.slice(0, s.start) + filler.repeat(s.end - s.start) + this.folded.slice(s.end);
  }

  private clauseAt(pos: number): number {
    const i = this.clauses.findIndex((c) => pos < c.end);
    return i < 0 ? this.clauses.length - 1 : i;
  }

  // --- names of scene items ---------------------------------------------------------------------

  private findMentions(): void {
    const names: Array<{ name: string; kind: Mention['kind']; id: string }> = [];
    for (const [kind, items] of [['cloud', this.scene.clouds], ['mesh', this.scene.meshes]] as const) {
      for (const item of items) {
        const full = foldText(item.name.normalize('NFC')).trim();
        for (const name of new Set([full, full.replace(/\.[a-z0-9]{1,5}$/, '')])) {
          if (name.length >= 2) names.push({ name, kind, id: item.id });
        }
      }
    }
    names.sort((a, b) => b.name.length - a.name.length);
    for (const { name, kind, id } of names) {
      const isOpWord = !name.includes(' ') && [...OP_WORDS.map((o) => o.re), ...FEATURE_WORDS.map((f) => f[1])].some((re) => this.fully(re, name));
      const isPlainWord = isOpWord || FILLER.has(name) || /^\d+$/.test(name) || new RegExp(`^${LEN_UNIT}$`).test(name);
      for (let at = this.folded.indexOf(name); at >= 0; at = this.folded.indexOf(name, at + name.length)) {
        const span = { start: at, end: at + name.length };
        if (letterOrDigit.test(this.folded[at - 1] ?? ' ') || letterOrDigit.test(this.folded[span.end] ?? ' ')) continue;
        // A cloud called "ground" or "scan": the word means the item only after "to", "with", … or in
        // quotes, and "scan" also in "align scan to …".
        const [before, after] = [this.folded.slice(0, at), this.folded.slice(span.end)];
        const isObject = !isOpWord && OBJECT_BEFORE.test(before) && OBJECT_AFTER.test(after);
        if (isPlainWord && !isObject && !/(?:\b(?:to|with|against|la|cu|fata de|versus|vs\.?)\s+|["'„“”])$/.test(before)) continue;
        if (names.some((n) => n.name === name && n.id !== id)) {
          this.problems.push({ at, text: `${this.original(span)} (several items have this name)` });
        } else {
          this.mentions.push({ ...span, kind, id });
        }
        this.used.push(span);
        this.blank(span, MENTION);
      }
    }
    this.findShortNames();
    this.findFirstWords();
    this.mentions.sort((a, b) => a.start - b.start);
  }

  /** "align B to A" when the items are "Scan A" and "Scan B": a capital letter that ends one name only. */
  private findShortNames(): void {
    const ends = new Map<string, Array<Pick<Mention, 'kind' | 'id'>>>();
    for (const [kind, items] of [['cloud', this.scene.clouds], ['mesh', this.scene.meshes]] as const) {
      for (const { id, name } of items) {
        const last = /[ _-]([a-z])(?:\.[a-z0-9]{1,5})?$/.exec(foldText(name))?.[1];
        if (last) ends.set(last, [...(ends.get(last) ?? []), { kind, id }]);
      }
    }
    for (const m of this.text.matchAll(/(?<![\p{L}\p{N}_.])[A-Z](?![\p{L}\p{N}_])/gu)) {
      const items = ends.get(m[0].toLowerCase());
      const span = { start: m.index, end: m.index + 1 };
      if (items?.length !== 1 || m.index === 0 || this.folded[m.index] === MENTION) continue;
      this.mentions.push({ ...span, ...items[0] });
      this.used.push(span);
      this.blank(span, MENTION);
    }
  }

  /** "compare autzen with …" when the item is "autzen-classified". */
  private findFirstWords(): void {
    const items = [
      ...this.scene.clouds.map((c) => ({ kind: 'cloud' as const, id: c.id, name: foldText(c.name) })),
      ...this.scene.meshes.map((m) => ({ kind: 'mesh' as const, id: m.id, name: foldText(m.name) })),
    ];
    const known = new RegExp(`^(?:${FORMATS}|${OTHER_FORMATS}|${KEEP}|${REMOVE}|${GROUND}|${THING})$`);
    for (const m of [...this.folded.matchAll(/(?<![\w.])[a-z][a-z0-9]{2,}(?![\w])/g)]) {
      const word = m[0];
      const hits = items.filter((i) => i.name.startsWith(word) && /^[ _.-]/.test(i.name.slice(word.length)));
      if (hits.length === 0 || FILLER.has(word) || known.test(word)) continue;
      if ([...OP_WORDS.map((o) => o.re), ...FEATURE_WORDS.map((f) => f[1])].some((re) => this.fully(re, word))) continue;
      const span = { start: m.index, end: m.index + word.length };
      if (hits.length === 1) this.mentions.push({ ...span, kind: hits[0].kind, id: hits[0].id });
      else this.problems.push({ at: m.index, text: `${this.original(span)} (several items start with this name)` });
      this.used.push(span);
      this.blank(span, MENTION);
    }
  }

  private fully(re: RegExp, word: string): boolean {
    re.lastIndex = 0;
    const m = re.exec(word);
    re.lastIndex = 0;
    return m !== null && m.index === 0 && m[0].length === word.length;
  }

  private findClauses(): void {
    let start = 0;
    for (const m of this.folded.matchAll(CLAUSE_END)) {
      this.clauses.push({ start, end: m.index + m[0].length });
      start = m.index + m[0].length;
    }
    this.clauses.push({ start, end: this.folded.length });
  }

  // --- operations with their own grammar --------------------------------------------------------

  /** "calculate Height = GZ - 310". */
  private findCalculators(): void {
    for (const m of this.folded.matchAll(/\b(?:calculate|compute|calculeaza|calculati|new field|field|camp(?:ul)?(?: nou)?)\s+([a-z_]\w{0,63})\s*=\s*([^;\n]+)/g)) {
      const eq = m.index + m[0].indexOf('=');
      const nameStart = this.folded.slice(0, eq).trimEnd().length - m[1].length;
      let end = m.index + m[0].length;
      // The expression ends at a sentence end or where the next order starts; commas can be inside a function.
      const rest = this.folded.slice(eq + 1, end);
      const stop = /[.!?](?=\s|$)|\b(?:and then|then|apoi|dupa aceea)\b|,(?=\s*[a-z]{3,}\s+[a-z])/.exec(rest);
      if (stop) end = eq + 1 + stop.index;
      const span = { start: m.index, end };
      this.filters.push(this.found('calculator', span, {
        output: this.text.slice(nameStart, nameStart + m[1].length),
        expression: this.text.slice(eq + 1, end).trim(),
      }));
      this.used.push(span);
      this.blank(span);
    }
  }

  private found(op: PipeOpId, span: Span, params: StepParams, weak = false): Found {
    return { op, ...span, params: { ...params }, weak, given: new Set(Object.keys(params)), from: span.start, to: span.end, clause: this.clauseAt(span.start) };
  }

  /** "keep heights between 300 and 310 m", "elimina punctele cu intensitatea sub 200". */
  private findFilters(): void {
    const n = String.raw`(${NUM})\s*(${LEN_UNIT})?`;
    const kinds: ReadonlyArray<['range' | 'min' | 'max', RegExp]> = [
      ['range', new RegExp(String.raw`\b(?:between|from|intre|de la)\s+${n}\s*(?:and|to|si|la|pana la|-|–|\.\.)\s*${n}`, 'g')],
      ['min', new RegExp(String.raw`(?:\b(?:above|over|(?:greater|higher|more|larger) than|at least|peste|mai mar[ei] (?:de|decat|ca)|mai sus de|cel putin|deasupra(?: de)?)|>=?)\s*${AT}${n}`, 'g')],
      ['max', new RegExp(String.raw`(?:\b(?:below|under|(?:less|lower|smaller) than|at most|within|sub|mai mic[ia]? (?:de|decat|ca)|mai jos de|cel mult)|<=?)\s*${AT}${n}`, 'g')],
    ];
    this.findClassFilters();
    for (const [kind, re] of kinds) {
      for (const m of [...this.folded.matchAll(re)]) {
        const clause = this.clauses[this.clauseAt(m.index)];
        const end = m.index + m[0].length;
        const before = this.folded.slice(clause.start, m.index);
        const verb = [...before.matchAll(new RegExp(String.raw`\b(?:(${REMOVE})|${KEEP})\b`, 'g'))].at(-1);
        if (!verb) continue;
        const start = clause.start + verb.index;
        const after = this.folded.slice(end, clause.end);
        // "everything above 5 m": a height, when nothing else is named.
        const height = kind !== 'range' && !/^\s*(?:k|mii|mil\w*|thousand|points?|pts|puncte|%)(?!\w)/.test(after) && HEIGHT_SIDE.test(m[0]) && EVERYTHING.test(before.slice(verb.index + verb[0].length)) ? { name: 'Z', end } : null;
        const field = this.fieldNamed(this.folded.slice(start, m.index), start) ?? this.fieldNamed(after.slice(0, 30), end) ?? height;
        if (!field) continue;
        const span = { start, end: Math.max(end, field.end) };
        const metric = field.name === 'Z' || /distance/i.test(field.name);
        const value = (raw: string, unit: string | undefined): number => (metric ? sceneLength(raw, unit) : parseNumber(raw));
        const lowest = field.name === 'Z' ? -NO_HEIGHT : NOT_NEGATIVE.test(field.name) ? 0 : -NO_LIMIT;
        const highest = field.name === 'Z' ? NO_HEIGHT : NO_LIMIT;
        let lo = lowest;
        let hi = highest;
        const a = value(m[1], m[2]);
        if (kind === 'range') {
          // "from 300 to 310 m": the unit belongs to both.
          const unit = m[2] ?? m[4];
          [lo, hi] = [value(m[1], unit), value(m[3], m[4] ?? m[2])].sort((x, y) => x - y);
        } else if (kind === 'min') lo = a;
        else hi = a;
        if (verb[1]) {
          if (kind === 'range') {
            this.report(span); // keeping two ranges is not one filter
            this.blank(span);
            continue;
          }
          [lo, hi] = kind === 'min' ? [lowest, a] : [a, highest];
        }
        this.filters.push({ ...this.found('scalarFilter', span, { field: field.name, min: lo, max: hi }) });
        this.used.push(span);
        this.blank(span);
      }
    }
  }

  /** "keep only class 2", "pastreaza clasa 6". */
  private findClassFilters(): void {
    const re = new RegExp(String.raw`\b(?:(${REMOVE})|${KEEP})\b[^,.;\d]{0,24}\b(?:class(?:ification)?|clas[ae]\w*|clasificar\w*)\s*(\d{1,3})\b`, 'g');
    for (const m of [...this.folded.matchAll(re)]) {
      const span = { start: m.index, end: m.index + m[0].length };
      if (m[1]) this.report(span); // keeping all other classes is two ranges
      else this.filters.push(this.found('scalarFilter', span, { field: 'Classification', min: Number(m[2]), max: Number(m[2]) }));
      this.used.push(span);
      this.blank(span);
    }
  }

  private countPercent(ops: readonly Found[], inputId: string | null): void {
    for (const f of ops) {
      if (!f.percent) continue;
      const points = this.scene.clouds.find((c) => c.id === (inputId ?? this.scene.currentId))?.points;
      if (points) this.set(f, 'targetCount', Math.max(10, Math.round((points * f.percent.value) / 100)), f.percent.said);
      else {
        f.dropped = true;
        this.problems.push({ at: f.start, text: `${f.percent.said.trim()} (select the cloud first, or give a number of points)` });
      }
    }
  }

  /** Steps that do more than their words say. */
  private explain(ops: readonly Found[]): void {
    const objects = new RegExp(String.raw`\b(?:${THING})\b`);
    const ground = new RegExp(String.raw`\b(?:${GROUND}|bare[- ]?earth)\b`);
    const cleared = ops.find((o) => o.op === 'ground' && o.params.keep === 'ground' && objects.test(foldText(this.text.slice(o.start, o.end))));
    if (cleared && !ground.test(foldText(this.text))) {
      this.notes.push('Find ground keeps only the ground: everything that stands on it is removed, not just what you named.');
    }
    const merge = ops.find((o) => o.op === 'merge');
    if (merge && this.scene.clouds.length > 2 && /\b(?:all|everything|toate|toti|tot)\b/.test(foldText(this.text.slice(merge.from, merge.to)))) {
      this.notes.push('A recipe merges two clouds: the one it runs on and the reference.');
    }
  }

  private fieldNamed(part: string, offset: number): { name: string; end: number } | null {
    const known = [...new Set(this.scene.clouds.flatMap((c) => c.fields ?? []))].sort((a, b) => b.length - a.length);
    const hit = (re: RegExp): RegExpExecArray | null => re.exec(part);
    for (const name of known) {
      const plain = foldText(name).replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/[_ ]/g, '[_ ]');
      const m = name.length >= 2 ? hit(new RegExp(String.raw`(?<!\w)${plain}(?!\w)`)) : null;
      if (m) return { name, end: offset + m.index + m[0].length };
    }
    const words: ReadonlyArray<[string, RegExp]> = [
      ['Z', /\b(?:heights?|elevations?|altitudes?|z|cota|cote(?:le)?|inaltim\w*|altitudin\w*)\b/],
      ['Intensity', /\bintensi(?:ty|tat\w*)\b/],
      ['@distance', /\b(?:distances?|distant\w*|deviations?|abater\w*|differences?|diferent\w*|those|the ones|cele)\b/],
      ['Roughness', /\b(?:roughness|rugozit\w*)\b/],
      ['Planarity', /\bplanarit\w*/],
      ['Linearity', /\b(?:linearit|liniarit)\w*/],
      ['Sphericity', /\b(?:sphericit|sfericit)\w*/],
      ['Verticality', /\bverticalit\w*/],
    ];
    for (const [name, re] of words) {
      const m = hit(re);
      if (m) return { name, end: offset + m.index + m[0].length };
    }
    return null;
  }

  // --- operations by their words ----------------------------------------------------------------

  private findOps(): Found[] {
    const all: Found[] = [];
    for (const words of OP_WORDS) {
      for (const m of this.folded.matchAll(words.re)) {
        if (m[0]) all.push(this.found(words.op, { start: m.index, end: m.index + m[0].length }, words.params ?? {}, words.weak));
      }
    }
    for (const [flag, re] of FEATURE_WORDS) {
      for (const m of this.folded.matchAll(re)) all.push(this.found('features', { start: m.index, end: m.index + m[0].length }, { features: [flag] }));
    }
    for (const m of this.folded.matchAll(/\bgeometric features?\b|\bcaracteristici\w* geometric\w*/g)) {
      all.push({ ...this.found('features', { start: m.index, end: m.index + m[0].length }, {}) });
    }
    // Of overlapping words the longer one counts ("cloud to mesh distance" over "distance").
    all.sort((a, b) => b.end - b.start - (a.end - a.start) || Number(a.weak) - Number(b.weak));
    const kept: Found[] = [];
    for (const f of all) if (!kept.some((k) => overlaps(k, f))) kept.push(f);
    kept.sort((a, b) => a.start - b.start);

    const said = kept.filter((f) => !this.isShadowed(f, kept));
    for (const f of kept) if (!said.includes(f)) this.used.push({ start: f.start, end: f.end });
    return this.merged(said.filter((f) => !this.isNegated(f, said)));
  }

  /** A general word next to a precise one in the same clause says the same thing twice. */
  private isShadowed(f: Found, all: readonly Found[]): boolean {
    if (!f.weak) return false;
    const near = all.filter((o) => o !== f && o.clause === f.clause);
    if (f.op === 'ground') return near.length > 0;
    if (f.op === 'noise') return near.some((o) => !o.weak && (o.op === 'noise' || o.op === 'ground'));
    return near.some((o) => (COMPARE_OPS.includes(o.op) && (!o.weak || o.start < f.start)) || (o.op === 'volume' && !o.weak));
  }

  private isNegated(f: Found, all: readonly Found[]): boolean {
    const from = Math.max(this.clauses[f.clause].start, ...all.filter((o) => o.end <= f.start).map((o) => o.end));
    const m = /\b(?:do not|don'?t|don’t|without|no|not|nu|fara|skip|except)\b[^,.;]{0,20}$/.exec(this.folded.slice(from, f.start));
    if (!m) return false;
    this.used.push({ start: from + m.index, end: f.end });
    return true;
  }

  private merged(list: readonly Found[]): Found[] {
    const out: Found[] = [];
    for (const f of list) {
      // "remove vegetation and save the ground": the ground was found already.
      const again = f.op === 'ground' && out.some((o) => o.op === 'ground' && o.params.keep === f.params.keep) && !/\d/.test(this.folded.slice(f.start, this.clauses[f.clause].end));
      if (again) {
        this.used.push({ start: f.start, end: f.end });
        continue;
      }
      const prev = out.at(-1);
      const sameKind =
        prev?.op === f.op &&
        (f.op !== 'noise' || prev.params.method === f.params.method || (!prev.params.method && f.params.method !== 'duplicates') || (!f.params.method && prev.params.method !== 'duplicates'));
      const gap = prev ? this.folded.slice(prev.end, f.start) : '';
      if (prev && sameKind && (f.clause === prev.clause || !/\d/.test(this.folded.slice(f.start, this.clauses[f.clause].end) + gap))) {
        const features = f.op === 'features' ? [...new Set([...((prev.params.features as string[]) ?? []), ...((f.params.features as string[]) ?? [])])] : [];
        // "keep the ground" after "classify ground" agrees; "remove ground" is the stronger statement.
        const keep = f.op === 'ground' && (prev.params.keep === 'offGround' || f.params.keep === 'offGround') ? { keep: 'offGround' } : {};
        Object.assign(prev.params, f.params, keep, features.length > 0 ? { features } : {});
        f.given.forEach((g) => prev.given.add(g));
        this.used.push({ start: prev.start, end: prev.end });
        prev.weak = prev.weak && f.weak;
        prev.end = f.end;
      } else out.push(f);
    }
    out.forEach((f, i) => {
      f.from = Math.max(this.clauses[f.clause].start, out[i - 1]?.end ?? 0);
      f.to = out[i + 1]?.start ?? this.folded.length;
    });
    return out;
  }

  /** The order things are done in, which is not always the order they are said in. */
  private order(ops: Found[]): Found[] {
    const list = [...ops];
    const swap = (i: number): void => void ([list[i], list[i + 1]] = [list[i + 1], list[i]]);
    for (let i = 0; i + 1 < list.length; ++i) {
      const [a, b] = [list[i], list[i + 1]];
      if (b.start < a.end) continue;
      const between = this.folded.slice(a.end, b.start);
      const sameSentence = !/[.!?;\n](?=\s|$)/.test(between);
      const saidAfter = sameSentence && /\b(?:after|once|dupa(?: ce)?)\s+(?!that|aceea)[^,]*$/.test(between);
      const opening = this.folded.slice(a.from, a.start);
      const saidFirst = sameSentence && /\b(?:first|intai|prima data|in prealabil)\s*(?:\w+\s+)?$/.test(between);
      const saidBefore = sameSentence && /\b(?:before|prior to|inainte(?: de| sa| ca)?)\b[^,]*$/.test(opening) && a.from <= this.clauses[a.clause].start;
      // "distances between the aligned scans": aligning comes first.
      const alignLate = a.clause === b.clause && COMPARE_OPS.includes(a.op) && b.op === 'icp';
      if (saidAfter || saidFirst || saidBefore || alignLate) swap(i++);
    }
    // "save the ground as LAZ": saving comes last in its clause.
    for (let i = list.length - 2; i >= 0; --i) {
      for (let j = i; j + 1 < list.length && list[j].op === 'export' && list[j + 1].op !== 'export' && list[j + 1].clause === list[j].clause; ++j) swap(j);
    }
    // Filters and calculators go where they were said.
    for (const f of [...this.filters].sort((a, b) => a.start - b.start)) {
      let at = list.findIndex((o) => o.start > f.start && o.op !== 'export');
      if (at < 0) at = list.findIndex((o) => o.start > f.start);
      const order = /\b(?:after|dupa)\b\s*(?!that|aceea)[^,;.]*$/.test(this.folded.slice(f.end, list[at]?.start ?? f.end)) ? at + 1 : at;
      list.splice(at < 0 ? list.length : order, 0, f);
    }
    this.nameDistances(list);
    return list.filter((f) => f.op !== 'scalarFilter' || f.params.field !== '@distance');
  }

  /** "distances below 5 cm": the field of the comparison before it, else one the cloud already has. */
  private nameDistances(list: readonly Found[]): void {
    list.forEach((f, i) => {
      if (f.op !== 'scalarFilter' || f.params.field !== '@distance') return;
      const compare = list.slice(0, i).reverse().find((o) => COMPARE_OPS.includes(o.op));
      const name = compare && { c2c: 'C2C_Distance', c2m: 'C2M_SignedDistance', m3c2: 'M3C2_Distance' }[compare.op as 'c2c' | 'c2m' | 'm3c2'];
      if (!name) return this.report(f);
      // A signed distance below 5 cm is within 5 cm on both sides; "above" would be two ranges.
      if (name !== 'C2C_Distance') {
        if ((f.params.min as number) === -NO_LIMIT && (f.params.max as number) > 0) f.params.min = -(f.params.max as number);
        else if ((f.params.max as number) === NO_LIMIT) return this.report(f);
      } else if ((f.params.min as number) < 0) f.params.min = 0;
      f.params.field = name;
    });
  }

  // --- settings ---------------------------------------------------------------------------------

  private take(f: Found, re: RegExp): RegExpExecArray | null {
    for (const m of this.folded.slice(f.from, f.to).matchAll(new RegExp(re.source, 'g'))) {
      const span = { start: f.from + m.index, end: f.from + m.index + m[0].length };
      if (this.used.some((u) => overlaps(u, span) && /\d/.test(this.folded.slice(u.start, u.end)))) continue;
      this.used.push(span);
      return m;
    }
    return null;
  }

  private set(f: Found, id: string, value: ParamValue, said: string): void {
    const def = pipeOp(f.op).params.find((p) => p.id === id)!;
    if (paramProblem(def, value)) {
      this.problems.push({ at: f.start, text: `${said.trim()} (${paramProblem(def, value)})` });
      return;
    }
    f.params[id] = value;
    f.given.add(id);
  }

  /** A length with one of `words` before or after it; without words, any length with a unit. */
  private length(f: Found, id: string, words: string | null): boolean {
    const m = words
      ? (this.take(f, new RegExp(String.raw`\b(?:${words})\b[^\d,;.]{0,18}?(${NUM})\s*(${LEN_UNIT})?`)) ??
        this.take(f, new RegExp(String.raw`(${NUM})\s*(${LEN_UNIT})?\s+(?:${words})\b`)))
      : this.take(f, new RegExp(String.raw`(${NUM})\s*(${LEN_UNIT})`));
    if (!m) return false;
    this.set(f, id, sceneLength(m[1], m[2]), m[0]);
    return true;
  }

  private integer(f: Found, id: string, words: string): void {
    const m = this.take(f, new RegExp(String.raw`\b(?:${words})\s*(?:=|:|of|de)?\s*(\d+)\b`)) ?? this.take(f, new RegExp(String.raw`(\d+)\s+(?:de )?(?:${words})\b`));
    if (m) this.set(f, id, Number(m[1]), m[0]);
  }

  private says(f: Found, words: string): boolean {
    return this.take(f, new RegExp(String.raw`\b(?:${words})`)) !== null;
  }

  private readSettings(f: Found): void {
    switch (f.op) {
      case 'subsample': {
        const percent = this.take(f, new RegExp(String.raw`(${NUM})\s*(?:%|percent\b|la suta\b)`));
        const count = this.take(f, new RegExp(String.raw`(${NUM})\s*(k|m|mil|mii|mie|thousand|milion\w*|milioane|million)?\s*(?:de )?(?:points?|pts|puncte)\b`)) ??
          this.take(f, new RegExp(String.raw`(${NUM})\s*(k|mii|thousand|milion\w*|milioane|million)\b`));
        if (count) {
          const f10 = !count[2] ? 1 : /^(k|mii|mie|thou)/.test(count[2]) ? 1e3 : 1e6;
          this.set(f, 'mode', 'random', count[0]);
          this.set(f, 'targetCount', Math.round(parseNumber(count[1], f10 === 1) * f10), count[0]);
        } else if (percent) {
          this.set(f, 'mode', 'random', '');
          f.percent = { value: parseNumber(percent[1]), said: percent[0] };
        } else if (this.length(f, 'minDistance', null)) this.set(f, 'mode', 'spatial', '');
        else if (this.says(f, String.raw`random\w*|aleator\w*`)) this.set(f, 'mode', 'random', '');
        return;
      }
      case 'noise': {
        const radius = f.params.method !== 'duplicates' && f.params.method !== 'sor' && this.length(f, 'radius', String.raw`radius|raza|raze`);
        if (radius && !f.params.method) this.set(f, 'method', 'ror', '');
        if (f.params.method === 'duplicates') this.length(f, 'epsilon', null);
        const neighbors = String.raw`k|neighbou?rs?|vecini`;
        if (f.params.method === 'ror') this.integer(f, 'minNeighbors', neighbors);
        else if (f.params.method !== 'duplicates') {
          this.integer(f, 'k', neighbors);
          const words = String.raw`n?sigma|std\.?(?: dev\w*)?|standard deviations?|deviatii(?: standard)?|abateri standard`;
          const m = this.take(f, new RegExp(String.raw`\b(?:${words})\s*(?:=|:|of|de)?\s*(${NUM})`)) ?? this.take(f, new RegExp(String.raw`(${NUM})\s*(?:${words})\b`));
          if (m) this.set(f, 'nSigma', parseNumber(m[1]), m[0]);
        }
        return;
      }
      case 'normals':
        this.length(f, 'radius', null);
        if (this.says(f, String.raw`quadric\w*|cuadric\w*`)) this.set(f, 'model', 'quadric', '');
        else if (this.says(f, String.raw`triangulation|triangulat\w*`)) this.set(f, 'model', 'triangulation', '');
        if (this.says(f, String.raw`up(?:wards?)?\b|in sus\b`)) this.set(f, 'orient', '+z', '');
        else if (this.says(f, String.raw`scanner\w*|sensor|senzor\w*`)) this.set(f, 'orient', 'sensor', '');
        return;
      case 'features':
        this.length(f, 'radius', null);
        return;
      case 'ground':
        this.length(f, 'classThreshold', String.raw`threshold|prag(?:ul)?|distance to cloth`);
        if (!this.length(f, 'clothResolution', String.raw`cloth\w*|resolution|cells?|rezoluti\w*|celul\w*|panz\w*`)) this.length(f, 'clothResolution', null);
        if (this.says(f, String.raw`steep\w*|abrupt\w*|mountain\w*|munt\w*`)) this.set(f, 'preset', 'steepSlope', '');
        else if (this.says(f, String.raw`flat\b|plat\b|plan\b|neted\w*`)) this.set(f, 'preset', 'flat', '');
        else if (this.says(f, String.raw`hill\w*|deal\w*|relief`)) this.set(f, 'preset', 'relief', '');
        // "classify" and "separate" want both parts; "keep" and "remove" want one.
        if (this.says(f, String.raw`classif\w*|separat\w*|split\w*|clasific\w*|separ\w*|imparte\w*`)) this.set(f, 'addOther', true, '');
        return;
      case 'volume': {
        const plane = this.take(f, new RegExp(String.raw`\b(?:heights?|elevation|level|plane|z|cota|cotei|nivel\w*|inaltim\w*|altitudin\w*|above|over|below|under|peste|sub|deasupra)\s*(?:of|at|=|de|la|cota|cotei|height|elevation)?\s*(${NUM})\s*(${LEN_UNIT})?`));
        if (plane && this.mentions.filter((m) => m.kind === 'cloud' && m.start >= f.from && m.end <= f.to).length > 1) {
          // Between two clouds there is no flat base: do not drop one of the two silently.
          this.problems.push({ at: f.from + plane.index, text: `${plane[0].trim()} (the volume is between two clouds)` });
        } else if (plane) {
          this.set(f, 'base', 'plane', '');
          this.set(f, 'planeZ', sceneLength(plane[1], plane[2]), plane[0]);
        }
        if (!this.length(f, 'gridStep', String.raw`grid\w*|cells?|step|celul\w*|gril\w*|pas(?:ul)?`)) this.length(f, 'gridStep', null);
        if (this.says(f, String.raw`interpolat\w*|interpoleaz\w*`)) this.set(f, 'emptyFill', 'linear', '');
        if (this.says(f, String.raw`difference|diferent\w*`)) this.set(f, 'addDifference', true, '');
        return;
      }
      case 'icp': {
        const m = this.take(f, new RegExp(String.raw`(${NUM})\s*(?:%|percent|la suta|procent\w*)`));
        if (m) this.set(f, 'overlap', parseNumber(m[1]), m[0]);
        this.integer(f, 'maxIterations', String.raw`iterations?|iterati\w*`);
        if (this.says(f, String.raw`point[- ]to[- ]point|punct la punct`)) this.set(f, 'mode', 'pointToPoint', '');
        else if (this.says(f, String.raw`point[- ]to[- ]plane|punct la plan`)) this.set(f, 'mode', 'pointToPlane', '');
        return;
      }
      case 'c2c':
        this.integer(f, 'kNeighbors', String.raw`neighbou?rs?|vecini`);
        if (this.says(f, String.raw`quadric\w*|cuadric\w*`)) this.set(f, 'localModel', 'quadric', '');
        else if (this.says(f, String.raw`triangulat\w*`)) this.set(f, 'localModel', 'tri2d5', '');
        else if (this.says(f, String.raw`(?:local )?plane?\b(?: local)?`)) this.set(f, 'localModel', 'plane', '');
        if (this.says(f, String.raw`x[, ]*y[, ]*(?:and |si )?z\b|components?|component[ae]\w*`)) this.set(f, 'splitXyz', true, '');
        return;
      case 'c2m':
        if (this.says(f, String.raw`unsigned|absolut\w*|fara semn`)) this.set(f, 'signedDistance', false, '');
        return;
      case 'm3c2': {
        this.length(f, 'registrationError', String.raw`registration error|eroare\w*(?: de (?:aliniere|inregistrare))?`);
        this.length(f, 'maxDepth', String.raw`max(?:imum)?(?: depth| distance)?|depth|adancime\w*|maxim\w*`);
        this.length(f, 'normalScale', String.raw`normal(?: scale| diameter)?|normal[ae]\w*`);
        this.length(f, 'projScale', String.raw`projection|cylinder|proiecti\w*|cilindr\w*`);
        if (!f.given.has('normalScale') && !f.given.has('projScale') && this.length(f, 'normalScale', String.raw`scale|diameter|scara|diametr\w*`)) {
          this.set(f, 'projScale', f.params.normalScale, '');
        }
        return;
      }
      case 'export': {
        const m = this.take(f, new RegExp(String.raw`\b(${FORMATS})\b`));
        if (m) this.set(f, 'format', /^(txt|text|ascii)$/.test(m[1]) ? 'xyz' : m[1], '');
        else {
          const other = this.take(f, new RegExp(String.raw`\b(${OTHER_FORMATS})\b`));
          if (other) {
            f.dropped = true;
            this.problems.push({ at: f.start, text: `${this.text.slice(f.start, f.end)} ${other[1].toUpperCase()} (a recipe saves LAZ, LAS, E57, PLY, XYZ or PCD)` });
          }
        }
        return;
      }
      default:
    }
  }

  // --- which clouds -----------------------------------------------------------------------------

  private findInputs(ops: readonly Found[]): Pick<CompiledRequest, 'inputId' | 'refCloudId' | 'refMeshId'> {
    const out = { inputId: null as string | null, refCloudId: null as string | null, refMeshId: null as string | null };
    const taken = new Set<Mention>();
    const say = (m: Mention, why: string): void => void this.problems.push({ at: m.start, text: `${this.original(m)} (${why})` });
    const give = (slot: keyof typeof out, m: Mention): void => {
      taken.add(m);
      if (out[slot] === null || out[slot] === m.id) out[slot] = m.id;
      else say(m, slot === 'inputId' ? 'a recipe runs on one cloud' : 'a recipe uses one reference');
    };
    const wordBefore = (m: Mention): string => this.folded.slice(Math.max(0, m.start - 40), m.start);
    const isReference = (m: Mention): boolean =>
      /\b(?:to|with|against|onto|la|cu|fata de|pe|versus|vs\.?|reference|referinta)\s+(?:the |cloud |scan |norul |scanarea |reference |["'„“”])*$/.test(wordBefore(m)) ||
      /^["'„“”\s]*\s*(?:as|ca|drept)\s+(?:the |o )?(?:reference|referinta|baza|base)\b/.test(this.folded.slice(m.end, m.end + 40));

    for (const m of this.mentions) {
      if (m.kind !== 'mesh') continue;
      give('refMeshId', m);
      // "compare Scan B to dam.obj": a distance to a mesh.
      const f = ops.find((o) => o.op === 'c2c' && m.start >= o.from && m.end <= o.to);
      if (f && f.given.size === 0) f.op = 'c2m';
    }

    const clouds = this.mentions.filter((m) => m.kind === 'cloud');
    for (const f of ops.filter((o) => TWO_CLOUD_OPS.includes(o.op))) {
      const near = clouds.filter((m) => !taken.has(m) && m.start >= f.from && m.end <= f.to);
      const different = near.filter((m, i) => near.findIndex((o) => o.id === m.id) === i);
      if (different.length >= 2) {
        const [a, b] = different;
        // "to A align B" and "volume from A to B" name the reference first.
        // "what changed between 2023 and 2024" also goes from the first to the second.
        const fromTo = f.op === 'm3c2' && /\b(?:between|from|intre|dintre|de la)\s+$/.test(wordBefore(a));
        const firstIsReference = f.op === 'volume' || fromTo || (isReference(a) && !isReference(b));
        give(firstIsReference ? 'refCloudId' : 'inputId', a);
        give(firstIsReference ? 'inputId' : 'refCloudId', b);
        different.slice(2).forEach((m) => {
          taken.add(m);
          say(m, 'a recipe uses one cloud and one reference');
        });
      } else if (different.length === 1) give(isReference(different[0]) ? 'refCloudId' : 'inputId', different[0]);
      near.forEach((m) => taken.add(m));
    }
    for (const m of clouds) if (!taken.has(m)) give(isReference(m) && m.id !== out.inputId ? 'refCloudId' : 'inputId', m);
    if (out.inputId !== null && out.inputId === out.refCloudId) out.refCloudId = null;
    this.reportUnknownNames(ops);
    return out;
  }

  /** "align to facade" with no item of that name: without a word, another cloud would be used. */
  private reportUnknownNames(ops: readonly Found[]): void {
    const vague = /^(?:one|other|old|older|first|second|reference|target|cealalta|celalalt|cealalt|prima|primul|vechi|veche|vechiul|referinta|precision|accuracy|high|good|best)$/;
    for (const f of ops.filter((o) => ['icp', 'merge', ...COMPARE_OPS].includes(o.op))) {
      const end = Math.min(f.to, this.clauses[f.clause].end);
      for (const m of this.folded.slice(f.from, end).matchAll(/\b(?:to|with|against|la|cu|fata de)\s+(?:(?:the|scan|cloud|norul|scanarea)\s+)*([a-z0-9][\w-]*)/g)) {
        const start = f.from + m.index + m[0].length - m[1].length;
        const span = { start, end: start + m[1].length };
        if (FILLER.has(m[1]) || vague.test(m[1]) || [...ops, ...this.used].some((u) => overlaps(u, span))) continue;
        this.problems.push({ at: start, text: `${this.original(span)} (no item has this name)` });
        this.used.push(span);
      }
    }
  }

  // --- what had no effect -----------------------------------------------------------------------

  private reportLeftovers(ops: readonly Found[]): void {
    const known = [...ops, ...this.used];
    for (const clause of this.clauses) {
      if (!ops.some((o) => overlaps(o, clause))) {
        if (this.leftWords(clause, known).length > 0) this.report(clause);
        continue;
      }
      let start = clause.start;
      const parts: Span[] = [];
      for (const m of this.folded.slice(clause.start, clause.end).matchAll(/\b(?:and|si)\b|&/g)) {
        parts.push({ start, end: clause.start + m.index });
        start = clause.start + m.index + m[0].length;
      }
      parts.push({ start, end: clause.end });
      for (const part of parts) {
        if (ops.some((o) => overlaps(o, part))) continue;
        if (this.leftWords(part, known).length > 0) this.report(part);
      }
    }
    // A number that set nothing is a setting the user believes in.
    for (const m of this.folded.matchAll(new RegExp(String.raw`(?<![\w.])${NUM}\s*(?:${LEN_UNIT}|%)?`, 'g'))) {
      const span = { start: m.index, end: m.index + m[0].length };
      const inName = /[a-z_]$/.test(this.folded.slice(0, m.index)) || /^[a-z]\d/.test(this.folded.slice(m.index - 1));
      if (!inName && ![...ops, ...this.used].some((u) => overlaps(u, span))) this.report(span);
    }
  }

  private leftWords(part: Span, known: readonly Span[]): string[] {
    return [...this.folded.slice(part.start, part.end).matchAll(/[a-z][a-z0-9'-]*/g)]
      .filter((m) => {
        const at = part.start + m.index;
        return m[0].length > 1 && !FILLER.has(m[0]) && !known.some((k) => overlaps(k, { start: at, end: at + m[0].length }));
      })
      .map((m) => m[0]);
  }
}

/** For text that leaves the computer: names of clouds and meshes become labels. */
export const labelNames = (text: string, scene: RequestScene, label: (id: string) => string): string => new Compiler(text, scene).labelled(label);

export const compileRequest = (text: string, scene: RequestScene): CompiledRequest => new Compiler(text, scene).run();
