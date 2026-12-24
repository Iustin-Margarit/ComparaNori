/**
 * 12.1c (BL-134): the unit lengths are shown in. ComparaNori never converts coordinates: a file in
 * feet is computed and saved in feet, and everything on screen says "ft".
 *
 * `units` = the scene mixes clouds in metres and in feet, or a file names another unit; the numbers
 * are then shown without claiming what they are.
 */
export type LengthUnit = 'm' | 'ft' | 'units';

/**
 * The unit of the open scene. The scene store owns it (`SceneState.lengthUnit`) and sets it here, so
 * texts made outside React (messages, recipe results, the scale bar) name the same unit as the panels.
 */
let shown: LengthUnit = 'm';
export const currentUnit = (): LengthUnit => shown;
export function setCurrentUnit(unit: LengthUnit): void {
  shown = unit;
}

export const isLengthUnit = (v: unknown): v is LengthUnit => v === 'm' || v === 'ft' || v === 'units';

/** Metres per unit, for text that names a unit of its own ("0.5 m" typed for a cloud in feet). */
export const METRES_PER_UNIT: Record<LengthUnit, number> = { m: 1, ft: 0.3048, units: 1 };

const unitOfFactor = (metres: number): LengthUnit =>
  Math.abs(metres - 1) < 1e-9 ? 'm' : Math.abs(metres - 0.3048) < 1e-5 ? 'ft' : 'units'; // US survey foot: 0.3048006

/** One `KEYWORD[...]` of a WKT text: its first number and the nodes directly inside it. */
interface WktNode {
  keyword: string;
  number: number | null;
  children: WktNode[];
}

const MAX_WKT = 100_000;

/** The nodes of a WKT text (1 or 2). Never throws; text that is not WKT gives nothing useful. */
function parseWkt(text: string): WktNode {
  const root: WktNode = { keyword: '', number: null, children: [] };
  const stack = [root];
  const token = /"(?:[^"]|"")*"|([A-Za-z_][A-Za-z0-9_]*)\s*[[(]|[\])]|([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)/g;
  for (const m of text.slice(0, MAX_WKT).matchAll(token)) {
    const top = stack[stack.length - 1];
    if (m[1]) {
      const node: WktNode = { keyword: m[1].toUpperCase(), number: null, children: [] };
      top.children.push(node);
      stack.push(node);
    } else if (m[2]) {
      top.number ??= Number(m[2]);
    } else if ((m[0] === ']' || m[0] === ')') && stack.length > 1) {
      stack.pop();
    }
  }
  return root;
}

const PLANE_SYSTEMS = new Set(['PROJCS', 'PROJCRS', 'PROJECTEDCRS', 'LOCAL_CS', 'ENGCRS', 'ENGINEERINGCRS']);

function find(node: WktNode, keywords: ReadonlySet<string>): WktNode | null {
  for (const c of node.children) {
    if (keywords.has(c.keyword)) return c;
    const inside = find(c, keywords);
    if (inside) return inside;
  }
  return null;
}

/** The unit of the map coordinates a WKT describes; null when it does not say (or has degrees). */
export function unitFromWkt(wkt: string | undefined): LengthUnit | null {
  if (!wkt) return null;
  const plane = find(parseWkt(wkt), PLANE_SYSTEMS);
  if (!plane) return null;
  const isUnit = (n: WktNode): boolean => n.keyword === 'UNIT' || n.keyword === 'LENGTHUNIT';
  // WKT 2 may give the unit per axis instead of once for the system.
  const unit = plane.children.find(isUnit) ?? plane.children.find((n) => n.keyword === 'AXIS')?.children.find(isUnit);
  return unit?.number ? unitOfFactor(unit.number) : null;
}

/** The unit named by an EPSG unit code (LAS files without WKT carry one in their GeoKeys). */
export function unitFromEpsgCode(code: number | undefined): LengthUnit | null {
  if (!code) return null;
  return code === 9001 ? 'm' : code === 9002 || code === 9003 ? 'ft' : 'units';
}

/** The unit of a scene from those its items name; `before` when none does. */
export function commonUnit(named: Iterable<LengthUnit | null>, before: LengthUnit): LengthUnit {
  let out: LengthUnit | null = null;
  for (const u of named) {
    if (!u) continue;
    if (out && out !== u) return 'units';
    out = u;
  }
  return out ?? before;
}

const trim = (v: number, digits: number): string => String(Number(v.toPrecision(digits)));

/** "2.5 m", "4.2 cm", "3 mm" or "0.14 ft": metres get smaller names, other units decimals. */
export function shortLength(v: number, digits = 3, unit: LengthUnit = shown): string {
  if (unit !== 'm') return `${trim(v, digits)} ${unit}`;
  const a = Math.abs(v);
  if (a >= 1000) return `${trim(v / 1000, digits)} km`;
  if (a >= 1 || a === 0) return `${trim(v, digits)} m`;
  return a >= 0.01 ? `${trim(v * 100, digits)} cm` : `${trim(v * 1000, digits)} mm`;
}

/** An alignment error: always mm in a metre scene, so two results are easy to compare. */
export const errorLength = (v: number): string => (shown === 'm' ? `${(v * 1000).toFixed(2)} mm` : shortLength(v));

/** A count per area or the like: whole from 10 up, three digits below (points per square foot can be under 1). */
export const shortNumber = (v: number): string => (Math.abs(v) >= 10 ? v.toFixed(0) : trim(v, 3));

/** The label of a recipe setting: lengths are declared as 'm' and shown in the scene's unit. */
export const settingUnit = (declared: string | undefined, unit: LengthUnit = shown): string | undefined =>
  declared === 'm' ? unit : declared;
