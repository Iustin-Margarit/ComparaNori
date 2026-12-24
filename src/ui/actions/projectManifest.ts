/** The `.cnoriproj` manifest: its types and the pure steps that turn it back into a scene. */
import { type LengthUnit } from '@shared/units';
import type { CloudDisplaySettings, CloudSummary, OctreeMeta } from '@shared/ipc';
import type { ProjectionMode } from '@engine/camera/cadCamera';
import { displayTransform } from '@engine/scene/sceneFrame';
import { carriedScalarField } from '@ui/components/histogramBinding';
import {
  getOrderedChildIds,
  type MeshDisplaySettings,
  type SceneEntity,
  type VectorLayerData,
} from '@ui/stores/sceneStore';
import type { PersistentAnnotation } from '@ui/stores/toolStore';
import { limitView, type CameraView } from '@engine/film/cameraPath';
import { fitGaps, MAX_FLYTHROUGH_VIEWS, newPictureKey, newViewId, type FlythroughView, type Trip } from '@ui/stores/flythroughStore';

export interface ProjectCameraManifest {
  target: [number, number, number];
  yaw: number;
  pitch: number;
  distance: number;
  fovDeg: number;
  projection: ProjectionMode;
  sceneRadius: number;
}

export interface ProjectPolylineDataManifest {
  sourcePath: string;
  crsWkt: string;
  polylineCount: number;
  vertexCount: number;
  globalShift: [number, number, number];
  layers: string[];
  /** Only in files written before BL-121; since then the geometry is the entity's `assetEntry`. */
  vertices?: number[];
  lineIndices?: number[];
  localBounds: VectorLayerData['geometry']['localBounds'];
}

export interface ProjectEntityManifest {
  id: string;
  kind: SceneEntity['kind'];
  name: string;
  parentId: string | null;
  visible: boolean;
  expanded: boolean;
  transform: number[];
  display: CloudDisplaySettings;
  /** BL-144: `display` has a range of heights. Older projects can hold another field's range there. */
  heightRange?: true;
  meshDisplay?: MeshDisplaySettings;
  /** Archive entry name inside `.cnoriproj`, e.g. `assets/a_0_ent_1.cnori` */
  assetEntry?: string;
  /** BL-114: the scalar field a cloud's tiles showed; its `.cnori` asset always carries the default. */
  scalarField?: string;
  /** BL-114: file name the item was first loaded from (no folder); gives the default export format. */
  sourceName?: string;
  /** BL-114: a mesh's global shift when saved; loading its asset picks a shift of its own. */
  globalShift?: [number, number, number];
  /** What a polyline item (DXF/SHP contours) keeps besides its geometry. */
  vectorData?: ProjectPolylineDataManifest;
}

/**
 * Version 2 (BL-121) differs from 1 only in polylines kept as assets. A program that knows version 1
 * would open them as empty items, so a file that has any says 2 and is refused there; a file without
 * polylines still says 1.
 */
export const PROJECT_FORMAT_VERSIONS: readonly number[] = [1, 2];

export interface ProjectManifest {
  formatVersion: 1 | 2;
  appName: string;
  savedAt: string;
  rootOrder: string[];
  childOrder: Record<string, string[]>;
  entities: ProjectEntityManifest[];
  camera?: ProjectCameraManifest;
  /** BL-114: the scene frame `camera` and the annotations' `worldXyz` are in. */
  /** 12.1c: absent in projects saved before it. */
  lengthUnit?: LengthUnit;
  sceneOrigin?: [number, number, number] | null;
  annotations?: PersistentAnnotation[];
  /** Phase 8.7: the views of the flythrough video. Versions without it skip this field. */
  flythrough?: ProjectFlythroughManifest;
}

export interface ProjectFlythroughManifest {
  views: Array<{ camera: ProjectCameraManifest; origin: [number, number, number] | null; picture?: string }>;
  /** Seconds between the views. */
  gaps: number[];
  gentle: boolean;
}

const PICTURE_START = 'data:image/jpeg;base64,';
const MAX_PICTURE_LENGTH = 200_000;

export function flythroughToManifest(trip: Trip, pictures: Readonly<Record<string, string>>): ProjectFlythroughManifest | undefined {
  if (trip.views.length === 0) return undefined;
  return {
    views: trip.views.map((v) => ({
      camera: { ...v.camera, target: [...v.camera.target] },
      origin: v.origin,
      ...(pictures[v.picture] ? { picture: pictures[v.picture] } : {}),
    })),
    gaps: [...trip.gaps],
    gentle: trip.gentle,
  };
}

function readCamera(raw: unknown): CameraView | null {
  const c = raw as Partial<ProjectCameraManifest> | null | undefined;
  const target = toVec3(c?.target);
  const inRange = (v: unknown, lo: number, hi: number): v is number => typeof v === 'number' && v >= lo && v <= hi;
  if (
    !c ||
    !target ||
    !inRange(c.yaw, -1e6, 1e6) ||
    !inRange(c.pitch, -1.6, 1.6) ||
    !inRange(c.distance, 1e-9, 1e12) ||
    !inRange(c.fovDeg, 1, 175) ||
    !inRange(c.sceneRadius, 1e-9, 1e12) ||
    (c.projection !== 'perspective' && c.projection !== 'orthographic')
  ) {
    return null;
  }
  return limitView({ target, yaw: c.yaw, pitch: c.pitch, distance: c.distance, fovDeg: c.fovDeg, projection: c.projection, sceneRadius: c.sceneRadius });
}

/** The views in a project file (untrusted); null when it has none. Throws when they are damaged. */
export function flythroughFromManifest(raw: unknown): { trip: Trip; pictures: Record<string, string> } | null {
  if (raw === undefined || raw === null) return null;
  const f = raw as Partial<ProjectFlythroughManifest>;
  if (!Array.isArray(f.views) || !Array.isArray(f.gaps) || f.views.length > MAX_FLYTHROUGH_VIEWS) {
    throw new Error('Malformed project: unreadable video views');
  }
  const pictures: Record<string, string> = {};
  const views = f.views.map((v): FlythroughView => {
    const camera = readCamera(v?.camera);
    const origin = v?.origin == null ? null : toVec3(v.origin);
    if (!camera || (v.origin != null && !origin)) throw new Error('Malformed project: unreadable video view');
    const picture = newPictureKey();
    if (typeof v.picture === 'string' && v.picture.startsWith(PICTURE_START) && v.picture.length <= MAX_PICTURE_LENGTH) {
      pictures[picture] = v.picture;
    }
    return { id: newViewId(), camera, origin, picture };
  });
  if (views.length === 0) return null;
  return { trip: { views, gaps: fitGaps(f.gaps, views.length), gentle: f.gentle !== false }, pictures };
}

/**
 * The field a reopened cloud's tiles must be rebuilt with to look as saved, or undefined when the
 * tiles are fine: the display does not use the scalar, already carries that field, or the cloud
 * does not have it.
 */
export function scalarFieldToRestore(
  m: Pick<ProjectEntityManifest, 'scalarField' | 'display'>,
  meta: OctreeMeta,
  cloud: CloudSummary | null
): string | undefined {
  const field = m.scalarField;
  if (!field || !cloud || field === carriedScalarField(meta)) return undefined;
  const d = m.display;
  const usesScalar =
    d?.colorMode === 'scalar' || Boolean(d?.hideOutsideScalarRange) || (d?.colorMode === 'auto' && !meta.hasRgb);
  return usesScalar && cloud.scalarFieldNames.includes(field) ? field : undefined;
}

export function toVec3(v: unknown): [number, number, number] | null {
  if (!Array.isArray(v) || v.length !== 3 || !v.every((x) => typeof x === 'number' && Number.isFinite(x))) return null;
  return [v[0], v[1], v[2]];
}

/**
 * A mesh's entity transform acts on coordinates relative to its global shift. When the reloaded
 * mesh took another shift, the same matrix would turn or scale it about another point: with
 * `d = saved − loaded` this returns `T(d) · M · T(−d)`, which places every vertex where it was.
 */
export function transformForShift(
  transform: readonly number[],
  saved: readonly [number, number, number],
  loaded: readonly [number, number, number]
): number[] {
  const d: [number, number, number] = [saved[0] - loaded[0], saved[1] - loaded[1], saved[2] - loaded[2]];
  if (d[0] === 0 && d[1] === 0 && d[2] === 0) return [...transform];
  const m = [...transform];
  for (let r = 0; r < 4; ++r) {
    m[r * 4 + 3] = transform[r * 4 + 3] - (transform[r * 4] * d[0] + transform[r * 4 + 1] * d[1] + transform[r * 4 + 2] * d[2]);
  }
  return displayTransform(m, d, [0, 0, 0]);
}

/**
 * The restored tree, made consistent whatever the file says (a project file is untrusted input):
 * a parent is an existing folder and never its own descendant (visibility and the DB Tree walk up
 * the parents), each root is listed once, and every folder lists exactly its children.
 */
export function buildProjectTree(
  entities: Record<string, SceneEntity>,
  rootOrder: readonly string[],
  childOrder: Readonly<Record<string, readonly string[]>>
): { rootOrder: string[]; childOrder: Record<string, string[]> } {
  for (const ent of Object.values(entities)) {
    if (ent.parentId !== null && entities[ent.parentId]?.kind !== 'group') ent.parentId = null;
  }
  for (const ent of Object.values(entities)) {
    const seen = new Set<string>([ent.id]);
    for (let cur = ent; cur.parentId !== null; cur = entities[cur.parentId]) {
      if (seen.has(cur.parentId)) {
        cur.parentId = null; // closes a loop: this folder becomes a root
        break;
      }
      seen.add(cur.parentId);
    }
  }
  const roots = new Set(rootOrder.filter((id) => entities[id]?.parentId === null));
  const children: Record<string, string[]> = {};
  for (const ent of Object.values(entities)) {
    if (ent.parentId === null) roots.add(ent.id);
    if (ent.kind !== 'group') continue;
    const listed = childOrder[ent.id];
    children[ent.id] = getOrderedChildIds(entities, { [ent.id]: [...new Set(Array.isArray(listed) ? listed : [])] }, ent.id);
  }
  return { rootOrder: [...roots], childOrder: children };
}
