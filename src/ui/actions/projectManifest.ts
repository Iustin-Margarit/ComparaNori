/** The `.cnoriproj` manifest: its types and the pure steps that turn it back into a scene. */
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
  vertices: number[];
  lineIndices: number[];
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
  meshDisplay?: MeshDisplaySettings;
  /** Archive entry name inside `.cnoriproj`, e.g. `assets/a_0_ent_1.cnori` */
  assetEntry?: string;
  /** BL-114: the scalar field a cloud's tiles showed; its `.cnori` asset always carries the default. */
  scalarField?: string;
  /** BL-114: file name the item was first loaded from (no folder); gives the default export format. */
  sourceName?: string;
  /** BL-114: a mesh's global shift when saved; loading its asset picks a shift of its own. */
  globalShift?: [number, number, number];
  /** Inline vector polyline geometry (DXF/SHP contours). */
  vectorData?: ProjectPolylineDataManifest;
}

export interface ProjectManifestV1 {
  formatVersion: 1;
  appName: string;
  savedAt: string;
  rootOrder: string[];
  childOrder: Record<string, string[]>;
  entities: ProjectEntityManifest[];
  camera?: ProjectCameraManifest;
  /** BL-114: the scene frame `camera` and the annotations' `worldXyz` are in. */
  sceneOrigin?: [number, number, number] | null;
  annotations?: PersistentAnnotation[];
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
