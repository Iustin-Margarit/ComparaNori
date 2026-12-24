import { displayAfterEdit } from '@ui/components/colorRange';
import { create, type StateCreator } from 'zustand';
import type {
  Aabb3,
  CloudDisplaySettings,
  CloudSummary,
  ColorRampId,
  EntityTransformArg,
  GpuBackend,
  GpuCapabilityInfo,
  LabeledPoint,
  MeshShadingMode,
  MeshSummary,
  NativeSystemInfo,
  OctreeMeta,
  RenderSettings,
  RenderStats,
} from '@shared/ipc';
import type { ProjectionMode } from '@engine/camera/cadCamera';
import { displayTransform, reconcileSceneOrigin } from '@engine/scene/sceneFrame';
import { commonUnit, setCurrentUnit, unitFromEpsgCode, unitFromWkt, type LengthUnit } from '@shared/units';
import { isCancelledError } from '@shared/engineProtocol';
import { describeCancel } from '@ui/format';
import { useHistoryStore } from './historyStore';
import type { LogNote } from './toastStore';

export const IDENTITY_MAT4: readonly number[] = [
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
];

export function multiplyMat4RowMajor(a: readonly number[], b: readonly number[]): number[] {
  const out = new Array<number>(16).fill(0);
  for (let r = 0; r < 4; ++r) {
    for (let c = 0; c < 4; ++c) {
      out[r * 4 + c] =
        a[r * 4 + 0] * b[0 * 4 + c] +
        a[r * 4 + 1] * b[1 * 4 + c] +
        a[r * 4 + 2] * b[2 * 4 + c] +
        a[r * 4 + 3] * b[3 * 4 + c];
    }
  }
  return out;
}

export function buildTrsMatrix4(
  tx: number,
  ty: number,
  tz: number,
  rxDeg: number,
  ryDeg: number,
  rzDeg: number
): number[] {
  const rad = Math.PI / 180;
  const cx = Math.cos(rxDeg * rad), sx = Math.sin(rxDeg * rad);
  const cy = Math.cos(ryDeg * rad), sy = Math.sin(ryDeg * rad);
  const cz = Math.cos(rzDeg * rad), sz = Math.sin(rzDeg * rad);

  // R = Rz * Ry * Rx
  const r00 = cz * cy;
  const r01 = cz * sy * sx - sz * cx;
  const r02 = cz * sy * cx + sz * sx;
  const r10 = sz * cy;
  const r11 = sz * sy * sx + cz * cx;
  const r12 = sz * sy * cx - cz * sx;
  const r20 = -sy;
  const r21 = cy * sx;
  const r22 = cy * cx;

  return [
    r00, r01, r02, tx,
    r10, r11, r12, ty,
    r20, r21, r22, tz,
    0, 0, 0, 1,
  ];
}

/** Inverts an affine 4x4 matrix (used for Apply Inverse Transformation). */
export function invertAffineMat4(m: readonly number[]): number[] | null {
  const a00 = m[0], a01 = m[1], a02 = m[2], tx = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], ty = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], tz = m[11];

  const c00 = a11 * a22 - a12 * a21;
  const c01 = a12 * a20 - a10 * a22;
  const c02 = a10 * a21 - a11 * a20;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (Math.abs(det) < 1e-12) return null;
  const invDet = 1.0 / det;

  const i00 = c00 * invDet;
  const i01 = (a02 * a21 - a01 * a22) * invDet;
  const i02 = (a01 * a12 - a02 * a11) * invDet;
  const i10 = c01 * invDet;
  const i11 = (a00 * a22 - a02 * a20) * invDet;
  const i12 = (a02 * a10 - a00 * a12) * invDet;
  const i20 = c02 * invDet;
  const i21 = (a01 * a20 - a00 * a21) * invDet;
  const i22 = (a00 * a11 - a01 * a10) * invDet;

  return [
    i00, i01, i02, -(i00 * tx + i01 * ty + i02 * tz),
    i10, i11, i12, -(i10 * tx + i11 * ty + i12 * tz),
    i20, i21, i22, -(i20 * tx + i21 * ty + i22 * tz),
    0, 0, 0, 1,
  ];
}

/** Parses 16 whitespace/comma/semicolon-separated numbers (compatible with CloudCompare Console output). */
export function parseMatrix4Text(text: string): number[] | null {
  const cleaned = text.replace(/\[[^\]]*\]/g, ' '); // strip optional [14:26:09] timestamp prefix!
  const matches = cleaned.match(/[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g);
  if (!matches || matches.length < 16) return null;
  const nums = matches.slice(0, 16).map(Number);
  if (nums.some((n) => !Number.isFinite(n))) return null;
  return nums;
}

export function formatMatrix4Text(m: readonly number[]): string {
  const lines: string[] = [];
  for (let r = 0; r < 4; ++r) {
    lines.push(
      `${m[r * 4 + 0].toFixed(6)} ${m[r * 4 + 1].toFixed(6)} ${m[r * 4 + 2].toFixed(6)} ${m[r * 4 + 3].toFixed(6)}`
    );
  }
  return lines.join('\n');
}

export function buildAxisAngleMatrix4(
  ax: number,
  ay: number,
  az: number,
  angleDeg: number,
  tx = 0,
  ty = 0,
  tz = 0
): number[] {
  const len = Math.hypot(ax, ay, az);
  if (len < 1e-12) {
    return [1, 0, 0, tx, 0, 1, 0, ty, 0, 0, 1, tz, 0, 0, 0, 1];
  }
  const x = ax / len, y = ay / len, z = az / len;
  const rad = (angleDeg * Math.PI) / 180;
  const c = Math.cos(rad), s = Math.sin(rad), ic = 1 - c;
  return [
    c + x * x * ic, x * y * ic - z * s, x * z * ic + y * s, tx,
    y * x * ic + z * s, c + y * y * ic, y * z * ic - x * s, ty,
    z * x * ic - y * s, z * y * ic + x * s, c + z * z * ic, tz,
    0, 0, 0, 1,
  ];
}

export function buildFromToAxisMatrix4(
  from: readonly [number, number, number],
  to: readonly [number, number, number]
): number[] {
  const fl = Math.hypot(from[0], from[1], from[2]);
  const tl = Math.hypot(to[0], to[1], to[2]);
  if (fl < 1e-12 || tl < 1e-12) return [...IDENTITY_MAT4];
  const fx = from[0] / fl, fy = from[1] / fl, fz = from[2] / fl;
  const tx = to[0] / tl, ty = to[1] / tl, tz = to[2] / tl;
  const dot = Math.max(-1, Math.min(1, fx * tx + fy * ty + fz * tz));
  if (dot > 0.999999) return [...IDENTITY_MAT4];
  if (dot < -0.999999) {
    const ox = Math.abs(fx) < 0.9 ? 1 : 0;
    const oy = Math.abs(fx) < 0.9 ? 0 : 1;
    const cx = fy * 0 - fz * oy;
    const cy = fz * ox - fx * 0;
    const cz = fx * oy - fy * ox;
    return buildAxisAngleMatrix4(cx, cy, cz, 180);
  }
  const cx = fy * tz - fz * ty;
  const cy = fz * tx - fx * tz;
  const cz = fx * ty - fy * tx;
  const angDeg = (Math.acos(dot) * 180) / Math.PI;
  return buildAxisAngleMatrix4(cx, cy, cz, angDeg);
}

export interface MeshDisplaySettings {
  shadingMode: MeshShadingMode;
  wireframe: boolean;
  colorRamp: ColorRampId;
  uniformColor: [number, number, number];
}

export interface SceneEntity {
  id: string;
  kind: 'group' | 'pointcloud' | 'mesh' | 'polylines';
  name: string;
  parentId: string | null;
  visible: boolean;
  expanded: boolean;
  cloudId: number | null;
  octreeMeta: OctreeMeta | null;
  cloudSummary: CloudSummary | null;
  meshId?: number | null;
  meshSummary?: MeshSummary | null;
  meshDisplay?: MeshDisplaySettings;
  meshVersion?: number;
  /** H-34: a DXF / SHP polyline set (engine-packed line geometry; held here, no engine object). */
  vectorData?: VectorLayerData;
  labels: LabeledPoint[];
  transform: number[];
  display: CloudDisplaySettings;
  /** File name of the original source when the engine only knows a temporary copy (reopened projects). */
  sourceName?: string;
}

/** H-34: what a polyline entity keeps of a `VectorLoadResult`. */
export interface VectorLayerData {
  sourcePath: string;
  crsWkt: string;
  polylineCount: number;
  vertexCount: number;
  globalShift: [number, number, number];
  layers: string[];
  /** Passed to the viewport as is; the same object means the same uploaded GPU buffers. */
  geometry: { vertices: Float32Array; lineIndices: Uint32Array; localBounds: Aabb3 };
}

export interface LogEntry {
  id: string;
  timestamp: string;
  level: 'info' | 'ok' | 'warn' | 'error';
  message: string;
  /** 11.8: how its notification reads and what it offers; see src/ui/feedback.ts. */
  note?: LogNote;
}

interface SceneState {
  entities: Record<string, SceneEntity>;
  rootOrder: string[];
  /** Ordered direct-child IDs per group entity (falls back to insertion order for unlisted children). */
  childOrder: Record<string, string[]>;
  /**
   * BL-074: absolute (double) origin of the viewport's scene frame. Set from the first entity with
   * a global shift, kept while any such entity remains, cleared when none does. Maintained by the
   * store on every change of `entities`; never set it directly.
   */
  sceneOrigin: [number, number, number] | null;
  /**
   * 12.1c: what lengths are shown in: the unit the clouds' coordinate systems name, 'm' when none
   * does. Kept while the scene is not empty (a mesh made from a cloud in feet names no unit). Set by
   * the store on every change of `entities`; coordinates are never converted.
   */
  lengthUnit: LengthUnit;
  selectedIds: string[];
  searchQuery: string;

  renderSettings: RenderSettings;
  preferredBackend: GpuBackend;
  projection: ProjectionMode;
  sysInfo: NativeSystemInfo | null;
  gpuInfo: GpuCapabilityInfo | null;
  stats: RenderStats | null;
  logs: LogEntry[];
  commandPaletteOpen: boolean;
  transformModalOpen: boolean;
  /** True when the workspace has unsaved changes since last New Scene / Save Project / Open Project. */
  projectDirty: boolean;
  /** Path of the currently open or last-saved `.cnoriproj` file, if any. */
  currentProjectPath: string | null;

  // Low-level mutators
  setProjectState: (dirty: boolean, projectPath?: string | null) => void;
  restoreProjectTree: (params: {
    entities: Record<string, SceneEntity>;
    rootOrder: string[];
    childOrder: Record<string, string[]>;
    projectPath: string;
    /** The scene origin the project was saved with (it stays while any item has a shift). */
    sceneOrigin?: [number, number, number] | null;
    lengthUnit?: LengthUnit;
  }) => void;
  clearScene: () => void;
  setSysInfo: (info: NativeSystemInfo) => void;
  setGpuInfo: (info: GpuCapabilityInfo) => void;
  setStats: (stats: RenderStats) => void;
  setProjection: (proj: ProjectionMode) => void;
  setPreferredBackend: (backend: GpuBackend) => void;
  updateRenderSettings: (patch: Partial<RenderSettings>) => void;
  setSearchQuery: (q: string) => void;
  setCommandPaletteOpen: (open: boolean) => void;
  setTransformModalOpen: (open: boolean) => void;
  /** A cancel reported as an error is logged as information (11.8). */
  log: (level: LogEntry['level'], message: string, note?: LogNote) => void;
  clearLogs: () => void;

  // Selection
  selectEntity: (id: string, multi?: boolean) => void;
  setSelectedIds: (ids: string[]) => void;
  clearSelection: () => void;

  // Entity creation (returns new entity ID)
  addPointCloudEntity: (params: {
    name: string;
    cloudId: number | null;
    octreeMeta: OctreeMeta;
    cloudSummary?: CloudSummary | null;
    labels?: LabeledPoint[];
    parentId?: string | null;
    recordUndo?: boolean;
    /** Row-major 4x4 entity transform; identity when omitted. Outputs derived from another
     *  entity's local points pass that entity's transform (BL-079). */
    transform?: readonly number[];
  }) => string;
  addMeshEntity: (params: {
    name: string;
    meshSummary: MeshSummary;
    parentId?: string | null;
    recordUndo?: boolean;
    transform?: readonly number[];
  }) => string;
  addPolylineEntity: (params: {
    name: string;
    vectorData: VectorLayerData;
    parentId?: string | null;
    recordUndo?: boolean;
  }) => string;
  updateMeshDisplay: (id: string, patch: Partial<MeshDisplaySettings>) => void;
  /** Shows `meshSummary` on a mesh entity, at `transform`. */
  updateMeshSummary: (id: string, meshSummary: MeshSummary, transform: readonly number[]) => void;

  // Undoable Scene Tree & Inspector operations
  toggleVisibility: (id: string) => void;
  /** BL-108: reveals an entity and any hidden ancestor groups in one undo step. */
  showEntity: (id: string) => void;
  /** Batch visibility update (e.g., Show All / Hide Selection) as one undo step. */
  setVisibilityBatch: (ids: string[], visible: boolean, label?: string) => void;
  /** CloudCompare-style Isolate: show only these entities (and their descendants/ancestors), hide all others. */
  isolateEntities: (ids: string[]) => void;
  toggleExpanded: (id: string) => void;
  setAllGroupsExpanded: (expanded: boolean) => void;
  renameEntity: (id: string, newName: string) => void;
  updateCloudDisplay: (id: string, patch: Partial<CloudDisplaySettings>, recordUndo?: boolean) => void;
  /** 10.13 L1: display patches for several clouds as one undo step. */
  updateCloudDisplays: (patches: Record<string, Partial<CloudDisplaySettings>>, label: string) => void;
  /** False when the entity no longer exists (nothing was updated). */
  updateCloudEntityData: (
    id: string,
    cloudSummary: CloudSummary,
    octreeMeta?: OctreeMeta,
    labels?: LabeledPoint[],
    /** BL-086: the entity transform that belongs to this data; unchanged when omitted. */
    transform?: readonly number[]
  ) => boolean;
  /**
   * BL-076: gives a view-only point cloud entity the cloud a deferred `.cnori` open verified
   * (not undoable: it completes the open). False when the entity is gone or shows another
   * octree; the caller then releases the cloud.
   */
  attachVerifiedCloud: (id: string, octreeId: number, cloudSummary: CloudSummary, labels: LabeledPoint[]) => boolean;
  /**
   * BL-076 review F-01: records the undoable "Add" step of a root entity already in the scene
   * (added with `recordUndo: false` while its open was still verifying). Undo removes it; redo
   * re-inserts it as it was when undo removed it. False when the entity is gone.
   */
  recordEntityAdd: (id: string) => boolean;
  /**
   * BL-076 review F-01: removes a root entity with no history step, so nothing can bring it back
   * and its native data is released at once (an open that failed verification or was cancelled).
   */
  discardEntity: (id: string) => void;
  /**
   * 12.1a: each reopened item takes the place of the lost one: its name, folder, position, visibility
   * and colours. The lost items, and the folders the reopened ones came in, go. Not undoable.
   */
  replaceLostItems: (pairs: ReadonlyArray<{ lostId: string; newId: string }>) => void;
  applyMatrixTransform: (id: string, deltaMat16RowMajor: number[], label?: string) => void;
  setEntityTransformRaw: (id: string, mat16RowMajor: number[]) => void;
  commitEntityTransform: (
    id: string,
    prevMat16RowMajor: number[],
    nextMat16RowMajor: number[],
    label?: string
  ) => void;
  resetTransform: (id: string) => void;
  createGroup: (name?: string, childIds?: string[]) => string;
  /** Dissolves a group folder, promoting its direct children to its parent at the folder's position. */
  ungroupEntity: (groupId: string) => boolean;
  /** Drag-and-drop / reparent & reorder entities into a group (or root when targetParentId is null). */
  moveEntities: (
    ids: string[],
    targetParentId: string | null,
    insertPos?: { refId: string; position: 'before' | 'after' } | null
  ) => boolean;
  removeEntities: (ids: string[]) => void;
  resetStore: () => void;
}

let nextEntitySeq = 1;

/** A new entity id: unique for the session, never reused. */
export function newEntityId(prefix: 'ent' | 'grp'): string {
  return `${prefix}-${nextEntitySeq++}`;
}
let nextLogSeq = 1;

function nowTimeStr(): string {
  const d = new Date();
  return d.toTimeString().slice(0, 8);
}

export function defaultDisplayForOctree(meta: OctreeMeta): CloudDisplaySettings {
  return {
    colorMode: meta.hasRgb ? 'auto' : 'scalar',
    // Intensity-only laser scans (PTX/E57/LAS without RGB) render as crisp grayscale reflectance
    // (CloudCompare convention) instead of neon rainbow.
    colorRamp: !meta.hasRgb && meta.hasIntensity ? 'grayscale' : 'bgyr',
    scalarDisplayMin: meta.scalarMin,
    scalarDisplayMax: meta.scalarMax > meta.scalarMin ? meta.scalarMax : meta.scalarMin + 1,
    hideOutsideScalarRange: false,
    uniformColor: [0.78, 0.88, 0.98],
  };
}

export function isEntityEffectivelyVisible(
  entities: Record<string, SceneEntity>,
  id: string
): boolean {
  let cur: SceneEntity | undefined = entities[id];
  while (cur) {
    if (!cur.visible) return false;
    cur = cur.parentId ? entities[cur.parentId] : undefined;
  }
  return true;
}

/** Direct children of `parentId` in `childOrder` order, appending any unlisted children deterministically. */
export function getOrderedChildIds(
  entities: Readonly<Record<string, SceneEntity>>,
  childOrder: Readonly<Record<string, string[]>>,
  parentId: string
): string[] {
  const listed = (childOrder[parentId] ?? []).filter(
    (id) => entities[id] && entities[id].parentId === parentId
  );
  const seen = new Set(listed);
  const out = [...listed];
  for (const ent of Object.values(entities)) {
    if (ent.parentId === parentId && !seen.has(ent.id)) {
      seen.add(ent.id);
      out.push(ent.id);
    }
  }
  return out;
}

/** True when `candidateId` equals `ancestorId` or has `ancestorId` on its `parentId` chain. */
export function isDescendantOf(
  entities: Readonly<Record<string, SceneEntity>>,
  candidateId: string,
  ancestorId: string
): boolean {
  const visited = new Set<string>();
  let cur: string | null = candidateId;
  while (cur && !visited.has(cur)) {
    if (cur === ancestorId) return true;
    visited.add(cur);
    cur = entities[cur]?.parentId ?? null;
  }
  return false;
}

/** Drops any ID whose ancestor is already present in `ids` so moving/grouping preserves inner folder structure. */
export function pruneNestedIds(
  entities: Readonly<Record<string, SceneEntity>>,
  ids: readonly string[]
): string[] {
  const valid: string[] = [];
  const seen = new Set<string>();
  for (const id of ids) {
    if (entities[id] && !seen.has(id)) {
      seen.add(id);
      valid.push(id);
    }
  }
  return valid.filter((id) => {
    let cur = entities[id]?.parentId ?? null;
    const guard = new Set<string>([id]);
    while (cur && !guard.has(cur)) {
      if (seen.has(cur)) return false;
      guard.add(cur);
      cur = entities[cur]?.parentId ?? null;
    }
    return true;
  });
}

/** Returns true if moving `ids` into `targetParentId` (null = root) is valid and cycle-free. */
export function canMoveEntities(
  entities: Readonly<Record<string, SceneEntity>>,
  ids: readonly string[],
  targetParentId: string | null
): boolean {
  const roots = pruneNestedIds(entities, ids);
  if (roots.length === 0) return false;
  if (targetParentId !== null) {
    const target = entities[targetParentId];
    if (!target || target.kind !== 'group') return false;
    for (const id of roots) {
      if (isDescendantOf(entities, targetParentId, id)) return false;
    }
  }
  return true;
}

function appendChildOrder(
  childOrder: Readonly<Record<string, string[]>>,
  parentId: string | null,
  id: string
): Record<string, string[]> {
  if (!parentId) return { ...childOrder };
  const prev = childOrder[parentId] ?? [];
  if (prev.includes(id)) return { ...childOrder };
  return { ...childOrder, [parentId]: [...prev, id] };
}

function removeFromChildOrders(
  childOrder: Readonly<Record<string, string[]>>,
  removeSet: ReadonlySet<string>
): Record<string, string[]> {
  const next: Record<string, string[]> = {};
  for (const [pid, list] of Object.entries(childOrder)) {
    if (removeSet.has(pid)) continue;
    const filtered = list.filter((id) => !removeSet.has(id));
    if (filtered.length > 0) next[pid] = filtered;
  }
  return next;
}

/**
 * 10.12 P3: the selected entities with every selected group replaced by its non-group
 * descendants (deduplicated, selection order kept). Used by the selection BBox, which drew
 * nothing for a selected group.
 */
export function expandGroupSelection(
  entities: Readonly<Record<string, SceneEntity>>,
  selectedIds: readonly string[]
): string[] {
  const children = new Map<string, string[]>();
  for (const e of Object.values(entities)) {
    if (e.parentId) {
      const list = children.get(e.parentId);
      if (list) list.push(e.id);
      else children.set(e.parentId, [e.id]);
    }
  }
  const out: string[] = [];
  const seen = new Set<string>();
  const visit = (id: string) => {
    if (seen.has(id)) return;
    seen.add(id);
    const e = entities[id];
    if (!e) return;
    if (e.kind === 'group') {
      for (const c of children.get(id) ?? []) visit(c);
    } else {
      out.push(id);
    }
  };
  for (const id of selectedIds) visit(id);
  return out;
}

/** Collects all unique saveable point clouds & meshes from `selectedIds` (recursively expanding folders). */
export function collectSaveableEntityIds(
  entities: Readonly<Record<string, SceneEntity>>,
  selectedIds: readonly string[]
): string[] {
  return expandGroupSelection(entities, selectedIds).filter((id) => {
    const e = entities[id];
    return e?.kind === 'pointcloud' || e?.kind === 'mesh';
  });
}

/** 10.13 L2: a labeled target point placed in the viewport's scene frame. */
export interface TargetMarker {
  entityId: string;
  label: string;
  world: [number, number, number];
  /** The cloud's solid colour when it is shown in one, else null (draw in the accent ink). */
  color: [number, number, number] | null;
}

/**
 * 10.13 L2: the labeled target points of every visible point cloud, in scene-frame coordinates
 * (labels are global; local = global − shift, then the entity's display transform). Clouds with
 * more than `maxPerCloud` labels are skipped: markers are for target / control-point clouds.
 */
export function targetMarkersOf(
  entities: Readonly<Record<string, SceneEntity>>,
  sceneOrigin: readonly [number, number, number] | null,
  maxPerCloud = 500
): TargetMarker[] {
  const out: TargetMarker[] = [];
  for (const e of Object.values(entities)) {
    if (e.kind !== 'pointcloud' || e.labels.length === 0 || e.labels.length > maxPerCloud) continue;
    if (!isEntityEffectivelyVisible(entities as Record<string, SceneEntity>, e.id)) continue;
    const shift = entityGlobalShift(e) ?? [0, 0, 0];
    const m = displayTransformOf(e, sceneOrigin);
    const color = e.display.colorMode === 'uniform' ? e.display.uniformColor : null;
    for (const l of e.labels) {
      const lx = l.x - shift[0];
      const ly = l.y - shift[1];
      const lz = l.z - shift[2];
      out.push({
        entityId: e.id,
        label: l.label,
        world: [
          m[0] * lx + m[1] * ly + m[2] * lz + m[3],
          m[4] * lx + m[5] * ly + m[6] * lz + m[7],
          m[8] * lx + m[9] * ly + m[10] * lz + m[11],
        ],
        color,
      });
    }
  }
  return out;
}

/** BL-074: an entity's double-precision global shift (absolute = transform · local + shift); none for groups. */
export function entityGlobalShift(e: SceneEntity): [number, number, number] | undefined {
  switch (e.kind) {
    case 'pointcloud':
      return e.octreeMeta?.globalShift ?? e.cloudSummary?.globalShift;
    case 'mesh':
      return e.meshSummary?.globalShift ?? undefined;
    case 'polylines':
      return e.vectorData?.globalShift;
    default:
      return undefined;
  }
}

/** True when the entity was moved in the scene only (gizmo, scene-node transform): its data was not. */
export function hasUnbakedTransform(e: SceneEntity): boolean {
  return e.transform.some((v, i) => Math.abs(v - IDENTITY_MAT4[i]) > 1e-9);
}

/**
 * BL-086: where the scene shows `e`, for the engine operations that take several entities: its
 * transform when that is not in its data yet, else null (the engine then keeps using its caches).
 */
export function shownTransform(e: SceneEntity): EntityTransformArg {
  return hasUnbakedTransform(e) ? [...e.transform] : null;
}

/**
 * BL-074: the model matrix that places an entity in the viewport's scene frame,
 * `T(shift − sceneOrigin) · transform`. Use it wherever local coordinates meet viewport world space:
 * drawing, picking, clipping, segmentation, slicing, profiles and the gizmo.
 */
export function displayTransformOf(e: SceneEntity, sceneOrigin: readonly [number, number, number] | null): number[] {
  return displayTransform(e.transform, entityGlobalShift(e), sceneOrigin);
}

/**
 * H-34: the global shift new vector data should prefer, so it lines up with what is in the scene:
 * the first point cloud's, else the first mesh's, else the first polyline set's. Since BL-074 the
 * viewport reconciles different shifts; sharing one still keeps the new data's float32 coordinates
 * small. It is also the shift a new scene origin takes.
 */
export function preferredSceneShift(
  entities: Record<string, SceneEntity>,
  rootOrder: readonly string[]
): [number, number, number] | undefined {
  const ordered = [...rootOrder, ...Object.keys(entities).filter((id) => !rootOrder.includes(id))];
  for (const kind of ['pointcloud', 'mesh', 'polylines'] as const) {
    for (const id of ordered) {
      const e = entities[id];
      if (!e || e.kind !== kind) continue;
      const sh = entityGlobalShift(e);
      if (sh) return [sh[0], sh[1], sh[2]];
    }
  }
  return undefined;
}

/** BL-074: the scene origin after `entities` changed (sticky; see `SceneState.sceneOrigin`). */
export function nextSceneOrigin(
  prev: [number, number, number] | null,
  entities: Record<string, SceneEntity>,
  rootOrder: readonly string[]
): [number, number, number] | null {
  const anyShifted = Object.values(entities).some((e) => entityGlobalShift(e) !== undefined);
  return reconcileSceneOrigin(prev, anyShifted, anyShifted && !prev ? preferredSceneShift(entities, rootOrder) : undefined);
}

/** The unit an item's file names; null when it names none. */
export function entityUnit(e: SceneEntity): LengthUnit | null {
  if (e.cloudSummary) return unitFromWkt(e.cloudSummary.crsWkt) ?? unitFromEpsgCode(e.cloudSummary.linearUnitCode);
  return e.vectorData ? unitFromWkt(e.vectorData.crsWkt) : null;
}

/** 12.1c: the scene's unit after `entities` changed (sticky; see `SceneState.lengthUnit`). */
export function nextLengthUnit(prev: LengthUnit, entities: Record<string, SceneEntity>): LengthUnit {
  const items = Object.values(entities);
  return items.length === 0 ? 'm' : commonUnit(items.map(cachedUnit), prev);
}

/** Entities are replaced on every edit, their summaries are not: a WKT is read once. */
const unitCache = new WeakMap<object, LengthUnit | null>();
function cachedUnit(e: SceneEntity): LengthUnit | null {
  const key = e.cloudSummary ?? e.vectorData;
  if (!key) return null;
  let unit = unitCache.get(key);
  if (unit === undefined) unitCache.set(key, (unit = entityUnit(e)));
  return unit;
}

/**
 * BL-074: wraps the store's `set` so that every update that changes `entities` also brings
 * `sceneOrigin` up to date, in the same update (one notification, never a stale origin).
 */
const trackSceneOrigin =
  (config: StateCreator<SceneState>): StateCreator<SceneState> =>
  (set, get, api) => {
    const tracked = ((partial: unknown, replace?: boolean) => {
      set((s) => {
        const patch = (typeof partial === 'function' ? (partial as (st: SceneState) => Partial<SceneState>)(s) : partial) as Partial<SceneState>;
        if (!patch || patch.entities === undefined || patch.entities === s.entities) return patch;
        const origin = nextSceneOrigin(s.sceneOrigin, patch.entities, patch.rootOrder ?? s.rootOrder);
        const nextDirty =
          patch.projectDirty !== undefined
            ? patch.projectDirty
            : Object.keys(patch.entities).length > 0;
        const next: Partial<SceneState> = { ...patch, projectDirty: nextDirty };
        if (origin !== s.sceneOrigin) next.sceneOrigin = origin;
        const unit = nextLengthUnit(s.lengthUnit, patch.entities);
        if (unit !== s.lengthUnit) {
          next.lengthUnit = unit;
          setCurrentUnit(unit); // before React renders with it
        }
        return next;
      }, replace as false | undefined);
    }) as typeof set;
    return config(tracked, get, api);
  };

/** H-34: what the viewport draws for polyline entities (`SceneLineLayer` of the engine). */
export function polylineLayersOf(
  entities: Record<string, SceneEntity>,
  sceneOrigin: readonly [number, number, number] | null = null
): Array<{
  entityId: string;
  geometry: VectorLayerData['geometry'];
  visible: boolean;
  transform: number[];
}> {
  const out = [];
  for (const ent of Object.values(entities)) {
    if (ent.kind !== 'polylines' || !ent.vectorData) continue;
    out.push({
      entityId: ent.id,
      geometry: ent.vectorData.geometry,
      visible: isEntityEffectivelyVisible(entities, ent.id),
      transform: displayTransformOf(ent, sceneOrigin),
    });
  }
  return out;
}

export const useSceneStore = create<SceneState>()(trackSceneOrigin((set, get) => ({
  entities: {},
  rootOrder: [],
  childOrder: {},
  sceneOrigin: null,
  lengthUnit: 'm',
  selectedIds: [],
  searchQuery: '',

  renderSettings: {
    rasterizerMode: 'webgpu-hqs',
    pointSize: 2,
    edlEnabled: true,
    edlStrength: 1.2,
    colorMode: 'auto',
    colorRamp: 'bgyr',
    pointBudget: 12_000_000,
    bgTop: [0.055, 0.227, 0.360],
    bgBottom: [0.020, 0.035, 0.067],
  },
  preferredBackend: 'webgpu',
  projection: 'perspective',
  sysInfo: null,
  gpuInfo: null,
  stats: null,
  logs: [],
  commandPaletteOpen: false,
  transformModalOpen: false,
  projectDirty: false,
  currentProjectPath: null,

  setProjectState: (projectDirty, projectPath) =>
    set((s) => ({
      projectDirty,
      ...(projectPath !== undefined ? { currentProjectPath: projectPath } : { currentProjectPath: s.currentProjectPath }),
    })),

  restoreProjectTree: ({ entities, rootOrder, childOrder, projectPath, sceneOrigin, lengthUnit }) => {
    useHistoryStore.getState().clear();
    set({ sceneOrigin: sceneOrigin ?? null, lengthUnit: lengthUnit ?? 'm' });
    setCurrentUnit(lengthUnit ?? 'm');
    set({
      entities,
      rootOrder: [...rootOrder],
      childOrder: Object.fromEntries(Object.entries(childOrder).map(([k, v]) => [k, [...v]])),
      selectedIds: rootOrder.length > 0 ? [rootOrder[0]] : [],
      projectDirty: false,
      currentProjectPath: projectPath,
    });
  },

  clearScene: () => {
    useHistoryStore.getState().clear();
    set({
      entities: {},
      rootOrder: [],
      childOrder: {},
      selectedIds: [],
      projectDirty: false,
      currentProjectPath: null,
    });
  },

  setSysInfo: (sysInfo) => set({ sysInfo }),
  setGpuInfo: (gpuInfo) => set({ gpuInfo }),
  setStats: (stats) => set({ stats }),
  setProjection: (projection) => set({ projection }),
  setPreferredBackend: (preferredBackend) => set({ preferredBackend }),
  updateRenderSettings: (patch) =>
    set((s) => ({ renderSettings: { ...s.renderSettings, ...patch } })),
  setSearchQuery: (searchQuery) => set({ searchQuery }),
  setCommandPaletteOpen: (commandPaletteOpen) => set({ commandPaletteOpen }),
  setTransformModalOpen: (transformModalOpen) => set({ transformModalOpen }),

  log: (level, message, note) =>
    set((s) => {
      const cancelled = level === 'error' && isCancelledError(message);
      const text = cancelled ? describeCancel(message) : message;
      const entryNote = cancelled ? (note?.quiet ? note : { title: text }) : note;
      return {
        logs: [
          ...s.logs.slice(-249),
          {
            id: `log-${nextLogSeq++}`,
            timestamp: nowTimeStr(),
            level: cancelled ? 'info' : level,
            message: text,
            ...(entryNote ? { note: entryNote } : {}),
          },
        ],
      };
    }),

  clearLogs: () => set({ logs: [] }),

  selectEntity: (id, multi = false) =>
    set((s) => {
      if (!s.entities[id]) return s;
      if (!multi) return { selectedIds: [id] };
      const exists = s.selectedIds.includes(id);
      return {
        selectedIds: exists
          ? s.selectedIds.filter((x) => x !== id)
          : [...s.selectedIds, id],
      };
    }),

  setSelectedIds: (ids) =>
    set((s) => {
      const seen = new Set<string>();
      const valid: string[] = [];
      for (const id of ids) {
        if (s.entities[id] && !seen.has(id)) {
          seen.add(id);
          valid.push(id);
        }
      }
      return { selectedIds: valid };
    }),

  clearSelection: () => set({ selectedIds: [] }),

  addPointCloudEntity: ({
    name,
    cloudId,
    octreeMeta,
    cloudSummary = null,
    labels = [],
    parentId = null,
    recordUndo = true,
    transform = IDENTITY_MAT4,
  }) => {
    const id = newEntityId('ent');
    const entity: SceneEntity = {
      id,
      kind: 'pointcloud',
      name,
      // A job's source folder may have been deleted while it ran: the output goes to the root then,
      // instead of under a parent the DB Tree cannot show.
      parentId: parentId !== null && get().entities[parentId] ? parentId : null,
      visible: true,
      expanded: true,
      cloudId,
      octreeMeta,
      cloudSummary,
      labels,
      transform: [...transform],
      display: defaultDisplayForOctree(octreeMeta),
    };

    // H-07: re-inserted (redo) as it was when undo removed it, not as first created.
    let snapshot = entity;
    const insert = () =>
      set((s) => {
        const pid = snapshot.parentId;
        return {
          entities: { ...s.entities, [id]: snapshot },
          rootOrder: pid === null && !s.rootOrder.includes(id) ? [...s.rootOrder, id] : s.rootOrder,
          childOrder: appendChildOrder(s.childOrder, pid, id),
          selectedIds: [id],
        };
      });

    const remove = () =>
      set((s) => {
        snapshot = s.entities[id] ?? snapshot;
        const next = { ...s.entities };
        delete next[id];
        return {
          entities: next,
          rootOrder: s.rootOrder.filter((x) => x !== id),
          childOrder: removeFromChildOrders(s.childOrder, new Set([id])),
          selectedIds: s.selectedIds.filter((x) => x !== id),
        };
      });

    if (recordUndo) {
      useHistoryStore.getState().executeCommand({
        label: `Add ${name}`,
        execute: insert,
        undo: remove,
        retains: () => (get().entities[id] ? [] : [snapshot]),
      });
    } else {
      insert();
    }
    return id;
  },

  addMeshEntity: ({ name, meshSummary, parentId = null, recordUndo = true, transform = IDENTITY_MAT4 }) => {
    const id = newEntityId('ent');
    const entity: SceneEntity = {
      id,
      kind: 'mesh',
      name,
      // A job's source folder may have been deleted while it ran: the output goes to the root then,
      // instead of under a parent the DB Tree cannot show.
      parentId: parentId !== null && get().entities[parentId] ? parentId : null,
      visible: true,
      expanded: true,
      cloudId: null,
      octreeMeta: null,
      cloudSummary: null,
      meshId: meshSummary.id,
      meshSummary,
      meshDisplay: {
        shadingMode: 'pbr',
        wireframe: false,
        colorRamp: 'turbo',
        uniformColor: [0.85, 0.90, 0.96],
      },
      meshVersion: 1,
      labels: [],
      transform: [...transform],
      display: {
        colorMode: 'auto',
        colorRamp: 'turbo',
        scalarDisplayMin: meshSummary.localBounds.minZ,
        scalarDisplayMax: Math.max(meshSummary.localBounds.maxZ, meshSummary.localBounds.minZ + 1),
        hideOutsideScalarRange: false,
        uniformColor: [0.85, 0.90, 0.96],
      },
    };
    // H-07: re-inserted (redo) as it was when undo removed it, not as first created.
    let snapshot = entity;
    const insert = () =>
      set((s) => {
        const pid = snapshot.parentId;
        return {
          entities: { ...s.entities, [id]: snapshot },
          rootOrder: pid === null && !s.rootOrder.includes(id) ? [...s.rootOrder, id] : s.rootOrder,
          childOrder: appendChildOrder(s.childOrder, pid, id),
          selectedIds: [id],
        };
      });
    const remove = () =>
      set((s) => {
        snapshot = s.entities[id] ?? snapshot;
        const next = { ...s.entities };
        delete next[id];
        return {
          entities: next,
          rootOrder: s.rootOrder.filter((x) => x !== id),
          childOrder: removeFromChildOrders(s.childOrder, new Set([id])),
          selectedIds: s.selectedIds.filter((x) => x !== id),
        };
      });
    if (recordUndo) {
      useHistoryStore.getState().executeCommand({
        label: `Add Mesh ${name}`,
        execute: insert,
        undo: remove,
        retains: () => (get().entities[id] ? [] : [snapshot]),
      });
    } else {
      insert();
    }
    return id;
  },

  addPolylineEntity: ({ name, vectorData, parentId = null, recordUndo = true }) => {
    const id = newEntityId('ent');
    const b = vectorData.geometry.localBounds;
    const entity: SceneEntity = {
      id,
      kind: 'polylines',
      name,
      parentId,
      visible: true,
      expanded: true,
      cloudId: null,
      octreeMeta: null,
      cloudSummary: null,
      vectorData,
      labels: [],
      transform: [...IDENTITY_MAT4],
      display: {
        colorMode: 'rgb',
        colorRamp: 'turbo',
        scalarDisplayMin: b.valid ? b.minZ : 0,
        scalarDisplayMax: b.valid ? Math.max(b.maxZ, b.minZ + 1) : 1,
        hideOutsideScalarRange: false,
        uniformColor: [1, 1, 1],
      },
    };
    let snapshot = entity;
    const insert = () =>
      set((s) => {
        const pid = snapshot.parentId;
        return {
          entities: { ...s.entities, [id]: snapshot },
          rootOrder: pid === null && !s.rootOrder.includes(id) ? [...s.rootOrder, id] : s.rootOrder,
          childOrder: appendChildOrder(s.childOrder, pid, id),
          selectedIds: [id],
        };
      });
    const remove = () =>
      set((s) => {
        snapshot = s.entities[id] ?? snapshot;
        const next = { ...s.entities };
        delete next[id];
        return {
          entities: next,
          rootOrder: s.rootOrder.filter((x) => x !== id),
          childOrder: removeFromChildOrders(s.childOrder, new Set([id])),
          selectedIds: s.selectedIds.filter((x) => x !== id),
        };
      });
    if (recordUndo) {
      // No native object: the geometry lives in the entity, so undo / redo needs no `retains`.
      useHistoryStore.getState().executeCommand({ label: `Add ${name}`, execute: insert, undo: remove });
    } else {
      insert();
    }
    return id;
  },

  updateMeshDisplay: (id, patch) =>
    set((s) => {
      const ent = s.entities[id];
      if (!ent || ent.kind !== 'mesh') return s;
      const cur = ent.meshDisplay ?? {
        shadingMode: 'pbr',
        wireframe: false,
        colorRamp: 'turbo',
        uniformColor: [0.85, 0.90, 0.96] as [number, number, number],
      };
      return {
        entities: {
          ...s.entities,
          [id]: { ...ent, meshDisplay: { ...cur, ...patch } },
        },
      };
    }),

  updateMeshSummary: (id, meshSummary, transform) =>
    set((s) => {
      const ent = s.entities[id];
      if (!ent || ent.kind !== 'mesh') return s;
      return {
        entities: {
          ...s.entities,
          [id]: {
            ...ent,
            meshId: meshSummary.id,
            meshSummary,
            meshVersion: (ent.meshVersion ?? 1) + 1,
            transform: [...transform],
          },
        },
      };
    }),

  toggleVisibility: (id) => {
    const ent = get().entities[id];
    if (!ent) return;
    const prev = ent.visible;
    const next = !prev;
    useHistoryStore.getState().executeCommand({
      label: `${next ? 'Show' : 'Hide'} ${ent.name}`,
      execute: () =>
        set((s) =>
          s.entities[id]
            ? { entities: { ...s.entities, [id]: { ...s.entities[id], visible: next } } }
            : s
        ),
      undo: () =>
        set((s) =>
          s.entities[id]
            ? { entities: { ...s.entities, [id]: { ...s.entities[id], visible: prev } } }
            : s
        ),
    });
  },

  showEntity: (id) => {
    const entities = get().entities;
    const target = entities[id];
    if (!target) return;
    const toReveal: string[] = [];
    let cur: SceneEntity | undefined = target;
    while (cur) {
      if (!cur.visible) toReveal.push(cur.id);
      cur = cur.parentId ? entities[cur.parentId] : undefined;
    }
    if (toReveal.length === 0) return;
    useHistoryStore.getState().executeCommand({
      label: `Show ${target.name}`,
      execute: () =>
        set((s) => {
          const next = { ...s.entities };
          for (const eid of toReveal) {
            if (next[eid]) next[eid] = { ...next[eid], visible: true };
          }
          return { entities: next };
        }),
      undo: () =>
        set((s) => {
          const next = { ...s.entities };
          for (const eid of toReveal) {
            if (next[eid]) next[eid] = { ...next[eid], visible: false };
          }
          return { entities: next };
        }),
    });
  },

  setVisibilityBatch: (ids, visible, label) => {
    const entities = get().entities;
    const prevVis: Record<string, boolean> = {};
    const targetIds = new Set<string>();
    for (const id of ids) {
      if (!entities[id]) continue;
      targetIds.add(id);
      if (visible) {
        // Reveal any hidden ancestor folders too so the entities actually appear in 3D.
        let cur = entities[id].parentId;
        const guard = new Set<string>([id]);
        while (cur && entities[cur] && !guard.has(cur)) {
          guard.add(cur);
          targetIds.add(cur);
          cur = entities[cur].parentId;
        }
      }
    }
    for (const id of targetIds) {
      if (entities[id].visible !== visible) prevVis[id] = entities[id].visible;
    }
    const changedIds = Object.keys(prevVis);
    if (changedIds.length === 0) return;

    useHistoryStore.getState().executeCommand({
      label: label ?? `${visible ? 'Show' : 'Hide'} ${changedIds.length} item${changedIds.length > 1 ? 's' : ''}`,
      execute: () =>
        set((s) => {
          const next = { ...s.entities };
          for (const eid of changedIds) {
            if (next[eid]) next[eid] = { ...next[eid], visible };
          }
          return { entities: next };
        }),
      undo: () =>
        set((s) => {
          const next = { ...s.entities };
          for (const eid of changedIds) {
            if (next[eid]) next[eid] = { ...next[eid], visible: prevVis[eid] };
          }
          return { entities: next };
        }),
    });
  },

  isolateEntities: (ids) => {
    const entities = get().entities;
    const valid = ids.filter((id) => Boolean(entities[id]));
    if (valid.length === 0) return;

    const keepVisible = new Set<string>();
    const addDescendants = (id: string) => {
      if (keepVisible.has(id)) return;
      keepVisible.add(id);
      for (const e of Object.values(entities)) {
        if (e.parentId === id) addDescendants(e.id);
      }
    };
    for (const id of valid) {
      addDescendants(id);
      let cur = entities[id].parentId;
      const guard = new Set<string>([id]);
      while (cur && entities[cur] && !guard.has(cur)) {
        guard.add(cur);
        keepVisible.add(cur);
        cur = entities[cur].parentId;
      }
    }

    const prevVis: Record<string, boolean> = {};
    const nextVis: Record<string, boolean> = {};
    for (const e of Object.values(entities)) {
      const want = keepVisible.has(e.id);
      if (e.visible !== want) {
        prevVis[e.id] = e.visible;
        nextVis[e.id] = want;
      }
    }
    const changedIds = Object.keys(nextVis);
    if (changedIds.length === 0) return;

    const label =
      valid.length === 1 ? `Isolate ${entities[valid[0]].name}` : `Isolate ${valid.length} items`;
    useHistoryStore.getState().executeCommand({
      label,
      execute: () =>
        set((s) => {
          const next = { ...s.entities };
          for (const eid of changedIds) {
            if (next[eid]) next[eid] = { ...next[eid], visible: nextVis[eid] };
          }
          return { entities: next };
        }),
      undo: () =>
        set((s) => {
          const next = { ...s.entities };
          for (const eid of changedIds) {
            if (next[eid]) next[eid] = { ...next[eid], visible: prevVis[eid] };
          }
          return { entities: next };
        }),
    });
  },

  toggleExpanded: (id) =>
    set((s) =>
      s.entities[id]
        ? { entities: { ...s.entities, [id]: { ...s.entities[id], expanded: !s.entities[id].expanded } } }
        : s
    ),

  setAllGroupsExpanded: (expanded) =>
    set((s) => {
      let changed = false;
      const next = { ...s.entities };
      for (const e of Object.values(s.entities)) {
        if (e.kind === 'group' && e.expanded !== expanded) {
          next[e.id] = { ...e, expanded };
          changed = true;
        }
      }
      return changed ? { entities: next } : s;
    }),

  renameEntity: (id, newName) => {
    const trimmed = newName.trim();
    const ent = get().entities[id];
    if (!ent || !trimmed || trimmed === ent.name) return;
    const prev = ent.name;
    useHistoryStore.getState().executeCommand({
      label: `Rename "${prev}" -> "${trimmed}"`,
      execute: () =>
        set((s) =>
          s.entities[id]
            ? { entities: { ...s.entities, [id]: { ...s.entities[id], name: trimmed } } }
            : s
        ),
      undo: () =>
        set((s) =>
          s.entities[id]
            ? { entities: { ...s.entities, [id]: { ...s.entities[id], name: prev } } }
            : s
        ),
    });
  },

  updateCloudDisplays: (patches, label) => {
    const ents = get().entities;
    const prev: Record<string, CloudDisplaySettings> = {};
    const next: Record<string, CloudDisplaySettings> = {};
    for (const [id, patch] of Object.entries(patches)) {
      const e = ents[id];
      if (!e) continue;
      prev[id] = { ...e.display };
      next[id] = { ...e.display, ...patch };
    }
    if (Object.keys(next).length === 0) return;
    const apply = (disp: Record<string, CloudDisplaySettings>) =>
      set((s) => {
        const entities = { ...s.entities };
        for (const [id, d] of Object.entries(disp)) {
          if (entities[id]) entities[id] = { ...entities[id], display: d };
        }
        return { entities };
      });
    useHistoryStore.getState().executeCommand({ label, execute: () => apply(next), undo: () => apply(prev) });
  },

  updateCloudDisplay: (id, patch, recordUndo = false) => {
    const ent = get().entities[id];
    if (!ent) return;
    const prev = { ...ent.display };
    const next = { ...ent.display, ...patch };
    const apply = (disp: CloudDisplaySettings) =>
      set((s) =>
        s.entities[id]
          ? { entities: { ...s.entities, [id]: { ...s.entities[id], display: disp } } }
          : s
      );

    if (recordUndo) {
      useHistoryStore.getState().executeCommand({
        label: `Update Display (${ent.name})`,
        execute: () => apply(next),
        undo: () => apply(prev),
      });
    } else {
      apply(next);
    }
  },

  attachVerifiedCloud: (id, octreeId, cloudSummary, labels) => {
    const cur = get().entities[id];
    if (!cur || cur.kind !== 'pointcloud' || cur.cloudId !== null || cur.octreeMeta?.octreeId !== octreeId) return false;
    set((s) => ({
      entities: { ...s.entities, [id]: { ...cur, cloudId: cloudSummary.id, cloudSummary, labels } },
    }));
    return true;
  },

  recordEntityAdd: (id) => {
    const cur = get().entities[id];
    if (!cur || cur.parentId !== null) return false;
    let snapshot = cur;
    useHistoryStore.getState().executeCommand({
      label: `Add ${cur.name}`,
      execute: () =>
        set((s) => ({
          entities: { ...s.entities, [id]: s.entities[id] ?? snapshot },
          rootOrder: s.rootOrder.includes(id) ? s.rootOrder : [...s.rootOrder, id],
        })),
      undo: () =>
        set((s) => {
          snapshot = s.entities[id] ?? snapshot;
          const next = { ...s.entities };
          delete next[id];
          return {
            entities: next,
            rootOrder: s.rootOrder.filter((x) => x !== id),
            selectedIds: s.selectedIds.filter((x) => x !== id),
          };
        }),
      retains: () => (get().entities[id] ? [] : [snapshot]),
    });
    return true;
  },

  discardEntity: (id) =>
    set((s) => {
      if (!s.entities[id]) return s;
      const next = { ...s.entities };
      delete next[id];
      return {
        entities: next,
        rootOrder: s.rootOrder.filter((x) => x !== id),
        selectedIds: s.selectedIds.filter((x) => x !== id),
      };
    }),

  replaceLostItems: (pairs) =>
    set((s) => {
      const entities = { ...s.entities };
      const lostOf = new Map<string, string>(); // new id -> lost id
      const newOf = new Map<string, string>(); // lost id -> new id
      const emptied = new Set<string>();
      for (const { lostId, newId } of pairs) {
        const lost = entities[lostId];
        const opened = entities[newId];
        if (!lost || !opened) continue;
        if (opened.parentId && opened.parentId !== lost.parentId) emptied.add(opened.parentId);
        const sameField = lost.octreeMeta?.scalarName === opened.octreeMeta?.scalarName;
        entities[newId] = {
          ...opened,
          name: lost.name,
          parentId: lost.parentId,
          visible: lost.visible,
          transform: [...lost.transform],
          display: sameField ? displayAfterEdit(lost.display, lost.octreeMeta, opened.octreeMeta) : opened.display,
          ...(lost.meshDisplay ? { meshDisplay: lost.meshDisplay } : {}),
        };
        delete entities[lostId];
        lostOf.set(newId, lostId);
        newOf.set(lostId, newId);
      }
      for (const gid of emptied) {
        if (!Object.values(entities).some((e) => e.parentId === gid)) delete entities[gid];
      }
      const place = (list: readonly string[]): string[] =>
        list
          .filter((id) => !lostOf.has(id))
          .map((id) => newOf.get(id) ?? id)
          .filter((id) => entities[id]);
      return {
        entities,
        rootOrder: place(s.rootOrder),
        childOrder: Object.fromEntries(
          Object.entries(s.childOrder)
            .filter(([gid]) => entities[gid])
            .map(([gid, list]) => [gid, place(list)])
        ),
        selectedIds: [...new Set(s.selectedIds.map((id) => newOf.get(id) ?? id))].filter((id) => entities[id]),
      };
    }),

  updateCloudEntityData: (id, cloudSummary, octreeMeta, labels, transform) => {
    const cur = get().entities[id];
    if (!cur) return false;
    set((s) => ({
      entities: {
        ...s.entities,
        [id]: {
          ...cur,
          cloudSummary,
          octreeMeta: octreeMeta ?? cur.octreeMeta,
          display: displayAfterEdit(cur.display, cur.octreeMeta, octreeMeta ?? cur.octreeMeta),
          labels: labels ?? cur.labels,
          transform: transform ? [...transform] : cur.transform,
        },
      },
    }));
    return true;
  },

  applyMatrixTransform: (id, deltaMat16RowMajor, label) => {
    const ent = get().entities[id];
    if (!ent) return;
    const prevMat = [...ent.transform];
    const nextMat = multiplyMat4RowMajor(deltaMat16RowMajor, prevMat);

    useHistoryStore.getState().executeCommand({
      label: label ?? `Transform ${ent.name}`,
      execute: () =>
        set((s) =>
          s.entities[id]
            ? { entities: { ...s.entities, [id]: { ...s.entities[id], transform: nextMat } } }
            : s
        ),
      undo: () =>
        set((s) =>
          s.entities[id]
            ? { entities: { ...s.entities, [id]: { ...s.entities[id], transform: prevMat } } }
            : s
        ),
    });
    get().log('ok', `Applied 4x4 transform to ${ent.name}:\n${formatMatrix4Text(nextMat)}`);
  },

  setEntityTransformRaw: (id, mat16RowMajor) =>
    set((s) =>
      s.entities[id]
        ? { entities: { ...s.entities, [id]: { ...s.entities[id], transform: [...mat16RowMajor] } } }
        : s
    ),

  commitEntityTransform: (id, prevMat, nextMat, label) => {
    const ent = get().entities[id];
    if (!ent) return;
    const prevCopy = [...prevMat];
    const nextCopy = [...nextMat];
    useHistoryStore.getState().executeCommand({
      label: label ?? `Gizmo Transform ${ent.name}`,
      execute: () =>
        set((s) =>
          s.entities[id]
            ? { entities: { ...s.entities, [id]: { ...s.entities[id], transform: nextCopy } } }
            : s
        ),
      undo: () =>
        set((s) =>
          s.entities[id]
            ? { entities: { ...s.entities, [id]: { ...s.entities[id], transform: prevCopy } } }
            : s
        ),
    });
  },

  resetTransform: (id) => {
    const ent = get().entities[id];
    if (!ent) return;
    const prevMat = [...ent.transform];
    const idMat = [...IDENTITY_MAT4];
    useHistoryStore.getState().executeCommand({
      label: `Reset Transform (${ent.name})`,
      execute: () =>
        set((s) =>
          s.entities[id]
            ? { entities: { ...s.entities, [id]: { ...s.entities[id], transform: idMat } } }
            : s
        ),
      undo: () =>
        set((s) =>
          s.entities[id]
            ? { entities: { ...s.entities, [id]: { ...s.entities[id], transform: prevMat } } }
            : s
        ),
    });
  },

  createGroup: (name = 'New Group', childIds = []) => {
    const id = newEntityId('grp');
    const snap = get().entities;
    const prunedChildren = pruneNestedIds(snap, childIds);
    const prevParents: Record<string, string | null> = {};
    for (const cid of prunedChildren) {
      prevParents[cid] = snap[cid].parentId;
    }

    // If every selected child already shares the same parent folder, create the new folder inside it.
    let groupParentId: string | null = null;
    if (prunedChildren.length > 0) {
      const firstParent = prevParents[prunedChildren[0]];
      if (
        firstParent !== null &&
        snap[firstParent]?.kind === 'group' &&
        prunedChildren.every((cid) => prevParents[cid] === firstParent)
      ) {
        groupParentId = firstParent;
      }
    }

    const groupEnt: SceneEntity = {
      id,
      kind: 'group',
      name,
      parentId: groupParentId,
      visible: true,
      expanded: true,
      cloudId: null,
      octreeMeta: null,
      cloudSummary: null,
      labels: [],
      transform: [...IDENTITY_MAT4],
      display: {
        colorMode: 'auto',
        colorRamp: 'bgyr',
        scalarDisplayMin: 0,
        scalarDisplayMax: 1,
        hideOutsideScalarRange: false,
        uniformColor: [0.8, 0.8, 0.8],
      },
    };

    let orderBefore: string[] = [];
    let childOrderBefore: Record<string, string[]> = {};
    useHistoryStore.getState().executeCommand({
      label: `Create Group "${name}"`,
      execute: () =>
        set((s) => {
          const next = { ...s.entities, [id]: groupEnt };
          const childSet = new Set(prunedChildren);
          for (const cid of prunedChildren) {
            if (next[cid]) next[cid] = { ...next[cid], parentId: id };
          }
          orderBefore = [...s.rootOrder];
          childOrderBefore = Object.fromEntries(
            Object.entries(s.childOrder).map(([k, v]) => [k, [...v]])
          );

          const nextChildOrder = removeFromChildOrders(s.childOrder, childSet);
          if (prunedChildren.length > 0) {
            nextChildOrder[id] = [...prunedChildren];
          }

          let nextRootOrder = s.rootOrder;
          if (groupParentId === null) {
            // 10.12 P3: the group takes the place of its first child in the tree, instead of
            // jumping to the end of it.
            const firstIdx = s.rootOrder.findIndex((x) => childSet.has(x));
            const rest = s.rootOrder.filter((x) => !childSet.has(x) && x !== id);
            const insertAt =
              firstIdx < 0
                ? rest.length
                : s.rootOrder.slice(0, firstIdx).filter((x) => !childSet.has(x) && x !== id).length;
            nextRootOrder = [...rest.slice(0, insertAt), id, ...rest.slice(insertAt)];
          } else {
            const prevSiblings = getOrderedChildIds(s.entities, s.childOrder, groupParentId);
            const firstIdx = prevSiblings.findIndex((x) => childSet.has(x));
            const rest = prevSiblings.filter((x) => !childSet.has(x) && x !== id);
            const insertAt =
              firstIdx < 0
                ? rest.length
                : prevSiblings.slice(0, firstIdx).filter((x) => !childSet.has(x) && x !== id).length;
            nextChildOrder[groupParentId] = [...rest.slice(0, insertAt), id, ...rest.slice(insertAt)];
            nextRootOrder = s.rootOrder.filter((x) => !childSet.has(x) && x !== id);
          }

          return {
            entities: next,
            rootOrder: nextRootOrder,
            childOrder: nextChildOrder,
            selectedIds: [id],
          };
        }),
      undo: () =>
        set((s) => {
          const next = { ...s.entities };
          delete next[id];
          const restoredRoots: string[] = [];
          for (const cid of prunedChildren) {
            if (next[cid]) {
              const pp = prevParents[cid] ?? null;
              next[cid] = { ...next[cid], parentId: pp };
              if (pp === null) restoredRoots.push(cid);
            }
          }
          // Back to the order from before the group, keeping roots added since at the end.
          const live = new Set([...s.rootOrder.filter((x) => x !== id), ...restoredRoots]);
          const restored = orderBefore.filter((x) => live.has(x));
          const restoredSet = new Set(restored);
          return {
            entities: next,
            rootOrder: [...restored, ...[...live].filter((x) => !restoredSet.has(x))],
            childOrder: Object.fromEntries(
              Object.entries(childOrderBefore).map(([k, v]) => [k, [...v]])
            ),
            selectedIds: prunedChildren,
          };
        }),
    });
    return id;
  },

  ungroupEntity: (groupId) => {
    const state = get();
    const grp = state.entities[groupId];
    if (!grp || grp.kind !== 'group') return false;

    const directChildren = getOrderedChildIds(state.entities, state.childOrder, groupId);
    const parentId = grp.parentId;
    let prevGroup: SceneEntity = grp;
    let prevRootOrder: string[] = [];
    let prevChildOrder: Record<string, string[]> = {};
    let prevSelected: string[] = [];

    useHistoryStore.getState().executeCommand({
      label: `Ungroup "${grp.name}"`,
      execute: () =>
        set((s) => {
          const curGrp = s.entities[groupId];
          if (!curGrp || curGrp.kind !== 'group') return s;
          prevGroup = curGrp;
          prevRootOrder = [...s.rootOrder];
          prevChildOrder = Object.fromEntries(
            Object.entries(s.childOrder).map(([k, v]) => [k, [...v]])
          );
          prevSelected = [...s.selectedIds];

          const kids = getOrderedChildIds(s.entities, s.childOrder, groupId);
          const nextEntities = { ...s.entities };
          delete nextEntities[groupId];
          for (const cid of kids) {
            if (nextEntities[cid]) nextEntities[cid] = { ...nextEntities[cid], parentId };
          }

          const nextChildOrder = { ...s.childOrder };
          delete nextChildOrder[groupId];
          let nextRootOrder = s.rootOrder;

          if (parentId === null) {
            const idx = s.rootOrder.indexOf(groupId);
            const rest = s.rootOrder.filter((x) => x !== groupId && !kids.includes(x));
            const insertAt = idx < 0 ? rest.length : Math.min(idx, rest.length);
            nextRootOrder = [...rest.slice(0, insertAt), ...kids, ...rest.slice(insertAt)];
          } else {
            const siblings = getOrderedChildIds(s.entities, s.childOrder, parentId);
            const idx = siblings.indexOf(groupId);
            const rest = siblings.filter((x) => x !== groupId && !kids.includes(x));
            const insertAt = idx < 0 ? rest.length : Math.min(idx, rest.length);
            nextChildOrder[parentId] = [...rest.slice(0, insertAt), ...kids, ...rest.slice(insertAt)];
          }

          return {
            entities: nextEntities,
            rootOrder: nextRootOrder,
            childOrder: nextChildOrder,
            selectedIds: kids.length > 0 ? kids : s.selectedIds.filter((x) => x !== groupId),
          };
        }),
      undo: () =>
        set((s) => {
          const nextEntities = { ...s.entities, [groupId]: prevGroup };
          for (const cid of directChildren) {
            if (nextEntities[cid]) nextEntities[cid] = { ...nextEntities[cid], parentId: groupId };
          }
          return {
            entities: nextEntities,
            rootOrder: [...prevRootOrder],
            childOrder: Object.fromEntries(
              Object.entries(prevChildOrder).map(([k, v]) => [k, [...v]])
            ),
            selectedIds: [...prevSelected],
          };
        }),
    });
    return true;
  },

  moveEntities: (ids, targetParentId, insertPos = null) => {
    const state = get();
    if (!canMoveEntities(state.entities, ids, targetParentId)) return false;

    const moving = pruneNestedIds(state.entities, ids);
    if (moving.length === 0) return false;
    const movingSet = new Set(moving);

    // If inserting relative to an entity that is itself being moved, ignore insertPos and append.
    const effectiveInsert =
      insertPos && !movingSet.has(insertPos.refId) && state.entities[insertPos.refId]
        ? insertPos
        : null;

    // Compute target container ordering to detect true no-ops before pushing to Undo stack.
    const curTargetList =
      targetParentId === null
        ? [...state.rootOrder]
        : getOrderedChildIds(state.entities, state.childOrder, targetParentId);
    const filteredTarget = curTargetList.filter((x) => !movingSet.has(x));
    let insertIdx = filteredTarget.length;
    if (effectiveInsert) {
      const refIdx = filteredTarget.indexOf(effectiveInsert.refId);
      if (refIdx >= 0) {
        insertIdx = effectiveInsert.position === 'before' ? refIdx : refIdx + 1;
      }
    }
    const nextTargetList = [
      ...filteredTarget.slice(0, insertIdx),
      ...moving,
      ...filteredTarget.slice(insertIdx),
    ];

    const sameParent = moving.every((id) => state.entities[id].parentId === targetParentId);
    const sameOrder =
      sameParent &&
      nextTargetList.length === curTargetList.length &&
      nextTargetList.every((x, i) => x === curTargetList[i]);
    if (sameOrder) return false;

    const prevParents: Record<string, string | null> = {};
    for (const id of moving) prevParents[id] = state.entities[id].parentId;
    const prevTargetExpanded =
      targetParentId !== null ? state.entities[targetParentId]?.expanded ?? true : true;
    const prevRootOrder = [...state.rootOrder];
    const prevChildOrder: Record<string, string[]> = Object.fromEntries(
      Object.entries(state.childOrder).map(([k, v]) => [k, [...v]])
    );

    const targetLabel =
      targetParentId === null ? 'root' : `"${state.entities[targetParentId]?.name ?? 'Folder'}"`;
    const label =
      moving.length === 1
        ? `Move ${state.entities[moving[0]].name} to ${targetLabel}`
        : `Move ${moving.length} items to ${targetLabel}`;

    useHistoryStore.getState().executeCommand({
      label,
      execute: () =>
        set((s) => {
          const nextEntities = { ...s.entities };
          for (const id of moving) {
            if (nextEntities[id]) nextEntities[id] = { ...nextEntities[id], parentId: targetParentId };
          }
          if (targetParentId !== null && nextEntities[targetParentId]) {
            nextEntities[targetParentId] = { ...nextEntities[targetParentId], expanded: true };
          }

          // Remove moving IDs from every previous container list (preserving order of remaining siblings).
          const nextChildOrder: Record<string, string[]> = {};
          for (const [pid, ent] of Object.entries(s.entities)) {
            if (ent.kind !== 'group') continue;
            const remaining = getOrderedChildIds(s.entities, s.childOrder, pid).filter(
              (x) => !movingSet.has(x)
            );
            if (remaining.length > 0) nextChildOrder[pid] = remaining;
          }

          let nextRootOrder = s.rootOrder.filter((x) => !movingSet.has(x));
          if (targetParentId === null) {
            let idx = nextRootOrder.length;
            if (effectiveInsert) {
              const refIdx = nextRootOrder.indexOf(effectiveInsert.refId);
              if (refIdx >= 0) idx = effectiveInsert.position === 'before' ? refIdx : refIdx + 1;
            }
            nextRootOrder = [
              ...nextRootOrder.slice(0, idx),
              ...moving,
              ...nextRootOrder.slice(idx),
            ];
          } else {
            const base = nextChildOrder[targetParentId] ?? [];
            let idx = base.length;
            if (effectiveInsert) {
              const refIdx = base.indexOf(effectiveInsert.refId);
              if (refIdx >= 0) idx = effectiveInsert.position === 'before' ? refIdx : refIdx + 1;
            }
            nextChildOrder[targetParentId] = [
              ...base.slice(0, idx),
              ...moving,
              ...base.slice(idx),
            ];
          }

          return {
            entities: nextEntities,
            rootOrder: nextRootOrder,
            childOrder: nextChildOrder,
          };
        }),
      undo: () =>
        set((s) => {
          const nextEntities = { ...s.entities };
          for (const id of moving) {
            if (nextEntities[id]) {
              nextEntities[id] = { ...nextEntities[id], parentId: prevParents[id] ?? null };
            }
          }
          if (targetParentId !== null && nextEntities[targetParentId]) {
            nextEntities[targetParentId] = {
              ...nextEntities[targetParentId],
              expanded: prevTargetExpanded,
            };
          }
          return {
            entities: nextEntities,
            rootOrder: [...prevRootOrder],
            childOrder: Object.fromEntries(
              Object.entries(prevChildOrder).map(([k, v]) => [k, [...v]])
            ),
          };
        }),
    });
    return true;
  },

  removeEntities: (ids) => {
    if (ids.length === 0) return;
    const state = get();
    // Collect selected entities + any descendants if deleting a group
    const toRemove = new Set<string>(ids);
    let added = true;
    while (added) {
      added = false;
      for (const ent of Object.values(state.entities)) {
        if (ent.parentId && toRemove.has(ent.parentId) && !toRemove.has(ent.id)) {
          toRemove.add(ent.id);
          added = true;
        }
      }
    }

    // H-07: snapshot what is deleted each time the delete runs (redo too), so undo never restores
    // data that was replaced, and released, while the entities were back in the scene.
    let removedMap: Record<string, SceneEntity> = {};
    let prevOrder: string[] = [];
    let prevChildOrder: Record<string, string[]> = {};
    let prevSelected: string[] = [];

    useHistoryStore.getState().executeCommand({
      label: ids.length === 1 && state.entities[ids[0]] ? `Delete ${state.entities[ids[0]].name}` : `Delete ${toRemove.size} items`,
      execute: () =>
        set((s) => {
          removedMap = {};
          for (const rid of toRemove) {
            if (s.entities[rid]) removedMap[rid] = s.entities[rid];
          }
          prevOrder = [...s.rootOrder];
          prevChildOrder = Object.fromEntries(
            Object.entries(s.childOrder).map(([k, v]) => [k, [...v]])
          );
          prevSelected = [...s.selectedIds];
          const next = { ...s.entities };
          for (const rid of toRemove) delete next[rid];
          return {
            entities: next,
            rootOrder: s.rootOrder.filter((x) => !toRemove.has(x)),
            childOrder: removeFromChildOrders(s.childOrder, toRemove),
            selectedIds: s.selectedIds.filter((x) => !toRemove.has(x)),
          };
        }),
      undo: () =>
        set((s) => ({
          entities: { ...s.entities, ...removedMap },
          rootOrder: prevOrder,
          childOrder: Object.fromEntries(
            Object.entries(prevChildOrder).map(([k, v]) => [k, [...v]])
          ),
          selectedIds: prevSelected,
        })),
      // H-07: the deleted entities' native data stays alive while this delete can be undone.
      retains: () => Object.values(removedMap).filter((e) => !get().entities[e.id]),
    });
  },

  resetStore: () => {
    useHistoryStore.getState().clear();
    set({
      entities: {},
      rootOrder: [],
      childOrder: {},
      selectedIds: [],
      searchQuery: '',
      logs: [],
      projectDirty: false,
      currentProjectPath: null,
    });
  },
})));
