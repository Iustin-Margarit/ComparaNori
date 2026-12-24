import type { EngineEvent, JobEvent } from './engineProtocol';
import type { FilmFormat } from './film';
import type { AssistantSettings, AssistantSettingsChange, ChatMessage } from './assistant/settings';

export interface IsaFlags {
  sse2: boolean;
  sse42: boolean;
  avx: boolean;
  avx2: boolean;
  fma3: boolean;
  bmi1: boolean;
  bmi2: boolean;
  /** H-24: PDEP/PEXT are hardware (false on AMD before Zen 3, where they are microcoded). */
  fastPdep: boolean;
  avx512f: boolean;
  neon: boolean;
}

export interface NativeSystemInfo {
  cpuBrand: string;
  logicalCores: number;
  totalRamBytes: number;
  simdLevel: string;
  addonVersion: string;
  crtStatic: boolean;
  isa: IsaFlags;
  /** H-24: CPUID vendor string and display family; the Morton kernel chosen for this CPU. */
  cpuVendor: string;
  cpuFamily: number;
  mortonKernel: string;
  /** H-20: GPUs reported by the OS with their real memory (DXGI on Windows; empty elsewhere). */
  gpuAdapters?: GpuAdapterMemory[];
}

export interface GpuAdapterMemory {
  vendorId: number;
  deviceId: number;
  description: string;
  dedicatedVideoMemory: number;
  sharedSystemMemory: number;
}

/** H-20: memory of the GPU the renderer actually uses, matched from the OS adapter list. */
export interface ResolvedGpuMemory {
  description: string;
  dedicatedBytes: number;
  sharedBytes: number;
  integrated: boolean;
}

const PCI_VENDOR_IDS: Record<string, number> = { nvidia: 0x10de, amd: 0x1002, ati: 0x1002, intel: 0x8086, qualcomm: 0x5143, apple: 0x106b };

/** An adapter with less dedicated memory than this is treated as integrated (shares system RAM). */
export const INTEGRATED_GPU_DEDICATED_BYTES = 1024 * 1024 * 1024;

/**
 * Matches the WebGPU / WebGL adapter (by vendor name; WebGPU exposes no device id) to the OS
 * adapter list. Several adapters of that vendor: the one with the most dedicated memory, which is
 * the one a high-performance request selects. Null when nothing matches.
 */
export function resolveGpuMemory(vendor: string, adapters: readonly GpuAdapterMemory[] | undefined): ResolvedGpuMemory | null {
  if (!adapters || adapters.length === 0) return null;
  const key = vendor.trim().toLowerCase();
  const id = Object.entries(PCI_VENDOR_IDS).find(([name]) => key.includes(name))?.[1];
  if (id === undefined) return null;
  const matches = adapters.filter((a) => a.vendorId === id);
  if (matches.length === 0) return null;
  const best = matches.reduce((a, b) => (b.dedicatedVideoMemory > a.dedicatedVideoMemory ? b : a));
  return {
    description: best.description,
    dedicatedBytes: best.dedicatedVideoMemory,
    sharedBytes: best.sharedSystemMemory,
    integrated: best.dedicatedVideoMemory < INTEGRATED_GPU_DEDICATED_BYTES,
  };
}

export interface MinMaxProbeResult {
  min: number;
  max: number;
  valid: boolean;
  simdPath: string;
  elapsedUs: number;
  count: number;
}

export interface Aabb3 {
  minX: number;
  minY: number;
  minZ: number;
  maxX: number;
  maxY: number;
  maxZ: number;
  valid: boolean;
}

/** H-07: live native registry entries (`getRegistryStats`). */
export interface RegistryStats {
  clouds: number;
  octrees: number;
  meshes: number;
  rasters: number;
  /** H-28: cloud versions kept for undo / redo, the bytes only they hold, and budget evictions. */
  retainedVersions: number;
  retainedVersionBytes: number;
  versionEvictions: number;
}

export interface CloudSummary {
  id: number;
  name: string;
  sourcePath: string;
  crsWkt: string;
  /** EPSG code of the map unit a LAS file's GeoKeys name (9001 metre, 9002 foot, 9003 US foot); 0 = none. */
  linearUnitCode?: number;
  /** What the LAS file it came from had that a saved LAS / LAZ copy will not (BL-049, BL-051, BL-105). */
  lasNotKept?: Array<'nir' | 'fineColor' | 'records'>;
  pointCount: number;
  memoryBytes: number;
  /** ADR-0002: registry version of this snapshot (1 on add, +1 per commit). */
  version: number;
  globalShift: [number, number, number];
  localBounds: Aabb3;
  globalBounds: Aabb3;
  hasRgb: boolean;
  hasNormals: boolean;
  hasIntensity: boolean;
  hasClassification: boolean;
  hasLabels: boolean;
  hasSensorPose: boolean;
  gridCols: number;
  gridRows: number;
  scalarFieldNames: string[];
}

export interface OctreeNodeMeta {
  id: number;
  parentId: number;
  firstChild: number;
  childCount: number;
  level: number;
  pointCount: number;
  subtreePoints: number;
  cx: number;
  cy: number;
  cz: number;
  radius: number;
  spacing: number;
}

export interface OctreeMeta {
  octreeId: number;
  name: string;
  sourcePath: string;
  totalPoints: number;
  nodeCount: number;
  maxDepth: number;
  payloadBytes: number;
  localBounds: Aabb3;
  rootSize: number;
  scalarMin: number;
  scalarMax: number;
  hasRgb: boolean;
  hasIntensity: boolean;
  /**
   * 11.0 review U-01: what the tiles' scalar (and `scalarMin` / `scalarMax`) holds: a scalar
   * field's name, "Intensity" or "Z". Optional only for metas made before it existed (tests).
   */
  scalarName?: string;
  isMmapBacked: boolean;
  globalShift: [number, number, number];
  nodes: OctreeNodeMeta[];
}

export interface OctreeBuildOptions {
  maxNodePoints?: number;
  internalLodPoints?: number;
  maxDepth?: number;
  /**
   * 11.0 review U-01: the scalar field the tiles carry for colouring (one of the cloud's
   * `scalarFieldNames`). Omitted, empty or unknown: intensity, else Z.
   */
  scalarField?: string;
}

export interface OctreeBuildResult {
  meta: OctreeMeta;
  elapsedMs: number;
}

/**
 * H-27: opening a `.cnori`. Version 2 files hold every attribute and open as an editable cloud
 * (`cloud`) with its octree; version 1 files hold only the render payload and open view-only.
 */
export interface CnoriOpenResult extends OctreeBuildResult {
  formatVersion: number;
  cloud?: CloudSummary;
  /**
   * BL-076: opened with `deferVerify`; the octree can be shown (each node is checked when it is
   * first fetched) and `finishCnoriOpen(meta.octreeId)` verifies the rest and returns the cloud.
   */
  pendingVerify?: boolean;
}

export interface CnoriOpenOptions {
  /** BL-076: return the octree before the node data is verified (v2 files). */
  deferVerify?: boolean;
}

export interface CnoriFinishResult {
  cloud: CloudSummary;
  elapsedMs: number;
}

/**
 * H-27b3: what a point file's headers say, to choose between a whole-file load and a streaming
 * ingest. `streamable`: LAS, LAZ, vertex-only PLY and E57 have batch readers.
 */
export interface PointFileProbe {
  streamable: boolean;
  scanRecords: number[];
  scanRowBytes: number[];
  /** Records x row bytes, summed over scans: the cloud's in-RAM size once loaded, near enough. */
  estimatedBytes: number;
  /** The engine's RAM budget (CacheBudget limit) when probed. */
  ramBudgetBytes: number;
}

/** H-27b3: one scan of an ingested file, opened mapped from the engine's cache folder. */
export interface IngestedScan {
  meta: OctreeMeta;
  cloud: CloudSummary;
  /** The cache file's name was removed at once; its space returns when the cloud is released. */
  cacheUnlinked: boolean;
  /** `elapsedMs` is the streaming ingest; `openElapsedMs` the mapped open of its result. */
  ingest: {
    points: number;
    buckets: number;
    spillBytes: number;
    overBudget: boolean;
    elapsedMs: number;
    openElapsedMs: number;
  };
}

export interface IngestResult {
  scans: IngestedScan[];
  elapsedMs: number;
}

export interface CnoriSaveResult {
  ok: boolean;
  fileBytes: number;
  elapsedMs: number;
}

/**
 * H-22 / ADR-0003: each tile is n quantized points, 16 B/pt. Words [0, 3n) hold per point
 * {xy bits, yz bits, rgba}, with 21 bits per axis (x = w0[0:21], y = w0[21:32] | w1[0:10] << 11,
 * z = w1[10:31]). Words [3n, 4n) hold the f32 scalar. A coordinate decodes as min + q * step, with
 * {minX, minY, minZ, stepX, stepY, stepZ} at quant[6 * i].
 */
export interface TileBatchResult {
  payload: Uint8Array;
  byteOffsets: Uint32Array;
  pointCounts: Uint32Array;
  /** 6 floats per tile: min xyz, then step xyz. */
  quant: Float32Array;
}

export interface ScalarHistogramResult {
  valid: boolean;
  fieldName: string;
  min: number;
  max: number;
  mean: number;
  stdDev: number;
  otsuThreshold: number;
  totalCount: number;
  bins: number[];
}

export interface LoadCloudOptions {
  autoGlobalShift?: boolean;
  /** H-11: default true: PTX registration matrices place each scan in the world frame. */
  applyPtxTransform?: boolean;
  skipPtxEmptyPoints?: boolean;
}

export interface LoadCloudResult {
  clouds: CloudSummary[];
  elapsedMs: number;
}

export interface GenerateSyntheticOptions {
  pointCount?: number;
  seed?: number;
  includeRgb?: boolean;
  includeIntensity?: boolean;
  includeNormals?: boolean;
}

export interface GenerateSyntheticResult {
  cloud: CloudSummary;
  elapsedMs: number;
}

export interface PreviewBufferResult {
  xyzRgb: Float32Array;
  pointCount: number;
  totalPoints: number;
}

export interface LabeledPoint {
  label: string;
  x: number;
  y: number;
  z: number;
}

// Phase 4: Interactive Tools (Picking, Elevation Profile, Clipping, Slicing, Segmentation)
export interface ClipBoxParams {
  invMatrix: number[]; // 16-element row-major world->boxLocal matrix
  halfExtents: [number, number, number];
  invert: boolean;
}

export interface RayPickParams {
  rayOrigin: [number, number, number];
  rayDir: [number, number, number];
  coneTanHalfAngle?: number;
  orthoRadius?: number;
  minT?: number;
  maxT?: number;
  hintDepthT?: number;
  modelMatrix?: number[];
  clipBox?: ClipBoxParams;
  /**
   * BL-074: absolute (double) origin of the frame `modelMatrix` maps into, so `globalXyz` =
   * `worldXyz` + this. Without it the frame is the cloud's own shifted one (global = world + shift).
   */
  worldOrigin?: [number, number, number];
}

export interface RayPickHit {
  hit: boolean;
  nodeId: number;
  pointIndex: number;
  hasCloudAttributes: boolean;
  localXyz: [number, number, number];
  worldXyz: [number, number, number];
  globalXyz: [number, number, number];
  hasRgb: boolean;
  rgb: [number, number, number];
  hasNormal: boolean;
  normal: [number, number, number];
  scalar: number;
  hasIntensity: boolean;
  intensity: number;
  hasClassification: boolean;
  classification: number;
  label: string;
  scalarFields: Record<string, number>;
  rayT: number;
  perpDistance: number;
  elapsedMs: number;
  visitedNodes: number;
}

export interface ElevationProfileBin {
  distance: number;
  minZ: number;
  meanZ: number;
  maxZ: number;
  worldX: number;
  worldY: number;
  count: number;
}

export interface ElevationProfileResult {
  ok: boolean;
  totalLength: number;
  minZ: number;
  maxZ: number;
  globalZShift: number;
  totalSamples: number;
  elapsedMs: number;
  bins: ElevationProfileBin[];
}

export interface RepeatSliceParams {
  origin: [number, number, number];
  axis: [number, number, number];
  startOffset: number;
  endOffset: number;
  step: number;
  thickness: number;
  extractContours: boolean;
  clipBox?: ClipBoxParams;
}

export interface SliceContour {
  axisOffset: number;
  pointCount: number;
  worldPoints: [number, number, number][];
}

export interface RepeatSliceResult {
  clouds: CloudSummary[];
  contours: SliceContour[];
  elapsedMs: number;
}

export type SegmentModeStr = 'in' | 'out' | 'split';

export interface SegmentPolygonParams {
  vpColMajor: number[];
  modelMatrix?: number[];
  polyNdcX: number[];
  polyNdcY: number[];
  depthZeroToOne: boolean;
  mode: SegmentModeStr;
  clipBox?: ClipBoxParams;
}

export interface BrushStrokeParam {
  center: [number, number, number];
  radius: number;
  erase: boolean;
}

export interface SegmentBrushParams {
  strokes: BrushStrokeParam[];
  modelMatrix?: number[];
  mode: SegmentModeStr;
  clipBox?: ClipBoxParams;
}

export interface SegmentCloudResult {
  clouds: CloudSummary[];
  selectedCount: number;
  totalCount: number;
  bitmaskBytes: number;
  elapsedMs: number;
}

// Phase 5: Subsampling, Filtering, Normals, Geometric Features, Components, Region Growing, SF Calc & Cloud DNA
export interface SubsampleParams {
  mode: 'random' | 'spatial' | 'octree';
  targetCount?: number;
  minDistance?: number;
  octreeId?: number;
  maxLevel?: number;
  seed?: number;
}

export interface SubsampleCloudResult {
  cloud: CloudSummary;
  elapsedMs: number;
}

export interface OutlierFilterParams {
  method: 'sor' | 'ror' | 'noise' | 'duplicates';
  k?: number;
  nSigma?: number;
  radius?: number;
  minNeighbors?: number;
  useKnn?: boolean;
  useQuadric?: boolean;
  relativeError?: boolean;
  maxError?: number;
  removeIsolated?: boolean;
  epsilon?: number;
  splitOutliers?: boolean;
}

export interface OutlierFilterResult {
  clouds: CloudSummary[];
  removedCount: number;
  thresholdUsed: number;
  elapsedMs: number;
}

export interface NormalEstimationParams {
  model: 'plane' | 'quadric' | 'triangulation';
  useKnn?: boolean;
  k?: number;
  radius?: number;
  orient?: 'mst' | 'sensor' | '+z' | '-z' | '+x' | '-x' | '+y' | '-y' | 'none';
  convertToDipHsv?: boolean;
}

export interface NormalEstimationResult {
  cloud: CloudSummary;
  orientedCount: number;
  elapsedMs: number;
}

export const GEOM_FEATURE_FLAGS = {
  NEIGHBOR_COUNT: 1 << 0,
  SURFACE_DENSITY: 1 << 1,
  VOLUME_DENSITY: 1 << 2,
  ROUGHNESS: 1 << 3,
  MEAN_CURVATURE: 1 << 4,
  GAUSSIAN_CURVATURE: 1 << 5,
  EIGEN_SUM: 1 << 6,
  OMNIVARIANCE: 1 << 7,
  EIGENENTROPY: 1 << 8,
  ANISOTROPY: 1 << 9,
  PLANARITY: 1 << 10,
  LINEARITY: 1 << 11,
  PCA1: 1 << 12,
  PCA2: 1 << 13,
  SURFACE_VARIATION: 1 << 14,
  SPHERICITY: 1 << 15,
  VERTICALITY: 1 << 16,
  ALL: (1 << 17) - 1,
} as const;

export interface GeometricFeaturesResult {
  cloud: CloudSummary;
  createdFields: string[];
  elapsedMs: number;
}

export interface ConnectedComponentsParams {
  voxelSize: number;
  minPoints: number;
  autoColor?: boolean;
  splitClouds?: boolean;
  maxSplitClouds?: number;
}

export interface RegionGrowParams {
  searchRadius: number;
  maxPlaneDist: number;
  normalAngleDeg: number;
  minPoints: number;
  maxDiameter?: number;
  seedPointIndex?: number;
  autoColor?: boolean;
  splitClouds?: boolean;
  maxSplitClouds?: number;
}

export interface SegmentationGroupResult {
  regionCount: number;
  assignedPoints: number;
  labeledCloud?: CloudSummary;
  splitClouds: CloudSummary[];
  elapsedMs: number;
}

export interface SfCalcResult {
  cloud: CloudSummary;
  fieldName: string;
  min: number;
  max: number;
  elapsedMs: number;
}

export interface CloudDnaReport {
  ok: boolean;
  pointCount: number;
  spacingP10: number;
  spacingP50: number;
  spacingP90: number;
  spacingP99: number;
  surfaceDensity: number;
  medianRoughness: number;
  bboxDiagonal: number;
  hasBimodalIntensity: boolean;
  intensityOtsuCutoff: number;
  recSorK: number;
  recSorSigma: number;
  recRorRadius: number;
  recRorMinNeighbors: number;
  recNoiseRadius: number;
  recNoiseMaxError: number;
  recSubsampleMinDist: number;
  recNormalRadius: number;
  recCcVoxelSize: number;
  warnings: string[];
  elapsedMs: number;
}

export type GpuBackend = 'webgpu' | 'webgl2' | 'none';
export type RasterizerMode = 'webgpu-hqs' | 'webgpu-fast' | 'webgl2';
export type ColorDisplayMode = 'auto' | 'rgb' | 'scalar' | 'elevation' | 'uniform';
export type ColorRampId = 'bgyr' | 'viridis' | 'turbo' | 'grayscale';

export interface CloudDisplaySettings {
  colorMode: ColorDisplayMode;
  colorRamp: ColorRampId;
  scalarDisplayMin: number;
  scalarDisplayMax: number;
  hideOutsideScalarRange: boolean;
  uniformColor: [number, number, number]; // 0..1 RGB
}

export interface RenderSettings {
  rasterizerMode: RasterizerMode;
  pointSize: number;      // 1..5 px
  edlEnabled: boolean;
  edlStrength: number;    // 0.0..3.0
  colorMode: ColorDisplayMode;
  colorRamp: ColorRampId;
  pointBudget: number;
  /** Phase 10: theme-synced 3D viewport background gradient (linear RGB 0..1). */
  bgTop?: [number, number, number];
  bgBottom?: [number, number, number];
}

export interface GpuCapabilityInfo {
  backend: GpuBackend;
  vendor: string;
  architecture: string;
  description: string;
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  supportsSubgroups: boolean;
  supportsShaderF16: boolean;
}

/** H-09: the native engine's derived-data cache budget (KD-trees + packed octree tiles). */
export interface CacheStats {
  limitBytes: number;
  usedBytes: number;
  evictions: number;
  caches: number;
}

export interface HardwareBudget {
  tier: 'low-spec' | 'standard' | 'high-performance';
  maxRamCacheBytes: number;
  maxVramBudgetBytes: number;
  targetPointBudget: number;
  /** H-20: where the VRAM budget came from. */
  vramSource: 'dedicated-vram' | 'shared-memory' | 'tier-default';
}

export interface RenderStats {
  fps: number;
  frameTimeMs: number;
  renderedPoints: number;
  totalPoints: number;
  visibleNodes: number;
  residentNodes: number;
  totalNodes: number;
  visibleClouds: number;
  vramUsedBytes: number;
  vramBudgetBytes: number;
  backend: GpuBackend;
  rasterizerMode: RasterizerMode;
}

// -----------------------------------------------------------------------------
// Phase 6: Triangle Mesh Engine, Registration (Point-Pair, TargetID, ICP),
// and Cloud/Mesh Comparison (C2C, Signed C2M, M3C2)
// -----------------------------------------------------------------------------

export type MeshShadingMode = 'pbr' | 'matcap' | 'flat' | 'smooth' | 'scalar';

export interface MeshSummary {
  id: number;
  name: string;
  sourcePath: string;
  vertexCount: number;
  triangleCount: number;
  hasNormals: boolean;
  hasRgb: boolean;
  surfaceArea: number;
  signedVolume: number;
  globalShift: [number, number, number];
  localBounds: Aabb3;
  globalBounds: Aabb3;
  scalarFields: string[];
}

export interface LoadMeshResult {
  mesh: MeshSummary;
  elapsedMs: number;
  /** BL-037: glTF parts left out because they are not plain triangles (lines, points, strips, fans). */
  skippedParts: number;
}

/** H-31: what a PLY header declares (read without the body). A PLY with faces is a mesh. */
export interface PlyProbe {
  format: string;
  vertexCount: number;
  faceCount: number;
}

export interface MeshBuffersResult {
  vertices: Float32Array; // interleaved 10 floats/vert: px,py,pz, nx,ny,nz, r,g,b, scalar
  indices: Uint32Array;
  vertexCount: number;
  triangleCount: number;
  scalarMin: number;
  scalarMax: number;
}

export interface SampleMeshResult {
  cloud: CloudSummary;
  elapsedMs: number;
}

export type RotationLockMode = 'free' | 'x' | 'y' | 'z' | 'none';

export interface AlignConstraints {
  adjustScale?: boolean;
  rotationLock?: RotationLockMode;
  translateX?: boolean;
  translateY?: boolean;
  translateZ?: boolean;
}

export interface PointPairInput {
  label: string;
  refPt: [number, number, number];
  alignedPt: [number, number, number];
  enabled?: boolean;
}

export interface PointPairResidual {
  label: string;
  refPt: [number, number, number];
  alignedPt: [number, number, number];
  dx: number;
  dy: number;
  dz: number;
  horzErr: number;
  vertErr: number;
  err3d: number;
  enabled: boolean;
}

export interface PointPairAlignResult {
  ok: boolean;
  error: string;
  transform: number[];
  scale: number;
  rms: number;
  pairCount: number;
  residuals: PointPairResidual[];
  report: string;
  elapsedMs: number;
  updatedScan?: CloudSummary;
}

export interface IcpParams extends AlignConstraints {
  mode?: 'pointToPoint' | 'pointToPlane';
  maxIterations?: number;
  rmsDiffThreshold?: number;
  sampleLimit?: number;
  overlapRatio?: number;
  maxCorrDistance?: number;
  robustKernel?: 'none' | 'huber' | 'tukey';
  robustK?: number;
}

export interface IcpResult {
  ok: boolean;
  transform: number[];
  scale: number;
  finalRms: number;
  iterations: number;
  matchedCount: number;
  rmsHistory: number[];
  elapsedMs: number;
  cloud?: CloudSummary;
}

export interface C2CParams {
  localModel?: 'none' | 'plane' | 'tri2d5' | 'quadric';
  kNeighbors?: number;
  maxDistance?: number;
  splitXyz?: boolean;
}

export interface C2MParams {
  signedDistance?: boolean;
  maxDistance?: number;
  flipNormals?: boolean;
}

export interface M3C2Params {
  normalScale?: number;
  projScale?: number;
  maxDepth?: number;
  registrationError?: number;
  useCloud1Normals?: boolean;
  minPointsPerCloud?: number;
}

export interface DistanceStatsResult {
  ok: boolean;
  primaryScalarField: string;
  scalarFieldsAdded: string[];
  validCount: number;
  minVal: number;
  maxVal: number;
  mean: number;
  stdDev: number;
  rms: number;
  elapsedMs: number;
  cloud: CloudSummary;
}

// -----------------------------------------------------------------------------
// Phase 7: Reconstruction, GIS / LiDAR & Advanced Analytics
// -----------------------------------------------------------------------------

/**
 * H-34: a DXF / SHP file as GPU line geometry, packed by the engine (no per-vertex JS objects).
 * `vertices`: 10 floats per vertex like mesh buffers (local position, normal, colour 0..1, local z);
 * absolute = local + `globalShift`. `lineIndices`: a line list (segment pairs).
 */
export interface VectorLoadResult {
  ok: boolean;
  crsWkt: string;
  polylineCount: number;
  vertexCount: number;
  globalShift: [number, number, number];
  localBounds: Aabb3;
  layers: string[];
  vertices: Float32Array;
  lineIndices: Uint32Array;
  elapsedMs: number;
}

/** BL-121: the geometry part of a `VectorLoadResult`, as read back from a project asset. */
export type LineGeometry = Pick<VectorLoadResult, 'vertices' | 'lineIndices' | 'localBounds'>;

export interface VectorLoadOptions {
  /**
   * Preferred shift (e.g. a cloud's, so the lines overlay it): used when the data lies near it,
   * otherwise the engine auto-shifts from the first vertex.
   */
  globalShift?: [number, number, number];
}

export type CsfPreset = 'steepSlope' | 'relief' | 'flat';

export interface CsfParams {
  preset?: CsfPreset;
  clothResolution?: number;
  rigidness?: number;
  timeStep?: number;
  maxIterations?: number;
  classThreshold?: number;
  slopeSmooth?: boolean;
  generateClothMesh?: boolean;
}

export interface CsfResult {
  ok: boolean;
  groundCloud: CloudSummary;
  offGroundCloud: CloudSummary;
  clothMesh?: MeshSummary;
  groundCount: number;
  offGroundCount: number;
  clothCols: number;
  clothRows: number;
  iterationsRun: number;
  elapsedMs: number;
}

export type RasterStatType = 'min' | 'max' | 'mean' | 'median' | 'stdDev';
export type EmptyCellFillType = 'leaveEmpty' | 'minHeight' | 'maxHeight' | 'linear' | 'kriging';

export interface RasterizeParams {
  gridStep?: number;
  projectionAxis?: 0 | 1 | 2;
  heightStat?: RasterStatType;
  emptyFill?: EmptyCellFillType;
  scalarFieldName?: string;
  generateCloud?: boolean;
  generateMesh?: boolean;
  generateHillshade?: boolean;
  hillshadeAzimuthDeg?: number;
  hillshadeAltitudeDeg?: number;
  contourInterval?: number;
  contourStart?: number;
}

export interface RasterizeResult {
  ok: boolean;
  rasterId: number;
  width: number;
  height: number;
  gridStep: number;
  minHeight: number;
  maxHeight: number;
  validCells: number;
  hillshadeRgba?: Uint8Array;
  rasterCloud?: CloudSummary;
  rasterMesh?: MeshSummary;
  contourCount: number;
  /** BL-033: heights above the engine's limit of 500 contour levels, not drawn. */
  contourLevelsSkipped: number;
  elapsedMs: number;
}

export interface Volume2d5Params {
  gridStep?: number;
  groundStat?: RasterStatType;
  ceilStat?: RasterStatType;
  emptyFill?: EmptyCellFillType;
  useConstantPlane?: boolean;
  constantPlaneZ?: number;
  generateDiffCloud?: boolean;
  generateDiffMesh?: boolean;
  /** What the report calls the data's length unit (default "m"). Nothing is converted. */
  unit?: string;
}

export interface Volume2d5Result {
  ok: boolean;
  rasterId: number;
  cutVolume: number;
  fillVolume: number;
  netVolume: number;
  matchedArea: number;
  gridWidth: number;
  gridHeight: number;
  validCells: number;
  minDiff: number;
  maxDiff: number;
  meanDiff: number;
  report: string;
  diffCloud?: CloudSummary;
  diffMesh?: MeshSummary;
  elapsedMs: number;
}

export interface Delaunay2d5Params {
  useBestFitPlane?: boolean;
  maxEdgeLength?: number;
  xyWeldEpsilon?: number;
}

export interface ScreenedPoissonParams {
  octreeDepth?: number;
  pointWeight?: number;
  samplesPerNode?: number;
  densityTrimQuantile?: number;
  autoEstimateNormals?: boolean;
}

export interface ReconstructionResult {
  ok: boolean;
  mesh: MeshSummary;
  trimmedTriangles: number;
  elapsedMs: number;
}

export type PrimitiveTypeStr = 'plane' | 'sphere' | 'cylinder' | 'cone' | 'torus';

export interface RansacParams {
  detectPlanes?: boolean;
  detectSpheres?: boolean;
  detectCylinders?: boolean;
  detectCones?: boolean;
  detectTori?: boolean;
  epsilon?: number;
  bitmapEpsilon?: number;
  normalThresholdDeg?: number;
  minSupportPoints?: number;
  maxPrimitives?: number;
  spawnPrimitiveMeshes?: boolean;
  splitPointSubsets?: boolean;
  seed?: number;
}

export interface DetectedPrimitiveInfo {
  type: PrimitiveTypeStr;
  name: string;
  inlierCount: number;
  rmsError: number;
  center: [number, number, number];
  axis: [number, number, number];
  radius: number;
  minorRadius: number;
  halfAngleDeg: number;
  color: [number, number, number];
}

export interface RansacResult {
  ok: boolean;
  primitives: DetectedPrimitiveInfo[];
  labeledCloud: CloudSummary;
  primitiveMeshes: MeshSummary[];
  subsetClouds: CloudSummary[];
  assignedPoints: number;
  unassignedPoints: number;
  elapsedMs: number;
}

export interface FacetsParams {
  maxDistance?: number;
  maxAngleDeg?: number;
  minPoints?: number;
  maxEdgeLength?: number;
  generateMesh?: boolean;
  /** The length unit named in the CSV header (default "m"). Nothing is converted. */
  unit?: string;
}

export interface FacetSummaryInfo {
  id: number;
  pointCount: number;
  centroid: [number, number, number];
  normal: [number, number, number];
  dipDeg: number;
  dipDirDeg: number;
  area: number;
  rms: number;
  color: [number, number, number];
}

export interface FacetsResult {
  ok: boolean;
  facets: FacetSummaryInfo[];
  labeledCloud: CloudSummary;
  facetsMesh?: MeshSummary;
  csvReport: string;
  elapsedMs: number;
}

export interface VirtualBroomParams {
  pathPoints?: [number, number, number][];
  broomWidth?: number;
  stepLength?: number;
  aboveThickness?: number;
  belowThickness?: number;
  autoAxisX?: boolean;
}

export interface VirtualBroomResult {
  ok: boolean;
  cleanCloud: CloudSummary;
  removedCloud: CloudSummary;
  cleanCount: number;
  removedCount: number;
  windowsSwept: number;
  elapsedMs: number;
}

export interface LabelConnectedSurfacesParams {
  maxGap?: number;
  maxNormalAngleDeg?: number;
  maxColorDiff?: number;
  minPoints?: number;
  autoColor?: boolean;
  splitClouds?: boolean;
  maxSplitClouds?: number;
}

export interface SurfaceLabelSummary {
  id: number;
  pointCount: number;
  centroid: [number, number, number];
  meanNormal: [number, number, number];
  color: [number, number, number];
}

export interface LabelConnectedSurfacesResult {
  ok: boolean;
  surfaces: SurfaceLabelSummary[];
  labeledCloud: CloudSummary;
  splitClouds: CloudSummary[];
  assignedPoints: number;
  elapsedMs: number;
}

/** H-23: renderer hardening observed at runtime by src/ui/securityProbe.ts. */
export interface SmokeSecurityReport {
  ok: boolean;
  /** The page carries a CSP whose script-src is 'self' without unsafe-inline / unsafe-eval. */
  cspStrict: boolean;
  evalBlocked: boolean;
  inlineScriptBlocked: boolean;
  windowOpenBlocked: boolean;
  navigationBlocked: boolean;
  /** CSP violations the app itself caused during the smoke run (must be empty). */
  unexpectedViolations: string[];
}

export interface SmokeTestReport {
  ok: boolean;
  nativeLoaded: boolean;
  simdLevel: string;
  gpuBackend: GpuBackend;
  gpuDescription: string;
  rasterizerMode?: RasterizerMode;
  octreePoints?: number;
  octreeNodes?: number;
  renderedPoints?: number;
  visibleClouds?: number;
  simdMinMaxValid: boolean;
  /** H-19: frames skipped while idle (render on demand). */
  idleFramesSkipped?: number;
  /** H-20: after a simulated device loss, a new WebGPU renderer came up and drew points. */
  deviceLossRecovered?: boolean;
  /** H-16: transparent 1x snapshot of the smoke scene: covered pixels and their mean colour. */
  imageCoverage?: { covered: number; total: number; meanRgb: [number, number, number] };
  /** H-34: magenta pixels of a smoke polyline set: before adding it, with it, after removing it. */
  polylines?: { magentaBefore: number; magentaWith: number; magentaAfter: number };
  /** BL-074: the same ring under two global shifts: magenta pixels of each and their centroid distance. */
  shiftReconcile?: { magentaSameShift: number; magentaOtherShift: number; centroidDistPx: number };
  /** H-23: CSP, window.open and navigation blocking. */
  security?: SmokeSecurityReport;
  /** 9.3b: when the first viewport frame finished (epoch ms); main turns it into `startupMs`. */
  viewportReadyEpochMs?: number;
  /** 9.3b: main process start → first viewport frame on the GPU (set by main). */
  startupMs?: number;
  /** BL-042: GPU frame bench rows (`--gpu-bench=N,M`). */
  gpuBench?: Array<Record<string, number | string | boolean>>;
  /** 9.2: out-of-core stress run on a file (`--stress-file=`): open time, log, and view rows. */
  stress?: {
    file: string;
    ramBudgetMB: number;
    points: number;
    octreeNodes: number;
    openMs: number;
    log: string[];
    views: Array<Record<string, number | string | boolean>>;
  };
  error?: string;
}

export const IPC_CHANNELS = {
  GET_SYSTEM_INFO: 'cnori:get-system-info',
  RUN_SIMD_MINMAX_PROBE: 'cnori:run-simd-minmax-probe',
  GET_TEST_SPIRAL: 'cnori:get-test-spiral',
  OPEN_FILE_DIALOG: 'cnori:open-file-dialog',
  SAVE_CNORI_DIALOG: 'cnori:save-cnori-dialog',
  LOAD_CLOUD: 'cnori:load-cloud',
  GENERATE_SYNTHETIC: 'cnori:generate-synthetic',
  LIST_CLOUDS: 'cnori:list-clouds',
  REMOVE_CLOUD: 'cnori:remove-cloud',
  GET_CLOUD_PREVIEW: 'cnori:get-cloud-preview',
  GET_CLOUD_LABELS: 'cnori:get-cloud-labels',
  BUILD_OCTREE: 'cnori:build-octree',
  OPEN_CNORI_CACHE: 'cnori:open-cnori-cache',
  SAVE_CNORI_CACHE: 'cnori:save-cnori-cache',
  REMOVE_OCTREE: 'cnori:remove-octree',
  FETCH_OCTREE_TILES: 'cnori:fetch-octree-tiles',
  COMPUTE_HISTOGRAM: 'cnori:compute-histogram',
  FILTER_BY_SCALAR: 'cnori:filter-by-scalar',
  CLONE_CLOUD: 'cnori:clone-cloud',
  MERGE_CLOUDS: 'cnori:merge-clouds',
  APPLY_TRANSFORM: 'cnori:apply-transform',
  // Phase 4
  PICK_POINT_OCTREE: 'cnori:pick-point-octree',
  SAMPLE_ELEVATION_PROFILE: 'cnori:sample-elevation-profile',
  CLIP_CLOUD_BY_BOX: 'cnori:clip-cloud-by-box',
  REPEAT_SLICE_CLOUD: 'cnori:repeat-slice-cloud',
  SEGMENT_CLOUD_POLYGON: 'cnori:segment-cloud-polygon',
  SEGMENT_CLOUD_BRUSH: 'cnori:segment-cloud-brush',
  SAVE_TEXT_FILE: 'cnori:save-text-file',
  SAVE_PNG_FILE: 'cnori:save-png-file',
  BEGIN_FILM_EXPORT: 'cnori:begin-film-export',
  WRITE_FILM: 'cnori:write-film',
  COMMIT_FILM: 'cnori:commit-film',
  ABORT_FILM: 'cnori:abort-film',
  // Phase 5
  SUBSAMPLE_CLOUD: 'cnori:subsample-cloud',
  FILTER_OUTLIERS: 'cnori:filter-outliers',
  ESTIMATE_NORMALS: 'cnori:estimate-normals',
  COMPUTE_GEOM_FEATURES: 'cnori:compute-geom-features',
  EXTRACT_CONNECTED_COMPONENTS: 'cnori:extract-connected-components',
  REGION_GROW_SURFACES: 'cnori:region-grow-surfaces',
  EVALUATE_SF_EXPR: 'cnori:evaluate-sf-expr',
  COMPUTE_CLOUD_DNA: 'cnori:compute-cloud-dna',
  // Phase 6
  LOAD_MESH: 'cnori:load-mesh',
  SAVE_MESH: 'cnori:save-mesh',
  SAVE_MESH_DIALOG: 'cnori:save-mesh-dialog',
  CREATE_DEMO_MESH: 'cnori:create-demo-mesh',
  REMOVE_MESH: 'cnori:remove-mesh',
  APPLY_TRANSFORM_MESH: 'cnori:apply-transform-mesh',
  GET_MESH_BUFFERS: 'cnori:get-mesh-buffers',
  SAMPLE_POINTS_ON_MESH: 'cnori:sample-points-on-mesh',
  ALIGN_POINT_PAIRS: 'cnori:align-point-pairs',
  ALIGN_BY_TARGET_LABELS: 'cnori:align-by-target-labels',
  RUN_ICP: 'cnori:run-icp',
  COMPUTE_C2C: 'cnori:compute-c2c',
  COMPUTE_C2M: 'cnori:compute-c2m',
  COMPUTE_M3C2: 'cnori:compute-m3c2',
  // Phase 7
  SAVE_CLOUD_FILE: 'cnori:save-cloud-file',
  SAVE_E57_MULTI: 'cnori:save-e57-multi',
  SAVE_GIS_DIALOG: 'cnori:save-gis-dialog',
  LOAD_VECTOR_POLYLINES: 'cnori:load-vector-polylines',
  RUN_CSF: 'cnori:run-csf',
  RASTERIZE_CLOUD: 'cnori:rasterize-cloud',
  EXPORT_GEOTIFF: 'cnori:export-geotiff',
  EXPORT_CONTOURS: 'cnori:export-contours',
  COMPUTE_VOLUME_2D5: 'cnori:compute-volume-2d5',
  RECONSTRUCT_DELAUNAY: 'cnori:reconstruct-delaunay',
  RECONSTRUCT_POISSON: 'cnori:reconstruct-poisson',
  DETECT_RANSAC_PRIMITIVES: 'cnori:detect-ransac-primitives',
  EXTRACT_FACETS: 'cnori:extract-facets',
  RUN_VIRTUAL_BROOM: 'cnori:run-virtual-broom',
  LABEL_CONNECTED_SURFACES: 'cnori:label-connected-surfaces',
  IS_SMOKE_TEST: 'cnori:is-smoke-test',
  REPORT_SMOKE_RESULT: 'cnori:report-smoke-result',
  // Phase 10.3: window titlebar overlay theme sync & H-23-safe recent files
  SET_WINDOW_THEME: 'cnori:set-window-theme',
  GET_RECENT_FILES: 'cnori:get-recent-files',
  OPEN_RECENT_FILE: 'cnori:open-recent-file',
  CLEAR_RECENT_FILES: 'cnori:clear-recent-files',
  FORGET_RECENT_FILE: 'cnori:forget-recent-file',
  // Desktop project & batch export shell channels
  BEGIN_PROJECT_SAVE: 'cnori:begin-project-save',
  COMMIT_PROJECT_SAVE: 'cnori:commit-project-save',
  ABORT_PROJECT_SAVE: 'cnori:abort-project-save',
  OPEN_PROJECT_DIALOG: 'cnori:open-project-dialog',
  SAVE_PIPELINE_FILE: 'cnori:save-pipeline-file',
  OPEN_PIPELINE_FILE: 'cnori:open-pipeline-file',
  EXTRACT_PROJECT: 'cnori:extract-project',
  CLEANUP_PROJECT_SESSION: 'cnori:cleanup-project-session',
  CHOOSE_BATCH_EXPORT_PATHS: 'cnori:choose-batch-export-paths',
  SET_DIRTY_STATE: 'cnori:set-dirty-state',
  CLOSE_SAVE_REQUESTED: 'cnori:close-save-requested',
  CONFIRM_CLOSE_NOW: 'cnori:confirm-close-now',
  CONSUME_LAUNCH_FILES: 'cnori:consume-launch-files',
  LAUNCH_FILES: 'cnori:launch-files',
  SET_TASK_PROGRESS: 'cnori:set-task-progress',
  SHOW_IN_FOLDER: 'cnori:show-in-folder',
  GET_ASSISTANT_SETTINGS: 'cnori:get-assistant-settings',
  SET_ASSISTANT_SETTINGS: 'cnori:set-assistant-settings',
  ASK_ASSISTANT: 'cnori:ask-assistant',
  CANCEL_ASSISTANT: 'cnori:cancel-assistant',
} as const;

export interface ProjectAssetSpec {
  id: string;
  ext: 'cnori' | 'ply' | 'glb' | 'json';
}

export interface BeginProjectSaveResult {
  token: string;
  projectPath: string;
  /** Map from asset id -> main-owned staging file path granted for writing. */
  assetPaths: Record<string, string>;
}

export interface ExtractProjectResult {
  token: string;
  projectPath: string;
  manifestJson: string;
  /** Map from archive entry name (e.g. "assets/c_1.cnori") -> main-extracted path granted for reading. */
  extractedPaths: Record<string, string>;
}

export interface BatchExportItemSpec {
  id: string;
  name: string;
  kind: 'pointcloud' | 'mesh';
  /** Suggested standard file extension without dot (e.g. "laz", "e57", "glb", "obj"). */
  ext: string;
}

export interface BatchExportPlan {
  directory: string;
  /** Ordered list matching input items with main-sanitized, collision-free, write-granted paths. */
  targets: Array<{ id: string; filePath: string }>;
}

export interface RecentFileEntry {
  path: string;
  name: string;
  ext: string;
  openedAt: number;
}

/**
 * BL-086: where the scene shows an entity whose data was not moved with it: its row-major 4x4 entity
 * transform (`shownTransform(entity)`), or null when it is shown where its data is. Operations on two
 * or more entities take one per entity, as required arguments, so no caller can forget the move.
 */
export type EntityTransformArg = number[] | null;

export interface CnoriBridgeApi {
  getSystemInfo(): Promise<NativeSystemInfo>;
  runSimdMinMaxProbe(sampleCount: number): Promise<MinMaxProbeResult>;
  getTestSpiral(pointCount: number): Promise<Float32Array>;
  openFileDialog(): Promise<string[]>;
  saveCnoriDialog(defaultName: string): Promise<string | null>;
  loadCloud(filePath: string, options?: LoadCloudOptions): Promise<LoadCloudResult>;
  generateSyntheticCloud(options?: GenerateSyntheticOptions): Promise<GenerateSyntheticResult>;
  listClouds(): Promise<CloudSummary[]>;
  removeCloud(cloudId: number): Promise<boolean>;
  /**
   * H-28: undo / redo of a native edit: makes retained `version` the cloud's head again (O(1)).
   * Rejects when the version was released or evicted under the RAM budget.
   */
  restoreCloudVersion(cloudId: number, version: number): Promise<CloudSummary>;
  /** H-28: drops retained versions no undo step can reach any more. */
  releaseCloudVersions(cloudId: number, versions: number[]): Promise<number>;
  getCloudPreview(cloudId: number, maxPoints?: number): Promise<PreviewBufferResult>;
  getCloudLabels(cloudId: number): Promise<LabeledPoint[]>;
  buildOctree(cloudId: number, options?: OctreeBuildOptions): Promise<OctreeBuildResult>;
  openCnoriCache(filePath: string, options?: CnoriOpenOptions): Promise<CnoriOpenResult>;
  /**
   * BL-076: verifies the node data of an open made with `deferVerify` and returns its cloud, the
   * only way the cloud reaches operators. Rejects on a checksum mismatch or a cancel; the octree
   * then stays view-only and keeps hiding damaged nodes.
   */
  finishCnoriOpen(octreeId: number): Promise<CnoriFinishResult>;
  /** H-27b3: header probe of a point file (no points read). */
  probePointFile(filePath: string, options?: LoadCloudOptions): Promise<PointFileProbe>;
  /**
   * H-27b3: streams a point file larger than the RAM budget into `.cnori` v2 in the engine's own
   * cache folder and opens it mapped. The engine picks the cache path; the renderer never does.
   */
  ingestCloudToCache(filePath: string, options?: LoadCloudOptions): Promise<IngestResult>;
  /** H-27: writes `.cnori` v2; pass the entity's cloud to keep every attribute of its head version. */
  saveCnoriCache(octreeId: number, filePath: string, cloudId?: number): Promise<CnoriSaveResult>;
  removeOctree(octreeId: number): Promise<boolean>;
  /** H-07: releases a Rasterize / 2.5D Volume grid (`RasterizeResult.rasterId`, `Volume2d5Result.rasterId`). */
  removeRaster(rasterId: number): Promise<boolean>;
  /** H-07: live native registry entries (leak checks). */
  getRegistryStats(): Promise<RegistryStats>;
  fetchOctreeTilesBatch(octreeId: number, nodeIds: number[]): Promise<TileBatchResult>;
  computeScalarHistogram(
    cloudId: number,
    fieldName?: string,
    bins?: number
  ): Promise<ScalarHistogramResult>;
  filterCloudByScalar(
    cloudId: number,
    fieldName: string,
    minVal: number,
    maxVal: number,
    splitOutside: boolean
  ): Promise<LoadCloudResult>;
  cloneCloud(cloudId: number, newName?: string): Promise<CloudSummary>;
  /** BL-086: `shown[i]` is where the scene shows cloud `i`; the merged points lie there. */
  mergeClouds(cloudIds: number[], mergedName: string, shown: EntityTransformArg[]): Promise<CloudSummary>;
  /**
   * Moves the points by an absolute matrix (`applyToGlobal`) or a local one. With `shown` (needs
   * `applyToGlobal`) the cloud is moved from where the scene shows it: its entity transform ends up
   * in the points, so the entity must go back to the identity (`bakedTransform` of
   * `commitCloudEdit`).
   */
  applyTransformToCloud(
    cloudId: number,
    mat16RowMajor: number[],
    applyToGlobal?: boolean,
    shown?: EntityTransformArg
  ): Promise<CloudSummary>;
  // Phase 4
  pickPointOctree(
    octreeId: number,
    cloudId: number | null,
    params: RayPickParams
  ): Promise<RayPickHit>;
  sampleElevationProfile(
    octreeId: number,
    polylineWorld: [number, number, number][],
    corridorWidth: number,
    numBins: number,
    modelMatrix?: number[],
    /** BL-074: absolute origin of the frame `modelMatrix` maps into; `globalZShift` is its z. */
    worldOrigin?: [number, number, number]
  ): Promise<ElevationProfileResult>;
  clipCloudByBox(
    cloudId: number,
    clipBox: ClipBoxParams,
    modelMatrix?: number[],
    splitOutside?: boolean
  ): Promise<LoadCloudResult>;
  repeatSliceCloud(
    cloudId: number,
    params: RepeatSliceParams,
    modelMatrix?: number[]
  ): Promise<RepeatSliceResult>;
  segmentCloudPolygon(
    cloudId: number,
    params: SegmentPolygonParams
  ): Promise<SegmentCloudResult>;
  segmentCloudBrush(
    cloudId: number,
    params: SegmentBrushParams
  ): Promise<SegmentCloudResult>;
  saveTextFile(
    defaultName: string,
    extension: string,
    content: string
  ): Promise<string | null>;
  savePngFile(defaultName: string, pngBytes: Uint8Array): Promise<string | null>;
  /** 8.7: asks where to put a flythrough and starts writing it; null when the user backs out. */
  beginFilmExport(format: FilmFormat, defaultName: string): Promise<string | null>;
  /** `at` is a byte position in a video, or the number of a picture (from 1). */
  writeFilm(token: string, at: number, bytes: Uint8Array): Promise<void>;
  /** The finished video file, or the folder with the pictures. */
  commitFilm(token: string): Promise<string>;
  /** Removes everything the export wrote. */
  abortFilm(token: string): Promise<void>;
  // Phase 5
  subsampleCloud(cloudId: number | null, params: SubsampleParams): Promise<SubsampleCloudResult>;
  filterOutliers(cloudId: number, params: OutlierFilterParams): Promise<OutlierFilterResult>;
  estimateNormals(cloudId: number, params: NormalEstimationParams): Promise<NormalEstimationResult>;
  computeGeometricFeatures(
    cloudId: number,
    radius: number,
    featureMask: number
  ): Promise<GeometricFeaturesResult>;
  extractConnectedComponents(
    cloudId: number,
    params: ConnectedComponentsParams
  ): Promise<SegmentationGroupResult>;
  regionGrowSmoothSurfaces(
    cloudId: number,
    params: RegionGrowParams
  ): Promise<SegmentationGroupResult>;
  evaluateSfExpression(
    cloudId: number,
    expression: string,
    outputFieldName: string
  ): Promise<SfCalcResult>;
  computeCloudDna(cloudId: number): Promise<CloudDnaReport>;
  // Phase 6
  loadMesh(filePath: string): Promise<LoadMeshResult>;
  probePly(filePath: string): Promise<PlyProbe>;
  saveMesh(meshId: number, filePath: string): Promise<{ ok: boolean; elapsedMs: number }>;
  saveMeshDialog(defaultName: string): Promise<string | null>;
  createDemoMesh(
    kind: 'icosphere' | 'plane',
    radius?: number,
    subdivisions?: number,
    name?: string
  ): Promise<MeshSummary>;
  removeMesh(meshId: number): Promise<boolean>;
  /** H-09: RAM budget (bytes) for the engine's derived-data caches (KD-trees, packed tiles). */
  setCacheBudget(bytes: number): Promise<CacheStats>;
  getCacheStats(): Promise<CacheStats>;
  applyTransformToMesh(
    meshId: number,
    mat16RowMajor: number[],
    applyToGlobal?: boolean
  ): Promise<MeshSummary>;
  /**
   * BL-124: a new mesh: this one moved by an absolute matrix from where the scene shows it (`shown`,
   * its unbaked entity transform). The source mesh is not changed, so undo can show it again.
   */
  moveMesh(meshId: number, mat16RowMajor: number[], shown: EntityTransformArg): Promise<MeshSummary>;
  getMeshBuffers(meshId: number, scalarIndex?: number): Promise<MeshBuffersResult>;
  samplePointsOnMesh(meshId: number, sampleCount: number, seed?: number): Promise<SampleMeshResult>;
  alignPointPairs(
    pairs: PointPairInput[],
    constraints?: AlignConstraints
  ): Promise<PointPairAlignResult>;
  alignByTargetLabels(
    refTargetCloudId: number,
    alignedTargetCloudId: number,
    linkedScanCloudId: number,
    constraints: AlignConstraints,
    refShown: EntityTransformArg,
    alignedShown: EntityTransformArg,
    scanShown: EntityTransformArg
  ): Promise<PointPairAlignResult>;
  runIcp(
    refCloudId: number,
    alignedCloudId: number,
    params: IcpParams,
    applyTransform: boolean,
    refShown: EntityTransformArg,
    alignedShown: EntityTransformArg
  ): Promise<IcpResult>;
  computeC2CDistance(
    refCloudId: number,
    comparedCloudId: number,
    params: C2CParams,
    refShown: EntityTransformArg,
    comparedShown: EntityTransformArg
  ): Promise<DistanceStatsResult>;
  computeC2MDistance(
    meshId: number,
    comparedCloudId: number,
    params: C2MParams,
    meshShown: EntityTransformArg,
    comparedShown: EntityTransformArg
  ): Promise<DistanceStatsResult>;
  computeM3C2Distance(
    cloud1Id: number,
    cloud2Id: number,
    params: M3C2Params,
    cloud1Shown: EntityTransformArg,
    cloud2Shown: EntityTransformArg
  ): Promise<DistanceStatsResult>;
  // Phase 7
  saveCloudFile(
    cloudId: number,
    filePath: string,
    binary?: boolean
  ): Promise<{ ok: boolean; elapsedMs: number }>;
  saveE57Multi(cloudIds: number[], filePath: string): Promise<{ ok: boolean; elapsedMs: number }>;
  saveGisDialog(
    defaultName: string,
    kind: 'geotiff' | 'contours' | 'cloud' | 'e57'
  ): Promise<string | null>;
  loadVectorPolylines(filePath: string, options?: VectorLoadOptions): Promise<VectorLoadResult>;
  /** BL-121: a polyline item's geometry as a project asset (binary PLY, `vertex` + `edge`). */
  saveLineGeometry(
    vertices: Float32Array,
    lineIndices: Uint32Array,
    filePath: string
  ): Promise<{ ok: boolean; elapsedMs: number }>;
  loadLineGeometry(filePath: string): Promise<LineGeometry>;
  runCsf(cloudId: number, params?: CsfParams): Promise<CsfResult>;
  /** `shown`: where the scene shows the cloud (BL-125); the raster and its outputs lie there. */
  rasterizeCloud(cloudId: number, params?: RasterizeParams, shown?: EntityTransformArg): Promise<RasterizeResult>;
  exportGeoTiff(
    rasterId: number,
    filePath: string,
    exportHillshadeRgb?: boolean
  ): Promise<{ ok: boolean; elapsedMs: number }>;
  exportContours(
    rasterId: number,
    interval: number,
    filePath: string,
    startElevation?: number
  ): Promise<{ ok: boolean; contourCount: number; contourLevelsSkipped: number; elapsedMs: number }>;
  computeVolume2d5(
    groundCloudId: number | null,
    ceilCloudId: number,
    params: Volume2d5Params,
    groundShown: EntityTransformArg,
    ceilShown: EntityTransformArg
  ): Promise<Volume2d5Result>;
  reconstructDelaunay2d5(
    cloudId: number,
    params?: Delaunay2d5Params
  ): Promise<ReconstructionResult>;
  reconstructScreenedPoisson(
    cloudId: number,
    params?: ScreenedPoissonParams
  ): Promise<ReconstructionResult>;
  detectRansacPrimitives(cloudId: number, params?: RansacParams): Promise<RansacResult>;
  extractFacets(cloudId: number, params?: FacetsParams): Promise<FacetsResult>;
  runVirtualBroom(cloudId: number, params?: VirtualBroomParams): Promise<VirtualBroomResult>;
  labelConnectedSurfaces(
    cloudId: number,
    params?: LabelConnectedSurfacesParams
  ): Promise<LabelConnectedSurfacesResult>;
  isSmokeTest(): Promise<boolean>;
  reportSmokeResult(report: SmokeTestReport): Promise<void>;

  // ---- H-01 / H-23: shell additions (served by preload + main) ----
  /** Resolves real dropped files to paths (webUtils.getPathForFile) and has main grant them for reading. */
  getPathsForDroppedFiles(files: File[]): Promise<string[]>;
  /** Engine lifecycle notifications (native host restarted / unavailable). Returns an unsubscribe fn. */
  onEngineEvent(cb: (ev: EngineEvent) => void): () => void;
  /** Phase 10.3: syncs BrowserWindow background and Windows titleBarOverlay colors (#RRGGBB). */
  setWindowTheme(color: string, symbolColor: string): Promise<void>;
  /** Phase 10.3: H-23-safe list of recently opened files persisted by main. */
  getRecentFiles(): Promise<RecentFileEntry[]>;
  /** Phase 10.3: validates requestedPath against main's recent-files allowlist and grants read access. */
  openRecentFile(filePath: string): Promise<string | null>;
  /** Phase 10.3: clears main's persisted recent-files list. */
  clearRecentFiles(): Promise<void>;
  /** BL-143: takes one file off that list (it could not be opened). */
  forgetRecentFile(filePath: string): Promise<void>;
  /** Single-file project save: dialog + main-owned staging paths granted for native write. */
  beginProjectSave(defaultName: string, assets: ProjectAssetSpec[]): Promise<BeginProjectSaveResult | null>;
  /** Packs staged project assets + manifest JSON atomically into the chosen .cnoriproj file. */
  commitProjectSave(token: string, manifestJson: string): Promise<{ projectPath: string; fileBytes: number }>;
  /** Cleans up staging files when a project save is cancelled or fails. */
  abortProjectSave(token: string): Promise<void>;
  /** Native open dialog filtered to ComparaNori Project (.cnoriproj). */
  openProjectDialog(): Promise<string | null>;
  /** 8.1: writes a recipe to a file the user picks. Returns its path, or null when cancelled. */
  savePipelineFile(defaultName: string, content: string): Promise<string | null>;
  /** 8.1: the text of a recipe file the user picks; `text` is null when it is too large to be one. */
  openPipelineFile(): Promise<{ filePath: string; text: string | null } | null>;
  /** Extracts a previously granted .cnoriproj file into a private staging dir and grants reads. */
  extractProject(projectPath: string): Promise<ExtractProjectResult>;
  /** Removes staging directory created by extractProject. */
  cleanupProjectSession(token: string): Promise<void>;
  /** Folder picker for batch-exporting multiple clouds/meshes in standard formats (LAZ/E57/GLB/OBJ). */
  chooseBatchExportPaths(items: BatchExportItemSpec[]): Promise<BatchExportPlan | null>;
  /** Informs main whether the workspace has unsaved edits for close-window confirmation. */
  setDirtyState(dirty: boolean): Promise<void>;
  /** Fired when user chooses "Save Project…" in the unsaved-changes close dialog. */
  onCloseSaveRequested(cb: () => void): () => void;
  /** Completes a pending window close after the renderer finishes saving. */
  confirmCloseNow(): Promise<void>;
  /** Returns & clears any file paths passed via Windows "Open With" / command line on startup. */
  consumeLaunchFiles(): Promise<string[]>;
  /**
   * Fired when launch files are waiting (a second instance forwarded some, or the startup ones were
   * resolved late): fetch them with `consumeLaunchFiles`.
   */
  onLaunchFiles(cb: () => void): () => void;
  /**
   * 11.8: progress on the taskbar button: 0..1, 'busy' while the amount is unknown, null for none.
   * `attention` flashes the button when the window is in the background (a long job ended).
   */
  setTaskProgress(progress: number | 'busy' | null, attention?: boolean): Promise<void>;
  /** 11.8: shows a file this session wrote in Explorer. False if main did not write it or it is gone. */
  showInFolder(filePath: string): Promise<boolean>;
  /** Phase 8.2: the optional AI server. The stored key is never handed to the renderer. */
  getAssistantSettings(): Promise<AssistantSettings>;
  setAssistantSettings(change: AssistantSettingsChange): Promise<AssistantSettings>;
  /** Sends the messages to the user's AI server and gives its answer; rejects with a message for the user. */
  askAssistant(messages: ChatMessage[]): Promise<string>;
  cancelAssistant(): Promise<void>;

  // ---- H-02 / H-03: job binding (served by the renderer engine client) ----
  /**
   * Binds the NEXT engine call issued synchronously after this one to UI job `uiJobId`.
   * Native progress for that call is mapped into [from, to] (defaults 0..1). Must be followed
   * immediately by the call (no `await` in between); an unused binding expires at the next microtask.
   */
  bindNextCall(uiJobId: string, from?: number, to?: number): void;
  /** Cancels every in-flight engine call bound to `uiJobId`. Resolves true if a native job was signalled. */
  cancelJob(uiJobId: string): Promise<boolean>;
  /** Job events (started/progress) for bound calls. Returns an unsubscribe fn. */
  onJobEvent(cb: (uiJobId: string, ev: JobEvent) => void): () => void;
}

/**
 * BL-046: points drawn per frame on an integrated GPU. Measured on the Radeon 660M (50M-point
 * cloud, close view, high-quality splatting, EDL): ~8 ms fixed + ~4.5 ms per million points;
 * 12M → 44 ms, 3M → 21.7 ms, 2M → 16.9 ms, 1.5M → 15.1 ms median / 16.7 ms P90.
 */
export const INTEGRATED_GPU_POINT_BUDGET = 1_500_000;

/**
 * Computes conservative RAM/VRAM/LOD budgets so ComparaNori runs smoothly on both
 * 10-year-old 4 GB RAM laptops (WebGL 2) and modern discrete GPUs (WebGPU).
 */
export function computeAdaptiveHardwareBudget(
  totalRamBytes: number,
  backend: GpuBackend,
  maxGpuBufferSize: number,
  gpuMemory: ResolvedGpuMemory | null = null
): HardwareBudget {
  const base = tierBudget(totalRamBytes, backend, maxGpuBufferSize);
  if (!gpuMemory) return base;
  // H-20: size the tile budget from the GPU's real memory, never above the tier's cap.
  const MiB = 1024 * 1024;
  const GiB = 1024 * MiB;
  if (!gpuMemory.integrated) {
    const fromVram = Math.max(256 * MiB, Math.floor(gpuMemory.dedicatedBytes * 0.6));
    return { ...base, maxVramBudgetBytes: Math.min(base.maxVramBudgetBytes, fromVram), vramSource: 'dedicated-vram' };
  }
  // Integrated: tiles live in system RAM shared with everything else.
  const fromShared = Math.max(256 * MiB, Math.floor(gpuMemory.sharedBytes * 0.15));
  return {
    ...base,
    maxVramBudgetBytes: Math.min(base.maxVramBudgetBytes, 1 * GiB, fromShared),
    // BL-046: the tier's point budget assumes a discrete GPU's throughput.
    targetPointBudget: Math.min(base.targetPointBudget, INTEGRATED_GPU_POINT_BUDGET),
    vramSource: 'shared-memory',
  };
}

function tierBudget(totalRamBytes: number, backend: GpuBackend, maxGpuBufferSize: number): HardwareBudget {
  const GiB = 1024 * 1024 * 1024;
  const MiB = 1024 * 1024;
  const safeRam = Math.max(totalRamBytes, 2 * GiB);

  const maxRamCacheBytes = Math.min(
    Math.max(Math.floor(safeRam * 0.35), 512 * MiB),
    16 * GiB
  );

  if (backend !== 'webgpu' || safeRam <= 6 * GiB || maxGpuBufferSize < 256 * MiB) {
    return {
      tier: 'low-spec',
      maxRamCacheBytes: Math.min(maxRamCacheBytes, 2 * GiB),
      maxVramBudgetBytes: 512 * MiB,
      targetPointBudget: 2_500_000,
      vramSource: 'tier-default',
    };
  }

  if (maxGpuBufferSize >= 2 * GiB && safeRam >= 24 * GiB) {
    return {
      tier: 'high-performance',
      maxRamCacheBytes,
      maxVramBudgetBytes: 4 * GiB,
      targetPointBudget: 25_000_000,
      vramSource: 'tier-default',
    };
  }

  return {
    tier: 'standard',
    maxRamCacheBytes,
    maxVramBudgetBytes: 2_400 * MiB,
    targetPointBudget: 12_000_000,
    vramSource: 'tier-default',
  };
}
