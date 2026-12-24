/**
 * Loads cnori_native.node. Imported ONLY by the native host (utilityProcess) and by vitest —
 * never by the Electron main process or the renderer (ADR-0001, check-rules `native-addon-only-in-native-host`).
 * Must not import 'electron' so Node-only test runners can use it.
 */
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import type {
  EntityTransformArg,
  AlignConstraints,
  CacheStats,
  C2CParams,
  C2MParams,
  ClipBoxParams,
  CloudDnaReport,
  CloudSummary,
  ConnectedComponentsParams,
  CsfParams,
  CsfResult,
  Delaunay2d5Params,
  DistanceStatsResult,
  ElevationProfileResult,
  FacetsParams,
  FacetsResult,
  GenerateSyntheticOptions,
  GenerateSyntheticResult,
  GeometricFeaturesResult,
  IcpParams,
  IcpResult,
  LabelConnectedSurfacesParams,
  LabelConnectedSurfacesResult,
  LabeledPoint,
  LoadCloudOptions,
  LoadCloudResult,
  LoadMeshResult,
  PlyProbe,
  M3C2Params,
  MeshBuffersResult,
  MeshSummary,
  MinMaxProbeResult,
  NativeSystemInfo,
  NormalEstimationParams,
  NormalEstimationResult,
  OctreeBuildOptions,
  OctreeBuildResult,
  CnoriFinishResult,
  CnoriOpenOptions,
  CnoriOpenResult,
  IngestResult,
  LineGeometry,
  VectorLoadOptions,
  PointFileProbe,
  CnoriSaveResult,
  OutlierFilterParams,
  OutlierFilterResult,
  PointPairAlignResult,
  PointPairInput,
  PreviewBufferResult,
  RansacParams,
  RansacResult,
  RasterizeParams,
  RasterizeResult,
  RayPickHit,
  RayPickParams,
  ReconstructionResult,
  RegionGrowParams,
  RepeatSliceParams,
  RepeatSliceResult,
  SampleMeshResult,
  ScalarHistogramResult,
  ScreenedPoissonParams,
  SegmentBrushParams,
  SegmentCloudResult,
  SegmentPolygonParams,
  SegmentationGroupResult,
  SfCalcResult,
  SubsampleCloudResult,
  SubsampleParams,
  TileBatchResult,
  VectorLoadResult,
  VirtualBroomParams,
  VirtualBroomResult,
  Volume2d5Params,
  Volume2d5Result,
  RegistryStats,
} from '@shared/ipc';

export interface AsyncJobHandle<T> {
  jobId: number;
  promise: Promise<T>;
}


export interface NativeAddonModule {
  // Phase 0
  getSystemInfo(): NativeSystemInfo;
  /** 12.1a: ids handed out from now on are above `base`. Host only; the page cannot call it. */
  setIdBase(base: number): void;
  computeMinMax(data: Float32Array): MinMaxProbeResult;
  createZeroCopyTestSpiral(pointCount: number): Float32Array;
  /** Worker-thread variants used by the engine host (H-04: the host JS thread never blocks). */
  testSpiralAsync(pointCount: number): Promise<Float32Array>;
  simdMinMaxProbeAsync(pointCount: number): Promise<MinMaxProbeResult>;
  // Phase 1 (progress arrives via beginJob, not a per-call callback)
  loadCloudAsync(filePath: string, options?: LoadCloudOptions): AsyncJobHandle<LoadCloudResult>;
  generateSyntheticCloudAsync(
    options?: GenerateSyntheticOptions
  ): AsyncJobHandle<GenerateSyntheticResult>;
  saveCloudAsync(
    cloudId: number,
    filePath: string,
    options?: { binary?: boolean }
  ): Promise<{ ok: boolean; elapsedMs: number }>;
  cancelJob(jobId: number): boolean;
  /**
   * H-02/H-03: binds the next *Async export called synchronously afterwards to a new native job.
   * Returns the native job id (pass to cancelJob). `onProgress` receives throttled (<= 20 Hz) progress.
   */
  beginJob(
    onProgress?: (progress01: number, stage: string) => void,
    /** Test hook: the worker cancels its own token at the first report >= this value (deterministic cancel-mid-flight). */
    options?: { cancelAtProgress?: number }
  ): number;
  /** Releases an unconsumed beginJob() binding; true means the last call was not job-capable. */
  endPendingJob(): boolean;
  /** Live native job bookkeeping, for leak tests. */
  getJobStats(): { tokens: number; progressSinks: number };
  setCacheBudget(bytes: number): CacheStats;
  getCacheStats(): CacheStats;
  listClouds(): CloudSummary[];
  removeCloud(cloudId: number): boolean;
  restoreCloudVersion(cloudId: number, version: number): CloudSummary;
  releaseCloudVersions(cloudId: number, versions: number[]): number;
  getCloudPreviewBuffer(cloudId: number, maxPoints?: number): Promise<PreviewBufferResult>;
  getCloudLabels(cloudId: number): LabeledPoint[];
  // Phase 2
  buildOctreeAsync(
    cloudId: number,
    options?: OctreeBuildOptions
  ): AsyncJobHandle<OctreeBuildResult>;
  openCnoriCacheAsync(filePath: string, options?: CnoriOpenOptions): Promise<CnoriOpenResult>;
  finishCnoriOpenAsync(octreeId: number): Promise<CnoriFinishResult>;
  saveCnoriCacheAsync(octreeId: number, filePath: string, cloudId?: number): Promise<CnoriSaveResult>;
  removeOctree(octreeId: number): boolean;
  /** H-07: releases a Rasterize / 2.5D Volume grid. */
  removeRaster(rasterId: number): boolean;
  /** H-07: live registry entries, for leak tests. */
  getRegistryStats(): RegistryStats;
  fetchOctreeTilesBatch(octreeId: number, nodeIds: Uint32Array | number[]): Promise<TileBatchResult>;
  // Phase 3
  computeScalarHistogram(
    cloudId: number,
    fieldName?: string,
    bins?: number
  ): Promise<ScalarHistogramResult>;
  filterCloudByScalarAsync(
    cloudId: number,
    fieldName: string,
    minVal: number,
    maxVal: number,
    splitOutside: boolean
  ): Promise<LoadCloudResult>;
  cloneCloud(cloudId: number, newName?: string): Promise<CloudSummary>;
  mergeClouds(cloudIds: number[], mergedName?: string, shown?: EntityTransformArg[]): Promise<CloudSummary>;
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
  clipCloudByBoxAsync(
    cloudId: number,
    clipBox: ClipBoxParams,
    modelMatrix?: number[],
    splitOutside?: boolean
  ): Promise<LoadCloudResult>;
  repeatSliceCloudAsync(
    cloudId: number,
    params: RepeatSliceParams,
    modelMatrix?: number[]
  ): Promise<RepeatSliceResult>;
  segmentCloudPolygonAsync(
    cloudId: number,
    params: SegmentPolygonParams
  ): Promise<SegmentCloudResult>;
  segmentCloudBrushAsync(
    cloudId: number,
    params: SegmentBrushParams
  ): Promise<SegmentCloudResult>;
  // Phase 5
  subsampleCloudAsync(
    cloudId: number | null,
    params: SubsampleParams
  ): Promise<SubsampleCloudResult>;
  filterOutliersAsync(
    cloudId: number,
    params: OutlierFilterParams
  ): Promise<OutlierFilterResult>;
  estimateNormalsAsync(
    cloudId: number,
    params: NormalEstimationParams
  ): Promise<NormalEstimationResult>;
  computeGeometricFeaturesAsync(
    cloudId: number,
    radius: number,
    featureMask: number
  ): Promise<GeometricFeaturesResult>;
  extractConnectedComponentsAsync(
    cloudId: number,
    params: ConnectedComponentsParams
  ): Promise<SegmentationGroupResult>;
  regionGrowSmoothSurfacesAsync(
    cloudId: number,
    params: RegionGrowParams
  ): Promise<SegmentationGroupResult>;
  evaluateSfExpressionAsync(
    cloudId: number,
    expression: string,
    outputFieldName: string
  ): Promise<SfCalcResult>;
  computeCloudDnaAsync(cloudId: number): Promise<CloudDnaReport>;
  // Phase 6
  loadMeshAsync(filePath: string): Promise<LoadMeshResult>;
  probePlyAsync(filePath: string): Promise<PlyProbe>;
  probePointFileAsync(filePath: string, options: LoadCloudOptions): Promise<PointFileProbe>;
  /** Writes `${outBase}-${scan}.cnori`, opens each mapped and removes its name; job-bound. */
  ingestCloudToCnoriAsync(inPath: string, outBase: string, options: LoadCloudOptions): Promise<IngestResult>;
  saveMeshAsync(meshId: number, filePath: string): Promise<{ ok: boolean; elapsedMs: number }>;
  createDemoMesh(
    kind: 'icosphere' | 'plane',
    radius?: number,
    subdivisions?: number,
    name?: string
  ): Promise<MeshSummary>;
  removeMesh(meshId: number): boolean;
  applyTransformToMesh(
    meshId: number,
    mat16RowMajor: number[],
    applyToGlobal?: boolean
  ): Promise<MeshSummary>;
  moveMesh(meshId: number, mat16RowMajor: number[], shown: EntityTransformArg): Promise<MeshSummary>;
  getMeshBuffers(meshId: number, scalarIndex?: number): Promise<MeshBuffersResult>;
  samplePointsOnMeshAsync(
    meshId: number,
    sampleCount: number,
    seed?: number
  ): Promise<SampleMeshResult>;
  alignPointPairs(
    pairs: PointPairInput[],
    constraints?: AlignConstraints
  ): PointPairAlignResult;
  alignByTargetLabelsAsync(
    refTargetCloudId: number,
    alignedTargetCloudId: number,
    linkedScanCloudId?: number,
    constraints?: AlignConstraints,
    refShown?: EntityTransformArg,
    alignedShown?: EntityTransformArg,
    scanShown?: EntityTransformArg
  ): Promise<PointPairAlignResult>;
  runIcpAsync(
    refCloudId: number,
    alignedCloudId: number,
    params?: IcpParams,
    applyTransform?: boolean,
    refShown?: EntityTransformArg,
    alignedShown?: EntityTransformArg
  ): Promise<IcpResult>;
  computeC2CDistanceAsync(
    refCloudId: number,
    comparedCloudId: number,
    params?: C2CParams,
    refShown?: EntityTransformArg,
    comparedShown?: EntityTransformArg
  ): Promise<DistanceStatsResult>;
  computeC2MDistanceAsync(
    meshId: number,
    comparedCloudId: number,
    params?: C2MParams,
    meshShown?: EntityTransformArg,
    comparedShown?: EntityTransformArg
  ): Promise<DistanceStatsResult>;
  computeM3C2DistanceAsync(
    cloud1Id: number,
    cloud2Id: number,
    params?: M3C2Params,
    cloud1Shown?: EntityTransformArg,
    cloud2Shown?: EntityTransformArg
  ): Promise<DistanceStatsResult>;
  // Phase 7
  saveE57MultiAsync(cloudIds: number[], filePath: string): Promise<{ ok: boolean; elapsedMs: number }>;
  loadVectorPolylinesAsync(filePath: string, options?: VectorLoadOptions): Promise<VectorLoadResult>;
  saveLineGeometryAsync(
    vertices: Float32Array,
    lineIndices: Uint32Array,
    filePath: string
  ): Promise<{ ok: boolean; elapsedMs: number }>;
  loadLineGeometryAsync(filePath: string): Promise<LineGeometry>;
  runCsfAsync(cloudId: number, params?: CsfParams): Promise<CsfResult>;
  rasterizeCloudAsync(cloudId: number, params?: RasterizeParams, shown?: EntityTransformArg): Promise<RasterizeResult>;
  exportGeoTiffAsync(
    rasterId: number,
    filePath: string,
    exportHillshadeRgb?: boolean
  ): Promise<{ ok: boolean; elapsedMs: number }>;
  exportContoursAsync(
    rasterId: number,
    interval: number,
    filePath: string,
    startElevation?: number
  ): Promise<{ ok: boolean; contourCount: number; contourLevelsSkipped: number; elapsedMs: number }>;
  computeVolume2d5Async(
    groundCloudId: number | null,
    ceilCloudId: number,
    params?: Volume2d5Params,
    groundShown?: EntityTransformArg,
    ceilShown?: EntityTransformArg
  ): Promise<Volume2d5Result>;
  reconstructDelaunayAsync(
    cloudId: number,
    params?: Delaunay2d5Params
  ): Promise<ReconstructionResult>;
  reconstructPoissonAsync(
    cloudId: number,
    params?: ScreenedPoissonParams
  ): Promise<ReconstructionResult>;
  detectRansacPrimitivesAsync(cloudId: number, params?: RansacParams): Promise<RansacResult>;
  extractFacetsAsync(cloudId: number, params?: FacetsParams): Promise<FacetsResult>;
  runVirtualBroomAsync(cloudId: number, params?: VirtualBroomParams): Promise<VirtualBroomResult>;
  labelConnectedSurfacesAsync(
    cloudId: number,
    params?: LabelConnectedSurfacesParams
  ): Promise<LabelConnectedSurfacesResult>;
}

let cachedAddon: NativeAddonModule | null = null;
let cachedPath: string | null = null;

export function resolveNativeAddonPath(): string {
  const candidates: string[] = [];

  // Packaged app: main passes process.resourcesPath to the utilityProcess via env (it is not
  // defined there); fall back to process.resourcesPath when loaded in a full Electron context.
  const resourcesPath = process.env.CNORI_RESOURCES_PATH || (process as { resourcesPath?: string }).resourcesPath;
  if (typeof resourcesPath === 'string' && resourcesPath.length > 0) {
    candidates.push(path.join(resourcesPath, 'native', 'cnori_native.node'));
  }

  const cwd = process.cwd();
  candidates.push(
    path.join(cwd, 'native', 'build', 'Release', 'cnori_native.node'),
    path.join(cwd, 'native', 'build', 'RelWithDebInfo', 'cnori_native.node'),
    path.join(cwd, 'native', 'build', 'Debug', 'cnori_native.node'),
    path.join(__dirname, '..', '..', 'native', 'build', 'Release', 'cnori_native.node')
  );

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }

  throw new Error(
    `Could not find cnori_native.node. Searched:\n${candidates.map((c) => `  - ${c}`).join('\n')}`
  );
}

export function loadNativeAddon(): NativeAddonModule {
  if (cachedAddon) return cachedAddon;

  const addonPath = resolveNativeAddonPath();
  const nodeRequire = createRequire(__filename);
  cachedAddon = nodeRequire(addonPath) as NativeAddonModule;
  cachedPath = addonPath;
  return cachedAddon;
}

export function getLoadedAddonPath(): string | null {
  return cachedPath;
}
