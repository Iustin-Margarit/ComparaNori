import type {
  CloudDisplaySettings,
  ColorDisplayMode,
  ColorRampId,
  GpuCapabilityInfo,
  MeshShadingMode,
  RenderSettings,
} from '@shared/ipc';
import type { ResidentTile, TileGpuAllocator } from '@engine/scene/tileStreamer';
import { MAX_BRUSH_STROKES, outlineViewProjection, type OutlineView } from '@engine/tools/segmentShape';
import type { CadCamera } from '@engine/camera/cadCamera';
import { HQS_RELATIVE_DEPTH_EPSILON, WGSL_HQS_DEPTH } from '@engine/webgpu/hqsDepth';
import { MAX_DEPTH_REACH, nearestDrawnDepth } from '@engine/webgpu/nearestDepth';
import { RangeAllocator, SlabDrawList, TILE_RECORD_WORDS, dispatchDims } from '@engine/webgpu/tileSlabs';
import { meshPasses, triangleEdgeLines } from '@engine/meshLines';

/** H-16: a tile is a range of points inside a shared storage slab. */
export interface WebGpuTileHandle {
  slab: TileSlab;
  /** In 16-byte units (one per point): the tile spans [firstPoint, firstPoint + pointCount). */
  firstPoint: number;
  pointCount: number;
  /** H-22: {minX, minY, minZ, stepX, stepY, stepZ} for dequantization. */
  quant: Float32Array;
}

/** H-22: bytes per point of a streamed (quantized) tile. */
const TILE_POINT_BYTES = 16;

/** One storage slab of tiles with its allocator, per-frame draw list and persistent bind group. */
export interface TileSlab {
  buffer: GPUBuffer;
  alloc: RangeAllocator;
  list: SlabDrawList;
  tileBuf: GPUBuffer;
  wgBuf: GPUBuffer;
  bindGroup: GPUBindGroup;
}

export interface WebGpuMeshHandle {
  vertexBuffer: GPUBuffer;
  indexBuffer: GPUBuffer;
  lineIndexBuffer: GPUBuffer;
  indexCount: number;
  lineIndexCount: number;
  vertexCount: number;
}

export interface MeshDrawBatch<THandle> {
  handle: THandle;
  modelMatrixRowMajor: readonly number[];
  shadingMode: MeshShadingMode;
  wireframe: boolean;
  colorRamp: ColorRampId;
  scalarMin: number;
  scalarMax: number;
  uniformColor: readonly [number, number, number];
  /** H-34: colour of the line pass: the wireframe cyan (default) or each vertex's colour (polylines). */
  lineColor?: 'wire' | 'vertex';
}

export interface MultiCloudDrawBatch<THandle> {
  tiles: readonly ResidentTile<THandle>[];
  modelMatrixRowMajor: readonly number[]; // 16-element row-major transform
  display: CloudDisplaySettings;
  scalarMin: number;
  scalarMax: number;
}

export interface GpuBrushSphere {
  cx: number;
  cy: number;
  cz: number;
  radius: number; // positive = add, negative = erase
}

export interface GpuToolOverlayState {
  clipEnabled: boolean;
  clipInvert: boolean;
  clipInvMatrixRowMajor: readonly number[];
  clipHalfExtents: readonly [number, number, number];
  highlightMode: 'none' | 'polygon' | 'brush';
  polyNdcX: readonly number[];
  polyNdcY: readonly number[];
  /** BL-145: the view the outline was drawn in; its corners are in that view's coordinates. */
  polyView: OutlineView | null;
  brushSpheres: readonly GpuBrushSphere[];
  transparentBg?: boolean;
}

export const DEFAULT_GPU_TOOL_STATE: GpuToolOverlayState = {
  clipEnabled: false,
  clipInvert: false,
  clipInvMatrixRowMajor: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  clipHalfExtents: [1, 1, 1],
  highlightMode: 'none',
  polyNdcX: [],
  polyNdcY: [],
  polyView: null,
  brushSpheres: [],
  transparentBg: false,
};

// H-16: no per-frame caps on clouds or meshes; their uniform storage grows on demand.
const UNIFORM_SLOT_STRIDE = 256; // Required minUniformBufferOffsetAlignment = 256 bytes (mesh slots)
const UNIFORM_STRUCT_BYTES = 256; // FrameUniforms; also the array stride of the per-cloud storage array
const DEFAULT_BG_TOP: readonly [number, number, number] = [0.055, 0.062, 0.078];
const DEFAULT_BG_BOTTOM: readonly [number, number, number] = [0.095, 0.105, 0.125];
/** H-16: target size of one tile slab (clamped to the device's storage binding limit). */
const SLAB_TARGET_BYTES = 64 * 1024 * 1024;
const MESH_UNIFORM_STRUCT_BYTES = 176;
const TOOL_UNIFORM_BYTES = 688 + MAX_BRUSH_STROKES * 16; // 64 + 16 + 16 + 16 + 512 + brushes + 64

const WGSL_COMMON_UNIFORMS = /* wgsl */ `
struct FrameUniforms {
  mvp          : mat4x4<f32>, // 64 B: viewProj * modelMatrix
  model        : mat4x4<f32>, // 64 B: modelMatrix (column-major)
  viewport     : vec4<f32>,   // 16 B: width, height, near, far
  renderParams : vec4<f32>,   // 16 B: pointSize, edlStrength, scalarMin, scalarInvRange
  modeFlags    : vec4<u32>,   // 16 B: colorMode (0=auto,1=rgb,2=scalar,3=elev,4=uniform), colorRamp, edlEnabled, isOrtho
  boundsZ      : vec4<f32>,   // 16 B: pad, pad, hqsRelEpsilon (linear depth, H-17), hideOutsideScalar (0 or 1)
  scalarClip   : vec4<f32>,   // 16 B: clipMin, clipMax, uniformR, uniformG
  uniformCol   : vec4<f32>,   // 16 B: uniformB, transparentBg (0 or 1), pad, pad
  bgTop        : vec4<f32>,   // 16 B: viewport sky gradient top RGB (linear 0..1), pad
  bgBottom     : vec4<f32>,   // 16 B: viewport sky gradient bottom RGB (linear 0..1), pad
};

struct ToolUniforms {
  clipInvMat    : mat4x4<f32>,
  clipHalfFlags : vec4<f32>,          // hx, hy, hz, clipEnabled
  toolCounts    : vec4<u32>,          // clipInvert, highlightMode (0=none,1=poly,2=brush), polyCount, brushCount
  polyMinMax    : vec4<f32>,          // minX, maxX, minY, maxY
  polyPts       : array<vec4<f32>, 32>,
  brushes       : array<vec4<f32>, ${MAX_BRUSH_STROKES}>,
  polyViewProj  : mat4x4<f32>,        // BL-145: the view the outline was drawn in
};

// Exact 20-byte packed layout matching C++ cnori::GpuPoint20
struct GpuPoint20 {
  x      : f32,
  y      : f32,
  z      : f32,
  rgba   : u32,
  scalar : f32,
};

fn evalColorRamp(tIn : f32, ramp : u32) -> vec3<f32> {
  let t = clamp(tIn, 0.0, 1.0);
  if (ramp == 3u) {
    return vec3<f32>(t, t, t);
  }
  if (ramp == 1u) {
    let c0 = vec3<f32>(0.267, 0.005, 0.329);
    let c1 = vec3<f32>(0.229, 0.322, 0.545);
    let c2 = vec3<f32>(0.128, 0.567, 0.551);
    let c3 = vec3<f32>(0.369, 0.789, 0.383);
    let c4 = vec3<f32>(0.993, 0.906, 0.144);
    let s = t * 4.0;
    if (s < 1.0) { return mix(c0, c1, s); }
    if (s < 2.0) { return mix(c1, c2, s - 1.0); }
    if (s < 3.0) { return mix(c2, c3, s - 2.0); }
    return mix(c3, c4, s - 3.0);
  }
  if (ramp == 2u) {
    let r = clamp(0.1357 + t * (4.6154 + t * (-42.6603 + t * (132.131 + t * (-152.942 + t * 59.286)))), 0.0, 1.0);
    let g = clamp(0.0914 + t * (2.2642 + t * (14.0268 + t * (-72.211 + t * (103.829 + t * -47.902)))), 0.0, 1.0);
    let b = clamp(0.1067 + t * (12.6419 + t * (-60.5820 + t * (110.362 + t * (-89.903 + t * 27.348)))), 0.0, 1.0);
    return vec3<f32>(r, g, b);
  }
  let r = clamp(min(4.0 * t - 1.5, -4.0 * t + 4.5), 0.0, 1.0);
  let g = clamp(min(4.0 * t - 0.5, -4.0 * t + 3.5), 0.0, 1.0);
  let b = clamp(min(4.0 * t + 0.5, -4.0 * t + 2.5), 0.0, 1.0);
  return vec3<f32>(r, g, b);
}

fn isPointCulledByScalar(pt : GpuPoint20, u : FrameUniforms) -> bool {
  if (u.boundsZ.w < 0.5) { return false; }
  let val = select(pt.scalar, pt.z, u.modeFlags.x == 3u);
  return val < u.scalarClip.x || val > u.scalarClip.y;
}

fn shadePoint(pt : GpuPoint20, u : FrameUniforms) -> vec3<f32> {
  let mode = u.modeFlags.x;
  let ramp = u.modeFlags.y;
  let hasRgb = ((pt.rgba >> 24u) & 0xFFu) > 0u;

  if (mode == 4u) {
    return vec3<f32>(u.scalarClip.z, u.scalarClip.w, u.uniformCol.x);
  }
  if (mode == 1u || (mode == 0u && hasRgb)) {
    let r = f32(pt.rgba & 0xFFu) * (1.0 / 255.0);
    let g = f32((pt.rgba >> 8u) & 0xFFu) * (1.0 / 255.0);
    let b = f32((pt.rgba >> 16u) & 0xFFu) * (1.0 / 255.0);
    return vec3<f32>(r, g, b);
  }
  let value = select(pt.scalar, pt.z, mode == 3u); // BL-144: Min / Max also colour heights
  return evalColorRamp((value - u.renderParams.z) * u.renderParams.w, ramp);
}
${WGSL_HQS_DEPTH}
`;

const WGSL_CLEAR_SHADER = /* wgsl */ `
${WGSL_COMMON_UNIFORMS}

@group(0) @binding(0) var<uniform> uniforms : FrameUniforms;
@group(0) @binding(1) var<storage, read_write> depthBuf : array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> accumBuf : array<atomic<u32>>;

@compute @workgroup_size(16, 16)
fn clear_main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let w = u32(uniforms.viewport.x);
  let h = u32(uniforms.viewport.y);
  if (gid.x >= w || gid.y >= h) { return; }
  let idx = gid.y * w + gid.x;
  atomicStore(&depthBuf[idx], 0xFFFFFFFFu);
  let base = idx * 4u;
  atomicStore(&accumBuf[base + 0u], 0u);
  atomicStore(&accumBuf[base + 1u], 0u);
  atomicStore(&accumBuf[base + 2u], 0u);
  atomicStore(&accumBuf[base + 3u], 0u);
}
`;

const WGSL_RASTER_SHADER = /* wgsl */ `
${WGSL_COMMON_UNIFORMS}

// H-16: per-cloud uniforms in one storage array; one slab of tiles per dispatch.
@group(0) @binding(0) var<storage, read> clouds : array<FrameUniforms>;
@group(0) @binding(1) var<storage, read_write> depthBuf : array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> accumBuf : array<atomic<u32>>;
@group(0) @binding(3) var<uniform> tools : ToolUniforms;
// H-22: quantized tiles, 16 B/pt. A tile at unit 'first' with n points: words [4*first + 3*i, +3)
// = {x | y lo, y hi | z, rgba} of point i (21 bits per axis), word 4*first + 3*n + i = its scalar.
@group(1) @binding(0) var<storage, read> points : array<u32>;
// 3 vec4 per tile: (firstPoint, count, cloudSlot, firstWorkgroup), (min xyz f32 bits, 0), (step xyz f32 bits, 0)
@group(1) @binding(1) var<storage, read> tileRecs : array<vec4<u32>>;
@group(1) @binding(2) var<storage, read> wgTile : array<u32>;         // [0] = workgroup count, then tile per workgroup

fn slabPoint(
  wid : vec3<u32>,
  nwg : vec3<u32>,
  lidx : u32,
  outPt : ptr<function, GpuPoint20>,
  outSlot : ptr<function, u32>
) -> bool {
  let wg = wid.y * nwg.x + wid.x;
  if (wg >= wgTile[0]) { return false; }
  let t = wgTile[1u + wg] * 3u;
  let rec = tileRecs[t];
  let local = (wg - rec.w) * 256u + lidx;
  if (local >= rec.y) { return false; }
  let qmin = bitcast<vec3<f32>>(tileRecs[t + 1u].xyz);
  let qstep = bitcast<vec3<f32>>(tileRecs[t + 2u].xyz);
  let base = rec.x * 4u;
  let pw = base + local * 3u;
  let w0 = points[pw];
  let w1 = points[pw + 1u];
  let q = vec3<u32>(w0 & 0x1FFFFFu, (w0 >> 21u) | ((w1 & 0x3FFu) << 11u), (w1 >> 10u) & 0x1FFFFFu);
  let p = qmin + vec3<f32>(q) * qstep;
  *outPt = GpuPoint20(p.x, p.y, p.z, points[pw + 2u], bitcast<f32>(points[base + rec.y * 3u + local]));
  *outSlot = rec.z;
  return true;
}

fn isClippedByBox(worldPos : vec3<f32>) -> bool {
  if (tools.clipHalfFlags.w < 0.5) { return false; }
  let localP = (tools.clipInvMat * vec4<f32>(worldPos, 1.0)).xyz;
  let inside = abs(localP.x) <= tools.clipHalfFlags.x &&
               abs(localP.y) <= tools.clipHalfFlags.y &&
               abs(localP.z) <= tools.clipHalfFlags.z;
  if (tools.toolCounts.x != 0u) {
    return inside;
  }
  return !inside;
}

fn getPolyVertex(idx : u32) -> vec2<f32> {
  let pack = tools.polyPts[idx >> 1u];
  if ((idx & 1u) == 0u) {
    return pack.xy;
  }
  return pack.zw;
}

fn isPointHighlighted(worldPos : vec3<f32>) -> bool {
  let hMode = tools.toolCounts.y;
  if (hMode == 0u) { return false; }

  if (hMode == 1u) {
    let n = min(tools.toolCounts.z, 64u);
    if (n < 3u) { return false; }
    // The same test as the cut itself (classify_screen_polygon_soa).
    let clip = tools.polyViewProj * vec4<f32>(worldPos, 1.0);
    if (clip.w <= 0.00001) { return false; }
    let ndc = clip.xyz / clip.w;
    if (ndc.z < 0.0 || ndc.z > 1.0) { return false; }
    let ndcXY = ndc.xy;
    if (ndcXY.x < tools.polyMinMax.x || ndcXY.x > tools.polyMinMax.y ||
        ndcXY.y < tools.polyMinMax.z || ndcXY.y > tools.polyMinMax.w) {
      return false;
    }
    var inside = false;
    var prev = n - 1u;
    for (var i = 0u; i < n; i = i + 1u) {
      let vi = getPolyVertex(i);
      let vj = getPolyVertex(prev);
      if ((vi.y > ndcXY.y) != (vj.y > ndcXY.y)) {
        let xInt = (vj.x - vi.x) * (ndcXY.y - vi.y) / (vj.y - vi.y) + vi.x;
        if (ndcXY.x < xInt) {
          inside = !inside;
        }
      }
      prev = i;
    }
    return inside;
  }

  if (hMode == 2u) {
    let nb = min(tools.toolCounts.w, ${MAX_BRUSH_STROKES}u);
    var selected = false;
    for (var b = 0u; b < nb; b = b + 1u) {
      let sp = tools.brushes[b];
      let rad = abs(sp.w);
      let d = worldPos - sp.xyz;
      if (dot(d, d) <= rad * rad) {
        selected = (sp.w >= 0.0);
      }
    }
    return selected;
  }

  return false;
}

fn projectPoint(
  pt : GpuPoint20,
  u : FrameUniforms,
  outPx : ptr<function, vec2<i32>>,
  outDepth : ptr<function, f32>
) -> bool {
  let clip = u.mvp * vec4<f32>(pt.x, pt.y, pt.z, 1.0);
  if (clip.w <= 0.0001) { return false; }
  let invW = 1.0 / clip.w;
  let ndc = clip.xyz * invW;
  if (ndc.x < -1.0 || ndc.x > 1.0 || ndc.y < -1.0 || ndc.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
    return false;
  }
  let px = i32((ndc.x * 0.5 + 0.5) * u.viewport.x);
  let py = i32((0.5 - ndc.y * 0.5) * u.viewport.y);
  *outPx = vec2<i32>(px, py);
  *outDepth = ndc.z;
  return true;
}

@compute @workgroup_size(256)
fn depth_pass(
  @builtin(workgroup_id) wid : vec3<u32>,
  @builtin(num_workgroups) nwg : vec3<u32>,
  @builtin(local_invocation_index) lidx : u32
) {
  var pt : GpuPoint20;
  var slot : u32;
  if (!slabPoint(wid, nwg, lidx, &pt, &slot)) { return; }
  let u = clouds[slot];
  if (isPointCulledByScalar(pt, u)) { return; }

  let worldPos = (u.model * vec4<f32>(pt.x, pt.y, pt.z, 1.0)).xyz;
  if (isClippedByBox(worldPos)) { return; }

  var pix : vec2<i32>;
  var depth : f32;
  if (!projectPoint(pt, u, &pix, &depth)) { return; }

  let w = i32(u.viewport.x);
  let h = i32(u.viewport.y);
  let depthBits = bitcast<u32>(depth);
  let psize = max(1, i32(u.renderParams.x));

  if (psize <= 1) {
    if (pix.x >= 0 && pix.x < w && pix.y >= 0 && pix.y < h) {
      atomicMin(&depthBuf[u32(pix.y * w + pix.x)], depthBits);
    }
    return;
  }

  let rMin = -(psize / 2);
  let rMax = rMin + psize - 1;
  let rSq = f32(psize * psize) * 0.30;
  for (var dy = rMin; dy <= rMax; dy = dy + 1) {
    let py = pix.y + dy;
    if (py < 0 || py >= h) { continue; }
    for (var dx = rMin; dx <= rMax; dx = dx + 1) {
      if (psize >= 3 && f32(dx * dx + dy * dy) > rSq) { continue; }
      let px = pix.x + dx;
      if (px < 0 || px >= w) { continue; }
      atomicMin(&depthBuf[u32(py * w + px)], depthBits);
    }
  }
}

@compute @workgroup_size(256)
fn color_pass(
  @builtin(workgroup_id) wid : vec3<u32>,
  @builtin(num_workgroups) nwg : vec3<u32>,
  @builtin(local_invocation_index) lidx : u32
) {
  var pt : GpuPoint20;
  var slot : u32;
  if (!slabPoint(wid, nwg, lidx, &pt, &slot)) { return; }
  let u = clouds[slot];
  if (isPointCulledByScalar(pt, u)) { return; }

  let worldPos = (u.model * vec4<f32>(pt.x, pt.y, pt.z, 1.0)).xyz;
  if (isClippedByBox(worldPos)) { return; }

  var pix : vec2<i32>;
  var depth : f32;
  if (!projectPoint(pt, u, &pix, &depth)) { return; }

  let w = i32(u.viewport.x);
  let h = i32(u.viewport.y);
  let depthBits = bitcast<u32>(depth);
  let eps = u.boundsZ.z;
  var col = shadePoint(pt, u);
  if (isPointHighlighted(worldPos)) {
    col = mix(col, vec3<f32>(0.15, 0.95, 1.0), 0.72);
  }
  let rU = u32(clamp(col.x * 255.0, 0.0, 255.0));
  let gU = u32(clamp(col.y * 255.0, 0.0, 255.0));
  let bU = u32(clamp(col.z * 255.0, 0.0, 255.0));
  let psize = max(1, i32(u.renderParams.x));

  if (psize <= 1) {
    if (pix.x >= 0 && pix.x < w && pix.y >= 0 && pix.y < h) {
      let pIdx = u32(pix.y * w + pix.x);
      let minBits = atomicLoad(&depthBuf[pIdx]);
      let minD = bitcast<f32>(minBits);
      if (depthBits == minBits || (eps > 0.0 && hqsInSlab(depth, minD, u))) {
        let base = pIdx * 4u;
        atomicAdd(&accumBuf[base + 0u], rU);
        atomicAdd(&accumBuf[base + 1u], gU);
        atomicAdd(&accumBuf[base + 2u], bU);
        atomicAdd(&accumBuf[base + 3u], 1u);
      }
    }
    return;
  }

  let rMin = -(psize / 2);
  let rMax = rMin + psize - 1;
  let rSq = f32(psize * psize) * 0.30;
  for (var dy = rMin; dy <= rMax; dy = dy + 1) {
    let py = pix.y + dy;
    if (py < 0 || py >= h) { continue; }
    for (var dx = rMin; dx <= rMax; dx = dx + 1) {
      if (psize >= 3 && f32(dx * dx + dy * dy) > rSq) { continue; }
      let px = pix.x + dx;
      if (px < 0 || px >= w) { continue; }
      let pIdx = u32(py * w + px);
      let minBits = atomicLoad(&depthBuf[pIdx]);
      let minD = bitcast<f32>(minBits);
      if (depthBits == minBits || (eps > 0.0 && hqsInSlab(depth, minD, u))) {
        let base = pIdx * 4u;
        atomicAdd(&accumBuf[base + 0u], rU);
        atomicAdd(&accumBuf[base + 1u], gU);
        atomicAdd(&accumBuf[base + 2u], bU);
        atomicAdd(&accumBuf[base + 3u], 1u);
      }
    }
  }
}
`;

const WGSL_RESOLVE_EDL_SHADER = /* wgsl */ `
${WGSL_COMMON_UNIFORMS}

@group(0) @binding(0) var<uniform> uniforms : FrameUniforms;
@group(0) @binding(1) var<storage, read> depthBuf : array<u32>;
@group(0) @binding(2) var<storage, read> accumBuf : array<u32>;

struct VsOut {
  @builtin(position) pos : vec4<f32>,
  @location(0) uv : vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid : u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  let p = positions[vid];
  var out : VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

struct ResolveOut {
  @location(0) color : vec4<f32>,
  @builtin(frag_depth) depth : f32,
};

@fragment
fn fs_resolve_edl(in : VsOut) -> ResolveOut {
  let w = i32(uniforms.viewport.x);
  let h = i32(uniforms.viewport.y);
  let px = clamp(i32(in.pos.x), 0, w - 1);
  let py = clamp(i32(in.pos.y), 0, h - 1);
  let idx = u32(py * w + px);

  let dBits = depthBuf[idx];
  let base = idx * 4u;
  let weight = accumBuf[base + 3u];

  if (dBits == 0xFFFFFFFFu || weight == 0u) {
    if (uniforms.uniformCol.y > 0.5) {
      return ResolveOut(vec4<f32>(0.0, 0.0, 0.0, 0.0), 1.0);
    }
    let bgTop = uniforms.bgTop.xyz;
    let bgBot = uniforms.bgBottom.xyz;
    return ResolveOut(vec4<f32>(mix(bgTop, bgBot, clamp(in.uv.y, 0.0, 1.0)), 1.0), 1.0);
  }

  let invW = 1.0 / (255.0 * f32(weight));
  var rgb = vec3<f32>(
    f32(accumBuf[base + 0u]) * invW,
    f32(accumBuf[base + 1u]) * invW,
    f32(accumBuf[base + 2u]) * invW
  );

  if (uniforms.modeFlags.z != 0u && uniforms.renderParams.y > 0.001) {
    let nearP = uniforms.viewport.z;
    let farP = uniforms.viewport.w;
    let isOrtho = uniforms.modeFlags.w;
    let linC = linearizeDepth(bitcast<f32>(dBits), nearP, farP, isOrtho);
    let logC = log2(max(linC, 0.0001));

    let rad = max(1, i32(uniforms.renderParams.x));
    var offsets = array<vec2<i32>, 8>(
      vec2<i32>(-1,  0), vec2<i32>( 1,  0),
      vec2<i32>( 0, -1), vec2<i32>( 0,  1),
      vec2<i32>(-1, -1), vec2<i32>( 1, -1),
      vec2<i32>(-1,  1), vec2<i32>( 1,  1)
    );

    var response = 0.0;
    var validNeighbors = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
      let nx = clamp(px + offsets[k].x * rad, 0, w - 1);
      let ny = clamp(py + offsets[k].y * rad, 0, h - 1);
      let nbBits = depthBuf[u32(ny * w + nx)];
      if (nbBits != 0xFFFFFFFFu) {
        let linN = linearizeDepth(bitcast<f32>(nbBits), nearP, farP, isOrtho);
        let logN = log2(max(linN, 0.0001));
        response = response + max(0.0, logC - logN);
        validNeighbors = validNeighbors + 1.0;
      }
    }
    if (validNeighbors > 0.0) {
      let edlFactor = exp(-(response / validNeighbors) * uniforms.renderParams.y * 8.0);
      rgb = rgb * clamp(edlFactor, 0.22, 1.0);
    }
  }

  return ResolveOut(vec4<f32>(rgb, 1.0), clamp(bitcast<f32>(dBits), 0.0, 1.0));
}
`;

const WGSL_MESH_SHADER = /* wgsl */ `
${WGSL_COMMON_UNIFORMS}

struct MeshUniforms {
  mvp          : mat4x4<f32>,
  model        : mat4x4<f32>,
  camPosWire   : vec4<f32>, // camX, camY, camZ, line pass (0 = solid, 1 = wireframe cyan, 2 = vertex colour)
  scalarParams : vec4<f32>, // sMin, sInv, shadingMode (0=pbr,1=matcap,2=flat,3=smooth,4=scalar), colorRamp
  baseColor    : vec4<f32>, // r, g, b, opacity
};

@group(0) @binding(0) var<uniform> meshU : MeshUniforms;

struct MeshVsIn {
  @location(0) pos    : vec3<f32>,
  @location(1) norm   : vec3<f32>,
  @location(2) col    : vec3<f32>,
  @location(3) scalar : f32,
};

struct MeshVsOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos      : vec3<f32>,
  @location(1) worldNorm     : vec3<f32>,
  @location(2) vertCol       : vec3<f32>,
  @location(3) scalarVal     : f32,
};

@vertex
fn vs_mesh(in : MeshVsIn) -> MeshVsOut {
  var out : MeshVsOut;
  let wp = (meshU.model * vec4<f32>(in.pos, 1.0)).xyz;
  out.clipPos = meshU.mvp * vec4<f32>(in.pos, 1.0);
  out.worldPos = wp;
  out.worldNorm = normalize((meshU.model * vec4<f32>(in.norm, 0.0)).xyz);
  out.vertCol = in.col;
  out.scalarVal = in.scalar;
  return out;
}

@fragment
fn fs_mesh(in : MeshVsOut) -> @location(0) vec4<f32> {
  if (meshU.camPosWire.w > 1.5) {
    return vec4<f32>(in.vertCol, 1.0);
  }
  if (meshU.camPosWire.w > 0.5) {
    return vec4<f32>(0.18, 0.85, 0.96, 1.0);
  }
  let mode = u32(meshU.scalarParams.z + 0.5);
  let ramp = u32(meshU.scalarParams.w + 0.5);

  var N = normalize(in.worldNorm);
  if (mode == 2u) {
    let dx = dpdx(in.worldPos);
    let dy = dpdy(in.worldPos);
    let fnrm = cross(dx, dy);
    if (dot(fnrm, fnrm) > 1e-12) {
      N = normalize(fnrm);
    }
  }
  let V = normalize(meshU.camPosWire.xyz - in.worldPos);
  if (dot(N, V) < 0.0) {
    N = -N;
  }

  let L1 = normalize(vec3<f32>(0.55, 0.45, 0.72));
  let L2 = normalize(vec3<f32>(-0.65, -0.35, 0.42));
  let ndl1 = max(dot(N, L1), 0.0);
  let ndl2 = max(dot(N, L2), 0.0);
  let H1 = normalize(L1 + V);
  let spec1 = pow(max(dot(N, H1), 0.0), 42.0);
  let fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);

  if (mode == 1u) {
    // Sculptural MatCap shading (warm bronze-ceramic clay + crisp rim)
    let up = vec3<f32>(0.0, 0.0, 1.0);
    let R = normalize(cross(V, up));
    let U = normalize(cross(R, V));
    let nx = dot(N, R);
    let ny = dot(N, U);
    let nz = max(dot(N, V), 0.0);
    let clay = mix(vec3<f32>(0.22, 0.28, 0.36), vec3<f32>(0.78, 0.84, 0.90), nz * 0.85 + ny * 0.25);
    let rim = vec3<f32>(0.35, 0.78, 1.0) * fresnel * 0.45;
    let hi = vec3<f32>(1.0, 0.98, 0.94) * pow(max(0.0, dot(N, normalize(V + U * 0.45 - R * 0.35))), 28.0) * 0.42;
    return vec4<f32>(clamp(clay + rim + hi, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  var albedo = in.vertCol * meshU.baseColor.rgb;
  if (mode == 4u) {
    let t = (in.scalarVal - meshU.scalarParams.x) * meshU.scalarParams.y;
    albedo = evalColorRamp(t, ramp);
  }

  if (mode == 0u) {
    // Studio PBR-inspired lighting
    let hemi = mix(vec3<f32>(0.14, 0.17, 0.22), vec3<f32>(0.34, 0.38, 0.46), N.z * 0.5 + 0.5);
    let lit = albedo * (hemi + vec3<f32>(0.92, 0.90, 0.86) * ndl1 * 0.85 + vec3<f32>(0.45, 0.62, 0.88) * ndl2 * 0.45)
            + vec3<f32>(0.9, 0.94, 1.0) * spec1 * 0.35
            + vec3<f32>(0.25, 0.45, 0.7) * fresnel * 0.18;
    return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  // Flat (2), Smooth (3), or Scalar (4)
  let lit = albedo * (0.28 + 0.62 * ndl1 + 0.22 * ndl2) + vec3<f32>(0.20) * spec1;
  return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

function colorModeToU32(mode: ColorDisplayMode): number {
  switch (mode) {
    case 'auto': return 0;
    case 'rgb': return 1;
    case 'scalar': return 2;
    case 'elevation': return 3;
    case 'uniform': return 4;
  }
}

function colorRampToU32(ramp: ColorRampId): number {
  switch (ramp) {
    case 'bgyr': return 0;
    case 'viridis': return 1;
    case 'turbo': return 2;
    case 'grayscale': return 3;
  }
}

function meshShadingModeToInt(mode: MeshShadingMode): number {
  switch (mode) {
    case 'pbr': return 0;
    case 'matcap': return 1;
    case 'flat': return 2;
    case 'smooth': return 3;
    case 'scalar': return 4;
  }
}

export function rowMajorToColMajor(mRow: readonly number[]): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; ++c) {
    for (let r = 0; r < 4; ++r) {
      out[c * 4 + r] = mRow[r * 4 + c];
    }
  }
  return out;
}

/** Multiplies column-major VP * row-major ModelMatrix -> column-major MVP. */
export function multiplyVpByRowMajorModel(vp: Float32Array, mRow: readonly number[]): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; ++c) {
    const m0 = mRow[0 * 4 + c];
    const m1 = mRow[1 * 4 + c];
    const m2 = mRow[2 * 4 + c];
    const m3 = mRow[3 * 4 + c];
    for (let r = 0; r < 4; ++r) {
      out[c * 4 + r] =
        vp[0 * 4 + r] * m0 +
        vp[1 * 4 + r] * m1 +
        vp[2 * 4 + r] * m2 +
        vp[3 * 4 + r] * m3;
    }
  }
  return out;
}

/**
 * H-20: the device gets the adapter's own buffer limits (the WebGPU defaults are 256 MiB /
 * 128 MiB, far below what large tiles and framebuffers need on real hardware).
 */
export function pickRequiredLimits(adapterLimits: {
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
}): Record<string, number> {
  return {
    maxBufferSize: adapterLimits.maxBufferSize,
    maxStorageBufferBindingSize: adapterLimits.maxStorageBufferBindingSize,
  };
}

export class WebGpuComputePointRasterizer implements TileGpuAllocator<WebGpuTileHandle> {
  readonly info: GpuCapabilityInfo;
  private readonly device: GPUDevice;
  private readonly context: GPUCanvasContext;
  private readonly canvas: HTMLCanvasElement;
  private readonly canvasFormat: GPUTextureFormat;
  /** Frame-level uniforms for the clear and resolve passes. */
  private readonly uniformBuffer: GPUBuffer;
  /** H-16: per-cloud uniforms (storage array, grows with the number of clouds drawn). */
  private cloudBuffer: GPUBuffer;
  private cloudCapacity = 0;
  private meshUniformBuffer: GPUBuffer;
  private meshCapacity = 0;
  private readonly meshBgl: GPUBindGroupLayout;
  /** H-16: tile storage slabs. */
  private readonly slabs: TileSlab[] = [];
  private readonly slabPoints: number;
  private readonly toolUniformBuffer: GPUBuffer;
  private readonly depthReadbackBuf: GPUBuffer;
  private depthReadbackBusy = false;
  lastGpuError: string | null = null;
  private disposed = false;
  /** H-20: set when the device is lost (driver reset, TDR, GPU removed) — not by dispose(). */
  deviceLost: string | null = null;
  onDeviceLost: ((reason: string) => void) | null = null;

  private readonly clearPipeline: GPUComputePipeline;
  private readonly depthPipeline: GPUComputePipeline;
  private readonly colorPipeline: GPUComputePipeline;
  private readonly resolvePipeline: GPURenderPipeline;
  private readonly meshPipeline: GPURenderPipeline;
  private readonly meshWirePipeline: GPURenderPipeline;
  private meshBindGroup: GPUBindGroup;
  private readonly rasterGroup0Layout: GPUBindGroupLayout;
  private readonly tileBindGroupLayout: GPUBindGroupLayout;

  private depthBuf: GPUBuffer | null = null;
  private accumBuf: GPUBuffer | null = null;
  private meshDepthTex: GPUTexture | null = null;
  private clearBindGroup: GPUBindGroup | null = null;
  private rasterBindGroup0: GPUBindGroup | null = null;
  private resolveBindGroup: GPUBindGroup | null = null;
  private fbWidth = 0;
  private fbHeight = 0;

  private readonly uniformScratch = new ArrayBuffer(UNIFORM_SLOT_STRIDE);
  private readonly uniformF32 = new Float32Array(this.uniformScratch);
  private readonly uniformU32 = new Uint32Array(this.uniformScratch);

  private cloudScratch = new ArrayBuffer(UNIFORM_STRUCT_BYTES);
  private cloudF32 = new Float32Array(this.cloudScratch);
  private cloudU32 = new Uint32Array(this.cloudScratch);

  private meshUniformScratch = new ArrayBuffer(2 * UNIFORM_SLOT_STRIDE);
  private meshUniformF32 = new Float32Array(this.meshUniformScratch);

  private readonly toolScratch = new ArrayBuffer(TOOL_UNIFORM_BYTES);
  private readonly toolF32 = new Float32Array(this.toolScratch);
  private readonly toolU32 = new Uint32Array(this.toolScratch);

  private constructor(
    canvas: HTMLCanvasElement,
    device: GPUDevice,
    context: GPUCanvasContext,
    format: GPUTextureFormat,
    info: GpuCapabilityInfo
  ) {
    this.canvas = canvas;
    this.device = device;
    this.context = context;
    this.canvasFormat = format;
    this.info = info;

    this.device.addEventListener('uncapturederror', (ev) => {
      const msg = (ev as GPUUncapturedErrorEvent).error?.message ?? 'Unknown WebGPU error';
      this.lastGpuError = msg;
      console.error('[WebGPU Uncaptured Error]', msg);
    });
    // H-20: a lost device is unusable; the owner re-creates the whole renderer.
    void this.device.lost.then((lost) => {
      if (this.disposed) return;
      this.deviceLost = `${lost.reason}: ${lost.message}`;
      console.error('[WebGPU] device lost', this.deviceLost);
      this.onDeviceLost?.(this.deviceLost);
    });

    this.uniformBuffer = device.createBuffer({
      size: UNIFORM_SLOT_STRIDE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.cloudBuffer = this.createCloudBuffer(8);
    this.meshUniformBuffer = this.createMeshUniformBuffer(8);
    const maxBinding = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize);
    this.slabPoints = Math.floor(Math.min(SLAB_TARGET_BYTES, maxBinding) / TILE_POINT_BYTES);
    this.toolUniformBuffer = device.createBuffer({
      size: TOOL_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.depthReadbackBuf = device.createBuffer({
      size: (2 * MAX_DEPTH_REACH + 1) ** 2 * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    const clearMod = device.createShaderModule({ code: WGSL_CLEAR_SHADER });
    const rasterMod = device.createShaderModule({ code: WGSL_RASTER_SHADER });
    const resolveMod = device.createShaderModule({ code: WGSL_RESOLVE_EDL_SHADER });
    const meshMod = device.createShaderModule({ code: WGSL_MESH_SHADER });

    this.clearPipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: clearMod, entryPoint: 'clear_main' },
    });

    this.rasterGroup0Layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          buffer: { type: 'uniform', minBindingSize: TOOL_UNIFORM_BYTES },
        },
      ],
    });
    this.tileBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      ],
    });
    const rasterPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [this.rasterGroup0Layout, this.tileBindGroupLayout],
    });

    this.depthPipeline = device.createComputePipeline({
      layout: rasterPipelineLayout,
      compute: { module: rasterMod, entryPoint: 'depth_pass' },
    });
    this.colorPipeline = device.createComputePipeline({
      layout: rasterPipelineLayout,
      compute: { module: rasterMod, entryPoint: 'color_pass' },
    });

    this.resolvePipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: resolveMod, entryPoint: 'vs_fullscreen' },
      fragment: {
        module: resolveMod,
        entryPoint: 'fs_resolve_edl',
        targets: [{ format }],
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'always',
      },
    });

    const meshBgl = (this.meshBgl = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: MESH_UNIFORM_STRUCT_BYTES },
        },
      ],
    }));
    const meshPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [meshBgl] });
    const meshVertexLayout: GPUVertexBufferLayout = {
      arrayStride: 40,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x3' },
        { shaderLocation: 3, offset: 36, format: 'float32' },
      ],
    };

    this.meshPipeline = device.createRenderPipeline({
      layout: meshPipeLayout,
      vertex: { module: meshMod, entryPoint: 'vs_mesh', buffers: [meshVertexLayout] },
      fragment: { module: meshMod, entryPoint: 'fs_mesh', targets: [{ format }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    });

    this.meshWirePipeline = device.createRenderPipeline({
      layout: meshPipeLayout,
      vertex: { module: meshMod, entryPoint: 'vs_mesh', buffers: [meshVertexLayout] },
      fragment: { module: meshMod, entryPoint: 'fs_mesh', targets: [{ format }] },
      primitive: { topology: 'line-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: false,
        depthCompare: 'less-equal',
      },
    });

    this.meshBindGroup = this.createMeshBindGroup();
  }

  private createCloudBuffer(capacity: number): GPUBuffer {
    this.cloudCapacity = capacity;
    if (this.cloudScratch.byteLength < capacity * UNIFORM_STRUCT_BYTES) {
      this.cloudScratch = new ArrayBuffer(capacity * UNIFORM_STRUCT_BYTES);
      this.cloudF32 = new Float32Array(this.cloudScratch);
      this.cloudU32 = new Uint32Array(this.cloudScratch);
    }
    return this.device.createBuffer({
      size: capacity * UNIFORM_STRUCT_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  private createMeshUniformBuffer(capacity: number): GPUBuffer {
    this.meshCapacity = capacity;
    if (this.meshUniformScratch.byteLength < capacity * 2 * UNIFORM_SLOT_STRIDE) {
      this.meshUniformScratch = new ArrayBuffer(capacity * 2 * UNIFORM_SLOT_STRIDE);
      this.meshUniformF32 = new Float32Array(this.meshUniformScratch);
    }
    return this.device.createBuffer({
      size: capacity * 2 * UNIFORM_SLOT_STRIDE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  private createMeshBindGroup(): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.meshBgl,
      entries: [{ binding: 0, resource: { buffer: this.meshUniformBuffer, offset: 0, size: MESH_UNIFORM_STRUCT_BYTES } }],
    });
  }

  /** H-16: grows the per-cloud uniform array (no cap on clouds per frame). */
  private ensureCloudCapacity(n: number): void {
    if (n <= this.cloudCapacity) return;
    let cap = this.cloudCapacity;
    while (cap < n) cap *= 2;
    this.cloudBuffer.destroy();
    this.cloudBuffer = this.createCloudBuffer(cap);
    this.rasterBindGroup0 = null; // rebuilt in ensureFramebuffer
    this.fbWidth = 0;
  }

  /** H-16: grows the mesh uniform slots (no cap on meshes per frame). */
  private ensureMeshCapacity(n: number): void {
    if (n <= this.meshCapacity) return;
    let cap = this.meshCapacity;
    while (cap < n) cap *= 2;
    this.meshUniformBuffer.destroy();
    this.meshUniformBuffer = this.createMeshUniformBuffer(cap);
    this.meshBindGroup = this.createMeshBindGroup();
  }

  private createSlab(): TileSlab {
    const tileBuf = this.device.createBuffer({ size: 64 * TILE_RECORD_WORDS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const wgBuf = this.device.createBuffer({ size: 1024, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const buffer = this.device.createBuffer({ size: this.slabPoints * TILE_POINT_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const slab: TileSlab = {
      buffer,
      alloc: new RangeAllocator(this.slabPoints),
      list: new SlabDrawList(),
      tileBuf,
      wgBuf,
      bindGroup: null as unknown as GPUBindGroup,
    };
    slab.bindGroup = this.createSlabBindGroup(slab);
    this.slabs.push(slab);
    return slab;
  }

  private createSlabBindGroup(slab: TileSlab): GPUBindGroup {
    return this.device.createBindGroup({
      layout: this.tileBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: slab.buffer } },
        { binding: 1, resource: { buffer: slab.tileBuf } },
        { binding: 2, resource: { buffer: slab.wgBuf } },
      ],
    });
  }

  /** Uploads a slab's draw list for this frame, growing its tables (and bind group) if needed. */
  private writeSlabList(slab: TileSlab): void {
    const l = slab.list;
    const tileBytes = l.tileCount * TILE_RECORD_WORDS * 4;
    const wgBytes = (1 + l.wgCount) * 4;
    let rebind = false;
    if (tileBytes > slab.tileBuf.size) {
      slab.tileBuf.destroy();
      slab.tileBuf = this.device.createBuffer({ size: Math.max(tileBytes, slab.tileBuf.size * 2), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      rebind = true;
    }
    if (wgBytes > slab.wgBuf.size) {
      slab.wgBuf.destroy();
      slab.wgBuf = this.device.createBuffer({ size: Math.max(wgBytes, slab.wgBuf.size * 2), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      rebind = true;
    }
    if (rebind) slab.bindGroup = this.createSlabBindGroup(slab);
    this.device.queue.writeBuffer(slab.tileBuf, 0, l.tiles.buffer, 0, tileBytes);
    this.device.queue.writeBuffer(slab.wgBuf, 0, l.wg.buffer, 0, wgBytes);
  }

  /** Slabs in use (tests / HUD). */
  get slabCount(): number {
    return this.slabs.length;
  }

  static async create(canvas: HTMLCanvasElement): Promise<WebGpuComputePointRasterizer | null> {
    if (!navigator.gpu) return null;
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) return null;

    const device = await adapter.requestDevice({ requiredLimits: pickRequiredLimits(adapter.limits) });
    const context = canvas.getContext('webgpu');
    if (!context) {
      device.destroy();
      return null;
    }

    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'opaque' });

    const ai = adapter.info;
    const info: GpuCapabilityInfo = {
      backend: 'webgpu',
      vendor: ai.vendor || 'Unknown',
      architecture: ai.architecture || 'Unknown',
      description: ai.description || ai.device || `${ai.vendor || 'unknown'} ${ai.architecture || ''}`.trim(),
      maxBufferSize: device.limits.maxBufferSize,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      supportsSubgroups: adapter.features.has('subgroups' as GPUFeatureName),
      supportsShaderF16: adapter.features.has('shader-f16'),
    };

    return new WebGpuComputePointRasterizer(canvas, device, context, format, info);
  }

  /** H-16: sub-allocates the tile in a slab (a new slab only when none has room). */
  uploadTile(bytes: Uint8Array, pointCount: number, quant: Float32Array): WebGpuTileHandle {
    if (this.deviceLost || this.disposed) throw new Error('WebGPU device is lost or disposed');
    // The tile layout depends on its point count (scalars follow 3 words per point), so a short
    // buffer cannot be truncated: refuse it.
    if (bytes.byteLength < pointCount * TILE_POINT_BYTES || pointCount <= 0) {
      throw new Error(`Tile of ${pointCount} points needs ${pointCount * TILE_POINT_BYTES} bytes, got ${bytes.byteLength}`);
    }
    const n = pointCount;
    if (n > this.slabPoints) throw new Error(`Tile of ${n} points exceeds a slab (${this.slabPoints})`);
    let slab: TileSlab | null = null;
    let first = -1;
    for (const s of this.slabs) {
      first = s.alloc.alloc(n);
      if (first >= 0) {
        slab = s;
        break;
      }
    }
    if (!slab) {
      slab = this.createSlab();
      first = slab.alloc.alloc(n);
    }
    this.device.queue.writeBuffer(slab.buffer, first * TILE_POINT_BYTES, bytes.buffer, bytes.byteOffset, n * TILE_POINT_BYTES);
    return { slab, firstPoint: first, pointCount: n, quant: Float32Array.from(quant) };
  }

  destroyTile(handle: WebGpuTileHandle): void {
    const slab = handle.slab;
    slab.alloc.release(handle.firstPoint, handle.pointCount);
    // Give an empty slab's VRAM back (keep one for the next upload).
    if (slab.alloc.used === 0 && this.slabs.length > 1) {
      const i = this.slabs.indexOf(slab);
      if (i >= 0) {
        this.slabs.splice(i, 1);
        slab.buffer.destroy();
        slab.tileBuf.destroy();
        slab.wgBuf.destroy();
      }
    }
  }

  /** `lineIndices`: the line pass's segments (H-34 polylines); default: every triangle's edges. */
  uploadMesh(vertices: Float32Array, indices: Uint32Array, lineIndices?: Uint32Array): WebGpuMeshHandle {
    const vSize = Math.max(40, (vertices.byteLength + 3) & ~3);
    const vertexBuffer = this.device.createBuffer({
      size: vSize,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    if (vertices.byteLength > 0) {
      this.device.queue.writeBuffer(vertexBuffer, 0, vertices.buffer, vertices.byteOffset, vertices.byteLength);
    }

    const iSize = Math.max(4, (indices.byteLength + 3) & ~3);
    const indexBuffer = this.device.createBuffer({
      size: iSize,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    if (indices.byteLength > 0) {
      this.device.queue.writeBuffer(indexBuffer, 0, indices.buffer, indices.byteOffset, indices.byteLength);
    }

    const lineIdx = lineIndices ?? triangleEdgeLines(indices);
    const lSize = Math.max(4, (lineIdx.byteLength + 3) & ~3);
    const lineIndexBuffer = this.device.createBuffer({
      size: lSize,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    if (lineIdx.byteLength > 0) {
      this.device.queue.writeBuffer(lineIndexBuffer, 0, lineIdx.buffer, lineIdx.byteOffset, lineIdx.byteLength);
    }

    return {
      vertexBuffer,
      indexBuffer,
      lineIndexBuffer,
      indexCount: indices.length,
      lineIndexCount: lineIdx.length,
      vertexCount: Math.floor(vertices.length / 10),
    };
  }

  destroyMesh(handle: WebGpuMeshHandle): void {
    handle.vertexBuffer.destroy();
    handle.indexBuffer.destroy();
    handle.lineIndexBuffer.destroy();
  }

  private ensureFramebuffer(width: number, height: number): void {
    if (
      this.fbWidth === width &&
      this.fbHeight === height &&
      this.depthBuf &&
      this.accumBuf &&
      this.meshDepthTex &&
      this.rasterBindGroup0
    ) {
      return;
    }
    this.depthBuf?.destroy();
    this.accumBuf?.destroy();
    this.meshDepthTex?.destroy();

    const pixelCount = Math.max(1, width * height);
    this.depthBuf = this.device.createBuffer({
      size: pixelCount * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    this.accumBuf = this.device.createBuffer({
      size: pixelCount * 16,
      usage: GPUBufferUsage.STORAGE,
    });
    this.meshDepthTex = this.device.createTexture({
      size: [Math.max(1, width), Math.max(1, height)],
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    this.clearBindGroup = this.device.createBindGroup({
      layout: this.clearPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer, offset: 0, size: UNIFORM_STRUCT_BYTES } },
        { binding: 1, resource: { buffer: this.depthBuf } },
        { binding: 2, resource: { buffer: this.accumBuf } },
      ],
    });
    this.rasterBindGroup0 = this.device.createBindGroup({
      layout: this.rasterGroup0Layout,
      entries: [
        { binding: 0, resource: { buffer: this.cloudBuffer } },
        { binding: 1, resource: { buffer: this.depthBuf } },
        { binding: 2, resource: { buffer: this.accumBuf } },
        { binding: 3, resource: { buffer: this.toolUniformBuffer, offset: 0, size: TOOL_UNIFORM_BYTES } },
      ],
    });
    this.resolveBindGroup = this.device.createBindGroup({
      layout: this.resolvePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer, offset: 0, size: UNIFORM_STRUCT_BYTES } },
        { binding: 1, resource: { buffer: this.depthBuf } },
        { binding: 2, resource: { buffer: this.accumBuf } },
      ],
    });

    this.fbWidth = width;
    this.fbHeight = height;
  }

  private writeToolUniforms(tools: GpuToolOverlayState): void {
    this.toolF32.fill(0);
    const invCol = rowMajorToColMajor(tools.clipInvMatrixRowMajor);
    this.toolF32.set(invCol, 0);
    this.toolF32[16] = tools.clipHalfExtents[0];
    this.toolF32[17] = tools.clipHalfExtents[1];
    this.toolF32[18] = tools.clipHalfExtents[2];
    this.toolF32[19] = tools.clipEnabled ? 1.0 : 0.0;

    const polyCount = Math.min(tools.polyNdcX.length, tools.polyNdcY.length, 64);
    const brushCount = Math.min(tools.brushSpheres.length, MAX_BRUSH_STROKES);
    const hMode =
      tools.highlightMode === 'polygon' && polyCount >= 3 && tools.polyView
        ? 1
        : tools.highlightMode === 'brush' && brushCount > 0
          ? 2
          : 0;

    this.toolU32[20] = tools.clipInvert ? 1 : 0;
    this.toolU32[21] = hMode;
    this.toolU32[22] = polyCount;
    this.toolU32[23] = brushCount;

    if (polyCount >= 3) {
      let minX = tools.polyNdcX[0], maxX = tools.polyNdcX[0];
      let minY = tools.polyNdcY[0], maxY = tools.polyNdcY[0];
      for (let i = 0; i < polyCount; ++i) {
        const vx = tools.polyNdcX[i];
        const vy = tools.polyNdcY[i];
        if (vx < minX) minX = vx;
        if (vx > maxX) maxX = vx;
        if (vy < minY) minY = vy;
        if (vy > maxY) maxY = vy;
        // polyPts starts at float offset 28 (32 vec4s = 128 floats)
        this.toolF32[28 + i * 2 + 0] = vx;
        this.toolF32[28 + i * 2 + 1] = vy;
      }
      this.toolF32[24] = minX;
      this.toolF32[25] = maxX;
      this.toolF32[26] = minY;
      this.toolF32[27] = maxY;
    }

    // brushes starts at float offset 28 + 128 = 156
    for (let b = 0; b < brushCount; ++b) {
      const sp = tools.brushSpheres[b];
      this.toolF32[156 + b * 4 + 0] = sp.cx;
      this.toolF32[156 + b * 4 + 1] = sp.cy;
      this.toolF32[156 + b * 4 + 2] = sp.cz;
      this.toolF32[156 + b * 4 + 3] = sp.radius;
    }

    if (hMode === 1 && tools.polyView) {
      this.toolF32.set(outlineViewProjection(tools.polyView, true), 156 + MAX_BRUSH_STROKES * 4);
    }

    this.device.queue.writeBuffer(this.toolUniformBuffer, 0, this.toolScratch, 0, TOOL_UNIFORM_BYTES);
  }

  private writeSlotUniforms(
    f32: Float32Array,
    u32: Uint32Array,
    fBase: number,
    mvp: Float32Array,
    modelCol: Float32Array,
    width: number,
    height: number,
    near: number,
    far: number,
    settings: RenderSettings,
    isOrtho: boolean,
    transparentBg: boolean,
    batch: MultiCloudDrawBatch<WebGpuTileHandle> | null
  ): void {
    f32.set(mvp, fBase + 0);
    f32.set(modelCol, fBase + 16);
    f32[fBase + 32] = width;
    f32[fBase + 33] = height;
    f32[fBase + 34] = near;
    f32[fBase + 35] = far;
    f32[fBase + 36] = settings.pointSize;
    f32[fBase + 37] = settings.edlStrength;

    const disp = batch?.display;
    const scMin = disp ? disp.scalarDisplayMin : 0;
    const scMax = disp ? disp.scalarDisplayMax : 1;
    const scInv = 1.0 / Math.max(scMax - scMin, 1e-6);
    f32[fBase + 38] = scMin;
    f32[fBase + 39] = scInv;

    u32[fBase + 40] = colorModeToU32(disp ? disp.colorMode : settings.colorMode);
    u32[fBase + 41] = colorRampToU32(disp ? disp.colorRamp : settings.colorRamp);
    u32[fBase + 42] = settings.edlEnabled ? 1 : 0;
    u32[fBase + 43] = isOrtho ? 1 : 0;

    f32[fBase + 44] = 0;
    f32[fBase + 45] = 0;
    f32[fBase + 46] = settings.rasterizerMode === 'webgpu-hqs' ? HQS_RELATIVE_DEPTH_EPSILON : 0.0;
    f32[fBase + 47] = disp?.hideOutsideScalarRange ? 1.0 : 0.0;

    f32[fBase + 48] = scMin;
    f32[fBase + 49] = scMax;
    f32[fBase + 50] = disp ? disp.uniformColor[0] : 0.85;
    f32[fBase + 51] = disp ? disp.uniformColor[1] : 0.9;
    f32[fBase + 52] = disp ? disp.uniformColor[2] : 0.95;
    f32[fBase + 53] = transparentBg ? 1.0 : 0.0;
    f32[fBase + 54] = 0;
    f32[fBase + 55] = 0;
    const bgTop = settings.bgTop ?? DEFAULT_BG_TOP;
    const bgBot = settings.bgBottom ?? DEFAULT_BG_BOTTOM;
    f32[fBase + 56] = bgTop[0];
    f32[fBase + 57] = bgTop[1];
    f32[fBase + 58] = bgTop[2];
    f32[fBase + 59] = 0;
    f32[fBase + 60] = bgBot[0];
    f32[fBase + 61] = bgBot[1];
    f32[fBase + 62] = bgBot[2];
    f32[fBase + 63] = 0;
  }

  private encodeRenderPasses(
    encoder: GPUCommandEncoder,
    targetView: GPUTextureView,
    camera: CadCamera,
    batches: readonly MultiCloudDrawBatch<WebGpuTileHandle>[],
    meshBatches: readonly MeshDrawBatch<WebGpuMeshHandle>[],
    settings: RenderSettings,
    tools: GpuToolOverlayState,
    width: number,
    height: number,
    transparentBg: boolean
  ): void {
    this.writeToolUniforms(tools);

    const vp = camera.getViewProjectionMatrix(width / height, true);
    const { near, far } = camera.getClipPlanes();
    const isOrtho = camera.projection === 'orthographic';
    const identityCol = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

    // Frame uniforms (clear + resolve) and H-16 per-cloud uniforms (storage array, no cap).
    const drawCount = batches.length;
    this.ensureCloudCapacity(Math.max(drawCount, 1));
    this.ensureFramebuffer(width, height);
    this.writeSlotUniforms(this.uniformF32, this.uniformU32, 0, vp, identityCol, width, height, near, far, settings, isOrtho, transparentBg, batches[0] ?? null);
    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformScratch, 0, UNIFORM_STRUCT_BYTES);
    const cloudStride = UNIFORM_STRUCT_BYTES / 4;
    for (let c = 0; c < drawCount; ++c) {
      const batch = batches[c];
      const mvp = multiplyVpByRowMajorModel(vp, batch.modelMatrixRowMajor);
      const modelCol = rowMajorToColMajor(batch.modelMatrixRowMajor);
      this.writeSlotUniforms(this.cloudF32, this.cloudU32, c * cloudStride, mvp, modelCol, width, height, near, far, settings, isOrtho, transparentBg, batch);
    }
    if (drawCount > 0) this.device.queue.writeBuffer(this.cloudBuffer, 0, this.cloudScratch, 0, drawCount * UNIFORM_STRUCT_BYTES);

    // H-16: one draw list per slab: every visible tile of every cloud.
    for (const slab of this.slabs) slab.list.reset();
    for (let c = 0; c < drawCount; ++c) {
      for (const t of batches[c].tiles) t.handle.slab.list.add(t.handle.firstPoint, t.handle.pointCount, c, t.handle.quant);
    }
    const drawSlabs = this.slabs.filter((sl) => sl.list.wgCount > 0);
    for (const slab of drawSlabs) this.writeSlabList(slab);
    const maxWg = this.device.limits.maxComputeWorkgroupsPerDimension;

    // Pass 1: Clear software depth & accumulation buffers
    {
      const pass = encoder.beginComputePass();
      pass.setPipeline(this.clearPipeline);
      pass.setBindGroup(0, this.clearBindGroup!);
      pass.dispatchWorkgroups(Math.ceil(width / 16), Math.ceil(height / 16));
      pass.end();
    }

    // Passes 2 + 3: atomic depth, then colour / HQS accumulation — one dispatch per slab each.
    for (const pipeline of drawSlabs.length > 0 ? [this.depthPipeline, this.colorPipeline] : []) {
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.rasterBindGroup0!);
      for (const slab of drawSlabs) {
        pass.setBindGroup(1, slab.bindGroup);
        const [x, y] = dispatchDims(slab.list.wgCount, maxWg);
        pass.dispatchWorkgroups(x, y);
      }
      pass.end();
    }

    // Write mesh uniform slots (slot 2*m = solid, slot 2*m + 1 = wireframe)
    const meshDrawCount = meshBatches.length;
    this.ensureMeshCapacity(meshDrawCount);
    if (meshDrawCount > 0) {
      const eye = camera.getEyePosition();
      for (let m = 0; m < meshDrawCount; ++m) {
        const mb = meshBatches[m];
        const mvp = multiplyVpByRowMajorModel(vp, mb.modelMatrixRowMajor);
        const modelCol = rowMajorToColMajor(mb.modelMatrixRowMajor);
        const sInv = 1.0 / Math.max(mb.scalarMax - mb.scalarMin, 1e-6);
        const modeNum = meshShadingModeToInt(mb.shadingMode);
        const rampNum = colorRampToU32(mb.colorRamp);

        for (let passIdx = 0; passIdx < 2; ++passIdx) {
          const fBase = ((m * 2 + passIdx) * UNIFORM_SLOT_STRIDE) / 4;
          this.meshUniformF32.set(mvp, fBase + 0);
          this.meshUniformF32.set(modelCol, fBase + 16);
          this.meshUniformF32[fBase + 32] = eye[0];
          this.meshUniformF32[fBase + 33] = eye[1];
          this.meshUniformF32[fBase + 34] = eye[2];
          this.meshUniformF32[fBase + 35] = passIdx === 1 ? (mb.lineColor === 'vertex' ? 2.0 : 1.0) : 0.0;
          this.meshUniformF32[fBase + 36] = mb.scalarMin;
          this.meshUniformF32[fBase + 37] = sInv;
          this.meshUniformF32[fBase + 38] = modeNum;
          this.meshUniformF32[fBase + 39] = rampNum;
          this.meshUniformF32[fBase + 40] = mb.uniformColor[0];
          this.meshUniformF32[fBase + 41] = mb.uniformColor[1];
          this.meshUniformF32[fBase + 42] = mb.uniformColor[2];
          this.meshUniformF32[fBase + 43] = 1.0;
        }
      }
      this.device.queue.writeBuffer(
        this.meshUniformBuffer,
        0,
        this.meshUniformScratch,
        0,
        meshDrawCount * 2 * UNIFORM_SLOT_STRIDE
      );
    }

    // Pass 4: Unified Fullscreen Resolve + EDL (writes hardware depth32float) + Hybrid Triangle Meshes!
    {
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: targetView,
            clearValue: transparentBg ? { r: 0, g: 0, b: 0, a: 0 } : { r: 0.05, g: 0.07, b: 0.1, a: 1.0 },
            loadOp: 'clear',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: this.meshDepthTex!.createView(),
          depthClearValue: 1.0,
          depthLoadOp: 'clear',
          depthStoreOp: 'store',
        },
      });
      pass.setPipeline(this.resolvePipeline);
      pass.setBindGroup(0, this.resolveBindGroup!);
      pass.draw(3);

      // Draw hybrid triangle meshes depth-composited pixel-perfectly against compute-rasterized points!
      if (meshDrawCount > 0) {
        pass.setPipeline(this.meshPipeline);
        for (let m = 0; m < meshDrawCount; ++m) {
          const mb = meshBatches[m];
          if (!meshPasses({ ...mb.handle, wireframe: mb.wireframe, lineColor: mb.lineColor }).solid) continue;
          pass.setBindGroup(0, this.meshBindGroup, [m * 2 * UNIFORM_SLOT_STRIDE]);
          pass.setVertexBuffer(0, mb.handle.vertexBuffer);
          pass.setIndexBuffer(mb.handle.indexBuffer, 'uint32');
          pass.drawIndexed(mb.handle.indexCount);
        }
        let wireBound = false;
        for (let m = 0; m < meshDrawCount; ++m) {
          const mb = meshBatches[m];
          if (!meshPasses({ ...mb.handle, wireframe: mb.wireframe, lineColor: mb.lineColor }).lines) continue;
          if (!wireBound) {
            pass.setPipeline(this.meshWirePipeline);
            wireBound = true;
          }
          pass.setBindGroup(0, this.meshBindGroup, [(m * 2 + 1) * UNIFORM_SLOT_STRIDE]);
          pass.setVertexBuffer(0, mb.handle.vertexBuffer);
          pass.setIndexBuffer(mb.handle.lineIndexBuffer, 'uint32');
          pass.drawIndexed(mb.handle.lineIndexCount);
        }
      }
      pass.end();
    }
  }

  /** Resolves when all submitted GPU work has finished (GPU frame bench). */
  async waitIdle(): Promise<void> {
    await this.device.queue.onSubmittedWorkDone();
  }

  /** Test hook: loses the device the way a driver reset would (H-20 smoke check). */
  simulateDeviceLoss(): void {
    this.device.destroy();
  }

  renderMultiCloud(
    camera: CadCamera,
    batches: readonly MultiCloudDrawBatch<WebGpuTileHandle>[],
    settings: RenderSettings,
    tools: GpuToolOverlayState = DEFAULT_GPU_TOOL_STATE,
    meshBatches: readonly MeshDrawBatch<WebGpuMeshHandle>[] = []
  ): void {
    if (this.deviceLost) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const height = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }

    const encoder = this.device.createCommandEncoder();
    const targetView = this.context.getCurrentTexture().createView();
    this.encodeRenderPasses(encoder, targetView, camera, batches, meshBatches, settings, tools, width, height, false);
    this.device.queue.submit([encoder.finish()]);
  }

  /**
   * NDC depth [0..1] of the point drawn at CSS pixel (cssX, cssY), or null where nothing is drawn.
   * With `reachPx` the drawn pixel nearest to the pointer within that many CSS pixels counts too.
   */
  async sampleDepthNdcAtCssPixel(cssX: number, cssY: number, reachPx = 0): Promise<number | null> {
    if (this.deviceLost || this.disposed || !this.depthBuf || this.fbWidth <= 0 || this.fbHeight <= 0 || this.depthReadbackBusy) {
      return null;
    }
    const dpr = this.fbWidth / Math.max(1, this.canvas.clientWidth);
    const px = Math.max(0, Math.min(this.fbWidth - 1, Math.round(cssX * dpr)));
    const py = Math.max(0, Math.min(this.fbHeight - 1, Math.round(cssY * dpr)));
    const reach = Math.min(MAX_DEPTH_REACH, Math.round(reachPx * dpr));
    const x0 = Math.max(0, px - reach);
    const y0 = Math.max(0, py - reach);
    const cols = Math.min(this.fbWidth - 1, px + reach) - x0 + 1;
    const rows = Math.min(this.fbHeight - 1, py + reach) - y0 + 1;
    if (this.depthBuf.size < this.fbWidth * this.fbHeight * 4) return null;

    this.depthReadbackBusy = true;
    try {
      const encoder = this.device.createCommandEncoder();
      for (let r = 0; r < rows; ++r) {
        encoder.copyBufferToBuffer(this.depthBuf, ((y0 + r) * this.fbWidth + x0) * 4, this.depthReadbackBuf, r * cols * 4, cols * 4);
      }
      this.device.queue.submit([encoder.finish()]);

      const bytes = rows * cols * 4;
      await this.depthReadbackBuf.mapAsync(GPUMapMode.READ, 0, bytes);
      const near = nearestDrawnDepth(new Float32Array(this.depthReadbackBuf.getMappedRange(0, bytes)), cols, px - x0, py - y0);
      this.depthReadbackBuf.unmap();
      return near;
    } catch {
      try { this.depthReadbackBuf.unmap(); } catch { /* ignore */ }
      return null;
    } finally {
      this.depthReadbackBusy = false;
    }
  }

  /**
   * Renders an offscreen high-resolution RGBA8 snapshot (1x/2x/4x) with optional transparent background.
   */
  async renderHighResRgba(
    camera: CadCamera,
    batches: readonly MultiCloudDrawBatch<WebGpuTileHandle>[],
    settings: RenderSettings,
    tools: GpuToolOverlayState,
    width: number,
    height: number,
    transparentBg: boolean,
    meshBatches: readonly MeshDrawBatch<WebGpuMeshHandle>[] = []
  ): Promise<Uint8ClampedArray> {
    if (this.deviceLost || this.disposed) throw new Error(`WebGPU device is lost (${this.deviceLost ?? 'disposed'}); retry after the viewport re-initialises`);
    const tex = this.device.createTexture({
      size: [width, height],
      format: this.canvasFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
    const readBuf = this.device.createBuffer({
      size: bytesPerRow * height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });

    try {
      const scaledSettings: RenderSettings = {
        ...settings,
        pointSize: Math.min(8, Math.max(1, Math.round(settings.pointSize * (height / Math.max(1, this.canvas.clientHeight))))),
      };
      const encoder = this.device.createCommandEncoder();
      this.encodeRenderPasses(
        encoder,
        tex.createView(),
        camera,
        batches,
        meshBatches,
        scaledSettings,
        tools,
        width,
        height,
        transparentBg
      );
      encoder.copyTextureToBuffer(
        { texture: tex },
        { buffer: readBuf, bytesPerRow, rowsPerImage: height },
        [width, height]
      );
      this.device.queue.submit([encoder.finish()]);

      await readBuf.mapAsync(GPUMapMode.READ);
      const src = new Uint8Array(readBuf.getMappedRange());
      const out = new Uint8ClampedArray(width * height * 4);
      const isBgra = this.canvasFormat === 'bgra8unorm';
      for (let y = 0; y < height; ++y) {
        const srcRow = y * bytesPerRow;
        const dstRow = y * width * 4;
        if (isBgra) {
          for (let x = 0; x < width; ++x) {
            const s = srcRow + x * 4;
            const d = dstRow + x * 4;
            out[d + 0] = src[s + 2];
            out[d + 1] = src[s + 1];
            out[d + 2] = src[s + 0];
            out[d + 3] = src[s + 3];
          }
        } else {
          out.set(src.subarray(srcRow, srcRow + width * 4), dstRow);
        }
      }
      readBuf.unmap();
      return out;
    } finally {
      tex.destroy();
      readBuf.destroy();
    }
  }

  dispose(): void {
    this.disposed = true;
    this.depthBuf?.destroy();
    this.accumBuf?.destroy();
    this.meshDepthTex?.destroy();
    this.uniformBuffer.destroy();
    this.cloudBuffer.destroy();
    for (const slab of this.slabs) {
      slab.buffer.destroy();
      slab.tileBuf.destroy();
      slab.wgBuf.destroy();
    }
    this.slabs.length = 0;
    this.meshUniformBuffer.destroy();
    this.toolUniformBuffer.destroy();
    this.depthReadbackBuf.destroy();
    this.device.destroy();
  }
}
