import { MAX_BRUSH_STROKES, outlineViewProjection } from '@engine/tools/segmentShape';
import type {
  ColorDisplayMode,
  ColorRampId,
  GpuCapabilityInfo,
  MeshShadingMode,
  RenderSettings,
} from '@shared/ipc';
import type { TileGpuAllocator } from '@engine/scene/tileStreamer';
import type { CadCamera } from '@engine/camera/cadCamera';
import { meshPasses, triangleEdgeLines } from '@engine/meshLines';
import {
  DEFAULT_GPU_TOOL_STATE,
  multiplyVpByRowMajorModel,
  rowMajorToColMajor,
  type GpuToolOverlayState,
  type MeshDrawBatch,
  type MultiCloudDrawBatch,
} from '@engine/webgpu/computeRasterizer';

export interface WebGl2TileHandle {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  pointCount: number;
  /** H-22: {minX, minY, minZ, stepX, stepY, stepZ} for dequantization. */
  quant: Float32Array;
}

export interface WebGl2MeshHandle {
  vao: WebGLVertexArrayObject;
  vbo: WebGLBuffer;
  ibo: WebGLBuffer;
  lineIbo: WebGLBuffer;
  indexCount: number;
  lineIndexCount: number;
  vertexCount: number;
}

const GLSL_POINT_VS = `#version 300 es
precision highp float;

// H-22: quantized tile point (21 bits per axis in two words), dequantized per tile.
layout(location = 0) in uvec2 a_q;
layout(location = 1) in vec4 a_rgba;
layout(location = 2) in float a_scalar;

uniform vec3 u_qmin;
uniform vec3 u_qstep;
uniform mat4 u_mvp;
uniform mat4 u_model;
uniform float u_pointSize;
uniform int u_colorMode;
uniform int u_colorRamp;
uniform float u_scalarMin;
uniform float u_scalarInv;
uniform int u_hideOutside;
uniform float u_clipMin;
uniform float u_clipMax;
uniform vec3 u_uniformColor;

// Phase 4: Real-time Clipping Box & Selection Preview
uniform int u_clipBoxEnabled;
uniform int u_clipBoxInvert;
uniform mat4 u_clipInvMat;
uniform vec3 u_clipHalf;
uniform int u_highlightMode; // 0=none, 1=poly, 2=brush
uniform int u_polyCount;
uniform vec2 u_polyPts[64];
uniform mat4 u_polyVp; // BL-145: the view the outline was drawn in
uniform int u_brushCount;
// A buffer of its own: plain uniforms are sent again for every tile that is drawn.
layout(std140) uniform Brushes { vec4 u_brushes[${MAX_BRUSH_STROKES}]; };

out vec3 v_color;

vec3 evalRamp(float tIn, int ramp) {
  float t = clamp(tIn, 0.0, 1.0);
  if (ramp == 3) return vec3(t);
  if (ramp == 1) {
    vec3 c0 = vec3(0.267, 0.005, 0.329);
    vec3 c1 = vec3(0.229, 0.322, 0.545);
    vec3 c2 = vec3(0.128, 0.567, 0.551);
    vec3 c3 = vec3(0.369, 0.789, 0.383);
    vec3 c4 = vec3(0.993, 0.906, 0.144);
    float s = t * 4.0;
    if (s < 1.0) return mix(c0, c1, s);
    if (s < 2.0) return mix(c1, c2, s - 1.0);
    if (s < 3.0) return mix(c2, c3, s - 2.0);
    return mix(c3, c4, s - 3.0);
  }
  if (ramp == 2) {
    float r = clamp(0.1357 + t * (4.6154 + t * (-42.6603 + t * (132.131 + t * (-152.942 + t * 59.286)))), 0.0, 1.0);
    float g = clamp(0.0914 + t * (2.2642 + t * (14.0268 + t * (-72.211 + t * (103.829 + t * -47.902)))), 0.0, 1.0);
    float b = clamp(0.1067 + t * (12.6419 + t * (-60.5820 + t * (110.362 + t * (-89.903 + t * 27.348)))), 0.0, 1.0);
    return vec3(r, g, b);
  }
  float r = clamp(min(4.0 * t - 1.5, -4.0 * t + 4.5), 0.0, 1.0);
  float g = clamp(min(4.0 * t - 0.5, -4.0 * t + 3.5), 0.0, 1.0);
  float b = clamp(min(4.0 * t + 0.5, -4.0 * t + 2.5), 0.0, 1.0);
  return vec3(r, g, b);
}

void main() {
  uvec3 q = uvec3(a_q.x & 0x1FFFFFu, (a_q.x >> 21u) | ((a_q.y & 0x3FFu) << 11u), (a_q.y >> 10u) & 0x1FFFFFu);
  vec3 a_pos = u_qmin + vec3(q) * u_qstep;
  if (u_hideOutside != 0) {
    float val = (u_colorMode == 3) ? a_pos.z : a_scalar;
    if (val < u_clipMin || val > u_clipMax) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      v_color = vec3(0.0);
      return;
    }
  }

  vec3 worldPos = (u_model * vec4(a_pos, 1.0)).xyz;
  if (u_clipBoxEnabled != 0) {
    vec3 lp = (u_clipInvMat * vec4(worldPos, 1.0)).xyz;
    bool inside = abs(lp.x) <= u_clipHalf.x && abs(lp.y) <= u_clipHalf.y && abs(lp.z) <= u_clipHalf.z;
    bool cull = (u_clipBoxInvert != 0) ? inside : !inside;
    if (cull) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      gl_PointSize = 0.0;
      v_color = vec3(0.0);
      return;
    }
  }

  vec4 clip = u_mvp * vec4(a_pos, 1.0);
  gl_Position = clip;
  gl_PointSize = u_pointSize;
  bool hasRgb = a_rgba.a > 0.5;
  vec3 col;
  if (u_colorMode == 4) {
    col = u_uniformColor;
  } else if (u_colorMode == 1 || (u_colorMode == 0 && hasRgb)) {
    col = a_rgba.rgb;
  } else {
    float val = (u_colorMode == 3) ? a_pos.z : a_scalar; // BL-144: Min / Max also colour heights
    col = evalRamp((val - u_scalarMin) * u_scalarInv, u_colorRamp);
  }

  if (u_highlightMode == 1 && u_polyCount >= 3) {
    vec4 pc = u_polyVp * vec4(worldPos, 1.0);
    vec3 ndc = pc.xyz / max(pc.w, 0.00001);
    bool inside = false;
    int prev = u_polyCount - 1;
    for (int i = 0; i < 64; ++i) {
      if (i >= u_polyCount) break;
      vec2 vi = u_polyPts[i];
      vec2 vj = u_polyPts[prev];
      if ((vi.y > ndc.y) != (vj.y > ndc.y)) {
        float xInt = (vj.x - vi.x) * (ndc.y - vi.y) / (vj.y - vi.y) + vi.x;
        if (ndc.x < xInt) inside = !inside;
      }
      prev = i;
    }
    // The same limits as the cut itself (classify_screen_polygon_soa).
    if (inside && pc.w > 0.00001 && abs(ndc.z) <= 1.0) col = mix(col, vec3(0.15, 0.95, 1.0), 0.72);
  } else if (u_highlightMode == 2 && u_brushCount > 0) {
    bool sel = false;
    for (int b = 0; b < ${MAX_BRUSH_STROKES}; ++b) {
      if (b >= u_brushCount) break;
      vec4 sp = u_brushes[b];
      vec3 d = worldPos - sp.xyz;
      float r = abs(sp.w);
      if (dot(d, d) <= r * r) sel = (sp.w >= 0.0);
    }
    if (sel) col = mix(col, vec3(0.15, 0.95, 1.0), 0.72);
  }

  v_color = col;
}
`;

const GLSL_POINT_FS = `#version 300 es
precision highp float;
in vec3 v_color;
out vec4 outColor;
void main() {
  outColor = vec4(v_color, 1.0);
}
`;

const GLSL_EDL_VS = `#version 300 es
precision highp float;
out vec2 v_uv;
void main() {
  vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  vec2 p = pos[gl_VertexID];
  gl_Position = vec4(p, 0.0, 1.0);
  v_uv = p * 0.5 + 0.5;
}
`;

const GLSL_EDL_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
uniform sampler2D u_colorTex;
uniform sampler2D u_depthTex;
uniform vec2 u_texelSize;
uniform float u_near;
uniform float u_far;
uniform float u_edlStrength;
uniform int u_edlEnabled;
uniform int u_isOrtho;
uniform float u_radius;
uniform int u_transparentBg;
uniform vec3 u_bgTop;
uniform vec3 u_bgBot;
out vec4 outColor;

float linearDepth(float d) {
  if (u_isOrtho != 0) {
    return u_near + d * (u_far - u_near);
  }
  float z = d * 2.0 - 1.0;
  return (2.0 * u_near * u_far) / max(u_far + u_near - z * (u_far - u_near), 0.0001);
}

void main() {
  float d = texture(u_depthTex, v_uv).r;
  if (d >= 0.99999) {
    if (u_transparentBg != 0) {
      outColor = vec4(0.0, 0.0, 0.0, 0.0);
      return;
    }
    outColor = vec4(mix(u_bgBot, u_bgTop, clamp(v_uv.y, 0.0, 1.0)), 1.0);
    return;
  }

  vec3 rgb = texture(u_colorTex, v_uv).rgb;
  if (u_edlEnabled != 0 && u_edlStrength > 0.001) {
    float logC = log2(max(linearDepth(d), 0.0001));
    vec2 offs[8] = vec2[8](
      vec2(-1.0,  0.0), vec2(1.0,  0.0),
      vec2( 0.0, -1.0), vec2(0.0,  1.0),
      vec2(-1.0, -1.0), vec2(1.0, -1.0),
      vec2(-1.0,  1.0), vec2(1.0,  1.0)
    );
    float resp = 0.0;
    float cnt = 0.0;
    for (int i = 0; i < 8; ++i) {
      float nd = texture(u_depthTex, v_uv + offs[i] * u_texelSize * u_radius).r;
      if (nd < 0.99999) {
        float logN = log2(max(linearDepth(nd), 0.0001));
        resp += max(0.0, logC - logN);
        cnt += 1.0;
      }
    }
    if (cnt > 0.0) {
      float shade = exp(-(resp / cnt) * u_edlStrength * 8.0);
      rgb *= clamp(shade, 0.22, 1.0);
    }
  }
  outColor = vec4(rgb, 1.0);
}
`;

const GLSL_MESH_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
layout(location = 2) in vec3 a_col;
layout(location = 3) in float a_scalar;

uniform mat4 u_mvp;
uniform mat4 u_model;

out vec3 v_worldPos;
out vec3 v_worldNorm;
out vec3 v_col;
out float v_scalar;

void main() {
  v_worldPos = (u_model * vec4(a_pos, 1.0)).xyz;
  v_worldNorm = normalize((u_model * vec4(a_norm, 0.0)).xyz);
  v_col = a_col;
  v_scalar = a_scalar;
  gl_Position = u_mvp * vec4(a_pos, 1.0);
}
`;

const GLSL_MESH_FS = `#version 300 es
precision highp float;
in vec3 v_worldPos;
in vec3 v_worldNorm;
in vec3 v_col;
in float v_scalar;

uniform vec3 u_camPos;
uniform int u_isWireframe;
uniform int u_shadingMode;
uniform int u_colorRamp;
uniform float u_scalarMin;
uniform float u_scalarInv;
uniform vec3 u_uniformColor;
out vec4 outColor;

vec3 evalRamp(float tIn, int ramp) {
  float t = clamp(tIn, 0.0, 1.0);
  if (ramp == 3) return vec3(t);
  if (ramp == 1) {
    vec3 c0 = vec3(0.267, 0.005, 0.329);
    vec3 c1 = vec3(0.229, 0.322, 0.545);
    vec3 c2 = vec3(0.128, 0.567, 0.551);
    vec3 c3 = vec3(0.369, 0.789, 0.383);
    vec3 c4 = vec3(0.993, 0.906, 0.144);
    float s = t * 4.0;
    if (s < 1.0) return mix(c0, c1, s);
    if (s < 2.0) return mix(c1, c2, s - 1.0);
    if (s < 3.0) return mix(c2, c3, s - 2.0);
    return mix(c3, c4, s - 3.0);
  }
  if (ramp == 2) {
    vec3 c0 = vec3(0.189, 0.071, 0.232);
    vec3 c1 = vec3(0.157, 0.733, 0.925);
    vec3 c2 = vec3(0.635, 0.988, 0.235);
    vec3 c3 = vec3(0.984, 0.502, 0.133);
    vec3 c4 = vec3(0.478, 0.016, 0.012);
    float s = t * 4.0;
    if (s < 1.0) return mix(c0, c1, s);
    if (s < 2.0) return mix(c1, c2, s - 1.0);
    if (s < 3.0) return mix(c2, c3, s - 2.0);
    return mix(c3, c4, s - 3.0);
  }
  float s = t * 4.0;
  if (s < 1.0) return mix(vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 1.0), s);
  if (s < 2.0) return mix(vec3(0.0, 1.0, 1.0), vec3(0.0, 1.0, 0.0), s - 1.0);
  if (s < 3.0) return mix(vec3(0.0, 1.0, 0.0), vec3(1.0, 1.0, 0.0), s - 2.0);
  return mix(vec3(1.0, 1.0, 0.0), vec3(1.0, 0.0, 0.0), s - 3.0);
}

void main() {
  if (u_isWireframe == 2) {
    outColor = vec4(v_col, 1.0);  // H-34 polylines: each vertex's colour
    return;
  }
  if (u_isWireframe != 0) {
    outColor = vec4(0.18, 0.85, 0.96, 1.0);
    return;
  }
  vec3 N = normalize(v_worldNorm);
  if (u_shadingMode == 2) {
    vec3 fn = cross(dFdx(v_worldPos), dFdy(v_worldPos));
    if (dot(fn, fn) > 1e-12) N = normalize(fn);
  }
  vec3 V = normalize(u_camPos - v_worldPos);
  if (dot(N, V) < 0.0) N = -N;

  vec3 L1 = normalize(vec3(0.55, 0.45, 0.72));
  vec3 L2 = normalize(vec3(-0.65, -0.35, 0.42));
  float ndl1 = max(dot(N, L1), 0.0);
  float ndl2 = max(dot(N, L2), 0.0);
  float spec1 = pow(max(dot(N, normalize(L1 + V)), 0.0), 42.0);
  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);

  if (u_shadingMode == 1) {
    float nz = max(dot(N, V), 0.0);
    vec3 clay = mix(vec3(0.22, 0.28, 0.36), vec3(0.78, 0.84, 0.90), nz * 0.88);
    outColor = vec4(clamp(clay + vec3(0.35, 0.78, 1.0) * fresnel * 0.45 + vec3(0.38) * spec1, 0.0, 1.0), 1.0);
    return;
  }

  vec3 albedo = (u_shadingMode == 4)
    ? evalRamp((v_scalar - u_scalarMin) * u_scalarInv, u_colorRamp)
    : v_col * u_uniformColor;
  vec3 lit = albedo * (0.28 + 0.65 * ndl1 + 0.25 * ndl2) + vec3(0.28) * spec1 + vec3(0.20, 0.40, 0.65) * fresnel * 0.18;
  outColor = vec4(clamp(lit, 0.0, 1.0), 1.0);
}
`;

function modeToInt(m: ColorDisplayMode): number {
  return m === 'auto' ? 0 : m === 'rgb' ? 1 : m === 'scalar' ? 2 : m === 'elevation' ? 3 : 4;
}
function rampToInt(r: ColorRampId): number {
  return r === 'bgyr' ? 0 : r === 'viridis' ? 1 : r === 'turbo' ? 2 : 3;
}
function meshModeToInt(m: MeshShadingMode): number {
  return m === 'pbr' ? 0 : m === 'matcap' ? 1 : m === 'flat' ? 2 : m === 'smooth' ? 3 : 4;
}

export class WebGl2PointRenderer implements TileGpuAllocator<WebGl2TileHandle> {
  readonly info: GpuCapabilityInfo;
  private readonly canvas: HTMLCanvasElement;
  private readonly gl: WebGL2RenderingContext;
  private readonly pointProg: WebGLProgram;
  private readonly meshProg: WebGLProgram;
  private readonly edlProg: WebGLProgram;
  private readonly emptyVao: WebGLVertexArrayObject;

  private fbo: WebGLFramebuffer | null = null;
  private colorTex: WebGLTexture | null = null;
  private depthTex: WebGLTexture | null = null;
  private fbW = 0;
  private fbH = 0;

  /** The dabs of the 3D brush (uniform block `Brushes`, binding 0). */
  private readonly brushUbo: WebGLBuffer;

  private constructor(canvas: HTMLCanvasElement, gl: WebGL2RenderingContext) {
    this.canvas = canvas;
    this.gl = gl;
    this.pointProg = this.linkProgram(GLSL_POINT_VS, GLSL_POINT_FS);
    this.meshProg = this.linkProgram(GLSL_MESH_VS, GLSL_MESH_FS);
    this.edlProg = this.linkProgram(GLSL_EDL_VS, GLSL_EDL_FS);
    this.emptyVao = gl.createVertexArray()!;
    this.brushUbo = gl.createBuffer()!;
    gl.bindBufferBase(gl.UNIFORM_BUFFER, 0, this.brushUbo);
    gl.bufferData(gl.UNIFORM_BUFFER, MAX_BRUSH_STROKES * 16, gl.DYNAMIC_DRAW);
    gl.uniformBlockBinding(this.pointProg, gl.getUniformBlockIndex(this.pointProg, 'Brushes'), 0);

    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    const vendor = dbg ? String(gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL)) : 'WebGL2';
    const desc = dbg
      ? String(gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL))
      : 'WebGL 2 Compatibility Renderer';

    this.info = {
      backend: 'webgl2',
      vendor,
      architecture: 'WebGL 2.0 + FBO EDL',
      description: desc,
      maxBufferSize: 256 * 1024 * 1024,
      maxStorageBufferBindingSize: 0,
      supportsSubgroups: false,
      supportsShaderF16: false,
    };
  }

  static create(canvas: HTMLCanvasElement): WebGl2PointRenderer | null {
    const gl = canvas.getContext('webgl2', {
      antialias: false,
      alpha: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance',
    });
    if (!gl) return null;
    return new WebGl2PointRenderer(canvas, gl);
  }

  private linkProgram(vsSrc: string, fsSrc: string): WebGLProgram {
    const gl = this.gl;
    const compile = (type: number, src: string): WebGLShader => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
        const log = gl.getShaderInfoLog(s) || 'shader error';
        gl.deleteShader(s);
        throw new Error(`WebGL2 compile failed: ${log}`);
      }
      return s;
    };
    const vs = compile(gl.VERTEX_SHADER, vsSrc);
    const fs = compile(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram()!;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return prog;
  }

  private ensureFbo(width: number, height: number): void {
    if (this.fbW === width && this.fbH === height && this.fbo) return;
    const gl = this.gl;
    if (this.fbo) gl.deleteFramebuffer(this.fbo);
    if (this.colorTex) gl.deleteTexture(this.colorTex);
    if (this.depthTex) gl.deleteTexture(this.depthTex);

    this.colorTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.depthTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.DEPTH_COMPONENT24,
      width,
      height,
      0,
      gl.DEPTH_COMPONENT,
      gl.UNSIGNED_INT,
      null
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    this.fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.colorTex, 0);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this.depthTex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);

    this.fbW = width;
    this.fbH = height;
  }

  /** H-22: a quantized tile (TileBatchResult layout): 12-byte {q, q, rgba} records, then the scalars. */
  uploadTile(bytes: Uint8Array, pointCount: number, quant: Float32Array): WebGl2TileHandle {
    if (bytes.byteLength < pointCount * 16 || pointCount <= 0) {
      throw new Error(`Tile of ${pointCount} points needs ${pointCount * 16} bytes, got ${bytes.byteLength}`);
    }
    const gl = this.gl;
    const vao = gl.createVertexArray()!;
    const vbo = gl.createBuffer()!;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, bytes.subarray(0, pointCount * 16), gl.STATIC_DRAW);

    gl.enableVertexAttribArray(0);
    gl.vertexAttribIPointer(0, 2, gl.UNSIGNED_INT, 12, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.UNSIGNED_BYTE, true, 12, 8);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, 4, pointCount * 12);

    gl.bindVertexArray(null);
    return { vao, vbo, pointCount, quant: Float32Array.from(quant) };
  }

  destroyTile(handle: WebGl2TileHandle): void {
    this.gl.deleteBuffer(handle.vbo);
    this.gl.deleteVertexArray(handle.vao);
  }

  /** `lineIndices`: the line pass's segments (H-34 polylines); default: every triangle's edges. */
  uploadMesh(vertices: Float32Array, indices: Uint32Array, lineIndices?: Uint32Array): WebGl2MeshHandle {
    const gl = this.gl;
    const vao = gl.createVertexArray()!;
    const vbo = gl.createBuffer()!;
    const ibo = gl.createBuffer()!;
    const lineIbo = gl.createBuffer()!;

    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);

    const stride = 40;
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, stride, 24);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 1, gl.FLOAT, false, stride, 36);

    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);

    const lineIdx = lineIndices ?? triangleEdgeLines(indices);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, lineIbo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, lineIdx, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null);

    return {
      vao,
      vbo,
      ibo,
      lineIbo,
      indexCount: indices.length,
      lineIndexCount: lineIdx.length,
      vertexCount: Math.floor(vertices.length / 10),
    };
  }

  destroyMesh(handle: WebGl2MeshHandle): void {
    const gl = this.gl;
    gl.deleteBuffer(handle.vbo);
    gl.deleteBuffer(handle.ibo);
    gl.deleteBuffer(handle.lineIbo);
    gl.deleteVertexArray(handle.vao);
  }

  private renderToTarget(
    targetFbo: WebGLFramebuffer | null,
    camera: CadCamera,
    batches: readonly MultiCloudDrawBatch<WebGl2TileHandle>[],
    meshBatches: readonly MeshDrawBatch<WebGl2MeshHandle>[],
    settings: RenderSettings,
    tools: GpuToolOverlayState,
    width: number,
    height: number,
    transparentBg: boolean
  ): void {
    const gl = this.gl;
    this.ensureFbo(width, height);

    const vp = camera.getViewProjectionMatrix(width / height, false);
    const { near, far } = camera.getClipPlanes();

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fbo);
    gl.viewport(0, 0, width, height);
    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LESS);
    gl.clearColor(0, 0, 0, 1);
    gl.clearDepth(1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    if (batches.length > 0) {
      gl.useProgram(this.pointProg);
      gl.uniform1f(gl.getUniformLocation(this.pointProg, 'u_pointSize'), settings.pointSize);

      gl.uniform1i(gl.getUniformLocation(this.pointProg, 'u_clipBoxEnabled'), tools.clipEnabled ? 1 : 0);
      gl.uniform1i(gl.getUniformLocation(this.pointProg, 'u_clipBoxInvert'), tools.clipInvert ? 1 : 0);
      gl.uniformMatrix4fv(
        gl.getUniformLocation(this.pointProg, 'u_clipInvMat'),
        false,
        rowMajorToColMajor(tools.clipInvMatrixRowMajor)
      );
      gl.uniform3f(
        gl.getUniformLocation(this.pointProg, 'u_clipHalf'),
        tools.clipHalfExtents[0],
        tools.clipHalfExtents[1],
        tools.clipHalfExtents[2]
      );

      const polyCount = Math.min(tools.polyNdcX.length, tools.polyNdcY.length, 64);
      const brushCount = Math.min(tools.brushSpheres.length, MAX_BRUSH_STROKES);
      const hMode =
        tools.highlightMode === 'polygon' && polyCount >= 3 && tools.polyView
          ? 1
          : tools.highlightMode === 'brush' && brushCount > 0
            ? 2
            : 0;
      gl.uniform1i(gl.getUniformLocation(this.pointProg, 'u_highlightMode'), hMode);
      gl.uniform1i(gl.getUniformLocation(this.pointProg, 'u_polyCount'), polyCount);
      if (polyCount > 0) {
        const flat = new Float32Array(polyCount * 2);
        for (let i = 0; i < polyCount; ++i) {
          flat[i * 2 + 0] = tools.polyNdcX[i];
          flat[i * 2 + 1] = tools.polyNdcY[i];
        }
        gl.uniform2fv(gl.getUniformLocation(this.pointProg, 'u_polyPts'), flat);
      }
      if (hMode === 1 && tools.polyView) {
        gl.uniformMatrix4fv(gl.getUniformLocation(this.pointProg, 'u_polyVp'), false, outlineViewProjection(tools.polyView, false));
      }
      gl.uniform1i(gl.getUniformLocation(this.pointProg, 'u_brushCount'), brushCount);
      if (brushCount > 0) {
        const flat = new Float32Array(brushCount * 4);
        for (let b = 0; b < brushCount; ++b) {
          const sp = tools.brushSpheres[b];
          flat[b * 4 + 0] = sp.cx;
          flat[b * 4 + 1] = sp.cy;
          flat[b * 4 + 2] = sp.cz;
          flat[b * 4 + 3] = sp.radius;
        }
        gl.bindBuffer(gl.UNIFORM_BUFFER, this.brushUbo);
        gl.bufferSubData(gl.UNIFORM_BUFFER, 0, flat);
      }

      for (const batch of batches) {
        if (batch.tiles.length === 0) continue;
        const mvp = multiplyVpByRowMajorModel(vp, batch.modelMatrixRowMajor);
        const modelCol = rowMajorToColMajor(batch.modelMatrixRowMajor);
        const disp = batch.display;
        const scMin = disp.scalarDisplayMin;
        const scMax = disp.scalarDisplayMax;

        gl.uniformMatrix4fv(gl.getUniformLocation(this.pointProg, 'u_mvp'), false, mvp);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.pointProg, 'u_model'), false, modelCol);
        gl.uniform1i(gl.getUniformLocation(this.pointProg, 'u_colorMode'), modeToInt(disp.colorMode));
        gl.uniform1i(gl.getUniformLocation(this.pointProg, 'u_colorRamp'), rampToInt(disp.colorRamp));
        gl.uniform1f(gl.getUniformLocation(this.pointProg, 'u_scalarMin'), scMin);
        gl.uniform1f(gl.getUniformLocation(this.pointProg, 'u_scalarInv'), 1.0 / Math.max(scMax - scMin, 1e-6));
        gl.uniform1i(gl.getUniformLocation(this.pointProg, 'u_hideOutside'), disp.hideOutsideScalarRange ? 1 : 0);
        gl.uniform1f(gl.getUniformLocation(this.pointProg, 'u_clipMin'), scMin);
        gl.uniform1f(gl.getUniformLocation(this.pointProg, 'u_clipMax'), scMax);
        gl.uniform3f(
          gl.getUniformLocation(this.pointProg, 'u_uniformColor'),
          disp.uniformColor[0],
          disp.uniformColor[1],
          disp.uniformColor[2]
        );

        const qMinLoc = gl.getUniformLocation(this.pointProg, 'u_qmin');
        const qStepLoc = gl.getUniformLocation(this.pointProg, 'u_qstep');
        for (let i = 0; i < batch.tiles.length; ++i) {
          const t = batch.tiles[i];
          const qt = t.handle.quant;
          gl.uniform3f(qMinLoc, qt[0], qt[1], qt[2]);
          gl.uniform3f(qStepLoc, qt[3], qt[4], qt[5]);
          gl.bindVertexArray(t.handle.vao);
          gl.drawArrays(gl.POINTS, 0, t.pointCount);
        }
      }
      gl.bindVertexArray(null);
    }

    if (meshBatches.length > 0) {
      const eye = camera.getEyePosition();
      gl.useProgram(this.meshProg);
      gl.uniform3f(gl.getUniformLocation(this.meshProg, 'u_camPos'), eye[0], eye[1], eye[2]);
      for (const mb of meshBatches) {
        const passes = meshPasses({ ...mb.handle, wireframe: mb.wireframe, lineColor: mb.lineColor });
        if (!passes.solid && !passes.lines) continue;
        const mvp = multiplyVpByRowMajorModel(vp, mb.modelMatrixRowMajor);
        const modelCol = rowMajorToColMajor(mb.modelMatrixRowMajor);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.meshProg, 'u_mvp'), false, mvp);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.meshProg, 'u_model'), false, modelCol);
        gl.uniform1i(gl.getUniformLocation(this.meshProg, 'u_shadingMode'), meshModeToInt(mb.shadingMode));
        gl.uniform1i(gl.getUniformLocation(this.meshProg, 'u_colorRamp'), rampToInt(mb.colorRamp));
        gl.uniform1f(gl.getUniformLocation(this.meshProg, 'u_scalarMin'), mb.scalarMin);
        gl.uniform1f(gl.getUniformLocation(this.meshProg, 'u_scalarInv'), 1.0 / Math.max(mb.scalarMax - mb.scalarMin, 1e-6));
        gl.uniform3f(gl.getUniformLocation(this.meshProg, 'u_uniformColor'), mb.uniformColor[0], mb.uniformColor[1], mb.uniformColor[2]);

        gl.bindVertexArray(mb.handle.vao);
        if (passes.solid) {
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mb.handle.ibo);
          gl.uniform1i(gl.getUniformLocation(this.meshProg, 'u_isWireframe'), 0);
          gl.drawElements(gl.TRIANGLES, mb.handle.indexCount, gl.UNSIGNED_INT, 0);
        }

        if (passes.lines) {
          gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mb.handle.lineIbo);
          gl.uniform1i(gl.getUniformLocation(this.meshProg, 'u_isWireframe'), mb.lineColor === 'vertex' ? 2 : 1);
          gl.depthFunc(gl.LEQUAL);
          gl.drawElements(gl.LINES, mb.handle.lineIndexCount, gl.UNSIGNED_INT, 0);
          gl.depthFunc(gl.LESS);
        }
      }
      gl.bindVertexArray(null);
    }

    gl.bindFramebuffer(gl.FRAMEBUFFER, targetFbo);
    gl.viewport(0, 0, width, height);
    gl.disable(gl.DEPTH_TEST);

    gl.useProgram(this.edlProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.colorTex);
    gl.uniform1i(gl.getUniformLocation(this.edlProg, 'u_colorTex'), 0);

    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.depthTex);
    gl.uniform1i(gl.getUniformLocation(this.edlProg, 'u_depthTex'), 1);

    gl.uniform2f(gl.getUniformLocation(this.edlProg, 'u_texelSize'), 1.0 / width, 1.0 / height);
    gl.uniform1f(gl.getUniformLocation(this.edlProg, 'u_near'), near);
    gl.uniform1f(gl.getUniformLocation(this.edlProg, 'u_far'), far);
    gl.uniform1f(gl.getUniformLocation(this.edlProg, 'u_edlStrength'), settings.edlStrength);
    gl.uniform1i(gl.getUniformLocation(this.edlProg, 'u_edlEnabled'), settings.edlEnabled ? 1 : 0);
    gl.uniform1i(gl.getUniformLocation(this.edlProg, 'u_isOrtho'), camera.projection === 'orthographic' ? 1 : 0);
    gl.uniform1f(gl.getUniformLocation(this.edlProg, 'u_radius'), Math.max(1.0, settings.pointSize));
    gl.uniform1i(gl.getUniformLocation(this.edlProg, 'u_transparentBg'), transparentBg ? 1 : 0);
    const bgTop = settings.bgTop ?? [0.055, 0.062, 0.078];
    const bgBot = settings.bgBottom ?? [0.095, 0.105, 0.125];
    gl.uniform3f(gl.getUniformLocation(this.edlProg, 'u_bgTop'), bgTop[0], bgTop[1], bgTop[2]);
    gl.uniform3f(gl.getUniformLocation(this.edlProg, 'u_bgBot'), bgBot[0], bgBot[1], bgBot[2]);

    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }

  renderMultiCloud(
    camera: CadCamera,
    batches: readonly MultiCloudDrawBatch<WebGl2TileHandle>[],
    settings: RenderSettings,
    tools: GpuToolOverlayState = DEFAULT_GPU_TOOL_STATE,
    meshBatches: readonly MeshDrawBatch<WebGl2MeshHandle>[] = []
  ): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const height = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
    }
    this.renderToTarget(null, camera, batches, meshBatches, settings, tools, width, height, false);
  }

  renderHighResRgba(
    camera: CadCamera,
    batches: readonly MultiCloudDrawBatch<WebGl2TileHandle>[],
    settings: RenderSettings,
    tools: GpuToolOverlayState,
    width: number,
    height: number,
    transparentBg: boolean,
    meshBatches: readonly MeshDrawBatch<WebGl2MeshHandle>[] = []
  ): Uint8ClampedArray {
    const gl = this.gl;
    const outTex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, outTex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    const outFbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, outFbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outTex, 0);

    const scaledSettings: RenderSettings = {
      ...settings,
      pointSize: Math.min(8, Math.max(1, Math.round(settings.pointSize * (height / Math.max(1, this.canvas.clientHeight))))),
    };
    this.renderToTarget(outFbo, camera, batches, meshBatches, scaledSettings, tools, width, height, transparentBg);

    const raw = new Uint8Array(width * height * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, outFbo);
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, raw);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(outFbo);
    gl.deleteTexture(outTex);

    // Flip vertically from WebGL bottom-up origin to standard top-down RGBA
    const out = new Uint8ClampedArray(width * height * 4);
    const rowBytes = width * 4;
    for (let y = 0; y < height; ++y) {
      out.set(raw.subarray((height - 1 - y) * rowBytes, (height - y) * rowBytes), y * rowBytes);
    }
    return out;
  }

  /**
   * Blocks until the GL queue has finished (GPU frame bench). BL-090: `gl.finish()` alone returned
   * before the draw ran (0.1–0.2 ms for 1.4M points on SwiftShader); reading one pixel of the
   * frame back cannot return before every command that wrote it has executed.
   */
  finish(): void {
    const gl = this.gl;
    gl.finish();
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, this.finishPixel);
  }
  private readonly finishPixel = new Uint8Array(4);

  /** Resolves when the frames sent so far are drawn; asks every few ms and never blocks. */
  frameDone(): Promise<void> {
    const gl = this.gl;
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    if (!sync) return Promise.resolve();
    gl.flush();
    return new Promise((resolve) => {
      const ask = (): void => {
        // Anything but "not yet" ends it: a lost context or a bad fence answers null.
        if (this.disposed || gl.isContextLost() || gl.getSyncParameter(sync, gl.SYNC_STATUS) !== gl.UNSIGNALED) {
          gl.deleteSync(sync);
          resolve();
        } else setTimeout(ask, 2);
      };
      setTimeout(ask, 0);
    });
  }

  private disposed = false;

  dispose(): void {
    this.disposed = true;
    const gl = this.gl;
    if (this.fbo) gl.deleteFramebuffer(this.fbo);
    if (this.colorTex) gl.deleteTexture(this.colorTex);
    if (this.depthTex) gl.deleteTexture(this.depthTex);
    gl.deleteVertexArray(this.emptyVao);
    gl.deleteBuffer(this.brushUbo);
    gl.deleteProgram(this.pointProg);
    gl.deleteProgram(this.meshProg);
    gl.deleteProgram(this.edlProg);
  }
}
