import React, { useEffect, useMemo, useState } from 'react';
import {
  BookOpen,
  Compass,
  Cpu,
  Eye,
  Filter,
  GitCompareArrows,
  HardDrive,
  Info,
  Keyboard,
  Mountain,
  Ruler,
  Scissors,
  Search,
  X,
} from 'lucide-react';
import { APP_NAME, CACHE_EXT } from '@shared/appIdentity';
import { backdropDismissProps } from '@ui/components/ui/backdropDismiss';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useUiPrefsStore, type HelpTopicId } from '@ui/stores/uiPrefsStore';
import { ComparaNoriMark } from '@ui/components/ui';

interface HelpCard {
  heading: string;
  body: string[];
  steps?: string[];
  tip?: string;
}

interface HelpTopic {
  id: Exclude<HelpTopicId, 'about'>;
  label: string;
  icon: React.ReactNode;
  intro: string;
  cards: HelpCard[];
}

const HELP_TOPICS: readonly HelpTopic[] = [
  {
    id: 'quickstart',
    label: 'Quick Start',
    icon: <Compass size={14} />,
    intro: `Welcome to ${APP_NAME} — a fast desktop 3D studio for inspecting, cleaning, aligning, comparing, and meshing point clouds and 3D meshes.`,
    cards: [
      {
        heading: 'Opening & Organizing Files',
        body: [
          'Click Open (Ctrl+O) or drop point clouds, meshes, or GIS contour files anywhere in the window.',
          'Loaded objects appear in the DB Tree on the left. Click an item to select it (Ctrl+Click for multiple), click the eye icon (or press H) to hide/show, F2 to rename, and Del to remove.',
        ],
        tip: 'Every edit — transforms, filtering, segmenting, visibility, and deletes — is undoable with Ctrl+Z / Ctrl+Y.',
      },
      {
        heading: 'Navigating in 3D',
        body: [
          'Left-drag to orbit around the pivot, right-drag (or middle-drag) to pan, and scroll the mouse wheel to zoom toward the cursor.',
          'Double-click any point on your cloud to set the orbit pivot right there, press F to frame the selection, press P to switch Perspective / Orthographic, or press 1–6 for Iso / Top / Front / Right / Left / Back views.',
          'Hold W A S D (and Q / E for down / up) to fly smoothly through large scans.',
        ],
      },
      {
        heading: 'What is Global Shift?',
        body: [
          'Survey & LiDAR scans often use huge map coordinates (like UTM X = 540,000 m, Y = 4,900,000 m). Standard 3D GPUs use 32-bit floats, which lose millimeter accuracy at such large numbers and cause visible jitter.',
          `${APP_NAME} automatically subtracts a double-precision Global Shift when loading large coordinates so rendering stays razor-sharp, and transparently re-applies that exact shift when picking coordinates, aligning scans, or saving files.`,
        ],
      },
    ],
  },
  {
    id: 'viewing',
    label: 'Viewing & Display',
    icon: <Eye size={14} />,
    intro: 'Control point colors, shading quality, Eye-Dome Lighting, and live 0 ms GPU scalar range filtering without modifying your data.',
    cards: [
      {
        heading: 'Color Modes & Color Ramps',
        body: [
          'Select a cloud in the DB Tree and open Properties → Display & Color to switch between Auto, RGB, Elevation (Z), Scalar Field (SF), and Solid color.',
          'Choose from Viridis, Turbo, BGYR, or Grayscale ramps. Switching scalar fields or adjusting color limits runs 100% on the GPU in 0 ms.',
        ],
      },
      {
        heading: 'Eye-Dome Lighting (EDL) & Renderer Pipeline',
        body: [
          'Eye-Dome Lighting (EDL) adds subtle depth shading around point edges so 3D shapes pop clearly even when a scan has no colors or normals. Toggle it anytime in the right Viewport strip.',
          'Under Properties → 3D Renderer & GPU, choose WebGPU HQS (highest quality blended splats), WebGPU Fast (maximum throughput), or WebGL 2 (universal compatibility for older GPUs).',
        ],
      },
      {
        heading: 'Scalar Histogram & Live Range Filter',
        body: [
          'Open the Histogram panel to inspect the distribution of any scalar field (Z height, Intensity, C2C/C2M/M3C2 distance, Roughness, etc.).',
          'Drag the Min / Max sliders and enable Hide Outside Range to preview filtering live at 0 ms, click Auto-Otsu to split bimodal distributions automatically, then Extract Inside or Split (In + Out) to create new clouds.',
        ],
        tip: 'Press F11 (or click the expand icon in the top-right title bar) to enter Zen Mode for a full-screen 3D viewport.',
      },
      {
        heading: 'Camera Heading & Tilt',
        body: [
          'The two numbers above the axes show where the camera looks. HDG is the heading, clockwise from +Y: 0° looks along +Y (north in map coordinates), 90° along +X. TILT is the angle up or down: −90° is straight down, as in the Top view.',
        ],
      },
      {
        heading: 'Themes & Colors',
        body: [
          'Open Settings → Appearance (Ctrl+,) to pick a theme, an accent color, and a 3D background. Point at a tile to see it in the preview, click to use it.',
        ],
      },
    ],
  },
  {
    id: 'measure',
    label: 'Measure & Clip',
    icon: <Ruler size={14} />,
    intro: 'Inspect exact global coordinates, measure distances, slopes, angles, and elevation profiles, or slice clouds interactively in 3D.',
    cards: [
      {
        heading: 'Point Picking & Measurements',
        body: [
          'Pick (Inspect): click any point to read its double-precision Global XYZ, Local XYZ, RGB, Intensity, Classification, and Normal. Pin important points into persistent 3D annotations and export them to CSV.',
          'Measure (2-Pt): click two points for 3D distance, horizontal distance, dX / dY / dZ deltas, slope angle, and grade %.',
          'Angle (3-Pt): click three points for the vertex angle, triangle 3D area, and perimeter.',
          'Profile (Polyline): click a path across terrain or a structure, click Sample Profile to extract min/mean/max elevation along the corridor, and export the cross-section to CSV or SVG.',
        ],
      },
      {
        heading: '3D Clipping Box & Repeat-Slice',
        body: [
          'Click Clip in the top toolbar to fit an interactive 3D box around the selected cloud. Drag the colored face handles in the viewport to crop live on the GPU.',
          'Use Extract In or Split In/Out to save the cropped points as new clouds, Invert to inspect outside the box, or open Slice… (Tools → Clip) to batch-slice floors or cross-sections along X, Y, or Z with optional 2D envelope contours.',
        ],
      },
    ],
  },
  {
    id: 'segment',
    label: 'Segment & Transform',
    icon: <Scissors size={14} />,
    intro: 'Cut away unwanted regions using 2D scissors or a 3D sphere brush, and move or rotate clouds interactively or by exact 4×4 matrix.',
    cards: [
      {
        heading: 'Polygon, Rectangle & Lasso Segmentation',
        body: [
          'Click Segment in the top toolbar, then pick Polygon (click vertices, right-click to close), Rect (drag a box), or Lasso (drag freehand).',
          'Enable Highlight to preview selected points live on the GPU, then click Keep In, Keep Out, or Split (creates two clouds: inside and outside). Click Done or press Esc when finished.',
        ],
        tip: 'You can orbit or zoom while drawing a polygon — right-drag pans and scroll zooms cleanly.',
      },
      {
        heading: '3D Sphere Brush',
        body: [
          'Click Brush to paint or erase points directly in 3D space with an adjustable radius (m). Useful for cleaning stray clutter around complex objects where 2D scissors would cut behind the object.',
        ],
      },
      {
        heading: 'Interactive 3D Gizmo & Exact 4×4 Transform',
        body: [
          'Click Gizmo to move (G), rotate (R), or scale (S) the selected cloud directly in the 3D viewport, in World or Local axes with optional numeric snap.',
          'Press Ctrl+T (or Edit → Transform…) to paste a 4×4 registration matrix (including CloudCompare console matrices), enter exact translation/rotation values, or apply the inverse transform.',
        ],
      },
    ],
  },
  {
    id: 'process',
    label: 'Clean & Features',
    icon: <Filter size={14} />,
    intro: 'Thin dense clouds, remove scanner noise and outliers, estimate oriented normals, compute geometric features, and run scalar field math.',
    cards: [
      {
        heading: '1-Click Auto-Tune (Cloud DNA)',
        body: [
          'Not sure what radius or spacing to pick? Open Process & DNA and click Auto-Tune in the panel header. It analyzes your cloud’s point spacing, density, and surface roughness and automatically fills in sensible parameters for every filter.',
        ],
      },
      {
        heading: 'Subsampling & Outlier / Noise Filtering',
        body: [
          'Subsampling: Spatial Min-Distance guarantees uniform point spacing (great before ICP or meshing), Random hits a target point count, and Octree Level thins instantaneously.',
          'SOR (Statistical Outlier Removal): removes floating stray points whose distance to k nearest neighbors exceeds mean + nSigma × stdDev.',
          'ROR (Radius Outlier Removal): removes isolated points with fewer than Min Neighbors inside Radius.',
          'Plane / Quadric Noise Filter: fits a local surface around each point and removes points farther than Max Error (supports absolute or relative sigma).',
          'Remove Duplicates: drops coincident points within a tolerance.',
        ],
      },
      {
        heading: 'Normals, Geometric Features, Regions & Scalar Calc',
        body: [
          'Normals: estimate surface normals via Local Plane (PCA), Quadric Fit, or 2D Triangulation, and orient them consistently using Minimum Spanning Tree (MST), sensor origin, or a preferred axis.',
          'Geometric Features: compute up to 17 eigenvalue & surface metrics (Roughness, Planarity, Linearity, Verticality, Curvature, Surface Density, etc.) as new scalar fields.',
          'Regions: split disconnected objects with Connected Components or segment planar/curved faces with Smooth Surface Region Growing.',
          'Scalar Calc: evaluate expressions like sqrt(X^2 + Y^2), normalize(Z), gaussian_smooth(Intensity, 0.25), or gradient(Z, 0.5) to create custom scalar fields.',
        ],
      },
    ],
  },
  {
    id: 'compare',
    label: 'Align & Compare',
    icon: <GitCompareArrows size={14} />,
    intro: 'Register multiple scans into a single coordinate system and measure cloud-to-cloud, cloud-to-mesh, or statistical M3C2 surface changes.',
    cards: [
      {
        heading: 'Coarse Alignment (TargetID & Manual Point-Pairs)',
        body: [
          '1-Click TargetID Auto-Align: load two target lists (CSV/TXT with TargetID, X, Y, Z) plus their scans. Pick Reference Targets, Aligned Targets, and Apply To Scan, then click Auto-Match TargetIDs & Align to solve the exact rigid transform with a full per-target residual table.',
          'Manual Point-Pairs: pick matching landmarks on the reference and moving clouds (Pick tool), click + Add Pair (at least 3 pairs), Preview RMS, and Apply.',
        ],
      },
      {
        heading: 'Fine Registration (ICP)',
        body: [
          'After rough alignment, switch to Align & Compare → ICP. Point-to-Plane ICP converges rapidly on overlapping surfaces; enable Huber or Tukey robust kernels and set Overlap % when scans only partially overlap.',
          'Review the live RMS convergence chart and copy the resulting 4×4 matrix anytime.',
        ],
      },
      {
        heading: 'Metrology Comparison (C2C, C2M, M3C2)',
        body: [
          'C2C (Cloud-to-Cloud): unsigned distance from each point in the compared cloud to the nearest point (or local plane/quadric model) in the reference cloud. Optionally split into dX, dY, dZ scalar fields.',
          'C2M (Cloud-to-Mesh): fast signed distance from a point cloud to a triangle mesh (OBJ, STL, PLY, GLB) using an accelerated SAH BVH.',
          'M3C2 (Multiscale Model-to-Model Cloud Comparison): computes signed normal-direction change between two scans along cylinders of diameter d using normals at scale D, along with statistical LoD95 significance.',
        ],
      },
    ],
  },
  {
    id: 'gis',
    label: 'Terrain, GIS & Mesh',
    icon: <Mountain size={14} />,
    intro: 'Classify bare ground from LiDAR, generate DEMs, hillshades, contours, and cut/fill volumes, reconstruct 3D meshes, and detect geometric shapes.',
    cards: [
      {
        heading: 'CSF Ground Classification',
        body: [
          'Cloth Simulation Filter (CSF) turns the cloud upside down and drapes a virtual cloth over it to separate bare Ground (LAS Class 2) from Off-Ground buildings and vegetation (Class 1).',
          'Pick Steep Slope, Relief / Hills, or Flat Terrain and adjust Cloth Resolution (m) and Class Threshold (m).',
        ],
      },
      {
        heading: '2.5D Rasterize / DEM / Contours & 2.5D Volume',
        body: [
          'DEM / GIS: project a cloud onto a regular 2D grid (Mean, Min/DTM, Max/DSM, Median, StdDev) with live Horn hillshade preview, Marching Squares contour extraction (DXF / SHP / CSV), and GeoTIFF export (Float32 elevation or RGB hillshade).',
          '2.5D Volume: compute Added (Fill), Removed (Cut), Net Volume (m³), and Matched Area (m²) between two scans (Before vs After) or against a constant elevation plane Z. Empty cells default to NoData (Leave Empty), or can be interpolated strictly inside the data’s 2D convex hull.',
        ],
      },
      {
        heading: 'Surface Reconstruction & Shape Detection',
        body: [
          '2.5D Delaunay Triangulation: builds an exact terrain/surface triangle mesh on the XY or PCA best-fit plane, with optional max edge length filtering.',
          'Screened Poisson Reconstruction: builds a smooth, watertight 3D triangle mesh from an oriented point cloud (depth 4–8, optional low-density trimming).',
          'RANSAC Primitives, 3D Facets & Virtual Broom: detect Planes, Spheres, Cylinders, Cones, and Tori (with optional 3D meshes), extract geological Dip / Dip-Direction facets with stereonet CSV export, or sweep road/tunnel clutter.',
        ],
      },
    ],
  },
  {
    id: 'formats',
    label: 'Formats & Performance',
    icon: <HardDrive size={14} />,
    intro: 'Understand supported file formats, fast-reopen octree caches, and how memory & GPU budgets keep huge datasets smooth.',
    cards: [
      {
        heading: 'Supported File Formats',
        body: [
          'Point Clouds (Read & Write): LAS / LAZ (1.0–1.4, CRS/GeoKeys, classification, intensity, RGB, GPS time), ASTM E57 (single & multi-scan with sensor poses), Binary & ASCII PLY, PCL PCD, ASCII XYZ / CSV / TXT / ASC / PTS.',
          'Point Clouds (Read): Leica PTX (multi-scan grids with automatic registration).',
          'Meshes (Read & Write): OBJ, Binary & ASCII STL, PLY meshes, glTF / GLB.',
          'GIS & Vectors: GeoTIFF (.tif) export, AutoCAD DXF & ESRI Shapefile (.shp) contour/polyline read & write.',
        ],
      },
      {
        heading: `Fast-Reopen Cache (.${CACHE_EXT}) & Massive Datasets`,
        body: [
          `Files larger than your RAM budget automatically stream into an out-of-core .${CACHE_EXT} octree cache so you can explore 100M–1B+ point datasets smoothly without running out of memory.`,
          `You can also save any loaded cloud via File → Save fast-reopen cache (.${CACHE_EXT}) to re-open it in under a second later.`,
        ],
        tip: 'Check Settings → Memory & Data to inspect your auto-detected RAM/VRAM budgets or clear cached octree files.',
      },
    ],
  },
];

function matchesQuery(topic: HelpTopic, q: string): HelpCard[] {
  if (!q) return topic.cards;
  const hayTopic = `${topic.label} ${topic.intro}`.toLowerCase();
  if (hayTopic.includes(q)) return topic.cards;
  return topic.cards.filter((c) => {
    const text = [c.heading, ...c.body, ...(c.steps ?? []), c.tip ?? ''].join(' ').toLowerCase();
    return text.includes(q);
  });
}

export const HelpModal: React.FC = () => {
  const open = useUiPrefsStore((s) => s.helpOpen);
  const topic = useUiPrefsStore((s) => s.helpTopic);
  const setHelpOpen = useUiPrefsStore((s) => s.setHelpOpen);
  const setHelpTopic = useUiPrefsStore((s) => s.setHelpTopic);
  const openSettingsTab = useUiPrefsStore((s) => s.openSettingsTab);

  const sysInfo = useSceneStore((s) => s.sysInfo);
  const gpuInfo = useSceneStore((s) => s.gpuInfo);

  const [query, setQuery] = useState('');

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setHelpOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown, true);
    return () => window.removeEventListener('keydown', onKeyDown, true);
  }, [open, setHelpOpen]);

  const q = query.trim().toLowerCase();

  const searchResults = useMemo(() => {
    if (!q) return null;
    const out: Array<{ topic: HelpTopic; cards: HelpCard[] }> = [];
    for (const t of HELP_TOPICS) {
      const matched = matchesQuery(t, q);
      if (matched.length > 0) out.push({ topic: t, cards: matched });
    }
    return out;
  }, [q]);

  if (!open) return null;

  const activeTopic = HELP_TOPICS.find((t) => t.id === topic) ?? HELP_TOPICS[0];

  return (
    <div
      className="palette-backdrop"
      style={{ paddingTop: '5vh' }}
      {...backdropDismissProps(() => setHelpOpen(false))}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={`${APP_NAME} User Guide`}
        className="settings-modal help-modal fui-reticle"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="settings-head">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <BookOpen size={15} style={{ color: 'var(--accent)' }} />
            <span className="settings-title">{APP_NAME} User Guide</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <button
              type="button"
              className="mini-btn"
              onClick={() => {
                setHelpOpen(false);
                openSettingsTab('shortcuts');
              }}
            >
              <Keyboard size={12} />
              <span>Shortcuts</span>
            </button>
            <button
              type="button"
              className="ui-icon-btn"
              style={{ width: 26, height: 26 }}
              aria-label="Close User Guide"
              onClick={() => setHelpOpen(false)}
            >
              <X size={15} />
            </button>
          </div>
        </div>

        <div className="settings-body">
          <nav className="settings-nav" aria-label="User Guide Topics">
            {HELP_TOPICS.map((t) => (
              <button
                key={t.id}
                type="button"
                className={`settings-nav-item${!q && topic === t.id ? ' active' : ''}`}
                onClick={() => {
                  setQuery('');
                  setHelpTopic(t.id);
                }}
              >
                {t.icon}
                <span>{t.label}</span>
              </button>
            ))}
            <div className="ui-context-sep" style={{ margin: '6px 4px' }} />
            <button
              type="button"
              className={`settings-nav-item${!q && topic === 'about' ? ' active' : ''}`}
              onClick={() => {
                setQuery('');
                setHelpTopic('about');
              }}
            >
              <Info size={14} />
              <span>About {APP_NAME}</span>
            </button>
          </nav>

          <div className="settings-content">
            <div className="help-search-row">
              <Search size={13} style={{ color: 'var(--text-muted)', flexShrink: 0 }} />
              <input
                type="text"
                className="help-search-input"
                placeholder="Search tools, workflows, or terms (e.g. SOR, ICP, M3C2, Global Shift, DEM)…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
              {query && (
                <button
                  type="button"
                  className="ui-icon-btn"
                  style={{ width: 22, height: 22 }}
                  aria-label="Clear search"
                  onClick={() => setQuery('')}
                >
                  <X size={12} />
                </button>
              )}
            </div>

            {searchResults ? (
              searchResults.length === 0 ? (
                <div className="help-empty">
                  No guide sections match &ldquo;{query}&rdquo;. Try searching for <code>segment</code>,{' '}
                  <code>filter</code>, <code>ICP</code>, <code>DEM</code>, <code>mesh</code>, or{' '}
                  <code>shift</code>.
                </div>
              ) : (
                <div className="help-stack">
                  {searchResults.map(({ topic: t, cards }) => (
                    <div key={t.id} className="help-topic-group">
                      <div className="help-topic-kicker">
                        {t.icon}
                        <span>{t.label}</span>
                      </div>
                      {cards.map((card) => (
                        <div key={card.heading} className="help-card">
                          <h4 className="help-card-title">{card.heading}</h4>
                          {card.body.map((p, idx) => (
                            <p key={idx} className="help-card-p">{p}</p>
                          ))}
                          {card.tip && <div className="help-tip"><strong>Tip:</strong> {card.tip}</div>}
                        </div>
                      ))}
                    </div>
                  ))}
                </div>
              )
            ) : topic === 'about' ? (
              <div className="help-stack">
                <div className="help-about-hero">
                  <ComparaNoriMark size={38} />
                  <div>
                    <div className="help-about-name">{APP_NAME}</div>
                    <div className="help-about-sub">
                      High-Performance Desktop 3D Point Cloud &amp; Mesh Studio
                    </div>
                  </div>
                </div>

                <div className="help-card">
                  <h4 className="help-card-title">
                    <Cpu size={13} style={{ color: 'var(--accent)', marginRight: 6, verticalAlign: '-2px' }} />
                    System &amp; Engine Info
                  </h4>
                  <div className="kv-grid">
                    <span className="kv-key">Native Engine</span>
                    <span className="kv-val mono">v{sysInfo?.addonVersion ?? '1.0'}</span>
                    <span className="kv-key">CPU / SIMD</span>
                    <span className="kv-val mono">
                      {sysInfo ? `${sysInfo.cpuBrand} (${sysInfo.simdLevel}, ${sysInfo.logicalCores}T)` : 'Detecting…'}
                    </span>
                    <span className="kv-key">Host RAM</span>
                    <span className="kv-val mono">
                      {sysInfo ? `${(sysInfo.totalRamBytes / 1024 ** 3).toFixed(1)} GB` : '—'}
                    </span>
                    <span className="kv-key">3D Backend</span>
                    <span className="kv-val mono">
                      {gpuInfo ? `${gpuInfo.backend.toUpperCase()} — ${gpuInfo.description}` : '—'}
                    </span>
                  </div>
                </div>

                <div className="help-card">
                  <h4 className="help-card-title">Architecture &amp; License</h4>
                  <p className="help-card-p">
                    Built with a native C++20 / runtime-dispatched SIMD engine (portable x86-64 SSE2 baseline + AVX2/FMA3 kernels), WebGPU compute-shader point rasterizer with automatic WebGL 2 fallback, and an out-of-core Morton octree streamer.
                  </p>
                  <p className="help-card-p">
                    Released under the <strong>MIT License</strong>. Includes open-source components (<code>fast_float</code>, <code>laz-perf</code>, Electron, React, Dockview, Lucide).
                  </p>
                </div>
              </div>
            ) : (
              <div className="help-stack">
                <div className="help-topic-intro">
                  <div className="help-topic-kicker">
                    {activeTopic.icon}
                    <span>{activeTopic.label}</span>
                  </div>
                  <p className="help-card-p" style={{ marginTop: 4 }}>{activeTopic.intro}</p>
                </div>

                {activeTopic.cards.map((card) => (
                  <div key={card.heading} className="help-card">
                    <h4 className="help-card-title">{card.heading}</h4>
                    {card.body.map((p, idx) => (
                      <p key={idx} className="help-card-p">{p}</p>
                    ))}
                    {card.tip && (
                      <div className="help-tip">
                        <strong>Tip:</strong> {card.tip}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
