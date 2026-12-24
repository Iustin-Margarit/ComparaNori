import React, { useEffect, useMemo, useState } from 'react';
import {
  BookOpen,
  Compass,
  Cpu,
  Eye,
  Filter,
  GitCompareArrows,
  GraduationCap,
  HardDrive,
  Info,
  Keyboard,
  Mountain,
  Ruler,
  Save,
  Scissors,
  Search,
  X,
} from 'lucide-react';
import { APP_NAME, CACHE_EXT, PROJECT_EXT } from '@shared/appIdentity';
import { PIPE_EXT } from '@shared/pipeline/recipe';
import { backdropDismissProps } from '@ui/components/ui/backdropDismiss';
import { useSceneStore } from '@ui/stores/sceneStore';
import { startTutorial } from '@ui/stores/tutorialStore';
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
    intro: `${APP_NAME} opens 3D scans (point clouds) and 3D models (meshes). You can look at them, measure, clean, line up and compare them. The Tutorial button above shows the first steps next to the real buttons.`,
    cards: [
      {
        heading: 'Opening Files',
        body: [
          'Press Open (Ctrl+O), or drop files anywhere in the window. File → Open recent lists the last ones.',
          'Everything you open is listed in the DB Tree on the left. Click an item to select it, Ctrl+Click to select several: tools work on what is selected.',
          'The eye (or H) hides an item, F2 renames it, and Del takes it out of the list. The file on your disk stays. Right-click an item to see what else you can do with it.',
        ],
        tip: 'Ctrl+Z undoes your last step, one at a time: moves, filters, cuts and deletes. Ctrl+Y does it again.',
      },
      {
        heading: 'Moving Around in 3D',
        body: [
          'Drag to turn the view, drag with the right button to move it, and scroll to zoom toward the pointer. Press F to see everything again, or only what is selected.',
          'Double-click a point to turn around it. The keys 1 to 6, or the buttons at the right edge, show the scene from an angle (Iso) or from the top, front, right, left and back. P switches between perspective and a flat view.',
          'Hold W A S D to fly through a large scan, Q to go down and E to go up.',
        ],
        tip: 'This works with every tool on. Only Segment and Brush need the left button, to draw: turn the view first there, or press 1 to 6.',
      },
      {
        heading: 'Just Say What You Want',
        body: [
          'You do not have to know which tool to use. Describe the job in your own words, in English or Romanian, and the app lines up the steps for you. It works without internet and never changes your original cloud.',
        ],
        steps: [
          'Open a scan and press Pipeline in the toolbar, or Ctrl+K.',
          'Type what you want, such as “clean the noise and keep only the ground”, or “align Scan B to Scan A and compare them” when two scans are open. In the panel, press Build Steps.',
          'Look through the steps. An orange note says when a setting does not fit your scan, often with a button that corrects it.',
          'Press Run Recipe. The result is added as a new cloud, and Ctrl+Z removes it.',
        ],
        tip: 'Ctrl+K also finds any tool by its name. If a sentence is not understood, use simpler words, or connect an AI in Settings → AI Server.',
      },
      {
        heading: 'Where Messages Appear',
        body: [
          'When something worked, one line at the bottom says so, often with an Undo or Show in Folder button. A window in the corner opens only when something needs your attention.',
          'A job that takes longer shows its progress next to the 3D view, where Cancel stops it. Console, at the bottom left, keeps every message with its details.',
        ],
      },
      {
        heading: 'Meters or Feet',
        body: [
          'Lengths are shown in the unit named by your file, meters or feet. If the file does not say, the app takes them as meters.',
          'Numbers are never converted. If files in different units are open together, the app shows “units” instead: do not compare such files with each other.',
        ],
      },
      {
        heading: 'Large Map Coordinates (Global Shift)',
        body: [
          'Survey files often use very large numbers, such as X = 540,000 and Y = 4,900,000. A graphics card cannot show those exactly, and the points would shake.',
          `So ${APP_NAME} subtracts a fixed amount when it opens such a file, the Global Shift, and adds it back when you pick a point, line up scans or save. You do not have to do anything.`,
        ],
      },
    ],
  },
  {
    id: 'saving',
    label: 'Saving & Projects',
    icon: <Save size={14} />,
    intro: 'Save an item as a normal file for other programs, or keep the whole scene in a project and go on later.',
    cards: [
      {
        heading: 'Saving a File',
        body: [
          'Select an item and press Save (Ctrl+S). The save window lets you choose the format: LAS, LAZ, E57, PLY, PCD or XYZ for point clouds, and OBJ, STL, PLY or GLB for meshes.',
          'With several items or a folder selected, you pick a folder and each item becomes its own file.',
          'Not every format can hold everything. If something is left out, such as normals in a LAS file, a message says what it was and which formats keep it.',
        ],
        tip: 'Your original file changes only if you save over it.',
      },
      {
        heading: 'Saving Something You Moved',
        body: [
          'Moving an item with Gizmo changes where you see it, not the coordinates in it. Saved like that, it is still in its old place, and a message says so.',
        ],
        steps: [
          'Select the item and press Ctrl+T.',
          'Leave the numbers as they are, keep Bake to Global Coordinates on, and press Apply Transformation.',
          'Now save it.',
        ],
      },
      {
        heading: 'Projects',
        body: [
          `File → Save project… (Ctrl+Shift+S) keeps the whole scene in one .${PROJECT_EXT} file: every item with its folder, colors and position, the current view, your pinned points and the views of a video. Open it like any other file.`,
          'A project has its own copy of the points. It can be a large file, but it opens even if the original files are gone.',
        ],
      },
      {
        heading: 'Saving a Picture',
        body: [
          'Press Capture to save the 3D view as a PNG image.',
          'For the settings, press Tools in the toolbar and choose Gizmo: the size (1x, 2x or 4x), a transparent background, the scale bar, the axes and the color bar.',
        ],
      },
      {
        heading: 'If Items Are Marked “Lost”',
        body: [
          'The part of the app that does the calculations runs on its own. If it crashes, the window stays open, but the items it held are marked Lost. You can still see them, but not edit or save them.',
          'Press the Reopen button in the message, or right-click a lost item, to read them from their files again. Changes you had not saved are not in those files.',
        ],
        tip: 'During long work, save a project from time to time.',
      },
    ],
  },
  {
    id: 'viewing',
    label: 'Viewing & Display',
    icon: <Eye size={14} />,
    intro: 'Change how points are colored and shaded. Nothing here changes your data.',
    cards: [
      {
        heading: 'Colors',
        body: [
          'Select a cloud and open Display & Color in Properties. RGB shows the colors of the scan, Z the height, Solid a single color, and SF a scalar field: a value stored for every point, such as intensity or a distance. Auto picks one for you.',
          'For Z and SF you can choose the color ramp (B-G-Y-R, Viridis, Turbo or Grayscale) and the lowest and highest value it covers.',
        ],
      },
      {
        heading: 'Eye-Dome Lighting (EDL)',
        body: [
          'EDL darkens the edges of things, so their shape is easy to see even in a scan without colors. Turn it on or off with the EDL button at the right edge.',
        ],
      },
      {
        heading: 'If the 3D View Is Slow',
        body: [
          'Open 3D Renderer & GPU in Properties. HQS looks best, Fast draws quicker, and WebGL 2 is for older graphics cards. A lower LOD Point Budget also helps: fewer points are drawn at once, but none are lost.',
        ],
      },
      {
        heading: 'Histogram & Range Filter',
        body: [
          'Press Histogram to see how the values of a field are spread: height, intensity, distance, roughness and so on.',
          'Move Min and Max and turn on Hide Outside Range to hide the other points. Auto-Otsu looks for the best limit between two groups of values. Extract Inside and Split (In + Out) make new clouds from the range.',
        ],
      },
      {
        heading: 'Making a Video',
        body: [
          'Press Video in the toolbar. The camera flies smoothly through the views you pick, and the result is saved as a WebM video (it plays in browsers and VLC) or as numbered PNG images for a video editor.',
        ],
        steps: [
          'Turn the 3D view to where the video should start and press Add This View. Do the same for each place it should visit. For a full circle, press Turn Around the Scene instead.',
          'Press Play to see it. Change the seconds between two views to make a part slower or faster.',
          'Pick the size and press Export Video. It takes longer than the video lasts, because every frame waits for its full detail.',
        ],
        tip: 'The views are kept when you save the project.',
      },
      {
        heading: 'Camera Heading & Tilt',
        body: [
          'The two numbers above the axes show where the camera looks. HDG is the heading, clockwise from +Y: 0° looks along +Y (north in map coordinates), 90° along +X. TILT is the angle up or down: −90° is straight down, as in the Top view.',
        ],
      },
      {
        heading: 'Themes & Full Window',
        body: [
          'Settings → Appearance (Ctrl+,) has the theme, the accent color and the 3D background. Point at a tile to see it in the preview, click to use it. The last accent tile lets you pick your own color.',
          'F11 fills the whole window with the 3D view (Zen Mode). Press it again to come back.',
        ],
      },
    ],
  },
  {
    id: 'measure',
    label: 'Measure & Clip',
    icon: <Ruler size={14} />,
    intro: 'Read coordinates, measure distances, angles and height profiles, or cut a scan open with a box.',
    cards: [
      {
        heading: 'Measuring',
        body: [
          'Pick: click a point to read its coordinates, color, intensity and class. In the Tools panel, under Measure, + Pin keeps it as a label in the 3D view, and Export Points CSV saves all labels.',
          'Measure: click two points for the distance in 3D and on the ground, the differences dX, dY and dZ, and the slope.',
          'Angle: click three points for the angle at the middle one, and the area and perimeter of the triangle.',
          'Profile: click a path across the ground or a building and press Sample Profile. The Tools panel shows the height along it, with Export CSV and Export SVG.',
        ],
        tip: 'Details… opens the Tools panel, which has all the numbers under Measure. Press Done or Esc to finish.',
      },
      {
        heading: 'Clipping Box & Slices',
        body: [
          'Press Clip to put a box around the selected cloud, and drag its handles to hide what is outside. Press Clip again to remove the box.',
          'Extract In makes a new cloud from the points in the box, Split In/Out makes one for each side, and Invert hides the inside instead.',
          'Slice… cuts many slices at once along X, Y or Z, such as the floors of a building, and can draw their outlines.',
        ],
      },
    ],
  },
  {
    id: 'segment',
    label: 'Segment & Transform',
    icon: <Scissors size={14} />,
    intro: 'Cut away the parts you do not need, and move or turn items by hand or by exact numbers.',
    cards: [
      {
        heading: 'Cutting with a Shape',
        body: [
          'Turn the view so that you see the part you want to cut. Then press Segment and draw: Polygon (click the corners, right-click to close it), Rect (drag a box) or Lasso (drag freely).',
          'Highlight shows which points are inside. Keep In makes a new cloud from them, Keep Out from all the others, and Split makes both. The original stays in the list, hidden. Esc clears the shape; Done, or Esc again, ends the tool.',
        ],
        tip: 'The shape keeps its points when you move the view. It cuts all the way through, also behind what you see; use Brush when that is a problem.',
      },
      {
        heading: 'Brush',
        body: [
          'Press Brush and paint over points with a ball; R is its radius. Erase takes points out of the selection again. Extract makes a new cloud from the painted points, Remove makes one without them.',
        ],
      },
      {
        heading: 'Moving & Turning',
        body: [
          'Press Gizmo and drag the arrows to move (G), rotate (R) or scale (S) the selected item, along the World or the Local axes. Snap moves it in fixed steps.',
          'For exact numbers press Ctrl+T (Edit → Transform…). You can type a move and a rotation, or paste a 4×4 matrix, also one copied from CloudCompare. Apply Inverse does the opposite.',
          'To keep the new place in a saved file, see Saving Something You Moved.',
        ],
      },
      {
        heading: 'Joining & Copying',
        body: [
          'Select two or more clouds and choose Edit → Merge selected to join them into one new cloud. Edit → Duplicate makes a copy to try things on.',
        ],
      },
    ],
  },
  {
    id: 'process',
    label: 'Clean & Features',
    icon: <Filter size={14} />,
    intro: 'Thin out dense clouds, remove noise, and compute normals, shape features and your own values. The Filter, Normals, Regions and Scalar buttons open these tools in the Process & DNA panel.',
    cards: [
      {
        heading: 'Not Sure Which Numbers to Use?',
        body: [
          'Press Auto-Tune at the top of the panel. It measures how close together your points are and how rough the surface is, and fills in settings that fit.',
        ],
      },
      {
        heading: 'Fewer Points, Less Noise',
        body: [
          'Each of these makes a new cloud. The original stays in the list, hidden.',
          'Subsampling: Spatial Min-Distance keeps points at least a set distance apart (good before aligning or meshing), Random Target Count keeps as many as you ask for, and Octree Level is the fastest.',
          'SOR (Statistical Outlier): removes stray points that are much farther from their neighbors than usual.',
          'ROR (Radius Outlier): removes points with too few neighbors inside a radius.',
          'Plane / Quadric Noise Filter: fits a small surface around each point and removes points too far from it.',
          'Remove Duplicate Points: keeps one of several points in the same place.',
        ],
      },
      {
        heading: 'Normals, Features, Regions & Calculator',
        body: [
          'Normals: which way the surface faces at each point. Choose Local Plane (PCA), Quadric Height Fit or 2D Tangent Triangulation, and in Advanced how to point them all to the same side.',
          'Geometric Features: up to 17 values that describe the shape around each point, such as roughness, planarity, verticality and curvature.',
          'Regions: Connected Components splits objects that do not touch, Smooth Surface Region Growing finds flat or gently curved surfaces.',
          'Scalar: the Scalar Field Calculator makes a new value for every point from a formula, such as sqrt(X^2 + Y^2), normalize(Z) or gaussian_smooth(Intensity, 0.25).',
        ],
      },
      {
        heading: 'Pipeline: Several Steps in One Run',
        body: [
          'A recipe is a list of steps, such as Remove noise, Find ground and Save to file. Describe it in words as in the Quick Start, press Add Step to choose the steps yourself, or start from Ready-made. Your original cloud is never changed: the result is a new cloud, and one Ctrl+Z removes it.',
          'Check Settings measures your cloud and points out settings that do not fit, often with a button that corrects them.',
          'Change a setting and run again: only that step and the ones after it are computed. A green check marks results that are still valid.',
          'Steps that compare or align use the Reference cloud or Reference mesh you pick at the top.',
          `Save… keeps the recipe as a .${PIPE_EXT} file that you can use on other clouds or share.`,
        ],
        tip: 'Heights and coordinates in a recipe are real ones, as shown when you pick a point, so a recipe works on any cloud in the same coordinate system.',
      },
    ],
  },
  {
    id: 'compare',
    label: 'Align & Compare',
    icon: <GitCompareArrows size={14} />,
    intro: 'Bring scans into the same place, then measure what changed between them. Align roughly first, then let ICP do the fine part.',
    cards: [
      {
        heading: 'Step 1: Rough Alignment (Align)',
        body: [
          'With targets: open the two target lists (CSV or TXT with TargetID, X, Y, Z) and the scans. Choose Ref Targets (they stay), Aligned Targets (they move) and, in Apply To Scan, the scan that moves with them. Then press Auto-Match TargetIDs & Align. Swap Ref / Aligned turns the two around.',
          'Without targets: pick a point on each cloud that is the same spot, and press + Add Pair. With at least three pairs, Preview RMS shows how well they fit and Apply moves the cloud.',
        ],
      },
      {
        heading: 'Step 2: Fine Alignment (ICP)',
        body: [
          'Choose the Reference and the Aligned cloud (it moves) and press Run ICP & Align Cloud. The scans must already be close to each other.',
          'Lower Overlap when the scans cover only partly the same area. The chart shows how the error went down, and you can copy the 4×4 matrix.',
        ],
      },
      {
        heading: 'Step 3: Compare',
        body: [
          'C2C (cloud to cloud): the distance from each point to the nearest point of the reference, without a direction. It can also be split into dX, dY and dZ.',
          'C2M (cloud to mesh): the distance to a 3D model, with a plus or minus for the side of the surface.',
          'M3C2: the change between two scans along the direction the surface faces, together with how big a change must be to count as real (LoD95). Best for rough ground and rock.',
          'The distances are stored on the compared cloud and colored at once. Use Histogram to look at a part of them.',
        ],
      },
    ],
  },
  {
    id: 'gis',
    label: 'Terrain, GIS & Mesh',
    icon: <Mountain size={14} />,
    intro: 'Find the ground, make height maps, contours and volumes, build 3D models and find simple shapes.',
    cards: [
      {
        heading: 'Ground (CSF)',
        body: [
          'The Cloth Simulation Filter turns the scan upside down and lays a virtual cloth over it. What the cloth touches is Ground (LAS class 2), the rest, such as buildings and trees, is Off-Ground (class 1). You get both as new clouds.',
          'Choose Steep Slope, Relief / Hills or Flat Terrain. Cloth Resolution is how fine the cloth is, Class Threshold how far from it a point may be and still count as ground.',
        ],
      },
      {
        heading: 'Raster, Contours & Volume',
        body: [
          'Raster turns a cloud into a height map (DEM) with a shaded preview and contour lines. Cell Statistic picks the height of each cell: mean, minimum (DTM), maximum (DSM), median or the spread. Save the map as GeoTIFF and the contours as DXF, SHP or CSV.',
          'Volume compares two scans (Before and After), or one scan with a flat level, and gives the added, removed and net volume. Cells without points are left out, unless you choose to fill them in Empty Cell Fill.',
        ],
      },
      {
        heading: 'Mesh & Shapes',
        body: [
          'Mesh → 2.5D Delaunay joins the points with triangles; it suits terrain and other surfaces seen from one side. Max Edge leaves out long triangles over gaps.',
          'Mesh → Screened Poisson makes a smooth, closed 3D model, for objects scanned from all sides. A higher Octree Depth gives more detail.',
          'Shapes finds planes, spheres, cylinders, cones and tori (RANSAC), measures the dip of rock faces (3D Facets, with CSV export), clears clutter off a road or tunnel floor (Virtual Broom) and tells separate surfaces apart (Label Connected Surfaces).',
        ],
      },
    ],
  },
  {
    id: 'formats',
    label: 'Formats & Performance',
    icon: <HardDrive size={14} />,
    intro: 'Which files you can open and save, and how very large scans are handled.',
    cards: [
      {
        heading: 'File Formats',
        body: [
          'Point clouds, open and save: LAS and LAZ, E57 (also with several scans), PLY, PCD, and text files. Text files open from XYZ, CSV, TXT, ASC and PTS, and are saved as XYZ.',
          'Point clouds, open only: Leica PTX. Its scans are put in their right places.',
          'Meshes, open and save: OBJ, STL, PLY and GLB. glTF files can be opened.',
          'Contours and lines open from DXF and SHP. Contours are saved as DXF, SHP or CSV, height maps as GeoTIFF.',
        ],
      },
      {
        heading: 'Very Large Scans',
        body: [
          'A LAS, LAZ, E57 or PLY file that does not fit in memory is prepared on your disk first and then read in parts, so you can look at scans of hundreds of millions of points. This needs free disk space, and it takes a few minutes for the largest ones.',
          `To open a cloud faster next time, use File → Save fast-reopen cache… (.${CACHE_EXT}).`,
        ],
        tip: 'Settings → Memory & Data shows how much memory your computer and its graphics card have for this.',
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
              title="Show the five first steps again, next to the real buttons"
              onClick={() => startTutorial()}
            >
              <GraduationCap size={12} />
              <span>Tutorial</span>
            </button>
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
                          {card.steps && (
                            <ol className="help-card-p help-card-steps">
                              {card.steps.map((p) => (
                                <li key={p}>{p}</li>
                              ))}
                            </ol>
                          )}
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
                    {card.steps && (
                      <ol className="help-card-p help-card-steps">
                        {card.steps.map((p) => (
                          <li key={p}>{p}</li>
                        ))}
                      </ol>
                    )}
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
