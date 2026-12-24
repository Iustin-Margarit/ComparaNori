import { currentUnit, shortLength } from '@shared/units';
import React, { useEffect, useMemo, useState } from 'react';
import { backdropDismissProps } from '@ui/components/ui/backdropDismiss';
import { Search } from 'lucide-react';
import { CACHE_EXT, PROJECT_EXT } from '@shared/appIdentity';
import { useLostItemsStore } from '@ui/stores/lostItems';
import { startTutorial } from '@ui/stores/tutorialStore';
import { useSceneStore } from '@ui/stores/sceneStore';
import { resolveActiveCloudTarget } from '@ui/stores/activeTarget';
import {
  focusDockPanel,
  openCompareOperator,
  openGisOperator,
  openProcessOperator,
  selectWorkbench,
} from '@ui/dockApi';
import { deleteWithFeedback, redoWithFeedback, undoWithFeedback } from '@ui/feedback';
import { useToolStore } from '@ui/stores/toolStore';
import {
  THEME_LIST,
  useUiPrefsStore,
  type WorkbenchId,
} from '@ui/stores/uiPrefsStore';
import { GEOM_FEATURE_FLAGS } from '@shared/ipc';
import { MAX_REQUEST_LENGTH, compileRequest, type RequestScene } from '@shared/assistant/compile';
import { exampleRequests } from '@shared/assistant/examples';
import { openVideoPanelAction, turnAroundAction } from '@ui/actions/flythroughActions';
import { buildFromPaletteAction, openDescribeAction, requestScene, stepList } from '@ui/actions/assistantActions';
import {
  analyzeCloudDnaAction,
  captureAndSaveScreenshotAction,
  cloneSelectedCloudAction,
  computeGeomFeaturesSelectedAction,
  createDemoMeshAction,
  estimateNormalsSelectedAction,
  executeSegmentationAction,
  extractClipBoxAction,
  extractComponentsSelectedAction,
  filterOutliersSelectedAction,
  fitCameraToSelectionOrAll,
  fitClipBoxToSelectionAction,
  generateSyntheticAction,
  mergeSelectedCloudsAction,
  openFilesAction,
  regionGrowSelectedAction,
  repeatSliceAction,
  requestViewportRemount,
  saveSelectedAction,
  saveSelectedCnoriAction,
  setCameraStandardView,
  subsampleSelectedAction,
  toggleCameraProjection,
  toggleDistinctCloudColorsAction,
} from '@ui/actions/workspaceActions';
import {
  detectRansacAction,
  reconstructDelaunayAction,
  reconstructPoissonAction,
  runCsfAction,
} from '@ui/actions/reconActions';
import {
  batchExportSelectionAction,
  newSceneAction,
  openProjectDialogAction,
  saveProjectAction,
} from '@ui/actions/projectActions';

/**
 * 10.12 P2-10: one palette entry per Operator Dock tool, so every toolbar operator (ICP, Align,
 * C2C / C2M / M3C2, Raster, Volume, SF Calc, …) is reachable from Ctrl+K with the words a user
 * would type. Each opens the operator panel; nothing runs until the user presses its button.
 */
export function buildOperatorPaletteActions(): PaletteAction[] {
  return [
    {
      id: 'op-clean',
      category: 'Operator',
      label: 'Open Clean: Subsample, SOR / ROR Outliers, Noise, Duplicates',
      keywords: 'subsampling filter outlier noise duplicate cloud dna auto-tune',
      run: () => openProcessOperator('clean'),
    },
    {
      id: 'op-normals',
      category: 'Operator',
      label: 'Open Normals & Geometric Features',
      keywords: 'normal estimation orient mst pca curvature eigen features',
      run: () => openProcessOperator('normals'),
    },
    {
      id: 'op-regions',
      category: 'Operator',
      label: 'Open Regions: Connected Components & Region Growing',
      keywords: 'segmentation clusters components region grow facade',
      run: () => openProcessOperator('regions'),
    },
    {
      id: 'op-sfcalc',
      category: 'Operator',
      label: 'Open Scalar Field Calculator',
      keywords: 'sf calc math formula expression scalar field arithmetic',
      run: () => openProcessOperator('sfcalc'),
    },
    {
      id: 'op-align',
      category: 'Operator',
      label: 'Open Align: Target Match & Point-Pair Alignment',
      keywords: 'registration coarse align point pairs horn targetid targets',
      run: () => openCompareOperator('align'),
    },
    {
      id: 'op-icp',
      category: 'Operator',
      label: 'Open ICP Fine Registration',
      keywords: 'icp registration fine align point-to-plane point-to-point iterative closest point',
      run: () => openCompareOperator('icp'),
    },
    {
      id: 'op-compare',
      category: 'Operator',
      label: 'Open Compare: C2C, C2M & M3C2 Distances',
      keywords: 'c2c c2m m3c2 cloud to cloud mesh distance deviation metrology change detection',
      run: () => openCompareOperator('compare'),
    },
    {
      id: 'op-csf',
      category: 'Operator',
      label: 'Open Ground Classification (CSF)',
      keywords: 'csf cloth simulation ground filter terrain dtm classify',
      run: () => openGisOperator('csf'),
    },
    {
      id: 'op-raster',
      category: 'Operator',
      label: 'Open Raster: DEM, Hillshade, GeoTIFF & Contours',
      keywords: 'rasterize dem dsm grid hillshade geotiff contours 2.5d',
      run: () => openGisOperator('raster'),
    },
    {
      id: 'op-volume',
      category: 'Operator',
      label: 'Open Volume: 2.5D Cut / Fill',
      keywords: 'volume cut fill earthwork stockpile difference',
      run: () => openGisOperator('volume'),
    },
    {
      id: 'op-mesh',
      category: 'Operator',
      label: 'Open Mesh: Delaunay & Poisson Reconstruction',
      keywords: 'mesh surface reconstruction delaunay poisson triangulate',
      run: () => openGisOperator('reconstruct'),
    },
    {
      id: 'op-shapes',
      category: 'Operator',
      label: 'Open Shapes: RANSAC Primitives, Facets & Virtual Broom',
      keywords: 'ransac plane sphere cylinder primitives facets dip direction broom analytics',
      run: () => openGisOperator('analytics'),
    },
  ];
}

/** The first selected visible point cloud's entity id, or null (with a warning in the log). */
function selectedCloudId(): string | null {
  const s = useSceneStore.getState();
  const target = resolveActiveCloudTarget(s.entities, s.selectedIds);
  if (!target.canRun || !target.entity) {
    s.log('warn', target.reason ?? 'Select a visible point cloud first.');
    return null;
  }
  return target.entity.id;
}

export interface PaletteAction {
  id: string;
  label: string;
  category: string;
  keywords?: string;
  shortcut?: string;
  run: () => void;
}

/**
 * Pure fuzzy/ranked filter for Command Palette (exported for unit tests).
 * Ranks exact prefix matches first, then label substring matches, then multi-token matches.
 */
export function filterPaletteActions<T extends Pick<PaletteAction, 'label' | 'category' | 'keywords'>>(
  actions: readonly T[],
  rawQuery: string
): T[] {
  const q = rawQuery.trim().toLowerCase();
  if (!q) return [...actions];
  const tokens = q.split(/\s+/).filter(Boolean);
  const scored: Array<{ item: T; score: number }> = [];

  for (const item of actions) {
    const label = item.label.toLowerCase();
    const cat = item.category.toLowerCase();
    const kw = (item.keywords ?? '').toLowerCase();
    const hay = `${cat} ${label} ${kw}`;

    if (!tokens.every((t) => hay.includes(t))) continue;

    let score = 10;
    if (label.startsWith(q)) score += 100;
    else if (label.includes(q)) score += 60;
    else if (cat.startsWith(q)) score += 40;
    else if (kw.includes(q)) score += 25;
    if (cat === 'entity') score += 5;
    scored.push({ item, score });
  }

  scored.sort((a, b) => b.score - a.score);
  return scored.map((s) => s.item);
}

/**
 * 8.2: a sentence becomes "Build Steps: …". It comes first when it holds several steps or names no
 * command, and last when a command matches too, so typing a command's name still finds the command.
 */
export function withRecipeEntry(found: readonly PaletteAction[], rawQuery: string, scene: RequestScene): PaletteAction[] {
  const text = rawQuery.trim();
  if (!/\S\s+\S/.test(text) || text.length > MAX_REQUEST_LENGTH) return [...found];
  const { steps } = compileRequest(text, scene);
  if (steps.length === 0) return [...found];
  const entry: PaletteAction = {
    id: 'recipe-from-text',
    category: 'Pipeline',
    label: `Build Steps: ${stepList(steps)}`,
    run: () => void buildFromPaletteAction(text),
  };
  return steps.length > 1 || found.length === 0 ? [entry, ...found] : [...found.slice(0, 59), entry];
}

interface CommandPaletteProps {
  onResetLayout: () => void;
  onSelectWorkbench?: (wb: WorkbenchId) => void;
}

export const CommandPalette: React.FC<CommandPaletteProps> = ({
  onResetLayout,
  onSelectWorkbench,
}) => {
  const open = useSceneStore((s) => s.commandPaletteOpen);
  const setOpen = useSceneStore((s) => s.setCommandPaletteOpen);
  const entities = useSceneStore((s) => s.entities);
  const lostIds = useLostItemsStore((s) => s.ids); // read by `requestScene`; a crash changes nothing else

  const [query, setQuery] = useState('');
  const [selectedIdx, setSelectedIdx] = useState(0);

  const actions: PaletteAction[] = useMemo(() => {
    const entityActions: PaletteAction[] = Object.values(entities)
      .filter((e) => e.kind !== 'group')
      .map((ent) => ({
        id: `entity-${ent.id}`,
        category: 'Entity',
        label: `Jump to ${ent.name}`,
        keywords: `${ent.kind} select focus`,
        run: () => {
          useSceneStore.getState().selectEntity(ent.id, false);
          fitCameraToSelectionOrAll();
        },
      }));

    const themeActions: PaletteAction[] = [
      {
        id: 'theme-flip',
        category: 'Theme',
        label: 'Toggle Dark / Light Mode',
        keywords: 'appearance dark light flip',
        run: () => useUiPrefsStore.getState().toggleDarkLight(),
      },
      ...THEME_LIST.map((t) => ({
        id: `theme-${t.id}`,
        category: 'Theme',
        label: `Switch Theme: ${t.name}`,
        keywords: `${t.isLight ? 'light' : 'dark'} ${t.description} appearance`,
        run: () => useUiPrefsStore.getState().setTheme(t.id),
      })),
    ];

    const switchWb = onSelectWorkbench ?? selectWorkbench;
    const workbenchActions: PaletteAction[] = [
      {
        id: 'wb-inspect',
        category: 'Workbench',
        label: 'Workbench: Inspect & Properties',
        run: () => switchWb('inspect'),
      },
      {
        id: 'wb-process',
        category: 'Workbench',
        label: 'Workbench: Process & Cloud DNA',
        keywords: 'filter normals regions scalar',
        run: () => switchWb('process'),
      },
      {
        id: 'wb-compare',
        category: 'Workbench',
        label: 'Workbench: Align & Compare',
        keywords: 'registration icp c2c c2m m3c2 distance',
        run: () => switchWb('compare'),
      },
      {
        id: 'wb-gis',
        category: 'Workbench',
        label: 'Workbench: GIS & Mesh',
        keywords: 'ground csf raster dem volume mesh shapes ransac',
        run: () => switchWb('gis'),
      },
    ];

    return [
      ...entityActions,
      {
        id: 'new-scene',
        category: 'File',
        label: 'New Empty Scene (Clear Workspace)',
        shortcut: 'Ctrl+N',
        keywords: 'clear reset empty project workspace',
        run: () => newSceneAction(),
      },
      {
        id: 'open-file',
        category: 'File',
        label: `Open Point Cloud / Mesh / Project (.${PROJECT_EXT})…`,
        shortcut: 'Ctrl+O',
        run: () => void openFilesAction(),
      },
      {
        id: 'save-as',
        category: 'File',
        label: 'Save / Export Selected in Standard Formats (LAS, E57, PLY, OBJ, GLB)…',
        shortcut: 'Ctrl+S',
        keywords: 'export folder batch las laz e57 ply xyz pcd obj stl glb',
        run: () => void saveSelectedAction(),
      },
      {
        id: 'batch-export',
        category: 'File',
        label: 'Batch Export Selected Folder / Items to Standard Formats…',
        keywords: 'folder group multiple export laz e57 glb cloudcompare',
        run: () => void batchExportSelectionAction(),
      },
      {
        id: 'save-project',
        category: 'File',
        label: `Save Whole Project (.${PROJECT_EXT})…`,
        shortcut: 'Ctrl+Shift+S',
        keywords: 'workspace bundle project all folders scene',
        run: () => void saveProjectAction(),
      },
      {
        id: 'open-project',
        category: 'File',
        label: `Open Project (.${PROJECT_EXT})…`,
        keywords: 'workspace bundle project scene restore',
        run: () => void openProjectDialogAction(),
      },
      {
        id: 'save-cnori',
        category: 'File',
        label: `Save Fast-Reopen Cache (.${CACHE_EXT})…`,
        run: () => void saveSelectedCnoriAction(),
      },
      {
        id: 'open-help',
        category: 'Help',
        label: 'Open User Guide',
        keywords: 'help docs documentation manual guide howto',
        shortcut: 'F1',
        run: () => useUiPrefsStore.getState().openHelp('quickstart'),
      },
      {
        id: 'open-tutorial',
        category: 'Help',
        label: 'Tutorial: The First Steps',
        keywords: 'tour introduction intro beginner new start learn help tutorial',
        run: startTutorial,
      },
      {
        id: 'open-about',
        category: 'Help',
        label: 'About & System / GPU Info',
        keywords: 'version license system cpu simd webgpu',
        run: () => useUiPrefsStore.getState().openHelp('about'),
      },
      {
        id: 'open-settings',
        category: 'Workspace',
        label: 'Open Settings (Themes, GPU, Shortcuts)',
        keywords: 'preferences theme appearance',
        shortcut: 'Ctrl+,',
        run: () => useUiPrefsStore.getState().setSettingsOpen(true),
      },
      {
        id: 'toggle-zen',
        category: 'Workspace',
        label: 'Toggle Zen Mode (Focus 3D Viewport)',
        shortcut: 'F11',
        run: () => useUiPrefsStore.getState().toggleZenMode(),
      },
      {
        id: 'toggle-console',
        category: 'Workspace',
        label: 'Toggle Console & Jobs Drawer',
        run: () => useUiPrefsStore.getState().toggleConsoleOpen(),
      },
      ...workbenchActions,
      ...buildOperatorPaletteActions(),
      {
        id: 'distinct-cloud-colors',
        category: 'View',
        label: 'Colour Clouds Differently (toggle)',
        keywords: 'distinct solid colour color compare scans alignment overlap',
        run: () => toggleDistinctCloudColorsAction(),
      },
      {
        id: 'toggle-target-labels',
        category: 'View',
        label: 'Toggle Target Labels (TargetID markers)',
        keywords: 'targetid labels ids markers control points',
        run: () => {
          const p = useUiPrefsStore.getState();
          p.setShowTargetLabels(!p.showTargetLabels);
        },
      },
      {
        id: 'toggle-color-legend',
        category: 'View',
        label: 'Toggle Color Legend (3D Scalar Bar)',
        keywords: 'color legend scalar ramp bar intensity distance heatmap',
        run: () => {
          const p = useUiPrefsStore.getState();
          p.setShowColorLegend(!p.showColorLegend);
        },
      },
      ...themeActions,
      {
        id: 'gen-1m',
        category: 'Sample',
        label: 'Generate 1M Synthetic Terrain Cloud',
        run: () => void generateSyntheticAction(1_000_000),
      },
      {
        id: 'gen-2m',
        category: 'Sample',
        label: 'Generate 2M Synthetic Point Cloud',
        run: () => void generateSyntheticAction(2_000_000),
      },
      {
        id: 'gen-10m',
        category: 'Sample',
        label: 'Generate 10M Stress Test Point Cloud',
        run: () => void generateSyntheticAction(10_000_000),
      },
      {
        id: 'undo',
        category: 'Edit',
        label: 'Undo Last Action',
        shortcut: 'Ctrl+Z',
        run: undoWithFeedback,
      },
      {
        id: 'redo',
        category: 'Edit',
        label: 'Redo Action',
        shortcut: 'Ctrl+Y',
        run: redoWithFeedback,
      },
      {
        id: 'clone',
        category: 'Cloud',
        label: 'Clone Selected Point Cloud',
        run: () => void cloneSelectedCloudAction(),
      },
      {
        id: 'merge',
        category: 'Cloud',
        label: 'Merge Selected Point Clouds (Global Shift Safe)',
        run: () => void mergeSelectedCloudsAction(),
      },
      {
        id: 'apply-transform-modal',
        category: 'Transform',
        label: 'Apply Transformation Matrix / Axis-Angle / Euler…',
        shortcut: 'Ctrl+T',
        run: () => useSceneStore.getState().setTransformModalOpen(true),
      },
      {
        id: 'create-demo-sphere-mesh',
        category: 'Mesh',
        label: 'Create Demo Icosphere Triangle Mesh',
        run: () => void createDemoMeshAction('icosphere'),
      },
      {
        id: 'create-demo-plane-mesh',
        category: 'Mesh',
        label: 'Create Demo Plane Triangle Mesh',
        run: () => void createDemoMeshAction('plane'),
      },
      {
        id: 'phase7-csf-quick',
        category: 'GIS / LiDAR',
        label: 'CSF: Classify Ground vs Off-Ground (Relief Preset)',
        run: () => {
          const c = selectedCloudId();
          if (c) void runCsfAction(c, { preset: 'relief', clothResolution: 0.5, classThreshold: 0.5 });
        },
      },
      {
        id: 'phase7-delaunay-quick',
        category: 'Reconstruct',
        label: '2.5D Delaunay Triangulation (XY Projection)',
        run: () => {
          const c = selectedCloudId();
          if (c) void reconstructDelaunayAction(c, { useBestFitPlane: false });
        },
      },
      {
        id: 'phase7-poisson-quick',
        category: 'Reconstruct',
        label: 'Screened Poisson Surface Reconstruction (Depth 6)',
        run: () => {
          const c = selectedCloudId();
          if (c) void reconstructPoissonAction(c, { octreeDepth: 6 });
        },
      },
      {
        id: 'phase7-ransac-quick',
        category: 'Analytics',
        label: 'RANSAC Primitive Detection (Planes, Spheres, Cylinders)',
        run: () => {
          const c = selectedCloudId();
          if (c) void detectRansacAction(c, { detectPlanes: true, detectSpheres: true, detectCylinders: true });
        },
      },
      {
        id: 'group',
        category: 'Scene',
        label: 'Create Scene Group from Selection',
        run: () => {
          const s = useSceneStore.getState();
          s.createGroup('Group', s.selectedIds);
        },
      },
      {
        id: 'delete',
        category: 'Scene',
        label: 'Delete Selected Entities',
        shortcut: 'Del',
        run: () => {
          const s = useSceneStore.getState();
          deleteWithFeedback(s.selectedIds);
        },
      },
      {
        id: 'fit-view',
        category: 'Camera',
        label: 'Fit Camera to Selection / Scene',
        shortcut: 'F',
        run: () => fitCameraToSelectionOrAll(),
      },
      {
        id: 'view-iso',
        category: 'Camera',
        label: 'Camera View: Isometric',
        shortcut: '1',
        run: () => setCameraStandardView('iso'),
      },
      {
        id: 'view-top',
        category: 'Camera',
        label: 'Camera View: Top (+Z)',
        shortcut: '2',
        run: () => setCameraStandardView('top'),
      },
      {
        id: 'view-front',
        category: 'Camera',
        label: 'Camera View: Front',
        shortcut: '3',
        run: () => setCameraStandardView('front'),
      },
      {
        id: 'view-right',
        category: 'Camera',
        label: 'Camera View: Right',
        shortcut: '4',
        run: () => setCameraStandardView('right'),
      },
      {
        id: 'view-left',
        category: 'Camera',
        label: 'Camera View: Left',
        shortcut: '5',
        run: () => setCameraStandardView('left'),
      },
      {
        id: 'view-back',
        category: 'Camera',
        label: 'Camera View: Back',
        shortcut: '6',
        run: () => setCameraStandardView('back'),
      },
      {
        id: 'toggle-proj',
        category: 'Camera',
        label: 'Toggle Perspective / Orthographic Projection',
        shortcut: 'P',
        run: () => toggleCameraProjection(),
      },
      {
        id: 'toggle-edl',
        category: 'Render',
        label: 'Toggle Eye-Dome Lighting (EDL)',
        run: () => {
          const s = useSceneStore.getState();
          s.updateRenderSettings({ edlEnabled: !s.renderSettings.edlEnabled });
        },
      },
      {
        id: 'backend-webgpu-hqs',
        category: 'Render',
        label: 'Renderer: WebGPU Compute HQS',
        run: () => {
          const s = useSceneStore.getState();
          s.updateRenderSettings({ rasterizerMode: 'webgpu-hqs' });
          if (s.preferredBackend !== 'webgpu') {
            s.setPreferredBackend('webgpu');
            requestViewportRemount();
          }
        },
      },
      {
        id: 'backend-webgpu-fast',
        category: 'Render',
        label: 'Renderer: WebGPU Compute Fast Atomic',
        run: () => {
          const s = useSceneStore.getState();
          s.updateRenderSettings({ rasterizerMode: 'webgpu-fast' });
          if (s.preferredBackend !== 'webgpu') {
            s.setPreferredBackend('webgpu');
            requestViewportRemount();
          }
        },
      },
      {
        id: 'backend-webgl2',
        category: 'Render',
        label: 'Renderer: WebGL 2 Compatibility Fallback',
        run: () => {
          const s = useSceneStore.getState();
          s.updateRenderSettings({ rasterizerMode: 'webgl2' });
          if (s.preferredBackend !== 'webgl2') {
            s.setPreferredBackend('webgl2');
            requestViewportRemount();
          }
        },
      },
      {
        id: 'open-interactive-tools',
        category: 'Workspace',
        label: 'Open Interactive Tools (Annotations, Slice, CSV Export)',
        keywords: 'tools annotations csv export repeat slice clip segment measure profile details',
        run: () => focusDockPanel('tools'),
      },
      {
        id: 'open-pipeline',
        category: 'Workspace',
        label: 'Open Pipeline (Describe What to Do, or Line Up Steps)',
        keywords: 'ai assistant ask describe words sentence natural language pipeline recipe workflow batch chain steps automate preset template cnori-pipe',
        run: openDescribeAction,
      },
      {
        id: 'open-scalar-histogram',
        category: 'Workspace',
        label: 'Open Scalar Histogram & Range Filter',
        keywords: 'scalar histogram distribution range filter lut color ramp',
        run: () => focusDockPanel('scalarHistogram'),
      },
      {
        id: 'reset-layout',
        category: 'Workspace',
        label: 'Reset Dockview Workspace Layout',
        run: onResetLayout,
      },
      {
        id: 'tool-pick',
        category: 'Tools',
        label: 'Tool: Precision Point Inspector & Labeler',
        run: () => useToolStore.getState().setActiveTool('pick-inspect'),
      },
      {
        id: 'tool-dist',
        category: 'Tools',
        label: 'Tool: 2-Point 3D Distance & Slope Measurement',
        run: () => useToolStore.getState().setActiveTool('measure-2pt'),
      },
      {
        id: 'tool-angle',
        category: 'Tools',
        label: 'Tool: 3-Point Angle & Triangle Area',
        run: () => useToolStore.getState().setActiveTool('measure-3pt'),
      },
      {
        id: 'tool-profile',
        category: 'Tools',
        label: 'Tool: Polyline & 2D Elevation Profile',
        run: () => useToolStore.getState().setActiveTool('measure-polyline'),
      },
      {
        id: 'tool-clipbox',
        category: 'Tools',
        label: 'Tool: Enable & Fit 3D Clipping Box',
        run: () => fitClipBoxToSelectionAction(),
      },
      {
        id: 'tool-clip-extract',
        category: 'Tools',
        label: 'Tool: Extract Clipping Box Inside Slice',
        run: () => void extractClipBoxAction(false),
      },
      {
        id: 'tool-repeat-slice',
        category: 'Tools',
        label: 'Tool: Repeat-Slice Batch Extractor (+ Contours)',
        run: () => void repeatSliceAction(),
      },
      {
        id: 'tool-scissors',
        category: 'Tools',
        label: 'Tool: Polygon Scissors Segmentation (SIMD)',
        run: () => useToolStore.getState().setActiveTool('segment-polygon'),
      },
      {
        id: 'tool-lasso',
        category: 'Tools',
        label: 'Tool: Freehand Lasso Segmentation (SIMD)',
        run: () => useToolStore.getState().setActiveTool('segment-lasso'),
      },
      {
        id: 'tool-brush',
        category: 'Tools',
        label: 'Tool: 3D Sphere Brush Segmentation (SIMD)',
        run: () => useToolStore.getState().setActiveTool('segment-brush'),
      },
      {
        id: 'tool-seg-split',
        category: 'Tools',
        label: 'Tool: Execute Segmentation Split (In & Out)',
        run: () => void executeSegmentationAction('split'),
      },
      {
        id: 'tool-gizmo',
        category: 'Tools',
        label: 'Tool: Interactive 3D Transform Gizmo (G/R/S)',
        run: () => useToolStore.getState().setActiveTool('gizmo'),
      },
      {
        id: 'tool-screenshot',
        category: 'Export',
        label: 'Export: High-Res Viewport Render (1x/2x/4x PNG)',
        run: () => void captureAndSaveScreenshotAction(),
      },
      {
        id: 'video-panel',
        category: 'Export',
        label: 'Export: Make a Video or Image Sequence (Camera Flythrough, Animation, Movie)',
        run: openVideoPanelAction,
      },
      {
        id: 'video-circle',
        category: 'Export',
        label: 'Video: Turn Around the Scene (Full Circle, Turntable)',
        run: () => {
          openVideoPanelAction();
          turnAroundAction();
        },
      },
      {
        id: 'p5-dna',
        category: 'Process',
        label: 'Cloud DNA: Analyze Spacing, Density & Suggest Optimal Parameters',
        run: () => void analyzeCloudDnaAction(),
      },
      {
        id: 'p5-sub-spatial',
        category: 'Process',
        label: `Subsample: Spatial Minimum-Distance (0.05 ${currentUnit()})`,
        run: () => void subsampleSelectedAction({ mode: 'spatial', minDistance: 0.05 }),
      },
      {
        id: 'p5-sor',
        category: 'Filter',
        label: 'Filter: SOR Statistical Outlier Removal (k=6, 1.5 sigma)',
        run: () => void filterOutliersSelectedAction({ method: 'sor', k: 6, nSigma: 1.5 }),
      },
      {
        id: 'p5-ror',
        category: 'Filter',
        label: `Filter: ROR Radius Outlier Removal (r=0.25 ${currentUnit()}, min=4)`,
        run: () => void filterOutliersSelectedAction({ method: 'ror', radius: 0.25, minNeighbors: 4 }),
      },
      {
        id: 'p5-noise',
        category: 'Filter',
        label: 'Filter: Local Plane-Fitting Noise Filter',
        run: () => void filterOutliersSelectedAction({ method: 'noise', radius: 0.25, relativeError: true, maxError: 1.0 }),
      },
      {
        id: 'p5-dedup',
        category: 'Filter',
        label: `Filter: Remove Duplicate Points (eps=${shortLength(0.001)})`,
        run: () => void filterOutliersSelectedAction({ method: 'duplicates', epsilon: 0.001 }),
      },
      {
        id: 'p5-normals',
        category: 'Geometry',
        label: 'Normals: Estimate (AVX2 PCA) + MST Orient + Dip/HSV',
        run: () => void estimateNormalsSelectedAction({ model: 'plane', radius: 0.35, orient: 'mst', convertToDipHsv: true }),
      },
      {
        id: 'p5-geom',
        category: 'Geometry',
        label: 'Geometric Features: Compute All 17 Multi-Scale Eigen Features',
        run: () => void computeGeomFeaturesSelectedAction(0.5, GEOM_FEATURE_FLAGS.ALL),
      },
      {
        id: 'p5-cc',
        category: 'Segment',
        label: 'Connected Components: Label & Auto-Color Voxel Clusters',
        run: () => void extractComponentsSelectedAction({ voxelSize: 0.25, minPoints: 50, autoColor: true }),
      },
      {
        id: 'p5-rg',
        category: 'Segment',
        label: 'Region Grow: Extract Smooth Surfaces / Facades',
        run: () => void regionGrowSelectedAction({ searchRadius: 0.35, maxPlaneDist: 0.08, normalAngleDeg: 15, minPoints: 100, autoColor: true }),
      },
    ];
  }, [entities, onResetLayout, onSelectWorkbench]);

  const filtered = useMemo(
    () => withRecipeEntry(filterPaletteActions(actions, query), query, requestScene(entities)),
    [actions, query, entities, lostIds]
  );

  const examples = useMemo(() => exampleRequests(requestScene(entities), 2), [entities, lostIds]);

  useEffect(() => {
    setSelectedIdx(0);
  }, [query, open]);

  if (!open) return null;

  const execute = (action: PaletteAction | undefined) => {
    if (!action) return;
    setOpen(false);
    setQuery('');
    action.run();
  };

  return (
    <div
      className="palette-backdrop"
      {...backdropDismissProps(() => {
        setOpen(false);
        setQuery('');
      })}
    >
      <div className="palette-modal fui-reticle" onClick={(e) => e.stopPropagation()}>
        <div className="palette-search-wrap">
          <Search size={14} style={{ color: 'var(--accent)', flexShrink: 0 }} />
          <input
            className="palette-input"
            autoFocus
            placeholder="Find a command, or say what to do in your own words"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                setOpen(false);
                setQuery('');
              } else if (e.key === 'ArrowDown') {
                e.preventDefault();
                setSelectedIdx((i) => Math.min(filtered.length - 1, i + 1));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setSelectedIdx((i) => Math.max(0, i - 1));
              } else if (e.key === 'Enter') {
                e.preventDefault();
                execute(filtered[selectedIdx]);
              }
            }}
          />
          <span className="ui-kbd">Esc</span>
        </div>

        {query === '' && (
          <div className="palette-examples">
            <span className="palette-examples-title">Or say what to do:</span>
            {examples.map((t) => (
              <button
                key={t}
                type="button"
                className="say-chip"
                onClick={() => {
                  setOpen(false);
                  void buildFromPaletteAction(t);
                }}
              >
                {t}
              </button>
            ))}
          </div>
        )}

        <div className="palette-list">
          {filtered.length === 0 ? (
            <div className="empty-hint">
              No matching commands, items or themes. To describe a task, name what to do, for example “{examples[0]}”.
            </div>
          ) : (
            filtered.slice(0, 60).map((a, idx) => (
              <div
                key={a.id}
                className={`palette-item${idx === selectedIdx ? ' active' : ''}`}
                onMouseEnter={() => setSelectedIdx(idx)}
                onClick={() => execute(a)}
              >
                <span className="palette-cat">{a.category}</span>
                <span className="palette-label truncate">{a.label}</span>
                {a.shortcut && <kbd className="palette-kbd">{a.shortcut}</kbd>}
              </div>
            ))
          )}
        </div>

        <div className="palette-footer">
          <span>{filtered.length} result{filtered.length === 1 ? '' : 's'}</span>
          <span>↑↓ Navigate · Enter Run · Esc Close</span>
        </div>
      </div>
    </div>
  );
};
