import React from 'react';
import {
  Activity,
  BarChart3,
  Box,
  Camera,
  Combine,
  Compass,
  Copy,
  Crosshair,
  DraftingCompass,
  Filter,
  FolderOpen,
  GitCompareArrows,
  Grid,
  Layers,
  Mountain,
  MousePointer2,
  Paintbrush,
  Redo2,
  Ruler,
  Save,
  Shapes,
  Sigma,
  Sparkles,
  Trash2,
  Undo2,
  Video,
  Workflow,
  Wrench,
} from 'lucide-react';
import { openDescribeAction } from '@ui/actions/assistantActions';
import { openVideoPanelAction } from '@ui/actions/flythroughActions';
import { deleteWithFeedback, redoWithFeedback, undoWithFeedback } from '@ui/feedback';
import { useHistoryStore } from '@ui/stores/historyStore';
import { collectSaveableEntityIds, useSceneStore } from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import {
  captureAndSaveScreenshotAction,
  cloneSelectedCloudAction,
  fitClipBoxToSelectionAction,
  mergeSelectedCloudsAction,
  openFilesAction,
  saveSelectedAction,
} from '@ui/actions/workspaceActions';
import {
  focusDockPanel,
  openCompareOperator,
  openGisOperator,
  openProcessOperator,
  useDockVisibilityStore,
} from '@ui/dockApi';
import {
  ClipBoxIcon,
  ScissorsLassoIcon,
  TransformGizmoIcon,
} from '@ui/components/ui';

/**
 * Heavy-Duty Docked Engineering Action & Algorithm Toolbar (CloudCompare / Cyclone 3DR style).
 * Physically docked directly beneath the Menu Bar so every major I/O, interactive, processing,
 * registration, comparison, GIS, and reconstruction instrument is 1 click away with zero canvas overlap.
 */
export const MainToolbar: React.FC = () => {
  const entities = useSceneStore((s) => s.entities);
  const selectedIds = useSceneStore((s) => s.selectedIds);

  const canUndo = useHistoryStore((s) => s.undoStack.length > 0);
  const canRedo = useHistoryStore((s) => s.redoStack.length > 0);
  const topUndoLabel = useHistoryStore((s) =>
    s.undoStack.length > 0 ? s.undoStack[s.undoStack.length - 1].label : ''
  );
  const topRedoLabel = useHistoryStore((s) =>
    s.redoStack.length > 0 ? s.redoStack[s.redoStack.length - 1].label : ''
  );

  const activeTool = useToolStore((s) => s.activeTool);
  const setActiveTool = useToolStore((s) => s.setActiveTool);
  const clipBoxEnabled = useToolStore((s) => s.clipBoxEnabled);
  const setClipBoxEnabled = useToolStore((s) => s.setClipBoxEnabled);

  const storedWorkbench = useUiPrefsStore((s) => s.activeWorkbench);
  // 10.12 P3: light an operator only while its panel is on screen.
  const workbenchVisible = useDockVisibilityStore((s) => !!s.visible.workbench);
  const toolsVisible = useDockVisibilityStore((s) => !!s.visible.tools);
  const histogramVisible = useDockVisibilityStore((s) => !!s.visible.scalarHistogram);
  const videoVisible = useDockVisibilityStore((s) => !!s.visible.video);
  const pipelineVisible = useDockVisibilityStore((s) => !!s.visible.pipeline);
  const activeWorkbench = workbenchVisible ? storedWorkbench : null;
  const processTab = useUiPrefsStore((s) => s.processTab);
  const compareTab = useUiPrefsStore((s) => s.compareTab);
  const gisTab = useUiPrefsStore((s) => s.gisTab);
  const zenMode = useUiPrefsStore((s) => s.zenMode);

  if (zenMode) return null;

  const selectedCloudCount = selectedIds.filter((id) => entities[id]?.kind === 'pointcloud').length;
  const selectedSaveableCount = collectSaveableEntityIds(entities, selectedIds).length;
  const hasSelection = selectedIds.length > 0;

  const toggleTool = (mode: typeof activeTool) =>
    setActiveTool(activeTool === mode ? 'navigate' : mode);

  const isSegPoly =
    activeTool === 'segment-polygon' ||
    activeTool === 'segment-rect' ||
    activeTool === 'segment-lasso';

  return (
    <div className="main-toolbar" role="toolbar" aria-label="Main Engineering Toolbar">
      {/* Bay 1: File, History & DB */}
      <div className="tb-group cat-file">
        <button type="button" className="tb-btn" data-guide="open" title="Open Point Cloud / Mesh / GIS (Ctrl+O)" onClick={() => void openFilesAction()}>
          <FolderOpen size={14} />
          <span className="tb-lbl">Open</span>
        </button>
        <button
          type="button"
          className="tb-btn"
          disabled={selectedSaveableCount === 0}
          title={
            selectedSaveableCount === 0
              ? 'Save: select a point cloud or mesh in the DB Tree first'
              : selectedSaveableCount > 1
              ? `Export ${selectedSaveableCount} selected items to a folder in standard formats (Ctrl+S)`
              : 'Save selection in standard formats: LAS/LAZ, E57, PLY, XYZ, PCD / OBJ, STL, GLB (Ctrl+S)'
          }
          onClick={() => void saveSelectedAction()}
        >
          <Save size={14} />
          <span className="tb-lbl">Save</span>
        </button>
        <button
          type="button"
          className="tb-btn tb-icon-only"
          disabled={!canUndo}
          title={canUndo ? `Undo: ${topUndoLabel} (Ctrl+Z)` : 'Nothing to undo'}
          aria-label="Undo"
          onClick={undoWithFeedback}
        >
          <Undo2 size={13} />
        </button>
        <button
          type="button"
          className="tb-btn tb-icon-only"
          disabled={!canRedo}
          title={canRedo ? `Redo: ${topRedoLabel} (Ctrl+Y)` : 'Nothing to redo'}
          aria-label="Redo"
          onClick={redoWithFeedback}
        >
          <Redo2 size={13} />
        </button>
        <button type="button" className="tb-btn tb-icon-only" disabled={selectedCloudCount === 0} title={selectedCloudCount === 0 ? 'Duplicate: select a point cloud first' : 'Duplicate the selected point cloud'} aria-label="Clone Cloud" onClick={() => void cloneSelectedCloudAction()}>
          <Copy size={13} />
        </button>
        <button type="button" className="tb-btn tb-icon-only" disabled={selectedCloudCount < 2} title={selectedCloudCount < 2 ? 'Merge: select two or more point clouds first' : `Merge the ${selectedCloudCount} selected point clouds`} aria-label="Merge Clouds" onClick={() => void mergeSelectedCloudsAction()}>
          <Combine size={13} />
        </button>
        <button type="button" className="tb-btn tb-icon-only danger" disabled={!hasSelection} title={hasSelection ? 'Delete the selected items (Del)' : 'Delete: select something first'} aria-label="Delete Selected" onClick={() => deleteWithFeedback(selectedIds)}>
          <Trash2 size={13} />
        </button>
      </div>

      <div className="tb-sep" />

      {/* Bay 2: Interactive Viewport Metrology & Segmentation */}
      <div className="tb-group">
        <button type="button" className={`tb-btn cat-measure${activeTool === 'navigate' ? ' active' : ''}`} title="Navigate — Orbit / Pan / Fly (Esc)" onClick={() => setActiveTool('navigate')}>
          <MousePointer2 size={14} />
          <span className="tb-lbl">Orbit</span>
        </button>
        <button type="button" className={`tb-btn cat-measure${activeTool === 'pick-inspect' ? ' active' : ''}`} title="Point Picking & Labels (Global XYZ / Scalar)" onClick={() => toggleTool('pick-inspect')}>
          <Crosshair size={14} />
          <span className="tb-lbl">Pick</span>
        </button>
        <button type="button" className={`tb-btn cat-measure${activeTool === 'measure-2pt' ? ' active' : ''}`} title="2-Point 3D Distance & Slope" onClick={() => toggleTool('measure-2pt')}>
          <Ruler size={14} />
          <span className="tb-lbl">Measure</span>
        </button>
        <button type="button" className={`tb-btn cat-measure${activeTool === 'measure-3pt' ? ' active' : ''}`} title="3-Point Angle & Triangle Area" onClick={() => toggleTool('measure-3pt')}>
          <DraftingCompass size={14} />
          <span className="tb-lbl">Angle</span>
        </button>
        <button type="button" className={`tb-btn cat-measure${activeTool === 'measure-polyline' ? ' active' : ''}`} title="Polyline & 2D Elevation Profile" onClick={() => toggleTool('measure-polyline')}>
          <Activity size={14} />
          <span className="tb-lbl">Profile</span>
        </button>
        <button
          type="button"
          className={`tb-btn cat-edit${clipBoxEnabled ? ' active' : ''}`}
          title="3D Oriented Clipping Box & Repeat-Slice"
          onClick={() => (clipBoxEnabled ? setClipBoxEnabled(false) : fitClipBoxToSelectionAction())}
        >
          <ClipBoxIcon size={14} />
          <span className="tb-lbl">Clip</span>
        </button>
        <button
          type="button"
          className={`tb-btn cat-edit${isSegPoly ? ' active' : ''}`}
          title="Interactive Scissors Segmentation (Polygon / Rect / Lasso)"
          onClick={() => setActiveTool(isSegPoly ? 'navigate' : 'segment-polygon')}
        >
          <ScissorsLassoIcon size={14} />
          <span className="tb-lbl">Segment</span>
        </button>
        <button type="button" className={`tb-btn cat-edit${activeTool === 'segment-brush' ? ' active' : ''}`} title="3D Spherical Paint / Erase Brush" onClick={() => toggleTool('segment-brush')}>
          <Paintbrush size={14} />
          <span className="tb-lbl">Brush</span>
        </button>
        <button type="button" className={`tb-btn cat-edit${activeTool === 'gizmo' ? ' active' : ''}`} title="Interactive 3D Transform Gizmo (G/R/S)" onClick={() => toggleTool('gizmo')}>
          <TransformGizmoIcon size={14} />
          <span className="tb-lbl">Gizmo</span>
        </button>
      </div>

      <div className="tb-sep" />

      {/* Bay 3: Point Cloud Processing & DNA */}
      <div className="tb-group cat-process">
        <button
          type="button"
          className={`tb-btn${activeWorkbench === 'process' && processTab === 'clean' ? ' active' : ''}`}
          title="Subsampling, SOR/ROR Outlier & Noise Filtering + Cloud DNA Auto-Tuner"
          onClick={() => openProcessOperator('clean')}
        >
          <Filter size={14} />
          <span className="tb-lbl">Filter</span>
        </button>
        <button
          type="button"
          className={`tb-btn${activeWorkbench === 'process' && processTab === 'normals' ? ' active' : ''}`}
          title="Normals Estimation (AVX2 3×3 / MST) & 17 Multi-Scale Geometric Features"
          onClick={() => openProcessOperator('normals')}
        >
          <Compass size={14} />
          <span className="tb-lbl">Normals</span>
        </button>
        <button
          type="button"
          className={`tb-btn${activeWorkbench === 'process' && processTab === 'regions' ? ' active' : ''}`}
          title="Connected Components & Smooth Surface Region Growing"
          onClick={() => openProcessOperator('regions')}
        >
          <Sparkles size={14} />
          <span className="tb-lbl">Regions</span>
        </button>
        <button
          type="button"
          className={`tb-btn${activeWorkbench === 'process' && processTab === 'sfcalc' ? ' active' : ''}`}
          title="Scalar Field Math Calculator"
          onClick={() => openProcessOperator('sfcalc')}
        >
          <Sigma size={14} />
          <span className="tb-lbl">Scalar</span>
        </button>
      </div>

      <div className="tb-sep" />

      {/* Bay 4: Registration & Metrology Comparison */}
      <div className="tb-group cat-compare">
        <button
          type="button"
          className={`tb-btn${activeWorkbench === 'compare' && compareTab === 'align' ? ' active' : ''}`}
          title="TargetID Auto-Match & Point-Pair Horn Alignment"
          onClick={() => openCompareOperator('align')}
        >
          <Crosshair size={14} />
          <span className="tb-lbl">Align</span>
        </button>
        <button
          type="button"
          className={`tb-btn${activeWorkbench === 'compare' && compareTab === 'icp' ? ' active' : ''}`}
          title="Fine Registration (Point-to-Plane / Point-to-Point ICP)"
          onClick={() => openCompareOperator('icp')}
        >
          <GitCompareArrows size={14} />
          <span className="tb-lbl">ICP</span>
        </button>
        <button
          type="button"
          className={`tb-btn${activeWorkbench === 'compare' && compareTab === 'compare' ? ' active' : ''}`}
          title="Metrology Comparison (C2C, Signed C2M, M3C2) & Mesh Studio"
          onClick={() => openCompareOperator('compare')}
        >
          <Layers size={14} />
          <span className="tb-lbl">Compare</span>
        </button>
      </div>

      <div className="tb-sep" />

      {/* Bay 5: GIS, Surface Reconstruction & Shape Analytics */}
      <div className="tb-group cat-gis">
        <button
          type="button"
          className={`tb-btn${activeWorkbench === 'gis' && gisTab === 'csf' ? ' active' : ''}`}
          title="Ground Classification — Cloth Simulation Filter (CSF)"
          onClick={() => openGisOperator('csf')}
        >
          <Mountain size={14} />
          <span className="tb-lbl">Ground</span>
        </button>
        <button
          type="button"
          className={`tb-btn${activeWorkbench === 'gis' && gisTab === 'raster' ? ' active' : ''}`}
          title="2.5D Rasterize / DEM / Hillshade / GeoTIFF & Contours"
          onClick={() => openGisOperator('raster')}
        >
          <Grid size={14} />
          <span className="tb-lbl">Raster</span>
        </button>
        <button
          type="button"
          className={`tb-btn${activeWorkbench === 'gis' && gisTab === 'volume' ? ' active' : ''}`}
          title="2.5D Cut / Fill / Net Volume Calculation"
          onClick={() => openGisOperator('volume')}
        >
          <Box size={14} />
          <span className="tb-lbl">Volume</span>
        </button>
        <button
          type="button"
          className={`tb-btn${activeWorkbench === 'gis' && gisTab === 'reconstruct' ? ' active' : ''}`}
          title="Surface Reconstruction (2.5D Delaunay & Screened Poisson)"
          onClick={() => openGisOperator('reconstruct')}
        >
          <Shapes size={14} />
          <span className="tb-lbl">Mesh</span>
        </button>
        <button
          type="button"
          className={`tb-btn${activeWorkbench === 'gis' && gisTab === 'analytics' ? ' active' : ''}`}
          title="RANSAC Primitive Shapes, 3D Facets (Dip/Dir) & Virtual Broom"
          onClick={() => openGisOperator('analytics')}
        >
          <Sparkles size={14} />
          <span className="tb-lbl">Shapes</span>
        </button>
      </div>

      <div className="tb-sep" />

      {/* Bay 6: Auxiliary Panels & Render Export */}
      <div className="tb-group cat-util">
        <button type="button" className={`tb-btn${pipelineVisible ? ' active' : ''}`} data-guide="pipeline" title="Pipeline: Describe What You Want in Your Own Words, or Line Up Steps" onClick={openDescribeAction}>
          <Workflow size={14} />
          <span className="tb-lbl">Pipeline</span>
        </button>
        <button type="button" className={`tb-btn${histogramVisible ? ' active' : ''}`} title="Open Scalar Histogram & Range Filter" onClick={() => focusDockPanel('scalarHistogram')}>
          <BarChart3 size={14} />
          <span className="tb-lbl">Histogram</span>
        </button>
        <button type="button" className={`tb-btn${toolsVisible ? ' active' : ''}`} title="Open Interactive Tools (Annotations, CSV Export, Repeat-Slice)" onClick={() => focusDockPanel('tools')}>
          <Wrench size={14} />
          <span className="tb-lbl">Tools</span>
        </button>
        <button type="button" className="tb-btn" title="High-Res Screenshot Export (1×/2×/4× PNG)" onClick={() => void captureAndSaveScreenshotAction()}>
          <Camera size={14} />
          <span className="tb-lbl">Capture</span>
        </button>
        <button type="button" className={`tb-btn${videoVisible ? ' active' : ''}`} title="Make a Video: the Camera Flies Through the Views You Pick" onClick={openVideoPanelAction}>
          <Video size={14} />
          <span className="tb-lbl">Video</span>
        </button>
      </div>
    </div>
  );
};
