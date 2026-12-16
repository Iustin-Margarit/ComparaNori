import React, { useEffect, useRef, useState } from 'react';
import { APP_NAME, CACHE_EXT, PROJECT_EXT } from '@shared/appIdentity';
import {
  Activity,
  BarChart3,
  BookOpen,
  Box,
  Camera,
  Clock,
  Compass,
  Copy,
  Crosshair,
  DraftingCompass,
  Eye,
  Filter,
  Focus,
  FolderOpen,
  FolderPlus,
  GitCompareArrows,
  Grid,
  HelpCircle,
  Info,
  Keyboard,
  Layers,
  LayoutGrid,
  Maximize2,
  Minimize2,
  Moon,
  Mountain,
  MousePointer2,
  Move,
  Paintbrush,
  Redo2,
  Ruler,
  Save,
  Search,
  Settings,
  Shapes,
  Sigma,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Terminal,
  Trash2,
  Undo2,
  Wrench,
} from 'lucide-react';
import type { RecentFileEntry } from '@shared/ipc';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import {
  isLightTheme,
  useUiPrefsStore,
  type WorkbenchId,
} from '@ui/stores/uiPrefsStore';
import {
  analyzeCloudDnaAction,
  captureAndSaveScreenshotAction,
  cloneSelectedCloudAction,
  createDemoMeshAction,
  fitCameraToSelectionOrAll,
  fitClipBoxToSelectionAction,
  generateSyntheticAction,
  mergeSelectedCloudsAction,
  openFilesAction,
  openRecentFileAction,
  saveSelectedAction,
  saveSelectedCnoriAction,
  setCameraStandardView,
  toggleCameraProjection,
} from '@ui/actions/workspaceActions';
import {
  newSceneAction,
  openProjectDialogAction,
  saveProjectAction,
} from '@ui/actions/projectActions';
import {
  focusDockPanel,
  openCompareOperator,
  openGisOperator,
  openProcessOperator,
} from '@ui/dockApi';
import {
  ClipBoxIcon,
  ComparaNoriMark,
  ScissorsLassoIcon,
  TransformGizmoIcon,
} from '@ui/components/ui';

export interface TitleBarProps {
  onSelectWorkbench?: (wb: WorkbenchId) => void;
  onResetLayout: () => void;
}

type MenuId = 'file' | 'edit' | 'tools' | 'process' | 'compare' | 'gis' | 'view' | 'help';

export const TitleBar: React.FC<TitleBarProps> = ({ onResetLayout }) => {
  const theme = useUiPrefsStore((s) => s.theme);
  const zenMode = useUiPrefsStore((s) => s.zenMode);
  const showPivotReticle = useUiPrefsStore((s) => s.showPivotReticle);
  const showSelectionBBox = useUiPrefsStore((s) => s.showSelectionBBox);
  const toggleDarkLight = useUiPrefsStore((s) => s.toggleDarkLight);
  const toggleZenMode = useUiPrefsStore((s) => s.toggleZenMode);
  const toggleConsoleOpen = useUiPrefsStore((s) => s.toggleConsoleOpen);
  const togglePivotReticle = useUiPrefsStore((s) => s.togglePivotReticle);
  const toggleSelectionBBox = useUiPrefsStore((s) => s.toggleSelectionBBox);
  const setSettingsOpen = useUiPrefsStore((s) => s.setSettingsOpen);
  const openSettingsTab = useUiPrefsStore((s) => s.openSettingsTab);
  const openHelp = useUiPrefsStore((s) => s.openHelp);

  const setCommandPaletteOpen = useSceneStore((s) => s.setCommandPaletteOpen);
  const edlEnabled = useSceneStore((s) => s.renderSettings.edlEnabled);
  const updateRenderSettings = useSceneStore((s) => s.updateRenderSettings);
  const selectedIds = useSceneStore((s) => s.selectedIds);
  const createGroup = useSceneStore((s) => s.createGroup);
  const removeEntities = useSceneStore((s) => s.removeEntities);
  const toggleVisibility = useSceneStore((s) => s.toggleVisibility);
  const setTransformModalOpen = useSceneStore((s) => s.setTransformModalOpen);

  const setActiveTool = useToolStore((s) => s.setActiveTool);
  const clipBoxEnabled = useToolStore((s) => s.clipBoxEnabled);
  const setClipBoxEnabled = useToolStore((s) => s.setClipBoxEnabled);

  const canUndo = useHistoryStore((s) => s.undoStack.length > 0);
  const canRedo = useHistoryStore((s) => s.redoStack.length > 0);

  const [openMenu, setOpenMenu] = useState<MenuId | null>(null);
  const [recentFiles, setRecentFiles] = useState<RecentFileEntry[]>([]);
  const barRef = useRef<HTMLDivElement | null>(null);

  const light = isLightTheme(theme);

  useEffect(() => {
    if (!openMenu) return;
    let active = true;
    if (openMenu === 'file') {
      void window.cnori
        .getRecentFiles()
        .then((list) => {
          if (active) setRecentFiles(list);
        })
        .catch(() => {
          if (active) setRecentFiles([]);
        });
    }

    const onPointerDown = (e: PointerEvent) => {
      if (barRef.current && !barRef.current.contains(e.target as Node)) {
        setOpenMenu(null);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpenMenu(null);
    };
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      active = false;
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('keydown', onKeyDown, true);
    };
  }, [openMenu]);

  const run = (fn: () => void) => {
    setOpenMenu(null);
    fn();
  };

  const renderMenuButton = (id: MenuId, label: string, content: React.ReactNode) => (
    <div key={id} className="titlebar-menu-wrap">
      <button
        type="button"
        className={`menubar-trigger${openMenu === id ? ' active' : ''}`}
        aria-haspopup="menu"
        aria-expanded={openMenu === id}
        onClick={() => setOpenMenu((cur) => (cur === id ? null : id))}
        onMouseEnter={() => {
          if (openMenu !== null && openMenu !== id) setOpenMenu(id);
        }}
      >
        {label}
      </button>
      {openMenu === id && (
        <div role="menu" className="titlebar-dropdown">
          {content}
        </div>
      )}
    </div>
  );

  return (
    <header className="titlebar" ref={barRef}>
      <div className="titlebar-left">
        <div className="titlebar-brand">
          <ComparaNoriMark size={17} />
          <span className="titlebar-brand-text">{APP_NAME}</span>
        </div>

        <div className="titlebar-sep" />

        <nav className="menubar-nav" aria-label="Application Menu Bar">
          {renderMenuButton(
            'file',
            'File',
            <>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => void newSceneAction())}>
                <span className="ui-context-icon"><Trash2 size={13} /></span>
                <span className="ui-context-label">New Empty Scene</span>
                <span className="ui-context-kbd">Ctrl+N</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => void openFilesAction())}>
                <span className="ui-context-icon"><FolderOpen size={13} /></span>
                <span className="ui-context-label">Open File or Project…</span>
                <span className="ui-context-kbd">Ctrl+O</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => void saveSelectedAction())}>
                <span className="ui-context-icon"><Save size={13} /></span>
                <span className="ui-context-label">Save / Export Standard (LAS, E57, PLY, OBJ, GLB)…</span>
                <span className="ui-context-kbd">Ctrl+S</span>
              </button>

              <div className="ui-context-sep" />
              <div className="titlebar-dropdown-heading">Whole Workspace &amp; Fast Cache</div>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => void openProjectDialogAction())}>
                <span className="ui-context-icon"><FolderOpen size={13} /></span>
                <span className="ui-context-label">Open Project (.{PROJECT_EXT})…</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => void saveProjectAction())}>
                <span className="ui-context-icon"><Save size={13} /></span>
                <span className="ui-context-label">Save Whole Project (.{PROJECT_EXT})…</span>
                <span className="ui-context-kbd">Ctrl+Shift+S</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => void saveSelectedCnoriAction())}>
                <span className="ui-context-icon"><Save size={13} /></span>
                <span className="ui-context-label">Save Fast-Reopen Cache (.{CACHE_EXT})…</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => void captureAndSaveScreenshotAction())}>
                <span className="ui-context-icon"><Camera size={13} /></span>
                <span className="ui-context-label">Render High-Res PNG…</span>
              </button>

              {recentFiles.length > 0 && (
                <>
                  <div className="ui-context-sep" />
                  <div className="titlebar-dropdown-heading">Recent Files</div>
                  {recentFiles.slice(0, 6).map((rf) => (
                    <button
                      key={rf.path}
                      type="button"
                      role="menuitem"
                      className="ui-context-item"
                      title={rf.path}
                      onClick={() => run(() => void openRecentFileAction(rf.path))}
                    >
                      <span className="ui-context-icon"><Clock size={12} /></span>
                      <span className="ui-context-label">{rf.name}</span>
                      <span className="ui-context-kbd">{rf.ext.toUpperCase()}</span>
                    </button>
                  ))}
                  <button
                    type="button"
                    role="menuitem"
                    className="ui-context-item"
                    onClick={() =>
                      run(() => {
                        void window.cnori.clearRecentFiles();
                        setRecentFiles([]);
                      })
                    }
                  >
                    <span className="ui-context-icon"><Trash2 size={12} /></span>
                    <span className="ui-context-label">Clear Recent Files</span>
                  </button>
                </>
              )}

              <div className="ui-context-sep" />
              <div className="titlebar-dropdown-heading">Synthetic Samples</div>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => void generateSyntheticAction(1_000_000))}>
                <span className="ui-context-icon"><Sparkles size={12} /></span>
                <span className="ui-context-label">1M Terrain Cloud</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => void generateSyntheticAction(10_000_000))}>
                <span className="ui-context-icon"><Sparkles size={12} /></span>
                <span className="ui-context-label">10M Stress Cloud</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => void createDemoMeshAction('icosphere'))}>
                <span className="ui-context-icon"><Box size={12} /></span>
                <span className="ui-context-label">Demo Icosphere Mesh</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => void createDemoMeshAction('plane'))}>
                <span className="ui-context-icon"><Grid size={12} /></span>
                <span className="ui-context-label">Demo Plane Mesh</span>
              </button>

              <div className="ui-context-sep" />
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setSettingsOpen(true))}>
                <span className="ui-context-icon"><Settings size={13} /></span>
                <span className="ui-context-label">Settings &amp; Themes…</span>
                <span className="ui-context-kbd">Ctrl+,</span>
              </button>
            </>
          )}

          {renderMenuButton(
            'edit',
            'Edit',
            <>
              <button type="button" role="menuitem" className="ui-context-item" disabled={!canUndo} onClick={() => run(() => useHistoryStore.getState().undo())}>
                <span className="ui-context-icon"><Undo2 size={13} /></span>
                <span className="ui-context-label">Undo</span>
                <span className="ui-context-kbd">Ctrl+Z</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" disabled={!canRedo} onClick={() => run(() => useHistoryStore.getState().redo())}>
                <span className="ui-context-icon"><Redo2 size={13} /></span>
                <span className="ui-context-label">Redo</span>
                <span className="ui-context-kbd">Ctrl+Y</span>
              </button>
              <div className="ui-context-sep" />
              <button type="button" role="menuitem" className="ui-context-item" disabled={selectedIds.length === 0} onClick={() => run(() => void cloneSelectedCloudAction())}>
                <span className="ui-context-icon"><Copy size={13} /></span>
                <span className="ui-context-label">Clone Selected Cloud</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" disabled={selectedIds.length < 2} onClick={() => run(() => void mergeSelectedCloudsAction())}>
                <span className="ui-context-icon"><Layers size={13} /></span>
                <span className="ui-context-label">Merge Selected Clouds</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" disabled={selectedIds.length === 0} onClick={() => run(() => createGroup('Group', selectedIds))}>
                <span className="ui-context-icon"><FolderPlus size={13} /></span>
                <span className="ui-context-label">Group Selected</span>
              </button>
              <div className="ui-context-sep" />
              <button type="button" role="menuitem" className="ui-context-item" disabled={selectedIds.length === 0} onClick={() => run(() => setTransformModalOpen(true))}>
                <span className="ui-context-icon"><Move size={13} /></span>
                <span className="ui-context-label">Apply 4×4 Transformation…</span>
                <span className="ui-context-kbd">Ctrl+T</span>
              </button>
              <button
                type="button"
                role="menuitem"
                className="ui-context-item"
                disabled={selectedIds.length === 0}
                onClick={() => run(() => selectedIds.forEach((id) => toggleVisibility(id)))}
              >
                <span className="ui-context-icon"><Eye size={13} /></span>
                <span className="ui-context-label">Toggle Visibility</span>
                <span className="ui-context-kbd">H</span>
              </button>
              <button
                type="button"
                role="menuitem"
                className="ui-context-item"
                disabled={selectedIds.length !== 1}
                onClick={() => run(() => window.dispatchEvent(new CustomEvent('cnori:rename-selected')))}
              >
                <span className="ui-context-icon"><Wrench size={12} /></span>
                <span className="ui-context-label">Rename Selected</span>
                <span className="ui-context-kbd">F2</span>
              </button>
              <div className="ui-context-sep" />
              <button type="button" role="menuitem" className="ui-context-item danger" disabled={selectedIds.length === 0} onClick={() => run(() => removeEntities(selectedIds))}>
                <span className="ui-context-icon"><Trash2 size={13} /></span>
                <span className="ui-context-label">Delete Selected</span>
                <span className="ui-context-kbd">Del</span>
              </button>
            </>
          )}

          {renderMenuButton(
            'tools',
            'Tools',
            <>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setActiveTool('navigate'))}>
                <span className="ui-context-icon"><MousePointer2 size={13} /></span>
                <span className="ui-context-label">Navigate / Orbit</span>
                <span className="ui-context-kbd">Esc</span>
              </button>
              <div className="ui-context-sep" />
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setActiveTool('pick-inspect'))}>
                <span className="ui-context-icon"><Crosshair size={13} /></span>
                <span className="ui-context-label">Point Picking &amp; Labels</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setActiveTool('measure-2pt'))}>
                <span className="ui-context-icon"><Ruler size={13} /></span>
                <span className="ui-context-label">2-Point 3D Distance &amp; Slope</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setActiveTool('measure-3pt'))}>
                <span className="ui-context-icon"><DraftingCompass size={13} /></span>
                <span className="ui-context-label">3-Point Angle &amp; Area</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setActiveTool('measure-polyline'))}>
                <span className="ui-context-icon"><Activity size={13} /></span>
                <span className="ui-context-label">Polyline &amp; Elevation Profile</span>
              </button>
              <div className="ui-context-sep" />
              <button
                type="button"
                role="menuitem"
                className="ui-context-item"
                onClick={() => run(() => (clipBoxEnabled ? setClipBoxEnabled(false) : fitClipBoxToSelectionAction()))}
              >
                <span className="ui-context-icon"><ClipBoxIcon size={13} /></span>
                <span className="ui-context-label">3D Clipping Box &amp; Repeat-Slice</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setActiveTool('segment-polygon'))}>
                <span className="ui-context-icon"><ScissorsLassoIcon size={13} /></span>
                <span className="ui-context-label">Interactive Scissors Segmentation</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setActiveTool('segment-brush'))}>
                <span className="ui-context-icon"><Paintbrush size={13} /></span>
                <span className="ui-context-label">3D Spherical Paint / Erase Brush</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setActiveTool('gizmo'))}>
                <span className="ui-context-icon"><TransformGizmoIcon size={13} /></span>
                <span className="ui-context-label">Interactive 3D Transform Gizmo</span>
                <span className="ui-context-kbd">G/R/S</span>
              </button>
              <div className="ui-context-sep" />
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => focusDockPanel('tools'))}>
                <span className="ui-context-icon"><Wrench size={13} /></span>
                <span className="ui-context-label">Open Interactive Tools Panel</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => focusDockPanel('scalarHistogram'))}>
                <span className="ui-context-icon"><BarChart3 size={13} /></span>
                <span className="ui-context-label">Open Scalar Histogram &amp; Filter</span>
              </button>
            </>
          )}

          {renderMenuButton(
            'process',
            'Process',
            <>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => { openProcessOperator('clean'); void analyzeCloudDnaAction(); })}>
                <span className="ui-context-icon"><Sparkles size={13} /></span>
                <span className="ui-context-label">Cloud DNA Auto-Tuner</span>
              </button>
              <div className="ui-context-sep" />
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openProcessOperator('clean'))}>
                <span className="ui-context-icon"><Filter size={13} /></span>
                <span className="ui-context-label">Subsampling &amp; Outlier Filters (SOR/ROR/Noise)</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openProcessOperator('normals'))}>
                <span className="ui-context-icon"><Compass size={13} /></span>
                <span className="ui-context-label">Normals Estimation &amp; Geometric Features (17)</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openProcessOperator('regions'))}>
                <span className="ui-context-icon"><Shapes size={13} /></span>
                <span className="ui-context-label">Connected Components &amp; Surface Region Grow</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openProcessOperator('sfcalc'))}>
                <span className="ui-context-icon"><Sigma size={13} /></span>
                <span className="ui-context-label">Scalar Field Calculator</span>
              </button>
            </>
          )}

          {renderMenuButton(
            'compare',
            'Align & Compare',
            <>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openCompareOperator('align'))}>
                <span className="ui-context-icon"><Crosshair size={13} /></span>
                <span className="ui-context-label">TargetID Auto-Match &amp; Point-Pair Align</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openCompareOperator('icp'))}>
                <span className="ui-context-icon"><GitCompareArrows size={13} /></span>
                <span className="ui-context-label">Fine Registration (ICP)</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openCompareOperator('compare'))}>
                <span className="ui-context-icon"><Ruler size={13} /></span>
                <span className="ui-context-label">Distances (C2C / Signed C2M / M3C2) &amp; Mesh</span>
              </button>
            </>
          )}

          {renderMenuButton(
            'gis',
            'GIS & Mesh',
            <>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openGisOperator('csf'))}>
                <span className="ui-context-icon"><Mountain size={13} /></span>
                <span className="ui-context-label">CSF Ground Classification</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openGisOperator('raster'))}>
                <span className="ui-context-icon"><Grid size={13} /></span>
                <span className="ui-context-label">2.5D Rasterize / DEM / GeoTIFF / Contours</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openGisOperator('volume'))}>
                <span className="ui-context-icon"><Layers size={13} /></span>
                <span className="ui-context-label">2.5D Cut / Fill / Net Volume</span>
              </button>
              <div className="ui-context-sep" />
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openGisOperator('reconstruct'))}>
                <span className="ui-context-icon"><Box size={13} /></span>
                <span className="ui-context-label">Surface Reconstruction (Delaunay / Poisson)</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openGisOperator('analytics'))}>
                <span className="ui-context-icon"><Shapes size={13} /></span>
                <span className="ui-context-label">RANSAC Shapes, 3D Facets &amp; Virtual Broom</span>
              </button>
            </>
          )}

          {renderMenuButton(
            'view',
            'View',
            <>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setCameraStandardView('iso'))}>
                <span className="ui-context-icon"><Box size={12} /></span>
                <span className="ui-context-label">Isometric View</span>
                <span className="ui-context-kbd">1</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setCameraStandardView('top'))}>
                <span className="ui-context-icon"><Box size={12} /></span>
                <span className="ui-context-label">Top View (+Z)</span>
                <span className="ui-context-kbd">2</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setCameraStandardView('front'))}>
                <span className="ui-context-icon"><Box size={12} /></span>
                <span className="ui-context-label">Front View (-Y)</span>
                <span className="ui-context-kbd">3</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setCameraStandardView('right'))}>
                <span className="ui-context-icon"><Box size={12} /></span>
                <span className="ui-context-label">Right View (+X)</span>
                <span className="ui-context-kbd">4</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setCameraStandardView('left'))}>
                <span className="ui-context-icon"><Box size={12} /></span>
                <span className="ui-context-label">Left View (-X)</span>
                <span className="ui-context-kbd">5</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => setCameraStandardView('back'))}>
                <span className="ui-context-icon"><Box size={12} /></span>
                <span className="ui-context-label">Back View (+Y)</span>
                <span className="ui-context-kbd">6</span>
              </button>
              <div className="ui-context-sep" />
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(fitCameraToSelectionOrAll)}>
                <span className="ui-context-icon"><Focus size={13} /></span>
                <span className="ui-context-label">Fit Selection / Scene</span>
                <span className="ui-context-kbd">F</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(toggleCameraProjection)}>
                <span className="ui-context-icon"><SlidersHorizontal size={13} /></span>
                <span className="ui-context-label">Toggle Perspective / Ortho</span>
                <span className="ui-context-kbd">P</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => updateRenderSettings({ edlEnabled: !edlEnabled }))}>
                <span className="ui-context-icon"><Eye size={13} /></span>
                <span className="ui-context-label">{edlEnabled ? 'Disable' : 'Enable'} Eye-Dome Lighting (EDL)</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(toggleSelectionBBox)}>
                <span className="ui-context-icon"><Box size={13} /></span>
                <span className="ui-context-label">{showSelectionBBox ? 'Hide' : 'Show'} Selection Bounding Box</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(togglePivotReticle)}>
                <span className="ui-context-icon"><Crosshair size={13} /></span>
                <span className="ui-context-label">{showPivotReticle ? 'Hide' : 'Show'} 3D Orbit Pivot Reticle</span>
              </button>
              <div className="ui-context-sep" />
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(toggleConsoleOpen)}>
                <span className="ui-context-icon"><Terminal size={13} /></span>
                <span className="ui-context-label">Toggle Console &amp; Jobs Drawer</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(toggleZenMode)}>
                <span className="ui-context-icon"><Maximize2 size={13} /></span>
                <span className="ui-context-label">{zenMode ? 'Exit' : 'Enter'} Zen Mode</span>
                <span className="ui-context-kbd">F11</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(onResetLayout)}>
                <span className="ui-context-icon"><LayoutGrid size={13} /></span>
                <span className="ui-context-label">Reset Dock Layout</span>
              </button>
            </>
          )}

          {renderMenuButton(
            'help',
            'Help',
            <>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openHelp('quickstart'))}>
                <span className="ui-context-icon"><BookOpen size={13} /></span>
                <span className="ui-context-label">User Guide</span>
                <span className="ui-context-kbd">F1</span>
              </button>
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openSettingsTab('shortcuts'))}>
                <span className="ui-context-icon"><Keyboard size={13} /></span>
                <span className="ui-context-label">Keyboard Shortcuts</span>
              </button>
              <div className="ui-context-sep" />
              <button type="button" role="menuitem" className="ui-context-item" onClick={() => run(() => openHelp('about'))}>
                <span className="ui-context-icon"><Info size={13} /></span>
                <span className="ui-context-label">About {APP_NAME}</span>
              </button>
            </>
          )}
        </nav>
      </div>

      <div className="titlebar-right">
        <button
          type="button"
          className="titlebar-cmd-pill"
          title="Open Command Palette (Ctrl+K)"
          onClick={() => setCommandPaletteOpen(true)}
        >
          <Search size={11} />
          <span className="titlebar-cmd-label">Commands</span>
          <span className="ui-kbd">Ctrl+K</span>
        </button>

        <button
          type="button"
          className={`titlebar-btn titlebar-icon-btn${zenMode ? ' active' : ''}`}
          title={zenMode ? 'Exit Zen Mode (F11)' : 'Zen Mode — Maximize 3D Viewport (F11 / Ctrl+Shift+F)'}
          aria-label="Toggle Zen Mode"
          onClick={toggleZenMode}
        >
          {zenMode ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
        </button>

        <button
          type="button"
          className="titlebar-btn titlebar-icon-btn"
          title={light ? 'Switch to Dark Theme' : 'Switch to Light Theme'}
          aria-label="Toggle Light/Dark Theme"
          onClick={toggleDarkLight}
        >
          {light ? <Moon size={13} /> : <Sun size={13} />}
        </button>

        <button
          type="button"
          className="titlebar-btn titlebar-icon-btn"
          title="User Guide & Help (F1)"
          aria-label="Open User Guide"
          onClick={() => openHelp()}
        >
          <HelpCircle size={13} />
        </button>

        <button
          type="button"
          className="titlebar-btn titlebar-icon-btn"
          title="Settings & Themes (Ctrl+,)"
          aria-label="Open Settings"
          onClick={() => setSettingsOpen(true)}
        >
          <Settings size={13} />
        </button>

        <div className="titlebar-window-spacer" aria-hidden="true" />
      </div>
    </header>
  );
};
