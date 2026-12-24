import React, { useCallback, useState } from 'react';
import { APP_NAME, CACHE_EXT, PROJECT_EXT } from '@shared/appIdentity';
import {
  Activity,
  BarChart3,
  BookOpen,
  Box,
  Camera,
  Clock,
  Combine,
  Compass,
  Copy,
  Crosshair,
  DatabaseZap,
  DraftingCompass,
  Eye,
  FilePlus2,
  Filter,
  Focus,
  FolderOpen,
  GraduationCap,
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
  Package,
  PackageOpen,
  Paintbrush,
  Pencil,
  Redo2,
  Ruler,
  Save,
  Search,
  Settings,
  Shapes,
  Sigma,
  Sparkles,
  SquareDashed,
  Sun,
  Terminal,
  Trash2,
  Undo2,
  Video,
  Workflow,
  Wrench,
} from 'lucide-react';
import { openDescribeAction } from '@ui/actions/assistantActions';
import { openVideoPanelAction } from '@ui/actions/flythroughActions';
import type { RecentFileEntry } from '@shared/ipc';
import { deleteWithFeedback, redoWithFeedback, undoWithFeedback } from '@ui/feedback';
import { useHistoryStore } from '@ui/stores/historyStore';
import { useSceneStore } from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import { startTutorial } from '@ui/stores/tutorialStore';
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
  MenuBar,
  MeshTriangleIcon,
  PointCloudIcon,
  ScissorsLassoIcon,
  TransformGizmoIcon,
  ViewFaceIcon,
  type MenuDef,
  type MenuEntry,
} from '@ui/components/ui';

export interface TitleBarProps {
  onSelectWorkbench?: (wb: WorkbenchId) => void;
  onResetLayout: () => void;
}

export const TitleBar: React.FC<TitleBarProps> = ({ onResetLayout }) => {
  const theme = useUiPrefsStore((s) => s.theme);
  const zenMode = useUiPrefsStore((s) => s.zenMode);
  const consoleOpen = useUiPrefsStore((s) => s.consoleOpen);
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
  const projection = useSceneStore((s) => s.projection);
  const updateRenderSettings = useSceneStore((s) => s.updateRenderSettings);
  const selectedIds = useSceneStore((s) => s.selectedIds);
  const createGroup = useSceneStore((s) => s.createGroup);
  const toggleVisibility = useSceneStore((s) => s.toggleVisibility);
  const setTransformModalOpen = useSceneStore((s) => s.setTransformModalOpen);

  const activeTool = useToolStore((s) => s.activeTool);
  const setActiveTool = useToolStore((s) => s.setActiveTool);
  const clipBoxEnabled = useToolStore((s) => s.clipBoxEnabled);
  const setClipBoxEnabled = useToolStore((s) => s.setClipBoxEnabled);

  const undoLabel = useHistoryStore((s) => s.undoStack[s.undoStack.length - 1]?.label);
  const redoLabel = useHistoryStore((s) => s.redoStack[s.redoStack.length - 1]?.label);

  const [recentFiles, setRecentFiles] = useState<RecentFileEntry[]>([]);

  const light = isLightTheme(theme);
  const none = selectedIds.length === 0;

  const onMenuOpen = useCallback((id: string) => {
    if (id !== 'file') return;
    window.cnori
      .getRecentFiles()
      .then(setRecentFiles)
      .catch(() => setRecentFiles([]));
  }, []);

  const recentItems: MenuEntry[] =
    recentFiles.length === 0
      ? [{ kind: 'item', id: 'recent-none', label: 'No recent files', disabled: true, run: () => {} }]
      : [
          ...recentFiles.slice(0, 8).map(
            (rf): MenuEntry => ({
              kind: 'item',
              id: rf.path,
              label: rf.name,
              title: rf.path,
              hint: rf.ext.replace(/^\./, '').toUpperCase(),
              icon: <PointCloudIcon size={15} />,
              run: () => void openRecentFileAction(rf.path),
            })
          ),
          { kind: 'separator', id: 'recent-sep' },
          {
            kind: 'item',
            id: 'recent-clear',
            label: 'Clear list',
            icon: <Trash2 size={15} />,
            run: () => {
              void window.cnori.clearRecentFiles();
              setRecentFiles([]);
            },
          },
        ];

  const isSegment = activeTool === 'segment-polygon' || activeTool === 'segment-rect' || activeTool === 'segment-lasso';

  const menus: MenuDef[] = [
    {
      id: 'file',
      label: 'File',
      items: [
        { kind: 'item', id: 'new', label: 'New scene', icon: <FilePlus2 size={15} />, tone: 'file', shortcut: 'Ctrl+N', run: () => void newSceneAction() },
        { kind: 'item', id: 'open', label: 'Open…', icon: <FolderOpen size={15} />, tone: 'file', shortcut: 'Ctrl+O', title: 'Open point clouds, meshes, GIS layers or a project', run: () => void openFilesAction() },
        { kind: 'submenu', id: 'recent', label: 'Open recent', icon: <Clock size={15} />, tone: 'file', items: recentItems },
        { kind: 'section', id: 's-export', label: 'Selection' },
        { kind: 'item', id: 'save', label: 'Save as…', hint: 'LAS, E57, PLY, OBJ', icon: <Save size={15} />, tone: 'file', shortcut: 'Ctrl+S', title: 'Save the selection in a standard format: LAS/LAZ, E57, PLY, XYZ, PCD, OBJ, STL, GLB', run: () => void saveSelectedAction() },
        { kind: 'item', id: 'save-cache', label: 'Save fast-reopen cache…', hint: `.${CACHE_EXT}`, icon: <DatabaseZap size={15} />, tone: 'file', run: () => void saveSelectedCnoriAction() },
        { kind: 'section', id: 's-project', label: 'Project' },
        { kind: 'item', id: 'project-open', label: 'Open project…', hint: `.${PROJECT_EXT}`, icon: <PackageOpen size={15} />, tone: 'file', run: () => void openProjectDialogAction() },
        { kind: 'item', id: 'project-save', label: 'Save project…', icon: <Package size={15} />, tone: 'file', shortcut: 'Ctrl+Shift+S', run: () => void saveProjectAction() },
        { kind: 'separator', id: 'sep-1' },
        { kind: 'item', id: 'screenshot', label: 'Export image…', hint: 'PNG', icon: <Camera size={15} />, tone: 'util', run: () => void captureAndSaveScreenshotAction() },
        { kind: 'item', id: 'video', label: 'Export video…', hint: 'WebM', icon: <Video size={15} />, tone: 'util', run: openVideoPanelAction },
        {
          kind: 'submenu',
          id: 'samples',
          label: 'Sample data',
          icon: <Sparkles size={15} />,
          tone: 'util',
          items: [
            { kind: 'item', id: 'sample-1m', label: 'Terrain cloud', hint: '1M points', icon: <PointCloudIcon size={15} />, run: () => void generateSyntheticAction(1_000_000) },
            { kind: 'item', id: 'sample-10m', label: 'Stress-test cloud', hint: '10M points', icon: <PointCloudIcon size={15} />, run: () => void generateSyntheticAction(10_000_000) },
            { kind: 'item', id: 'sample-sphere', label: 'Sphere mesh', icon: <MeshTriangleIcon size={15} />, run: () => void createDemoMeshAction('icosphere') },
            { kind: 'item', id: 'sample-plane', label: 'Plane mesh', icon: <MeshTriangleIcon size={15} />, run: () => void createDemoMeshAction('plane') },
          ],
        },
        { kind: 'separator', id: 'sep-2' },
        { kind: 'item', id: 'settings', label: 'Settings…', icon: <Settings size={15} />, shortcut: 'Ctrl+,', run: () => setSettingsOpen(true) },
      ],
    },
    {
      id: 'edit',
      label: 'Edit',
      items: [
        { kind: 'item', id: 'undo', label: 'Undo', hint: undoLabel, icon: <Undo2 size={15} />, tone: 'file', shortcut: 'Ctrl+Z', disabled: undoLabel === undefined, run: undoWithFeedback },
        { kind: 'item', id: 'redo', label: 'Redo', hint: redoLabel, icon: <Redo2 size={15} />, tone: 'file', shortcut: 'Ctrl+Y', disabled: redoLabel === undefined, run: redoWithFeedback },
        { kind: 'section', id: 's-sel', label: 'Selection' },
        { kind: 'item', id: 'transform', label: 'Transform…', icon: <Move size={15} />, tone: 'edit', shortcut: 'Ctrl+T', disabled: none, run: () => setTransformModalOpen(true) },
        { kind: 'item', id: 'rename', label: 'Rename', icon: <Pencil size={15} />, tone: 'edit', shortcut: 'F2', disabled: selectedIds.length !== 1, run: () => window.dispatchEvent(new CustomEvent('cnori:rename-selected')) },
        { kind: 'item', id: 'visibility', label: 'Show / hide', icon: <Eye size={15} />, tone: 'edit', shortcut: 'H', disabled: none, run: () => selectedIds.forEach((id) => toggleVisibility(id)) },
        { kind: 'item', id: 'group', label: 'Group', icon: <FolderPlus size={15} />, tone: 'edit', disabled: none, run: () => createGroup('Group', selectedIds) },
        { kind: 'section', id: 's-clouds', label: 'Point clouds' },
        { kind: 'item', id: 'clone', label: 'Duplicate', icon: <Copy size={15} />, tone: 'file', disabled: none, run: () => void cloneSelectedCloudAction() },
        { kind: 'item', id: 'merge', label: 'Merge selected', icon: <Combine size={15} />, tone: 'file', disabled: selectedIds.length < 2, run: () => void mergeSelectedCloudsAction() },
        { kind: 'separator', id: 'sep-1' },
        { kind: 'item', id: 'delete', label: 'Delete', icon: <Trash2 size={15} />, shortcut: 'Del', danger: true, disabled: none, run: () => deleteWithFeedback(selectedIds) },
      ],
    },
    {
      id: 'tools',
      label: 'Tools',
      items: [
        { kind: 'item', id: 'navigate', label: 'Navigate', hint: 'orbit, pan, zoom', icon: <MousePointer2 size={15} />, tone: 'measure', shortcut: 'Esc', current: activeTool === 'navigate', run: () => setActiveTool('navigate') },
        { kind: 'section', id: 's-measure', label: 'Measure' },
        { kind: 'item', id: 'pick', label: 'Pick points and labels', icon: <Crosshair size={15} />, tone: 'measure', current: activeTool === 'pick-inspect', run: () => setActiveTool('pick-inspect') },
        { kind: 'item', id: 'distance', label: 'Distance and slope', hint: '2 points', icon: <Ruler size={15} />, tone: 'measure', current: activeTool === 'measure-2pt', run: () => setActiveTool('measure-2pt') },
        { kind: 'item', id: 'angle', label: 'Angle and area', hint: '3 points', icon: <DraftingCompass size={15} />, tone: 'measure', current: activeTool === 'measure-3pt', run: () => setActiveTool('measure-3pt') },
        { kind: 'item', id: 'profile', label: 'Elevation profile', hint: 'polyline', icon: <Activity size={15} />, tone: 'measure', current: activeTool === 'measure-polyline', run: () => setActiveTool('measure-polyline') },
        { kind: 'section', id: 's-edit', label: 'Edit points' },
        { kind: 'item', id: 'clip', label: 'Clipping box', icon: <ClipBoxIcon size={15} />, tone: 'edit', checked: clipBoxEnabled, run: () => (clipBoxEnabled ? setClipBoxEnabled(false) : fitClipBoxToSelectionAction()) },
        { kind: 'item', id: 'segment', label: 'Segment', hint: 'polygon, box, lasso', icon: <ScissorsLassoIcon size={15} />, tone: 'edit', current: isSegment, run: () => setActiveTool('segment-polygon') },
        { kind: 'item', id: 'brush', label: 'Brush select', icon: <Paintbrush size={15} />, tone: 'edit', current: activeTool === 'segment-brush', run: () => setActiveTool('segment-brush') },
        { kind: 'item', id: 'gizmo', label: 'Move / rotate gizmo', icon: <TransformGizmoIcon size={15} />, tone: 'edit', shortcut: 'G / R / S', current: activeTool === 'gizmo', run: () => setActiveTool('gizmo') },
        { kind: 'section', id: 's-panels', label: 'Panels' },
        { kind: 'item', id: 'tools-panel', label: 'Tools panel', icon: <Wrench size={15} />, tone: 'util', run: () => focusDockPanel('tools') },
        { kind: 'item', id: 'histogram', label: 'Scalar histogram', icon: <BarChart3 size={15} />, tone: 'util', run: () => focusDockPanel('scalarHistogram') },
      ],
    },
    {
      id: 'process',
      label: 'Process',
      items: [
        { kind: 'item', id: 'dna', label: 'Suggest parameters', hint: 'Cloud DNA', icon: <Sparkles size={15} />, tone: 'process', title: 'Measure spacing and density of the cloud and fill in good starting values', run: () => { openProcessOperator('clean'); void analyzeCloudDnaAction(); } },
        { kind: 'separator', id: 'sep-1' },
        { kind: 'item', id: 'clean', label: 'Subsample and filter', hint: 'SOR, ROR, noise', icon: <Filter size={15} />, tone: 'process', run: () => openProcessOperator('clean') },
        { kind: 'item', id: 'normals', label: 'Normals and features', icon: <Compass size={15} />, tone: 'process', run: () => openProcessOperator('normals') },
        { kind: 'item', id: 'regions', label: 'Split into regions', hint: 'components, region grow', icon: <Shapes size={15} />, tone: 'process', run: () => openProcessOperator('regions') },
        { kind: 'item', id: 'sfcalc', label: 'Scalar field calculator', icon: <Sigma size={15} />, tone: 'process', run: () => openProcessOperator('sfcalc') },
        { kind: 'separator', id: 'sep-2' },
        { kind: 'item', id: 'pipeline', label: 'Describe what to do…', hint: 'Pipeline', icon: <Workflow size={15} />, tone: 'process', title: 'Type what you want in your own words, or line up steps, and run them on any cloud', run: openDescribeAction },
      ],
    },
    {
      id: 'compare',
      label: 'Align & Compare',
      items: [
        { kind: 'section', id: 's-align', label: 'Align' },
        { kind: 'item', id: 'align', label: 'Align by targets or points', icon: <Crosshair size={15} />, tone: 'compare', run: () => openCompareOperator('align') },
        { kind: 'item', id: 'icp', label: 'Fine registration', hint: 'ICP', icon: <GitCompareArrows size={15} />, tone: 'compare', run: () => openCompareOperator('icp') },
        { kind: 'section', id: 's-compare', label: 'Compare' },
        { kind: 'item', id: 'distances', label: 'Distances', hint: 'C2C, C2M, M3C2', icon: <Layers size={15} />, tone: 'compare', run: () => openCompareOperator('compare') },
      ],
    },
    {
      id: 'gis',
      label: 'GIS & Mesh',
      items: [
        { kind: 'section', id: 's-terrain', label: 'Terrain' },
        { kind: 'item', id: 'csf', label: 'Classify ground', hint: 'CSF', icon: <Mountain size={15} />, tone: 'gis', run: () => openGisOperator('csf') },
        { kind: 'item', id: 'raster', label: 'Raster and contours', hint: 'DEM, GeoTIFF', icon: <Grid size={15} />, tone: 'gis', run: () => openGisOperator('raster') },
        { kind: 'item', id: 'volume', label: 'Cut / fill volume', icon: <Box size={15} />, tone: 'gis', run: () => openGisOperator('volume') },
        { kind: 'section', id: 's-surface', label: 'Surfaces' },
        { kind: 'item', id: 'reconstruct', label: 'Reconstruct mesh', hint: 'Delaunay, Poisson', icon: <MeshTriangleIcon size={15} />, tone: 'gis', run: () => openGisOperator('reconstruct') },
        { kind: 'item', id: 'analytics', label: 'Detect shapes', hint: 'planes, facets, broom', icon: <Shapes size={15} />, tone: 'gis', run: () => openGisOperator('analytics') },
      ],
    },
    {
      id: 'view',
      label: 'View',
      items: [
        { kind: 'section', id: 's-camera', label: 'Camera' },
        {
          kind: 'submenu',
          id: 'views',
          label: 'Standard views',
          icon: <ViewFaceIcon face="iso" size={15} />,
          tone: 'measure',
          items: [
            { kind: 'item', id: 'iso', label: 'Isometric', icon: <ViewFaceIcon face="iso" size={15} />, tone: 'measure', shortcut: '1', run: () => setCameraStandardView('iso') },
            { kind: 'item', id: 'top', label: 'Top', hint: '+Z', icon: <ViewFaceIcon face="top" size={15} />, tone: 'measure', shortcut: '2', run: () => setCameraStandardView('top') },
            { kind: 'item', id: 'front', label: 'Front', hint: '−Y', icon: <ViewFaceIcon face="front" size={15} />, tone: 'measure', shortcut: '3', run: () => setCameraStandardView('front') },
            { kind: 'item', id: 'right', label: 'Right', hint: '+X', icon: <ViewFaceIcon face="right" size={15} />, tone: 'measure', shortcut: '4', run: () => setCameraStandardView('right') },
            { kind: 'item', id: 'left', label: 'Left', hint: '−X', icon: <ViewFaceIcon face="left" size={15} />, tone: 'measure', shortcut: '5', run: () => setCameraStandardView('left') },
            { kind: 'item', id: 'back', label: 'Back', hint: '+Y', icon: <ViewFaceIcon face="back" size={15} />, tone: 'measure', shortcut: '6', run: () => setCameraStandardView('back') },
          ],
        },
        { kind: 'item', id: 'fit', label: 'Fit to selection', icon: <Focus size={15} />, tone: 'measure', shortcut: 'F', run: fitCameraToSelectionOrAll },
        { kind: 'item', id: 'ortho', label: 'Orthographic', icon: <Box size={15} />, tone: 'measure', shortcut: 'P', checked: projection === 'orthographic', run: toggleCameraProjection },
        { kind: 'section', id: 's-show', label: 'Viewport' },
        { kind: 'item', id: 'edl', label: 'Eye-dome lighting', icon: <Eye size={15} />, tone: 'measure', checked: edlEnabled, run: () => updateRenderSettings({ edlEnabled: !edlEnabled }) },
        { kind: 'item', id: 'bbox', label: 'Selection box', icon: <SquareDashed size={15} />, tone: 'measure', checked: showSelectionBBox, run: toggleSelectionBBox },
        { kind: 'item', id: 'pivot', label: 'Orbit pivot', icon: <Crosshair size={15} />, tone: 'measure', checked: showPivotReticle, run: togglePivotReticle },
        { kind: 'section', id: 's-window', label: 'Window' },
        { kind: 'item', id: 'console', label: 'Console and jobs', icon: <Terminal size={15} />, tone: 'util', checked: consoleOpen, run: toggleConsoleOpen },
        { kind: 'item', id: 'zen', label: 'Zen mode', icon: <Maximize2 size={15} />, tone: 'util', shortcut: 'F11', checked: zenMode, run: toggleZenMode },
        { kind: 'item', id: 'reset-layout', label: 'Reset layout', icon: <LayoutGrid size={15} />, tone: 'util', run: onResetLayout },
      ],
    },
    {
      id: 'help',
      label: 'Help',
      items: [
        { kind: 'item', id: 'guide', label: 'User Guide', icon: <BookOpen size={15} />, shortcut: 'F1', run: () => openHelp('quickstart') },
        { kind: 'item', id: 'tutorial', label: 'Tutorial', icon: <GraduationCap size={15} />, run: startTutorial },
        { kind: 'item', id: 'shortcuts', label: 'Keyboard shortcuts', icon: <Keyboard size={15} />, run: () => openSettingsTab('shortcuts') },
        { kind: 'separator', id: 'sep-1' },
        { kind: 'item', id: 'about', label: `About ${APP_NAME}`, icon: <Info size={15} />, run: () => openHelp('about') },
      ],
    },
  ];

  return (
    <header className="titlebar">
      <div className="titlebar-left">
        <div className="titlebar-brand">
          <ComparaNoriMark size={17} />
          <span className="titlebar-brand-text">{APP_NAME}</span>
        </div>

        <div className="titlebar-sep" />

        <MenuBar menus={menus} label="Application Menu Bar" onOpen={onMenuOpen} />
      </div>

      <div className="titlebar-right">
        <button
          type="button"
          className="titlebar-cmd-pill"
          title="Find a command, or say what to do in your own words (Ctrl+K)"
          onClick={() => setCommandPaletteOpen(true)}
        >
          <Search size={11} />
          <span className="titlebar-cmd-label">Search or describe a task</span>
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
          data-guide="help"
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
