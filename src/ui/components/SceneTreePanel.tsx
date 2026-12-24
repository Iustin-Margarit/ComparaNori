import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  ChevronsDownUp,
  ChevronsUpDown,
  Combine,
  Copy,
  Crosshair,
  Eye,
  EyeOff,
  Focus,
  Folder,
  FolderMinus,
  FolderOpen,
  FolderPlus,
  GitCompareArrows,
  Loader2,
  Move,
  Pencil,
  Plus,
  Save,
  ScanEye,
  Search,
  Trash2,
  CornerLeftUp,
  X,
  Workflow,
} from 'lucide-react';
import { openDescribeAction } from '@ui/actions/assistantActions';
import { CACHE_EXT } from '@shared/appIdentity';
import {
  canMoveEntities,
  collectSaveableEntityIds,
  getOrderedChildIds,
  isEntityEffectivelyVisible,
  useSceneStore,
  type SceneEntity,
} from '@ui/stores/sceneStore';
import { isLostItem, useLostItemsStore } from '@ui/stores/lostItems';
import { planReopen, reopenLabel, reopenLostAction } from '@ui/actions/lostItemActions';
import { deleteWithFeedback } from '@ui/feedback';
import { selectWorkbench } from '@ui/dockApi';
import {
  cloneSelectedCloudAction,
  exportSelectedMeshAction,
  fitCameraToSelectionOrAll,
  mergeSelectedCloudsAction,
  openFilesAction,
  saveSelectedAction,
  saveSelectedCnoriAction,
} from '@ui/actions/workspaceActions';
import {
  ContextMenu,
  EmptyState,
  MeshTriangleIcon,
  PointCloudIcon,
  PolylineIcon,
  type ContextMenuEntry,
} from '@ui/components/ui';

type KindFilter = 'all' | 'pointcloud' | 'mesh' | 'polylines';
type DropPosition = 'before' | 'inside' | 'after';

const TREE_DRAG_MIME = 'application/x-cnori-tree-ids';

function formatCountBadge(
  ent: SceneEntity,
  entities: Record<string, SceneEntity>,
  childOrder: Record<string, string[]>
): string | null {
  if (ent.kind === 'group') {
    const kids = getOrderedChildIds(entities, childOrder, ent.id);
    if (kids.length === 0) return '0';
    const visCount = kids.filter((cid) => entities[cid]?.visible).length;
    return visCount < kids.length ? `${visCount}/${kids.length}` : String(kids.length);
  }
  if (ent.octreeMeta) {
    const n = ent.octreeMeta.totalPoints;
    if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
    if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
    if (n >= 1e3) return `${(n / 1e3).toFixed(0)}k`;
    return String(n);
  }
  if (ent.meshSummary) {
    const t = ent.meshSummary.triangleCount;
    return t >= 1e3 ? `${(t / 1e3).toFixed(1)}k` : String(t);
  }
  if (ent.vectorData) {
    return `${ent.vectorData.polylineCount} ln`;
  }
  return null;
}

export const SceneTreePanel: React.FC = () => {
  const entities = useSceneStore((s) => s.entities);
  const rootOrder = useSceneStore((s) => s.rootOrder);
  const childOrder = useSceneStore((s) => s.childOrder);
  const selectedIds = useSceneStore((s) => s.selectedIds);
  const searchQuery = useSceneStore((s) => s.searchQuery);
  const projectPath = useSceneStore((s) => s.currentProjectPath);
  const lostIds = useLostItemsStore((s) => s.ids);

  const setSearchQuery = useSceneStore((s) => s.setSearchQuery);
  const selectEntity = useSceneStore((s) => s.selectEntity);
  const setSelectedIds = useSceneStore((s) => s.setSelectedIds);
  const toggleVisibility = useSceneStore((s) => s.toggleVisibility);
  const setVisibilityBatch = useSceneStore((s) => s.setVisibilityBatch);
  const isolateEntities = useSceneStore((s) => s.isolateEntities);
  const toggleExpanded = useSceneStore((s) => s.toggleExpanded);
  const setAllGroupsExpanded = useSceneStore((s) => s.setAllGroupsExpanded);
  const renameEntity = useSceneStore((s) => s.renameEntity);
  const createGroup = useSceneStore((s) => s.createGroup);
  const ungroupEntity = useSceneStore((s) => s.ungroupEntity);
  const moveEntities = useSceneStore((s) => s.moveEntities);
  const setTransformModalOpen = useSceneStore((s) => s.setTransformModalOpen);

  const [kindFilter, setKindFilter] = useState<KindFilter>('all');
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState<string>('');
  const [ctxMenu, setCtxMenu] = useState<{ x: number; y: number; entityId: string } | null>(null);
  const [draggingIds, setDraggingIds] = useState<string[]>([]);
  const [dropTarget, setDropTarget] = useState<{ id: string; pos: DropPosition } | null>(null);
  const [dropOnRoot, setDropOnRoot] = useState(false);

  const anchorIdRef = useRef<string | null>(null);

  // 11.0 review U-06: a newly selected entity (a file just opened, a derived cloud) scrolls into
  // view; 'nearest' leaves the list still when the row is already visible.
  const lastSelected = selectedIds[selectedIds.length - 1] ?? '';
  useEffect(() => {
    if (!lastSelected) return;
    const row = document.querySelector<HTMLElement>(`.tree-row[data-entity-id="${lastSelected}"]`);
    row?.scrollIntoView?.({ block: 'nearest' });
  }, [lastSelected]);

  // Support global F2 shortcut to rename currently selected entity
  useEffect(() => {
    const onRenameEvent = () => {
      const s = useSceneStore.getState();
      if (s.selectedIds.length === 1) {
        const ent = s.entities[s.selectedIds[0]];
        if (ent) {
          setEditingId(ent.id);
          setEditDraft(ent.name);
        }
      }
    };
    window.addEventListener('cnori:rename-selected', onRenameEvent);
    return () => window.removeEventListener('cnori:rename-selected', onRenameEvent);
  }, []);

  const q = searchQuery.trim().toLowerCase();

  const matchesFilter = (ent: SceneEntity): boolean => {
    const kids = ent.kind === 'group' ? getOrderedChildIds(entities, childOrder, ent.id) : [];
    const nameMatch = !q || ent.name.toLowerCase().includes(q);
    const kindMatch = kindFilter === 'all' || ent.kind === kindFilter;
    if (nameMatch && kindMatch) return true;
    return kids.some((kidId) => {
      const k = entities[kidId];
      return k ? matchesFilter(k) : false;
    });
  };

  // Flattened visible tree rows (used for Shift+Click range selection and Ctrl+A).
  const flatVisibleIds = useMemo(() => {
    const out: string[] = [];
    const walk = (id: string) => {
      const ent = entities[id];
      if (!ent || !matchesFilter(ent)) return;
      out.push(id);
      if (ent.kind === 'group' && ent.expanded) {
        for (const kidId of getOrderedChildIds(entities, childOrder, ent.id)) {
          walk(kidId);
        }
      }
    };
    for (const rid of rootOrder) walk(rid);
    return out;
  }, [entities, rootOrder, childOrder, q, kindFilter]);

  const allEntityList = Object.values(entities);
  const groupEntities = allEntityList.filter((e) => e.kind === 'group');
  const hasAnyGroup = groupEntities.length > 0;
  const anyGroupExpanded = groupEntities.some((g) => g.expanded);
  const hasHiddenEntity = allEntityList.some((e) => !e.visible);

  const commitRename = () => {
    if (editingId) {
      renameEntity(editingId, editDraft);
      setEditingId(null);
    }
  };

  const handleRowClick = (e: React.MouseEvent, id: string) => {
    if (e.shiftKey && anchorIdRef.current && flatVisibleIds.includes(anchorIdRef.current)) {
      const aIdx = flatVisibleIds.indexOf(anchorIdRef.current);
      const bIdx = flatVisibleIds.indexOf(id);
      if (aIdx >= 0 && bIdx >= 0) {
        const lo = Math.min(aIdx, bIdx);
        const hi = Math.max(aIdx, bIdx);
        const range = flatVisibleIds.slice(lo, hi + 1);
        if (e.ctrlKey || e.metaKey) {
          setSelectedIds([...selectedIds, ...range]);
        } else {
          setSelectedIds(range);
        }
        return;
      }
    }
    anchorIdRef.current = id;
    selectEntity(id, e.ctrlKey || e.metaKey);
  };

  const clearDragState = () => {
    setDraggingIds([]);
    setDropTarget(null);
    setDropOnRoot(false);
  };

  const isInternalTreeDrag = (dt: DataTransfer): boolean =>
    draggingIds.length > 0 || Array.from(dt.types).includes(TREE_DRAG_MIME);

  const readDraggedIds = (dt: DataTransfer): string[] => {
    if (draggingIds.length > 0) return draggingIds;
    try {
      const raw = dt.getData(TREE_DRAG_MIME);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) return parsed.filter((x): x is string => typeof x === 'string');
      }
    } catch {
      // ignore malformed drag payload
    }
    return [];
  };

  const computeRowDropPos = (e: React.DragEvent, ent: SceneEntity): DropPosition => {
    const rect = (e.currentTarget as HTMLElement).getBoundingClientRect();
    const frac = rect.height > 0 ? (e.clientY - rect.top) / rect.height : 0.5;
    if (ent.kind === 'group') {
      if (frac < 0.22) return 'before';
      if (frac > 0.78) return 'after';
      return 'inside';
    }
    return frac < 0.5 ? 'before' : 'after';
  };

  const handleRowDragStart = (e: React.DragEvent, id: string) => {
    if (editingId === id) {
      e.preventDefault();
      return;
    }
    const ids = selectedIds.includes(id) ? selectedIds : [id];
    setDraggingIds(ids);
    e.dataTransfer.effectAllowed = 'move';
    e.dataTransfer.setData(TREE_DRAG_MIME, JSON.stringify(ids));
    e.dataTransfer.setData('text/plain', ids.map((x) => entities[x]?.name ?? x).join(', '));
  };

  const handleRowDragOver = (e: React.DragEvent, ent: SceneEntity) => {
    if (!isInternalTreeDrag(e.dataTransfer)) return;
    const ids = readDraggedIds(e.dataTransfer);
    if (ids.length === 0) return;

    const pos = computeRowDropPos(e, ent);
    const targetParentId = pos === 'inside' ? ent.id : ent.parentId;
    if (!canMoveEntities(entities, ids, targetParentId)) {
      e.dataTransfer.dropEffect = 'none';
      if (dropTarget?.id === ent.id) setDropTarget(null);
      return;
    }

    e.preventDefault();
    e.stopPropagation();
    e.dataTransfer.dropEffect = 'move';
    setDropOnRoot(false);
    if (!dropTarget || dropTarget.id !== ent.id || dropTarget.pos !== pos) {
      setDropTarget({ id: ent.id, pos });
    }
  };

  const handleRowDrop = (e: React.DragEvent, ent: SceneEntity) => {
    if (!isInternalTreeDrag(e.dataTransfer)) return;
    e.preventDefault();
    e.stopPropagation();
    const ids = readDraggedIds(e.dataTransfer);
    const pos = computeRowDropPos(e, ent);
    if (pos === 'inside') {
      moveEntities(ids, ent.id, null);
    } else {
      moveEntities(ids, ent.parentId, { refId: ent.id, position: pos });
    }
    clearDragState();
  };

  const handleListDragOver = (e: React.DragEvent) => {
    if (!isInternalTreeDrag(e.dataTransfer)) return;
    const ids = readDraggedIds(e.dataTransfer);
    if (!canMoveEntities(entities, ids, null)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'move';
    setDropTarget(null);
    if (!dropOnRoot) setDropOnRoot(true);
  };

  const handleListDrop = (e: React.DragEvent) => {
    if (!isInternalTreeDrag(e.dataTransfer)) return;
    e.preventDefault();
    const ids = readDraggedIds(e.dataTransfer);
    moveEntities(ids, null, null);
    clearDragState();
  };

  const renderEntityIcon = (ent: SceneEntity): React.ReactNode => {
    if (ent.kind === 'group') {
      return (
        <span className="tree-icon kind-group">
          {ent.expanded ? <FolderOpen size={13} /> : <Folder size={13} />}
        </span>
      );
    }
    if (ent.kind === 'mesh') {
      return <span className="tree-icon kind-mesh"><MeshTriangleIcon size={14} /></span>;
    }
    if (ent.kind === 'polylines') {
      return <span className="tree-icon kind-polylines"><PolylineIcon size={14} /></span>;
    }
    if (ent.labels.length > 0) {
      return <span className="tree-icon kind-targets"><Crosshair size={13} /></span>;
    }
    return <span className="tree-icon kind-cloud"><PointCloudIcon size={14} /></span>;
  };

  const buildContextMenuItems = (ent: SceneEntity): ContextMenuEntry[] => {
    const targetSelection = selectedIds.includes(ent.id) ? selectedIds : [ent.id];
    const selectedClouds = targetSelection.filter((id) => entities[id]?.kind === 'pointcloud');
    const anyNested = targetSelection.some((id) => entities[id]?.parentId !== null);

    // 12.1a: the one thing that helps a lost item comes first.
    const lostSelection = targetSelection.filter((id) => isLostItem(entities[id], lostIds));
    const reopen = lostSelection.length > 0 ? planReopen(entities, projectPath, lostSelection) : null;

    const items: ContextMenuEntry[] = [
      ...(reopen
        ? [
            {
              kind: 'item' as const,
              id: 'reopen',
              tone: 'file' as const,
              label: reopenLabel(reopen),
              icon: <FolderOpen size={15} />,
              onSelect: () => void reopenLostAction(lostSelection),
            },
          ]
        : []),
      {
        kind: 'item',
        id: 'focus',
        tone: 'measure',
        label: 'Zoom to',
        icon: <Focus size={15} />,
        shortcut: 'F',
        onSelect: () => {
          if (!selectedIds.includes(ent.id)) selectEntity(ent.id, false);
          fitCameraToSelectionOrAll();
        },
      },
      {
        kind: 'item',
        id: 'visibility',
        tone: 'measure',
        label: ent.visible ? 'Hide' : 'Show',
        icon: ent.visible ? <EyeOff size={15} /> : <Eye size={15} />,
        shortcut: 'H',
        onSelect: () => {
          if (targetSelection.length > 1) {
            setVisibilityBatch(targetSelection, !ent.visible);
          } else {
            toggleVisibility(ent.id);
          }
        },
      },
      {
        kind: 'item',
        id: 'isolate',
        tone: 'measure',
        label: targetSelection.length > 1 ? `Isolate ${targetSelection.length} items` : 'Isolate',
        hint: 'hide others',
        icon: <ScanEye size={15} />,
        onSelect: () => isolateEntities(targetSelection),
      },
    ];

    if (hasHiddenEntity) {
      items.push({
        kind: 'item',
        id: 'show-all',
        tone: 'measure',
        label: 'Show all',
        icon: <Eye size={15} />,
        onSelect: () => setVisibilityBatch(Object.keys(entities), true, 'Show All Entities'),
      });
    }

    items.push(
      {
        kind: 'item',
        id: 'rename',
        tone: 'edit',
        label: 'Rename',
        icon: <Pencil size={15} />,
        shortcut: 'F2',
        onSelect: () => {
          setEditingId(ent.id);
          setEditDraft(ent.name);
        },
      },
      { kind: 'separator', id: 'sep-org' },
      {
        kind: 'item',
        id: 'group-selection',
        tone: 'edit',
        label: targetSelection.length > 1 ? `Group ${targetSelection.length} items` : 'Put in new folder',
        icon: <FolderPlus size={15} />,
        onSelect: () => {
          const gid = createGroup('New Folder', targetSelection);
          setEditingId(gid);
          setEditDraft('New Folder');
        },
      }
    );

    if (ent.kind === 'group') {
      items.push({
        kind: 'item',
        id: 'ungroup',
        tone: 'edit',
        label: 'Ungroup',
        icon: <FolderMinus size={15} />,
        onSelect: () => ungroupEntity(ent.id),
      });
    }

    if (anyNested) {
      items.push({
        kind: 'item',
        id: 'move-to-root',
        tone: 'edit',
        label: targetSelection.length > 1 ? `Move ${targetSelection.length} to root` : 'Move to root',
        icon: <CornerLeftUp size={15} />,
        onSelect: () => moveEntities(targetSelection, null, null),
      });
    }

    items.push({ kind: 'separator', id: 'sep1' });

    if (ent.kind === 'pointcloud') {
      items.push({
        kind: 'item',
        id: 'describe',
        tone: 'process',
        label: 'Describe what to do…',
        icon: <Workflow size={15} />,
        onSelect: () => {
          if (!selectedIds.includes(ent.id)) selectEntity(ent.id, false);
          openDescribeAction();
        },
      });
      items.push({
        kind: 'item',
        id: 'duplicate',
        tone: 'file',
        label: 'Duplicate',
        icon: <Copy size={15} />,
        disabled: ent.cloudId === null,
        onSelect: () => {
          if (!selectedIds.includes(ent.id)) selectEntity(ent.id, false);
          void cloneSelectedCloudAction();
        },
      });
    }

    if (ent.kind !== 'group') {
      items.push({
        kind: 'item',
        id: 'transform',
        tone: 'edit',
        label: 'Transform…',
        icon: <Move size={15} />,
        shortcut: 'Ctrl+T',
        onSelect: () => {
          if (!selectedIds.includes(ent.id)) selectEntity(ent.id, false);
          setTransformModalOpen(true);
        },
      });
    }

    if (selectedClouds.length >= 2) {
      items.push({
        kind: 'item',
        id: 'merge',
        tone: 'file',
        label: `Merge ${selectedClouds.length} clouds`,
        icon: <Combine size={15} />,
        onSelect: () => void mergeSelectedCloudsAction(),
      });
    }

    items.push({ kind: 'separator', id: 'sep2' });

    if (ent.kind === 'pointcloud') {
      items.push({
        kind: 'item',
        id: 'save-as',
        tone: 'file',
        label: 'Save as…',
        hint: 'LAS, E57, PLY',
        shortcut: 'Ctrl+S',
        icon: <Save size={15} />,
        onSelect: () => {
          if (!selectedIds.includes(ent.id)) selectEntity(ent.id, false);
          void saveSelectedAction(ent.id);
        },
      });
      items.push({
        kind: 'item',
        id: 'save-cnori',
        tone: 'file',
        label: 'Save cache…',
        hint: `.${CACHE_EXT}`,
        icon: <Save size={15} />,
        onSelect: () => {
          if (!selectedIds.includes(ent.id)) selectEntity(ent.id, false);
          void saveSelectedCnoriAction(ent.id);
        },
      });
    } else if (ent.kind === 'mesh') {
      items.push({
        kind: 'item',
        id: 'export-mesh',
        tone: 'file',
        label: 'Export mesh…',
        hint: 'OBJ, STL, GLB',
        shortcut: 'Ctrl+S',
        icon: <Save size={15} />,
        onSelect: () => void exportSelectedMeshAction(ent.id),
      });
    } else if (ent.kind === 'group') {
      const folderSaveable = collectSaveableEntityIds(entities, [ent.id]);
      items.push({
        kind: 'item',
        id: 'export-folder',
        tone: 'file',
        label:
          folderSaveable.length > 1
            ? `Export ${folderSaveable.length} items…`
            : 'Save folder item…',
        shortcut: 'Ctrl+S',
        icon: <Save size={15} />,
        disabled: folderSaveable.length === 0,
        onSelect: () => void saveSelectedAction(ent.id),
      });
    }

    items.push({ kind: 'separator', id: 'sep3' });
    items.push({
      kind: 'item',
      id: 'delete',
      label: targetSelection.length > 1 ? `Delete ${targetSelection.length} items` : 'Delete',
      icon: <Trash2 size={15} />,
      shortcut: 'Del',
      danger: true,
      onSelect: () => deleteWithFeedback(targetSelection),
    });

    return items;
  };

  const renderNode = (ent: SceneEntity, depth: number): React.ReactNode => {
    if (!matchesFilter(ent)) return null;
    const kids = ent.kind === 'group' ? getOrderedChildIds(entities, childOrder, ent.id) : [];
    const isSelected = selectedIds.includes(ent.id);
    const effectivelyVisible = isEntityEffectivelyVisible(entities, ent.id);
    // BL-078: deferred .cnori verifying state (viewable via octreeMeta, cloudId still pending).
    const isLost = isLostItem(ent, lostIds);
    const isVerifying = !isLost && ent.kind === 'pointcloud' && ent.octreeMeta !== null && ent.cloudId === null;
    const badge = formatCountBadge(ent, entities, childOrder);
    const isDragging = draggingIds.includes(ent.id);
    const dropClass =
      dropTarget && dropTarget.id === ent.id ? ` drop-${dropTarget.pos}` : '';

    return (
      <React.Fragment key={ent.id}>
        <div
          data-entity-id={ent.id}
          draggable={editingId !== ent.id}
          className={`tree-row${isSelected ? ' selected' : ''}${!effectivelyVisible ? ' is-hidden' : ''}${isDragging ? ' dragging' : ''}${dropClass}`}
          style={{ paddingLeft: 6 + depth * 14 }}
          onClick={(e) => handleRowClick(e, ent.id)}
          onDoubleClick={() => {
            setEditingId(ent.id);
            setEditDraft(ent.name);
          }}
          onContextMenu={(e) => {
            e.preventDefault();
            if (!selectedIds.includes(ent.id)) {
              anchorIdRef.current = ent.id;
              selectEntity(ent.id, false);
            }
            setCtxMenu({ x: e.clientX, y: e.clientY, entityId: ent.id });
          }}
          onDragStart={(e) => handleRowDragStart(e, ent.id)}
          onDragOver={(e) => handleRowDragOver(e, ent)}
          onDragLeave={() => {
            if (dropTarget?.id === ent.id) setDropTarget(null);
          }}
          onDrop={(e) => handleRowDrop(e, ent)}
          onDragEnd={clearDragState}
        >
          {ent.kind === 'group' ? (
            <span
              className="tree-expander"
              title={ent.expanded ? 'Collapse folder' : 'Expand folder'}
              onClick={(e) => {
                e.stopPropagation();
                toggleExpanded(ent.id);
              }}
            >
              {ent.expanded ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
            </span>
          ) : (
            <span className="tree-expander" />
          )}

          {renderEntityIcon(ent)}

          {editingId === ent.id ? (
            <input
              className="tree-rename-input"
              autoFocus
              value={editDraft}
              onChange={(e) => setEditDraft(e.target.value)}
              onBlur={commitRename}
              onKeyDown={(e) => {
                if (e.key === 'Enter') commitRename();
                if (e.key === 'Escape') setEditingId(null);
              }}
              onClick={(e) => e.stopPropagation()}
            />
          ) : (
            <span className="tree-label" title={`${ent.name} (Drag to organize · Double-click or F2 to rename)`}>
              {ent.name}
            </span>
          )}

          {isLost && (
            <span
              className="tree-badge verifying"
              title="The processing engine crashed and this item's points went with it. Right-click it to reopen its file."
            >
              Lost
            </span>
          )}

          {isVerifying && (
            <span
              className="tree-badge verifying"
              title="Verifying .cnori checksums in background — 3D navigation is live; edit tools unlock automatically once verified."
            >
              <Loader2 size={9} className="spin" />
              <span>Verifying</span>
            </span>
          )}

          {badge && <span className="tree-badge">{badge}</span>}

          <button
            type="button"
            className={`tree-eye-btn${!ent.visible ? ' is-off' : ''}`}
            title={ent.visible ? 'Hide entity (H)' : 'Show entity (H)'}
            aria-label={ent.visible ? `Hide ${ent.name}` : `Show ${ent.name}`}
            onClick={(e) => {
              e.stopPropagation();
              toggleVisibility(ent.id);
            }}
          >
            {ent.visible ? <Eye size={13} /> : <EyeOff size={13} />}
          </button>
        </div>

        {ent.kind === 'group' &&
          ent.expanded &&
          kids.map((kidId) => {
            const k = entities[kidId];
            return k ? renderNode(k, depth + 1) : null;
          })}
      </React.Fragment>
    );
  };

  const selectedCloudCount = selectedIds.filter(
    (id) => entities[id]?.kind === 'pointcloud'
  ).length;
  const ctxEntity = ctxMenu ? entities[ctxMenu.entityId] : null;

  return (
    <div
      className="panel-body"
      data-pinned-panel="true"
      data-guide="tree"
      tabIndex={-1}
      onKeyDown={(e) => {
        if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'a') {
          const tag = (e.target as HTMLElement | null)?.tagName;
          if (tag === 'INPUT' || tag === 'TEXTAREA') return;
          e.preventDefault();
          if (flatVisibleIds.length > 0) setSelectedIds(flatVisibleIds);
        }
      }}
    >
      <div className="tree-header-bar">
        <div className="tree-search-row">
          <div className="tree-search-box">
            <Search size={12} className="tree-search-icon" />
            <input
              className="tree-search-input"
              placeholder="Filter scene…"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
            {searchQuery && (
              <button
                type="button"
                className="tree-search-clear"
                aria-label="Clear filter"
                onClick={() => setSearchQuery('')}
              >
                <X size={11} />
              </button>
            )}
          </div>

          <button
            type="button"
            className="ui-icon-btn"
            style={{ width: 26, height: 26 }}
            title="Open Point Cloud / Mesh (Ctrl+O)"
            aria-label="Open file"
            onClick={() => void openFilesAction()}
          >
            <Plus size={14} />
          </button>
          <button
            type="button"
            className="ui-icon-btn"
            style={{ width: 26, height: 26 }}
            title="Create Folder from Selection"
            aria-label="New folder"
            onClick={() => createGroup('Group', selectedIds)}
          >
            <FolderPlus size={14} />
          </button>
          {hasAnyGroup && (
            <button
              type="button"
              className="ui-icon-btn"
              style={{ width: 26, height: 26 }}
              title={anyGroupExpanded ? 'Collapse All Folders' : 'Expand All Folders'}
              aria-label={anyGroupExpanded ? 'Collapse all folders' : 'Expand all folders'}
              onClick={() => setAllGroupsExpanded(!anyGroupExpanded)}
            >
              {anyGroupExpanded ? <ChevronsDownUp size={13} /> : <ChevronsUpDown size={13} />}
            </button>
          )}
          {hasHiddenEntity && (
            <button
              type="button"
              className="ui-icon-btn"
              style={{ width: 26, height: 26 }}
              title="Show All Hidden Entities"
              aria-label="Show all entities"
              onClick={() => setVisibilityBatch(Object.keys(entities), true, 'Show All Entities')}
            >
              <Eye size={13} />
            </button>
          )}
        </div>

        <div className="tree-filter-pills" role="tablist" aria-label="Filter by entity type">
          {(
            [
              { id: 'all', label: 'All' },
              { id: 'pointcloud', label: 'Clouds' },
              { id: 'mesh', label: 'Meshes' },
              { id: 'polylines', label: 'Lines' },
            ] as const
          ).map((f) => (
            <button
              key={f.id}
              type="button"
              role="tab"
              aria-selected={kindFilter === f.id}
              className={`tree-filter-pill${kindFilter === f.id ? ' active' : ''}`}
              onClick={() => setKindFilter(f.id)}
            >
              {f.label}
            </button>
          ))}
        </div>
      </div>

      <div
        className={`tree-list${dropOnRoot ? ' drop-root' : ''}`}
        onDragOver={handleListDragOver}
        onDragLeave={(e) => {
          if (e.currentTarget === e.target) setDropOnRoot(false);
        }}
        onDrop={handleListDrop}
      >
        {rootOrder.length === 0 ? (
          <EmptyState
            icon={<PointCloudIcon size={18} />}
            title="Scene is empty"
            description="Open a file or drop one anywhere in the window."
            actionLabel="Open File…"
            onAction={() => void openFilesAction()}
          />
        ) : (
          rootOrder.map((id) => {
            const ent = entities[id];
            return ent ? renderNode(ent, 0) : null;
          })
        )}
      </div>

      {selectedIds.length >= 2 && (
        <div className="tree-multi-footer">
          <div className="tree-multi-head">
            <span>{selectedIds.length} selected</span>
            <span className="mono">{selectedCloudCount} cloud{selectedCloudCount === 1 ? '' : 's'}</span>
          </div>
          <div className="tree-multi-actions">
            <button
              type="button"
              className="mini-btn"
              title="Group selected entities into a folder"
              onClick={() => createGroup('Group', selectedIds)}
            >
              Group
            </button>
            <button
              type="button"
              className="mini-btn"
              disabled={selectedCloudCount < 2}
              title="Merge selected point clouds"
              onClick={() => void mergeSelectedCloudsAction()}
            >
              Merge
            </button>
            <button
              type="button"
              className="mini-btn"
              title="Isolate selected entities (hide others)"
              onClick={() => isolateEntities(selectedIds)}
            >
              <Eye size={11} />
            </button>
            <button
              type="button"
              className="mini-btn"
              title="Open Align & Compare Workbench"
              onClick={() => selectWorkbench('compare')}
            >
              <GitCompareArrows size={11} />
            </button>
            <button
              type="button"
              className="mini-btn danger"
              title="Delete selected entities (Del)"
              onClick={() => deleteWithFeedback(selectedIds)}
            >
              <Trash2 size={11} />
            </button>
          </div>
        </div>
      )}

      {ctxMenu && ctxEntity && (
        <ContextMenu
          x={ctxMenu.x}
          y={ctxMenu.y}
          items={buildContextMenuItems(ctxEntity)}
          onClose={() => setCtxMenu(null)}
        />
      )}
    </div>
  );
};
