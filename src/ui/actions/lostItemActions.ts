/**
 * 12.1a (BL-022): what a user can do with items whose data went with a crashed engine: open their
 * file again. The file is read as if it had just been opened, so changes made to the points since
 * then are not in it; the item's name, folder, position and colours are kept.
 */
import { isProjectWorkingFile } from '@shared/appIdentity';
import type { LogNote } from '@ui/stores/toastStore';
import { useHistoryStore } from '@ui/stores/historyStore';
import { isLostItem, lostReason } from '@ui/stores/lostItems';
import { useSceneStore, type SceneEntity } from '@ui/stores/sceneStore';
import { useToolStore } from '@ui/stores/toolStore';
import { openProjectFromPathAction } from './projectActions';
import { openFilesAction } from './workspaceActions';

type Entities = Readonly<Record<string, SceneEntity>>;

export const lostItemsIn = (entities: Entities): SceneEntity[] => Object.values(entities).filter((e) => isLostItem(e));

const sourcePathOf = (e: SceneEntity): string =>
  e.cloudSummary?.sourcePath || e.octreeMeta?.sourcePath || e.meshSummary?.sourcePath || '';

/** The user's own file behind an item; '' for one that came from a project or was made here. */
const ownFileOf = (e: SceneEntity): string => {
  const p = sourcePathOf(e);
  return isProjectWorkingFile(p) ? '' : p;
};

/** The name the engine gave the data: a clone, a subsample and a split part each have their own. */
const dataNameOf = (e: SceneEntity): string => e.cloudSummary?.name ?? e.octreeMeta?.name ?? e.meshSummary?.name ?? '';

interface ReopenPlan {
  /** 'project': the items came from the open project, which is opened again as a whole. */
  kind: 'files' | 'project';
  paths: string[];
}

/** How the lost items (all of them, or `ids`) can come back; null when no file holds them. */
export function planReopen(entities: Entities, projectPath: string | null, ids?: readonly string[]): ReopenPlan | null {
  return planFor(ids ? ids.map((id) => entities[id]).filter((e) => isLostItem(e)) : lostItemsIn(entities), projectPath);
}

function planFor(lost: readonly SceneEntity[], projectPath: string | null): ReopenPlan | null {
  if (projectPath && lost.some((e) => isProjectWorkingFile(sourcePathOf(e)))) return { kind: 'project', paths: [projectPath] };
  const paths = [...new Set(lost.map(ownFileOf).filter(Boolean))];
  return paths.length > 0 ? { kind: 'files', paths } : null;
}

export const reopenLabel = (plan: ReopenPlan): string =>
  plan.kind === 'project' ? 'Reopen Project' : plan.paths.length > 1 ? 'Reopen Files' : 'Reopen File';

/** Pairs each reopened item with the lost one it brings back: same file, same data, same kind. */
export function matchReopened(lost: readonly SceneEntity[], opened: readonly SceneEntity[]): Array<{ lostId: string; newId: string }> {
  const left = [...lost];
  const pairs: Array<{ lostId: string; newId: string }> = [];
  for (const e of opened) {
    const i = left.findIndex((l) => l.kind === e.kind && ownFileOf(l) === ownFileOf(e) && dataNameOf(l) === dataNameOf(e));
    if (i < 0) continue;
    pairs.push({ lostId: left[i].id, newId: e.id });
    left.splice(i, 1);
  }
  return pairs;
}

const itemsText = (n: number): string => `${n} item${n === 1 ? '' : 's'}`;

/** Opens the files of the lost items again (all of them, or those behind `ids`). */
export async function reopenLostAction(ids?: readonly string[]): Promise<void> {
  const before = useSceneStore.getState();
  const plan = planReopen(before.entities, before.currentProjectPath, ids);
  if (!plan) {
    before.log('warn', 'No file holds the lost items; delete them or make them again.', {
      title: 'There is no file to open again',
      message: 'These items were made here and never saved. Delete them or make them again.',
    });
    return;
  }
  if (plan.kind === 'project') {
    await openProjectFromPathAction(plan.paths[0]);
    return;
  }
  await openFilesAction(plan.paths);

  const scene = useSceneStore.getState();
  const opened = Object.values(scene.entities).filter((e) => !before.entities[e.id]);
  const files = new Set(plan.paths);
  const lost = lostItemsIn(scene.entities).filter((e) => files.has(ownFileOf(e)));
  const pairs = matchReopened(lost, opened);
  if (pairs.length === 0) return; // every open failed or was cancelled, and said so
  const edited = pairs.some(({ lostId }) => (scene.entities[lostId]?.cloudSummary?.version ?? 1) > 1);
  scene.replaceLostItems(pairs);
  const now = new Map(pairs.map((p) => [p.lostId, p.newId]));
  const tool = useToolStore.getState();
  if (tool.annotations.some((a) => now.has(a.entityId))) {
    tool.setAnnotations(tool.annotations.map((a) => ({ ...a, entityId: now.get(a.entityId) ?? a.entityId })));
  }
  // Its steps name data of the dead engine, and the open steps just recorded name moved items.
  useHistoryStore.getState().clear();

  const rest = lost.length - pairs.length;
  if (rest === 0 && !edited) return;
  const lines = [
    ...(edited ? ['Changes made to the points since the file was opened are not in it.'] : []),
    ...(rest > 0 ? [`${itemsText(rest)} made from ${files.size === 1 ? 'this file' : 'these files'} could not be brought back. Delete or make again.`] : []),
  ];
  scene.log('warn', `Reopened ${itemsText(pairs.length)}. ${lines.join(' ')}`, {
    title: `Reopened ${itemsText(pairs.length)}`,
    message: lines.join(' '),
    durationMs: 12_000,
  });
}

/** The button for a message about lost items; undefined when no file holds them. */
export function reopenAction(ids?: readonly string[]): LogNote['action'] {
  const { entities, currentProjectPath } = useSceneStore.getState();
  const plan = planReopen(entities, currentProjectPath, ids);
  return plan ? { label: reopenLabel(plan), onClick: () => void reopenLostAction(ids) } : undefined;
}

/**
 * True, and says so, when any of `ids` is lost: saving or exporting it cannot work.
 */
export function refuseLostItems(ids: readonly string[]): boolean {
  const { entities, log } = useSceneStore.getState();
  const lost = ids.map((id) => entities[id]).filter((e) => isLostItem(e));
  if (lost.length === 0) return false;
  const text =
    lost.length === 1
      ? lostReason(lost[0].name)
      : `${itemsText(lost.length)} were lost when the processing engine crashed. Reopen their files to keep working with them.`;
  const action = reopenAction(lost.map((e) => e.id));
  log('warn', text, { title: 'Nothing was saved', message: action ? text : `${text} Or delete them.`, ...(action ? { action } : {}), durationMs: 12_000 });
  return true;
}

/** What the crash notice says and offers, by what is in the scene. */
export function engineRestartedNote(): LogNote {
  const { entities, currentProjectPath } = useSceneStore.getState();
  const title = 'The processing engine crashed and was restarted';
  // Asked before `nativeResources` may have marked them: everything in the engine is lost now.
  const lost = Object.values(entities).filter((e) => e.kind === 'pointcloud' || e.kind === 'mesh');
  if (lost.length === 0) return { title, message: 'You can go on working.' };
  const plan = planFor(lost, currentProjectPath);
  return {
    title,
    message: `${itemsText(lost.length)} marked "Lost" can no longer be edited or saved.${plan ? ' Open the files again to keep working with them.' : ''}`,
    durationMs: 30_000,
    ...(plan ? { action: { label: reopenLabel(plan), onClick: () => void reopenLostAction() } } : {}),
  };
}
