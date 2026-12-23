import { LOADABLE_EXTENSIONS } from '@shared/security';
import { SUPPORTED_FORMATS_TEXT } from '@ui/feedback';

export interface DroppedItem {
  name: string;
  isFolder: boolean;
}

/** 11.8: which dropped items can be opened, and what to tell the user about the others. */
export function sortDropped(items: readonly DroppedItem[]): {
  openable: boolean[];
  problem: { title: string; message: string } | null;
} {
  const loadable = LOADABLE_EXTENSIONS as readonly string[];
  const openable = items.map((i) => {
    const ext = /\.([^.]+)$/.exec(i.name)?.[1]?.toLowerCase();
    return !i.isFolder && ext !== undefined && loadable.includes(ext);
  });
  const bad = items.filter((_, i) => !openable[i]);
  if (bad.length === 0) return { openable, problem: null };
  const onlyFolders = bad.every((b) => b.isFolder);
  return {
    openable,
    problem: {
      title:
        bad.length === 1
          ? `${bad[0].name} cannot be opened`
          : `${bad.length} of the ${items.length} dropped items cannot be opened`,
      message: onlyFolders
        ? 'Drop the files inside the folder, not the folder itself.'
        : `ComparaNori opens ${SUPPORTED_FORMATS_TEXT}.`,
    },
  };
}
