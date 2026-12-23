import React, { useEffect, useState } from 'react';
import { Upload } from 'lucide-react';
import { openFilesAction } from '@ui/actions/workspaceActions';
import { sortDropped } from '@ui/fileDrop';
import { useSceneStore } from '@ui/stores/sceneStore';

/** Files from the desktop only: tree rows and dock tabs are dragged with their own data types. */
const hasFiles = (e: DragEvent): boolean => Array.from(e.dataTransfer?.types ?? []).includes('Files');

async function openDropped(dt: DataTransfer): Promise<void> {
  const { log } = useSceneStore.getState();
  // Read before the first await: the browser empties the transfer when the event ends.
  const files = Array.from(dt.files);
  const folders = Array.from(dt.items)
    .filter((i) => i.kind === 'file')
    .map((i) => i.webkitGetAsEntry()?.isDirectory === true);
  const { openable, problem } = sortDropped(files.map((f, i) => ({ name: f.name, isFolder: folders[i] === true })));
  if (problem) log('warn', `${problem.title}. ${problem.message}`, problem);
  const wanted = files.filter((_, i) => openable[i]);
  if (wanted.length === 0) return;
  try {
    // H-23: the preload resolves real dropped files and main grants the engine read access to them.
    const paths = await window.cnori.getPathsForDroppedFiles(wanted);
    if (paths.length > 0) await openFilesAction(paths);
    else log('warn', 'The dropped files could not be read. Use Open instead.');
  } catch (err) {
    log('error', `Drop failed: ${err instanceof Error ? err.message : String(err)}`);
  }
}

/** 11.8: files can be dropped anywhere in the window, not only on the 3D view. */
export const FileDropLayer: React.FC = () => {
  const [count, setCount] = useState(0);

  useEffect(() => {
    const onEnter = (e: DragEvent): void => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      setCount(Math.max(1, e.dataTransfer?.items.length ?? 1));
    };
    const onOver = (e: DragEvent): void => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    };
    const onLeave = (e: DragEvent): void => {
      if (e.relatedTarget === null) setCount(0); // left the window, not just one element
    };
    const onDrop = (e: DragEvent): void => {
      setCount(0);
      if (!hasFiles(e) || !e.dataTransfer) return;
      e.preventDefault();
      void openDropped(e.dataTransfer);
    };
    window.addEventListener('dragenter', onEnter);
    window.addEventListener('dragover', onOver);
    window.addEventListener('dragleave', onLeave);
    window.addEventListener('drop', onDrop);
    return () => {
      window.removeEventListener('dragenter', onEnter);
      window.removeEventListener('dragover', onOver);
      window.removeEventListener('dragleave', onLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, []);

  if (count === 0) return null;
  return (
    <div className="drop-overlay">
      <div className="drop-overlay-card">
        <Upload size={26} />
        <span>{count === 1 ? 'Drop to open this file' : `Drop to open ${count} files`}</span>
        <span className="drop-overlay-sub">Point clouds, meshes, GIS lines and projects</span>
      </div>
    </div>
  );
};
