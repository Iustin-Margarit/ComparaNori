/**
 * Decides how an opened file becomes a scene entity.
 *
 * H-31: `.ply` holds either a point cloud or a mesh. The header decides: a `face` element with at
 * least one face makes it a mesh (before, every `.ply` went to the cloud loader and its faces were
 * silently dropped).
 */
import type { PlyProbe, PointFileProbe } from '@shared/ipc';

export type FileKind = 'cnori' | 'mesh' | 'vector' | 'cloud';

const MESH_EXTENSIONS = ['.obj', '.stl', '.gltf', '.glb'];
const VECTOR_EXTENSIONS = ['.dxf', '.shp'];

/** Header probe for `.ply` (the engine call in the app, a stub in tests). */
export type ProbePly = (filePath: string) => Promise<PlyProbe>;

export async function classifyFile(filePath: string, probePly: ProbePly): Promise<FileKind> {
  const lower = filePath.toLowerCase();
  if (lower.endsWith('.cnori')) return 'cnori';
  if (MESH_EXTENSIONS.some((e) => lower.endsWith(e))) return 'mesh';
  if (VECTOR_EXTENSIONS.some((e) => lower.endsWith(e))) return 'vector';
  if (lower.endsWith('.ply')) {
    // A header the probe rejects is reported as that error: neither loader could read the file.
    const probe = await probePly(filePath);
    return probe.faceCount > 0 ? 'mesh' : 'cloud';
  }
  return 'cloud';
}

/**
 * H-27b3: a point file whose estimated in-RAM size exceeds the engine's RAM budget is streamed
 * into a mapped `.cnori` instead of being loaded whole. Only formats with a batch reader stream.
 */
export function shouldIngest(probe: PointFileProbe): boolean {
  return probe.streamable && probe.ramBudgetBytes > 0 && probe.estimatedBytes > probe.ramBudgetBytes;
}
