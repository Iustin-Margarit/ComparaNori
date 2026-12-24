/**
 * 11.0a: the app's name and its own cache-file extension in one place, so a rename touches this
 * file (and the native cache magic, which is internal) instead of every dialog and menu.
 * Users save to industry formats (LAS/LAZ, E57, PLY, XYZ, PCD); the cache is an optional extra.
 */
export const APP_NAME = 'ComparaNori';
/** Extension of the app's fast-reopen octree cache, without the dot. */
export const CACHE_EXT = 'cnori';
/** Extension of a single-file multi-entity ComparaNori project, without the dot. */
export const PROJECT_EXT = 'cnoriproj';
/** Folders a project is packed from and unpacked into, in the system's temporary folder. */
export const PROJECT_SAVE_DIR = 'cnori-proj-save-';
export const PROJECT_OPEN_DIR = 'cnori-proj-open-';
/** True for a file unpacked from a project: it is gone once the project is open. */
export const isProjectWorkingFile = (filePath: string): boolean => filePath.split(/[\\/]/).some((part) => part.startsWith(PROJECT_OPEN_DIR));
/** Point-cloud export formats, most widely used first (the save dialog lists them in this order). */
export const CLOUD_EXPORT_FORMATS: ReadonlyArray<{ name: string; extensions: string[] }> = [
  { name: 'LAS / LAZ: airborne & mobile LiDAR standard (.las, .laz)', extensions: ['las', 'laz'] },
  { name: 'ASTM E57: terrestrial scanner standard (.e57)', extensions: ['e57'] },
  { name: 'PLY: research & 3D tools (.ply)', extensions: ['ply'] },
  { name: 'ASCII XYZ: plain text, opens anywhere (.xyz)', extensions: ['xyz'] },
  { name: 'PCL Point Cloud (.pcd)', extensions: ['pcd'] },
];

/**
 * The format a cloud is saved in by default: the format it came from when we can write it, else
 * the closest standard (scanner formats → E57, text → XYZ, anything else → LAZ).
 */
export function defaultCloudExportExt(sourcePath: string): string {
  const m = /\.([a-z0-9]+)$/i.exec(sourcePath);
  const ext = m ? m[1].toLowerCase() : '';
  if (['las', 'laz', 'e57', 'ply', 'xyz', 'pcd'].includes(ext)) return ext;
  if (ext === 'ptx' || ext === 'pts') return 'e57';
  if (['txt', 'csv', 'asc', 'neu'].includes(ext)) return 'xyz';
  return 'laz';
}

/** Formats whose writer stores every scalar field: computed ones and those of the LAS point record. */
const FIELD_KEEPING_EXTS = ['las', 'laz', 'ply', 'e57', 'pcd', 'xyz'];

/** Which of a cloud's scalar `fields` our writer of `.ext` leaves out (BL-118: all of them in a format not listed). */
export function scalarFieldsNotSaved(ext: string, fields: readonly string[]): string[] {
  const e = ext.toLowerCase();
  return FIELD_KEEPING_EXTS.includes(e) ? [] : [...fields];
}

/** BL-126: formats whose writer stores normals. */
export function normalsSaved(ext: string): boolean {
  return ['ply', 'e57', 'pcd'].includes(ext.toLowerCase());
}

/**
 * 11.0 review F-05: the save dialog's filters with the format of `defaultName` first, so Windows'
 * "Save as type" starts on it (it starts on the first filter and appends its extension when the
 * user retypes the name). Unknown extensions keep the standard order.
 */
export function cloudExportFiltersFor(defaultName: string): Array<{ name: string; extensions: string[] }> {
  const m = /\.([a-z0-9]+)$/i.exec(defaultName);
  const ext = m ? m[1].toLowerCase() : '';
  const all = CLOUD_EXPORT_FORMATS.map((f) => ({ name: f.name, extensions: [...f.extensions] }));
  const i = all.findIndex((f) => f.extensions.includes(ext));
  if (i <= 0) return all;
  return [all[i], ...all.slice(0, i), ...all.slice(i + 1)];
}

/** Known point-cloud file extensions a cloud's name may already end with (`autzen.laz`). */
const CLOUD_NAME_EXTS = ['las', 'laz', 'e57', 'ply', 'xyz', 'pcd', 'ptx', 'pts', 'txt', 'csv', 'asc', 'neu', 'cnori'];

/** Known mesh file extensions a mesh's name may already end with (`bunny.ply`). */
const MESH_NAME_EXTS = ['obj', 'stl', 'ply', 'glb', 'gltf'];

/**
 * The suggested file name for saving `name` as `.ext`, without doubling an extension. Only a known
 * file extension is dropped: `scan.extract` and `wall_0.25` keep their endings.
 */
function saveFileName(name: string, ext: string, known: readonly string[]): string {
  const m = /^(.*)\.([a-z0-9]+)$/i.exec(name);
  const base = m && m[1] && known.includes(m[2].toLowerCase()) ? m[1] : name;
  return `${base}.${ext}`;
}

export function cloudSaveFileName(name: string, ext: string): string {
  return saveFileName(name, ext, CLOUD_NAME_EXTS);
}

export function meshSaveFileName(name: string, ext: string): string {
  return saveFileName(name, ext, MESH_NAME_EXTS);
}
