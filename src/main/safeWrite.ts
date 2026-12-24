/**
 * BL-138: a small file (report, picture, recipe) is written next to its place first and moved there
 * when it is complete, so a full disk or a power cut never leaves half a file under the user's name.
 */
import { randomBytes } from 'node:crypto';
import fs from 'node:fs/promises';

export async function writeFileSafely(filePath: string, data: string | Uint8Array): Promise<void> {
  const tmp = `${filePath}.cnoritmp-${process.pid}-${randomBytes(6).toString('hex')}`;
  const fh = await fs.open(tmp, 'wx'); // a failure here made no file, so there is none to remove
  try {
    try {
      await fh.writeFile(data);
      await fh.sync();
    } finally {
      await fh.close();
    }
    await fs.rename(tmp, filePath);
  } catch (err) {
    await fs.unlink(tmp).catch(() => {});
    throw err;
  }
}
