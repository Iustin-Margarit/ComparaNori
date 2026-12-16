/**
 * Canonical key for a file-access grant (ADR-0001 §4a), shared by main (grant log) and the
 * native host (enforcement) so both agree on identity: resolved, and case-folded on Windows.
 * Node-only (uses node:path) — never import from renderer code.
 */
import path from 'node:path';

export function grantKey(p: string): string {
  const resolved = path.resolve(p);
  return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}
