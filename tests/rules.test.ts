import { describe, it, expect } from 'vitest';
import { execFileSync } from 'node:child_process';
import path from 'node:path';

// Runs scripts/check-rules.mjs (AGENTS.md §2a hard-rule ratchet) as part of every vitest run,
// so a rule regression fails `npm run test:ts` even if `npm run check:rules` is skipped.
describe('hard-rule ratchet (scripts/check-rules.mjs)', () => {
  it('has no new violations and no stale baselines', () => {
    const script = path.resolve(__dirname, '..', 'scripts', 'check-rules.mjs');
    let output = '';
    let ok = true;
    try {
      output = execFileSync(process.execPath, [script], { encoding: 'utf8' });
    } catch (err) {
      ok = false;
      const e = err as { stdout?: string; stderr?: string };
      output = `${e.stdout ?? ''}\n${e.stderr ?? ''}`;
    }
    expect(ok, output).toBe(true);
  });
});
