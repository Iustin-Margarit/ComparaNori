/**
 * H-23: runtime proof (smoke test) that the renderer's hardening is in force: the CSP blocks eval
 * and inline script, window.open and navigation away from the app are refused by main, and the
 * app itself triggers no CSP violation while the smoke scene runs.
 */
import type { SmokeSecurityReport } from '@shared/ipc';

const violations: string[] = [];
let probing = false;

/** Call before anything else renders, so violations caused by the app at startup are recorded too. */
export function installCspViolationRecorder(): void {
  document.addEventListener('securitypolicyviolation', (e) => {
    if (probing) return;
    violations.push(`${e.effectiveDirective} blocked ${e.blockedURI || '(inline)'}${e.sample ? `: ${e.sample.slice(0, 60)}` : ''}`);
  });
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export async function runSecurityProbe(): Promise<SmokeSecurityReport> {
  const meta = document.querySelector('meta[http-equiv="Content-Security-Policy"]');
  const csp = meta?.getAttribute('content') ?? '';
  const scriptSrc = /(?:^|;)\s*script-src([^;]*)/.exec(csp)?.[1] ?? '';
  const cspStrict = csp.length > 0 && /'self'/.test(scriptSrc) && !/unsafe-(inline|eval)/.test(scriptSrc);

  probing = true;
  let evalBlocked = false;
  try {
    // eslint-disable-next-line @typescript-eslint/no-implied-eval
    evalBlocked = new Function('return 7')() !== 7;
  } catch {
    evalBlocked = true;
  }

  const w = window as unknown as { __cnoriInlineProbe?: number };
  const s = document.createElement('script');
  s.textContent = 'window.__cnoriInlineProbe = 1;';
  document.head.appendChild(s);
  await sleep(0);
  const inlineScriptBlocked = w.__cnoriInlineProbe !== 1;
  s.remove();

  const opened = window.open('https://example.invalid/', '_blank');
  const windowOpenBlocked = opened === null;

  // If main let this through, the page would unload and the smoke run would time out (fail).
  const before = window.location.href;
  window.location.assign('https://example.invalid/');
  await sleep(400);
  const navigationBlocked = window.location.href === before;
  probing = false;

  const ok =
    cspStrict && evalBlocked && inlineScriptBlocked && windowOpenBlocked && navigationBlocked && violations.length === 0;
  return {
    ok,
    cspStrict,
    evalBlocked,
    inlineScriptBlocked,
    windowOpenBlocked,
    navigationBlocked,
    unexpectedViolations: violations.slice(0, 20),
  };
}
