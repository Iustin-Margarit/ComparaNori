import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pairBlockedReason } from '@ui/components/pairPicker';
import { DEFAULT_UI_PREFS, parseStoredUiPrefs } from '@ui/stores/uiPrefsStore';

const read = (p: string) => readFileSync(resolve(__dirname, '..', p), 'utf-8');

describe('11.0 UI polish: disabled run buttons say why', () => {
  it('pairBlockedReason names what is missing, and is empty when the pair can run', () => {
    expect(pairBlockedReason({ ref: 'a', target: 'b' }, 2, 'reference cloud', 'aligned cloud')).toBe('');
    expect(pairBlockedReason({ ref: '', target: '' }, 1, 'reference cloud', 'aligned cloud')).toMatch(/at least two visible clouds/);
    expect(pairBlockedReason({ ref: '', target: '' }, 3, 'reference cloud', 'aligned cloud')).toBe(
      'Choose the reference cloud and the aligned cloud above.'
    );
    expect(pairBlockedReason({ ref: '', target: 'b' }, 3, 'reference cloud', 'aligned cloud')).toBe('Choose the reference cloud above.');
    expect(pairBlockedReason({ ref: 'a', target: '' }, 3, 'reference cloud', 'aligned cloud')).toBe('Choose the aligned cloud above.');
    expect(pairBlockedReason({ ref: 'a', target: 'a' }, 3, 'reference cloud', 'aligned cloud')).toMatch(/must be different/);
  });

  it('the Align, ICP, Compare and manual-pair buttons show their reason under them', () => {
    const src = read('src/ui/components/RegistrationComparePanel.tsx');
    expect(src).toMatch(/<RunHint reason=\{alignBlocked\} \/>/);
    expect(src).toMatch(/<RunHint reason=\{icpBlocked\} \/>/);
    expect(src).toMatch(/<RunHint reason=\{cmpBlocked\} \/>/);
    expect(src).toMatch(/Pick at least 3 point pairs/);
    // Long labels that wrapped to two lines are short now.
    expect(src).toContain('Transform… (Ctrl+T)');
    expect(src).toMatch(/^\s*\+ Add Pair$/m);
    expect(src).not.toContain('Open Apply Transformation Dialog');
  });
});

describe('11.0 UI polish: the colour bar stays clear of the Display panel', () => {
  it('moves the scalar bar left while the Display popover is open', () => {
    const css = read('src/ui/styles/viewport-hud.css');
    expect(css).toMatch(/\.viewport-frame:has\(\.vp-display-popover\) \.vp-scalar-hud \{\s*right: 274px;/);
  });
});

describe('11.0 UI polish: the viewport readout pill is opt-in', () => {
  it('is off by default, since the status bar shows the same readout', () => {
    expect(DEFAULT_UI_PREFS.showTelemetryHud).toBe(false);
  });

  it('drops the old stored default (on) but keeps a choice the user made', () => {
    expect(parseStoredUiPrefs(JSON.stringify({ showTelemetryHud: true })).showTelemetryHud).toBe(false);
    const chosen = parseStoredUiPrefs(JSON.stringify({ showTelemetryHud: true, telemetryPillChosen: true }));
    expect(chosen.showTelemetryHud).toBe(true);
    expect(chosen.telemetryPillChosen).toBe(true);
  });
});
