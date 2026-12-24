/** Phase 12.3d: an accent colour of one's own. */
import fs from 'node:fs';
import { afterEach, describe, expect, it } from 'vitest';
import { ACCENT_VARS, accentVars, contrastRatio, readableAccent } from '@ui/accent';
import {
  DEFAULT_UI_PREFS,
  THEME_LIST,
  accentHexIn,
  applyUiPrefsToDom,
  customAccentMeta,
  parseStoredUiPrefs,
  useUiPrefsStore,
} from '@ui/stores/uiPrefsStore';

const s = () => useUiPrefsStore.getState();
const PICKS = ['#a855f7', '#000000', '#ffffff', '#0000ff', '#00ff00', '#ffff00', '#808080', '#1a1a2e', '#ff69b4', '#fefefe'];

describe('custom accent colour', () => {
  afterEach(() => s().resetUiPrefs());

  it('can be seen on the panels of every theme, and the text on it can be read', () => {
    for (const t of THEME_LIST) {
      for (const pick of PICKS) {
        const shown = accentHexIn(customAccentMeta(pick), t);
        expect(contrastRatio(shown, t.swatchPanel), `${pick} in ${t.id}`).toBeGreaterThanOrEqual(3);
        expect(contrastRatio(shown, accentVars(shown, t.isLight)['--accent-fg']), `text on ${pick} in ${t.id}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it('stays exactly as picked where it can already be seen', () => {
    expect(readableAccent('#FF69B4', '#13161B')).toBe('#ff69b4');
    expect(readableAccent('#0000FF', '#F7F9FC')).toBe('#0000ff');
    expect(readableAccent('#0000FF', '#13161B')).not.toBe('#0000ff');
    // Dark blue on a dark theme becomes a clear blue, not grey.
    const [r, , b] = [1, 3, 5].map((i) => parseInt(readableAccent('#0a0a50', '#13161B').slice(i, i + 2), 16));
    expect(b).toBe(255);
    expect(r).toBeLessThan(120);
  });

  it('sets the same variables as a built-in accent in themes.css, and takes them away again', () => {
    const css = fs.readFileSync('src/ui/styles/themes.css', 'utf8');
    const block = css.slice(css.indexOf(":root[data-accent='amber'] {"));
    const builtIn = [...block.slice(0, block.indexOf('}')).matchAll(/(--[a-z-]+):/g)].map((m) => m[1]);
    expect([...ACCENT_VARS].sort()).toEqual(builtIn.sort());

    const set = new Map<string, string>();
    const root = {
      dataset: {},
      style: { setProperty: (n: string, v: string) => void set.set(n, v), removeProperty: (n: string) => void set.delete(n) },
    } as unknown as HTMLElement;
    const prefs = { theme: 'graphite', accent: 'custom', customAccent: '#ff69b4', density: 'comfortable' } as const;
    applyUiPrefsToDom(prefs, root);
    expect(root.dataset.accent).toBe('custom');
    expect(set.get('--accent')).toBe('#ff69b4');
    expect(set.size).toBe(ACCENT_VARS.length);
    applyUiPrefsToDom({ ...prefs, accent: 'amber' }, root);
    expect(set.size).toBe(0);
  });

  it('is remembered, also while a built-in accent is in use; Reset Appearance forgets it', () => {
    s().setCustomAccent('#FF69B4');
    expect([s().accent, s().customAccent]).toEqual(['custom', '#ff69b4']);
    s().setAccent('amber');
    expect(s().customAccent).toBe('#ff69b4');
    s().setAccent('custom');
    expect(s().accent).toBe('custom');
    s().resetUiPrefs();
    expect([s().accent, s().customAccent]).toEqual(['sky', DEFAULT_UI_PREFS.customAccent]);
  });

  it('takes no broken colour, from the picker or from stored settings', () => {
    for (const bad of ['', 'red', '#fff', '#12345g', 'url(x)']) {
      s().setCustomAccent(bad);
      expect(s().accent, bad).toBe('sky');
      expect(parseStoredUiPrefs(JSON.stringify({ accent: 'custom', customAccent: bad })).customAccent).toBe(DEFAULT_UI_PREFS.customAccent);
    }
    expect(parseStoredUiPrefs('{"accent":"custom","customAccent":"#12ab9f"}')).toMatchObject({ accent: 'custom', customAccent: '#12ab9f' });
    // A color input shows black for capital letters.
    expect(parseStoredUiPrefs('{"accent":"custom","customAccent":"#12AB9F"}').customAccent).toBe('#12ab9f');
    expect(parseStoredUiPrefs('{"accent":"amber"}')).toMatchObject({ accent: 'amber', customAccent: DEFAULT_UI_PREFS.customAccent }); // settings from before
  });
});
