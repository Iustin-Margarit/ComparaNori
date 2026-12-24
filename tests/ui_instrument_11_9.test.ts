import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { ACCENT_LIST, THEME_LIST, VIEWPORT_BG_LIST, useUiPrefsStore } from '../src/ui/stores/uiPrefsStore';
import { contrastRatio } from '../src/ui/accent';
import { contrastGrade } from '../src/ui/components/AppearancePreview';
import { CadCamera } from '../src/engine/camera/cadCamera';
import { formatHeading, formatTilt, viewAngles } from '../src/engine/camera/viewAngles';

const read = (p: string) => readFileSync(p, 'utf8').replace(/\r\n/g, '\n');
const css = (f: string) => read(`src/ui/styles/${f}.css`);

const block = (selector: string): string => {
  const src = css('themes');
  const at = src.indexOf(`${selector} {`);
  expect(at, selector).toBeGreaterThanOrEqual(0);
  return src.slice(at, src.indexOf('\n}', at));
};
const varOf = (body: string, name: string) => new RegExp(`--${name}: (#[0-9a-f]{6});`).exec(body)?.[1];

describe('colour settings show the real colours', () => {
  it.each(THEME_LIST.map((t) => [t.id, t] as const))('%s: the tile uses the colours of its theme', (id, t) => {
    const body = block(`:root[data-theme='${id}']`);
    expect(varOf(body, 'bg-app')).toBe(t.swatchApp.toLowerCase());
    expect(varOf(body, 'bg-panel')).toBe(t.swatchPanel.toLowerCase());
    expect(varOf(body, 'bg-surface')).toBe(t.swatchSurface.toLowerCase());
    expect(varOf(body, 'text-primary')).toBe(t.swatchText.toLowerCase());
  });

  it.each(ACCENT_LIST.map((a) => [a.id, a] as const))('%s: the accent tile matches the accent in dark and light themes', (id, a) => {
    expect(varOf(block(`:root[data-accent='${id}']`), 'accent')).toBe(a.darkHex.toLowerCase());
    expect(varOf(block(`:root[data-theme='paper'][data-accent='${id}']`), 'accent')).toBe(a.lightHex.toLowerCase());
  });

  it('measures text contrast by the WCAG formula', () => {
    expect(contrastRatio('#000000', '#ffffff')).toBeCloseTo(21, 5);
    expect(contrastRatio('#ffffff', '#000000')).toBeCloseTo(21, 5);
    expect(contrastRatio('#777777', '#ffffff')).toBeCloseTo(4.48, 2);
    expect([contrastGrade(7), contrastGrade(4.5), contrastGrade(4.48)]).toEqual(['AAA', 'AA', 'Low']);
    for (const t of THEME_LIST) expect(contrastRatio(t.swatchText, t.swatchPanel), t.id).toBeGreaterThanOrEqual(7);
  });

  it('Reset Appearance leaves the open tool panel, the console and zen mode alone', () => {
    const s = () => useUiPrefsStore.getState();
    s().setTheme('forest');
    s().setAccent('amber');
    s().setDensity('compact');
    s().setActiveWorkbench('gis');
    s().setConsoleOpen(true);
    s().setConsoleHeight(310);
    const height = s().consoleHeight;
    s().resetUiPrefs();
    expect([s().theme, s().accent, s().density]).toEqual(['graphite', 'sky', 'comfortable']);
    expect([s().activeWorkbench, s().consoleOpen, s().consoleHeight]).toEqual(['gis', true, height]);
    s().setConsoleOpen(false);
  });

  it('every colour tile can be named and says whether it is chosen', () => {
    const src = read('src/ui/components/SettingsModal.tsx');
    expect(src.match(/aria-pressed=\{/g)?.length).toBe(3);
    expect(src).toContain('aria-label={a.name}');
    expect(src).toContain('aria-label={bg.name}');
    expect(new Set(VIEWPORT_BG_LIST.map((b) => b.name)).size).toBe(VIEWPORT_BG_LIST.length);
  });
});

describe('camera heading and tilt', () => {
  const at = (view: Parameters<CadCamera['setStandardView']>[0]) => {
    const cam = new CadCamera();
    cam.setStandardView(view);
    return viewAngles(cam.yaw, cam.pitch);
  };

  it('standard views read as compass directions, clockwise from +Y', () => {
    expect(at('front')).toEqual({ heading: 0, tilt: 0 });
    expect(at('left')).toEqual({ heading: 90, tilt: 0 });
    expect(at('back')).toEqual({ heading: 180, tilt: 0 });
    expect(at('right')).toEqual({ heading: 270, tilt: 0 });
    expect(at('iso').heading).toBe(315);
  });

  it('straight down is -90 and straight up is 90, although the camera stops just short', () => {
    expect(at('top')).toEqual({ heading: 0, tilt: -90 });
    expect(at('bottom').tilt).toBe(90);
  });

  it('agrees with the direction the camera really looks, for any orbit', () => {
    const cam = new CadCamera();
    for (const [yaw, pitch] of [[0.3, 0.2], [2.4, -0.7], [-9.1, 1.1], [20, 0]]) {
      cam.yaw = yaw;
      cam.pitch = pitch;
      const [x, y, z] = cam.getBasis().forward;
      const { heading, tilt } = viewAngles(yaw, pitch);
      const real = ((Math.atan2(x, y) * 180) / Math.PI + 360) % 360;
      expect(Math.abs(((heading - real + 540) % 360) - 180)).toBeLessThanOrEqual(0.51);
      expect(Math.abs(tilt - (Math.asin(z) * 180) / Math.PI)).toBeLessThanOrEqual(0.51);
      expect(heading).toBeGreaterThanOrEqual(0);
      expect(heading).toBeLessThan(360);
    }
  });

  it('formats with fixed width and a real minus sign', () => {
    expect([formatHeading(0), formatHeading(45), formatHeading(315)]).toEqual(['000°', '045°', '315°']);
    expect([formatTilt(-28), formatTilt(0), formatTilt(90)]).toEqual(['\u221228°', '0°', '90°']);
  });
});

describe('instrument look', () => {
  it('cuts one corner with a real bevel, never with clip-path', () => {
    expect(css('tokens')).toMatch(/:root \.fui-reticle \{[^}]*corner-bottom-right-shape: bevel;/);
    for (const f of ['tokens', 'primitives', 'workspace', 'viewport-hud', 'dockview']) {
      expect(css(f), f).not.toMatch(/clip-path\s*:/);
    }
  });

  it('uses local fonts only, with a fallback for systems without DIN', () => {
    expect(css('tokens')).toMatch(/--font-label: 'Bahnschrift',[^;]*var\(--font-sans\);/);
    for (const f of ['tokens', 'primitives', 'workspace']) expect(css(f), f).not.toMatch(/@font-face|url\(/);
  });

  it('keeps capitals to one shared rule for short group labels', () => {
    const all = ['tokens', 'primitives', 'workspace', 'viewport-hud', 'dockview'].map(css).join('\n');
    expect(all.match(/text-transform: uppercase/g)?.length).toBe(1);
    const labels = [
      ...read('src/ui/components/TitleBar.tsx').matchAll(/kind: 'section', id: '[^']+', label: '([^']+)'/g),
      ...read('src/ui/components/SettingsModal.tsx').matchAll(/settings-group-title">\s*([^<{\n]+)/g),
    ].map((m) => m[1].trim());
    expect(labels.length).toBeGreaterThan(8);
    for (const l of labels) expect(l.split(' ').length, l).toBeLessThanOrEqual(2);
  });

  it('frames the active tool in the colour of its own group', () => {
    const src = css('workspace');
    for (const cat of ['process', 'compare', 'gis', 'util']) {
      expect(src).toContain(`.tb-group.cat-${cat} .tb-btn { --tone: var(--cat-${cat}); }`);
    }
    expect(/\.tb-btn\.active,\n\.tb-btn:active:not\(:disabled\) \{[^}]*\}/.exec(src)?.[0]).toContain('var(--tone)');
  });

  it('hover never hides the active look: a clicked button shows it with the pointer still on it', () => {
    const all = ['primitives', 'workspace', 'viewport-hud'].map(css).join('\n');
    const withActive = new Set([...all.matchAll(/^(\.[\w-]+)\.active\b/gm)].map((m) => m[1]));
    expect(withActive.has('.tb-btn') && withActive.has('.mini-btn')).toBe(true);
    // "X:hover:not(:disabled)" outranks "X.active", so it has to leave the active button out.
    const hiding = [...all.matchAll(/^(\.[\w-]+):hover:not\(:disabled\) \{/gm)].map((m) => m[1]).filter((s) => withActive.has(s));
    expect(hiding).toEqual([]);
  });

  it('the corner marks appear in place: nothing drawn with positioned marks animates its whole background', () => {
    const all = ['tokens', 'primitives', 'workspace', 'viewport-hud', 'dockview'].map(css).join('\n').replace(/\/\*[\s\S]*?\*\//g, '');
    const rules = [...all.matchAll(/([^{}]+)\{([^{}]*)\}/g)].map((m) => ({
      bases: m[1].split(',').map((s) => /\.[\w-]+/.exec(s)?.[0]).filter((s): s is string => !!s),
      body: m[2],
    }));
    const framed = new Set(rules.filter((r) => /background:\s*var\(--t\) 0 0/.test(r.body)).flatMap((r) => r.bases));
    expect(framed.has('.tb-btn')).toBe(true);
    // `transition: background` includes background-position, so the marks would glide in from one corner.
    const sliding = rules
      .filter((r) => /transition:[^;]*\b(?:all|background(?!-color))\b/.test(r.body))
      .flatMap((r) => r.bases)
      .filter((b) => framed.has(b));
    expect(sliding).toEqual([]);
  });
});
