import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { menuKeyAction, rangeFill } from '../src/ui/components/ui';

const read = (p: string) => readFileSync(p, 'utf8').replace(/\r\n/g, '\n');

function luminance(hex: string): number {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrast(a: string, b: string): number {
  const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
  return (hi + 0.05) / (lo + 0.05);
}

describe('design pass: readable text', () => {
  const css = read('src/ui/styles/themes.css');
  const themes = [...css.matchAll(/:root\[data-theme='([\w-]+)'\] \{([\s\S]*?)\n\}/g)]
    .map((m) => ({ name: m[1], vars: new Map([...m[2].matchAll(/--([\w-]+): (#[0-9a-f]{6});/g)].map((v) => [v[1], v[2]])) }))
    .filter((t) => t.vars.has('bg-app'));

  it('covers all nine themes', () => {
    expect(themes.length).toBe(9);
  });

  it.each(themes)('$name: secondary and muted text reach WCAG AA (4.5:1) on every panel surface', ({ vars }) => {
    for (const text of ['text-secondary', 'text-muted']) {
      for (const bg of ['bg-app', 'bg-panel', 'bg-surface', 'bg-input']) {
        expect(contrast(vars.get(text)!, vars.get(bg)!), `${text} on ${bg}`).toBeGreaterThanOrEqual(4.5);
      }
    }
  });

  it('uses no text smaller than 11 px', () => {
    expect(read('src/ui/styles/tokens.css')).toMatch(/--text-xs: 11px;/);
    for (const f of ['tokens', 'primitives', 'workspace', 'pipeline', 'viewport-hud', 'dockview']) {
      const sizes = [...read(`src/ui/styles/${f}.css`).matchAll(/font-size: ([\d.]+)px/g)].map((m) => Number(m[1]));
      expect(sizes.filter((s) => s < 11), f).toEqual([]);
    }
  });
});

describe('design pass: menus', () => {
  it('Del, H and other scene keys stop at an open menu', () => {
    for (const key of ['Delete', 'h', 'H', 'f', '1', 'F2']) expect(menuKeyAction(key, false)).toBe('block');
  });

  it('arrows, Home, End, Enter and Esc drive the menu', () => {
    expect(['ArrowDown', 'ArrowUp', 'Home', 'End', 'ArrowLeft', 'ArrowRight', 'Enter', ' ', 'Escape'].map((k) => menuKeyAction(k, false)))
      .toEqual([1, -1, 'first', 'last', 'left', 'right', 'press', 'press', 'close']);
  });

  it('Ctrl shortcuts and Tab close the menu and still work', () => {
    expect(menuKeyAction('k', true)).toBe('leave');
    expect(menuKeyAction('Tab', false)).toBe('leave');
  });

  it('menu bar and DB Tree menu share one row style', () => {
    expect(read('src/ui/components/ui/ContextMenu.tsx')).toContain('ui-menu-item');
    expect(read('src/ui/components/TitleBar.tsx')).toContain('<MenuBar menus={menus}');
    expect(read('src/ui/styles/primitives.css')).not.toContain('.ui-context-item');
  });

  it('on/off commands show their state instead of "Enable" / "Disable" wording', () => {
    const src = read('src/ui/components/TitleBar.tsx');
    for (const id of ['ortho', 'edl', 'bbox', 'pivot', 'console', 'zen', 'clip']) {
      expect(src).toMatch(new RegExp(`id: '${id}',[^\\n]*checked: `));
    }
  });
});

describe('design pass: faders', () => {
  it('fills the track to the value and stays inside it', () => {
    const fill = (v: number, lo: number, hi: number) => (rangeFill(v, lo, hi) as Record<string, string>)['--fill'];
    expect(fill(15, 15, 100)).toBe('0.0%');
    expect(fill(57.5, 15, 100)).toBe('50.0%');
    expect(fill(400, 15, 100)).toBe('100.0%');
    expect(fill(-1, 0, 8)).toBe('0.0%');
    expect(fill(1, 1, 1)).toBe('0.0%');
  });

  it('gives the toolbar buttons of a group one width, whatever their labels', () => {
    const css = read('src/ui/styles/workspace.css');
    const group = /^\.tb-group \{([^}]*)\}/m.exec(css)?.[1] ?? '';
    expect(group).toMatch(/display: inline-grid;/);
    expect(group).toMatch(/grid-auto-columns: 1fr;/);
  });
});
