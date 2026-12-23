import React, { useEffect, useRef } from 'react';
import type { ThemeMeta } from '@ui/stores/uiPrefsStore';

function luminance(hex: string): number {
  const [r, g, b] = [1, 3, 5].map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** WCAG contrast ratio of two #rrggbb colours (1 to 21). */
export function contrastRatio(a: string, b: string): number {
  const [la, lb] = [luminance(a), luminance(b)];
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

export function contrastGrade(ratio: number): 'AAA' | 'AA' | 'Low' {
  return ratio >= 7 ? 'AAA' : ratio >= 4.5 ? 'AA' : 'Low';
}

/** Colours of one theme as CSS variables, so a tile or the preview can be drawn in that theme. */
export function themeSwatchVars(theme: ThemeMeta, accentHex: string): React.CSSProperties {
  return {
    '--c-app': theme.swatchApp,
    '--c-panel': theme.swatchPanel,
    '--c-surface': theme.swatchSurface,
    '--c-text': theme.swatchText,
    '--c-accent': accentHex,
  } as React.CSSProperties;
}

const RAMP = ['#2b4bff', '#12b5e8', '#27c46b', '#c3d82c', '#ffb21a', '#f2542d'];

/** A small scan-like terrain, coloured by height. Same picture every time. */
function drawSampleCloud(canvas: HTMLCanvasElement): void {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d');
  if (!ctx || w === 0) return;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const n = 104;
  const hash = (i: number, j: number) => Math.abs(Math.sin(i * 127.1 + j * 311.7) * 43758.5453) % 1;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const noise = hash(i, j);
      if (noise < 0.3) continue;
      const x = (i + noise) / n - 0.5;
      const y = (j + hash(j, i + 7)) / n - 0.5;
      const z =
        0.5 * Math.exp(-((x + 0.16) ** 2 + (y + 0.02) ** 2) * 22) +
        0.36 * Math.exp(-((x - 0.14) ** 2 + (y + 0.24) ** 2) * 26) +
        0.24 * Math.exp(-((x - 0.2) ** 2 + (y - 0.2) ** 2) * 34) +
        0.07 * Math.sin(x * 13 + 1) * Math.cos(y * 10);
      ctx.fillStyle = RAMP[Math.max(0, Math.min(RAMP.length - 1, Math.floor((z + 0.07) * 11)))];
      ctx.fillRect(w * (0.5 + (x - y) * 0.68), h * (0.62 + (x + y) * 0.36 - z * 0.5), 1.15, 1.15);
    }
  }
}

/** Miniature of the app window in the given colours: bars, tree, 3D view, tool panel. */
export const AppearancePreview: React.FC<{
  theme: ThemeMeta;
  accentHex: string;
  bgTop: string;
  bgBottom: string;
}> = ({ theme, accentHex, bgTop, bgBottom }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    if (canvasRef.current) drawSampleCloud(canvasRef.current);
  }, []);

  return (
    <div className="look-preview" style={themeSwatchVars(theme, accentHex)} aria-hidden="true">
      <div className="look-bar">
        <i className="look-brand" />
        <i style={{ width: 16 }} />
        <i style={{ width: 20 }} />
        <i style={{ width: 13 }} />
      </div>
      <div className="look-tools">
        {['file', 'file', 'measure', 'measure', 'edit', 'process', 'process', 'compare', 'gis', 'gis', 'util'].map((t, i) => (
          <i key={i} style={{ background: `var(--cat-${t})` }} />
        ))}
      </div>
      <div className="look-tree">
        <i style={{ width: '70%' }} />
        <i className="on" />
        <i style={{ width: '58%' }} />
        <i style={{ width: '76%' }} />
      </div>
      <div className="look-view" style={{ background: `linear-gradient(180deg, ${bgTop}, ${bgBottom})` }}>
        <canvas ref={canvasRef} />
      </div>
      <div className="look-panel">
        <i style={{ width: '64%' }} />
        <i style={{ width: '88%' }} />
        <i style={{ width: '46%' }} />
        <b />
      </div>
    </div>
  );
};
