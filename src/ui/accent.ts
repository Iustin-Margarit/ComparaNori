/** Colour maths for the accent: text contrast, and the shades that belong to a colour of one's own. */

type Rgb = readonly [number, number, number];

const rgbOf = (hex: string): Rgb => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as unknown as Rgb;
const hexOf = (rgb: Rgb): string => `#${rgb.map((c) => Math.round(c).toString(16).padStart(2, '0')).join('')}`;

function luminance(hex: string): number {
  const [r, g, b] = rgbOf(hex).map((v) => {
    const c = v / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

/** WCAG contrast ratio of two #rrggbb colours (1 to 21). */
export function contrastRatio(a: string, b: string): number {
  const [la, lb] = [luminance(a), luminance(b)];
  return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05);
}

/** `hex` moved towards `to` by `share` (0 to 1). */
function mix(hex: string, to: string, share: number): string {
  const [a, b] = [rgbOf(hex), rgbOf(to)];
  return hexOf([a[0] + (b[0] - a[0]) * share, a[1] + (b[1] - a[1]) * share, a[2] + (b[2] - a[2]) * share]);
}

export const isHexColor = (v: unknown): v is string => typeof v === 'string' && /^#[0-9a-f]{6}$/i.test(v);

/**
 * The picked colour, made lighter or darker only as far as it must be to be seen on a theme's
 * panels (3 : 1, the WCAG limit for controls). Else dark blue on a dark theme hides every active
 * button. It keeps its hue: on dark panels it first gets brighter, and only then paler.
 */
export function readableAccent(hex: string, panelHex: string): string {
  const rgb = rgbOf(hex);
  const top = Math.max(...rgb);
  const bright = top > 0 ? hexOf([(rgb[0] * 255) / top, (rgb[1] * 255) / top, (rgb[2] * 255) / top]) : '#000000';
  const way = luminance(panelHex) < 0.2 ? [hex.toLowerCase(), bright, '#ffffff'] : [hex.toLowerCase(), '#000000'];
  for (let leg = 1; leg < way.length; leg++) {
    for (let step = 0; step <= 20; step++) {
      const shown = mix(way[leg - 1], way[leg], step / 20);
      if (contrastRatio(shown, panelHex) >= 3) return shown;
    }
  }
  return way[way.length - 1];
}

export const ACCENT_VARS = ['--accent', '--accent-hover', '--accent-soft', '--accent-border', '--accent-fg', '--accent-glow', '--reticle-tick'] as const;

/** The variables that themes.css has for each built-in accent, for a colour that is not in it. */
export function accentVars(hex: string, light: boolean): Record<(typeof ACCENT_VARS)[number], string> {
  const see = (alpha: number): string => `rgba(${rgbOf(hex).join(', ')}, ${alpha})`;
  return {
    '--accent': hex,
    '--accent-hover': mix(hex, light ? '#000000' : '#ffffff', 0.2),
    '--accent-soft': see(light ? 0.12 : 0.14),
    '--accent-border': see(light ? 0.4 : 0.46),
    '--accent-fg': contrastRatio(hex, '#ffffff') >= contrastRatio(hex, '#000000') ? '#ffffff' : '#000000',
    '--accent-glow': see(light ? 0.16 : 0.22),
    '--reticle-tick': see(light ? 0.5 : 0.58),
  };
}
