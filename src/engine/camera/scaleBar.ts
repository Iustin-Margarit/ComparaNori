/**
 * 10.12 P2-7: one scale-bar rule for the live viewport overlay and the high-res snapshot.
 * The bar length is a "nice" 1/2/5 x 10^n world length close to `targetPx` on screen, and its
 * label switches to cm and mm so sub-centimetre bars no longer read "0 cm".
 */
import { currentUnit, type LengthUnit } from '@shared/units';

export interface ScaleBarSpec {
  /** Bar length in world units. */
  meters: number;
  /** Bar length in pixels at the given scale. */
  px: number;
  label: string;
}

function trimNumber(v: number): string {
  // 1/2/5 x 10^n values: at most one significant decimal is ever needed.
  return String(Math.round(v * 1000) / 1000);
}

/** Formats a scene length: metres with m / cm / mm, another unit (12.1c: feet) with decimals. */
export function formatScaleLength(meters: number, unit: LengthUnit = currentUnit()): string {
  if (!Number.isFinite(meters) || meters <= 0) return `0 ${unit}`;
  if (unit !== 'm') return `${Number(meters.toPrecision(3))} ${unit}`;
  if (meters >= 1) return `${trimNumber(meters)} m`;
  if (meters >= 0.01) return `${trimNumber(meters * 100)} cm`;
  return `${trimNumber(meters * 1000)} mm`;
}

/** Picks a 1/2/5 x 10^n bar no longer than `targetPx` pixels. Null when the scale is unusable. */
export function niceScaleBar(worldPerPx: number, targetPx: number): ScaleBarSpec | null {
  if (!Number.isFinite(worldPerPx) || worldPerPx <= 0 || !(targetPx > 0)) return null;
  const raw = worldPerPx * targetPx;
  const pow10 = Math.pow(10, Math.floor(Math.log10(raw)));
  const ratio = raw / pow10;
  const mult = ratio >= 5 ? 5 : ratio >= 2 ? 2 : 1;
  const meters = mult * pow10;
  return { meters, px: meters / worldPerPx, label: formatScaleLength(meters) };
}
