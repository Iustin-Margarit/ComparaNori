import type { CloudDisplaySettings, ColorDisplayMode, ScalarHistogramResult } from '@shared/ipc';
import { currentUnit, type LengthUnit } from '@shared/units';

/**
 * 10.12 P1-1: the Scalar Histogram panel works on one field at a time. Its sliders, Auto-Otsu and
 * Extract / Split must all use that field's units. The cloud's GPU display range is a different
 * thing: it belongs to whatever the GPU shows (`elevation` = Z, `scalar` = the octree's baked
 * scalar, which is intensity when the cloud has it, else Z). This module decides when the two are
 * the same field, so the panel can drive the GPU preview, and otherwise keeps a panel-local range.
 */

export interface HistogramCloudLike {
  id: string;
  display: Pick<CloudDisplaySettings, 'colorMode' | 'scalarDisplayMin' | 'scalarDisplayMax'>;
  octreeMeta: { hasIntensity: boolean; hasRgb: boolean; scalarName?: string } | null;
}

/** 11.0 review U-01: the field the octree tiles carry as their scalar ("Intensity", "Z" or a field). */
export function carriedScalarField(meta: HistogramCloudLike['octreeMeta']): string {
  return meta?.scalarName ?? (meta?.hasIntensity ? 'Intensity' : 'Z');
}

/** The histogram field the GPU is showing for this cloud, or null when it shows none of them. */
export function displayedHistogramField(cloud: HistogramCloudLike): string | null {
  const mode = cloud.display.colorMode;
  if (mode === 'elevation') return 'Z';
  if (mode === 'scalar') return carriedScalarField(cloud.octreeMeta);
  return null;
}

/**
 * 10.13 L4: the colour-ramp HUD title names the field on screen. A cloud without intensity bakes Z
 * as its scalar, so 'scalar' (and 'auto' without RGB) shows Z: the HUD said "SCALAR" over a Z range.
 */
export function scalarHudTitle(cloud: HistogramCloudLike, unit: LengthUnit = currentUnit()): string {
  const mode = cloud.display.colorMode;
  const field =
    mode === 'auto' && !cloud.octreeMeta?.hasRgb
      ? displayedHistogramField({ ...cloud, display: { ...cloud.display, colorMode: 'scalar' } })
      : displayedHistogramField(cloud);
  if (field === 'Z') return `Z (${unit.toUpperCase()})`;
  if (field === 'Intensity') return 'INTENSITY';
  if (field === 'GpsTime') return 'GPS TIME (S)';
  if (field === 'TimeStamp') return 'TIMESTAMP (S)';
  if (field === 'ScanAngle') return 'SCAN ANGLE (°)';
  return field ? field.toUpperCase() : 'SCALAR';
}

/** Display mode that makes the GPU show `field`, or null when the GPU cannot show it. */
export function displayModeForField(
  field: string,
  cloud: Pick<HistogramCloudLike, 'octreeMeta'>
): ColorDisplayMode | null {
  if (field === 'Z') return 'elevation';
  if (field === carriedScalarField(cloud.octreeMeta)) return 'scalar';
  return null;
}

/** Field the panel opens on for a newly selected cloud: what the GPU shows, else the first field. */
export function initialHistogramField(cloud: HistogramCloudLike, available: readonly string[]): string {
  const shown = displayedHistogramField(cloud);
  if (shown && available.includes(shown)) return shown;
  return available[0] ?? 'Z';
}

export interface KeyedHistogram {
  entityId: string;
  cloudId: number;
  /** The cloud version it was computed from: an edit, undo or redo changes the values. */
  version: number;
  field: string;
  result: ScalarHistogramResult;
}

/** A histogram counts only for the cloud, version and field it was computed for (never a stale one). */
export function histogramFor(
  keyed: KeyedHistogram | null,
  entityId: string,
  cloudId: number | null,
  version: number,
  field: string
): ScalarHistogramResult | null {
  if (!keyed || cloudId === null) return null;
  if (keyed.entityId !== entityId || keyed.cloudId !== cloudId || keyed.field !== field) return null;
  if (keyed.version !== version) return null;
  return keyed.result.valid ? keyed.result : null;
}

export interface LocalRange {
  entityId: string;
  field: string;
  min: number;
  max: number;
}

export interface HistogramRangeState {
  /** True when the sliders edit the cloud's GPU display range (same field). */
  linked: boolean;
  /** Field bounds for the sliders, or null while unknown (histogram still loading). */
  bounds: { min: number; max: number } | null;
  /** Current selected range in the field's units, or null while unknown. */
  range: { min: number; max: number } | null;
}

export function resolveHistogramRange(
  cloud: HistogramCloudLike,
  field: string,
  hist: ScalarHistogramResult | null,
  local: LocalRange | null
): HistogramRangeState {
  const linked = displayedHistogramField(cloud) === field;
  const bounds = hist ? { min: hist.min, max: hist.max > hist.min ? hist.max : hist.min + 1e-6 } : null;
  if (linked) {
    const d = cloud.display;
    const lo = Math.min(d.scalarDisplayMin, d.scalarDisplayMax);
    const hi = Math.max(d.scalarDisplayMin, d.scalarDisplayMax);
    return {
      linked,
      bounds: bounds ?? { min: lo, max: hi > lo ? hi : lo + 1e-6 },
      range: { min: lo, max: hi },
    };
  }
  if (local && local.entityId === cloud.id && local.field === field) {
    return { linked, bounds, range: { min: Math.min(local.min, local.max), max: Math.max(local.min, local.max) } };
  }
  return { linked, bounds, range: bounds ? { ...bounds } : null };
}
