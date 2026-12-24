/**
 * BL-140: the numbers a colour ramp stands for. The GPU works on local heights; people read real
 * ones, so everything shown with a height adds the Z part of the Global Shift.
 */
import type { CloudDisplaySettings, ColorDisplayMode, OctreeMeta } from '@shared/ipc';
import { carriedScalarField } from '@ui/components/histogramBinding';

interface RampCloud {
  display: Pick<CloudDisplaySettings, 'colorMode' | 'scalarDisplayMin' | 'scalarDisplayMax'>;
  octreeMeta: OctreeMeta | null;
}

/** The field a colour mode shows through the ramp, or null (RGB, one colour). */
export function rampField(mode: ColorDisplayMode, meta: OctreeMeta | null): string | null {
  if (mode === 'elevation') return 'Z';
  if (mode === 'scalar' || (mode === 'auto' && !meta?.hasRgb)) return carriedScalarField(meta);
  return null;
}

/** What to add to a ramp value so that it reads as in the file: the Z shift for heights, else 0. */
export function rampOffsetOf(cloud: RampCloud): number {
  return rampField(cloud.display.colorMode, cloud.octreeMeta) === 'Z' ? (cloud.octreeMeta?.globalShift[2] ?? 0) : 0;
}

/** The two ends of the colour scale as people read them. */
export function colorBarRange(cloud: RampCloud): { min: number; max: number } {
  const off = rampOffsetOf(cloud);
  return { min: cloud.display.scalarDisplayMin + off, max: cloud.display.scalarDisplayMax + off };
}

/** From the lowest to the highest value of what `colorMode` shows, for a display change. */
function fullRange(meta: OctreeMeta, colorMode: ColorDisplayMode): Pick<CloudDisplaySettings, 'scalarDisplayMin' | 'scalarDisplayMax'> {
  const b = meta.localBounds;
  const lo = colorMode === 'elevation' ? (b.valid ? b.minZ : 0) : meta.scalarMin;
  const hi = colorMode === 'elevation' ? (b.valid ? b.maxZ : 1) : meta.scalarMax;
  return { scalarDisplayMin: lo, scalarDisplayMax: hi > lo ? hi : lo + 1 };
}

/**
 * BL-144: the display of a cloud whose points changed. A colour range that covered all of the field
 * covers all of it again, and so does the range of a field that was not shown before. One that was
 * narrowed on heights stays at the same real heights.
 */
export function displayAfterEdit(display: CloudDisplaySettings, before: OctreeMeta | null, after: OctreeMeta | null): CloudDisplaySettings {
  const field = rampField(display.colorMode, after);
  if (!before || !after || before === after || !field) return display;
  const old = fullRange(before, display.colorMode);
  const wasFull = display.scalarDisplayMin === old.scalarDisplayMin && display.scalarDisplayMax === old.scalarDisplayMax;
  if (wasFull || field !== rampField(display.colorMode, before)) return { ...display, ...fullRange(after, display.colorMode) };
  const dz = field === 'Z' ? before.globalShift[2] - after.globalShift[2] : 0;
  return dz === 0 ? display : { ...display, scalarDisplayMin: display.scalarDisplayMin + dz, scalarDisplayMax: display.scalarDisplayMax + dz };
}

/**
 * BL-144: the display of a cloud from a project. Until Min / Max also coloured the heights, they
 * could hold the range of the field shown before; such a project keeps the colours it had. With
 * "hide outside range" on, the range decided which points were seen, so it is kept.
 */
export function displayFromProject(display: CloudDisplaySettings, meta: OctreeMeta, heightRange: boolean): CloudDisplaySettings {
  if (display.colorMode !== 'elevation' || heightRange || display.hideOutsideScalarRange) return display;
  return { ...display, ...fullRange(meta, 'elevation') };
}

/** Display change for a new colour mode: a different field starts with its own full range. */
export function colorModePatch(cloud: RampCloud, colorMode: ColorDisplayMode): Partial<CloudDisplaySettings> {
  const meta = cloud.octreeMeta;
  const field = rampField(colorMode, meta);
  if (!meta || !field || field === rampField(cloud.display.colorMode, meta)) return { colorMode };
  return { colorMode, ...fullRange(meta, colorMode) };
}
