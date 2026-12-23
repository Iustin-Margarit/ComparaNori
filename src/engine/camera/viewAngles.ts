/**
 * Where the camera looks, as shown next to the axes of the 3D view.
 * Heading is clockwise from +Y (grid north in projected coordinates), 0 to 359. Tilt is negative
 * when looking down, so the top view reads -90.
 */
export function viewAngles(yaw: number, pitch: number): { heading: number; tilt: number } {
  const deg = 180 / Math.PI;
  // The camera sits at `yaw` around the target and looks back at it.
  const heading = Math.atan2(-Math.cos(yaw), -Math.sin(yaw)) * deg;
  // The camera stops half a degree short of vertical; top and bottom still read as 90.
  const tilt = -Math.sign(pitch) * Math.round(Math.abs(pitch) * deg + 1e-6);
  return { heading: ((Math.round(heading) % 360) + 360) % 360, tilt: tilt === 0 ? 0 : tilt };
}

export const formatHeading = (deg: number): string => `${String(deg).padStart(3, '0')}\u00b0`;
export const formatTilt = (deg: number): string => `${deg < 0 ? '\u2212' : ''}${Math.abs(deg)}\u00b0`;
