/** Phase 8.7: the flythrough drawn over the 3D view: its line, its views, and what the video frames. */
import { CadCamera } from '@engine/camera/cadCamera';
import { eyeOf, type CameraPath, type Vec3 } from '@engine/film/cameraPath';
import { projectClippedSegmentToScreen, projectWorldToScreen } from '@engine/tools/interactiveMath';

const STEPS_BETWEEN_VIEWS = 32;

let memo: { path: CameraPath; line: Vec3[]; stops: Vec3[] } | null = null;

/** Where the camera is along the trip, and at each view. */
export function tripShape(path: CameraPath): { line: Vec3[]; stops: Vec3[] } {
  if (memo?.path === path) return memo;
  const line: Vec3[] = [];
  for (let i = 0; i + 1 < path.times.length; ++i) {
    const [a, b] = [path.times[i], path.times[i + 1]];
    for (let k = 0; k < STEPS_BETWEEN_VIEWS; ++k) line.push(eyeOf(path.at(a + ((b - a) * k) / STEPS_BETWEEN_VIEWS)));
  }
  line.push(eyeOf(path.at(path.duration)));
  memo = { path, line, stops: path.times.map((t) => eyeOf(path.at(t))) };
  return memo;
}

export interface OverlayInk {
  accent: string;
  halo: string;
}

export function drawTrip(ctx: CanvasRenderingContext2D, cam: CadCamera, path: CameraPath, w: number, h: number, ink: OverlayInk): void {
  const { line, stops } = tripShape(path);
  const vp = cam.getViewProjectionMatrix(w / Math.max(h, 1), true);
  ctx.save();
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.beginPath();
  for (let i = 0; i + 1 < line.length; ++i) {
    const s = projectClippedSegmentToScreen(vp, line[i], line[i + 1], w, h);
    if (!s) continue;
    ctx.moveTo(s.x0, s.y0);
    ctx.lineTo(s.x1, s.y1);
  }
  ctx.strokeStyle = ink.halo;
  ctx.lineWidth = 4.5;
  ctx.stroke();
  ctx.strokeStyle = ink.accent;
  ctx.lineWidth = 2;
  ctx.stroke();

  // Views at the same place (the two ends of a circle) share one mark: "1, 5".
  const marks: Array<{ x: number; y: number; label: string }> = [];
  stops.forEach((eye, i) => {
    const s = projectWorldToScreen(cam, eye, w, h);
    if (!s.visible || s.x < -20 || s.y < -20 || s.x > w + 20 || s.y > h + 20) return;
    const same = marks.find((m) => Math.hypot(m.x - s.x, m.y - s.y) < 4);
    if (same) same.label += `, ${i + 1}`;
    else marks.push({ x: s.x, y: s.y, label: String(i + 1) });
  });
  ctx.font = '700 11px "Cascadia Mono", Consolas, monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (const m of marks) {
    const bw = Math.max(18, ctx.measureText(m.label).width + 10);
    ctx.beginPath();
    ctx.roundRect(m.x - bw / 2, m.y - 9, bw, 18, 4);
    ctx.fillStyle = ink.halo;
    ctx.fill();
    ctx.strokeStyle = ink.accent;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.fillStyle = ink.accent;
    ctx.fillText(m.label, m.x, m.y + 0.5);
  }
  ctx.restore();
}

/** The part of a view `w` x `h` that a 16:9 video shows (same height), or null when it shows more. */
export function filmFrameRect(w: number, h: number): { x: number; width: number } | null {
  const width = (h * 16) / 9;
  return width < w - 1 ? { x: (w - width) / 2, width } : null;
}

/** Dims what is outside the video. A view narrower than 16:9 says that the video shows more. */
export function drawFilmFrame(ctx: CanvasRenderingContext2D, w: number, h: number, ink: OverlayInk, withNote: boolean): void {
  const r = filmFrameRect(w, h);
  ctx.save();
  if (r) {
    ctx.fillStyle = ink.halo;
    ctx.globalAlpha = 0.6;
    ctx.fillRect(0, 0, r.x, h);
    ctx.fillRect(r.x + r.width, 0, w - r.x - r.width, h);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = ink.accent;
    ctx.lineWidth = 1;
    ctx.strokeRect(Math.round(r.x) + 0.5, 0.5, Math.round(r.width) - 1, h - 1);
  } else if (withNote && (h * 16) / 9 > w * 1.02) {
    const text = 'The video shows more on the left and right';
    ctx.font = '600 11px "Segoe UI", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    ctx.lineWidth = 3;
    ctx.strokeStyle = ink.halo;
    ctx.strokeText(text, w / 2, h - 52);
    ctx.fillStyle = ink.accent;
    ctx.fillText(text, w / 2, h - 52);
  }
  ctx.restore();
}
