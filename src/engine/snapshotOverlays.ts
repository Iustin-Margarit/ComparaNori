/** What a snapshot or a video frame can have drawn over it: scale bar, axes, colour bar. */
import type { CadCamera } from '@engine/camera/cadCamera';
import { niceScaleBar } from '@engine/camera/scaleBar';

export interface ColorBarMeta {
  ramp: 'bgyr' | 'viridis' | 'turbo' | 'grayscale';
  minVal: number;
  maxVal: number;
  title: string;
}

/** `s` is the size of the drawing in all three: 1 = as on a screen of about 720 lines. */
export function drawScaleBar(ctx: CanvasRenderingContext2D, worldPerPx: number, height: number, s: number): void {
  const bar = niceScaleBar(worldPerPx, 140 * s);
  if (!bar) return;
  const barPx = bar.px;
  const x0 = 24 * s;
  const y0 = height - 28 * s;
  ctx.save();
  ctx.fillStyle = 'rgba(11, 17, 27, 0.78)';
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
  ctx.lineWidth = Math.max(1, s);
  ctx.fillRect(x0 - 10 * s, y0 - 24 * s, barPx + 20 * s, 34 * s);
  ctx.strokeRect(x0 - 10 * s, y0 - 24 * s, barPx + 20 * s, 34 * s);
  ctx.strokeStyle = '#e2e8f0';
  ctx.lineWidth = 2.5 * s;
  ctx.beginPath();
  ctx.moveTo(x0, y0 - 6 * s);
  ctx.lineTo(x0, y0);
  ctx.lineTo(x0 + barPx, y0);
  ctx.lineTo(x0 + barPx, y0 - 6 * s);
  ctx.stroke();
  ctx.fillStyle = '#f8fafc';
  ctx.font = `600 ${Math.round(12 * s)}px Consolas, monospace`;
  ctx.textAlign = 'center';
  ctx.fillText(bar.label, x0 + barPx * 0.5, y0 - 8 * s);
  ctx.restore();
}

export function drawAxisTriad(ctx: CanvasRenderingContext2D, camera: CadCamera, width: number, height: number, s: number): void {
  const { right, up } = camera.getBasis();
  const cx = width - 58 * s;
  const cy = height - 58 * s;
  const arm = 32 * s;
  const axes: Array<{ label: string; vec: [number, number, number]; color: string }> = [
    { label: 'X', vec: [1, 0, 0], color: '#f87171' },
    { label: 'Y', vec: [0, 1, 0], color: '#4ade80' },
    { label: 'Z', vec: [0, 0, 1], color: '#38bdf8' },
  ];
  ctx.save();
  ctx.fillStyle = 'rgba(11, 17, 27, 0.72)';
  ctx.beginPath();
  ctx.arc(cx, cy, 42 * s, 0, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
  ctx.lineWidth = Math.max(1, s);
  ctx.stroke();

  ctx.font = `700 ${Math.round(11 * s)}px Consolas, monospace`;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  for (const a of axes) {
    const sx = a.vec[0] * right[0] + a.vec[1] * right[1] + a.vec[2] * right[2];
    const sy = -(a.vec[0] * up[0] + a.vec[1] * up[1] + a.vec[2] * up[2]);
    ctx.strokeStyle = a.color;
    ctx.lineWidth = 2.2 * s;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(cx + sx * arm, cy + sy * arm);
    ctx.stroke();
    ctx.fillStyle = a.color;
    ctx.fillText(a.label, cx + sx * (arm + 10 * s), cy + sy * (arm + 10 * s));
  }
  ctx.restore();
}

export function drawColorBar(ctx: CanvasRenderingContext2D, cb: ColorBarMeta, width: number, height: number, s: number): void {
  const bx = width - 58 * s;
  const by = Math.round(height * 0.22);
  const bw = 18 * s;
  const bh = 160 * s;
  ctx.save();
  ctx.fillStyle = 'rgba(11, 17, 27, 0.78)';
  ctx.font = `600 ${Math.round(11 * s)}px Consolas, monospace`;
  // A long field name does not fit under the bar: the box grows to the left, and the name ends at its edge.
  const titleW = ctx.measureText(cb.title).width;
  const boxW = Math.max(64 * s, titleW + 16 * s);
  ctx.fillRect(width - 10 * s - boxW, by - 24 * s, boxW, bh + 54 * s);
  const grad = ctx.createLinearGradient(0, by + bh, 0, by);
  if (cb.ramp === 'viridis') {
    grad.addColorStop(0, '#440154');
    grad.addColorStop(0.25, '#3b528b');
    grad.addColorStop(0.5, '#21918c');
    grad.addColorStop(0.75, '#5ec962');
    grad.addColorStop(1, '#fde725');
  } else if (cb.ramp === 'turbo') {
    grad.addColorStop(0, '#30123b');
    grad.addColorStop(0.25, '#28bbec');
    grad.addColorStop(0.5, '#a2fc3c');
    grad.addColorStop(0.75, '#fb8022');
    grad.addColorStop(1, '#7a0403');
  } else if (cb.ramp === 'grayscale') {
    grad.addColorStop(0, '#000000');
    grad.addColorStop(1, '#ffffff');
  } else {
    grad.addColorStop(0, '#0000ff');
    grad.addColorStop(0.25, '#00ffff');
    grad.addColorStop(0.5, '#00ff00');
    grad.addColorStop(0.75, '#ffff00');
    grad.addColorStop(1, '#ff0000');
  }
  ctx.fillStyle = grad;
  ctx.fillRect(bx, by, bw, bh);
  ctx.strokeStyle = 'rgba(255,255,255,0.4)';
  ctx.lineWidth = Math.max(1, s);
  ctx.strokeRect(bx, by, bw, bh);
  ctx.fillStyle = '#e2e8f0';
  ctx.textAlign = 'center';
  ctx.fillText(cb.maxVal.toFixed(2), bx + bw * 0.5, by - 8 * s);
  ctx.fillText(cb.minVal.toFixed(2), bx + bw * 0.5, by + bh + 14 * s);
  ctx.fillStyle = '#94a3b8';
  if (titleW > 50 * s) {
    ctx.textAlign = 'right';
    ctx.fillText(cb.title, width - 18 * s, by + bh + 26 * s);
  } else {
    ctx.fillText(cb.title, bx + bw * 0.5, by + bh + 26 * s);
  }
  ctx.restore();
}
