import { describe, expect, it } from 'vitest';
import { FLY_BOOST, FlyKeyState } from '@engine/camera/flyKeys';

describe('10.12 P2-9: fly keys', () => {
  it('window blur clears held keys (no endless flying after Alt+Tab)', () => {
    const f = new FlyKeyState();
    f.keyDown({ key: 'w' });
    expect(f.active).toBe(true);
    f.clear();
    expect(f.active).toBe(false);
    expect(f.axes().fwd).toBe(0);
  });

  it('Shift boosts flying, including Shift pressed after the fly key', () => {
    const f = new FlyKeyState();
    f.keyDown({ key: 'w' });
    expect(f.axes().boost).toBe(1);
    f.keyDown({ key: 'Shift', shiftKey: true });
    expect(f.axes()).toEqual({ fwd: 1, right: 0, up: 0, boost: FLY_BOOST });
    // Shift+D arrives as key 'D'.
    f.keyDown({ key: 'D', shiftKey: true });
    expect(f.axes().right).toBe(1);
    f.keyUp({ key: 'Shift', shiftKey: false });
    expect(f.axes().boost).toBe(1);
    f.keyUp({ key: 'd' });
    expect(f.axes().right).toBe(0);
  });

  it('disabled while the gizmo is active: S does not fly, and held keys are dropped', () => {
    const f = new FlyKeyState();
    f.keyDown({ key: 'w' });
    f.setEnabled(false);
    expect(f.active).toBe(false);
    f.keyDown({ key: 's' });
    expect(f.active).toBe(false);
    f.setEnabled(true);
    f.keyDown({ key: 's' });
    expect(f.axes().fwd).toBe(-1);
  });

  it('ignores typing in fields and modifier shortcuts', () => {
    const f = new FlyKeyState();
    f.keyDown({ key: 'w', target: { tagName: 'input' } });
    f.keyDown({ key: 's', ctrlKey: true });
    expect(f.active).toBe(false);
  });
});
