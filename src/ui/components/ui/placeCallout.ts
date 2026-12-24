/** Where a callout card goes: next to the part of the window it is about, never outside the window. */
export type CalloutSide = 'below' | 'right' | 'inside';

export interface Box {
  left: number;
  top: number;
  width: number;
  height: number;
}

export interface CalloutPlace {
  left: number;
  top: number;
  /** Side of the card its arrow is on, or null when it points at nothing. */
  arrow: 'top' | 'left' | null;
  /** Distance of the arrow from the card's left or top edge. */
  arrowAt: number;
}

const EDGE = 10;
const GAP = 12;
const ARROW_INSET = 16;

const clamp = (v: number, lo: number, hi: number): number => Math.max(lo, Math.min(v, Math.max(lo, hi)));

export function placeCallout(
  anchor: Box | null,
  card: { width: number; height: number },
  win: { width: number; height: number },
  side: CalloutSide
): CalloutPlace {
  const maxLeft = win.width - card.width - EDGE;
  const maxTop = win.height - card.height - EDGE;
  // The part is closed or hidden: low in the middle, out of the way.
  if (!anchor) return { left: clamp((win.width - card.width) / 2, EDGE, maxLeft), top: clamp(maxTop - 40, EDGE, maxTop), arrow: null, arrowAt: 0 };
  const beside = anchor.left + anchor.width + GAP;
  if (side === 'inside' || (side === 'right' && beside > maxLeft)) {
    return { left: clamp(anchor.left + GAP, EDGE, maxLeft), top: clamp(anchor.top + GAP, EDGE, maxTop), arrow: null, arrowAt: 0 };
  }
  if (side === 'right') {
    const top = clamp(anchor.top, EDGE, maxTop);
    return { left: beside, top, arrow: 'left', arrowAt: clamp(anchor.top + Math.min(anchor.height / 2, 60) - top, ARROW_INSET, card.height - ARROW_INSET) };
  }
  const middle = anchor.left + anchor.width / 2;
  const left = clamp(middle - card.width / 2, EDGE, maxLeft);
  return {
    left,
    top: clamp(anchor.top + anchor.height + GAP, EDGE, maxTop),
    arrow: 'top',
    arrowAt: clamp(middle - left, ARROW_INSET, card.width - ARROW_INSET),
  };
}
