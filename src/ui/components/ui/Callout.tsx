import React, { useLayoutEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { placeCallout, type Box, type CalloutPlace, type CalloutSide } from './placeCallout';

interface CalloutProps {
  /** `data-guide` of the part of the window this is about. */
  anchor: string;
  side: CalloutSide;
  title: string;
  onClose: () => void;
  closeLabel: string;
  children: React.ReactNode;
  onHover?: (over: boolean) => void;
}

interface Layout {
  frame: Box | null;
  inTitleBar: boolean;
  place: CalloutPlace;
}

const FOLLOW_MS = 150;

/** 12.2: a small card with an arrow, and a frame around the part it points at. The app stays usable. */
export const Callout: React.FC<CalloutProps> = ({ anchor, side, title, onClose, closeLabel, children, onHover }) => {
  const cardRef = useRef<HTMLDivElement>(null);
  const [layout, setLayout] = useState<Layout | null>(null);

  // Panels are dragged, opened and closed while the card is up, so it follows its part of the window.
  useLayoutEffect(() => {
    const read = (): void => {
      const card = cardRef.current;
      if (!card) return;
      const el = document.querySelector(`[data-guide="${anchor}"]`);
      const r = el?.getBoundingClientRect();
      const frame = r && r.width > 0 && r.height > 0 ? { left: r.left, top: r.top, width: r.width, height: r.height } : null;
      const next: Layout = {
        frame,
        inTitleBar: !!el?.closest('.titlebar'),
        place: placeCallout(frame, { width: card.offsetWidth, height: card.offsetHeight }, { width: window.innerWidth, height: window.innerHeight }, side),
      };
      setLayout((prev) => (JSON.stringify(prev) === JSON.stringify(next) ? prev : next));
    };
    read();
    const timer = window.setInterval(read, FOLLOW_MS);
    window.addEventListener('resize', read);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener('resize', read);
    };
  }, [anchor, side]);

  const { frame, place } = layout ?? {};
  return (
    <>
      {frame && <div className={`callout-frame${layout?.inTitleBar ? ' in-titlebar' : ''}`} style={frame} aria-hidden="true" />}
      <div
        ref={cardRef}
        className="callout fui-reticle"
        role="dialog"
        aria-label={title}
        style={place ? { left: place.left, top: place.top } : { visibility: 'hidden' }}
        onMouseEnter={() => onHover?.(true)}
        onMouseLeave={() => onHover?.(false)}
      >
        {place?.arrow && (
          <span className={`callout-arrow on-${place.arrow}`} style={place.arrow === 'top' ? { left: place.arrowAt } : { top: place.arrowAt }} aria-hidden="true" />
        )}
        <div className="callout-head">
          <span className="callout-title">{title}</span>
          <button type="button" className="ui-toast-close" aria-label={closeLabel} title={closeLabel} onClick={onClose}>
            <X size={13} />
          </button>
        </div>
        {children}
      </div>
    </>
  );
};
