import React, { useRef, useState } from 'react';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';
import { ConsolePanel } from '@ui/components/ConsolePanel';

function clampDrawerHeight(h: number): number {
  return Math.max(120, Math.min(480, Math.round(h)));
}

export const ConsoleDrawer: React.FC = () => {
  const consoleOpen = useUiPrefsStore((s) => s.consoleOpen);
  const consoleHeight = useUiPrefsStore((s) => s.consoleHeight);
  const setConsoleHeight = useUiPrefsStore((s) => s.setConsoleHeight);

  // 10.3 review #12: track live height locally during pointermove and persist to store/localStorage
  // only once on pointerup/pointercancel.
  const [dragHeight, setDragHeight] = useState<number | null>(null);
  const dragRef = useRef<{ startY: number; startH: number; lastH: number } | null>(null);

  if (!consoleOpen) return null;

  const displayedHeight = dragHeight ?? consoleHeight;

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = { startY: e.clientY, startH: consoleHeight, lastH: consoleHeight };
    setDragHeight(consoleHeight);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = dragRef.current;
    if (!d) return;
    const nextH = clampDrawerHeight(d.startH + (d.startY - e.clientY));
    d.lastH = nextH;
    setDragHeight(nextH);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = dragRef.current;
    if (d) {
      dragRef.current = null;
      setDragHeight(null);
      if (d.lastH !== consoleHeight) {
        setConsoleHeight(d.lastH);
      }
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    }
  };

  return (
    <section
      className="console-drawer"
      style={{ height: displayedHeight }}
      aria-label="Console and Background Jobs"
    >
      <div
        className="console-drawer-resizer"
        title="Drag to resize Console drawer"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
      />
      <ConsolePanel showCloseButton />
    </section>
  );
};
