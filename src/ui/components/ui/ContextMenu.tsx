import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import type { MenuTone } from './MenuBar';

export type ContextMenuEntry =
  | {
      kind: 'item';
      id: string;
      label: string;
      icon?: React.ReactNode;
      /** Icon colour family, as in the toolbar. */
      tone?: MenuTone;
      /** Quiet second text (formats, counts). */
      hint?: string;
      shortcut?: string;
      danger?: boolean;
      disabled?: boolean;
      onSelect: () => void;
    }
  | {
      kind: 'separator';
      id: string;
    };

/** Pure viewport-edge clamping helper (auto-flips near bottom/right edges; exported for unit tests). */
export function clampMenuPosition(
  x: number,
  y: number,
  menuW: number,
  menuH: number,
  viewW: number,
  viewH: number,
  margin = 8
): { left: number; top: number } {
  const safeW = Math.max(0, menuW);
  const safeH = Math.max(0, menuH);
  let left = x;
  let top = y;
  if (left + safeW + margin > viewW) {
    left = x - safeW;
  }
  if (top + safeH + margin > viewH) {
    top = y - safeH;
  }
  const maxLeft = Math.max(margin, viewW - safeW - margin);
  const maxTop = Math.max(margin, viewH - safeH - margin);
  left = Math.max(margin, Math.min(maxLeft, left));
  top = Math.max(margin, Math.min(maxTop, top));
  return { left: Math.round(left), top: Math.round(top) };
}

/**
 * 10.12 P3: keyboard navigation. Index of the next enabled item from `current` in direction `dir`
 * (+1 down, -1 up), wrapping around; 'first' / 'last' for Home / End. -1 when nothing is enabled.
 */
export function nextMenuIndex(
  enabled: readonly boolean[],
  current: number,
  dir: 1 | -1 | 'first' | 'last'
): number {
  const n = enabled.length;
  if (n === 0 || !enabled.some(Boolean)) return -1;
  if (dir === 'first') return enabled.indexOf(true);
  if (dir === 'last') return enabled.lastIndexOf(true);
  let i = current;
  for (let step = 0; step < n; step++) {
    i = (((i + dir) % n) + n) % n;
    if (enabled[i]) return i;
  }
  return -1;
}

export interface ContextMenuProps {
  x: number;
  y: number;
  items: readonly ContextMenuEntry[];
  onClose: () => void;
}

export const ContextMenu: React.FC<ContextMenuProps> = ({ x, y, items, onClose }) => {
  const menuRef = useRef<HTMLDivElement | null>(null);
  const [pos, setPos] = useState<{ left: number; top: number }>({ left: x, top: y });

  useLayoutEffect(() => {
    const el = menuRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    setPos(clampMenuPosition(x, y, rect.width, rect.height, window.innerWidth, window.innerHeight));
  }, [x, y, items.length]);

  // 10.12 P3: focus the first enabled item, and give focus back to where it was on close.
  useEffect(() => {
    const previous = typeof document !== 'undefined' ? (document.activeElement as HTMLElement | null) : null;
    const first = menuRef.current?.querySelector<HTMLButtonElement>('button[role="menuitem"]:not(:disabled)');
    first?.focus();
    return () => {
      if (previous && typeof previous.focus === 'function' && previous.isConnected) previous.focus();
    };
  }, []);

  useEffect(() => {
    const onPointerDown = (e: PointerEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        onClose();
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
        return;
      }
      const dir =
        e.key === 'ArrowDown' ? 1 : e.key === 'ArrowUp' ? -1 : e.key === 'Home' ? 'first' : e.key === 'End' ? 'last' : null;
      if (dir === null || !menuRef.current) return;
      e.preventDefault();
      e.stopPropagation();
      const buttons = Array.from(menuRef.current.querySelectorAll<HTMLButtonElement>('button[role="menuitem"]'));
      const current = buttons.indexOf(document.activeElement as HTMLButtonElement);
      const next = nextMenuIndex(
        buttons.map((b) => !b.disabled),
        current < 0 ? (dir === -1 ? 0 : -1) : current,
        dir
      );
      if (next >= 0) buttons[next].focus();
    };
    const onBlur = () => onClose();
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('blur', onBlur);
    };
  }, [onClose]);

  const menu = (
    <div
      ref={menuRef}
      role="menu"
      className="ui-context-menu ui-menu fui-reticle"
      style={{ left: pos.left, top: pos.top }}
      onContextMenu={(e) => e.preventDefault()}
    >
      {items.map((entry) => {
        if (entry.kind === 'separator') {
          return <div key={entry.id} role="separator" className="ui-menu-sep" />;
        }
        return (
          <button
            key={entry.id}
            type="button"
            role="menuitem"
            tabIndex={-1}
            disabled={entry.disabled}
            className={`ui-menu-item${entry.danger ? ' danger' : ''}${entry.tone ? ` tone-${entry.tone}` : ''}`}
            onClick={() => {
              if (entry.disabled) return;
              onClose();
              entry.onSelect();
            }}
          >
            <span className="ui-menu-icon">{entry.icon}</span>
            <span className="ui-menu-label">{entry.label}</span>
            {entry.hint && <span className="ui-menu-hint">{entry.hint}</span>}
            {entry.shortcut && <kbd className="ui-menu-kbd">{entry.shortcut}</kbd>}
          </button>
        );
      })}
    </div>
  );

  return typeof document !== 'undefined' && document.body ? createPortal(menu, document.body) : menu;
};
