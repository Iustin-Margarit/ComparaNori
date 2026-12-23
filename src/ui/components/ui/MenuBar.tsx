import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ChevronRight } from 'lucide-react';
import { nextMenuIndex } from './ContextMenu';

/** Icon colour family, the same one the main toolbar uses for that group of commands. */
export type MenuTone = 'file' | 'measure' | 'edit' | 'process' | 'compare' | 'gis' | 'util';

export interface MenuItemEntry {
  kind: 'item';
  id: string;
  label: string;
  icon?: React.ReactNode;
  tone?: MenuTone;
  /** Quiet second text: formats, methods, or what undo would undo. */
  hint?: string;
  shortcut?: string;
  title?: string;
  /** Set for on/off commands: the row shows the current state. */
  checked?: boolean;
  /** Set for "one of several" commands (the active tool): the current one is marked. */
  current?: boolean;
  disabled?: boolean;
  danger?: boolean;
  run: () => void;
}

export type MenuEntry =
  | MenuItemEntry
  | { kind: 'section'; id: string; label: string }
  | { kind: 'separator'; id: string }
  | { kind: 'submenu'; id: string; label: string; icon?: React.ReactNode; tone?: MenuTone; items: readonly MenuEntry[] };

export interface MenuDef {
  id: string;
  label: string;
  items: readonly MenuEntry[];
}

/**
 * What a key does while a menu is open. 'press': the focused row handles it. 'leave': close the
 * menu and let the app shortcut run. 'block': swallow it, so Del or H never reaches the scene.
 */
export function menuKeyAction(
  key: string,
  modified: boolean
): 1 | -1 | 'first' | 'last' | 'left' | 'right' | 'close' | 'press' | 'leave' | 'block' {
  if (modified || key === 'Tab') return 'leave';
  switch (key) {
    case 'Escape':
      return 'close';
    case 'Enter':
    case ' ':
      return 'press';
    case 'ArrowDown':
      return 1;
    case 'ArrowUp':
      return -1;
    case 'ArrowLeft':
      return 'left';
    case 'ArrowRight':
      return 'right';
    case 'Home':
      return 'first';
    case 'End':
      return 'last';
    default:
      return 'block';
  }
}

const rowsOf = (panel: Element | null): HTMLButtonElement[] =>
  panel ? Array.from(panel.querySelectorAll<HTMLButtonElement>(':scope > .ui-menu-row > button')) : [];

const MenuPanel: React.FC<{
  items: readonly MenuEntry[];
  label: string;
  submenu?: boolean;
  onRun: (fn: () => void) => void;
}> = ({ items, label, submenu = false, onRun }) => {
  const ref = useRef<HTMLDivElement | null>(null);
  const [openSub, setOpenSub] = useState<string | null>(null);
  const [shift, setShift] = useState<{ x: number; flip: boolean }>({ x: 0, flip: false });

  // Keep the panel inside the window: a menu slides left, a submenu opens on its other side.
  useLayoutEffect(() => {
    const r = ref.current?.getBoundingClientRect();
    if (!r) return;
    const over = r.right + 8 - window.innerWidth;
    if (over > 0) setShift(submenu ? { x: 0, flip: true } : { x: -Math.min(over, r.left - 8), flip: false });
  }, [submenu]);

  return (
    <div
      ref={ref}
      role="menu"
      aria-label={label}
      className={`ui-menu fui-reticle${submenu ? ' is-sub' : ''}${shift.flip ? ' flip' : ''}`}
      style={shift.x ? { left: shift.x } : undefined}
    >
      {items.map((e) => {
        if (e.kind === 'separator') return <div key={e.id} role="separator" className="ui-menu-sep" />;
        if (e.kind === 'section') {
          return (
            <div key={e.id} role="presentation" className="ui-menu-section">
              {e.label}
            </div>
          );
        }
        if (e.kind === 'submenu') {
          return (
            <div key={e.id} className="ui-menu-row" onMouseEnter={() => setOpenSub(e.id)}>
              <button
                type="button"
                role="menuitem"
                tabIndex={-1}
                aria-haspopup="menu"
                aria-expanded={openSub === e.id}
                data-submenu={e.id}
                className={`ui-menu-item${openSub === e.id ? ' open' : ''}${e.tone ? ` tone-${e.tone}` : ''}`}
                onClick={() => setOpenSub(e.id)}
              >
                <span className="ui-menu-icon">{e.icon}</span>
                <span className="ui-menu-label">{e.label}</span>
                <ChevronRight size={13} className="ui-menu-more" />
              </button>
              {openSub === e.id && <MenuPanel items={e.items} label={e.label} submenu onRun={onRun} />}
            </div>
          );
        }
        const isToggle = e.checked !== undefined;
        return (
          <div key={e.id} className="ui-menu-row" onMouseEnter={() => setOpenSub(null)}>
            <button
              type="button"
              role={isToggle ? 'menuitemcheckbox' : e.current !== undefined ? 'menuitemradio' : 'menuitem'}
              aria-checked={isToggle ? e.checked : e.current}
              tabIndex={-1}
              disabled={e.disabled}
              title={e.title}
              className={`ui-menu-item${e.danger ? ' danger' : ''}${e.current ? ' current' : ''}${e.tone ? ` tone-${e.tone}` : ''}`}
              onClick={() => onRun(e.run)}
            >
              <span className="ui-menu-icon">{e.icon}</span>
              <span className="ui-menu-label">{e.label}</span>
              {e.hint && <span className="ui-menu-hint">{e.hint}</span>}
              {e.shortcut && <kbd className="ui-menu-kbd">{e.shortcut}</kbd>}
              {isToggle && <span className={`ui-menu-switch${e.checked ? ' on' : ''}`} aria-hidden="true" />}
            </button>
          </div>
        );
      })}
    </div>
  );
};

/**
 * Desktop menu bar: click opens, hover switches between open menus. Arrow keys move through the
 * items and across the menus, Right / Left open and close a submenu, Enter runs, Esc closes.
 */
export const MenuBar: React.FC<{ menus: readonly MenuDef[]; label: string; onOpen?: (id: string) => void }> = ({
  menus,
  label,
  onOpen,
}) => {
  const [openId, setOpenId] = useState<string | null>(null);
  const navRef = useRef<HTMLElement | null>(null);

  const open = (id: string | null) => {
    setOpenId(id);
    if (id !== null) onOpen?.(id);
    // Leave no menu button focused, or the next Space would open the menu again.
    else if (navRef.current?.contains(document.activeElement)) (document.activeElement as HTMLElement).blur();
  };
  const openRef = useRef(open);
  openRef.current = open;

  const ids = menus.map((m) => m.id).join('|');
  useEffect(() => {
    if (openId === null) return;
    const order = ids.split('|');
    const step = (d: 1 | -1) => openRef.current(order[(order.indexOf(openId) + d + order.length) % order.length]);

    const onPointerDown = (e: PointerEvent) => {
      if (navRef.current && !navRef.current.contains(e.target as Node)) openRef.current(null);
    };
    const onKeyDown = (e: KeyboardEvent) => {
      const focused = document.activeElement as HTMLElement | null;
      const root = navRef.current?.querySelector('.ui-menu') ?? null;
      const panel = focused?.closest('.ui-menu') ?? root;
      const inSub = panel !== null && panel !== root;
      const rows = rowsOf(panel);
      const current = rows.indexOf(focused as HTMLButtonElement);

      const action = menuKeyAction(e.key, e.ctrlKey || e.metaKey || e.altKey);
      if (action === 'press') return;
      if (action === 'leave') {
        openRef.current(null);
        return;
      }
      e.stopPropagation();
      if (action === 'block') return;
      e.preventDefault();

      if (action === 'close') {
        openRef.current(null);
      } else if (action === 'right') {
        if (focused?.dataset.submenu !== undefined) {
          focused.click();
          const row = focused.parentElement;
          requestAnimationFrame(() => rowsOf(row?.querySelector('.ui-menu') ?? null).find((b) => !b.disabled)?.focus());
        } else {
          step(1);
        }
      } else if (action === 'left') {
        if (inSub) panel?.parentElement?.querySelector<HTMLButtonElement>(':scope > button')?.focus();
        else step(-1);
      } else {
        const next = nextMenuIndex(rows.map((b) => !b.disabled), current < 0 ? (action === -1 ? 0 : -1) : current, action);
        if (next >= 0) rows[next].focus();
      }
    };
    const onBlur = () => openRef.current(null);
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('keydown', onKeyDown, true);
    window.addEventListener('blur', onBlur);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('keydown', onKeyDown, true);
      window.removeEventListener('blur', onBlur);
    };
  }, [openId, ids]);

  return (
    <nav className="menubar-nav" aria-label={label} ref={navRef}>
      {menus.map((m) => (
        <div key={m.id} className="titlebar-menu-wrap">
          <button
            type="button"
            className={`menubar-trigger${openId === m.id ? ' active' : ''}`}
            aria-haspopup="menu"
            aria-expanded={openId === m.id}
            onClick={() => open(openId === m.id ? null : m.id)}
            onMouseEnter={() => {
              if (openId !== null && openId !== m.id) open(m.id);
            }}
          >
            {m.label}
          </button>
          {openId === m.id && (
            <MenuPanel
              items={m.items}
              label={m.label}
              onRun={(fn) => {
                open(null);
                fn();
              }}
            />
          )}
        </div>
      ))}
    </nav>
  );
};
