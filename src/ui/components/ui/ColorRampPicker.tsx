import React, { useEffect, useRef, useState } from 'react';
import { ChevronDown } from 'lucide-react';
import type { ColorRampId } from '@shared/ipc';

export interface ColorRampOption {
  id: ColorRampId;
  name: string;
  barClass: string;
}

export const COLOR_RAMP_OPTIONS: readonly ColorRampOption[] = [
  { id: 'bgyr', name: 'B-G-Y-R', barClass: 'ramp-bgyr' },
  { id: 'viridis', name: 'Viridis', barClass: 'ramp-viridis' },
  { id: 'turbo', name: 'Turbo', barClass: 'ramp-turbo' },
  { id: 'grayscale', name: 'Grayscale', barClass: 'ramp-grayscale' },
];

export interface ColorRampPickerProps {
  value: ColorRampId;
  onChange: (ramp: ColorRampId) => void;
  disabled?: boolean;
  className?: string;
}

export const ColorRampPicker: React.FC<ColorRampPickerProps> = ({
  value,
  onChange,
  disabled = false,
  className = '',
}) => {
  const [open, setOpen] = useState(false);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const current = COLOR_RAMP_OPTIONS.find((r) => r.id === value) ?? COLOR_RAMP_OPTIONS[0];

  useEffect(() => {
    if (!open) return;
    const onPointerDown = (e: PointerEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      e.preventDefault(); // this Esc is used up: a tool or the tutorial stays
      setOpen(false);
    };
    window.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('keydown', onKeyDown, true);
    return () => {
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('keydown', onKeyDown, true);
    };
  }, [open]);

  return (
    <div ref={wrapRef} className={`ui-ramp-picker${className ? ` ${className}` : ''}`}>
      <button
        type="button"
        className="ui-ramp-trigger"
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={open}
        onClick={() => setOpen((o) => !o)}
      >
        <span className="ui-ramp-name">{current.name}</span>
        <span className={`ui-ramp-bar ${current.barClass}`} />
        <ChevronDown size={13} />
      </button>
      {open && (
        <div role="listbox" className="ui-ramp-menu">
          {COLOR_RAMP_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              role="option"
              aria-selected={opt.id === value}
              className={`ui-ramp-option${opt.id === value ? ' active' : ''}`}
              onClick={() => {
                onChange(opt.id);
                setOpen(false);
              }}
            >
              <span className="ui-ramp-name">{opt.name}</span>
              <span className={`ui-ramp-bar ${opt.barClass}`} />
            </button>
          ))}
        </div>
      )}
    </div>
  );
};
