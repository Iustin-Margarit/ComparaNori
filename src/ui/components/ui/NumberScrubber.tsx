import React, { useEffect, useRef, useState } from 'react';

export interface ScrubModifiers {
  shiftKey?: boolean;
  altKey?: boolean;
}

/** Pure drag-scrub arithmetic (exported for unit tests). */
export function computeScrubValue(
  startValue: number,
  deltaPx: number,
  step: number,
  modifiers: ScrubModifiers = {},
  min?: number,
  max?: number,
  pixelsPerStep = 4,
  precision?: number
): number {
  const safeStep = Number.isFinite(step) && step > 0 ? step : 1;
  const safePps = Number.isFinite(pixelsPerStep) && pixelsPerStep > 0 ? pixelsPerStep : 4;
  const mult = modifiers.shiftKey ? 0.1 : modifiers.altKey ? 10 : 1;
  const raw = startValue + (deltaPx / safePps) * safeStep * mult;
  let clamped = raw;
  if (min !== undefined && Number.isFinite(min)) clamped = Math.max(min, clamped);
  if (max !== undefined && Number.isFinite(max)) clamped = Math.min(max, clamped);
  const prec =
    precision !== undefined
      ? precision
      : Math.min(6, Math.max(0, Math.ceil(-Math.log10(safeStep * Math.min(1, mult))) + 1));
  const factor = Math.pow(10, prec);
  const rounded = Math.round(clamped * factor) / factor;
  return Object.is(rounded, -0) ? 0 : rounded;
}

export interface NumberScrubberProps {
  value: number;
  onChange: (next: number) => void;
  /** Called once when a drag finishes or Enter/blur commits text input (for single-step Undo). */
  onCommit?: (committed: number) => void;
  label?: string;
  unit?: string;
  min?: number;
  max?: number;
  step?: number;
  precision?: number;
  pixelsPerStep?: number;
  disabled?: boolean;
  title?: string;
  className?: string;
}

function clampVal(v: number, min?: number, max?: number): number {
  let out = v;
  if (min !== undefined && Number.isFinite(min)) out = Math.max(min, out);
  if (max !== undefined && Number.isFinite(max)) out = Math.min(max, out);
  return out;
}

export const NumberScrubber: React.FC<NumberScrubberProps> = ({
  value,
  onChange,
  onCommit,
  label,
  unit,
  min,
  max,
  step = 0.1,
  precision,
  pixelsPerStep = 4,
  disabled = false,
  title,
  className = '',
}) => {
  const [editing, setEditing] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [draft, setDraft] = useState('');
  const inputRef = useRef<HTMLInputElement | null>(null);
  const dragRef = useRef<{
    pointerId: number;
    startX: number;
    startVal: number;
    moved: boolean;
    lastVal: number;
  } | null>(null);

  const displayPrecision =
    precision !== undefined
      ? precision
      : step >= 1
        ? 0
        : Math.min(4, Math.max(1, Math.ceil(-Math.log10(step))));

  const formatted = Number.isFinite(value) ? value.toFixed(displayPrecision) : '0';

  useEffect(() => {
    if (editing && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [editing]);

  const commitDraft = () => {
    setEditing(false);
    const parsed = Number(draft.trim());
    if (!Number.isFinite(parsed)) return;
    const clamped = clampVal(parsed, min, max);
    if (clamped !== value) {
      onChange(clamped);
    }
    onCommit?.(clamped);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (disabled || editing || e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startVal: Number.isFinite(value) ? value : 0,
      moved: false,
      lastVal: Number.isFinite(value) ? value : 0,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const d = dragRef.current;
    if (!d || d.pointerId !== e.pointerId) return;
    const dx = e.clientX - d.startX;
    if (!d.moved && Math.abs(dx) < 3) return;
    if (!d.moved) {
      d.moved = true;
      setDragging(true);
    }
    const next = computeScrubValue(
      d.startVal,
      dx,
      step,
      { shiftKey: e.shiftKey, altKey: e.altKey },
      min,
      max,
      pixelsPerStep,
      precision
    );
    if (next !== d.lastVal) {
      d.lastVal = next;
      onChange(next);
    }
  };

  const finishPointer = (e: React.PointerEvent<HTMLDivElement>, cancelled: boolean) => {
    const d = dragRef.current;
    if (!d || d.pointerId !== e.pointerId) return;
    dragRef.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setDragging(false);

    if (cancelled) {
      if (d.moved && d.lastVal !== d.startVal) {
        onChange(d.startVal);
      }
      return;
    }

    if (!d.moved) {
      setDraft(String(Number.isFinite(value) ? Number(value.toFixed(Math.max(displayPrecision, 4))) : 0));
      setEditing(true);
    } else if (d.lastVal !== d.startVal) {
      onCommit?.(d.lastVal);
    }
  };

  return (
    <div
      className={`ui-scrubber${dragging ? ' dragging' : ''}${editing ? ' editing' : ''}${disabled ? ' disabled' : ''}${className ? ` ${className}` : ''}`}
      title={title ?? 'Drag horizontally to scrub (Shift: fine, Alt: coarse) or click to type'}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={(e) => finishPointer(e, false)}
      onPointerCancel={(e) => finishPointer(e, true)}
    >
      {label && <span className="ui-scrubber-label">{label}</span>}
      {editing ? (
        <input
          ref={inputRef}
          className="ui-scrubber-input"
          type="text"
          inputMode="decimal"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commitDraft}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              commitDraft();
            } else if (e.key === 'Escape') {
              e.preventDefault();
              setEditing(false);
            }
          }}
        />
      ) : (
        <span className="ui-scrubber-value">{formatted}</span>
      )}
      {unit && <span className="ui-scrubber-unit">{unit}</span>}
    </div>
  );
};
