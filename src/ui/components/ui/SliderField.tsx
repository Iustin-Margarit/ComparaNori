import React, { useEffect, useRef, useState } from 'react';

/** Inline style that fills a range input's track up to its value. */
export function rangeFill(value: number, min: number, max: number): React.CSSProperties {
  const f = max > min ? Math.min(1, Math.max(0, (value - min) / (max - min))) : 0;
  return { '--fill': `${(f * 100).toFixed(1)}%` } as React.CSSProperties;
}

export interface SliderFieldProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  unit?: string;
  precision?: number;
  formatValue?: (v: number) => string;
  onChange: (next: number) => void;
  onCommit?: (committed: number) => void;
  disabled?: boolean;
  className?: string;
}

export const SliderField: React.FC<SliderFieldProps> = ({
  label,
  value,
  min,
  max,
  step = 1,
  unit = '',
  precision,
  formatValue,
  onChange,
  onCommit,
  disabled = false,
  className = '',
}) => {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const inputRef = useRef<HTMLInputElement | null>(null);

  const prec = precision !== undefined ? precision : step >= 1 ? 0 : Math.min(3, Math.ceil(-Math.log10(step)));
  const display = formatValue ? formatValue(value) : `${value.toFixed(prec)}${unit ? ` ${unit}` : ''}`;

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
    const clamped = Math.max(min, Math.min(max, parsed));
    onChange(clamped);
    onCommit?.(clamped);
  };

  return (
    <div className={`ui-slider-field${className ? ` ${className}` : ''}`}>
      <div className="ui-slider-top">
        <span className="ui-slider-label">{label}</span>
        {editing ? (
          <input
            ref={inputRef}
            className="ui-slider-val-input"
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
          <button
            type="button"
            className="ui-slider-val"
            disabled={disabled}
            title="Click to enter exact value"
            onClick={() => {
              setDraft(String(Number(value.toFixed(Math.max(prec, 3)))));
              setEditing(true);
            }}
          >
            {display}
          </button>
        )}
      </div>
      <input
        type="range"
        className="ui-slider-range"
        style={rangeFill(value, min, max)}
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(Number(e.target.value))}
        onPointerUp={(e) => onCommit?.(Number(e.currentTarget.value))}
      />
    </div>
  );
};
