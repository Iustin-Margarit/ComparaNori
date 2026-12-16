import React from 'react';

export interface ToggleSwitchProps {
  label: string;
  description?: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  className?: string;
}

export const ToggleSwitch: React.FC<ToggleSwitchProps> = ({
  label,
  description,
  checked,
  onChange,
  disabled = false,
  className = '',
}) => (
  <label className={`ui-toggle-row${disabled ? ' disabled' : ''}${className ? ` ${className}` : ''}`}>
    <span className="ui-toggle-copy">
      <span className="ui-toggle-label">{label}</span>
      {description && <span className="ui-toggle-desc">{description}</span>}
    </span>
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      className="ui-switch"
      onClick={(e) => {
        e.preventDefault();
        if (!disabled) onChange(!checked);
      }}
    >
      <span className="ui-switch-thumb" />
    </button>
  </label>
);
