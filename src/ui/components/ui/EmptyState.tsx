import React from 'react';

export interface EmptyStateProps {
  icon?: React.ReactNode;
  title: string;
  description?: string;
  actionLabel?: string;
  onAction?: () => void;
  className?: string;
}

export const EmptyState: React.FC<EmptyStateProps> = ({
  icon,
  title,
  description,
  actionLabel,
  onAction,
  className = '',
}) => (
  <div className={`ui-empty${className ? ` ${className}` : ''}`}>
    {icon && <div className="ui-empty-icon">{icon}</div>}
    <div className="ui-empty-title">{title}</div>
    {description && <div className="ui-empty-desc">{description}</div>}
    {actionLabel && onAction && (
      <button type="button" className="ui-btn primary sm" onClick={onAction}>
        {actionLabel}
      </button>
    )}
  </div>
);
