import React, { useState } from 'react';
import { ChevronRight } from 'lucide-react';

export interface CollapsibleSectionProps {
  title: string;
  defaultOpen?: boolean;
  badge?: React.ReactNode;
  headerAction?: React.ReactNode;
  storageKey?: string;
  className?: string;
  children: React.ReactNode;
}

function readPersistedOpen(storageKey: string | undefined, fallback: boolean): boolean {
  if (!storageKey) return fallback;
  try {
    if (typeof globalThis.localStorage === 'undefined') return fallback;
    const raw = globalThis.localStorage.getItem(`cnori.sec.${storageKey}`);
    if (raw === '1') return true;
    if (raw === '0') return false;
  } catch {
    // ignore
  }
  return fallback;
}

export const CollapsibleSection: React.FC<CollapsibleSectionProps> = ({
  title,
  defaultOpen = true,
  badge,
  headerAction,
  storageKey,
  className = '',
  children,
}) => {
  const [open, setOpen] = useState<boolean>(() => readPersistedOpen(storageKey, defaultOpen));

  const toggle = () => {
    setOpen((prev) => {
      const next = !prev;
      if (storageKey) {
        try {
          globalThis.localStorage?.setItem(`cnori.sec.${storageKey}`, next ? '1' : '0');
        } catch {
          // ignore
        }
      }
      return next;
    });
  };

  return (
    <section className={`ui-section${className ? ` ${className}` : ''}`}>
      <div className="ui-section-header" role="button" tabIndex={0} aria-expanded={open} onClick={toggle} onKeyDown={(e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          toggle();
        }
      }}>
        <div className="ui-section-header-left">
          <ChevronRight size={13} className={`ui-section-chevron${open ? ' open' : ''}`} />
          <span className="ui-section-title truncate">{title}</span>
          {badge !== undefined && badge !== null && <span className="ui-section-badge">{badge}</span>}
        </div>
        {headerAction && (
          <div
            onClick={(e) => e.stopPropagation()}
            onKeyDown={(e) => e.stopPropagation()}
          >
            {headerAction}
          </div>
        )}
      </div>
      {open && <div className="ui-section-body">{children}</div>}
    </section>
  );
};
