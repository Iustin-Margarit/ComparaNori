import React, { useEffect, useState } from 'react';
import { AlertCircle, AlertTriangle, CheckCircle2, Info, X } from 'lucide-react';
import { useToastStore, type ToastItem } from '@ui/stores/toastStore';
import { JobCards } from './JobCards';

const ToastCard: React.FC<{ toast: ToastItem; onDismiss: (id: string) => void }> = ({
  toast,
  onDismiss,
}) => {
  const [hovered, setHovered] = useState(false);

  useEffect(() => {
    if (hovered || toast.durationMs <= 0) return;
    const timer = window.setTimeout(() => onDismiss(toast.id), toast.durationMs);
    return () => window.clearTimeout(timer);
  }, [hovered, toast.id, toast.durationMs, onDismiss]);

  const icon =
    toast.kind === 'success' ? (
      <CheckCircle2 size={15} />
    ) : toast.kind === 'warn' ? (
      <AlertTriangle size={15} />
    ) : toast.kind === 'error' ? (
      <AlertCircle size={15} />
    ) : (
      <Info size={15} />
    );

  return (
    <div
      role={toast.kind === 'error' ? 'alert' : 'status'}
      className={`ui-toast toast-${toast.kind}`}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
    >
      <span className="ui-toast-icon">{icon}</span>
      <div className="ui-toast-body">
        <div className="ui-toast-title">{toast.title}</div>
        {toast.message && <div className="ui-toast-msg">{toast.message}</div>}
        {(toast.action || toast.secondaryAction) && (
          <div className="ui-toast-actions">
            {[toast.action, toast.secondaryAction].map((a) => a && (
            <button
              key={a.label}
              type="button"
              className="ui-btn sm"
              onClick={() => {
                // First dismiss: the action may raise a notification with the same key.
                onDismiss(toast.id);
                a.onClick();
              }}
            >
              {a.label}
            </button>
            ))}
          </div>
        )}
      </div>
      <button
        type="button"
        className="ui-toast-close"
        aria-label="Dismiss notification"
        onClick={() => onDismiss(toast.id)}
      >
        <X size={13} />
      </button>
    </div>
  );
};

export const ToastHost: React.FC = () => {
  const toasts = useToastStore((s) => s.toasts);
  const dismissToast = useToastStore((s) => s.dismissToast);

  return (
    <div className="ui-toast-host" aria-live="polite">
      <JobCards />
      {toasts.map((t) => (
        <ToastCard key={t.id} toast={t} onDismiss={dismissToast} />
      ))}
    </div>
  );
};
