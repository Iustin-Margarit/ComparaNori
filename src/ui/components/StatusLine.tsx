import React, { useEffect, useState } from 'react';
import { Check, Info } from 'lucide-react';
import { useToastStore } from '@ui/stores/toastStore';
import { useUiPrefsStore } from '@ui/stores/uiPrefsStore';

/**
 * 12.2a: what just went well, in plain words, with its button (Undo, Show in Folder). It leaves by
 * itself; the pointer on it keeps it. The console has the full text.
 */
export const StatusLine: React.FC = () => {
  const line = useToastStore((s) => s.line);
  const dismiss = useToastStore((s) => s.dismissToast);
  const setConsoleOpen = useUiPrefsStore((s) => s.setConsoleOpen);
  const [held, setHeld] = useState(false);

  useEffect(() => {
    if (!line || held) return;
    const timer = window.setTimeout(() => dismiss(line.id), line.durationMs);
    return () => window.clearTimeout(timer);
  }, [line, held, dismiss]);

  const text = line ? [line.title, line.message].filter(Boolean).join(' · ') : '';
  return (
    <div className="status-line" role="status" onMouseEnter={() => setHeld(true)} onMouseLeave={() => setHeld(false)}>
      {line && (
        <React.Fragment key={line.id}>
          <button
            type="button"
            className={`status-line-text ${line.kind}`}
            title={`${text}\nClick to open the console`}
            onClick={() => setConsoleOpen(true, 'console')}
          >
            {line.kind === 'success' ? <Check size={13} /> : <Info size={13} />}
            <span className="truncate">{text}</span>
          </button>
          {line.action && (
            <button
              type="button"
              className="status-line-action"
              onClick={() => {
                // First dismiss: the action may put its own line here.
                dismiss(line.id);
                line.action?.onClick();
              }}
            >
              {line.action.label}
            </button>
          )}
        </React.Fragment>
      )}
    </div>
  );
};
