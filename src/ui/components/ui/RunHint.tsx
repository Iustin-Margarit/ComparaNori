import React from 'react';

/** The reason a run button is disabled, shown right under it ('' renders nothing). */
export const RunHint: React.FC<{ reason: string }> = ({ reason }) =>
  reason ? (
    <div className="run-hint" role="note">
      {reason}
    </div>
  ) : null;
