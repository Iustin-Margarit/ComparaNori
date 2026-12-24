import React, { useState } from 'react';
import { Loader2 } from 'lucide-react';
import { ASSISTANT_SERVERS, MAX_KEY_LENGTH, MAX_MODEL_LENGTH, MAX_URL_LENGTH, whoSees } from '@shared/assistant/settings';
import { saveServerSettings, testServer } from '@ui/actions/assistantActions';
import { useAssistantStore } from '@ui/stores/assistantStore';
import { ToggleSwitch } from '@ui/components/ui';

/** Phase 8.2: the optional AI server for the Pipeline panel. Everything else works without it. */
export const AssistantSettingsTab: React.FC = () => {
  const server = useAssistantStore((s) => s.server);
  const [baseUrl, setBaseUrl] = useState(server.baseUrl);
  const [model, setModel] = useState(server.model);
  const [key, setKey] = useState('');
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null);

  const chosen = ASSISTANT_SERVERS.find((s) => s.baseUrl === baseUrl.trim().replace(/\/+$/, ''));
  const privacy = whoSees(baseUrl);

  const save = async (enabled: boolean, newKey = key.trim() || undefined): Promise<boolean> => {
    const problem = await saveServerSettings({ enabled, baseUrl, model, ...(newKey === undefined ? {} : { key: newKey }) });
    if (problem) {
      setResult({ ok: false, text: problem });
      return false;
    }
    const now = useAssistantStore.getState().server;
    setBaseUrl(now.baseUrl);
    setModel(now.model);
    setKey('');
    setResult(null);
    return true;
  };

  const run = async (work: () => Promise<void>) => {
    setBusy(true);
    try {
      await work();
    } finally {
      setBusy(false);
    }
  };

  const saveAndTest = () =>
    run(async () => {
      if (!(await save(true))) return;
      const problem = await testServer();
      setResult(problem ? { ok: false, text: problem } : { ok: true, text: 'It works. “Ask AI” is now in the Pipeline panel.' });
    });

  return (
    <div className="settings-group assistant-settings">
      <div className="settings-group-title">AI Server (Optional)</div>
      <p className="assistant-text">
        You do not need this to describe steps in words: the Pipeline panel does that on this computer, without internet. An AI helps with
        sentences it does not understand, through an “Ask AI” button in that panel. Pick one to fill in its address:
      </p>
      <div className="assistant-servers" role="group" aria-label="AI servers">
        {ASSISTANT_SERVERS.map((s) => (
          <button
            key={s.id}
            type="button"
            className={`ui-btn sm${chosen === s ? ' primary' : ''}`}
            aria-pressed={chosen === s}
            disabled={busy}
            title={s.needsKey ? 'Online, needs a key' : 'Runs on this computer, free'}
            onClick={() => {
              setBaseUrl(s.baseUrl);
              if (chosen !== s) setModel('');
              setResult(null);
            }}
          >
            {s.name}
          </button>
        ))}
      </div>
      {chosen && <p className="assistant-text">{chosen.help}</p>}
      <form
        className="assistant-form"
        onSubmit={(e) => {
          e.preventDefault();
          void saveAndTest();
        }}
      >
        <label htmlFor="assistant-url">Server address</label>
        <input
          id="assistant-url"
          className="search-input"
          placeholder="http://localhost:11434/v1"
          spellCheck={false}
          maxLength={MAX_URL_LENGTH}
          value={baseUrl}
          onChange={(e) => setBaseUrl(e.target.value)}
        />
        <label htmlFor="assistant-model">Model</label>
        <input
          id="assistant-model"
          className="search-input"
          placeholder="The model’s name on that server"
          spellCheck={false}
          maxLength={MAX_MODEL_LENGTH}
          value={model}
          onChange={(e) => setModel(e.target.value)}
        />
        <label htmlFor="assistant-key">Key</label>
        <div className="assistant-key">
          <input
            id="assistant-key"
            type="password"
            className="search-input"
            autoComplete="off"
            placeholder={server.hasKey ? 'Saved. Type to replace it.' : chosen?.needsKey ? 'The key from your account' : 'Not needed for a server on this computer'}
            maxLength={MAX_KEY_LENGTH}
            value={key}
            onChange={(e) => setKey(e.target.value)}
          />
          {server.hasKey && (
            <button type="button" className="ui-btn sm" disabled={busy} onClick={() => void run(async () => void (await save(server.enabled, '')))}>
              Remove Key
            </button>
          )}
        </div>
        <button type="submit" className="ui-btn sm" disabled={busy}>
          {busy && <Loader2 size={12} className="spin" />}
          <span>Save and Test</span>
        </button>
      </form>
      {result && (
        <p className={`assistant-text ${result.ok ? 'is-ok' : 'is-bad'}`} role="status">
          {result.text}
        </p>
      )}
      {server.baseUrl !== '' && (
        <ToggleSwitch
          label="Use this AI server"
          description="Shows “Ask AI” in the Pipeline panel"
          checked={server.enabled}
          disabled={busy}
          onChange={(on) => void run(async () => void (await save(on)))}
        />
      )}
      {privacy && <p className="assistant-text">{privacy}</p>}
      <p className="assistant-text">
        Sent when you press “Ask AI”: your sentence, the number of points, size, point spacing and field names of the open clouds. Never
        sent: points, coordinates, file locations and the names of open items. The answer can only fill in steps; nothing runs until you
        press Run.
      </p>
    </div>
  );
};
