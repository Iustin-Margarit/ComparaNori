/**
 * Phase 8.2: the optional AI server (any OpenAI-compatible one: Ollama, LM Studio, OpenAI, Gemini,
 * OpenRouter). Off until the user gives an address. Shared by the settings page and the main process,
 * which alone holds the key and makes the call.
 */

export interface AssistantSettings {
  enabled: boolean;
  /** Up to and without `/chat/completions`, e.g. `http://localhost:11434/v1`. */
  baseUrl: string;
  model: string;
  /** Whether a key is stored. The key itself never leaves the main process. */
  hasKey: boolean;
}

/** `key`: a new one, '' to remove the stored one, undefined to keep it. */
export type AssistantSettingsChange = Omit<AssistantSettings, 'hasKey'> & { key?: string };

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export const NO_ASSISTANT: AssistantSettings = { enabled: false, baseUrl: '', model: '', hasKey: false };

/** The servers people are likely to have. The addresses are from each provider's own documentation. */
export interface AssistantServerChoice {
  id: string;
  name: string;
  baseUrl: string;
  needsKey: boolean;
  /** What to do before it works, and where the model's name comes from. */
  help: string;
}

export const ASSISTANT_SERVERS: readonly AssistantServerChoice[] = [
  {
    id: 'ollama',
    name: 'Ollama',
    baseUrl: 'http://localhost:11434/v1',
    needsKey: false,
    help: 'Free program that runs the AI on this computer. Install Ollama, download a model in it, then type that model’s name below.',
  },
  {
    id: 'lmstudio',
    name: 'LM Studio',
    baseUrl: 'http://localhost:1234/v1',
    needsKey: false,
    help: 'Free program that runs the AI on this computer. Load a model in LM Studio, switch on “Start server” in its Developer tab, then type that model’s name below.',
  },
  {
    id: 'openai',
    name: 'OpenAI',
    baseUrl: 'https://api.openai.com/v1',
    needsKey: true,
    help: 'Online. Make an API key in your OpenAI account and pick a model from its model list. Questions may cost money.',
  },
  {
    id: 'gemini',
    name: 'Gemini',
    baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai',
    needsKey: true,
    help: 'Online. Make an API key in Google AI Studio and pick a model from the Gemini model list. Questions may cost money.',
  },
  {
    id: 'openrouter',
    name: 'OpenRouter',
    baseUrl: 'https://openrouter.ai/api/v1',
    needsKey: true,
    help: 'Online, many models with one account. Make an API key on openrouter.ai and copy the name of a model there. Questions may cost money.',
  },
];

/** Who gets to see what is asked, in one sentence; '' while the address is not valid. */
export function whoSees(baseUrl: string): string {
  try {
    const s = checkBaseUrl(baseUrl);
    return s.local
      ? 'What you type goes only to that program on your computer.'
      : `What you type is sent to ${new URL(s.url).hostname}, whose own privacy terms and prices apply.`;
  } catch {
    return '';
  }
}

export const MAX_URL_LENGTH = 500;
export const MAX_MODEL_LENGTH = 200;
export const MAX_KEY_LENGTH = 1000;
export const MAX_MESSAGES = 8;
export const MAX_MESSAGE_LENGTH = 40_000;

const isLoopback = (host: string): boolean => host === 'localhost' || host === '[::1]' || /^127(?:\.\d{1,3}){3}$/.test(host);

/** The checked address without a trailing slash; throws with a message for the user. */
export function checkBaseUrl(raw: string): { url: string; origin: string; local: boolean; secure: boolean } {
  let u: URL;
  try {
    u = new URL(raw.trim());
  } catch {
    throw new Error('The server address is not valid. Example: http://localhost:11434/v1');
  }
  if (u.protocol !== 'https:' && u.protocol !== 'http:') throw new Error('The server address must start with http:// or https://.');
  if (u.username || u.password) throw new Error('Put the key in the key field, not in the server address.');
  if (u.search || u.hash) throw new Error('The server address must not contain "?" or "#".');
  const local = isLoopback(u.hostname);
  return {
    url: `${u.origin}${u.pathname}`.replace(/\/+$/, '').replace(/\/chat\/completions$/, ''),
    origin: u.origin,
    local,
    secure: u.protocol === 'https:' || local,
  };
}

/** What is wrong with the settings, or ''. */
export function assistantProblem(s: Pick<AssistantSettings, 'baseUrl' | 'model'>, withKey: boolean): string {
  try {
    if (!checkBaseUrl(s.baseUrl).secure && withKey) return 'A key is only sent over https, or to a server on this computer.';
  } catch (err) {
    return (err as Error).message;
  }
  return s.model.trim() === '' ? 'Enter the name of the model.' : '';
}
