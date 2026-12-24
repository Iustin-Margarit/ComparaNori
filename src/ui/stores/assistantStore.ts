/** Phase 8.2: the text the user describes steps with, what came of it, and what was measured. Session only. */
import { create } from 'zustand';
import { NO_ASSISTANT, type AssistantSettings } from '@shared/assistant/settings';

export interface AssistantReply {
  /** The text it answers: hidden once the text is changed. */
  request: string;
  steps: number;
  /** Parts of the text without effect, in the user's words. */
  notUnderstood: string[];
  /** What a step does beyond the words that asked for it. */
  notes: string[];
  /** The AI server's own words, or what went wrong. */
  note: string;
  failed: boolean;
}

export interface AssistantState {
  text: string;
  reply: AssistantReply | null;
  /** A request to the AI server is on its way. */
  asking: boolean;
  measuring: boolean;
  /** Median point spacing in stored units, by `cloudId@version`. */
  spacing: Record<string, number>;
  server: AssistantSettings;
  setText: (text: string) => void;
}

export const useAssistantStore = create<AssistantState>((set) => ({
  text: '',
  reply: null,
  asking: false,
  measuring: false,
  spacing: {},
  server: NO_ASSISTANT,
  setText: (text) => set({ text }),
}));
