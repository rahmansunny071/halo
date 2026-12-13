import { MemoryStore, type Note } from "@/memory/store";
import { MAX_MODEL_TURNS_PER_CONVERSATION, sessionPrompt, systemPrompt } from "@/memory/prompts";
import { callTool, TOOL_SPECS, type ToolCall } from "@/memory/tools";
import { parseHits, stripThinking } from "./parse";
import type { ChatMessage, ModelClient, ModelTurn, TraceEvent } from "./types";

export interface TurnResult {
  reply: string;
  trace: TraceEvent[];
  /** The conversation after this turn, without the system message. */
  history: ChatMessage[];
  modelCalls: number;
  outOfTurns: boolean;
}

export interface TurnOptions {
  client: ModelClient;
  store: MemoryStore;
  history: ChatMessage[];
  userText: string;
  date: string;
  /** false = consolidate mode: no memory tools during the chat. */
  tools?: boolean;
  onEvent?: (event: TraceEvent) => void;
  signal?: AbortSignal;
}

let counter = 0;
export const uid = (prefix = "id") => `${prefix}_${Date.now().toString(36)}_${(counter++).toString(36)}`;

function copyNote(note: Note | undefined): Note | null {
  return note ? { key: note.key, forgotten_at: note.forgotten_at, versions: note.versions.map((v) => ({ ...v })) } : null;
}

function assistantMessage(turn: ModelTurn): ChatMessage {
  const message: ChatMessage = { role: "assistant", content: turn.content };
  if (turn.toolCalls.length) {
    message.tool_calls = turn.toolCalls.map((c) => ({
      id: c.id,
      type: "function",
      function: { name: c.name, arguments: JSON.stringify(c.arguments) },
    }));
  }
  return message;
}

/** Run one tool call against the store and describe it for the UI. */
export function runTool(store: MemoryStore, call: ToolCall, date: string): { event: TraceEvent; output: string } {
  const key = typeof call.arguments?.key === "string" ? (call.arguments.key as string).trim() : undefined;
  const before = key ? copyNote(store.notes.get(key)) : undefined;
  const profileBefore = call.name === "profile_write" ? { ...store.profile } : undefined;
  const result = callTool(store, call, date);
  const event: TraceEvent = {
    id: call.id,
    op: call.name,
    args: call.arguments,
    output: result.output,
    ok: result.ok,
    key,
    before,
    after: key ? copyNote(store.notes.get(key)) : undefined,
    profileBefore,
    profileAfter: call.name === "profile_write" ? { ...store.profile } : undefined,
    hits: call.name === "memory_search" ? parseHits(result.output) : undefined,
    at: new Date().toISOString(),
  };
  return { event, output: result.output };
}

/** Let the model act until it replies without tool calls (at most 8 model turns, as in training). */
export async function converse(
  client: ModelClient,
  store: MemoryStore,
  messages: ChatMessage[],
  date: string,
  useTools: boolean,
  onEvent?: (e: TraceEvent) => void,
  signal?: AbortSignal,
): Promise<{ reply: string; trace: TraceEvent[]; modelCalls: number; outOfTurns: boolean }> {
  const trace: TraceEvent[] = [];
  for (let i = 0; i < MAX_MODEL_TURNS_PER_CONVERSATION; i++) {
    const turn = await client.respond(messages, useTools ? TOOL_SPECS : [], signal);
    turn.toolCalls.forEach((c, j) => (c.id = c.id || `call_${trace.length + j}`));
    turn.content = stripThinking(turn.content ?? "");
    messages.push(assistantMessage(turn));
    if (!turn.toolCalls.length) return { reply: turn.content, trace, modelCalls: i + 1, outOfTurns: false };
    for (const call of turn.toolCalls) {
      const { event, output } = runTool(store, call, date);
      trace.push(event);
      onEvent?.(event);
      messages.push({ role: "tool", tool_call_id: call.id, name: call.name, content: output });
    }
  }
  return { reply: "", trace, modelCalls: MAX_MODEL_TURNS_PER_CONVERSATION, outOfTurns: true };
}

/** One user turn in a live chat session. The system prompt is rebuilt each turn so a profile
 * written earlier in the session is already pinned. */
export async function runTurn(opts: TurnOptions): Promise<TurnResult> {
  const { client, store, history, userText, date, onEvent, signal } = opts;
  const messages: ChatMessage[] = [
    { role: "system", content: systemPrompt(date, store.profileText()) },
    ...history,
    { role: "user", content: userText },
  ];
  const out = await converse(client, store, messages, date, opts.tools !== false, onEvent, signal);
  return { ...out, history: messages.slice(1) };
}

export function renderTranscript(history: ChatMessage[]): string {
  return history
    .filter((m) => (m.role === "user" || m.role === "assistant") && m.content && !m.tool_calls?.length)
    .map((m) => `${m.role === "user" ? "User" : "Assistant"}: ${m.content}`)
    .join("\n");
}

/** End-of-session consolidation: the training-time SESSION_PROMPT over this session's transcript. */
export async function consolidate(
  client: ModelClient,
  store: MemoryStore,
  history: ChatMessage[],
  date: string,
  onEvent?: (e: TraceEvent) => void,
  signal?: AbortSignal,
) {
  const messages: ChatMessage[] = [
    { role: "system", content: systemPrompt(date, store.profileText()) },
    { role: "user", content: sessionPrompt(date, renderTranscript(history)) },
  ];
  return converse(client, store, messages, date, true, onEvent, signal);
}
