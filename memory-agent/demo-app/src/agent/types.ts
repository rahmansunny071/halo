import type { HitStatus, Note } from "@/memory/store";
import type { ToolCall, ToolName, ToolSpec } from "@/memory/tools";

/** An OpenAI-format chat message, as sent to the model. */
export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string | null;
  tool_calls?: { id: string; type: "function"; function: { name: string; arguments: string } }[];
  tool_call_id?: string;
  name?: string;
}

export interface ModelTurn {
  content: string;
  toolCalls: ToolCall[];
}

/** Anything that answers a chat with tools: the mock policy or an OpenAI-compatible endpoint. */
export interface ModelClient {
  label: string;
  isMock: boolean;
  respond(messages: ChatMessage[], tools: ToolSpec[], signal?: AbortSignal): Promise<ModelTurn>;
}

export interface ParsedHit {
  key: string;
  status: HitStatus;
  saved_at: string;
  text: string | null;
}

/** One memory tool call as the UI shows it, with enough state to draw a diff. */
export interface TraceEvent {
  id: string;
  op: ToolName | string;
  args: Record<string, unknown>;
  output: string;
  ok: boolean;
  key?: string;
  before?: Note | null;
  after?: Note | null;
  profileBefore?: Record<string, string>;
  profileAfter?: Record<string, string>;
  hits?: ParsedHit[];
  at: string; // wall-clock ISO time
  redacted?: boolean;
}
