// Port of memory_agent/tools.py: model-facing specs and one dispatcher. A refused call comes back
// as an `Error: ...` string, never an exception.

import { lookupText, ORIGINAL } from "./lookup";
import { MemoryStore, PROFILE_TOKEN_BUDGET, ToolRefused } from "./store";

export const TOOL_NAMES = ["memory_save", "memory_update", "memory_forget", "memory_search", "profile_write"] as const;
export type ToolName = (typeof TOOL_NAMES)[number];

export interface ToolSpec {
  type: "function";
  function: {
    name: string;
    description: string;
    parameters: {
      type: "object";
      properties: Record<string, { type: string; description: string }>;
      required: string[];
      additionalProperties: false;
    };
  };
}

function spec(name: string, description: string, properties: Record<string, { type: string; description: string }>): ToolSpec {
  return {
    type: "function",
    function: {
      name,
      description,
      parameters: { type: "object", properties, required: Object.keys(properties), additionalProperties: false },
    },
  };
}

const KEY = { type: "string", description: "short stable label, e.g. 'home_city' or 'sister_name'" };
const TEXT = { type: "string", description: "the fact in one or two plain sentences" };

export const TOOL_SPECS: ToolSpec[] = [
  spec("memory_save", "Save a new long-term note about the user under a new key.", { key: KEY, text: TEXT }),
  spec(
    "memory_update",
    "Record a new value for an existing key. The old value is kept as a superseded version, " +
      "so 'what was my old X?' can still be answered.",
    { key: KEY, text: TEXT },
  ),
  spec(
    "memory_forget",
    "Erase every version of a key when the user asks you to forget it. Only a " +
      "'forgotten on request' marker without the value remains.",
    { key: KEY },
  ),
  spec(
    "memory_search",
    "Search long-term notes. Returns matches newest first, each marked current, superseded or forgotten.",
    { query: { type: "string", description: "what to look for" } },
  ),
  spec(
    "profile_write",
    `Write the pinned profile shown at the start of every conversation (about ${PROFILE_TOKEN_BUDGET} tokens). ` +
      "Text is '## <section>' headed sections; each one given replaces that section, and a section with an " +
      "empty body removes it.",
    { text: { type: "string", description: "'## <section>' headed sections" } },
  ),
];

export interface ToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface ToolResult {
  call: ToolCall;
  output: string;
  ok: boolean;
}

class BadArguments extends Error {}

function arg(args: Record<string, unknown>, name: string): string {
  if (!(name in args)) throw new BadArguments(`'${name}'`);
  return String(args[name]);
}

export function callTool(store: MemoryStore, call: ToolCall, now: string): ToolResult {
  const args = call.arguments && typeof call.arguments === "object" ? call.arguments : {};
  try {
    return { call, output: dispatch(store, call.name, args, now), ok: true };
  } catch (e) {
    if (e instanceof ToolRefused) return { call, output: `Error: ${e.message}`, ok: false };
    if (e instanceof BadArguments) return { call, output: `Error: bad arguments for ${call.name}: ${e.message}`, ok: false };
    throw e;
  }
}

function dispatch(store: MemoryStore, name: string, args: Record<string, unknown>, now: string): string {
  switch (name) {
    case "memory_save":
      return store.save(arg(args, "key"), arg(args, "text"), now);
    case "memory_update":
      return store.update(arg(args, "key"), arg(args, "text"), now);
    case "memory_forget":
      return store.forget(arg(args, "key"), now);
    case "memory_search":
      return lookupText(store, arg(args, "query"), store.lookup ?? ORIGINAL);
    case "profile_write":
      return store.writeProfile(arg(args, "text"));
    default:
      throw new ToolRefused(`unknown tool '${name}'; the tools are ${TOOL_NAMES.join(", ")}`);
  }
}
