import type { ToolCall, ToolSpec } from "@/memory/tools";
import type { ChatMessage, ModelClient, ModelTurn } from "./types";

export interface EndpointSettings {
  baseUrl: string;
  apiKey: string;
  model: string;
  temperature: number;
}

/** Some servers (or raw Qwen chat templates) return tool calls inside the text as
 * <tool_call>{"name": ..., "arguments": {...}}</tool_call>. Recover them. */
export function toolCallsFromText(content: string): { content: string; calls: ToolCall[] } {
  const calls: ToolCall[] = [];
  const rest = content.replace(/<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/g, (_, body: string) => {
    try {
      const parsed = JSON.parse(body);
      const args = typeof parsed.arguments === "string" ? JSON.parse(parsed.arguments) : parsed.arguments ?? {};
      calls.push({ id: `txt_${calls.length}_${Date.now().toString(36)}`, name: parsed.name, arguments: args });
      return "";
    } catch {
      return _;
    }
  });
  return { content: rest.trim(), calls };
}

export function openAIClient(settings: EndpointSettings): ModelClient {
  const base = settings.baseUrl.replace(/\/+$/, "");
  return {
    label: settings.model || "OpenAI-compatible",
    isMock: false,
    async respond(messages: ChatMessage[], tools: ToolSpec[], signal?: AbortSignal): Promise<ModelTurn> {
      const body: Record<string, unknown> = {
        model: settings.model,
        messages,
        temperature: settings.temperature,
      };
      if (tools.length) {
        body.tools = tools;
        body.tool_choice = "auto";
      }
      const res = await fetch(`${base}/chat/completions`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(settings.apiKey ? { Authorization: `Bearer ${settings.apiKey}` } : {}),
        },
        body: JSON.stringify(body),
        signal,
      });
      if (!res.ok) {
        const text = await res.text().catch(() => "");
        throw new Error(`${res.status} ${res.statusText}: ${text.slice(0, 300)}`);
      }
      const data = await res.json();
      const msg = data?.choices?.[0]?.message ?? {};
      let calls: ToolCall[] = (msg.tool_calls ?? []).map((c: { id?: string; function: { name: string; arguments: string | object } }, i: number) => {
        let args: Record<string, unknown> = {};
        if (typeof c.function.arguments === "string") {
          try {
            args = JSON.parse(c.function.arguments || "{}");
          } catch {
            args = { _raw: c.function.arguments };
          }
        } else args = (c.function.arguments as Record<string, unknown>) ?? {};
        return { id: c.id || `call_${i}`, name: c.function.name, arguments: args };
      });
      let content: string = msg.content ?? "";
      if (!calls.length && content.includes("<tool_call>")) {
        const recovered = toolCallsFromText(content);
        calls = recovered.calls;
        content = recovered.content;
      }
      return { content, toolCalls: calls };
    },
  };
}

// On Lovable, the hosted model sits behind the project's llm-proxy edge function.
const SUPABASE_URL = import.meta.env.VITE_SUPABASE_URL as string | undefined;

export const PRESETS: { id: string; label: string; baseUrl: string; model: string; note: string }[] = [
  {
    id: "hosted-hf",
    label: "Hosted (HF): trained model",
    baseUrl: SUPABASE_URL ? `${SUPABASE_URL.replace(/\/+$/, "")}/functions/v1/llm-proxy` : "/hf/v1",
    model: "memory-agent",
    note: "The trained memory agent on an HF Inference Endpoint. On Lovable it goes through the llm-proxy edge function (secrets HF_TOKEN, ENDPOINT_URL); in dev through the /hf proxy (HF_ENDPOINT_URL and HF_TOKEN in .env.local). Leave the API key empty. A cold start takes a few minutes.",
  },
  {
    id: "local",
    label: "Local server (llama.cpp / LM Studio / Ollama)",
    baseUrl: "http://localhost:11434/v1",
    model: "qwen3:4b-instruct",
    note: "On-device: nothing leaves your machine. Ollama is :11434, LM Studio :1234, llama.cpp :8080.",
  },
  {
    id: "nebius",
    label: "Nebius Token Factory",
    baseUrl: "https://api.tokenfactory.nebius.com/v1",
    model: "Qwen/Qwen3-4B-fast",
    note: "Cheap hosted Qwen models; check the model id in the Nebius console.",
  },
  {
    id: "openrouter",
    label: "OpenRouter",
    baseUrl: "https://openrouter.ai/api/v1",
    model: "qwen/qwen3-30b-a3b-instruct-2507",
    note: "Any tool-calling model on OpenRouter.",
  },
  {
    id: "baseten",
    label: "Baseten (trained model, L6.2)",
    baseUrl: "/baseten/v1",
    model: "memory-agent",
    note: "Through the dev server's /baseten proxy: set BASETEN_BASE_URL and BASETEN_API_KEY in .env.local (no VITE_ prefix); the key never reaches the browser. Leave the API key field empty.",
  },
];
