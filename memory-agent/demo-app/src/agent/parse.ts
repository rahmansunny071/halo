import type { ParsedHit } from "./types";

const HIT = /^- \[(.+?)\] \((current|superseded), saved ([^)]+)\) (.*)$/;
const FORGOTTEN = /^- \[(.+?)\] forgotten on request \(([^)]+)\); value erased$/;

/** Parse a memory_search tool result (format_hits output) back into hits. */
export function parseHits(output: string): ParsedHit[] {
  const hits: ParsedHit[] = [];
  for (const line of output.split("\n")) {
    let m = HIT.exec(line);
    if (m) {
      hits.push({ key: m[1], status: m[2] as ParsedHit["status"], saved_at: m[3], text: m[4] });
      continue;
    }
    m = FORGOTTEN.exec(line);
    if (m) hits.push({ key: m[1], status: "forgotten", saved_at: m[2], text: null });
  }
  return hits;
}

/** Split a reply into the visible text and its `FINAL:` line (the training answer format). */
export function splitFinal(reply: string): { body: string; final: string | null } {
  const lines = reply.split("\n");
  for (let i = lines.length - 1; i >= 0; i--) {
    const m = /^\s*FINAL:\s*(.*)$/.exec(lines[i]);
    if (m) return { body: [...lines.slice(0, i), ...lines.slice(i + 1)].join("\n").trim(), final: m[1].trim() };
  }
  return { body: reply.trim(), final: null };
}

/** Strip <think> blocks some open models emit. */
export function stripThinking(text: string): string {
  return text.replace(/<think>[\s\S]*?<\/think>/g, "").replace(/^[\s\S]*?<\/think>/, "").trim();
}
