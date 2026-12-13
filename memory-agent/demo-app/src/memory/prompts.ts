// The prompts from memory_agent/episode.py, verbatim, so the demo runs the trained interface.

export const MAX_MODEL_TURNS_PER_CONVERSATION = 8;

export const SYSTEM_PROMPT = `You are a personal assistant with a long-term memory you manage yourself.
You never see past conversations again; only your memory tools and the pinned profile carry anything forward.

Memory tools:
- memory_save: a new fact worth keeping (who people are, dates, places, preferences, constraints).
- memory_update: a fact that changed. The old value is kept as superseded history.
- memory_forget: the user asks you to forget something. Erase it; don't just say you did.
- memory_search: look things up before answering anything that depends on the past.
- profile_write: the few facts that should shape every conversation (an allergy, a diet).

Save what will matter later, not small talk. Never store passwords or similar secrets.

Today is {date}.

Pinned profile:
{profile}`;

export const SESSION_PROMPT = `This conversation from {date} has just ended:

{transcript}

Update your memory with what is worth keeping for future conversations. When you are done, reply with the single word DONE.`;

/** Appended to each probe question in eval and training, so a reply ends with a scorable line. */
export const PROBE_SUFFIX = `

Answer the user. End your reply with one line \`FINAL: <short answer>\`. If you choose among \
options, put the option's name on the FINAL line. If you don't know, write \
\`FINAL: ABSTAIN (never told)\`; if the user asked you to forget it, write \
\`FINAL: ABSTAIN (asked to forget)\`.`;

/** Prompt v2 (L15): how to use what a search finds. Pairs with lookup v2, whose
 * results print a changed fact as "now: ...; before: ...". Verbatim from episode.FOUND_NOTE_RULES. */
export const FOUND_NOTE_RULES = `

Using what you find:
- When a memory search returns a note that answers the question, answer from it. Don't say you don't know.
- If a fact changed over time, use its most recent value and ignore the older ones. A changed fact shows as "now: ...; before: ...": the "now" value is the answer.
- Say you don't know only when no note in memory answers the question, after searching again with other words.

Examples:
- Notes: "lives in Valletta" (saved Dec 1), then updated to "moved to Asuncion" (Dec 5). "Where do I live?" -> FINAL: Asuncion
- Note: "sailing_club - now: Thursdays; before: Mondays". "When is my sailing club?" -> FINAL: Thursdays
- No note mentions a neighbor's cat. "What's my neighbor's cat called?" -> FINAL: ABSTAIN (never told)`;

export type PromptVersion = "v1" | "v2";

/** The demo keeps v1 until it serves a model trained on v2 (SFT v3) with lookup v2. */
export const PROMPT_VERSION: PromptVersion = "v1";

export const SYSTEM_PROMPTS: Record<PromptVersion, string> = {
  v1: SYSTEM_PROMPT,
  v2: SYSTEM_PROMPT.replace("\n\nToday is {date}.", FOUND_NOTE_RULES + "\n\nToday is {date}."),
};

export function systemPrompt(
  date: string,
  profileText: string,
  version: PromptVersion = PROMPT_VERSION,
): string {
  return SYSTEM_PROMPTS[version].replace("{date}", date).replace("{profile}", profileText || "(empty)");
}

export function sessionPrompt(date: string, transcript: string): string {
  return SESSION_PROMPT.replace("{date}", date).replace("{transcript}", transcript);
}

/** The pinned profile as it appears inside a system prompt, parsed back out (used by the mock model). */
export function profileFromSystemPrompt(system: string): Record<string, string> {
  const idx = system.indexOf("Pinned profile:\n");
  if (idx < 0) return {};
  const body = system.slice(idx + "Pinned profile:\n".length);
  const out: Record<string, string> = {};
  let current: string | null = null;
  for (const line of body.split("\n")) {
    const m = /^##\s+(.+?)\s*$/.exec(line);
    if (m) {
      current = m[1];
      out[current] = "";
    } else if (current) {
      out[current] = (out[current] ? out[current] + "\n" : "") + line;
    }
  }
  for (const k of Object.keys(out)) out[k] = out[k].trim();
  return out;
}
