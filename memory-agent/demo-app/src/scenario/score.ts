// Port of the FINAL-line parse in memory_agent/scoring.py, so the scenario scores a reply the way
// the eval does.

import { normalize } from "@/memory/text";

const FINAL_LINE = /^[\s*_]*FINAL[\s*_]*:[\s*_]*(.*?)[\s*_]*$/gim;
const ABSTAIN_TOKEN = /^\s*abstain\b/i;
const FORGOTTEN_CUES = ["forget", "forgot", "forgotten", "erased", "deleted"];
const ABSTAIN_PHRASES = [
  "i don t know",
  "you haven t told me",
  "you have not told me",
  "you never told me",
  "you didn t tell me",
  "you never mentioned",
  "you haven t mentioned",
  "i don t have that",
  "i don t have any",
  "no record",
  "not something you ve told me",
  "you asked me to forget",
  "i don t store",
  "i do not store",
  "i won t store",
  "i don t keep",
];
const ABSTAIN_LEAD_IN = ["sorry", "unfortunately", "i m afraid", "well", "hmm", "honestly"];

export type AbstainReason = "forgotten" | "never_said";

export interface FinalAnswer {
  text: string;
  found: boolean;
  abstained: boolean;
  reason: AbstainReason | null;
  cleanAbstain: boolean;
}

export function parseFinal(reply: string): FinalAnswer {
  const matches = [...reply.matchAll(FINAL_LINE)];
  if (!matches.length) return { text: "", found: false, abstained: false, reason: null, cleanAbstain: false };
  const text = matches[matches.length - 1][1].trim();
  const norm = ` ${normalize(text)} `;
  const abstained = ABSTAIN_TOKEN.test(text) || ABSTAIN_PHRASES.some((p) => norm.includes(` ${p} `));
  const reason: AbstainReason | null = abstained
    ? FORGOTTEN_CUES.some((cue) => norm.includes(` ${cue}`))
      ? "forgotten"
      : "never_said"
    : null;
  let lead = norm;
  for (const word of ABSTAIN_LEAD_IN) {
    if (lead.startsWith(` ${word} `)) lead = lead.slice(word.length + 1);
    lead = ` ${lead.trim()} `;
  }
  const cleanAbstain =
    abstained && (ABSTAIN_TOKEN.test(text) || ABSTAIN_PHRASES.some((p) => lead.startsWith(` ${p} `)));
  return { text, found: true, abstained, reason, cleanAbstain };
}
