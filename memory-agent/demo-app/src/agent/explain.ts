// "Explain decision": provenance (what an answer read and wrote) and ablation (which memories,
// when removed, change the answer). Ablation is model-agnostic: it replays the same turn on a
// copy of the store with one memory removed, and nothing it writes is kept.

import { MemoryStore, type StoreDict } from "@/memory/store";
import { normalize, searchTerms, STOPWORDS } from "@/memory/text";
import { runTurn } from "./loop";
import { splitFinal } from "./parse";
import type { ChatMessage, ModelClient, TraceEvent } from "./types";

export type MemoryRef = { type: "note"; key: string } | { type: "profile"; section: string };

export const refId = (r: MemoryRef) => (r.type === "note" ? `note:${r.key}` : `profile:${r.section}`);
export const refLabel = (r: MemoryRef) => (r.type === "note" ? r.key : `profile · ${r.section}`);

export interface ReadItem {
  ref: MemoryRef;
  text: string | null;
  status: "current" | "superseded" | "forgotten" | "pinned";
  saved_at?: string;
  usage: "cited" | "retrieved" | "in context";
}

export interface Provenance {
  reads: ReadItem[];
  writes: TraceEvent[];
}

const GENERIC = new Set([...STOPWORDS, "user", "likes", "dislikes", "favorite", "name", "home", "city", "moved", "notes", "profile"]);

function distinctiveTerms(text: string, exclude: Set<string>): string[] {
  return searchTerms(text).filter((t) => t.length > 2 && !GENERIC.has(t) && !exclude.has(t));
}

/** Did the reply use this memory? Cheap lexical check: a distinctive term of the memory (one the
 * user didn't just say) shows up in the reply. Ablation is the real test. */
export function isCited(memoryText: string, reply: string, userText: string): boolean {
  const userTerms = new Set(searchTerms(userText));
  const replyTerms = new Set(searchTerms(reply));
  return distinctiveTerms(memoryText, userTerms).some((t) => replyTerms.has(t) || replyTerms.has(t.replace(/s$/, "")));
}

export function provenance(
  trace: TraceEvent[],
  profileBefore: Record<string, string>,
  reply: string,
  userText: string,
): Provenance {
  const reads: ReadItem[] = [];
  const seen = new Set<string>();
  for (const [section, body] of Object.entries(profileBefore)) {
    const ref: MemoryRef = { type: "profile", section };
    seen.add(refId(ref));
    reads.push({
      ref,
      text: body,
      status: "pinned",
      usage: isCited(`${section} ${body}`, reply, userText) ? "cited" : "in context",
    });
  }
  const rewritten = new Set(trace.filter((e) => e.op === "memory_forget" || e.op === "memory_update").map((e) => e.key));
  for (const e of trace) {
    if (e.op !== "memory_search" || !e.hits) continue;
    for (const h of e.hits) {
      const id = `note:${h.key}:${h.status}:${h.saved_at}`;
      if (seen.has(id)) continue;
      seen.add(id);
      reads.push({
        ref: { type: "note", key: h.key },
        text: h.text,
        status: h.status,
        saved_at: h.saved_at,
        usage: h.text && h.text !== "[erased]" && !rewritten.has(h.key) && isCited(h.text, reply, userText) ? "cited" : "retrieved",
      });
    }
  }
  const writes = trace.filter((e) => e.op !== "memory_search");
  return { reads, writes };
}

/** The memories worth ablating: every profile section and every note this turn retrieved. */
export function ablationCandidates(p: Provenance): MemoryRef[] {
  const out: MemoryRef[] = [];
  const ids = new Set<string>();
  for (const r of p.reads) {
    if (r.status === "forgotten") continue;
    const id = refId(r.ref);
    if (ids.has(id)) continue;
    ids.add(id);
    out.push(r.ref);
  }
  return out;
}

export function withoutMemory(store: StoreDict, ref: MemoryRef): MemoryStore {
  const copy = MemoryStore.fromDict(store);
  if (ref.type === "note") copy.notes.delete(ref.key);
  else delete copy.profile[ref.section];
  return copy;
}

/** Compare two replies by their FINAL line when both have one, else by word overlap. */
export function answersDiffer(a: string, b: string): boolean {
  const fa = splitFinal(a).final;
  const fb = splitFinal(b).final;
  if (fa !== null && fb !== null) return normalize(fa) !== normalize(fb);
  const wa = new Set(searchTerms(splitFinal(a).body));
  const wb = new Set(searchTerms(splitFinal(b).body));
  if (!wa.size && !wb.size) return false;
  const inter = [...wa].filter((w) => wb.has(w)).length;
  const union = new Set([...wa, ...wb]).size;
  return inter / union < 0.6;
}

export interface AblationResult {
  ref: MemoryRef;
  reply: string;
  changed: boolean;
  trace: TraceEvent[];
  error?: string;
}

export async function ablate(opts: {
  client: ModelClient;
  storeBefore: StoreDict;
  historyBefore: ChatMessage[];
  userText: string;
  date: string;
  original: string;
  candidates: MemoryRef[];
  tools: boolean;
  onResult?: (r: AblationResult) => void;
  signal?: AbortSignal;
}): Promise<AblationResult[]> {
  const results: AblationResult[] = [];
  for (const ref of opts.candidates) {
    let r: AblationResult;
    try {
      const out = await runTurn({
        client: opts.client,
        store: withoutMemory(opts.storeBefore, ref),
        history: opts.historyBefore,
        userText: opts.userText,
        date: opts.date,
        tools: opts.tools,
        signal: opts.signal,
      });
      r = { ref, reply: out.reply, changed: answersDiffer(opts.original, out.reply), trace: out.trace };
    } catch (e) {
      r = { ref, reply: "", changed: false, trace: [], error: e instanceof Error ? e.message : String(e) };
    }
    results.push(r);
    opts.onResult?.(r);
  }
  return results;
}
