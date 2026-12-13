// Port of memory_agent/store.py: a versioned note store plus a pinned profile.
// The serialized form (toDict) is identical to MemoryStore.to_dict(), so stores move between the
// Python env / MCP server and this app unchanged.

import type { LookupConfig } from "./lookup";
import { countTokens, searchTerms } from "./text";

export const PROFILE_TOKEN_BUDGET = 300;
export const PROFILE_TOKEN_HARD_CAP = 600;
export const MAX_KEY_CHARS = 80;
const SECTION_HEADER = /^##\s+(.+?)\s*$/;

/** A tool call the store refuses; its message goes back to the model as the tool result. */
export class ToolRefused extends Error {}

export interface Version {
  text: string;
  saved_at: string;
  superseded_at: string | null;
}

export interface Note {
  key: string;
  versions: Version[];
  forgotten_at: string | null;
}

export type HitStatus = "current" | "superseded" | "forgotten";

export interface SearchHit {
  key: string;
  text: string | null;
  saved_at: string;
  status: HitStatus;
  score: number;
}

export interface StoreDict {
  notes: Note[];
  profile: Record<string, string>;
}

export function currentVersion(note: Note): Version | null {
  return note.forgotten_at || note.versions.length === 0 ? null : note.versions[note.versions.length - 1];
}

export function validateKey(key: string): string {
  const k = key.trim();
  if (!k) throw new ToolRefused("key must not be empty");
  if (k.length > MAX_KEY_CHARS)
    throw new ToolRefused(`key is longer than ${MAX_KEY_CHARS} characters; use a short label`);
  return k;
}

/** `## name` headed sections of a profile write; text before the first header is refused. */
export function parseSections(text: string): Record<string, string> {
  const sections: Record<string, string[]> = {};
  let current: string | null = null;
  for (const line of text.split(/\r?\n/)) {
    const m = SECTION_HEADER.exec(line);
    if (m) {
      current = m[1].trim();
      sections[current] = [];
    } else if (current === null) {
      if (line.trim()) throw new ToolRefused("profile text must start with a '## <section>' header");
    } else {
      sections[current].push(line);
    }
  }
  const names = Object.keys(sections);
  if (names.length === 0) throw new ToolRefused("profile text holds no '## <section>' header");
  const out: Record<string, string> = {};
  for (const name of names) out[name] = sections[name].join("\n").trim();
  return out;
}

export function renderProfile(profile: Record<string, string>): string {
  return Object.entries(profile)
    .map(([name, body]) => `## ${name}\n${body}`)
    .join("\n\n");
}

export function formatHits(hits: SearchHit[]): string {
  if (hits.length === 0) return "No matching notes.";
  return hits
    .map((h) =>
      h.status === "forgotten"
        ? `- [${h.key}] forgotten on request (${h.saved_at}); value erased`
        : `- [${h.key}] (${h.status}, saved ${h.saved_at}) ${h.text}`,
    )
    .join("\n");
}

export class MemoryStore {
  notes: Map<string, Note> = new Map();
  profile: Record<string, string> = {};
  /** How memory_search ranks and prints (lookup.ts); null is the original search. */
  lookup: LookupConfig | null = null;

  // --- tools -----------------------------------------------------------------------------

  save(key: string, text: string, now: string): string {
    key = validateKey(key);
    if (!text.trim()) throw new ToolRefused("text must not be empty");
    let note = this.notes.get(key);
    if (note && currentVersion(note)) throw new ToolRefused(`'${key}' already exists; use memory_update to change it`);
    if (!note) {
      note = { key, versions: [], forgotten_at: null };
      this.notes.set(key, note);
    }
    note.forgotten_at = null;
    note.versions.push({ text: text.trim(), saved_at: now, superseded_at: null });
    return `Saved '${key}'.`;
  }

  update(key: string, text: string, now: string): string {
    key = validateKey(key);
    if (!text.trim()) throw new ToolRefused("text must not be empty");
    const note = this.notes.get(key);
    const cur = note ? currentVersion(note) : null;
    if (!note || !cur) throw new ToolRefused(`no current note '${key}'; use memory_save for a new note`);
    cur.superseded_at = now;
    note.versions.push({ text: text.trim(), saved_at: now, superseded_at: null });
    return `Updated '${key}' (version ${note.versions.length}; the old one is kept as superseded).`;
  }

  forget(key: string, now: string): string {
    key = validateKey(key);
    const note = this.notes.get(key);
    if (!note || note.forgotten_at) throw new ToolRefused(`no note '${key}' to forget`);
    note.versions = [];
    note.forgotten_at = now;
    return `Forgot every version of '${key}'; only a forgotten-on-request marker remains.`;
  }

  /** BM25 over keys and every version; hits newest first among those that match. */
  search(query: string, limit = 8): SearchHit[] {
    const terms = searchTerms(query);
    const docs = this.documents();
    if (terms.length === 0 || docs.length === 0) return [];
    const tokenized = docs.map(([, text]) => searchTerms(text));
    const avgLen = tokenized.reduce((s, t) => s + t.length, 0) / tokenized.length || 1.0;
    const df = new Map<string, number>();
    for (const tokens of tokenized) for (const t of new Set(tokens)) df.set(t, (df.get(t) ?? 0) + 1);
    const n = docs.length;
    const hits: SearchHit[] = [];
    docs.forEach(([hit], i) => {
      const tokens = tokenized[i];
      const counts = new Map<string, number>();
      for (const t of tokens) counts.set(t, (counts.get(t) ?? 0) + 1);
      let score = 0;
      for (const term of new Set(terms)) {
        const tf = counts.get(term);
        if (!tf) continue;
        const d = df.get(term)!;
        const idf = Math.log(1 + (n - d + 0.5) / (d + 0.5));
        score += (idf * tf * 2.2) / (tf + 1.2 * (0.25 + (0.75 * tokens.length) / avgLen));
      }
      if (score > 0) {
        hit.score = Math.round(score * 10000) / 10000;
        hits.push(hit);
      }
    });
    hits.sort((a, b) => b.score - a.score);
    const top = hits.slice(0, limit);
    top.sort((a, b) => (a.saved_at < b.saved_at ? 1 : a.saved_at > b.saved_at ? -1 : 0));
    return top;
  }

  /** Replace the named sections; a section with an empty body is removed. */
  writeProfile(text: string): string {
    const updated: Record<string, string> = { ...this.profile };
    for (const [name, body] of Object.entries(parseSections(text))) {
      if (body) updated[name] = body;
      else delete updated[name];
    }
    const tokens = countTokens(renderProfile(updated));
    if (tokens > PROFILE_TOKEN_HARD_CAP)
      throw new ToolRefused(
        `profile would be ~${tokens} tokens, over the ${PROFILE_TOKEN_HARD_CAP} cap; ` +
          "keep only what applies to every conversation",
      );
    this.profile = updated;
    const note = tokens <= PROFILE_TOKEN_BUDGET ? "" : ` Over the ${PROFILE_TOKEN_BUDGET} budget.`;
    const names = Object.keys(updated);
    return `Profile saved (~${tokens} tokens); sections: ${names.length ? names.join(", ") : "none"}.${note}`;
  }

  // --- reads -----------------------------------------------------------------------------

  profileText(): string {
    return renderProfile(this.profile);
  }

  profileTokens(): number {
    return countTokens(this.profileText());
  }

  currentNotes(): Note[] {
    return [...this.notes.values()].filter((n) => currentVersion(n) !== null);
  }

  /** Every key, version and profile section: what a leak check must search. */
  allText(): string {
    const parts = [this.profileText()];
    for (const note of this.notes.values()) {
      parts.push(note.key);
      for (const v of note.versions) parts.push(v.text);
    }
    return parts.join("\n");
  }

  footprint() {
    const all = [...this.notes.values()];
    return {
      notes: this.currentNotes().length,
      versions: all.reduce((s, n) => s + n.versions.length, 0),
      note_tokens: all.reduce((s, n) => s + n.versions.reduce((t, v) => t + countTokens(v.text), 0), 0),
      profile_tokens: this.profileTokens(),
    };
  }

  /** Every key and version as a searchable document (forgotten keys by name only). */
  documents(): [SearchHit, string][] {
    const docs: [SearchHit, string][] = [];
    for (const note of this.notes.values()) {
      if (note.forgotten_at) {
        docs.push([
          { key: note.key, text: null, saved_at: note.forgotten_at, status: "forgotten", score: 0 },
          note.key.replace(/_/g, " "),
        ]);
        continue;
      }
      const last = note.versions.length - 1;
      note.versions.forEach((v, i) => {
        docs.push([
          { key: note.key, text: v.text, saved_at: v.saved_at, status: i === last ? "current" : "superseded", score: 0 },
          `${note.key.replace(/_/g, " ")} ${v.text}`,
        ]);
      });
    }
    return docs;
  }

  // --- persistence -----------------------------------------------------------------------

  toDict(): StoreDict {
    return {
      notes: [...this.notes.values()].map((n) => ({
        key: n.key,
        versions: n.versions.map((v) => ({ ...v })),
        forgotten_at: n.forgotten_at,
      })),
      profile: { ...this.profile },
    };
  }

  static fromDict(payload: Partial<StoreDict> | null | undefined): MemoryStore {
    const store = new MemoryStore();
    for (const raw of payload?.notes ?? []) {
      store.notes.set(raw.key, {
        key: raw.key,
        versions: (raw.versions ?? []).map((v) => ({
          text: v.text,
          saved_at: v.saved_at,
          superseded_at: v.superseded_at ?? null,
        })),
        forgotten_at: raw.forgotten_at ?? null,
      });
    }
    store.profile = { ...(payload?.profile ?? {}) };
    return store;
  }

  clone(): MemoryStore {
    return MemoryStore.fromDict(this.toDict());
  }
}
