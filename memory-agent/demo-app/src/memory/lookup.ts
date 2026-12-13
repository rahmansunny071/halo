// Port of memory_agent/lookup.py: lookup v2, the switchable internals of memory_search.
// ORIGINAL is the search the store always had; the other fields turn on the v2 pieces.
// src/test/lookup.test.ts checks this port against outputs written by the Python code.

import { formatHits, type MemoryStore, type Note, type SearchHit } from "./store";
import { searchTerms } from "./text";

const SUFFIXES = ["ingly", "edly", "ing", "ies", "ied", "ed", "es", "ly", "s"];

/** A light suffix stemmer: work/works/worked/working -> work. Consistent, not linguistic. */
export function stem(word: string): string {
  if (word.length <= 3 || /^\d+$/.test(word)) return word;
  for (const suffix of SUFFIXES) {
    if (word.endsWith(suffix) && word.length - suffix.length >= 3) {
      if (suffix === "s" && (word.endsWith("ss") || word.endsWith("us") || word.endsWith("is"))) return word;
      let base = word.slice(0, -suffix.length);
      if (suffix === "ies" || suffix === "ied") return base + "y";
      if (base.length >= 4 && base[base.length - 1] === base[base.length - 2] && !"lsz".includes(base[base.length - 1]))
        base = base.slice(0, -1);
      return base.endsWith("e") && base.length > 3 ? base.slice(0, -1) : base;
    }
  }
  return word.endsWith("e") ? word.slice(0, -1) : word;
}

function trigrams(word: string): Set<string> {
  const padded = `#${word}#`;
  const out = new Set<string>();
  for (let i = 0; i < padded.length - 2; i++) out.add(padded.slice(i, i + 3));
  return out;
}

export function trigramSim(a: string, b: string): number {
  const ta = trigrams(a);
  const tb = trigrams(b);
  let both = 0;
  for (const t of ta) if (tb.has(t)) both++;
  return ta.size && tb.size ? (2 * both) / (ta.size + tb.size) : 0;
}

export interface LookupConfig {
  name: string;
  stem: boolean;
  key_boost: number;
  k1: number;
  b: number;
  fuzzy: number;
  fuzzy_floor: number;
  embed: number;
  embed_floor: number;
  min_score: number;
  min_coverage: number;
  fill: number;
  fill_on_miss_only: boolean;
  order: "recency" | "score";
  history: boolean;
  keys_on_miss: boolean;
}

export const ORIGINAL: LookupConfig = {
  name: "original",
  stem: false,
  key_boost: 0,
  k1: 1.2,
  b: 0.75,
  fuzzy: 0,
  fuzzy_floor: 0.6,
  embed: 0,
  embed_floor: 0.3,
  min_score: 0,
  min_coverage: 0,
  fill: 0,
  fill_on_miss_only: false,
  order: "recency",
  history: false,
  keys_on_miss: false,
};

/** Lookup v2 as chosen by the offline benchmark; needs an embedder. */
export const V2: LookupConfig = {
  ...ORIGINAL,
  name: "v2",
  stem: true,
  embed: 1.0,
  embed_floor: 0.2,
  keys_on_miss: true,
  history: true,
};

/** Maps texts to unit vectors. */
export type Embedder = (texts: string[]) => number[][];
let embedder: Embedder | null = null;

export function setEmbedder(e: Embedder | null): void {
  embedder = e;
}

function terms(text: string, cfg: LookupConfig): string[] {
  const t = searchTerms(text);
  return cfg.stem ? t.map(stem) : t;
}

function docTokens(hit: SearchHit, body: string, cfg: LookupConfig): string[] {
  const tokens = terms(body, cfg);
  if (cfg.key_boost) {
    const keyTerms = terms(hit.key.replace(/_/g, " "), cfg);
    for (let i = 0; i < cfg.key_boost; i++) tokens.push(...keyTerms);
  }
  return tokens;
}

/** The hits the tool shows, in the order it shows them (before history regrouping). */
export function rank(store: MemoryStore, query: string, cfg: LookupConfig, limit = 8): SearchHit[] {
  const docs = store.documents();
  const qTerms = terms(query, cfg);
  if (docs.length === 0 || (qTerms.length === 0 && !cfg.embed)) return [];
  const tokenized = docs.map(([hit, body]) => docTokens(hit, body, cfg));
  const avgLen = tokenized.reduce((s, t) => s + t.length, 0) / tokenized.length || 1.0;
  const df = new Map<string, number>();
  for (const tokens of tokenized) for (const t of new Set(tokens)) df.set(t, (df.get(t) ?? 0) + 1);
  const n = docs.length;
  const unique = [...new Set(qTerms)];
  const idf = new Map<string, number>();
  for (const t of unique) {
    const d = df.get(t) ?? 0;
    idf.set(t, Math.log(1 + (n - d + 0.5) / (d + 0.5)));
  }
  const totalIdf = [...idf.values()].reduce((s, v) => s + v, 0) || 1.0;
  const bm25: number[] = tokenized.map((tokens) => {
    const counts = new Map<string, number>();
    for (const t of tokens) counts.set(t, (counts.get(t) ?? 0) + 1);
    if (cfg.min_coverage) {
      const covered = unique.filter((t) => counts.has(t)).reduce((s, t) => s + idf.get(t)!, 0);
      if (covered / totalIdf < cfg.min_coverage) return 0;
    }
    let score = 0;
    for (const term of unique) {
      const tf = counts.get(term);
      if (!tf) continue;
      score +=
        (idf.get(term)! * tf * (cfg.k1 + 1)) / (tf + cfg.k1 * (1 - cfg.b + (cfg.b * tokens.length) / avgLen));
    }
    return score;
  });
  let mixed = [...bm25];
  if (cfg.fuzzy || cfg.embed) {
    const top = Math.max(...bm25) || 1.0;
    mixed = bm25.map((s) => s / top);
  }
  if (cfg.fuzzy && unique.length) {
    tokenized.forEach((tokens, i) => {
      const vocab = [...new Set(tokens)];
      const sims = unique.map((term) => {
        const best = vocab.reduce((m, w) => Math.max(m, trigramSim(term, w)), 0);
        return best >= cfg.fuzzy_floor ? best : 0;
      });
      mixed[i] += cfg.fuzzy * (sims.reduce((s, v) => s + v, 0) / sims.length);
    });
  }
  if (cfg.embed) {
    if (!embedder) throw new Error(`lookup '${cfg.name}' needs an embedder; call setEmbedder first`);
    const vectors = embedder([query, ...docs.map(([, body]) => body)]);
    const q = vectors[0];
    vectors.slice(1).forEach((v, i) => {
      const cos = v.reduce((s, x, j) => s + x * q[j], 0);
      mixed[i] += (cfg.embed * Math.max(0, cos - cfg.embed_floor)) / (1 - cfg.embed_floor);
    });
  }
  const floor = cfg.fuzzy || cfg.embed ? cfg.min_score : 0;
  const hits: SearchHit[] = [];
  docs.forEach(([hit], i) => {
    if (mixed[i] > floor) {
      hit.score = Math.round(mixed[i] * 10000) / 10000;
      hits.push(hit);
    }
  });
  hits.sort((a, b) => b.score - a.score);
  const top = hits.slice(0, limit);
  if (cfg.fill && top.length < cfg.fill && !(cfg.fill_on_miss_only && top.length)) {
    const shown = new Set(top.map((h) => `${h.key}\u0000${h.saved_at}`));
    const newest = docs
      .map(([h]) => h)
      .filter((h) => h.status === "current" && !shown.has(`${h.key}\u0000${h.saved_at}`))
      .sort((a, b) => (a.saved_at < b.saved_at ? 1 : a.saved_at > b.saved_at ? -1 : 0));
    for (const h of newest.slice(0, cfg.fill - top.length)) {
      h.score = 0;
      top.push(h);
    }
  }
  if (cfg.order === "recency") top.sort((a, b) => (a.saved_at < b.saved_at ? 1 : a.saved_at > b.saved_at ? -1 : 0));
  return top;
}

function keyWords(key: string): Set<string> {
  return new Set(searchTerms(key.replace(/_/g, " ")).map(stem));
}

function lastSaved(note: Note): string {
  return note.versions.length ? note.versions[note.versions.length - 1].saved_at : "";
}

/** One line per key, "now: X; Before: Y", keys that share a word side by side, newest first. */
export function formatHistory(store: MemoryStore, hits: SearchHit[]): string {
  const order: string[] = [];
  for (const h of hits) if (!order.includes(h.key)) order.push(h.key);
  const groups: string[][] = [];
  const placed = new Set<string>();
  for (const key of order) {
    if (placed.has(key)) continue;
    const words = keyWords(key);
    const group = [key, ...order.filter((k) => !placed.has(k) && k !== key && [...keyWords(k)].some((w) => words.has(w)))];
    for (const k of group) placed.add(k);
    const notes = group.map((k) => store.notes.get(k)!);
    notes.sort((a, b) => (lastSaved(a) < lastSaved(b) ? 1 : lastSaved(a) > lastSaved(b) ? -1 : 0));
    groups.push(notes.map((n) => n.key));
  }
  const lines: string[] = [];
  for (const group of groups) {
    for (const key of group) {
      const note = store.notes.get(key)!;
      if (note.forgotten_at) {
        lines.push(`- [${key}] forgotten on request (${note.forgotten_at}); value erased`);
        continue;
      }
      const cur = note.versions[note.versions.length - 1];
      let line = `- [${key}] now: ${cur.text} (saved ${cur.saved_at})`;
      const older = note.versions.slice(0, -1).reverse();
      if (older.length)
        line += `. Before: ${older.map((v) => `${v.text} (saved ${v.saved_at}, replaced ${v.superseded_at})`).join("; ")}`;
      lines.push(line);
    }
  }
  if (groups.length < groups.reduce((s, g) => s + g.length, 0))
    lines.push("(Notes on the same topic are listed together, newest first.)");
  return lines.join("\n");
}

export function formatKeys(store: MemoryStore): string {
  const current = store.currentNotes().map((n) => n.key);
  return `Saved keys: ${current.length ? current.join(", ") : "(none)"}.`;
}

/** What memory_search returns under `cfg`. */
export function lookupText(store: MemoryStore, query: string, cfg: LookupConfig, limit = 8): string {
  const hits = rank(store, query, cfg, limit);
  if (hits.length === 0) {
    let text = "No matching notes.";
    if (cfg.keys_on_miss && store.currentNotes().length) text += ` ${formatKeys(store)}`;
    return text;
  }
  return cfg.history ? formatHistory(store, hits) : formatHits(hits);
}
