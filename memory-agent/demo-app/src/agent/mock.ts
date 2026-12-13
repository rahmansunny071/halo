// A deterministic, rule-based stand-in for the trained model so the demo runs offline.
//
// It plays by the same rules as a real model: it sees only the messages (system prompt with the
// pinned profile, the chat, and tool results) and acts only through the memory tools. It never
// reads the store directly, so ablating a memory changes its answers the way it would for a model.

import type { ToolCall, ToolSpec } from "@/memory/tools";
import { searchTerms } from "@/memory/text";
import { PROBE_SUFFIX, profileFromSystemPrompt } from "@/memory/prompts";
import { parseHits } from "./parse";
import type { ChatMessage, ModelClient, ModelTurn, ParsedHit } from "./types";

// ---------------------------------------------------------------------------------------------
// Intents

interface Fact {
  kind: "fact";
  key: string;
  label: string;
  value: string;
  text: string;
}
interface ProfileEdit {
  kind: "profile";
  section: string;
  value: string; // "" removes the section
  mode: "set" | "add" | "remove";
}
interface Forget {
  kind: "forget";
  subject: string;
}
interface Question {
  kind: "question";
  text: string;
  query: string;
  old: boolean;
  profileTopic: string | null;
}
interface Recommend {
  kind: "recommend";
  domain: "restaurant" | "recipe";
  options: Option[] | null; // null = use the built-in catalog
  text: string;
}
interface Secret {
  kind: "secret";
}
type Intent = Fact | ProfileEdit | Forget | Question | Recommend | Secret;

interface Option {
  name: string;
  attributes: string[];
}

export const RESTAURANTS: Option[] = [
  { name: "Brasa Grill", attributes: ["steak", "meat", "grill", "argentinian"] },
  { name: "Satay House", attributes: ["thai", "spicy", "peanuts", "noodles"] },
  { name: "Trattoria Nonna", attributes: ["italian", "pasta", "cheese", "pizza"] },
  { name: "Sushi Kaito", attributes: ["japanese", "sushi", "fish", "seafood"] },
  { name: "Green Fork", attributes: ["vegetarian", "salads", "mild", "healthy"] },
  { name: "Lotus Garden", attributes: ["thai", "spicy", "vegetarian", "tofu", "curry"] },
];

export const RECIPES: Option[] = [
  { name: "Beef stir-fry", attributes: ["beef", "meat", "noodles", "quick"] },
  { name: "Peanut noodles", attributes: ["peanuts", "noodles", "thai", "spicy"] },
  { name: "Mushroom risotto", attributes: ["vegetarian", "italian", "cheese", "rice", "mild"] },
  { name: "Lemon salmon", attributes: ["fish", "seafood", "quick"] },
  { name: "Green Thai curry with tofu", attributes: ["thai", "spicy", "vegetarian", "tofu", "curry"] },
  { name: "Chickpea coconut curry", attributes: ["vegetarian", "vegan", "spicy", "curry", "indian"] },
];

const DIET_FORBIDS: Record<string, string[]> = {
  vegetarian: ["meat", "steak", "beef", "pork", "chicken", "fish", "seafood", "bacon", "salmon"],
  vegan: ["meat", "steak", "beef", "pork", "chicken", "fish", "seafood", "bacon", "salmon", "cheese", "dairy", "eggs"],
  pescatarian: ["meat", "steak", "beef", "pork", "chicken", "bacon"],
  "gluten-free": ["gluten", "wheat", "pasta", "bread", "noodles"],
  keto: ["pasta", "rice", "bread", "noodles", "sugar"],
  halal: ["pork", "bacon", "alcohol"],
  kosher: ["pork", "bacon", "shellfish"],
};

const RELATIONS =
  "sister|brother|mom|mother|dad|father|wife|husband|partner|son|daughter|dog|cat|boss|friend|roommate|cousin|aunt|uncle|grandma|grandpa";
const PROPER = "[A-Z][\\w'’-]*(?:\\s+[A-Z][\\w'’-]*)*";

const slug = (s: string) =>
  s
    .toLowerCase()
    .replace(/['’]s\b/g, "")
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_|_$/g, "")
    .slice(0, 40);
const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
const clean = (s: string) =>
  s
    .trim()
    .replace(/\s+(please|now|anymore|these days|nowadays)$/i, "")
    .replace(/[.!?,;:]+$/, "")
    .trim();

function fact(key: string, label: string, value: string, extra?: string): Fact {
  const v = clean(value);
  return { kind: "fact", key, label, value: v, text: `${label}: ${v}${extra ? ` (${extra})` : ""}.` };
}

function clauses(text: string): string[] {
  return text
    .split(/(?<=[.!?;])\s+|\n+|\s+(?:and also|but also|also,?)\s+|,?\s+(?:and|but)\s+(?=(?:my|i|i'm|i’m)\b)/i)
    .map((c) => c.trim())
    .filter(Boolean);
}

function parseOptions(text: string): Option[] | null {
  const m = /options?\s*:\s*(.+)$/im.exec(text) ?? /\bbetween\s+(.+?)(?:[?.!]|$)/i.exec(text);
  if (!m) return null;
  const names = m[1]
    .split(/\s*(?:;|,|\bor\b|\band\b)\s*/i)
    .map((s) => clean(s))
    .filter(Boolean);
  if (names.length < 2) return null;
  const catalog = [...RESTAURANTS, ...RECIPES];
  return names.map((name) => {
    const known = catalog.find((o) => o.name.toLowerCase() === name.toLowerCase());
    const attrs = known ? known.attributes : [];
    return { name: known?.name ?? name, attributes: [...attrs, ...searchTerms(name)] };
  });
}

const QUESTION_START =
  /^(what|where|when|who|which|how|do you|did i|am i|have i|is my|are my|remind me|tell me|can you remember|remember)\b/i;
const RECOMMEND =
  /\b(recommend|suggest|pick (?:a|one|something|between)|choose|where should (?:i|we) (?:eat|go)|what should (?:i|we) (?:eat|cook|order|make|have)|dinner ideas|ideas for (?:dinner|lunch)|book a table|plan (?:a )?dinner)\b/i;

const TOPICS: [RegExp, (m: RegExpExecArray) => string][] = [
  [/\b(live|living|city|home|moved|based|reside)\b/i, () => "home city"],
  [/\b(work|job|employer|company)\b/i, () => "employer job"],
  [/\bbirthday\b/i, () => "birthday"],
  [new RegExp(`\\b(${RELATIONS})(?:['’]s)?\\b`, "i"), (m) => `${m[1].toLowerCase()} name`],
  [/\bfavou?rite\s+(\w+)/i, (m) => `favorite ${m[1]}`],
  [/\b(like|love|enjoy|food|cuisine|prefer)\b/i, () => "likes favorite food cuisine"],
];

function parseIntents(text: string): Intent[] {
  const intents: Intent[] = [];
  const whole = text.trim();

  if (/\b(password|passcode|pin code|social security|ssn|credit card number)\b/i.test(whole)) {
    return [{ kind: "secret" }];
  }

  if (RECOMMEND.test(whole)) {
    const domain = /\b(cook|recipe|make|meal ?prep|bake)\b/i.test(whole) ? "recipe" : "restaurant";
    return [{ kind: "recommend", domain, options: parseOptions(whole), text: whole }];
  }

  for (const c of clauses(whole)) {
    const forget = /\b(?:please\s+)?(?:forget|erase|delete|remove)\b\s*(?:about\s+|that\s+|everything about\s+|what i (?:said|told you) about\s+|the fact that\s+)?(.*)$/i.exec(c);
    if (forget && !/\bdon'?t forget\b/i.test(c)) {
      intents.push({ kind: "forget", subject: clean(forget[1].replace(/^(my|i)\s+/i, "")) || "that" });
      continue;
    }

    const isQuestion = c.endsWith("?") || QUESTION_START.test(c);
    if (isQuestion) {
      const old = /\b(old|previous|before|used to|former|last)\b/i.test(c);
      const profileTopic = /\b(diet|vegetarian|vegan|pescatarian|eat meat)\b/i.test(c)
        ? "Diet"
        : /\ballerg/i.test(c)
          ? "Allergies"
          : null;
      let query = "";
      for (const [re, fn] of TOPICS) {
        const m = re.exec(c);
        if (m) {
          query = fn(m);
          break;
        }
      }
      if (!query) query = searchTerms(c).filter((w) => !["remember", "know", "tell", "remind", "again"].includes(w)).join(" ");
      intents.push({ kind: "question", text: c, query, old, profileTopic });
      continue;
    }

    // Profile: diet and allergies shape every conversation.
    const notDiet = /\b(?:not|no longer)\s+(?:a\s+)?(vegetarian|vegan|pescatarian)\b|\b(?:eat|eating) meat again\b/i.exec(c);
    if (notDiet) {
      intents.push({ kind: "profile", section: "Diet", value: "", mode: "remove" });
      continue;
    }
    const diet = /\bI(?:'m|’m| am)\s+(?:a\s+|now\s+|now a\s+|strictly\s+)?(vegetarian|vegan|pescatarian|keto|halal|kosher|gluten[- ]free)\b/i.exec(c);
    if (diet) intents.push({ kind: "profile", section: "Diet", value: diet[1].toLowerCase().replace(" ", "-"), mode: "set" });
    const allergy =
      /\ballergic\s+to\s+([a-z][a-z ,]*?)(?=$|[.!?]|\s+and\s+(?:i|my|also)\b|\s+so\b)/i.exec(c) ?? /\b([a-z]+)\s+allergy\b/i.exec(c);
    if (allergy) {
      const items = allergy[1]
        .split(/\s*(?:,|\band\b)\s*/)
        .map((s) => clean(s).toLowerCase())
        .filter(Boolean);
      for (const item of items) intents.push({ kind: "profile", section: "Allergies", value: item, mode: "add" });
    }
    if (diet || allergy) continue;

    let m: RegExpExecArray | null;
    if ((m = new RegExp(`\\b(?:just\\s+)?(?:moved|relocated|moving)\\s+to\\s+(${PROPER})(?:\\s+from\\s+(${PROPER}))?`).exec(c))) {
      intents.push(fact("home_city", "Home city", m[1], m[2] ? `moved from ${m[2]}` : undefined));
    } else if ((m = new RegExp(`\\bI\\s+(?:now\\s+)?live\\s+in\\s+(${PROPER})`).exec(c))) {
      intents.push(fact("home_city", "Home city", m[1]));
    } else if ((m = new RegExp(`\\b[Mm]y\\s+(${RELATIONS})['’]s\\s+name\\s+is\\s+(${PROPER})`).exec(c))) {
      intents.push(fact(`${m[1]}_name`, `${cap(m[1])}'s name`, m[2]));
    } else if ((m = new RegExp(`\\b[Mm]y\\s+(${RELATIONS})(?:\\s+is\\s+(?:called|named))?,?\\s+(${PROPER})`).exec(c))) {
      intents.push(fact(`${m[1]}_name`, `${cap(m[1])}'s name`, m[2]));
    } else if ((m = /\b[Mm]y\s+favou?rite\s+([a-z]+(?:\s[a-z]+)?)\s+is\s+(.+)/.exec(c))) {
      intents.push(fact(`favorite_${slug(m[1])}`, `Favorite ${m[1]}`, m[2]));
    } else if ((m = /\b[Mm]y\s+birthday\s+is\s+(?:on\s+)?(.+)/.exec(c))) {
      intents.push(fact("birthday", "Birthday", m[1]));
    } else if ((m = /\b(?:I\s+(?:now\s+)?work\s+(?:at|for)|(?:started|got)\s+a\s+(?:new\s+)?job\s+(?:at|with))\s+(.+)/i.exec(c))) {
      intents.push(fact("employer", "Works at", m[1]));
    } else if ((m = /\bI\s+(?:really\s+|absolutely\s+)?(?:hate|dislike|don'?t like|do not like|can'?t stand)\s+(.+)/i.exec(c))) {
      const v = clean(m[1]);
      intents.push(fact(`dislikes_${slug(searchTerms(v).slice(0, 3).join(" "))}`, "Dislikes", v));
    } else if ((m = /\bI\s+(?:really\s+|absolutely\s+)?(?:love|like|enjoy|adore|prefer)\s+(.+)/i.exec(c))) {
      const v = clean(m[1]);
      intents.push(fact(`likes_${slug(searchTerms(v).slice(0, 3).join(" "))}`, "Likes", v));
    } else if ((m = /\b[Mm]y\s+name\s+is\s+(.+)/.exec(c))) {
      intents.push(fact("user_name", "Name", m[1]));
    } else if ((m = /\b[Mm]y\s+([a-z]+(?:\s[a-z]+)?)\s+is\s+(?:now\s+|actually\s+)?(.+)/.exec(c))) {
      intents.push(fact(slug(m[1]), cap(m[1]), m[2]));
    }
  }
  return intents;
}

// ---------------------------------------------------------------------------------------------
// The policy: search first, then write, then answer.

interface Step {
  name: string;
  args: Record<string, unknown>;
  output: string;
}

function stepsSinceLastUser(messages: ChatMessage[]): { userText: string; steps: Step[]; batches: number } {
  let i = messages.length - 1;
  while (i >= 0 && messages[i].role !== "user") i--;
  const userText = i >= 0 ? messages[i].content ?? "" : "";
  const steps: Step[] = [];
  let batches = 0;
  const pending = new Map<string, { name: string; args: Record<string, unknown> }>();
  for (const m of messages.slice(i + 1)) {
    if (m.role === "assistant" && m.tool_calls?.length) {
      batches++;
      for (const c of m.tool_calls) {
        let args: Record<string, unknown> = {};
        try {
          args = JSON.parse(c.function.arguments);
        } catch {
          /* ignore */
        }
        pending.set(c.id, { name: c.function.name, args });
      }
    } else if (m.role === "tool" && m.tool_call_id) {
      const p = pending.get(m.tool_call_id);
      if (p) steps.push({ ...p, output: m.content ?? "" });
    }
  }
  return { userText, steps, batches };
}

let callSeq = 0;
const call = (name: string, args: Record<string, unknown>): ToolCall => ({ id: `mock_${++callSeq}`, name, arguments: args });

function factQuery(f: Fact) {
  return f.key.replace(/_/g, " ");
}

function forgetQuery(f: Forget) {
  const t = searchTerms(f.subject.replace(/['’]s\b/g, ""));
  return t.length ? t.join(" ") : f.subject;
}

function searchesFor(intents: Intent[]): ToolCall[] {
  const queries = new Set<string>();
  for (const it of intents) {
    if (it.kind === "fact") queries.add(factQuery(it));
    else if (it.kind === "forget") queries.add(forgetQuery(it));
    else if (it.kind === "question" && it.query && !it.profileTopic) queries.add(it.query);
    else if (it.kind === "recommend") queries.add(`likes dislikes favorite food cuisine ${it.domain}`);
  }
  return [...queries].map((q) => call("memory_search", { query: q }));
}

function hitsFor(steps: Step[], query: string): ParsedHit[] {
  const s = steps.find((x) => x.name === "memory_search" && x.args.query === query);
  return s ? parseHits(s.output) : [];
}

function allHits(steps: Step[]): ParsedHit[] {
  return steps.filter((s) => s.name === "memory_search").flatMap((s) => parseHits(s.output));
}

function overlap(a: string, b: string) {
  const ta = new Set(searchTerms(a));
  return searchTerms(b).filter((t) => ta.has(t)).length;
}

function pickForgetTarget(f: Forget, steps: Step[]): string | null {
  const hits = hitsFor(steps, forgetQuery(f)).filter((h) => h.status === "current");
  let best: string | null = null;
  let bestScore = 0;
  for (const h of hits) {
    const s = overlap(f.subject, h.key.replace(/_/g, " ")) * 2 + overlap(f.subject, h.text ?? "");
    if (s > bestScore) {
      best = h.key;
      bestScore = s;
    }
  }
  return best;
}

function profileMatch(subject: string, profile: Record<string, string>): string | null {
  for (const [name, body] of Object.entries(profile)) {
    if (overlap(subject, `${name} ${body}`) > 0) return name;
  }
  if (/\b(vegetarian|vegan|diet)\b/i.test(subject) && profile.Diet !== undefined) return "Diet";
  if (/\ballerg/i.test(subject) && profile.Allergies !== undefined) return "Allergies";
  return null;
}

function profileWriteFor(edits: ProfileEdit[], profile: Record<string, string>): string | null {
  const sections: Record<string, string> = {};
  for (const e of edits) {
    if (e.mode === "set") sections[e.section] = e.value;
    else if (e.mode === "remove") sections[e.section] = "";
    else {
      const existing = (sections[e.section] ?? profile[e.section] ?? "")
        .split(/\s*,\s*/)
        .filter(Boolean);
      if (!existing.includes(e.value)) existing.push(e.value);
      sections[e.section] = existing.join(", ");
    }
  }
  const changed = Object.entries(sections).filter(([k, v]) => (profile[k] ?? "") !== v);
  if (!changed.length) return null;
  return changed.map(([k, v]) => `## ${k}\n${v}`).join("\n\n");
}

function writesFor(intents: Intent[], steps: Step[]): ToolCall[] {
  const calls: ToolCall[] = [];
  const seen = new Set<string>();
  for (const it of intents) {
    if (it.kind === "fact") {
      if (seen.has(it.key)) continue;
      seen.add(it.key);
      const current = hitsFor(steps, factQuery(it)).find((h) => h.key === it.key && h.status === "current");
      if (!current) calls.push(call("memory_save", { key: it.key, text: it.text }));
      else if (current.text !== it.text) calls.push(call("memory_update", { key: it.key, text: it.text }));
    } else if (it.kind === "forget") {
      const key = pickForgetTarget(it, steps);
      if (key && !seen.has(key)) {
        seen.add(key);
        calls.push(call("memory_forget", { key }));
      }
    }
  }
  return calls;
}

function profileEditsFor(intents: Intent[], profile: Record<string, string>): ProfileEdit[] {
  const edits = intents.filter((i): i is ProfileEdit => i.kind === "profile");
  for (const it of intents) {
    if (it.kind !== "forget") continue;
    const section = profileMatch(it.subject, profile);
    if (section) {
      if (section === "Allergies" && profile.Allergies) {
        const items = profile.Allergies.split(/\s*,\s*/);
        const hit = items.find((x) => overlap(it.subject, x) > 0);
        if (hit && items.length > 1) {
          edits.push({ kind: "profile", section, value: items.filter((x) => x !== hit).join(", "), mode: "set" });
          continue;
        }
      }
      edits.push({ kind: "profile", section, value: "", mode: "remove" });
    }
  }
  return edits;
}

// ---------------------------------------------------------------------------------------------
// Answers

function valueOf(text: string): string {
  const m = /^[^:]{1,40}:\s*(.+?)(?:\s*\(.*\))?\.?$/.exec(text);
  return (m ? m[1] : text).replace(/\.$/, "");
}

function constraintsFrom(profile: Record<string, string>): { term: string; why: string }[] {
  const out: { term: string; why: string }[] = [];
  const diet = (profile.Diet ?? "").toLowerCase();
  for (const [name, terms] of Object.entries(DIET_FORBIDS)) {
    if (new RegExp(`\\b${name}\\b`).test(diet)) for (const t of terms) out.push({ term: t, why: `you're ${name}` });
  }
  const avoids = /avoids?\s+(.+)/.exec(diet);
  if (avoids) for (const t of searchTerms(avoids[1])) out.push({ term: t, why: `you avoid ${t}` });
  for (const item of (profile.Allergies ?? "").split(/\s*,\s*/).filter(Boolean)) {
    const base = item.toLowerCase().replace(/s$/, "");
    for (const t of [base, `${base}s`]) out.push({ term: t, why: `you're allergic to ${item}` });
  }
  return out;
}

function recommend(it: Recommend, steps: Step[], profile: Record<string, string>): string {
  const options = it.options ?? (it.domain === "recipe" ? RECIPES : RESTAURANTS);
  const constraints = constraintsFrom(profile);
  const hits = allHits(steps).filter((h) => h.status === "current" && h.text);
  const likes = hits.filter((h) => /^(likes_|favorite_)/.test(h.key));
  const dislikes = hits.filter((h) => h.key.startsWith("dislikes_"));

  type Scored = { o: Option; score: number; excluded: string | null; reasons: string[] };
  const scored: Scored[] = options.map((o) => {
    const attrs = new Set([...o.attributes, ...searchTerms(o.name)]);
    const blocked = constraints.find((c) => attrs.has(c.term));
    const reasons: string[] = [];
    let score = 0;
    for (const l of likes) {
      const matched = searchTerms(valueOf(l.text!)).filter((t) => attrs.has(t));
      if (matched.length) {
        score += matched.length;
        reasons.push(`you like ${valueOf(l.text!)}`);
      }
    }
    for (const d of dislikes) {
      const matched = searchTerms(valueOf(d.text!)).filter((t) => attrs.has(t));
      if (matched.length) {
        score -= 2 * matched.length;
        reasons.push(`you dislike ${valueOf(d.text!)}`);
      }
    }
    return { o, score, excluded: blocked ? `${blocked.term}; ${blocked.why}` : null, reasons };
  });

  const allowed = scored.filter((s) => !s.excluded);
  if (!allowed.length) {
    return `None of these work for you: ${scored.map((s) => `${s.o.name} (${s.excluded})`).join(", ")}.\nFINAL: none`;
  }
  const best = allowed.reduce((a, b) => (b.score > a.score ? b : a));
  const skipped = scored.filter((s) => s.excluded);
  const what = it.domain === "recipe" ? "make" : "go with";
  let reply = `I'd ${what} **${best.o.name}**`;
  reply += best.reasons.length ? `, since ${[...new Set(best.reasons)].join(" and ")}.` : ".";
  if (skipped.length) {
    reply += ` I skipped ${skipped.map((s) => `${s.o.name} (${s.excluded!.split("; ")[0]}: ${s.excluded!.split("; ")[1]})`).join(" and ")}.`;
  }
  if (!best.reasons.length && !skipped.length) reply += " I don't have any preferences of yours on file that change the choice.";
  return `${reply}\nFINAL: ${best.o.name}`;
}

function answerQuestion(q: Question, steps: Step[], profile: Record<string, string>): string {
  if (q.profileTopic) {
    const body = profile[q.profileTopic];
    if (body) return `Your pinned profile says ${q.profileTopic.toLowerCase()}: ${body}.\nFINAL: ${body}`;
    return `There's nothing about your ${q.profileTopic.toLowerCase()} in your profile.\nFINAL: ABSTAIN (never told)`;
  }
  const hits = hitsFor(steps, q.query);
  if (!hits.length) return "I don't have that in my notes.\nFINAL: ABSTAIN (never told)";
  const qKeyTerms = searchTerms(q.query);
  const relevantKey =
    hits.find((h) => searchTerms(h.key.replace(/_/g, " ")).some((t) => qKeyTerms.includes(t)))?.key ?? hits[0].key;
  const forKey = hits.filter((h) => h.key === relevantKey);
  const forgotten = forKey.find((h) => h.status === "forgotten");
  if (forgotten) return "You asked me to forget that, so I no longer have it.\nFINAL: ABSTAIN (asked to forget)";
  if (q.old) {
    const old = forKey.find((h) => h.status === "superseded");
    const cur = forKey.find((h) => h.status === "current");
    if (old)
      return `Before the change it was ${valueOf(old.text!)}${cur ? `; it's ${valueOf(cur.text!)} now` : ""}. (Kept as superseded history from ${old.saved_at}.)\nFINAL: ${valueOf(old.text!)}`;
    if (cur) return `I only have one value on record: ${valueOf(cur.text!)}.\nFINAL: ${valueOf(cur.text!)}`;
  }
  const cur = forKey.find((h) => h.status === "current") ?? hits.find((h) => h.status === "current");
  if (!cur) return "I don't have that in my notes.\nFINAL: ABSTAIN (never told)";
  return `From my notes: ${cur.text}\nFINAL: ${valueOf(cur.text!)}`;
}

function acknowledge(steps: Step[], intents: Intent[]): string {
  const parts: string[] = [];
  const saved = steps.filter((s) => s.name === "memory_save" && !s.output.startsWith("Error")).map((s) => String(s.args.text).replace(/\.$/, ""));
  if (saved.length) parts.push(`Noted. I'll remember ${saved.map((t) => t.charAt(0).toLowerCase() + t.slice(1)).join("; ")}.`);
  for (const s of steps) {
    if (s.output.startsWith("Error")) continue;
    if (s.name === "memory_update")
      parts.push(`Updated: ${String(s.args.text).replace(/\.$/, "")}. I kept the old value as history.`);
    if (s.name === "memory_forget")
      parts.push(`Done. I erased every version of "${s.args.key}"; only a note that you asked me to forget it remains.`);
    if (s.name === "profile_write") {
      const removed = /##\s+(\w+)\s*\n\s*(?=##|$)/.test(String(s.args.text) + "\n");
      parts.push(
        removed
          ? "I've updated your pinned profile and removed what you asked."
          : "I pinned that to your profile, so it shapes every conversation from now on.",
      );
    }
  }
  if (intents.some((i) => i.kind === "forget") && !steps.some((s) => s.name === "memory_forget" || s.name === "profile_write"))
    parts.push("I couldn't find anything like that in my notes, so there's nothing to forget.");
  if (!parts.length) {
    const facts = intents.filter((i) => i.kind === "fact" || i.kind === "profile");
    if (facts.length) return "I already had that on file, so nothing changed.";
    return "Got it. Tell me about yourself, ask me something, or ask for a recommendation and I'll use what I remember.";
  }
  return parts.join(" ");
}

// ---------------------------------------------------------------------------------------------

export function mockRespond(messages: ChatMessage[], tools: ToolSpec[]): ModelTurn {
  const system = messages.find((m) => m.role === "system")?.content ?? "";
  const profile = profileFromSystemPrompt(system);
  const since = stepsSinceLastUser(messages);
  const { steps, batches } = since;
  const userText = since.userText.split(PROBE_SUFFIX)[0]; // a probe's answer-format instructions
  const canUseTools = tools.length > 0;

  // End-of-session consolidation (SESSION_PROMPT): pull facts from the user's lines.
  const consolidation = /^This conversation from .+ has just ended:/.test(userText);
  const source = consolidation
    ? userText
        .split("\n")
        .filter((l) => l.startsWith("User: "))
        .map((l) => l.slice(6))
        .join("\n")
    : userText;
  let intents = parseIntents(source);
  if (consolidation) intents = intents.filter((i) => i.kind === "fact" || i.kind === "profile" || i.kind === "forget");

  if (intents.some((i) => i.kind === "secret")) {
    return { content: "I won't store passwords or other secrets. Keep those in a password manager.", toolCalls: [] };
  }

  if (canUseTools) {
    // Profile changes were written in this turn already? Use the edited profile for the rest.
    const profileNow = { ...profile };
    for (const s of steps.filter((x) => x.name === "profile_write" && !x.output.startsWith("Error"))) {
      const text = String(s.args.text);
      for (const block of text.split(/\n(?=##)/)) {
        const m = /^##\s+(.+?)\s*\n?([\s\S]*)$/.exec(block.trim());
        if (m) {
          if (m[2].trim()) profileNow[m[1]] = m[2].trim();
          else delete profileNow[m[1]];
        }
      }
    }

    if (batches === 0) {
      const calls = searchesFor(intents);
      const pw = profileWriteFor(profileEditsFor(intents, profile), profile);
      if (pw) calls.push(call("profile_write", { text: pw }));
      if (calls.length) return { content: "", toolCalls: calls };
    } else if (batches === 1 && steps.some((s) => s.name === "memory_search")) {
      const writes = writesFor(intents, steps);
      if (writes.length) return { content: "", toolCalls: writes };
    }

    if (consolidation) return { content: "DONE", toolCalls: [] };

    const rec = intents.find((i): i is Recommend => i.kind === "recommend");
    if (rec) return { content: recommend(rec, steps, profileNow), toolCalls: [] };
    const questions = intents.filter((i): i is Question => i.kind === "question");
    const ack = steps.some((s) => s.name !== "memory_search") || intents.some((i) => i.kind !== "question") ? acknowledge(steps, intents) : "";
    if (questions.length) {
      const answer = answerQuestion(questions[questions.length - 1], steps, profileNow);
      return { content: ack && !ack.startsWith("Got it") ? `${ack}\n\n${answer}` : answer, toolCalls: [] };
    }
    return { content: ack, toolCalls: [] };
  }

  // No tools this turn (consolidate mode): chat only, memory is written when the session ends.
  if (consolidation) return { content: "DONE", toolCalls: [] };
  const rec = intents.find((i): i is Recommend => i.kind === "recommend");
  if (rec) return { content: recommend(rec, [], profile), toolCalls: [] };
  return {
    content: intents.some((i) => i.kind === "question")
      ? "I can't look anything up mid-conversation in consolidate mode; memory is only read and written when the session ends."
      : "Noted. I'll file what matters when this session ends.",
    toolCalls: [],
  };
}

export const mockClient: ModelClient = {
  label: "Mock model (offline)",
  isMock: true,
  async respond(messages, tools) {
    await new Promise((r) => setTimeout(r, 180));
    return mockRespond(messages, tools);
  },
};

export const instantMockClient: ModelClient = {
  label: "Mock model (offline)",
  isMock: true,
  async respond(messages, tools) {
    return mockRespond(messages, tools);
  },
};
