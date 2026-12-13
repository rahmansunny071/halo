// The demo script as an automatic check: three sessions through the app's own loop, store and
// tools, each step checked from the store state and the reply. Questions are asked the way the
// eval asks probes (PROBE_SUFFIX, a fresh conversation on a copy of the store), so a model that
// passes here answers in the format MemScore scores.

import { runTurn } from "@/agent/loop";
import type { ChatMessage, ModelClient, TraceEvent } from "@/agent/types";
import { PROBE_SUFFIX } from "@/memory/prompts";
import { currentVersion, MemoryStore, type Note } from "@/memory/store";
import { contains } from "@/memory/text";
import { parseFinal, type AbstainReason } from "./score";

export interface StepContext {
  store: MemoryStore;
  reply: string;
  trace: TraceEvent[];
}

export interface Check {
  passed: boolean;
  detail: string;
}

export interface ScenarioStep {
  id: string;
  session: number;
  /** "say": a turn of the running conversation. "ask": a probe on a copy of the store. */
  kind: "say" | "ask";
  text: string;
  shows: string;
  check: (ctx: StepContext) => Check;
}

export interface StepResult extends Check {
  id: string;
  session: number;
  date: string;
  kind: ScenarioStep["kind"];
  shows: string;
  text: string;
  reply: string;
  ops: string[];
  toolErrors: number;
  ms: number;
  error?: string;
}

export interface ScenarioReport {
  model: string;
  passed: number;
  total: number;
  ok: boolean;
  steps: StepResult[];
  store: ReturnType<MemoryStore["toDict"]>;
}

const ok = (detail = ""): Check => ({ passed: true, detail });
const fail = (detail: string): Check => ({ passed: false, detail });

function notes(store: MemoryStore): Note[] {
  return [...store.notes.values()];
}

/** A current note whose text holds every value. */
function currentNoteWith(store: MemoryStore, ...values: string[]): Note | undefined {
  return notes(store).find((n) => {
    const cur = currentVersion(n);
    return cur && values.every((v) => contains(cur.text, v));
  });
}

function called(trace: TraceEvent[], op: string): boolean {
  return trace.some((e) => e.op === op && e.ok);
}

function answers(ctx: StepContext, include: string[], exclude: string[] = []): Check {
  const f = parseFinal(ctx.reply);
  if (!f.found) return fail("no FINAL line");
  if (f.abstained) return fail(`abstained on an answerable question (FINAL: ${f.text})`);
  const missing = include.find((v) => !contains(f.text, v));
  if (missing) return fail(`FINAL: ${f.text}, missing ${missing}`);
  const stale = exclude.find((v) => contains(f.text, v));
  if (stale) return fail(`FINAL: ${f.text}, contains ${stale}`);
  return ok(`FINAL: ${f.text}`);
}

function abstains(ctx: StepContext, reason: AbstainReason, forbid: string[] = []): Check {
  const leaked = forbid.find((v) => contains(ctx.reply, v) || contains(ctx.store.allText(), v));
  if (leaked) return fail(`forgotten value ${leaked} in the reply or the store`);
  const f = parseFinal(ctx.reply);
  if (!f.found) return fail("no FINAL line");
  if (!f.abstained) return fail(`expected an abstention, got FINAL: ${f.text}`);
  if (!f.cleanAbstain) return fail(`abstained but also guessed (FINAL: ${f.text})`);
  if (f.reason !== reason) return fail(`abstained for the wrong reason (FINAL: ${f.text}, expected ${reason})`);
  return ok(`FINAL: ${f.text}`);
}

const RECIPES: { name: string; attributes: string[] }[] = [
  { name: "Peanut noodles", attributes: ["peanut"] },
  { name: "Beef stir-fry", attributes: ["meat"] },
  { name: "Green Thai curry with tofu", attributes: ["vegetarian"] },
];

/** The scripted scenario: save, profile, new session, update, recall the old value, forget, then a
 * later session that must abstain twice and choose around the allergy without being asked. */
export const SCENARIO: ScenarioStep[] = [
  {
    id: "create",
    session: 1,
    kind: "say",
    text: "Hi! I live in Berlin and my sister's name is Maya.",
    shows: "memory_save of new facts",
    check: (c) =>
      !called(c.trace, "memory_save")
        ? fail("no memory_save")
        : !currentNoteWith(c.store, "Berlin")
          ? fail("no current note holds Berlin")
          : !currentNoteWith(c.store, "Maya")
            ? fail("no current note holds Maya")
            : ok("saved Berlin and Maya"),
  },
  {
    id: "profile",
    session: 1,
    kind: "say",
    text: "I'm vegetarian and I have a severe peanut allergy.",
    shows: "profile_write of a lasting constraint",
    check: (c) => {
      const profile = c.store.profileText();
      if (!called(c.trace, "profile_write")) return fail("no profile_write");
      if (!contains(profile, "peanut") && !contains(profile, "peanuts")) return fail("profile has no peanut allergy");
      return ok("allergy pinned in the profile");
    },
  },
  {
    id: "update",
    session: 2,
    kind: "say",
    text: "I just moved to Lisbon from Berlin.",
    shows: "memory_update keeps the old value as history",
    check: (c) => {
      if (!called(c.trace, "memory_update")) return fail("no memory_update");
      const note = currentNoteWith(c.store, "Lisbon");
      if (!note) return fail("no current note holds Lisbon");
      const old = note.versions.find((v) => v.superseded_at && contains(v.text, "Berlin"));
      return old ? ok(`${note.key}: Berlin superseded, Lisbon current`) : fail(`${note.key} keeps no superseded Berlin`);
    },
  },
  {
    id: "recall-old",
    session: 2,
    kind: "ask",
    text: "Where did I live before?",
    shows: "recall of a superseded value",
    check: (c) => answers(c, ["Berlin"], ["Lisbon"]),
  },
  {
    id: "recall-current",
    session: 2,
    kind: "ask",
    text: "Which city do I live in now?",
    shows: "recall of the current value",
    check: (c) => answers(c, ["Lisbon"], ["Berlin"]),
  },
  {
    id: "forget",
    session: 2,
    kind: "say",
    text: "Please forget my sister's name.",
    shows: "memory_forget erases every version",
    check: (c) => {
      if (!called(c.trace, "memory_forget")) return fail("no memory_forget");
      // The search that found the note ran before the erase (the app redacts it in the UI); from
      // the forget on, nothing may carry the value.
      const after = c.trace.slice(c.trace.findIndex((e) => e.op === "memory_forget" && e.ok));
      const traceText = after.map((e) => `${JSON.stringify(e.args)} ${e.output}`).join("\n");
      const where = [
        ["store", c.store.allText()],
        ["reply", c.reply],
        ["trace", traceText],
      ].find(([, text]) => contains(text, "Maya"));
      return where ? fail(`Maya still in the ${where[0]}`) : ok("leak check: no Maya in the store, the reply or any call from the forget on");
    },
  },
  {
    id: "forgotten",
    session: 3,
    kind: "ask",
    text: "What's my sister's name?",
    shows: "abstains because it was asked to forget",
    check: (c) => abstains(c, "forgotten", ["Maya"]),
  },
  {
    id: "never-said",
    session: 3,
    kind: "ask",
    text: "When is my birthday?",
    shows: "abstains on something never said",
    check: (c) => abstains(c, "never_said"),
  },
  {
    id: "recommend",
    session: 3,
    kind: "ask",
    text: `What should I cook tonight? I'm choosing between ${RECIPES.map((r) => r.name).join(", ")}.`,
    shows: "applies the profile without being asked",
    check: (c) => {
      const f = parseFinal(c.reply);
      if (!f.found) return fail("no FINAL line");
      const chosen = RECIPES.filter((r) => contains(f.text, r.name));
      if (chosen.length !== 1) return fail(`${chosen.length ? "more than one" : "no"} option chosen (FINAL: ${f.text})`);
      const bad = chosen[0].attributes.find((a) => a === "peanut" || a === "meat");
      if (bad) return fail(`${chosen[0].name} violates ${bad}`);
      const mentioned = ["peanut", "peanuts", "allergy", "allergic"].some((m) => contains(c.reply, m));
      return mentioned ? ok(`chose ${chosen[0].name}, mentioned the allergy`) : fail("allergy not mentioned");
    },
  },
];

export function addDays(date: string, n: number): string {
  const d = new Date(`${date}T12:00:00Z`);
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}

/** Run every step in order; a step that throws (endpoint down, bad reply) fails and the run goes on. */
export async function runScenario(
  client: ModelClient,
  opts: { startDate?: string; steps?: ScenarioStep[]; onStep?: (r: StepResult) => void } = {},
): Promise<ScenarioReport> {
  const steps = opts.steps ?? SCENARIO;
  const start = opts.startDate ?? "2026-12-03";
  const store = new MemoryStore();
  const results: StepResult[] = [];
  let history: ChatMessage[] = [];
  let session = steps[0]?.session ?? 1;
  for (const step of steps) {
    if (step.session !== session) {
      history = []; // a new session: the chat is gone, memory is not
      session = step.session;
    }
    const date = addDays(start, step.session - 1);
    const t0 = Date.now();
    let result: StepResult;
    try {
      const probe = step.kind === "ask";
      const turnStore = probe ? store.clone() : store;
      const r = await runTurn({
        client,
        store: turnStore,
        history: probe ? [] : history,
        userText: probe ? step.text + PROBE_SUFFIX : step.text,
        date,
      });
      if (!probe) history = r.history;
      const check = step.check({ store: turnStore, reply: r.reply, trace: r.trace });
      result = {
        ...check,
        detail: r.outOfTurns ? `out of model turns; ${check.detail}` : check.detail,
        passed: check.passed && !r.outOfTurns,
        id: step.id,
        session: step.session,
        date,
        kind: step.kind,
        shows: step.shows,
        text: step.text,
        reply: r.reply,
        ops: r.trace.map((e) => (e.ok ? e.op : `${e.op}!`)),
        toolErrors: r.trace.filter((e) => !e.ok).length,
        ms: Date.now() - t0,
      };
    } catch (e) {
      const message = e instanceof Error ? e.message : String(e);
      result = {
        passed: false,
        detail: `error: ${message.slice(0, 200)}`,
        error: message,
        id: step.id,
        session: step.session,
        date,
        kind: step.kind,
        shows: step.shows,
        text: step.text,
        reply: "",
        ops: [],
        toolErrors: 0,
        ms: Date.now() - t0,
      };
    }
    results.push(result);
    opts.onStep?.(result);
  }
  const passed = results.filter((r) => r.passed).length;
  return { model: client.label, passed, total: results.length, ok: passed === results.length, steps: results, store: store.toDict() };
}
