import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { MemoryStore, type StoreDict } from "@/memory/store";
import { consolidate, runTurn, uid } from "@/agent/loop";
import { mockClient } from "@/agent/mock";
import { openAIClient, type EndpointSettings } from "@/agent/openai";
import type { AblationResult } from "@/agent/explain";
import type { ChatMessage, ModelClient, TraceEvent } from "@/agent/types";

export interface Settings {
  backend: "mock" | "endpoint";
  endpoint: EndpointSettings;
  writeMode: "live" | "consolidate";
  allowLiveAblation: boolean;
}

export interface Session {
  id: string;
  index: number;
  date: string;
  consolidated?: boolean;
}

export interface UiMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  sessionId: string;
  at: string;
  model?: string;
  trace?: TraceEvent[];
  pending?: boolean;
  error?: string;
  // Replay context for "Explain decision".
  userText?: string;
  date?: string;
  storeBefore?: StoreDict;
  historyBefore?: ChatMessage[];
  usedTools?: boolean;
  ablation?: AblationResult[];
  /** Part of this message was erased because the user asked to forget it. */
  redacted?: boolean;
}

export interface VersionSource {
  saved_at: string;
  version: number;
  messageId: string;
  sessionIndex: number;
  quote: string;
  at: string;
}

export interface ForgetCheck {
  key: string;
  at: string;
  date: string;
  valuesChecked: number;
  leaks: number;
  scannedChars: number;
}

interface State {
  store: StoreDict;
  sessions: Session[];
  messages: UiMessage[];
  history: ChatMessage[];
  sources: Record<string, VersionSource[]>;
  forgetChecks: Record<string, ForgetCheck>;
  date: string;
  demoStep: number;
}

const STORAGE_KEY = "memdemo:v1";
const SETTINGS_KEY = "memdemo:settings";

const todayIso = () => {
  const d = new Date();
  return new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
};

export function addDays(date: string, n: number) {
  const d = new Date(`${date}T12:00:00Z`);
  d.setUTCDate(d.getUTCDate() + n);
  return d.toISOString().slice(0, 10);
}

function freshState(): State {
  const date = todayIso();
  const session: Session = { id: uid("s"), index: 1, date };
  return {
    store: { notes: [], profile: {} },
    sessions: [session],
    messages: [],
    history: [],
    sources: {},
    forgetChecks: {},
    date,
    demoStep: 0,
  };
}

function load<T>(key: string, fallback: () => T): T {
  try {
    const raw = localStorage.getItem(key);
    if (raw) return { ...fallback(), ...JSON.parse(raw) };
  } catch {
    /* private mode or corrupt: start fresh */
  }
  return fallback();
}

const env = import.meta.env;
export const defaultSettings = (): Settings => ({
  backend: env.VITE_LLM_BASE_URL ? "endpoint" : "mock",
  endpoint: {
    baseUrl: env.VITE_LLM_BASE_URL ?? "http://localhost:11434/v1",
    apiKey: env.VITE_LLM_API_KEY ?? "",
    model: env.VITE_LLM_MODEL ?? "qwen3:4b-instruct",
    temperature: 0,
  },
  writeMode: "live",
  allowLiveAblation: false,
});

const ERASED = "[erased]";

function forgetValues(e: TraceEvent): string[] {
  return (e.before?.versions ?? []).flatMap((v) => {
    const parts = [v.text];
    const m = /^[^:]{1,40}:\s*(.+?)(?:\s*\(.*\))?\.?$/.exec(v.text);
    if (m) parts.push(m[1]);
    return parts;
  });
}

/** Remove every trace of forgotten values from the app's own records (snapshots, traces,
 * model transcript), so "forget" is real in the demo too. Returns the scrubbed state. */
function scrub(state: State, key: string, values: string[]): State {
  const vals = values.filter((v) => v && v.length > 1);
  const redact = (s: string | null | undefined) => {
    if (!s) return s ?? null;
    let out = s;
    for (const v of vals) out = out.split(v).join(ERASED);
    return out;
  };
  const scrubEvent = (e: TraceEvent): TraceEvent => {
    if (e.key === key || (e.hits ?? []).some((h) => h.key === key)) {
      return {
        ...e,
        args: Object.fromEntries(Object.entries(e.args).map(([k, v]) => [k, typeof v === "string" && e.key === key && k === "text" ? ERASED : v])),
        output: redact(e.output) ?? "",
        before: e.key === key && e.before ? { ...e.before, versions: e.before.versions.map((v) => ({ ...v, text: ERASED })) } : e.before,
        after: e.key === key && e.after ? { ...e.after, versions: e.after.versions.map((v) => ({ ...v, text: ERASED })) } : e.after,
        hits: e.hits?.map((h) => (h.key === key && h.text ? { ...h, text: ERASED } : h)),
        redacted: true,
      };
    }
    return e;
  };
  const scrubStore = (s?: StoreDict): StoreDict | undefined =>
    s && {
      ...s,
      notes: s.notes.map((n) => (n.key === key ? { ...n, versions: [], forgotten_at: n.forgotten_at ?? "erased" } : n)),
    };
  // Model-facing copies (transcripts kept for replay) and the visible chat are scrubbed too,
  // including the user's own words, so nothing in the app still holds the value.
  const scrubHistory = (h?: ChatMessage[]) =>
    h?.map((m) => ({
      ...m,
      content: redact(m.content),
      tool_calls: m.tool_calls?.map((c) => ({ ...c, function: { ...c.function, arguments: redact(c.function.arguments) ?? "" } })),
    }));
  const sources: Record<string, VersionSource[]> = {};
  for (const [k, list] of Object.entries(state.sources)) {
    if (k !== key) sources[k] = list.map((src) => ({ ...src, quote: redact(src.quote) ?? "" }));
  }
  return {
    ...state,
    sources,
    history: scrubHistory(state.history) ?? [],
    messages: state.messages.map((m) => ({
      ...m,
      trace: m.trace?.map(scrubEvent),
      storeBefore: scrubStore(m.storeBefore),
      historyBefore: scrubHistory(m.historyBefore),
      ablation: m.ablation?.map((a) => ({ ...a, reply: redact(a.reply) ?? "", trace: a.trace.map(scrubEvent) })),
      content: redact(m.content) ?? "",
      redacted: m.redacted || (m.role === "user" && redact(m.content) !== m.content),
      userText: m.userText === undefined ? undefined : redact(m.userText) ?? "",
    })),
  };
}

export function useMemoryDemo() {
  const [state, setState] = useState<State>(() => load(STORAGE_KEY, freshState));
  const [settings, setSettingsState] = useState<Settings>(() => {
    const s = load(SETTINGS_KEY, defaultSettings);
    return { ...defaultSettings(), ...s, endpoint: { ...defaultSettings().endpoint, ...s.endpoint } };
  });
  const [busy, setBusy] = useState(false);
  const [flash, setFlash] = useState<{ id: string; op: string; nonce: number } | null>(null);
  const stateRef = useRef(state);
  stateRef.current = state;
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch {
      /* quota or private mode */
    }
  }, [state]);

  const setSettings = useCallback((s: Settings) => {
    setSettingsState(s);
    try {
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(s));
    } catch {
      /* ignore */
    }
  }, []);

  const client: ModelClient = useMemo(
    () => (settings.backend === "mock" ? mockClient : openAIClient(settings.endpoint)),
    [settings.backend, settings.endpoint],
  );

  const session = state.sessions[state.sessions.length - 1];

  const applyEvent = useCallback((store: MemoryStore, e: TraceEvent, assistantId: string, userMsgId: string, userText: string) => {
    setState((prev) => {
      let next: State = { ...prev, store: store.toDict() };
      next.messages = prev.messages.map((m) => (m.id === assistantId ? { ...m, trace: [...(m.trace ?? []), e] } : m));
      if (e.ok && e.key && (e.op === "memory_save" || e.op === "memory_update")) {
        const versions = e.after?.versions ?? [];
        const v = versions[versions.length - 1];
        if (v) {
          const list = [...(prev.sources[e.key] ?? [])];
          list.push({
            saved_at: v.saved_at,
            version: versions.length,
            messageId: userMsgId,
            sessionIndex: prev.sessions[prev.sessions.length - 1].index,
            quote: userText.length > 160 ? `${userText.slice(0, 157)}…` : userText,
            at: e.at,
          });
          next.sources = { ...prev.sources, [e.key]: list };
        }
      }
      if (e.ok && e.op === "memory_forget" && e.key) {
        const values = forgetValues(e);
        next = scrub(next, e.key, values);
        // Everything this app keeps: the store, every chat message, snapshot, trace and transcript.
        const haystack = [store.allText(), JSON.stringify({ ...next, store: undefined })].join("\n");
        const leaks = values.reduce((n, v) => n + (v.length > 1 ? haystack.split(v).length - 1 : 0), 0);
        next.forgetChecks = {
          ...prev.forgetChecks,
          [e.key]: { key: e.key, at: e.at, date: prev.date, valuesChecked: values.length, leaks, scannedChars: haystack.length },
        };
      }
      return next;
    });
    if (e.ok && e.op !== "memory_search") {
      const id = e.op === "profile_write" ? "profile" : `note:${e.key}`;
      setFlash({ id, op: e.op, nonce: Date.now() });
    } else if (e.op === "memory_search") {
      setFlash({ id: "search", op: e.op, nonce: Date.now() });
    }
  }, []);

  const send = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed || busy) return;
      const prev = stateRef.current;
      const sess = prev.sessions[prev.sessions.length - 1];
      const userMsg: UiMessage = { id: uid("m"), role: "user", content: trimmed, sessionId: sess.id, at: new Date().toISOString() };
      const assistantId = uid("m");
      const useTools = settings.writeMode === "live";
      const storeBefore = prev.store;
      const historyBefore = prev.history;
      const assistant: UiMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        sessionId: sess.id,
        at: new Date().toISOString(),
        model: client.label,
        trace: [],
        pending: true,
        userText: trimmed,
        date: prev.date,
        storeBefore,
        historyBefore,
        usedTools: useTools,
      };
      setState((s) => ({ ...s, messages: [...s.messages, userMsg, assistant] }));
      setBusy(true);
      const store = MemoryStore.fromDict(storeBefore);
      const controller = new AbortController();
      abortRef.current = controller;
      try {
        const result = await runTurn({
          client,
          store,
          history: historyBefore,
          userText: trimmed,
          date: prev.date,
          tools: useTools,
          signal: controller.signal,
          onEvent: (e) => applyEvent(store, e, assistantId, userMsg.id, trimmed),
        });
        setState((s) => {
          let next: State = {
            ...s,
            store: store.toDict(),
            history: result.history,
            messages: s.messages.map((m) =>
              m.id === assistantId
                ? {
                    ...m,
                    pending: false,
                    content: result.reply || (result.outOfTurns ? "(The model ran out of turns while still calling tools.)" : ""),
                  }
                : m,
            ),
          };
          for (const e of result.trace) if (e.ok && e.op === "memory_forget" && e.key) next = scrub(next, e.key, forgetValues(e));
          return next;
        });
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setState((s) => ({
          ...s,
          store: store.toDict(),
          messages: s.messages.map((m) => (m.id === assistantId ? { ...m, pending: false, error: msg } : m)),
        }));
      } finally {
        setBusy(false);
        abortRef.current = null;
      }
    },
    [busy, client, settings.writeMode, applyEvent],
  );

  const stop = useCallback(() => abortRef.current?.abort(), []);

  /** consolidate mode: run SESSION_PROMPT over the transcript, then start a new session. */
  const endSession = useCallback(
    async (advanceDay: boolean) => {
      const prev = stateRef.current;
      const sess = prev.sessions[prev.sessions.length - 1];
      if (settings.writeMode === "consolidate" && prev.history.length && !sess.consolidated) {
        setBusy(true);
        const store = MemoryStore.fromDict(prev.store);
        const noteId = uid("m");
        setState((s) => ({
          ...s,
          messages: [
            ...s.messages,
            { id: noteId, role: "system", content: "Consolidating this session into memory…", sessionId: sess.id, at: new Date().toISOString(), trace: [], pending: true },
          ],
        }));
        const transcript = prev.messages.filter((m) => m.sessionId === sess.id && m.role === "user").map((m) => m.content).join(" ");
        try {
          await consolidate(client, store, prev.history, prev.date, (e) => applyEvent(store, e, noteId, noteId, transcript));
          setState((s) => ({
            ...s,
            store: store.toDict(),
            messages: s.messages.map((m) => (m.id === noteId ? { ...m, pending: false, content: "Session consolidated into memory." } : m)),
          }));
        } catch (err) {
          setState((s) => ({
            ...s,
            messages: s.messages.map((m) => (m.id === noteId ? { ...m, pending: false, error: err instanceof Error ? err.message : String(err) } : m)),
          }));
        } finally {
          setBusy(false);
        }
      }
      setState((s) => {
        const date = advanceDay ? addDays(s.date, 1) : s.date;
        const last = s.sessions[s.sessions.length - 1];
        return {
          ...s,
          date,
          history: [],
          sessions: [...s.sessions.slice(0, -1), { ...last, consolidated: true }, { id: uid("s"), index: last.index + 1, date }],
        };
      });
    },
    [client, settings.writeMode, applyEvent],
  );

  const setDate = useCallback((date: string) => setState((s) => ({ ...s, date })), []);
  const setDemoStep = useCallback((n: number) => setState((s) => ({ ...s, demoStep: n })), []);
  const setAblation = useCallback(
    (messageId: string, ablation: AblationResult[]) =>
      setState((s) => ({ ...s, messages: s.messages.map((m) => (m.id === messageId ? { ...m, ablation } : m)) })),
    [],
  );

  const reset = useCallback(() => setState(freshState()), []);
  const importStore = useCallback((dict: StoreDict) => {
    const store = MemoryStore.fromDict(dict); // validates shape
    setState((s) => ({ ...s, store: store.toDict(), sources: {}, forgetChecks: {} }));
  }, []);

  return {
    state,
    session,
    settings,
    setSettings,
    client,
    busy,
    flash,
    send,
    stop,
    endSession,
    setDate,
    setDemoStep,
    setAblation,
    reset,
    importStore,
  };
}

export type Demo = ReturnType<typeof useMemoryDemo>;
