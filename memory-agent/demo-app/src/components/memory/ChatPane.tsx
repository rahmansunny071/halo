import { ArrowUp, ChevronRight, Moon, Square } from "lucide-react";
import { Fragment, useEffect, useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import type { TraceEvent } from "@/agent/types";
import type { Demo, UiMessage } from "@/hooks/useMemoryDemo";
import { DEMO_STEPS } from "./demoScript";
import { MessageBubble } from "./MessageBubble";
import { opMeta } from "./ops";

interface Props {
  demo: Demo;
  onSelectEvent: (e: TraceEvent) => void;
  onExplain: (m: UiMessage) => void;
}

const fmtDate = (d: string) =>
  new Date(`${d}T12:00:00Z`).toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric", timeZone: "UTC" });

export function ChatPane({ demo, onSelectEvent, onExplain }: Props) {
  const { state, session, busy, send, stop, endSession, settings } = demo;
  const [draft, setDraft] = useState("");
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [state.messages]);

  const submit = (text = draft) => {
    if (!text.trim() || busy) return;
    send(text);
    setDraft("");
  };

  const runStep = (i: number) => {
    const step = DEMO_STEPS[i];
    demo.setDemoStep(i + 1);
    if (step.action === "new-session") endSession(true);
    else if (step.text) submit(step.text);
  };

  const bySession = state.sessions.map((s) => ({ s, msgs: state.messages.filter((m) => m.sessionId === s.id) }));
  const nextSteps = DEMO_STEPS.map((s, i) => ({ s, i })).slice(state.demoStep, state.demoStep + 3);

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-6 md:px-8">
        <div className="mx-auto max-w-3xl space-y-5">
          {bySession.map(({ s, msgs }) => {
            const current = s.id === session.id;
            return (
              <Fragment key={s.id}>
                {(s.index > 1 || msgs.length > 0) && (
                  <div className="flex items-center gap-3 py-1 text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
                    <div className="h-px flex-1 bg-border" />
                    <span>
                      Session {s.index} · {fmtDate(s.date)}
                      {!current && " · the model can't see this"}
                    </span>
                    <div className="h-px flex-1 bg-border" />
                  </div>
                )}
                {msgs.map((m) => (
                  <MessageBubble key={m.id} message={m} faded={!current} onSelectEvent={onSelectEvent} onExplain={onExplain} />
                ))}
              </Fragment>
            );
          })}
          {state.messages.filter((m) => m.sessionId === session.id).length === 0 && (
            <EmptyState sessionIndex={session.index} />
          )}
          <div ref={endRef} />
        </div>
      </div>

      <div className="border-t bg-background/80 px-4 pb-4 pt-3 backdrop-blur md:px-8">
        <div className="mx-auto max-w-3xl space-y-2.5">
          {nextSteps.length > 0 && (
            <div className="flex items-center gap-2 overflow-x-auto pb-0.5 [scrollbar-width:none]">
              <span className="shrink-0 text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
                Demo {Math.min(state.demoStep + 1, DEMO_STEPS.length)}/{DEMO_STEPS.length}
              </span>
              {nextSteps.map(({ s, i }, j) => {
                const meta = s.shows === "session" ? null : opMeta(
                  { create: "memory_save", profile: "profile_write", update: "memory_update", recall: "memory_search", apply: "memory_search", forget: "memory_forget", abstain: "memory_search" }[s.shows] ?? "memory_search",
                );
                return (
                  <button
                    key={i}
                    type="button"
                    disabled={busy}
                    onClick={() => runStep(i)}
                    className={cn(
                      "inline-flex shrink-0 items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs transition disabled:opacity-50",
                      j === 0 ? "border-primary/40 bg-accent text-accent-foreground hover:bg-accent/80" : "text-muted-foreground hover:bg-muted",
                    )}
                    title={s.text ?? "Start a new session on the next day"}
                  >
                    {s.action === "new-session" ? <Moon className="h-3.5 w-3.5" /> : meta && <meta.icon className={cn("h-3.5 w-3.5", meta.text)} />}
                    <span className="font-medium">{s.label}</span>
                    {s.text && j === 0 && <span className="hidden max-w-[260px] truncate opacity-70 sm:inline">“{s.text}”</span>}
                    {j === 0 && <ChevronRight className="h-3.5 w-3.5" />}
                  </button>
                );
              })}
              {state.demoStep > 0 && (
                <button type="button" className="shrink-0 text-[11px] text-muted-foreground underline-offset-2 hover:underline" onClick={() => demo.setDemoStep(0)}>
                  restart script
                </button>
              )}
            </div>
          )}
          <form
            className="relative"
            onSubmit={(e) => {
              e.preventDefault();
              submit();
            }}
          >
            <Textarea
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submit();
                }
              }}
              rows={1}
              placeholder={settings.writeMode === "consolidate" ? "Chat; memory is written when the session ends…" : "Tell me something, ask about the past, or ask for a recommendation…"}
              className="min-h-[52px] resize-none rounded-xl pr-14 text-sm shadow-sm"
            />
            {busy ? (
              <Button type="button" size="icon" variant="secondary" onClick={stop} className="absolute bottom-2 right-2 h-9 w-9 rounded-lg" aria-label="Stop">
                <Square className="h-4 w-4" />
              </Button>
            ) : (
              <Button type="submit" size="icon" disabled={!draft.trim()} className="absolute bottom-2 right-2 h-9 w-9 rounded-lg" aria-label="Send">
                <ArrowUp className="h-4 w-4" />
              </Button>
            )}
          </form>
        </div>
      </div>
    </div>
  );
}

function EmptyState({ sessionIndex }: { sessionIndex: number }) {
  return (
    <div className="mx-auto max-w-md py-10 text-center">
      <div className="text-base font-semibold">{sessionIndex === 1 ? "A small assistant that manages its own memory" : `Session ${sessionIndex}: a fresh conversation`}</div>
      <p className="mt-2 text-sm text-muted-foreground">
        {sessionIndex === 1
          ? "It decides what to save, update, forget and look up, using five memory tools. Everything it remembers lives in this browser, in the panel on the right. Follow the demo chips below or just chat."
          : "The model can't see earlier conversations. Only its notes and pinned profile carried over. Ask it something from before."}
      </p>
    </div>
  );
}
