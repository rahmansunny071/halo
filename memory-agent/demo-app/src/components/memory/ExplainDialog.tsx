import { ArrowRight, BookOpen, CheckCircle2, CircleDashed, FlaskConical, Loader2, PenLine, Pin, Sparkles } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import { ablate, ablationCandidates, provenance, refId, refLabel, type AblationResult, type ReadItem } from "@/agent/explain";
import { splitFinal } from "@/agent/parse";
import type { TraceEvent } from "@/agent/types";
import type { Demo, UiMessage } from "@/hooks/useMemoryDemo";
import { opMeta, shortValue } from "./ops";

interface Props {
  demo: Demo;
  message: UiMessage | null;
  onClose: () => void;
}

const USAGE: Record<ReadItem["usage"], { label: string; cls: string; tip: string }> = {
  cited: { label: "used", cls: "bg-primary/10 text-primary", tip: "Its distinctive words appear in the answer" },
  retrieved: { label: "retrieved, not used", cls: "bg-muted text-muted-foreground", tip: "Search returned it but the answer doesn't mention it" },
  "in context": { label: "in context", cls: "bg-mem-profile/10 text-mem-profile", tip: "Pinned in the system prompt; may still have shaped the answer" },
};

export function ExplainDialog({ demo, message, onClose }: Props) {
  const live = message ? demo.state.messages.find((m) => m.id === message.id) ?? message : null;
  const prov = useMemo(
    () => (live?.storeBefore ? provenance(live.trace ?? [], live.storeBefore.profile, live.content, live.userText ?? "") : null),
    [live],
  );
  const candidates = useMemo(() => (prov ? ablationCandidates(prov) : []), [prov]);
  const [running, setRunning] = useState(false);
  const [partial, setPartial] = useState<AblationResult[]>([]);
  const results = live?.ablation ?? (partial.length ? partial : null);
  const autoRan = useRef<string | null>(null);

  const canRun = !!live && candidates.length > 0 && (demo.client.isMock || demo.settings.allowLiveAblation);

  const run = async () => {
    if (!live?.storeBefore || running) return;
    setRunning(true);
    setPartial([]);
    const acc: AblationResult[] = [];
    const out = await ablate({
      client: demo.client,
      storeBefore: live.storeBefore,
      historyBefore: live.historyBefore ?? [],
      userText: live.userText ?? "",
      date: live.date ?? demo.state.date,
      original: live.content,
      candidates,
      tools: live.usedTools !== false,
      onResult: (r) => {
        acc.push(r);
        setPartial([...acc]);
      },
    });
    demo.setAblation(live.id, out);
    setRunning(false);
  };

  // The mock model is free and instant, so run the counterfactuals as soon as the dialog opens.
  useEffect(() => {
    if (live && !live.ablation && demo.client.isMock && candidates.length && autoRan.current !== live.id) {
      autoRan.current = live.id;
      void run();
    }
    if (!live) {
      autoRan.current = null;
      setPartial([]);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [live?.id]);

  if (!live || !prov) return null;
  const { body, final } = splitFinal(live.content);
  const decisive = results?.filter((r) => r.changed) ?? [];
  const sources = demo.state.sources;

  return (
    <Dialog open={!!message} onOpenChange={(o) => !o && onClose()}>
      <DialogContent className="max-h-[88vh] max-w-2xl overflow-y-auto">
        <DialogHeader>
          <DialogTitle className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-primary" /> Why this answer?
          </DialogTitle>
          <DialogDescription>What the assistant read and wrote for this reply, and which memories actually changed it.</DialogDescription>
        </DialogHeader>

        <div className="space-y-1 rounded-xl border bg-muted/30 p-3 text-sm">
          <div className="text-xs text-muted-foreground">You asked</div>
          <div className="font-medium">{live.userText}</div>
          <div className="pt-1 text-xs text-muted-foreground">It answered</div>
          <div className="line-clamp-3">{body.replace(/\*\*/g, "")}</div>
          {final && <div className="font-mono text-[11px] text-muted-foreground">FINAL: {final}</div>}
        </div>

        {/* Verdict */}
        {results && !running && (
          <div className={cn("rounded-xl border p-3 text-sm", decisive.length ? "border-primary/30 bg-primary/5" : "bg-muted/30")}>
            {decisive.length ? (
              <>
                <span className="font-semibold">Decided by </span>
                {decisive.map((d, i) => (
                  <span key={refId(d.ref)}>
                    {i > 0 && (i === decisive.length - 1 ? " and " : ", ")}
                    <span className="font-mono text-primary">{refLabel(d.ref)}</span>
                  </span>
                ))}
                <span className="text-muted-foreground">. Removing {decisive.length === 1 ? "it" : "any of these"} changes the answer.</span>
              </>
            ) : (
              <span className="text-muted-foreground">No single memory changed the answer when removed. It either didn't depend on memory or has redundant support.</span>
            )}
          </div>
        )}

        {/* Read */}
        <Section icon={<BookOpen className="h-4 w-4" />} title="Read" hint="Pinned profile plus whatever memory_search returned">
          {prov.reads.length === 0 && <Empty>Nothing. The profile was empty and it didn't search.</Empty>}
          {prov.reads.map((r, i) => {
            const src = r.ref.type === "note" ? sources[r.ref.key]?.find((s) => s.saved_at === r.saved_at) : undefined;
            const abl = results?.find((x) => refId(x.ref) === refId(r.ref));
            return (
              <div key={i} className="rounded-lg border bg-card p-2.5 text-sm">
                <div className="flex flex-wrap items-center gap-1.5">
                  {r.ref.type === "profile" ? <Pin className="h-3.5 w-3.5 text-mem-profile" /> : <BookOpen className="h-3.5 w-3.5 text-mem-search" />}
                  <span className="font-mono text-xs font-semibold">{refLabel(r.ref)}</span>
                  {r.status !== "pinned" && (
                    <Badge variant="outline" className="text-[10px]">
                      {r.status}
                    </Badge>
                  )}
                  <span title={USAGE[r.usage].tip} className={cn("rounded-full px-2 py-0.5 text-[10px] font-medium", USAGE[r.usage].cls)}>
                    {USAGE[r.usage].label}
                  </span>
                  {abl?.changed && <span className="rounded-full bg-primary px-2 py-0.5 text-[10px] font-semibold text-primary-foreground">decisive</span>}
                </div>
                <div className={cn("mt-1 text-xs", r.status === "superseded" && "line-through opacity-70", !r.text && "italic text-muted-foreground")}>
                  {r.text ?? "value erased on request"}
                </div>
                {src && (
                  <div className="mt-1 text-[11px] text-muted-foreground">
                    written in session {src.sessionIndex} from <span className="italic">“{src.quote}”</span>
                  </div>
                )}
              </div>
            );
          })}
        </Section>

        {/* Wrote */}
        {prov.writes.length > 0 && (
          <Section icon={<PenLine className="h-4 w-4" />} title="Wrote" hint="Changes this reply made to memory, and why">
            {prov.writes.map((e) => (
              <WriteRow key={e.id} e={e} userText={live.userText ?? ""} searchedFirst={(live.trace ?? []).some((t) => t.op === "memory_search" && (live.trace ?? []).indexOf(t) < (live.trace ?? []).indexOf(e))} check={e.key ? demo.state.forgetChecks[e.key] : undefined} />
            ))}
          </Section>
        )}

        {/* Counterfactuals */}
        <Section icon={<FlaskConical className="h-4 w-4" />} title="Counterfactuals" hint="Replay this turn with one memory removed at a time; nothing is saved">
          {candidates.length === 0 ? (
            <Empty>No memories were read, so there is nothing to ablate.</Empty>
          ) : (
            <>
              {!results && !running && (
                <div className="flex items-center justify-between gap-3 rounded-lg border border-dashed p-3 text-xs">
                  <span className="text-muted-foreground">
                    {demo.client.isMock
                      ? `${candidates.length} replays on the mock model.`
                      : demo.settings.allowLiveAblation
                        ? `${candidates.length} replays = at least ${candidates.length} calls to ${demo.client.label}.`
                        : "Replays on a live endpoint are off. Turn them on in Settings (each memory costs one or more model calls)."}
                  </span>
                  <Button size="sm" disabled={!canRun} onClick={run}>
                    Run {candidates.length}
                  </Button>
                </div>
              )}
              {candidates.map((c) => {
                const r = results?.find((x) => refId(x.ref) === refId(c));
                const alt = r ? splitFinal(r.reply) : null;
                return (
                  <div key={refId(c)} className={cn("rounded-lg border p-2.5 text-sm", r?.changed && "border-primary/40 bg-primary/5")}>
                    <div className="flex items-center gap-2 text-xs">
                      <span className="text-muted-foreground">Without</span>
                      <span className="font-mono font-semibold">{refLabel(c)}</span>
                      <ArrowRight className="h-3 w-3 text-muted-foreground" />
                      {!r ? (
                        running ? <Loader2 className="h-3.5 w-3.5 animate-spin text-muted-foreground" /> : <CircleDashed className="h-3.5 w-3.5 text-muted-foreground" />
                      ) : r.error ? (
                        <span className="text-destructive">failed</span>
                      ) : r.changed ? (
                        <span className="font-semibold text-primary">answer changes</span>
                      ) : (
                        <span className="flex items-center gap-1 text-muted-foreground">
                          <CheckCircle2 className="h-3.5 w-3.5" /> same answer
                        </span>
                      )}
                    </div>
                    {r && !r.error && (
                      <div className="mt-1 text-xs text-muted-foreground">
                        {alt?.final ? (
                          <>
                            <span className="font-mono">FINAL: {alt.final}</span>
                            {r.changed && final && <span> (was {final})</span>}
                          </>
                        ) : (
                          <span className="line-clamp-2">{alt?.body}</span>
                        )}
                      </div>
                    )}
                    {r?.error && <div className="mt-1 break-all text-xs text-destructive">{r.error}</div>}
                  </div>
                );
              })}
            </>
          )}
        </Section>
      </DialogContent>
    </Dialog>
  );
}

function WriteRow({ e, userText, searchedFirst, check }: { e: TraceEvent; userText: string; searchedFirst: boolean; check?: { leaks: number } }) {
  const meta = opMeta(e.op);
  const Icon = meta.icon;
  const before = e.before?.versions?.[e.before.versions.length - 1]?.text;
  return (
    <div className="rounded-lg border bg-card p-2.5 text-sm">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className={cn("inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-semibold", meta.chip)}>
          <Icon className="h-3 w-3" /> {meta.label}
        </span>
        <span className="font-mono text-xs font-semibold">{e.key ?? "profile"}</span>
        {!e.ok && <span className="text-xs text-destructive">refused: {e.output.replace(/^Error:\s*/, "")}</span>}
      </div>
      {e.op === "memory_update" && (
        <div className="mt-1 text-xs">
          <span className="text-muted-foreground line-through">{shortValue(before, 80)}</span> → <span>{shortValue(String(e.args.text), 80)}</span>
          <div className="text-[11px] text-muted-foreground">The old value stays as superseded history.</div>
        </div>
      )}
      {e.op === "memory_save" && <div className="mt-1 text-xs">{String(e.args.text)}</div>}
      {e.op === "memory_forget" && (
        <div className="mt-1 text-xs text-muted-foreground">
          Every version erased.{check ? ` Leak check found ${check.leaks} remaining occurrence${check.leaks === 1 ? "" : "s"}.` : ""}
        </div>
      )}
      {e.op === "profile_write" && <pre className="mt-1 whitespace-pre-wrap font-mono text-[11px]">{String(e.args.text)}</pre>}
      <div className="mt-1.5 text-[11px] text-muted-foreground">
        Triggered by <span className="italic">“{userText}”</span>
        {e.op !== "profile_write" && (searchedFirst ? " · searched first" : " · no search first")}
      </div>
    </div>
  );
}

function Section({ icon, title, hint, children }: { icon: React.ReactNode; title: string; hint: string; children: React.ReactNode }) {
  return (
    <div className="space-y-2">
      <div className="flex items-baseline gap-2">
        <span className="flex items-center gap-1.5 text-sm font-semibold">
          {icon} {title}
        </span>
        <span className="text-xs text-muted-foreground">{hint}</span>
      </div>
      <div className="space-y-1.5">{children}</div>
    </div>
  );
}

function Empty({ children }: { children: React.ReactNode }) {
  return <div className="rounded-lg border border-dashed p-3 text-xs text-muted-foreground">{children}</div>;
}
