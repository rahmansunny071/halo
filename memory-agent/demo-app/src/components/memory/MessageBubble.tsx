import { Lightbulb, Loader2, Sparkles, TriangleAlert, User } from "lucide-react";
import { useMemo } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { splitFinal } from "@/agent/parse";
import { provenance, refId, refLabel } from "@/agent/explain";
import type { TraceEvent } from "@/agent/types";
import type { UiMessage } from "@/hooks/useMemoryDemo";
import { Markdownish } from "./Markdownish";
import { TraceChips } from "./TraceChips";

interface Props {
  message: UiMessage;
  faded?: boolean;
  onSelectEvent?: (e: TraceEvent) => void;
  onExplain?: (m: UiMessage) => void;
}

export function MessageBubble({ message, faded, onSelectEvent, onExplain }: Props) {
  const { body, final } = splitFinal(message.content);
  const prov = useMemo(
    () =>
      message.role === "assistant" && !message.pending && message.storeBefore
        ? provenance(message.trace ?? [], message.storeBefore.profile, message.content, message.userText ?? "")
        : null,
    [message],
  );
  const cited = (prov?.reads.filter((r) => r.usage === "cited") ?? []).filter(
    (r, i, all) => all.findIndex((x) => refId(x.ref) === refId(r.ref)) === i,
  );
  const decisive = message.ablation?.filter((a) => a.changed) ?? null;
  const touchedMemory = (message.trace?.length ?? 0) > 0 || (prov?.reads.length ?? 0) > 0;

  if (message.role === "user") {
    return (
      <div className={cn("flex justify-end gap-3", faded && "opacity-50")}>
        <div className="max-w-[80%] rounded-2xl rounded-br-md bg-primary px-4 py-2.5 text-sm text-primary-foreground shadow-sm">
          <p className="whitespace-pre-wrap">{message.content}</p>
          {message.redacted && <p className="mt-1 text-[10px] opacity-75">part of this message was erased on request</p>}
        </div>
        <div className="mt-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-secondary text-secondary-foreground">
          <User className="h-4 w-4" />
        </div>
      </div>
    );
  }

  if (message.role === "system") {
    return (
      <div className={cn("mx-auto max-w-[90%] space-y-2 rounded-lg border border-dashed px-4 py-2 text-center text-xs text-muted-foreground", faded && "opacity-50")}>
        <div className="flex items-center justify-center gap-2">
          {message.pending && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
          {message.error ? <span className="text-destructive">{message.error}</span> : message.content}
        </div>
        {!!message.trace?.length && (
          <div className="flex justify-center">
            <TraceChips trace={message.trace} onSelect={onSelectEvent} />
          </div>
        )}
      </div>
    );
  }

  return (
    <div className={cn("flex gap-3", faded && "opacity-50")}>
      <div className="mt-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-accent text-accent-foreground">
        <Sparkles className="h-4 w-4" />
      </div>
      <div className="min-w-0 max-w-[85%] space-y-2">
        {!!message.trace?.length && (
          <div className="rounded-xl border bg-card/60 px-3 py-2">
            <div className="mb-1.5 text-[11px] font-medium uppercase tracking-wide text-muted-foreground">Memory trace</div>
            <TraceChips trace={message.trace} onSelect={onSelectEvent} />
          </div>
        )}
        {message.pending && !message.content && (
          <div className="flex items-center gap-2 px-1 text-sm text-muted-foreground">
            <Loader2 className="h-4 w-4 animate-spin" /> thinking…
          </div>
        )}
        {message.error && (
          <div className="flex items-start gap-2 rounded-xl border border-destructive/30 bg-destructive/5 px-4 py-2.5 text-sm text-destructive">
            <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0" />
            <div>
              <div className="font-medium">The model call failed</div>
              <div className="break-all text-xs opacity-90">{message.error}</div>
              <div className="mt-1 text-xs text-muted-foreground">Check the endpoint in Settings, or switch back to the mock model.</div>
            </div>
          </div>
        )}
        {!!body && (
          <div className="rounded-2xl rounded-tl-md border bg-card px-4 py-2.5 text-sm leading-relaxed text-card-foreground shadow-sm">
            <Markdownish text={body} />
            {final && (
              <div className="mt-2 inline-flex items-center gap-1.5 rounded-md bg-muted px-2 py-0.5 font-mono text-[11px] text-muted-foreground" title="The training answer format: the scorer reads this line">
                FINAL: {final}
              </div>
            )}
          </div>
        )}
        {!message.pending && !message.error && touchedMemory && (
          <div className="flex flex-wrap items-center gap-1.5 px-1">
            {decisive ? (
              decisive.length ? (
                <>
                  <span className="text-xs font-medium text-foreground">Decided by</span>
                  {decisive.map((a) => (
                    <span key={refId(a.ref)} className="rounded-full bg-primary/10 px-2 py-0.5 font-mono text-[11px] font-medium text-primary">
                      {refLabel(a.ref)}
                    </span>
                  ))}
                </>
              ) : (
                <span className="text-xs text-muted-foreground">No single memory changed this answer</span>
              )
            ) : (
              cited.length > 0 && (
                <>
                  <span className="text-xs text-muted-foreground">Applied</span>
                  {cited.map((r) => (
                    <span key={refId(r.ref)} className="rounded-full border px-2 py-0.5 font-mono text-[11px] text-muted-foreground">
                      {refLabel(r.ref)}
                    </span>
                  ))}
                </>
              )
            )}
            <Button variant="ghost" size="sm" className="h-7 gap-1 px-2 text-xs" onClick={() => onExplain?.(message)}>
              <Lightbulb className="h-3.5 w-3.5" /> Explain
            </Button>
          </div>
        )}
      </div>
    </div>
  );
}
