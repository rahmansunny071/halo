import { AlertCircle } from "lucide-react";
import { cn } from "@/lib/utils";
import type { TraceEvent } from "@/agent/types";
import { opMeta, shortValue } from "./ops";

function summary(e: TraceEvent): React.ReactNode {
  const key = <span className="font-mono">{e.key}</span>;
  if (!e.ok) return <>{e.output.replace(/^Error:\s*/, "")}</>;
  switch (e.op) {
    case "memory_search": {
      const n = e.hits?.length ?? 0;
      return (
        <>
          “{String(e.args.query)}” → {n} hit{n === 1 ? "" : "s"}
        </>
      );
    }
    case "memory_save":
      return (
        <>
          {key}: {shortValue(String(e.args.text), 40)}
        </>
      );
    case "memory_update": {
      const vs = e.before?.versions ?? [];
      const old = vs[vs.length - 1]?.text;
      return (
        <>
          {key}: <span className="line-through opacity-60">{shortValue(old, 24)}</span> → {shortValue(String(e.args.text), 28)}
        </>
      );
    }
    case "memory_forget":
      return <>{key}: every version erased</>;
    case "profile_write": {
      const before = e.profileBefore ?? {};
      const after = e.profileAfter ?? {};
      const changed = [...new Set([...Object.keys(before), ...Object.keys(after)])].filter((k) => before[k] !== after[k]);
      return <>{changed.map((k) => (after[k] ? k : `−${k}`)).join(", ") || "no change"}</>;
    }
    default:
      return <>{e.output.slice(0, 40)}</>;
  }
}

export function TraceChip({ event, onSelect, active }: { event: TraceEvent; onSelect?: (e: TraceEvent) => void; active?: boolean }) {
  const meta = opMeta(event.op);
  const Icon = event.ok ? meta.icon : AlertCircle;
  return (
    <button
      type="button"
      onClick={() => onSelect?.(event)}
      title={event.output}
      className={cn(
        "inline-flex max-w-full items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium transition hover:brightness-95 animate-in fade-in-0 zoom-in-95",
        event.ok ? meta.chip : "border-border bg-muted text-muted-foreground",
        active && "ring-2 ring-offset-1 ring-offset-background " + meta.ring,
      )}
    >
      <Icon className="h-3.5 w-3.5 shrink-0" />
      <span className="shrink-0 font-semibold">{meta.label}</span>
      <span className="truncate opacity-90">{summary(event)}</span>
    </button>
  );
}

export function TraceChips({ trace, onSelect }: { trace: TraceEvent[]; onSelect?: (e: TraceEvent) => void }) {
  if (!trace.length) return null;
  return (
    <div className="flex flex-wrap gap-1.5">
      {trace.map((e) => (
        <TraceChip key={e.id} event={e} onSelect={onSelect} />
      ))}
    </div>
  );
}
