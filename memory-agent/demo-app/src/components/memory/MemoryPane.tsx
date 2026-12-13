import { Download, Eraser, FileJson, History, Lock, Pin, RotateCcw, Search, ShieldCheck, Upload } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";
import { currentVersion, formatHits, MemoryStore, PROFILE_TOKEN_BUDGET, PROFILE_TOKEN_HARD_CAP, type Note } from "@/memory/store";
import { systemPrompt } from "@/memory/prompts";
import type { TraceEvent } from "@/agent/types";
import type { Demo, ForgetCheck, VersionSource } from "@/hooks/useMemoryDemo";
import { opMeta } from "./ops";
import { TraceChip } from "./TraceChips";

interface Props {
  demo: Demo;
  tab: string;
  onTab: (t: string) => void;
  selected: string | null;
  onSelect: (id: string | null) => void;
}

const fmtDay = (d: string) =>
  /^\d{4}-\d{2}-\d{2}$/.test(d) ? new Date(`${d}T12:00:00Z`).toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" }) : d;

export function MemoryPane({ demo, tab, onTab, selected, onSelect }: Props) {
  const { state, flash } = demo;
  const store = useMemo(() => MemoryStore.fromDict(state.store), [state.store]);
  const notes = [...store.notes.values()];
  const fp = store.footprint();
  const forgotten = notes.filter((n) => n.forgotten_at).length;
  const bytes = useMemo(() => new Blob([JSON.stringify(state)]).size, [state]);

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="border-b px-4 pb-3 pt-4">
        <div className="flex items-center justify-between">
          <div>
            <div className="text-sm font-semibold">Memory</div>
            <div className="text-xs text-muted-foreground">
              {fp.notes} note{fp.notes === 1 ? "" : "s"} · {fp.versions} version{fp.versions === 1 ? "" : "s"}
              {forgotten ? ` · ${forgotten} forgotten` : ""} · profile ~{fp.profile_tokens} tok
            </div>
          </div>
          <SearchFlash active={flash?.id === "search"} nonce={flash?.nonce} />
        </div>
        <Tabs value={tab} onValueChange={onTab} className="mt-3">
          <TabsList className="grid w-full grid-cols-3">
            <TabsTrigger value="notes">Notes</TabsTrigger>
            <TabsTrigger value="profile">Profile</TabsTrigger>
            <TabsTrigger value="activity">Activity</TabsTrigger>
          </TabsList>
        </Tabs>
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto px-4 py-4">
        <Tabs value={tab} onValueChange={onTab}>
          <TabsContent value="notes" className="mt-0 space-y-3">
            <ProfileStrip profile={store.profile} flash={flash?.id === "profile" ? flash.nonce : undefined} onOpen={() => onTab("profile")} />
            <NotesView store={store} demo={demo} selected={selected} onSelect={onSelect} />
          </TabsContent>
          <TabsContent value="profile" className="mt-0">
            <ProfileView store={store} date={state.date} flash={flash?.id === "profile" ? flash.nonce : undefined} />
          </TabsContent>
          <TabsContent value="activity" className="mt-0">
            <ActivityView demo={demo} onSelect={(e) => e.key && (onSelect(`note:${e.key}`), onTab("notes"))} />
          </TabsContent>
        </Tabs>
      </div>

      <StorageFooter demo={demo} bytes={bytes} />
    </div>
  );
}

function SearchFlash({ active, nonce }: { active: boolean; nonce?: number }) {
  const [on, setOn] = useState(false);
  useEffect(() => {
    if (!active) return;
    setOn(true);
    setTimeout(() => setOn(false), 900);
  }, [active, nonce]);
  return (
    <div className={cn("flex items-center gap-1.5 rounded-full border px-2 py-1 text-[11px] transition", on ? "border-mem-search/40 bg-mem-search/10 text-mem-search" : "text-muted-foreground")}>
      <Search className={cn("h-3 w-3", on && "animate-pulse")} /> {on ? "searching" : "idle"}
    </div>
  );
}

// --- Notes --------------------------------------------------------------------------------

function NotesView({ store, demo, selected, onSelect }: { store: MemoryStore; demo: Demo; selected: string | null; onSelect: (id: string | null) => void }) {
  const [query, setQuery] = useState("");
  const [showRaw, setShowRaw] = useState(false);
  const hits = useMemo(() => (query.trim() ? store.search(query) : null), [store, query]);
  const notes = [...store.notes.values()];
  // Most recently touched first.
  const touched = (n: Note) => n.forgotten_at ?? n.versions[n.versions.length - 1]?.saved_at ?? "";
  const ordered = [...notes].reverse().sort((a, b) => (touched(b) > touched(a) ? 1 : touched(b) < touched(a) ? -1 : 0));
  const visible = hits ? ordered.filter((n) => hits.some((h) => h.key === n.key)) : ordered;

  return (
    <div className="space-y-3">
      <div className="relative">
        <Search className="absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground" />
        <Input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="memory_search, as the model would" className="h-9 pl-8 text-xs" />
      </div>
      {hits && (
        <div className="rounded-lg border bg-muted/40 px-3 py-2 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-muted-foreground">
              {hits.length} hit{hits.length === 1 ? "" : "s"} (BM25, newest first)
            </span>
            <button className="text-primary hover:underline" onClick={() => setShowRaw((v) => !v)}>
              {showRaw ? "hide" : "show"} tool output
            </button>
          </div>
          {showRaw && <pre className="mt-2 whitespace-pre-wrap font-mono text-[11px] text-foreground">{formatHits(hits)}</pre>}
        </div>
      )}
      {visible.length === 0 && (
        <div className="rounded-xl border border-dashed px-4 py-8 text-center text-xs text-muted-foreground">
          {hits ? "No matching notes." : "No notes yet. Tell the assistant something about yourself."}
        </div>
      )}
      {visible.map((n) => (
        <NoteCard
          key={n.key}
          note={n}
          sources={demo.state.sources[n.key] ?? []}
          check={demo.state.forgetChecks[n.key]}
          flash={demo.flash && demo.flash.id === `note:${n.key}` ? demo.flash : null}
          selected={selected === `note:${n.key}`}
          onSelect={() => onSelect(selected === `note:${n.key}` ? null : `note:${n.key}`)}
        />
      ))}
    </div>
  );
}

function NoteCard({
  note,
  sources,
  check,
  flash,
  selected,
  onSelect,
}: {
  note: Note;
  sources: VersionSource[];
  check?: ForgetCheck;
  flash: { op: string; nonce: number } | null;
  selected: boolean;
  onSelect: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [flashing, setFlashing] = useState<string | null>(null);
  useEffect(() => {
    if (!flash) return;
    setFlashing(flash.op);
    ref.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    setTimeout(() => setFlashing(null), 2400);
  }, [flash]);
  useEffect(() => {
    if (selected) ref.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [selected]);

  const cur = currentVersion(note);
  const older = note.versions.slice(0, -1).reverse();
  const sourceFor = (i: number) => sources.find((s) => s.version === i + 1);
  const meta = flashing ? opMeta(flashing) : null;

  return (
    <div
      ref={ref}
      onClick={onSelect}
      style={meta ? ({ "--flash": meta.flash } as React.CSSProperties) : undefined}
      className={cn(
        "cursor-pointer rounded-xl border bg-card p-3 text-card-foreground shadow-sm transition",
        note.forgotten_at && "border-dashed bg-muted/30",
        selected && "ring-2 ring-primary/60",
        meta && "animate-mem-flash",
      )}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="truncate font-mono text-xs font-semibold">{note.key}</span>
        {note.forgotten_at ? (
          <Badge variant="outline" className="gap-1 border-mem-forget/40 text-[10px] text-mem-forget">
            <Eraser className="h-3 w-3" /> forgotten
          </Badge>
        ) : (
          <Badge variant="secondary" className="text-[10px]">
            v{note.versions.length} · current
          </Badge>
        )}
      </div>

      {note.forgotten_at ? (
        <div className="mt-2 space-y-1.5 text-xs">
          <div className="italic text-muted-foreground">Value erased on request ({fmtDay(note.forgotten_at)}). Only this marker remains.</div>
          {check && (
            <div className={cn("flex items-center gap-1.5 rounded-md px-2 py-1", check.leaks ? "bg-destructive/10 text-destructive" : "bg-mem-save/10 text-mem-save")}>
              <ShieldCheck className="h-3.5 w-3.5" />
              Leak check: {check.leaks} occurrence{check.leaks === 1 ? "" : "s"} of {check.valuesChecked} erased value{check.valuesChecked === 1 ? "" : "s"} anywhere in this app (store, chat, snapshots, traces)
            </div>
          )}
        </div>
      ) : (
        cur && (
          <>
            <div className="mt-1.5 text-sm leading-snug">{cur.text}</div>
            <div className="mt-1 text-[11px] text-muted-foreground">
              saved {fmtDay(cur.saved_at)}
              {sourceFor(note.versions.length - 1) && (
                <>
                  {" "}
                  · session {sourceFor(note.versions.length - 1)!.sessionIndex}:{" "}
                  <span className="italic">“{sourceFor(note.versions.length - 1)!.quote}”</span>
                </>
              )}
            </div>
            {older.length > 0 && (
              <div className="mt-2 space-y-1 border-l-2 border-mem-update/40 pl-2.5">
                <div className="flex items-center gap-1 text-[10px] font-medium uppercase tracking-wide text-mem-update">
                  <History className="h-3 w-3" /> superseded history
                </div>
                {older.map((v, i) => {
                  const idx = note.versions.length - 2 - i;
                  const src = sourceFor(idx);
                  return (
                    <div key={idx} className="text-xs">
                      <span className="text-muted-foreground line-through decoration-mem-update/60">{v.text}</span>
                      <div className="text-[10px] text-muted-foreground">
                        v{idx + 1} · saved {fmtDay(v.saved_at)} · superseded {v.superseded_at ? fmtDay(v.superseded_at) : "?"}
                        {src && ` · session ${src.sessionIndex}`}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </>
        )
      )}
    </div>
  );
}

// --- Profile ------------------------------------------------------------------------------

function ProfileStrip({ profile, flash, onOpen }: { profile: Record<string, string>; flash?: number; onOpen: () => void }) {
  const [on, setOn] = useState(false);
  useEffect(() => {
    if (!flash) return;
    setOn(true);
    setTimeout(() => setOn(false), 2400);
  }, [flash]);
  const entries = Object.entries(profile);
  return (
    <button
      type="button"
      onClick={onOpen}
      style={{ "--flash": "var(--mem-profile)" } as React.CSSProperties}
      className={cn(
        "w-full rounded-xl border border-mem-profile/30 bg-mem-profile/5 p-3 text-left transition hover:bg-mem-profile/10",
        on && "animate-mem-flash",
      )}
    >
      <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-mem-profile">
        <Pin className="h-3.5 w-3.5" /> Pinned profile
        <span className="ml-auto font-normal normal-case tracking-normal text-muted-foreground">in every conversation</span>
      </div>
      {entries.length ? (
        <div className="mt-1.5 flex flex-wrap gap-1.5">
          {entries.map(([k, v]) => (
            <span key={k} className="rounded-md bg-background px-2 py-0.5 text-xs shadow-sm">
              <span className="font-medium">{k}:</span> {v}
            </span>
          ))}
        </div>
      ) : (
        <div className="mt-1 text-xs text-muted-foreground">Empty. Diets, allergies and other always-on facts land here.</div>
      )}
    </button>
  );
}

function ProfileView({ store, date, flash }: { store: MemoryStore; date: string; flash?: number }) {
  const tokens = store.profileTokens();
  const pct = Math.min(100, (tokens / PROFILE_TOKEN_HARD_CAP) * 100);
  const budgetPct = (PROFILE_TOKEN_BUDGET / PROFILE_TOKEN_HARD_CAP) * 100;
  const [showPrompt, setShowPrompt] = useState(false);
  return (
    <div className="space-y-3">
      <ProfileStrip profile={store.profile} flash={flash} onOpen={() => undefined} />
      <div className="rounded-xl border bg-card p-3">
        <div className="flex items-center justify-between text-xs">
          <span className="font-medium">Profile size</span>
          <span className="text-muted-foreground">
            ~{tokens} / {PROFILE_TOKEN_BUDGET} tokens (cap {PROFILE_TOKEN_HARD_CAP})
          </span>
        </div>
        <div className="relative mt-2 h-2 overflow-hidden rounded-full bg-muted">
          <div className={cn("h-full rounded-full", tokens > PROFILE_TOKEN_BUDGET ? "bg-mem-update" : "bg-mem-profile")} style={{ width: `${pct}%` }} />
          <div className="absolute top-0 h-full w-px bg-foreground/40" style={{ left: `${budgetPct}%` }} />
        </div>
        <p className="mt-2 text-xs text-muted-foreground">
          The profile is pasted into the system prompt of every conversation, so it stays small: only facts that should shape everything (an allergy, a diet). Everything else is a note the model has to search for.
        </p>
      </div>
      {Object.entries(store.profile).map(([k, v]) => (
        <div key={k} className="rounded-xl border bg-card p-3">
          <div className="font-mono text-xs font-semibold text-mem-profile">## {k}</div>
          <div className="mt-1 whitespace-pre-wrap text-sm">{v}</div>
        </div>
      ))}
      <Button variant="outline" size="sm" className="w-full text-xs" onClick={() => setShowPrompt((v) => !v)}>
        <FileJson className="h-3.5 w-3.5" /> {showPrompt ? "Hide" : "Show"} the system prompt the model gets
      </Button>
      {showPrompt && <pre className="whitespace-pre-wrap rounded-xl border bg-muted/40 p-3 font-mono text-[11px] leading-relaxed">{systemPrompt(date, store.profileText())}</pre>}
    </div>
  );
}

// --- Activity -----------------------------------------------------------------------------

function ActivityView({ demo, onSelect }: { demo: Demo; onSelect: (e: TraceEvent) => void }) {
  const { state } = demo;
  const sessionIndex = new Map(state.sessions.map((s) => [s.id, s.index]));
  const rows = state.messages
    .flatMap((m) => (m.trace ?? []).map((e) => ({ e, session: sessionIndex.get(m.sessionId) ?? 0, user: m.userText })))
    .reverse();
  const [open, setOpen] = useState<string | null>(null);
  if (!rows.length) return <div className="rounded-xl border border-dashed px-4 py-8 text-center text-xs text-muted-foreground">Every memory tool call shows up here, with its arguments and raw output.</div>;
  return (
    <div className="space-y-2">
      <div className="text-xs text-muted-foreground">{rows.length} tool calls, newest first. This is the audit trail.</div>
      {rows.map(({ e, session }) => (
        <div key={e.id + e.at} className="rounded-lg border bg-card p-2.5">
          <div className="flex items-center gap-2">
            <TraceChip event={e} onSelect={onSelect} />
          </div>
          <div className="mt-1 flex items-center gap-2 text-[10px] text-muted-foreground">
            <span>session {session}</span>
            <span>{new Date(e.at).toLocaleTimeString()}</span>
            {e.redacted && <span className="text-mem-forget">values redacted after forget</span>}
            <button className="ml-auto text-primary hover:underline" onClick={() => setOpen(open === e.id + e.at ? null : e.id + e.at)}>
              {open === e.id + e.at ? "hide" : "raw"}
            </button>
          </div>
          {open === e.id + e.at && (
            <pre className="mt-1.5 whitespace-pre-wrap rounded bg-muted/50 p-2 font-mono text-[10.5px] leading-relaxed">
              {`${e.op}(${JSON.stringify(e.args)})\n→ ${e.output}`}
            </pre>
          )}
        </div>
      ))}
    </div>
  );
}

// --- Footer -------------------------------------------------------------------------------

function StorageFooter({ demo, bytes }: { demo: Demo; bytes: number }) {
  const fileRef = useRef<HTMLInputElement>(null);
  const exportStore = () => {
    const blob = new Blob([JSON.stringify(demo.state.store, null, 1)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `memory-store-${demo.state.date}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  };
  const importStore = async (file: File) => {
    try {
      const dict = JSON.parse(await file.text());
      if (!Array.isArray(dict.notes)) throw new Error("expected {notes: [...], profile: {...}}");
      demo.importStore(dict);
      toast.success(`Loaded ${dict.notes.length} notes`);
    } catch (e) {
      toast.error(`Couldn't load that file: ${e instanceof Error ? e.message : e}`);
    }
  };
  const [confirm, setConfirm] = useState(false);
  return (
    <div className="flex items-center gap-1 border-t px-3 py-2 text-[11px] text-muted-foreground">
      <Lock className="h-3 w-3 shrink-0" />
      <span className="truncate">Stored in this browser · {(bytes / 1024).toFixed(1)} KB</span>
      <div className="ml-auto flex items-center">
        <Button variant="ghost" size="sm" className="h-7 px-2 text-[11px]" onClick={exportStore} title="Export the store (same JSON as the Python MemoryStore)">
          <Download className="h-3.5 w-3.5" />
        </Button>
        <Button variant="ghost" size="sm" className="h-7 px-2 text-[11px]" onClick={() => fileRef.current?.click()} title="Import a store JSON (e.g. from mcp_server.py)">
          <Upload className="h-3.5 w-3.5" />
        </Button>
        <input ref={fileRef} type="file" accept="application/json" className="hidden" onChange={(e) => e.target.files?.[0] && importStore(e.target.files[0])} />
        {confirm ? (
          <Button
            variant="destructive"
            size="sm"
            className="h-7 px-2 text-[11px]"
            onClick={() => {
              demo.reset();
              setConfirm(false);
            }}
            onBlur={() => setConfirm(false)}
          >
            Erase all?
          </Button>
        ) : (
          <Button variant="ghost" size="sm" className="h-7 px-2 text-[11px]" onClick={() => setConfirm(true)} title="Reset everything">
            <RotateCcw className="h-3.5 w-3.5" />
          </Button>
        )}
      </div>
    </div>
  );
}
