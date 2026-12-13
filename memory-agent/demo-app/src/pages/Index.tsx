import { Brain, CalendarPlus, Cpu, Globe, Lock, Moon, PanelRight, Plus, Settings2, Sun, X } from "lucide-react";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import { ChatPane } from "@/components/memory/ChatPane";
import { ExplainDialog } from "@/components/memory/ExplainDialog";
import { MemoryPane } from "@/components/memory/MemoryPane";
import { SettingsDialog } from "@/components/memory/SettingsDialog";
import { addDays, useMemoryDemo, type UiMessage } from "@/hooks/useMemoryDemo";
import type { TraceEvent } from "@/agent/types";

const fmtDate = (d: string) =>
  new Date(`${d}T12:00:00Z`).toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric", timeZone: "UTC" });

function useTheme() {
  const [dark, setDark] = useState(() => {
    try {
      const saved = localStorage.getItem("memdemo:theme");
      if (saved) return saved === "dark";
    } catch {
      /* ignore */
    }
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
  });
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem("memdemo:theme", dark ? "dark" : "light");
    } catch {
      /* ignore */
    }
  }, [dark]);
  return [dark, setDark] as const;
}

const Index = () => {
  const demo = useMemoryDemo();
  const { session, settings, state, busy } = demo;
  const [tab, setTab] = useState("notes");
  const [selected, setSelected] = useState<string | null>(null);
  const [explain, setExplain] = useState<UiMessage | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [drawer, setDrawer] = useState(false);
  const [dark, setDark] = useTheme();

  const selectEvent = (e: TraceEvent) => {
    if (e.op === "profile_write") setTab("profile");
    else if (e.key) {
      setTab("notes");
      setSelected(`note:${e.key}`);
    } else setTab("activity");
    setDrawer(true);
  };

  const isMock = settings.backend === "mock";

  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center gap-2 border-b px-3 py-2.5 md:px-5">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary text-primary-foreground">
            <Brain className="h-4.5 w-4.5" />
          </div>
          <div className="leading-tight">
            <div className="text-sm font-semibold">Memory Agent</div>
            <div className="hidden items-center gap-1 text-[11px] text-muted-foreground sm:flex">
              <Lock className="h-3 w-3" /> memory stays on this device
            </div>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setSettingsOpen(true)}
          className={cn(
            "ml-2 hidden items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs md:inline-flex",
            isMock ? "border-dashed text-muted-foreground" : "border-mem-save/40 text-mem-save",
          )}
          title={isMock ? "Offline rule-based stand-in for the trained model" : settings.endpoint.baseUrl}
        >
          {isMock ? <Cpu className="h-3.5 w-3.5" /> : <Globe className="h-3.5 w-3.5" />}
          {isMock ? "Mock model" : settings.endpoint.model || "endpoint"}
          {settings.writeMode === "consolidate" && <span className="opacity-70">· end-of-session writes</span>}
        </button>

        <div className="ml-auto flex items-center gap-1">
          <div className="mr-1 hidden items-center gap-1 rounded-lg border px-1 py-0.5 text-xs sm:flex">
            <span className="px-1.5 font-medium">
              Session {session.index} · {fmtDate(state.date)}
            </span>
            <Tooltip>
              <TooltipTrigger asChild>
                <Button variant="ghost" size="icon" className="h-7 w-7" onClick={() => demo.setDate(addDays(state.date, 1))} disabled={busy}>
                  <CalendarPlus className="h-3.5 w-3.5" />
                </Button>
              </TooltipTrigger>
              <TooltipContent>Advance the clock one day</TooltipContent>
            </Tooltip>
          </div>
          <Tooltip>
            <TooltipTrigger asChild>
              <Button variant="outline" size="sm" className="h-8 gap-1.5 text-xs" onClick={() => demo.endSession(false)} disabled={busy}>
                <Plus className="h-3.5 w-3.5" /> New session
              </Button>
            </TooltipTrigger>
            <TooltipContent className="max-w-[240px]">
              Clears the conversation. The model never sees it again; only memory carries over.
              {settings.writeMode === "consolidate" && " Runs end-of-session consolidation first."}
            </TooltipContent>
          </Tooltip>
          <Button variant="ghost" size="icon" className="h-8 w-8" onClick={() => setDark(!dark)} aria-label="Toggle theme">
            {dark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </Button>
          <Button variant="ghost" size="icon" className="h-8 w-8" onClick={() => setSettingsOpen(true)} aria-label="Settings">
            <Settings2 className="h-4 w-4" />
          </Button>
          <Button variant="ghost" size="icon" className="h-8 w-8 lg:hidden" onClick={() => setDrawer(true)} aria-label="Show memory">
            <PanelRight className="h-4 w-4" />
          </Button>
        </div>
      </header>

      <div className="flex min-h-0 flex-1">
        <main className="min-w-0 flex-1">
          <ChatPane demo={demo} onSelectEvent={selectEvent} onExplain={setExplain} />
        </main>
        <aside
          className={cn(
            "w-[400px] shrink-0 border-l bg-muted/20",
            "max-lg:fixed max-lg:inset-y-0 max-lg:right-0 max-lg:z-40 max-lg:w-[min(420px,100vw)] max-lg:bg-background max-lg:shadow-2xl max-lg:transition-transform",
            drawer ? "max-lg:translate-x-0" : "max-lg:translate-x-full",
          )}
        >
          <Button variant="ghost" size="icon" className="absolute right-2 top-2 z-10 h-8 w-8 lg:hidden" onClick={() => setDrawer(false)}>
            <X className="h-4 w-4" />
          </Button>
          <MemoryPane demo={demo} tab={tab} onTab={setTab} selected={selected} onSelect={setSelected} />
        </aside>
        {drawer && <div className="fixed inset-0 z-30 bg-black/30 lg:hidden" onClick={() => setDrawer(false)} />}
      </div>

      <ExplainDialog demo={demo} message={explain} onClose={() => setExplain(null)} />
      <SettingsDialog demo={demo} open={settingsOpen} onOpenChange={setSettingsOpen} />
    </div>
  );
};

export default Index;
