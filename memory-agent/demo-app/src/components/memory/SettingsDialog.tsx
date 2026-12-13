import { Cpu, Globe, KeyRound } from "lucide-react";
import { useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";
import { PRESETS } from "@/agent/openai";
import type { Demo, Settings } from "@/hooks/useMemoryDemo";

export function SettingsDialog({ demo, open, onOpenChange }: { demo: Demo; open: boolean; onOpenChange: (o: boolean) => void }) {
  const [s, setS] = useState<Settings>(demo.settings);
  useEffect(() => {
    if (open) setS(demo.settings);
  }, [open, demo.settings]);
  const ep = s.endpoint;
  const setEp = (patch: Partial<Settings["endpoint"]>) => setS({ ...s, endpoint: { ...ep, ...patch } });

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-h-[88vh] max-w-lg overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Settings</DialogTitle>
          <DialogDescription>Which model drives the assistant, and how it writes memory. Saved in this browser only.</DialogDescription>
        </DialogHeader>

        <div className="space-y-2">
          <Label className="text-xs uppercase tracking-wide text-muted-foreground">Model</Label>
          <div className="grid grid-cols-2 gap-2">
            {(
              [
                ["mock", Cpu, "Mock (offline)", "Rule-based stand-in. No network, deterministic."],
                ["endpoint", Globe, "OpenAI-compatible", "Local server, Nebius, OpenRouter or Baseten."],
              ] as const
            ).map(([id, Icon, title, sub]) => (
              <button
                key={id}
                type="button"
                onClick={() => setS({ ...s, backend: id })}
                className={cn("rounded-xl border p-3 text-left transition", s.backend === id ? "border-primary bg-accent" : "hover:bg-muted")}
              >
                <div className="flex items-center gap-2 text-sm font-medium">
                  <Icon className="h-4 w-4" /> {title}
                </div>
                <div className="mt-1 text-xs text-muted-foreground">{sub}</div>
              </button>
            ))}
          </div>
        </div>

        {s.backend === "endpoint" && (
          <div className="space-y-3 rounded-xl border p-3">
            <div className="flex flex-wrap gap-1.5">
              {PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  title={p.note}
                  onClick={() => setEp({ baseUrl: p.baseUrl, model: p.model || ep.model })}
                  className={cn("rounded-full border px-2.5 py-1 text-xs", ep.baseUrl === p.baseUrl ? "border-primary bg-accent" : "hover:bg-muted")}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="base">Base URL</Label>
              <Input id="base" value={ep.baseUrl} onChange={(e) => setEp({ baseUrl: e.target.value })} placeholder="https://…/v1" />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="model">Model</Label>
              <Input id="model" value={ep.model} onChange={(e) => setEp({ model: e.target.value })} placeholder="Qwen/Qwen3-4B-Instruct-2507" />
            </div>
            <div className="space-y-1.5">
              <Label htmlFor="key" className="flex items-center gap-1.5">
                <KeyRound className="h-3.5 w-3.5" /> API key
              </Label>
              <Input id="key" type="password" value={ep.apiKey} onChange={(e) => setEp({ apiKey: e.target.value })} placeholder="optional for local servers" autoComplete="off" />
              <p className="text-[11px] text-muted-foreground">Kept in this browser's localStorage and sent only to the base URL above. Some hosted APIs block browser requests (CORS); a local server or a small proxy avoids that.</p>
            </div>
            <div className="flex items-center justify-between">
              <Label htmlFor="abl" className="text-sm">
                Allow counterfactual replays
                <span className="block text-[11px] font-normal text-muted-foreground">Explain re-runs the turn once per memory: real calls, real cost.</span>
              </Label>
              <Switch id="abl" checked={s.allowLiveAblation} onCheckedChange={(v) => setS({ ...s, allowLiveAblation: v })} />
            </div>
          </div>
        )}

        <div className="space-y-2">
          <Label className="text-xs uppercase tracking-wide text-muted-foreground">Memory writes</Label>
          <div className="grid grid-cols-2 gap-2">
            {(
              [
                ["live", "Live", "The model saves, updates and forgets during the chat."],
                ["consolidate", "End of session", "No tools while chatting; New session runs the training-time consolidation prompt."],
              ] as const
            ).map(([id, title, sub]) => (
              <button
                key={id}
                type="button"
                onClick={() => setS({ ...s, writeMode: id })}
                className={cn("rounded-xl border p-3 text-left transition", s.writeMode === id ? "border-primary bg-accent" : "hover:bg-muted")}
              >
                <div className="text-sm font-medium">{title}</div>
                <div className="mt-1 text-xs text-muted-foreground">{sub}</div>
              </button>
            ))}
          </div>
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={() => onOpenChange(false)}>
            Cancel
          </Button>
          <Button
            onClick={() => {
              demo.setSettings(s);
              onOpenChange(false);
            }}
          >
            Save
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  );
}
