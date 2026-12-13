import { Eraser, Pin, PencilLine, Plus, Search, type LucideIcon } from "lucide-react";

export interface OpMeta {
  label: string;
  verb: string;
  icon: LucideIcon;
  text: string;
  chip: string;
  ring: string;
  flash: string;
}

export const OP_META: Record<string, OpMeta> = {
  memory_save: {
    label: "save",
    verb: "Saved",
    icon: Plus,
    text: "text-mem-save",
    chip: "border-mem-save/30 bg-mem-save/10 text-mem-save",
    ring: "ring-mem-save/50",
    flash: "var(--mem-save)",
  },
  memory_update: {
    label: "update",
    verb: "Updated",
    icon: PencilLine,
    text: "text-mem-update",
    chip: "border-mem-update/30 bg-mem-update/10 text-mem-update",
    ring: "ring-mem-update/50",
    flash: "var(--mem-update)",
  },
  memory_forget: {
    label: "forget",
    verb: "Forgot",
    icon: Eraser,
    text: "text-mem-forget",
    chip: "border-mem-forget/30 bg-mem-forget/10 text-mem-forget",
    ring: "ring-mem-forget/50",
    flash: "var(--mem-forget)",
  },
  memory_search: {
    label: "search",
    verb: "Searched",
    icon: Search,
    text: "text-mem-search",
    chip: "border-mem-search/30 bg-mem-search/10 text-mem-search",
    ring: "ring-mem-search/50",
    flash: "var(--mem-search)",
  },
  profile_write: {
    label: "profile",
    verb: "Pinned",
    icon: Pin,
    text: "text-mem-profile",
    chip: "border-mem-profile/30 bg-mem-profile/10 text-mem-profile",
    ring: "ring-mem-profile/50",
    flash: "var(--mem-profile)",
  },
};

export const opMeta = (op: string): OpMeta =>
  OP_META[op] ?? { ...OP_META.memory_search, label: op, verb: op, chip: "border-border bg-muted text-muted-foreground" };

/** "Home city: Lisbon (moved from Berlin)." -> "Lisbon (moved from Berlin)" for compact display. */
export function shortValue(text: string | null | undefined, max = 60): string {
  if (!text) return "";
  const m = /^[^:]{1,40}:\s*(.+)$/.exec(text);
  const v = (m ? m[1] : text).replace(/\.$/, "");
  return v.length > max ? `${v.slice(0, max - 1)}…` : v;
}
