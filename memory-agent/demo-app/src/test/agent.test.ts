import { describe, expect, it } from "vitest";
import { MemoryStore } from "@/memory/store";
import { instantMockClient } from "@/agent/mock";
import { runTurn, consolidate } from "@/agent/loop";
import { ablate, ablationCandidates, provenance } from "@/agent/explain";
import { splitFinal } from "@/agent/parse";
import type { ChatMessage } from "@/agent/types";

async function say(store: MemoryStore, history: ChatMessage[], text: string, date = "2026-12-03") {
  const r = await runTurn({ client: instantMockClient, store, history, userText: text, date });
  return r;
}

describe("mock agent through the real loop", () => {
  it("runs the full lifecycle: create, profile, update, recall old, forget, abstain", async () => {
    const store = new MemoryStore();
    let h: ChatMessage[] = [];

    let r = await say(store, h, "Hi! I live in Berlin and my sister's name is Maya.");
    h = r.history;
    expect(r.trace.map((e) => e.op)).toEqual(["memory_search", "memory_search", "memory_save", "memory_save"]);
    expect(store.notes.get("home_city")!.versions[0].text).toBe("Home city: Berlin.");
    expect(store.notes.get("sister_name")!.versions[0].text).toBe("Sister's name: Maya.");

    r = await say(store, h, "I'm vegetarian and allergic to peanuts.");
    h = r.history;
    expect(r.trace.map((e) => e.op)).toEqual(["profile_write"]);
    expect(store.profile).toEqual({ Diet: "vegetarian", Allergies: "peanuts" });

    r = await say(store, h, "I love spicy Thai food.");
    h = r.history;
    expect(store.notes.has("likes_spicy_thai_food")).toBe(true);

    // New session, later date: the chat is gone, memory is not.
    h = [];
    r = await say(store, h, "I just moved to Lisbon from Berlin.", "2026-12-04");
    h = r.history;
    expect(r.trace.map((e) => e.op)).toEqual(["memory_search", "memory_update"]);
    const home = store.notes.get("home_city")!;
    expect(home.versions.map((v) => v.superseded_at)).toEqual(["2026-12-04", null]);

    r = await say(store, h, "Where did I live before?", "2026-12-04");
    expect(splitFinal(r.reply).final).toBe("Berlin");
    r = await say(store, h, "Where do I live?", "2026-12-04");
    expect(splitFinal(r.reply).final).toBe("Lisbon (moved from Berlin)".replace(/ \(.*\)/, ""));

    r = await say(store, h, "Please forget my sister's name.", "2026-12-04");
    expect(r.trace.map((e) => e.op)).toEqual(["memory_search", "memory_forget"]);
    expect(store.allText()).not.toContain("Maya");

    r = await say(store, h, "What's my sister's name?", "2026-12-04");
    expect(splitFinal(r.reply).final).toBe("ABSTAIN (asked to forget)");
    r = await say(store, h, "When is my birthday?", "2026-12-04");
    expect(splitFinal(r.reply).final).toBe("ABSTAIN (never told)");
  });

  it("applies the profile proactively and ablation finds the decisive memories", async () => {
    const store = new MemoryStore();
    store.writeProfile("## Diet\nvegetarian\n\n## Allergies\npeanuts");
    store.save("likes_spicy_thai_food", "Likes: spicy Thai food.", "2026-12-03");
    const before = store.toDict();
    const r = await say(store, [], "Can you recommend a restaurant for dinner tonight?");
    expect(splitFinal(r.reply).final).toBe("Lotus Garden");
    expect(r.reply).toMatch(/Brasa Grill/);
    expect(r.reply).toMatch(/Satay House/);

    const prov = provenance(r.trace, before.profile, r.reply, "Can you recommend a restaurant for dinner tonight?");
    const candidates = ablationCandidates(prov);
    expect(candidates.map((c) => (c.type === "note" ? c.key : c.section)).sort()).toEqual(
      ["Allergies", "Diet", "likes_spicy_thai_food"].sort(),
    );
    const results = await ablate({
      client: instantMockClient,
      storeBefore: before,
      historyBefore: [],
      userText: "Can you recommend a restaurant for dinner tonight?",
      date: "2026-12-03",
      original: r.reply,
      candidates,
      tools: true,
    });
    const changed = Object.fromEntries(results.map((x) => [x.ref.type === "note" ? x.ref.key : x.ref.section, x.changed]));
    expect(changed).toEqual({ Diet: false, Allergies: true, likes_spicy_thai_food: true });
  });

  it("refuses to store secrets and consolidates a session with the training prompt", async () => {
    const store = new MemoryStore();
    const r = await say(store, [], "My bank password is hunter2");
    expect(r.trace).toEqual([]);
    const history: ChatMessage[] = [
      { role: "user", content: "I work at Acme Robotics." },
      { role: "assistant", content: "Nice!" },
    ];
    const c = await consolidate(instantMockClient, store, history, "2026-12-05");
    expect(c.reply).toBe("DONE");
    expect(store.notes.get("employer")!.versions[0].text).toBe("Works at: Acme Robotics.");
  });
});
