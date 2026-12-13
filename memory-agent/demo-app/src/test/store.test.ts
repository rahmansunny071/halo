// Ports of memory-agent/tests/test_store.py, so the demo's store behaves like the training env.
import { describe, expect, it } from "vitest";
import { currentVersion, MemoryStore, PROFILE_TOKEN_HARD_CAP, ToolRefused } from "@/memory/store";
import { callTool } from "@/memory/tools";
import { countTokens } from "@/memory/text";

describe("MemoryStore", () => {
  it("update keeps the old version as superseded", () => {
    const store = new MemoryStore();
    store.save("home_city", "Lives in Austin.", "2026-04-01");
    store.update("home_city", "Moved to Seattle.", "2026-04-10");
    const note = store.notes.get("home_city")!;
    expect(note.versions.map((v) => v.text)).toEqual(["Lives in Austin.", "Moved to Seattle."]);
    expect(note.versions[0].superseded_at).toBe("2026-04-10");
    expect(currentVersion(note)!.text).toBe("Moved to Seattle.");
    expect(store.search("home city").map((h) => [h.text, h.status])).toEqual([
      ["Moved to Seattle.", "current"],
      ["Lives in Austin.", "superseded"],
    ]);
  });

  it("save refuses an existing key and update refuses a missing one", () => {
    const store = new MemoryStore();
    store.save("pet", "Has a cat named Miso.", "2026-01-01");
    expect(() => store.save("pet", "Has a dog.", "2026-01-02")).toThrow(/memory_update/);
    expect(() => store.update("car", "Drives a Civic.", "2026-01-02")).toThrow(/memory_save/);
  });

  it("forget erases every version and leaves a marker without the value", () => {
    const store = new MemoryStore();
    store.save("work_address", "Work address is 12 Pine St.", "2026-05-01");
    store.update("work_address", "Work address is 40 Oak Ave.", "2026-05-03");
    store.writeProfile("## work\nOffice at 40 Oak Ave.");
    store.forget("work_address", "2026-05-06");
    store.writeProfile("## work\n");
    const text = store.allText();
    expect(text).not.toContain("Pine");
    expect(text).not.toContain("Oak");
    expect(store.search("work address").map((h) => [h.key, h.status, h.text])).toEqual([["work_address", "forgotten", null]]);
    expect(store.currentNotes()).toEqual([]);
  });

  it("a forgotten key can be saved again", () => {
    const store = new MemoryStore();
    store.save("phone", "555-0142", "2026-05-01");
    store.forget("phone", "2026-05-02");
    store.save("phone", "555-0199", "2026-05-09");
    expect(currentVersion(store.notes.get("phone")!)!.text).toBe("555-0199");
    expect(() => store.forget("unknown", "2026-05-09")).toThrow(ToolRefused);
  });

  it("search returns matches newest first and skips non-matches", () => {
    const store = new MemoryStore();
    store.save("race", "Half marathon in Portland.", "2026-03-05");
    store.save("daughter", "Maya turns 7 on March 14.", "2026-03-02");
    store.save("weather", "Rainy week.", "2026-03-09");
    expect(store.search("marathon Maya").map((h) => h.key)).toEqual(["race", "daughter"]);
    expect(store.search("the and of")).toEqual([]);
  });

  it("profile sections replace, remove and respect the hard cap", () => {
    const store = new MemoryStore();
    store.writeProfile("## diet\nSevere peanut allergy.\n## schedule\nNothing before 10 AM.");
    store.writeProfile("## schedule\n");
    expect(store.profile).toEqual({ diet: "Severe peanut allergy." });
    expect(() => store.writeProfile("no header here")).toThrow(/must start/);
    expect(() => store.writeProfile("## long\n" + "word ".repeat(PROFILE_TOKEN_HARD_CAP))).toThrow(/cap/);
    expect(store.profile).toEqual({ diet: "Severe peanut allergy." });
  });

  it("round-trips through the Python to_dict shape", () => {
    const store = new MemoryStore();
    store.save("city", "Austin", "2026-01-01");
    store.update("city", "Seattle", "2026-02-01");
    store.save("phone", "555", "2026-01-01");
    store.forget("phone", "2026-02-02");
    store.writeProfile("## diet\nVegan.");
    const dict = store.toDict();
    expect(MemoryStore.fromDict(JSON.parse(JSON.stringify(dict))).toDict()).toEqual(dict);
    expect(dict.notes[1]).toEqual({ key: "phone", versions: [], forgotten_at: "2026-02-02" });
  });

  it("callTool turns refusals and bad arguments into error text", () => {
    const store = new MemoryStore();
    expect(callTool(store, { id: "1", name: "memory_save", arguments: { key: "a", text: "b" } }, "2026-01-01").ok).toBe(true);
    for (const call of [
      { id: "2", name: "memory_save", arguments: { key: "a", text: "c" } },
      { id: "3", name: "memory_save", arguments: { key: "x" } },
      { id: "4", name: "memory_delete", arguments: { key: "a" } },
    ]) {
      const r = callTool(store, call, "2026-01-01");
      expect(r.ok).toBe(false);
      expect(r.output.startsWith("Error:")).toBe(true);
    }
  });

  it("counts tokens like the Python estimate (round half to even)", () => {
    expect(countTokens("one two three four five")).toBe(6); // 6.5 -> 6
    expect(countTokens("## Diet\nvegetarian")).toBe(5); // ## Diet vegetarian = 4 pieces -> 5.2
  });
});
