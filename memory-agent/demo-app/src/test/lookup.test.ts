// Parity: the demo's memory_search port gives the same text as the Python tool, per lookup variant.
// The fixture is written by `python -m tests.lookup_parity` (memory-agent/tests).
import { afterAll, describe, expect, it } from "vitest";
import fixture from "./fixtures/lookup_parity.json";
import { lookupText, setEmbedder, V2, type LookupConfig } from "@/memory/lookup";
import { MemoryStore, type StoreDict } from "@/memory/store";
import { callTool } from "@/memory/tools";

function letterEmbedder(texts: string[]): number[][] {
  return texts.map((text) => {
    const counts = new Array(26).fill(0);
    for (const ch of text.toLowerCase()) if (ch >= "a" && ch <= "z") counts[ch.charCodeAt(0) - 97] += 1;
    const norm = Math.sqrt(counts.reduce((s, c) => s + c * c, 0)) || 1;
    return counts.map((c) => c / norm);
  });
}

describe("lookup parity with the Python tool", () => {
  setEmbedder(letterEmbedder);
  afterAll(() => setEmbedder(null));
  const configs = fixture.configs as unknown as Record<string, LookupConfig>;
  for (const c of fixture.cases) {
    it(`${c.variant}: "${c.query}"`, () => {
      const store = MemoryStore.fromDict(fixture.store as unknown as StoreDict);
      expect(lookupText(store, c.query, configs[c.variant])).toBe(c.output);
    });
  }

  it("V2 matches the Python v2 config", () => {
    expect(V2).toEqual(configs["v2"]);
  });

  it("the tool uses the store's lookup, original by default", () => {
    const store = MemoryStore.fromDict(fixture.store as unknown as StoreDict);
    const call = { name: "memory_search", arguments: { query: "work" }, id: "" };
    expect(callTool(store, call, "2026-04-01").output).toBe("No matching notes.");
    store.lookup = configs["a-stem"];
    expect(callTool(store, call, "2026-04-01").output).toContain("Granite Logistics");
  });
});
