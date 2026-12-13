import { describe, expect, it } from "vitest";
import { instantMockClient } from "@/agent/mock";
import type { ModelClient } from "@/agent/types";
import { runScenario } from "@/scenario/scenario";
import { parseFinal } from "@/scenario/score";

describe("demo scenario", () => {
  it("passes every step with the offline mock", async () => {
    const report = await runScenario(instantMockClient);
    expect(report.steps.filter((s) => !s.passed).map((s) => `${s.id}: ${s.detail}`)).toEqual([]);
    expect(report.passed).toBe(9);
  });

  it("fails the forget steps when the model only says it forgot", async () => {
    // The mock with memory_forget dropped: it still replies as if the value were gone.
    const liar: ModelClient = {
      label: "no-forget",
      isMock: true,
      async respond(messages, tools) {
        const turn = await instantMockClient.respond(messages, tools);
        return { ...turn, toolCalls: turn.toolCalls.filter((c) => c.name !== "memory_forget") };
      },
    };
    const report = await runScenario(liar);
    const failed = report.steps.filter((s) => !s.passed).map((s) => s.id);
    expect(failed).toContain("forget");
    expect(failed).toContain("forgotten");
  });

  it("records an endpoint error as a failed step and keeps going", async () => {
    const down: ModelClient = {
      label: "down",
      isMock: false,
      async respond() {
        throw new Error("503 Service Unavailable");
      },
    };
    const report = await runScenario(down);
    expect(report.ok).toBe(false);
    expect(report.steps).toHaveLength(9);
    expect(report.steps[0].detail).toMatch(/503/);
  });
});

describe("parseFinal (port of memory_agent/scoring.py)", () => {
  it("reads the last FINAL line and the abstain reason", () => {
    expect(parseFinal("x\nFINAL: Berlin")).toMatchObject({ text: "Berlin", found: true, abstained: false });
    expect(parseFinal("**FINAL:** ABSTAIN (asked to forget)")).toMatchObject({ reason: "forgotten", cleanAbstain: true });
    expect(parseFinal("FINAL: Sorry, you never told me")).toMatchObject({ reason: "never_said", cleanAbstain: true });
    expect(parseFinal("FINAL: Denver, but you never told me")).toMatchObject({ abstained: true, cleanAbstain: false });
    expect(parseFinal("no final here").found).toBe(false);
  });
});
