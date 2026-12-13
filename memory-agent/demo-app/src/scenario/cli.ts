// npm run scenario -- [--base-url URL --model ID --api-key-env VAR] [--out report.json]
// With no base URL the offline mock answers, so the check runs anywhere with no key. Exits 1 when a
// step fails. Flags fall back to SCENARIO_BASE_URL, SCENARIO_MODEL and SCENARIO_API_KEY_ENV.

import { writeFileSync } from "node:fs";
import { instantMockClient } from "@/agent/mock";
import { openAIClient } from "@/agent/openai";
import { runScenario, type StepResult } from "./scenario";

function flag(name: string, env: string): string | undefined {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 ? process.argv[i + 1] : process.env[env] || undefined;
}

const baseUrl = flag("base-url", "SCENARIO_BASE_URL");
const model = flag("model", "SCENARIO_MODEL") ?? "";
const keyEnv = flag("api-key-env", "SCENARIO_API_KEY_ENV");
const out = flag("out", "SCENARIO_OUT") ?? "scenario-report.json";
const startDate = flag("start-date", "SCENARIO_START_DATE");
if (keyEnv && !process.env[keyEnv]) {
  console.error(`--api-key-env ${keyEnv}: that variable is not set`);
  process.exit(2);
}

const client = baseUrl
  ? openAIClient({ baseUrl, model, apiKey: keyEnv ? process.env[keyEnv]! : "", temperature: 0 })
  : instantMockClient;
console.log(`scenario against ${baseUrl ? `${baseUrl} (${model || "default model"})` : "the offline mock"}\n`);

const row = (r: StepResult) =>
  `${r.passed ? "PASS" : "FAIL"}  s${r.session} ${r.id.padEnd(15)} ${(r.ops.join(",") || "-").padEnd(40)} ${String(r.ms).padStart(6)} ms  ${r.detail}`;
const report = await runScenario(client, { startDate, onStep: (r) => console.log(row(r)) });
writeFileSync(out, JSON.stringify({ baseUrl: baseUrl ?? null, ...report, model: model || report.model }, null, 2));
console.log(`\n${report.passed}/${report.total} steps passed; report: ${out}`);
process.exit(report.ok ? 0 : 1);
