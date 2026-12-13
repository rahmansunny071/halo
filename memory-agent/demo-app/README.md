# Memory agent demo app (L6.1)

A chat app that makes the memory agent's behaviour visible: every save, update (old value kept as
superseded), forget (value erased, leak-checked) and search shows up as a trace under the reply and
in a live memory panel, next to the pinned profile. "Explain" on any reply shows what it read and
wrote and runs counterfactual replays to find which memories actually decided the answer.

Design: [docs/demo-app/DESIGN.md](../docs/demo-app/DESIGN.md).

```bash
npm install
npm run dev      # http://localhost:8080 (use --host 127.0.0.1 if IPv6 is unavailable)
npm test         # store parity with memory_agent/store.py + the mock agent lifecycle
npm run build
npm run scenario # the demo script as a pass/fail check (below)
```

## Demo-script test

`src/scenario/` runs the guided demo as an automatic check through the app's own loop, store and
tools. It covers three sessions: save, pin an allergy, update with history, recall the old and
current value, forget with a leak check, then abstain twice and pick around the allergy unprompted.
Questions are asked as the eval asks probes, and the `FINAL:` line is scored with a port of
`memory_agent/scoring.py`. It prints a PASS/FAIL table, writes `scenario-report.json` and exits 1 on
any failure. `../demo-test.sh` wraps it:

```bash
../demo-test.sh                                                   # offline mock (also a vitest)
../demo-test.sh --base-url http://127.0.0.1:8090/v1 --model <id>  # a local server (ondevice/)
../demo-test.sh --base-url <endpoint>/v1 --model <id> --api-key-env <VAR>
```

Results so far are in `../ondevice/results/scenario-*.json`.

## The hosted trained model

Hosting on Lovable, with the model on an HF Inference Endpoint behind the `llm-proxy` edge
function, is described in [LOVABLE.md](LOVABLE.md). In dev, the "Hosted (HF)" preset goes through
the Vite `/hf` proxy (`HF_ENDPOINT_URL`, `HF_TOKEN` in `.env.local`).

### Baseten (on hold)

The Settings preset "Baseten (trained model, L6.2)" calls `/baseten/v1`. The dev server proxies
that path to `BASETEN_BASE_URL` and adds `BASETEN_API_KEY`, both read server-side from `.env.local`
(no `VITE_` prefix), so the key never reaches the browser. The deployment itself is in
`../serving/baseten/` and is on hold.

- Stack: Vite + React + TypeScript + Tailwind + shadcn/ui (Lovable-compatible; this folder can be
  pushed to the Lovable-synced `memory-agent-demo` repo as is).
- `src/memory/`: TypeScript port of `memory_agent/{store,tools,text}.py` and the episode prompts.
  The store's JSON is the same as `MemoryStore.to_dict()`, so Export/Import moves stores between
  the app, `mcp_server.py` and eval runs.
- `src/agent/`: the tool loop (8 model turns max, as in training), the offline mock model, the
  OpenAI-compatible client and the explanation code.
- Model: the mock is the default and needs no key. Settings switch to any OpenAI-compatible
  endpoint (local llama.cpp / LM Studio / Ollama, Nebius, OpenRouter, Baseten). Keys stay in the
  browser's localStorage; `.env.local` with `VITE_LLM_*` (see `.env.example`) can set dev defaults.
  Never commit keys.
