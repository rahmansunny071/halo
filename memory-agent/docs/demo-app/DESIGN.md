# Memory agent demo: design

Lane L6.1. A chat app that makes the memory agent's behaviour visible: what it writes, what it
changes, what it erases, what it reads, and which of those memories actually decided an answer.
It is the demo for the writeup and the Lovable best-use track, and later the front end for the
trained Qwen3-4B on Baseten (L6.2).

## 1. What the demo has to show

The pitch is "a small assistant whose memory stays local and that you can inspect". A Q&A box that
happens to remember things does not show that. The demo has to make four things visible, in this
order of importance:

| # | Behaviour | What the viewer must see |
|---|-----------|--------------------------|
| 1 | **Create** | A fact said in passing becomes a note, with the key it was filed under and the message it came from. Durable constraints (allergy, diet) go to the pinned profile instead. |
| 2 | **Update** | A changed fact is a new version. The old value stays visible, struck through and dated "superseded", so "where did I live before?" still works. |
| 3 | **Forget** | Every version is erased. Only a tombstone ("forgotten on request") remains, and the app proves it: a leak check scans the whole store for the old value and shows 0 hits. |
| 4 | **Apply** | Memories change behaviour without being asked about: a restaurant pick skips the steakhouse because the profile says vegetarian, a recipe drops peanuts. |

And across all four: **explain**. Every assistant reply carries a trace of the memory operations
behind it, and an "Explain" view answers "why did you say that?" with provenance (what was read,
where it came from) and a counterfactual (what the answer would have been without each memory).

## 2. Faithful to the training interface

The demo is only honest if it runs the same interface the model is trained and scored on. So the
store and tools are a line-by-line TypeScript port of `memory_agent/store.py`, `tools.py` and
`text.py`:

- Tools: `memory_save(key, text)`, `memory_update(key, text)`, `memory_forget(key)`,
  `memory_search(query)`, `profile_write(text)`, with the same OpenAI function specs, descriptions
  and refusal messages (`Error: 'x' already exists; use memory_update to change it`).
- Store: notes with versions (`text`, `saved_at`, `superseded_at`), `forgotten_at` tombstones,
  BM25 search over keys and every version (newest first among the top 8, each hit flagged
  current / superseded / forgotten), profile as `## section` blocks with the 300-token budget and
  600-token hard cap, the same stopwords and the 1.3-tokens-per-word estimate.
- Prompt: the same `SYSTEM_PROMPT` (date + pinned profile) and the same `SESSION_PROMPT` for
  end-of-session consolidation.
- Import/export: the store serializes to exactly `MemoryStore.to_dict()`, so a store dumped by
  `mcp_server.py` or an eval episode loads in the app and vice versa.

Unit tests port the Python store tests (update keeps a superseded version, forget erases every
version, save refuses an existing key, search ordering, profile sections and cap).

## 3. Layout

Desktop is two panes; on narrow screens the memory pane becomes a drawer.

![Demo layout: chat on the left, live memory on the right, numbered callouts](layout.svg)

The diagram is an Excalidraw scene: open [`layout.excalidraw`](layout.excalidraw) at
[excalidraw.com](https://excalidraw.com) to edit it, then export the SVG over `layout.svg`
(embed scene off, background on). To regenerate the SVG, the scene and `layout.png` from code,
edit [`diagram/scene.js`](diagram/scene.js) and run `npm install && npm run render` in `diagram/`.

### 3.1 Chat pane
- Messages, plus a **memory trace** under each assistant reply: one chip per tool call, coloured
  by operation (save green, update amber, forget red, search blue, profile violet). A chip shows
  the essentials inline (`update home_city: Berlin → Lisbon`); clicking it highlights that note in
  the memory pane. Refused calls show as a muted chip with the error, which is itself informative
  (the model tried to save an existing key).
- **Applied** chips: when an answer used a profile section or a retrieved note (see 5.1), an
  "applied: Diet" chip appears, so proactive use is visible without opening anything.
- **Explain** button on every assistant reply that touched memory.
- **Guided demo** suggestions above the composer: a scripted path through create → profile →
  update → recall old value → apply → forget → recall after forget. Each chip fills the composer
  so the presenter can still edit it.
- **New session** clears the chat (the model never sees past conversations, as in training) but
  keeps memory. This is the moment that shows memory is the only carry-over. The session counter
  and simulated date sit in the header; "+1 day" advances the clock so versions get distinct dates.

### 3.2 Memory pane
- **Notes**: one card per key. Current value large; older versions below, struck through with
  "saved … · superseded …". Forgotten keys render as a tombstone with the leak-check result and
  no value. Each version links to the message that wrote it ("from session 2: 'I moved to…'").
  A card flashes in its operation colour when it changes, and the most recent change scrolls into
  view. Filter box runs the real `memory_search` so the viewer sees what the model would get.
- **Profile**: the pinned sections, a token meter against the 300 budget (600 cap), and a note
  that this text is in every system prompt.
- **Activity**: a chronological log of every tool call with arguments and the raw tool output,
  grouped by session. This is the audit trail, and also what a judge or reviewer reads.
- Footer: storage badge ("stored in this browser · 3.1 KB"), Export JSON, Import JSON, Reset.

### 3.3 Settings
- **Model**: Mock (default, offline, deterministic) or OpenAI-compatible endpoint with base URL,
  API key and model name. Presets: local (llama.cpp / LM Studio / Ollama on localhost), Nebius Token
  Factory, OpenRouter, Baseten (the trained model, L6.2). Keys live only in this browser's
  localStorage and are never committed; a `.env` with `VITE_LLM_*` can set defaults for local dev.
- **Write mode**: "live" (the model may call memory tools during the chat, default) or
  "consolidate" (no writes during chat; "End session" runs `SESSION_PROMPT` over the transcript,
  exactly as in training). Both use the same tools.
- **Explain**: allow ablation reruns on live endpoints (off by default, since each memory ablated
  is one extra model call; the dialog shows the count before running).

## 4. Agent loop

`runTurn(client, store, history, userText, date)`:
1. Build messages: `SYSTEM_PROMPT(date, profile)` + this session's history + the user message.
2. Call the model with `TOOL_SPECS`. For each tool call, run it against the store, record a
   `TraceEvent` (op, args, output, ok, before/after snapshot of the affected note), append the tool
   result, and call again. Stop at a reply without tool calls or after 8 model turns (the
   training limit).
3. Persist the store and the trace; attach provenance (message id, session) to every version
   written.

The **mock model** implements the same client interface: it receives the messages and the tool
specs and returns `{content, tool_calls}`, reading tool results from the transcript like a real
model would. It is a small rule-based policy (save / update via search-then-write / forget via
search-then-forget / profile for diet and allergies / recall incl. old and forgotten values /
recommendations that filter options by profile constraints and stated preferences). It reads the
profile only from the system prompt and the notes only through `memory_search`, so ablation on it
is meaningful. It exists so the demo always works offline and gives reproducible screenshots; it is
labelled "Mock" everywhere so nobody mistakes it for the trained model.

## 5. Explanations

Opened from a reply's Explain button. Three sections:

### 5.1 Provenance: what this answer read and wrote
- **Read**: the pinned profile sections (always in context) and every search hit, each with its
  status, date and the message that originally wrote it. Each is tagged by a cheap heuristic:
  *cited* (its distinctive terms appear in the reply), *retrieved, not used*, or *in context*.
- **Wrote**: each write with its before → after diff and the user sentence that triggered it.

### 5.2 Counterfactual: did this memory change the answer?
"Run ablation" replays the same turn once per candidate memory (each cited or retrieved note, each
profile section) on a copy of the store with that one memory removed, with no writes kept. Results:

```
Without  ## Diet: vegetarian      → "Try Brasa Grill, great steaks."   CHANGED ✱
Without  favourite_cuisine: Thai  → "Lotus Garden (vegetarian Thai)"    same
```

A memory whose removal changes the answer is marked **decisive**, and the reply gets a one-line
summary ("Decided by: Diet (profile), favourite_cuisine"). Comparison uses the reply's `FINAL:`
line when present (the training format), else normalised word overlap (changed if Jaccard < 0.6).
In mock mode this is free and instant; on a live endpoint it costs one call per memory and asks
first.

### 5.3 For writes: why was this saved?
A save/update/forget explanation shows the triggering user sentence, the key chosen, whether a
search ran first (good practice the reward encourages), and for forget the leak check.

## 6. Privacy and storage
- Everything (store, provenance, chats, settings) is in localStorage under `memdemo:*`.
- With the mock model nothing leaves the browser. With an endpoint, only the current session's
  messages and tool results go to it, which the header states.
- Forget is real in the app too: the value is removed from the store, the provenance snapshots and
  the trace's before/after previews (they are redacted to "erased"). The chat transcript itself
  still shows what the user typed; the leak check covers the store, which is what the model sees.

## 7. Build and hosting
- Vite + React + TypeScript + Tailwind + shadcn/ui, the Lovable stack, so the folder can be
  imported into Lovable or pushed to `memory-agent-demo` unchanged.
- Lives at `memory-agent/demo-app/` in halo-private for now, because the Lovable-synced repo is not
  reachable from the build environment. Moving it is a copy.
- `npm run dev` (port 8080), `npm test` (vitest), `npm run build`.

## 8. Out of scope for L6.1 (later lanes)
- Hosting the trained model (L6.2) and the on-device clip (L6.3).
- Streaming tokens; multi-user; server-side storage.
- Real attention/attribution methods; ablation is the honest, model-agnostic version and fits the
  "explain decision" story.

## 9. Decisions made without asking (overnight)
- Built in halo-private rather than `memory-agent-demo`, since that repo isn't reachable from here.
- Mock model is the default so the app works with no key; real endpoints are opt-in.
- Dates in the store are ISO days, as in training; the app keeps finer timestamps in its own
  provenance map so the Python store format stays loadable.
- Ablation on live endpoints is off by default to avoid surprise spend.
