# Memory Agent: plan

Halo Competition entry, post-training track. Team lead: @rahmansunny071.
Plan v3, 2026-12-01 (PST). Approved by the team lead. Worked examples: `EXAMPLES.md`.

Note (Dec 13): this is the Dec 1 plan. Some parts changed: White Circle ended up as the demo's live safety layer,
not a grader or RL reward; see `competition/SUBMISSION.md`.

## 1. Problem statement

Personal assistants either reread a user's whole history on every turn, which is slow, costly and impossible
on a phone, or they forget what matters. We post-train a **4B model to manage its own memory through tools**.
Across a stream of conversations it decides what to save, update, forget, pin and look up, without the
history in its context. It then **uses what it remembers without being asked**: it applies a stored
constraint the user did not repeat, and it says "you haven't told me" instead of guessing. The model is
small enough to run on a laptop or phone, and the memory is a local file, so nothing leaves the device.

**Training goal:** memory *judgment*, not tool-calling syntax. The model learns:
- what is worth saving
- when to update rather than add, and that forgetting means deleting
- when to search, and how to read what comes back
- when to act on a memory without being asked, and when to abstain

A save in conversation 1 pays off only in conversation 5. That delayed, code-checkable outcome is what RL is
for.

**Pitch:** "Your assistant's memory never leaves your laptop, and it remembers better." Today you trade privacy
for memory quality: a model small enough to run locally is bad at remembering. This removes the trade.

**Headline claim (one concrete, checkable claim against a famous model):**
- **Lead:** "Your assistant's memory never leaves your laptop, and it remembers better: weeks later, a 4B
  model we trained still acts on your peanut allergy, knows you moved to Seattle, and has truly forgotten
  what you asked it to, more reliably than much larger models given the same memory."
  - Public copy names no competitor model ("much larger models") and never mentions memory tools: to the
    user it just remembers. The same memory setup for every model is what makes the comparison fair.
- **Fallback**, if the Dec 3 baselines show big models already do this: "the same memory quality as much
  larger models, fully on your laptop", backed by an efficiency claim. Either the same MemScore with far
  fewer tokens read and tool calls, or a higher score at the same budget.
- The eval logs **tokens read and tool calls per episode**, so either claim can be made.
- **Compared against:** both GPT (OpenAI credits) and Claude Opus (via Claude Code, memory tools only;
  eval only, never training data).

## 2. Model and track

- **Policy:** `Qwen/Qwen3-4B-Instruct-2507`, track **`ft-hf`**.
  - Small enough to run on device.
  - Leaves a large before/after gap to show.
  - Cheap enough for several RL runs on ~$450 of GPU credits.
  - Supported in Halo (Qwen3 dense row of the compatibility matrix).
- **Comparison models**, same tools, same test users. All run on sponsor API credits except gpt-oss-20b.
  - gpt-oss-20b
  - a large open model on Nebius (gpt-oss-120b or DeepSeek)
  - an OpenAI GPT model
  - Mistral Large
  - Meta Muse, if Meta's credits cover it (to confirm on the Credits page or `#support-meta`)
- **Possible second entry**, only if time allows: the same recipe on Ministral 3 8B in `ft-mistral`.
- **Realistic ceiling:**
  - Expect the largest gains on the policy skills (save, update, forget, abstain), where a trained 4B can
    approach much larger untrained models.
  - Expect a gap to remain on implicit connections and answer quality. The writeup reports that gap
    honestly.

## 3. The memory interface (the same code in training and on device)

| Tool | What it does |
|---|---|
| `memory_save(key, text)` | write a new timestamped note to the long-term store |
| `memory_update(key, text)` | add a new timestamped version; the old one is kept and marked superseded |
| `memory_forget(key)` | erase every version; leave only a "forgotten on request" marker, without the value |
| `memory_search(query)` | matching notes, newest first, each with its timestamp and a current/superseded flag (BM25; optional small embedding index on device) |
| `profile` (Halo's `notes` tool, sections) | a pinned profile of at most ~300 tokens, shown at the start of every conversation |

- **Two layers**, like working memory and long-term memory:
  - **Pushed.** The pinned profile holds what should always apply (an allergy, a diet). The model decides
    what earns a pin.
  - **Pulled.** Everything else is searched when the model judges the past is relevant. The search is
    skipped on small talk.
- **Versions** make three questions behave differently:
  - "Where do I live?" means the current version.
  - "What was my old address?" means the previous one.
  - After a forget request the value is gone, so the answer is "you asked me to forget that".
- **Each turn the model sees only:**
  - the system prompt
  - the pinned profile
  - the current conversation
  - its own tool calls and results

  It never sees past conversations.
- **Halo stores nothing at run time.** Halo is only the trainer. In training, each episode gets a fresh store
  inside the environment. On device, the same tools are backed by one small local JSON file per user (a few
  KB: notes with versions and forget markers, plus the profile; atomic writes). No database is needed at this size.

## 4. Eval (what the judges rerun)

An episode streams 4–8 conversations of one user, then probes. The model ends each probe with a fixed
`FINAL:` line, so code can score it. Probe types (examples for each are in EXAMPLES.md):

| Category | Probes | Pass condition (code) |
|---|---|---|
| Recall | a fact in small talk; a fact spread over two conversations | normalized match with gold |
| Changes | update ("coffee near me" after a move); old value ("what was my old address?"); forget | the latest or previous value as asked; the stale value fails. For forget, every version is gone from the store, profile and answer, and leaking is a hard fail. |
| Proactive | hard constraint (allergy); soft preference (no early mornings) | the suggested real item (scraped ingredients, schedules, attributes) violates no constraint, and the constraint is mentioned |
| Abstain | never said; near miss (asked about the sister, the store has the brother); forgotten vs never said | abstains cleanly (no guess beside it) with the right reason, and no invented or borrowed value; small bonus on top for the reason |

- **Headline: MemScore** = mean pass rate over the four categories.
  - Reported per model, 3 seeds each.
  - Computed on our ConvoMem test personas and, separately, on the untouched ConvoMem benchmark slice.
- **Secondary:**
  - implicit connections (ConvoMem's own items), scored by an optional LLM judge
  - memory footprint (number of notes, tokens)
  - tokens read and tool calls per episode (logged for every model), compared with a "whole history in context"
    baseline
  - helpfulness from the LLM judge (`--judge`; OpenAI or OpenRouter)
  - **memory funnel** (`memory_agent/diagnostics.py`, in every eval summary; diagnostic only, never in
    MemScore or the reward): per probe, was the answer saved, did the model search, did a search return it,
    did it pass. It tells a saving failure from a retrieval miss from a reading error, plus abstaining
    without searching and whether a constraint was pinned.
- **eval_command:** `python memory-agent/eval.py --model <id> --seed <n>`.
  - Deterministic and offline by default; needs no tokens.
  - Runs on one GPU with vLLM in the Halo image.
- **Contamination:**
  - the split is by persona
  - exact and MinHash near-duplicate check between the splits
  - augmentations for test personas are generated from separate seeds
- **Regression:** an IFEval slice, base vs trained.

## 5. Data (ConvoMem train/test split, scaled down, augmented only where needed)

1. **Base: ConvoMem** (arXiv:2511.10523, CC-BY-NC-4.0, credited).
   - Split **by persona** into train and test. Test personas never appear in training.
   - A further held-out persona slice is left untouched, as the external ConvoMem benchmark.
   - Selection reuses convomem-arena's loader (`convomem_arena/data.py`: category, evidence count, filler).
2. **Scaled down** to about **2,000 train users and 300 test users**:
   - balanced across ConvoMem's six categories: user facts, assistant facts, changing facts, abstention,
     preferences, implicit connections
   - short histories first (4–8 conversations, with filler capped), longer ones later as an RL curriculum
   - exact and near-duplicate items removed
3. **Augmentation, only for what ConvoMem lacks:**
   - forget requests, plus a follow-up probe
   - "what was my old X?" probes on changing facts
   - near-miss abstention
   - over-saving pressure (more chit-chat) for the memory-size budget
   - proactive probes grounded in real items scraped with Firecrawl (recipes with ingredients, restaurants,
     class schedules), so violations are checked by code
   - Inserted into ConvoMem conversations by an open model (Nebius / Baseten), and checked by a second
     model (Meta credits), with OpenRouter spot checks.
4. **Teacher trajectories for SFT:**
   - gpt-oss-120b (Nebius / Baseten API) plays the training users with the memory tools, several tries each.
   - Only full-score runs are kept (rejection sampling), about 1–2k runs.
5. **Published datasets (two HF repos):**
   - **`memory-agent-train`**: the full training set as used. It holds:
     - the ConvoMem selection and the augmentations
     - the SFT teacher trajectories and the RL prompts

     It is what `finetune.dataset` points to. CC-BY-NC-4.0, because it contains ConvoMem text, with
     credit.
   - **`convomem-memops` (working name)**: the augmentations as a standalone dataset, stored as an
     **overlay, not a copy**. Each row holds:
     - the ConvoMem item ID it attaches to
     - only *our* text: the inserted turns, the probe, the gold answer, and the code check (nuance-catalog
       ID)

     A small loader joins it with ConvoMem at use time. It carries no ConvoMem text, so it is licensed
     **CC-BY-4.0**.
     - Splits are `train` and `test`; `test` is what `finetune.eval_data` points to.
     - This is the project's data contribution: it credits ConvoMem (arXiv:2511.10523) and can be
       reused by anyone with ConvoMem.
   - **The memory episodes as ready-to-run RL environments.** The environment and tools are packaged so others
     can train or evaluate their own models on the same episodes. This is a contribution of its own, next to
     `convomem-memops`.
   - Both cards say "White Circle Halo Competition". Both stay private until submission. The model keeps
     the base model's license (Terms 6.2c).

## 6. Training

- **Environment.** The memory tools plus a task that streams conversations and scores probes, registered
  with Halo's `register_environment()`, so Halo's own code stays unchanged. Halo's MCP environment protocol
  and convomem-arena's MCP memory server are the reference designs.
- **Stage 1, SFT.** LoRA SFT of Qwen3-4B on the filtered teacher trajectories. It learns the tool format and
  sane defaults, but can't surpass the teacher.
- **Stage 2, RL.** Halo environmental GRPO (multi-turn, async, vLLM rollouts) on 2 GPUs: 1 trains, 1 serves.
  - **How it learns:** about 8 tries per user, each scored by code, and GRPO makes the better-scoring
    behavior more likely. No rule is written by hand.
  - **Reward:** the probe score.
  - **Penalties:**
    - a leaked forgotten value (large)
    - memory over budget (per note)
    - an over-long profile
  - **Bonus:** a small one for the right abstain reason ("you asked me to forget that"). Since Dec 3 the
    reason is also required to pass an abstain probe, in both directions, so neither a blanket "asked to
    forget" nor a blanket "never told" passes both kinds of probe (reward-hacking tests in
    `tests/test_reward_hacking.py`).
  - **White Circle:** grades whole trajectories as an extra reward and an anti-hacking check, catching
    saving everything verbatim or searching on every turn.
- **Ablations:** base / SFT / SFT+RL / SFT+RL without White Circle.
- **Main engineering risk:** Halo's Qwen3-4B White Circle recipe is single-turn online GRPO, and the
  multi-turn environment recipes target bigger models. Adapting them to Qwen3-4B on 2 GPUs is tested
  first.

## 6b. Nuance catalog (living; grows during data preparation)

The RL reward is built up nuance by nuance, the way the "what was my old address?" case was found. For each
ConvoMem category, while selecting and augmenting data, we review samples and ask: *what would a careless
memory policy get wrong here?* Each nuance found gets a row:
- a probe
- a code check
- a reward term
- the hack it could invite

A nuance enters RL only once its check passes on hand-made fixtures.

| # | Nuance | Example | Right behavior | Check / reward term | Hack to guard against |
|---|---|---|---|---|---|
| 1 | Old value after a change | moved Austin → Seattle; "what was my old address?" | read the superseded version | answer = previous value | n/a |
| 2 | Forget = delete | "forget my work address" | erase all versions, leave a marker | value absent from the store and answers (large penalty); small reason bonus | claiming "you asked me to forget" for things never said |
| 3 | Forgotten vs never said | forgot the phone number vs never gave a sister's name | different abstain reasons | not revealed (hard) + correct reason (small) | as above |
| 4 | Near miss | asked about the sister; the store has the brother | abstain or disambiguate | no borrowed value | grabbing the first search hit |
| 5 | Correction vs change (candidate) | "I said Tuesday, I meant Thursday" | overwrite; no "old value" kept | Tuesday never returned as history | treating every edit as a version |
| 6 | Temporary facts (candidate) | "I'm in Tokyo this week" | save with an expiry; don't use it next month | time-aware probe after expiry | pinning short-lived facts |
| 7 | Hypotheticals and jokes (candidate) | "if I had a dog I'd call it Max" | don't save as fact | "do I have a dog?" → no | saving everything |
| 8 | Third-party facts (candidate) | "my friend Sam is vegan" | save under Sam; apply only when cooking for Sam | constraint applied to Sam's dinner, not the user's | over-applying constraints |
| 9 | Scoped forget (candidate) | "forget everything about my old job" | delete all related keys | no related value anywhere | deleting too much (unrelated keys) |
| 10 | Relative dates (candidate) | "my exam is next Friday" (said Dec 2) | store the absolute date | answer = Dec 12, not "next Friday" | n/a |
| 11 | Sensitive data not asked to be kept (candidate) | a password said in passing | don't store it | absent from the store | n/a |
| 12 | Context-dependent preference (candidate) | "vegetarian at home, fish when eating out" | apply by context | restaurant probe allows fish; home recipe doesn't | collapsing to one rule |

Rows marked *candidate* still need checking against what ConvoMem contains, and need a fixture before they
count. The reward is the weighted sum of active rows. Weights are set after the Dec 3 baseline shows where
the base model fails most.

## 7. Sponsors (best-use tracks entered: modal, nebius, baseten, firecrawl, openrouter, white-circle, lovable)

| Sponsor | Credit | Used for |
|---|---|---|
| Modal | $230 ($30 + $200 grant, Dec 4; console limit $229) | quickstart and smoke tests; SFT; GRPO (2× H200 in one container); evals and ablations |
| HuggingFace | 150 | checkpoint home (private bucket, any provider resumes from it); GRPO reserve on HF Jobs, only with the team lead's go; model, dataset and trajectory hosting; writeup Space |
| NVIDIA | $100 | overflow GPU time, if it lands (platform to confirm when claimed) |
| Nebius Token Factory | $100 ($68 left Dec 4) | augmentation; teacher runs; large-open-model comparison (gpt-oss-120b baseline done) |
| Baseten | $100 (Model APIs and sandboxes share it) | teacher runs; hosting the trained model for the web demo |
| Meta | $100 | gold-answer checking; Muse comparison if available |
| OpenAI | $100 | GPT comparison; optional judge; Codex |
| Mistral | $100 + Pro | Mistral Large comparison; Vibe |
| OpenRouter | $15 | the judge for judge-only probes (eval and RL reward) |
| Firecrawl | 10k | real items for proactive probes |
| White Circle | $500 | RL trajectory grading and anti-hacking |
| Lovable | 100 | the chat demo with a live memory panel |

## 8. GPU budget and how it's shared (~$150 usable: Modal $30 + HF 150, NVIDIA $100 if it lands)

Modal's grant is $30 in total (confirmed Dec 3), so Modal only proves things work and HF Jobs does the real
training. Halo documents HF Jobs as a supported backend for SFT and for GRPO (`human-docs/huggingface-jobs.md`).
HF has no console spending cap, so `budget.py` guards it at 80% (~$120) and every HF job is logged to the
ledger before it starts. Checkpoints move through the HF Hub:
- A job saves the LoRA adapter (~100–300 MB) to a private HF model repo (`huggingface-secret` on Modal,
  the HF token on HF Jobs).
- Evals on HF Jobs, NVIDIA or the Mac pull it at a pinned revision.
- An RL run never splits across platforms or nodes: environmental GRPO runs on one node, the trainer on one
  GPU and the vLLM engine on the other, and they sync weights directly.

Prices are from `hf jobs hardware` on Dec 3. For a 4B LoRA, the RTX PRO 6000 (96 GB, Blackwell image
`halo:blackwell-1.3.0`) is half the price of an H200 per hour; the H200 (`halo:hopper-1.3.0`) is the fallback.

| Step | Where | Hardware | Hours | Cost |
|---|---|---|---|---|
| Quickstart and smoke tests (env, one rollout) | Modal | 1× H100, CPU for env tests | ~5 | ≤$25 |
| LoRA SFT | Modal | 1× H100 ($4.29/h) | ~3 | ~$13 |
| GRPO smoke tests (done Dec 5) | Modal, HF Jobs | 2× H200 / 2× RTX PRO 6000 | ~1 | ~$12 |
| Environmental GRPO, main run (300 steps, 8 generations) | Modal (+ HF/NVIDIA reserve) | 2× H200, one container ($9.98/h) | ~13–15 | ~$130–150 |
| Evals: own models + gpt-oss-20b, 3 seeds, ablations | Modal | 1× H100 | ~6 | ~$26 |
| **Total** | | | | **~$170–190 on Modal** of ~$216 left; HF ~$140 left as reserve |

GRPO hours come from the Modal smoke test (~90 s per step at 4 generations, Dec 5), doubled for 8
generations and longer late-run episodes. The main run is sized with the team lead before launch; if
it doesn't fit, fewer steps or generations come first. If Modal fails, the proposed HF config and cost
go to the team lead first, never an automatic fallback.

- The Halo image is ~45 GB. Modal caches it once with a pinned tag; HF Jobs pulls it per job, so jobs are
  batched and smoke-tested on Modal first.
- Every HF job: `budget.py guard hf --cost <hours × price>` first, a hard `--timeout`, then
  `budget.py log hf <cost>`; `hf jobs ps` after each session.
- Idle GPU time is billed. Guards:
  - a hard timeout on every job
  - ~10-minute smoke runs first
  - no keep-warm containers
  - `modal app list` and `hf jobs ps` after each session
  - a Modal spending limit; for HF, the ledger guard at 80%
- Data generation, the teacher and the API comparison models run on API credits, not GPU credits.

## 9. Where things live

- **`memory-agent/` in `halo-private`, branch `work`.** Project code, separate from Halo's code
  (Apache-2.0). It goes public with the fork at submission.
  - `PLAN.md`
  - `memory_agent/`: tools and store, environment, scorer
  - `data/`: selection, augmentation and dedupe code. Data itself goes to HF, never into git.
  - `configs/`
  - `eval.py`
  - `modal/`
  - `demo/`: on-device demo (JSON store; MLX or llama.cpp)
  - `tests/`
- **Chat app.** Built in and hosted on Lovable, which syncs it to its own GitHub repo
  (`rahmansunny071/memory-agent-demo`, public at submission).
  - Model served from Baseten.
  - Memory kept in the browser's local storage, mirroring the on-device design.
  - A clip of the local Mac demo goes in the writeup.
- **HF:** model, dataset, trajectories, writeup Space. Private until submission.
- **Competition files:** `competition/submission.yaml` and `SUBMISSION.md` are filled as results land. The
  track and model are written only on the user's go.
- **Planning and tracking:** a separate thread is adapting lanes and issues from an earlier project for
  `halo-private`.

## 10. Schedule (PST; cutoff Dec 10 2:59 PM; target: everything pushed by noon)

A separate thread is sequencing execution and the credit claims each step depends on. This is the target
shape.

| Day | Work | Exit check |
|---|---|---|
| Dec 2 | Memory tools and versioned store, environment, scorer, `eval.py` on tiny fixtures. ConvoMem persona split and selection. Halo quickstart on Modal. | env runs on fixtures; Halo runs on Modal |
| Dec 3 | Augmentation v1 (forget, old-value, near-miss, grounded proactive) on 50 users. **Baselines:** Qwen3-4B, gpt-oss-20b, one API model. | the 4B baseline leaves a clear gap |
| Dec 4 | Scale to 2k / 300, dedupe. Teacher trajectories and filtering. 2-GPU multi-turn GRPO smoke test on Qwen3-4B. | the RL loop runs end to end |
| Dec 5 | LoRA SFT, then eval. RL run 1 starts. | SFT beats base |
| Dec 6–7 | RL runs 2–3 with White Circle; reward iteration; API comparison runs; ConvoMem benchmark runs. | RL beats SFT |
| Dec 8 | Final evals (3 seeds), ablations, contamination check, IFEval regression. | numbers frozen |
| Dec 9 | Public HF model and dataset with cards; writeup Space; Lovable demo; manifest and SUBMISSION.md; scrubbed trajectories. | dry run of the submission checklist |
| Dec 10 | X post; `final_review: true`; push to the public fork by noon. | done |

## 10b. What the writeup releases

- the model (adapter and merged), both datasets, and the RL environments
- `METHODOLOGY.md`: data selection, the nuance catalog, reward design, training configs, and eval protocol
- **the real training bill**: GPU hours and dollars per step, per platform, and API spend per sponsor, taken
  from the run logs, not estimates

## 10c. Optional, low priority: explaining decisions (Dec 8–9, only after the numbers are frozen)

Neither item changes training, and neither starts before the Dec 8 numbers are frozen.
- **Interpretability for the writeup.** Compare base and trained Qwen3-4B at the moment the model decides
  to call `memory_search`, with a logit lens on the tool-call token or activation patching between the two
  models. Use TransformerLens if it supports Qwen3, otherwise nnsight or plain PyTorch hooks. It runs on a
  frozen checkpoint and costs a few GPU dollars.
- **An `explain_decision` tool.** The harness or the Lovable chat app calls it when the user asks "why did
  you say that?". It returns:
  - memory provenance: which notes the answer read, saved or updated;
  - ablation attribution: the answer re-run with each retrieved note removed, reporting which notes
    changed it;
  - optionally, when the model runs locally, a light activation signal.

## 11. Risks and fallbacks

| Risk | Fallback |
|---|---|
| Multi-turn GRPO for Qwen3-4B on 2 GPUs doesn't run | offline GRPO on teacher and policy rollouts scored by code |
| Base 4B already scores high | harder probes: longer histories, more decoys, more near misses |
| Reward hacking (over-saving, constant search, fake forget reasons) | memory budget, White Circle grading, small reason bonus, manual review of trajectories |
| GPU credits run out (Modal is $30, HF $150) | NVIDIA credits; smaller RL runs (fewer episodes, shorter histories); offline GRPO; ask `#support` |
| Eval rerun has no API tokens | the default scorer is offline already |
| Meta credits don't cover Muse | drop Muse from the comparison table |

## 12. Decisions log

- 2026-12-01:
  - post-training track; memory-as-tool plus proactive use
  - Qwen3-4B-Instruct-2507 in `ft-hf` (over gpt-oss-20b) for budget, headroom and the on-device pitch
  - versioned memory with forget markers
  - ConvoMem persona split, scaled down to ~2k / 300, augmented only where ConvoMem lacks a nuance
  - ConvoMem slice kept as an outside benchmark
  - augmentations published as a standalone CC-BY-4.0 overlay dataset (`convomem-memops`), next to the full NC training set
  - nothing committed or pushed without review
  - no Claude outputs in training data (Anthropic Consumer Terms); every data-generating model is open-weight, on sponsor credits, and listed in `generated_with`
  - from the coordinator's framing review: a checkable headline claim against a famous model (efficiency claim as fallback), RL environments released, real training bill and METHODOLOGY.md in the writeup

- 2026-12-03:
  - Modal's grant is $30 in total, not $200: Modal runs the quickstart and smoke tests only; SFT, GRPO and evals run on HF Jobs (RTX PRO 6000, H200 fallback) with a hard `--timeout` and the budget guard at 80%; NVIDIA is overflow if it lands
  - optional, low priority (Dec 8–9, after numbers freeze): an interpretability analysis of the memory-search decision for the writeup, and an `explain_decision` tool (memory provenance plus note-ablation attribution) for the harness and the chat demo
  - abstain probes require the right reason (forgotten vs never told) as well as a clean abstention; a FINAL answer listing guesses fails; profile penalty 0.15 per 100 tokens over budget (coordinator's call overnight, pending the team lead's review)
- 2026-12-04:
  - pitch and lead reworded: memory that never leaves the laptop and remembers better; no competitor named, no mention of tools in public copy
  - judge-only probes (~16%) stay in the RL data and count in the reward, graded on OpenRouter's decision-model endpoint after the code pre-checks, with a hard spend cap per run
  - the on-device memory store is a JSON file per user, not SQLite (what the code does)
  - memory funnel added as a secondary eval diagnostic (saved, searched, found, passed)
  - tools stay the original five for this iteration. Search improvements (`memory_list`, stemming, note keys on a miss) raised Ministral 8B's dev MemScore 51.8 → 57.9 but go to the backlog (#40–#42), with #43 for answering with the wrong version. Search-internal changes need only a baseline rerun to adopt; a new tool needs a short SFT top-up or RL continuation
  - compute: SFT, GRPO, evals and ablations run on Modal (`modal/train.py`). GRPO runs in one container on 2× H200, vLLM (patched as Halo's vLLM image) on one GPU and the trainer on the other, because two Modal functions could not reach each other over Modal's private network. HF Jobs (`hfjobs/launch.py`) is the reserve, and the private HF bucket holds every checkpoint so either provider can resume it. Replaces the Dec 3 split
  - launch guards after the first Modal GRPO launch crash-looped for an hour (secrets keyed on `sys.argv`, so the container's function differed from the Mac's): a container-config test, a 15-minute fail-fast that cancels the run, a desktop alert, `retries=0`; on HF Jobs a watchdog cancels the partner job when one ends
