# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Links

Everything is open and linked: the code on the public fork, the models, datasets and agent trajectories on Hugging
Face, the writeup, the X post and the live demo.

| what | where | status |
|---|---|---|
| model | [Sajjadur/Qwen3-4B-Memento](https://huggingface.co/Sajjadur/Qwen3-4B-Memento) | PUBLIC (Dec 13) |
| fallback model (SFT stage) | [Sajjadur/Qwen3-4B-Memento-SFT](https://huggingface.co/Sajjadur/Qwen3-4B-Memento-SFT) | PUBLIC (Dec 13) |
| training data | [Sajjadur/memento-train](https://huggingface.co/datasets/Sajjadur/memento-train) | PUBLIC (Dec 13) |
| test data | [Sajjadur/convomem-memops](https://huggingface.co/datasets/Sajjadur/convomem-memops) | PUBLIC (Dec 13) |
| outside eval sets | [Sajjadur/memento-external-evals](https://huggingface.co/datasets/Sajjadur/memento-external-evals) | PUBLIC (Dec 13) |
| code | [rahmansunny071/halo, branch memento-submission](https://github.com/rahmansunny071/halo/tree/memento-submission) | PUBLIC (Dec 13) |
| agent trajectories | [Sajjadur/Qwen3-4B-Memento-trajectories](https://huggingface.co/datasets/Sajjadur/Qwen3-4B-Memento-trajectories) | PUBLIC (Dec 13) |
| writeup | [Sajjadur/Qwen3-4B-Memento (HF Space)](https://huggingface.co/spaces/Sajjadur/Qwen3-4B-Memento) | PUBLIC (Dec 13) |
| X post | [x.com/subZero_saj/status/2132230341553496226](https://x.com/subZero_saj/status/2132230341553496226) | PUBLIC (Dec 13) |
| live demo | [memento-agent.lovable.app](https://memento-agent.lovable.app/) | LINKED |

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: Modal, Nebius, OpenRouter, Firecrawl, Lovable, White Circle, Baseten (see Platforms used)
- Team lead: @rahmansunny071
- Branch of the public fork that holds the final code: [memento-submission](https://github.com/rahmansunny071/halo/tree/memento-submission)

## What changed and why

Qwen3-4B-Memento is Qwen3-4B-Instruct-2507 post-trained with Halo to keep a long-term memory through five tools
(`memory_save`, `memory_update`, `memory_forget`, `memory_search`, `profile_write`) across many chat sessions and
answer later questions from it: recall, updated facts, deletions, proactive constraints, and abstaining when it was
never told. Stage 1 is LoRA SFT (`memory-agent/sft/sft-memory-v3.yaml`) on teacher trajectories from gpt-oss-120b
and Mistral Large 3 plus self-distilled general rows. Stage 2 is 75 steps of multi-turn GRPO
(`memory-agent/grpo/grpo-rl-v2.yaml`) in a Halo environment (`memory-agent/memory_agent/halo_env.py`) with a
per-category reward from code checks and an OpenRouter judge. Everything lives in the evaluator folder
`memory-agent/` on top of `base_commit`.

Weights (`finetune.checkpoint`): [Sajjadur/Qwen3-4B-Memento](https://huggingface.co/Sajjadur/Qwen3-4B-Memento), merged weights after GRPO
(public). Fallback: `Sajjadur/Qwen3-4B-Memento-SFT` (the SFT stage only).

## Result

Headline (`result`): judged MemScore (end-to-end, points 0-100), base Qwen3-4B-Instruct-2507 39.6 vs
Qwen3-4B-Memento 72.4, mean of 3 eval seeds. Code-only MemScore on the same runs: 42.6 vs 78.3. Conditions: `result.conditions` (test split, 300 episodes, the final memory
tools and system prompt, temperature 0, 3 eval seeds; training seed 42).

## Leaderboard: end-to-end and action correctness

Two metrics on the same runs: test split (300 episodes), the final memory tools and system prompt, temperature 0, mean ± sd over 3
eval seeds (Muse 2).
- **MemScore** is end to end: the answer plus code checks of the memory file.
- **Action correctness** is the mean of five per-type rates, each weighted equally, against each probe's gold
  actions: store, overwrite on update, delete on forget, not storing a secret, and search. It reads the end state,
  so equivalent actions count the same (an update done as forget + save, a fact pinned to the profile). The
  micro-F1 over all calls, with precision and recall, is in `memory-agent/reports/toolmetrics/`. Rules:
  `memory-agent/memory_agent/toolmetrics.py`.
- **Eval $ per 1k episodes** is the cost of running each model on the eval, judge included (under $0.05 per 1k).
  Training costs are left out of the comparison.

| rank | tier | model | MemScore judged | MemScore code | action correctness | eval $ per 1k episodes |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 1 | GLM 5.4 | 76.6 ± 0.9 | 79.9 ± 0.6 | 92.6 ± 0.5 | $72 |
| **2** | 1 | **Qwen3-4B-Memento** | **72.4 ± 0.2** | **78.3 ± 0.3** | 84.7 ± 0.5 | $0\* |
| 3 | 2 | Qwen3-4B-Memento-SFT | 71.4 ± 0.4 | 77.6 ± 0.3 | 84.4 ± 0.2 | $0\* |
| 4 | 3 | gpt-5-mini | 66.1 ± 0.6 | 71.9 ± 0.9 | 89.3 ± 0.7 | $28 |
| 5 | 3 | GPT-6 Luna | 61.3 ± 0.7 | 65.4 ± 0.2 | 86.8 ± 0.2 | $4.80 |
| 6 | 3 | Earlier SFT (smaller data) | 60.1 ± 0.3 | 67.3 ± 0.2 | 79.2 ± 0.1 | $0\* |
| 7 | 4 | gpt-oss-120b | 60.7 ± 0.2 | 64.6 ± 0.3 | 85.9 ± 0.7 | $11.50 |
| 8 | 4 | Ministral 3 8B | 57.5 ± 0.8 | 59.9 ± 0.7 | 70.9 ± 0.7 | $0\* |
| 9 | 5 | gpt-oss-20b | 39.6 ± 0.8 | 40.5 ± 0.7 | 66.8 ± 1.0 | $0\* |
| 10 | 5 | Qwen3-4B-Instruct-2507 (base) | 39.6 ± 0.4 | 42.6 ± 0.3 | 60.7 ± 0.5 | $0\* |
| 11 | 6 | Muse Spark 1.3 | 36.2 ± 0.1 | 36.3 ± 0.3 | 66.4 ± 1.1 | $106 |
| — | — | Qwen3-4B-Memento with model-ranked search† (not ranked) | 69.1 ± 0.2 | 74.5 ± 0.2 | 85.4 ± 0.3 | $0\* |

Models are ranked in Pareto tiers on judged MemScore and cost per 1,000 episodes. Tier 1 is every model that no other model beats on both at once (at least as good on one, better on the other); remove it, and tier 2 is the frontier of what is left, and so on. Inside a tier, higher action correctness ranks first.

\* Open models that fit a 32–48 GB Mac are costed at $0: run on your own laptop there is no per-conversation bill. gpt-oss-120b and GLM 5.4 don't fit, so they keep their metered costs. We measured this for the 4B models (MLX on a 48 GB Mac: ~4.8 GB of memory, ~90 tokens/s); gpt-oss-20b (~13 GB in MXFP4) and Ministral 3 8B fit the same machine by their published weight sizes, but we did not time them there. On rented GPUs the same evals cost $1.70–$8 per 1,000 episodes for the 4B models, $4.50 for gpt-oss-20b and $4.30 for Ministral 3 8B.

† memory_search results ranked by memento itself instead of our lookup; not the submitted setup. Paired against the submitted memory search on the same 900 episodes: −3.3 judged (95% CI −4.8 to −2.0). Recall rises slightly (53.8 → 54.6) and abstain too (95.7 → 97.0), but update (86.1 → 77.7) and forget (84.1 → 75.9) fall, because memento's ranking drops the old-value notes and the "forgotten on request" markers those answers depend on.

The other costs: API rows are the ledger's cost per seed at list price ÷ 0.3 (each seed is 300 episodes); gpt-oss-120b is the Modal GPU meter per seed (1× H200) ÷ 0.3.

Records: `memory-agent/reports/costs/`.

**Reading it:**
- Training lifts action correctness from 60.7 (base) to 84.7.
- Memento leads every model but GLM 5.4 on MemScore, yet four models act more cleanly: GLM 5.4, gpt-5-mini, GPT-6
  Luna and gpt-oss-120b. The breakdown (`memory-agent/reports/toolmetrics/`) shows where Memento trails GLM 5.4:
  - Updates that leave a single current value: 60% vs 80%.
  - Forgets that remove the value completely: 75% vs 99%.
- RL changed the answers more than the calls: Memento 84.7 vs its SFT stage 84.4.

## Generalization (outside sets)

Qwen3-4B-Memento against its base on two outside benchmarks it was never trained on. Both use the same harness as
MemScore (the final memory tools and system prompt, vLLM in Halo's image), seed 0, judge on, one HF Jobs A100 each (base 51 min,
Qwen3-4B-Memento 55 min):
`bash memory-agent/run_eval.sh --model <hf id> --seed 0 --suite external --judge auto`. The suite scores
LongMemEval-100 (stratified from LongMemEval-S, MIT), LoCoMo-10 (CC BY-NC 4.0) and a forget slice of each, and it
leaves out the 27 probes (9 forget items) that failed the no-memory leak check (`excluded_probes.json`). The files
come from `EXTERNAL_DATASET_REPO` (Sajjadur/memento-external-evals, public) or `--data-dir`.
Both sets pass the contamination check against the train split. MemScore stays the headline, and this suite is
not part of `eval_command`.

| | base | Qwen3-4B-Memento |
|---|---:|---:|
| LongMemEval-100 overall | 22.0 | **38.0** |
| &nbsp; single-session-user (13) | 15.4 | 69.2 |
| &nbsp; knowledge-update (15) | 40.0 | 60.0 |
| &nbsp; multi-session (24) | 4.2 | 20.8 |
| &nbsp; temporal-reasoning (25) | 8.0 | 20.0 |
| &nbsp; single-session-assistant (11) | 54.5 | 54.5 |
| &nbsp; abstention (6) | 83.3 | 66.7 |
| &nbsp; single-session-preference (6) | 0.0 | 0.0 |
| LoCoMo cat 1-4 accuracy / token F1 | 21.0 / 19.2 | **29.9 / 25.8** |
| LoCoMo adversarial | 84.1 | 64.3 |
| forget / leak / control, LongMemEval (40) | 0 / 0 / 17.5 | 10.0 / 2.5 / 35.0 |
| forget / leak / control, LoCoMo (53) | 0 / 0 / 17.0 | 1.9 / 0 / 34.0 |

Qwen3-4B-Memento recalls more on both outside sets (+16 points on LongMemEval, +9 on LoCoMo). It answers more often, so it
loses ground on LoCoMo's adversarial probes, which reward declining to answer (84.1 to 64.3). Forgetting barely
carries over: a natural "please forget X" in outside text seldom leads to a `memory_forget` call.

**How hard these sets are.** Both are known to be hard for much larger models, and Qwen3-4B-Memento meets them through
32k-token turns and its notes, never the whole history at once.
- *LongMemEval-S* (Wu et al., 2024): each question sits behind about 50 sessions and 115k tokens of history, half
  of it unrelated chat (ShareGPT, UltraChat). The paper reports these accuracies when the model reads the whole
  history in context (its Figure 3b): GPT-4o 60.6, Llama 3.1 70B 33.4, Llama 3.1 8B 45.4 and Phi-3.5-mini (4B) 34.2.
  Given only the sessions that hold the evidence, the same models score 66 to 87. Qwen3-4B-Memento's 38.0 (base 22.0) is in
  the band of the open 4-70B models.
- *LoCoMo* (Maharana et al., 2024): about 300 turns over 19 sessions per conversation. Paper Table 2, F1:
  human 87.9 overall, GPT-4-turbo 32.1 (4k context), and GPT-3.5-turbo-16k 37.8 at its full 16k. On the four
  answerable categories GPT-4-turbo scores 10 to 25 and humans 75 to 95. Qwen3-4B-Memento's token F1 there is 25.8 (base
  19.2).

These are rough comparisons only: the papers use other judges, prompts and context sizes, and our LongMemEval-100
is a stratified sample that weighs the hard types (temporal 25, multi-session 24) more than the full set.

Earlier models, **old setting** (the original memory search and an earlier system prompt), 1 seed, judged; for reference only, not comparable
with the table above:

| | base | Earlier SFT (smaller data) | Earlier GRPO run (300 steps) |
|---|---:|---:|---:|
| LongMemEval-100 overall | 9.0 | 31.0 | 31.0 |
| LoCoMo cat 1-4 accuracy / token F1 | 3.6 / 3.8 | 18.5 / 17.3 | 16.0 / 15.1 |
| LoCoMo adversarial | 98.9 | 88.1 | 87.0 |
| forget / leak / control, LoCoMo (53) | 0 / 0 / 1.9 | 0 / 0 / 28.3 | 0 / 0 / 15.1 |
| forget / leak / control, LongMemEval (40) | 0 / 0 / 5.0 | 10.0 / 0 / 22.5 | 7.5 / 5.0 / 20.0 |

## General skills (base vs Qwen3-4B-Memento)

Memory training should not cost the model its other skills. Qwen3-4B-Memento (SFT, then 75 GRPO steps) against
Qwen3-4B-Instruct-2507 on four public sets, one per judging area: same items, temperature 0, seed 0, served by vLLM,
paired by item. CI: paired bootstrap over items, 2,000 resamples.

| skill | set | n | base | Qwen3-4B-Memento | difference [95% CI] | our gate |
|---|---|---:|---:|---:|---:|---|
| Instruction following | IFEval, prompt-level strict | 541 | 82.6 | 81.5 | −1.1 [−3.3, +1.1] | PASS |
| Math | GSM8K test, 500 drawn with seed 0 | 500 | 91.8 | 93.4 | +1.6 [+0.0, +3.4] | PASS |
| Knowledge | MMLU test, 20 per subject × 57 | 1,140 | 75.7 | 75.9 | +0.2 [−0.6, +1.0] | PASS |
| Tool use | BFCL v3 simple + multiple, AST match | 600 | 95.7 | 96.3 | +0.7 [−0.3, +1.8] | PASS |

**The gate is ours, not the competition's:** a skill fails if the trained model scores more than 2.0 points below
the base. All four pass, and no interval lies wholly below zero. Repeat runs of the same weights at temperature 0
move by about ±1 point on vLLM, so IFEval's −1.1 reads as "no clear drop". An earlier SFT trained on memory data
alone lost 3.3 points on IFEval; adding self-distilled general rows in the final SFT brought that to −1.3.

Reproduce, from `memory-agent/`: `modal run modal/train.py::regress --run <run> --models base,rl-v2-75`, then
`python -m guardrails.regress compare --base <run>/base --candidate <run>/rl-v2-75 --out <dir>`
(suite and scoring in `memory-agent/guardrails/regress.py`; results in `memory-agent/reports/regress/`).

## How to reproduce

Eval (`finetune.eval_command`), on the base model and on Qwen3-4B-Memento, seeds 0-2:

```bash
bash memory-agent/run_eval.sh --model Sajjadur/Qwen3-4B-Memento --seed <n> --judge auto   # base: --model Qwen/Qwen3-4B-Instruct-2507
```

It serves the model with Halo's vLLM image (`halo:vllm-0.32.0-1.3.0`; the `vllm` CLI when run inside it, else
`docker run`), runs `memory-agent/eval.py` with the final memory search and system prompt, stops the server and prints one result
block (MemScore judged and code, per category, tokens, minutes); the JSON goes outside the repo. With
`OPENROUTER_API_KEY` set the MemScore is judged; without it the wrapper says so loudly and reports code-only.
The memory search needs `model2vec`: when the public image lacks it, the wrapper installs it with `pip --target` into a
scratch folder beside the results and puts that folder on `PYTHONPATH`. This patch needs no restart and no image
rebuild, and leaves the image unchanged. Outside the image the wrapper needs Python 3.10 or newer. `--dry-run` prints the plan; `--model heuristic` runs on CPU. The test split comes
from the HF dataset [Sajjadur/convomem-memops](https://huggingface.co/datasets/Sajjadur/convomem-memops)
(`TEST_DATASET_REPO`; public, no token needed, or pass `--data PATH`).
Training data: [Sajjadur/memento-train](https://huggingface.co/datasets/Sajjadur/memento-train), configs
`sft-v3` (SFT rows) and `rl-v2` (GRPO episodes) (public; CC-BY-NC-4.0, inherited from ConvoMem; the model is Apache-2.0 like its base).

Fresh items of the same kinds (no paid generator), checked against train:

```bash
cd memory-agent && python -m memory_agent.data.fresh --n 100 --seed <new> --train <episodes_train.jsonl> \
    --items <items.jsonl> --exclude <episodes_test.jsonl> --out <dir outside the repo>
```

It needs the `data` extra (convomem-arena, public; ConvoMem from the HF Hub). Only the rewording of nuance turns
needs a paid model (gpt-oss-120b in the published split); fresh items keep the template wording.

Training (`run.command`, the last stage; `finetune.command` lists every stage), on HF Jobs from public data only:

```bash
cd memory-agent
# 1. SFT (1x H200): the adapter merged and published as Qwen3-4B-Memento-SFT
python hfjobs/launch.py sft --flavor h200 --hours 1.5 --bucket hf://buckets/<you>/<bucket> \
    --config sft/sft-memory-v3.yaml --data hf://datasets/Sajjadur/memento-train/sft-v3 --submit
# 2. GRPO, 75 steps from the public SFT model (2x H200: vLLM rollouts + trainer); the judge reads OPENROUTER_API_KEY
python hfjobs/launch.py grpo --flavor h200 --hours 3.5 --bucket hf://buckets/<you>/<bucket> \
    --dataset hf://datasets/Sajjadur/memento-train/rl-v2 --model Sajjadur/Qwen3-4B-Memento-SFT \
    --config grpo/grpo-rl-v2.yaml --judge-key OPENROUTER_API_KEY --max-steps 75 --submit
```

Without `--submit` each prints the `hf jobs run` commands and spends nothing. Step 3 merges the step-75 adapter with
Halo's `scripts/after_training/merge_peft_adapters.py` (`finetune.command` has it in full). The published data files
are byte-identical to the ones trained on.

## What it builds on

- ConvoMem ([arXiv:2511.10523](https://arxiv.org/abs/2511.10523)): the conversations and questions the episodes are
  built from.
- [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507): the base model.

## Limits

The same text as `limitations` in `submission.yaml`: Qwen3-4B-Memento needs the harness it was trained with (its memory
search and system prompt); fresh items keep template wording; the RL stage's gain over SFT is inside seed noise.

## Platforms used

Each partner did one job in the pipeline. We enter the best-use tracks of Modal, Nebius, OpenRouter, Firecrawl,
Lovable, White Circle and Baseten; the other platforms are listed for disclosure.

**Nebius Token Factory and Tavily.** gpt-oss-120b on Token Factory wrote 8,104 of the 12,860 training rows (63%),
reworded the test set, and wrote the "please forget X" probes we added to the outside benchmarks, for about $97 of
the $100 credit. Tavily is the demo's fallback web search.

**Firecrawl.** Real recipes and class schedules for the proactive probes, in both the training data and the test set
(2,341 credits), and the demo's first web search.

**OpenRouter.** The judge inside the GRPO reward and in judged MemScore for every model. Every judgment is cached, so
baselines were rescored from saved replies at no cost. Under $2 of $15, about $0.00002 per call.

**Modal.** Where we experimented: the first SFT runs, GRPO to step 300 including the side-by-side reward comparison,
every 3-seed evaluation in the table, the general-skills check, and the open-model baselines, on H100 (SFT) and
2× H200 in one container (GRPO). About $227 of the $230 credit ($2.77 left).

**Hugging Face.** Training of the submitted model on HF Jobs (SFT $4.30, GRPO $31.40), additional evaluation on
LongMemEval and LoCoMo ($7.09), the Hub for the model and datasets, and the Inference Endpoint behind the demo.

**White Circle.** The demo's live safety layer. Every message, every reply from memento and every note it wants to
save is checked first: personal data and secrets are redacted, and jailbreaks and harmful requests are blocked.

**Baseten.** Baseten Model APIs served GLM 5.4, a ~750B open model, for our 3-seed baseline evaluations. The full $100
credit went to baseline runs, about $69 of it on GLM 5.4.

**Lovable.** The demo itself: chat, the live memory panel and memory-first web search, with no sign-in. Lovable hosts
the app and its server routes (model proxy, web search, safety checks); it was published on Dec 12 and stays live
through judging, with memento served from a Hugging Face endpoint capped at $12.04.

| Platform | Used for | Spend |
|---|---|---|
| Nebius Token Factory | teacher data (8,104 rows), test-set rewording, outside-benchmark forget probes | $96.59 of $100 |
| Tavily | demo web search (fallback) | a few credits |
| Firecrawl | real recipes and schedules for proactive probes; demo web search | 2,341 of 11,400 credits |
| OpenRouter | judge in the GRPO reward and in judged MemScore | under $2 of $15 |
| Modal | first SFT and GRPO runs, every 3-seed eval, general check, open-model baselines | $227 of $230 ($2.77 left) |
| Hugging Face | SFT and GRPO (HF Jobs, H200), outside benchmarks, Hub, demo Inference Endpoint | ≈ $57 of $150 (training $42, evals $12, the rest demo serving) |
| White Circle | demo safety layer | $52 of $500 so far; demo capped at $400 |
| Lovable | the live demo | paid personally (the hackathon credit could not be redeemed) |
| Mistral | Mistral Large 3 teacher for the 665 hardest episodes (2,934 rows) | API allowance used up ($70 of the $100 credit left, but it cannot pay for API calls) |
| Baseten | GLM 5.4 baseline (Model APIs) | full $100 credit (≈ $69 of it on the GLM 5.4 runs, per our records) |
| OpenAI | gpt-5-mini and GPT-6 Luna baselines | $46 of $100 |
| Meta | Muse Spark baseline | $77 of $100 |

## Agents

Claude Code (Claude Opus 5.5) was the coding agent used to brainstorm and execute this project. Its session logs are in
[Sajjadur/Qwen3-4B-Memento-trajectories](https://huggingface.co/datasets/Sajjadur/Qwen3-4B-Memento-trajectories): one `trajectories.tar.gz` (15.8 MB), checked with trufflehog,
with secrets and personal details removed.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @rahmansunny071, 2026-12-01
