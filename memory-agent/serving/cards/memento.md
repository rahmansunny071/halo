---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: transformers
pipeline_tag: text-generation
language: [en]
tags: [halo, halo-competition, memory, long-term-memory, tool-use, agents, sft, grpo]
datasets: [Sajjadur/memento-train, Sajjadur/convomem-memops, Sajjadur/memento-external-evals]
---

# Qwen3-4B-Memento

**Built for the [White Circle Halo Competition](https://github.com/whitecircle/halo/tree/competition)** (post-training track ft-hf). Trained with [Halo](https://github.com/whitecircle/halo).

A small assistant that keeps a long-term memory of you across many chats. It is [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), post-trained with [Halo](https://github.com/whitecircle/halo) for the **White Circle Halo Competition**, to manage its own memory through five tools:

- `memory_save`, `memory_update` and `memory_forget` write the memory;
- `memory_search` reads it;
- `profile_write` pins standing facts.

It recalls what you told it, uses the newest value after a change, forgets on request, applies standing constraints such as an allergy without being asked, and says "I don't know" when it was never told.

## Training

These are merged weights from two stages:

1. **SFT (LoRA, merged):** 12,860 rows from [Sajjadur/memento-train](https://huggingface.co/datasets/Sajjadur/memento-train) (config `sft-v3`):
   - teacher trajectories from gpt-oss-120b and Mistral Large 3;
   - 14% self-distilled general rows, to keep the base model's other skills.

   This stage alone is [Sajjadur/Qwen3-4B-Memento-SFT](https://huggingface.co/Sajjadur/Qwen3-4B-Memento-SFT).
2. **GRPO, 75 steps:** multi-turn GRPO in a Halo environment on 400 train episodes (config `rl-v2`), 100 from each of the four weakest areas: proactive constraints, relative dates, deletions and conversation memory. The reward is per category, from code checks plus an LLM judge.

## Results

Test split of [Sajjadur/convomem-memops](https://huggingface.co/datasets/Sajjadur/convomem-memops): 300 episodes, the final memory tools and system prompt, temperature 0, mean ± sd over 3 seeds. The base model uses the same harness.

| model | MemScore judged | MemScore code-only | action correctness |
|---|---:|---:|---:|
| **Qwen3-4B-Memento** | **72.4 ± 0.2** | **78.3 ± 0.3** | 84.7 ± 0.5 |
| Qwen3-4B-Memento-SFT | 71.4 ± 0.4 | 77.6 ± 0.3 | 84.4 ± 0.2 |
| Qwen3-4B-Instruct-2507 (base) | 39.6 ± 0.4 | 42.6 ± 0.3 | 60.7 ± 0.5 |

- **MemScore** is end to end: the answer plus code checks of the memory file.
- **Action correctness** scores the memory tool calls themselves, with the five action types weighted equally: store, overwrite on update, delete on forget, never store a secret, search before answering.
- **The full leaderboard** has GLM 5.4, gpt-5-mini, GPT-6 Luna, gpt-oss-120b/20b, Ministral 3 8B and Muse Spark 1.3. Qwen3-4B-Memento is second on judged MemScore (GLM 5.4: 76.6), and it runs on a laptop.
- **General skills are kept**, compared with the base model (paired bootstrap 95% CI, same items):

  | benchmark | change |
  |---|---|
  | IFEval | −1.1 [−3.3, +1.1] |
  | GSM8K | +1.6 [+0.0, +3.4] |
  | MMLU | +0.2 [−0.6, +1.0] |
  | BFCL | +0.7 [−0.3, +1.8] |

- **Outside sets it never trained on:** LongMemEval-100 38.0 (base 22.0); LoCoMo answerable questions 29.9 (base 21.0).

## How to use

It needs the harness it was trained with, its memory search and system prompt, from the `memory-agent/` folder of the competition submission (`run_eval.sh` uses them by default). Serve it with vLLM, using the chat template in this repo:

```bash
vllm serve Sajjadur/Qwen3-4B-Memento --enable-auto-tool-choice --tool-call-parser hermes --max-model-len 32768
bash memory-agent/run_eval.sh --model Sajjadur/Qwen3-4B-Memento --seed 0 --judge auto   # MemScore on Sajjadur/convomem-memops
```

## Links

- Writeup: [Qwen3-4B-Memento on Hugging Face Spaces](https://huggingface.co/spaces/Sajjadur/Qwen3-4B-Memento)
- Training data: [Sajjadur/memento-train](https://huggingface.co/datasets/Sajjadur/memento-train)
- Test and dev episodes (MemScore): [Sajjadur/convomem-memops](https://huggingface.co/datasets/Sajjadur/convomem-memops)
- Outside evals: [Sajjadur/memento-external-evals](https://huggingface.co/datasets/Sajjadur/memento-external-evals)
- Live demo: [memento-agent.lovable.app](https://memento-agent.lovable.app/)
- Agent trajectories: [Sajjadur/Qwen3-4B-Memento-trajectories](https://huggingface.co/datasets/Sajjadur/Qwen3-4B-Memento-trajectories)

## Limitations

- **The harness matters.** It was trained and scored with one memory search and one system prompt, both in `memory-agent/`. Other memory tools or prompts are untested.
- **Updates and forgets are its weakest actions.** 60% of updates leave a single current value; the rest keep the old value under a second note. 75% of forgets remove the value from every note. A model that answers correctly can still keep a stale or forgotten value in its store.
- **The test data is template-based.** The episodes are ConvoMem conversations plus inserted template turns. Phrases like "next Friday" can be ambiguous across session dates. On outside sets the gains are smaller (LongMemEval-100: 38.0 vs base 22.0).
- **English only.** It is a 4B model and makes mistakes. Don't rely on it for medical, legal or safety-critical memory.

## License

Apache-2.0, the license of the base model. The training data is a separate release under CC-BY-NC-4.0, because it is derived from ConvoMem.

## Credits

- **Built for the [White Circle Halo Competition](https://github.com/whitecircle/halo/tree/competition)**, ft-hf post-training track. It was trained with [Halo](https://github.com/whitecircle/halo), White Circle's open post-training toolkit (SFT and multi-turn GRPO).
- **Base model:** [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) (Apache-2.0).
- **Conversations:** the ConvoMem benchmark (Pakhomov, Nijkamp and Xiong, 2025, [arXiv:2511.10523](https://arxiv.org/abs/2511.10523)), CC-BY-NC-4.0.
- **Sponsors whose platforms built, trained or judged this work:**
  - [Nebius Token Factory](https://nebius.com/token-factory): gpt-oss-120b teacher trajectories and rewording.
  - [Mistral](https://mistral.ai): Mistral Large 3 teacher trajectories.
  - [OpenRouter](https://openrouter.ai): the LLM judge, for judged scores and the RL reward.
  - [Firecrawl](https://firecrawl.dev): the recipe catalog behind the proactive probes.
  - [Modal](https://modal.com): merges and evaluations.
  - [Hugging Face](https://huggingface.co): HF Jobs for SFT and GRPO training, and the Hub.
- **Team lead:** [@rahmansunny071](https://github.com/rahmansunny071)
