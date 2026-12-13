---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: transformers
pipeline_tag: text-generation
language: [en]
tags: [halo, halo-competition, memory, long-term-memory, tool-use, agents, sft]
datasets: [Sajjadur/memento-train, Sajjadur/convomem-memops]
---

# Qwen3-4B-Memento-SFT

**Built for the [White Circle Halo Competition](https://github.com/whitecircle/halo/tree/competition)** (post-training track ft-hf). Trained with [Halo](https://github.com/whitecircle/halo).

The supervised stage of [Sajjadur/Qwen3-4B-Memento](https://huggingface.co/Sajjadur/Qwen3-4B-Memento): [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) with a merged LoRA SFT. It was trained with [Halo](https://github.com/whitecircle/halo) for the **White Circle Halo Competition**, to keep a long-term memory through five tools: `memory_save`, `memory_update`, `memory_forget`, `memory_search` and `profile_write`. Qwen3-4B-Memento is this model plus 75 GRPO steps. This one is the fallback of the competition entry.

## Training

LoRA SFT (`memory-agent/sft/sft-memory-v3.yaml`) on the 12,860 SFT rows (config `sft-v3`) of [Sajjadur/memento-train](https://huggingface.co/datasets/Sajjadur/memento-train):

- 8,104 rows of gpt-oss-120b teacher trajectories (Nebius Token Factory);
- 2,934 rows of Mistral Large 3 teacher trajectories (Mistral API);
- 1,822 self-distilled general rows (IFEval-style instructions and GSM8K train), to keep the base model's other skills.

The rows were merged into the base weights.

## Results

Test split of [Sajjadur/convomem-memops](https://huggingface.co/datasets/Sajjadur/convomem-memops): 300 episodes, the final memory tools and system prompt, temperature 0, mean ± sd over 3 seeds.

| model | MemScore judged | MemScore code-only | action correctness |
|---|---:|---:|---:|
| Qwen3-4B-Memento (this model + GRPO) | 72.4 ± 0.2 | 78.3 ± 0.3 | 84.7 ± 0.5 |
| **Qwen3-4B-Memento-SFT** | **71.4 ± 0.4** | **77.6 ± 0.3** | **84.4 ± 0.2** |
| Qwen3-4B-Instruct-2507 (base) | 39.6 ± 0.4 | 42.6 ± 0.3 | 60.7 ± 0.5 |

IFEval moves −1.3 from the base model.

## How to use

It needs the harness it was trained with, its memory search and system prompt, from the `memory-agent/` folder of the competition submission (`run_eval.sh` uses them by default). Serve it with vLLM, using the chat template in this repo:

```bash
vllm serve Sajjadur/Qwen3-4B-Memento-SFT --enable-auto-tool-choice --tool-call-parser hermes --max-model-len 32768
bash memory-agent/run_eval.sh --model Sajjadur/Qwen3-4B-Memento-SFT --seed 0 --judge auto   # MemScore on Sajjadur/convomem-memops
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
- **Updates and forgets are its weakest actions.** About 61% of updates leave a single current value; the rest keep the old value under a second note. 72% of forgets remove the value from every note. A model that answers correctly can still keep a stale or forgotten value in its store.
- **The test data is template-based.** The episodes are ConvoMem conversations plus inserted template turns. Phrases like "next Friday" can be ambiguous across session dates. On outside sets the gains are smaller (measured on Qwen3-4B-Memento: LongMemEval-100 38.0 vs base 22.0).
- **English only.** It is a 4B model and makes mistakes. Don't rely on it for medical, legal or safety-critical memory.

## License

Apache-2.0, the license of the base model. The training data is a separate release under CC-BY-NC-4.0, because it is derived from ConvoMem.

## Credits

- **Built for the [White Circle Halo Competition](https://github.com/whitecircle/halo/tree/competition)**, ft-hf post-training track. It was trained with [Halo](https://github.com/whitecircle/halo), White Circle's open post-training toolkit (SFT).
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
