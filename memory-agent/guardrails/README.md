# Eval guardrails

Four checks that make the final numbers defensible. All run from `memory-agent/`, offline,
and rerun on whatever data build is current.

| check | command | gate |
|---|---|---|
| Contamination | `python -m guardrails.contamination --data <workdir>/data/memops-v0 --out reports/contamination` | exit 1 on any shared persona or ConvoMem conversation, exact long turn, same ConvoMem question with the same answer, MinHash near-duplicate session or episode, or an eval episode with >20% 13-gram overlap. Also checks train personas against the frozen private persona manifests in `splits/`. Answer priors are reported as a warning. |
| 3-seed MemScore | `python -m guardrails.seeds run --name <row> --data <episodes.jsonl> -- --model <id> --base-url <url> --temperature 0.7`, then `python -m guardrails.seeds table --runs reports/runs --baseline <row> --out reports/results` | `results.md` drops into the writeup: mean ± 95% CI per probe type (episode cluster bootstrap, seeds pooled), seed sd, and paired deltas vs the baseline with CI and p. |
| IFEval regression | `python -m guardrails.ifeval run --backend openai --base <name> --base-url <url> --candidate <name> --candidate-url <url>` (or `--backend hf`, or `hf-job` for HF Jobs with vLLM) | exit 1 if prompt-level strict accuracy drops more than `--tolerance` (2) points; paired bootstrap CI and McNemar p on flipped prompts. |
| Data quality | `uv run --no-sync --with presidio-analyzer --with transformers --with "en_core_web_sm @ <spaCy 3.8.0 wheel URL>" python -m guardrails.data_quality --data <workdir>/data/memops-v1.1 --rl <rl train.jsonl> --sft <sft.jsonl> --out reports/data-quality` (full command in the module docstring) | report only, no gate: schema, exact and MinHash duplicates, overlay labels checked against their own text, SFT tool-call validity and endings, stored secrets, SFT vs eval leaks, Presidio PII candidates, balance, Qwen3 token lengths, `generated_with` provenance. Its tables feed the dataset cards. CPU only, no paid APIs. |

Notes

- `seeds run` with `--limit` samples the episodes once, so seeds vary decoding only. At
  temperature 0 seeds are near-identical and the table says so; the CI then reflects test-set
  size only. Report the temperature with the table.
- `ifeval hf-job` prints the job by default; `--launch` runs `budget.py`'s HF guard (purpose
  `final-eval`) on the worst case (flavor price x timeout) and logs that amount after submitting.
- lm-eval is not a project dependency: `uv pip install "lm-eval[ifeval]"` plus `[hf]` or `[vllm]`.
- Outputs go to `reports/` (not committed).
