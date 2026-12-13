## General check: memento vs the base model

Qwen3-4B-Memento (SFT, then 75 GRPO steps) against Qwen3-4B-Instruct-2507, on four public sets that match the
judges' areas. Same items, temperature 0, seed 0, served by vLLM; paired by item. Gate: memento fails a skill
if it scores more than 2.0 points below the base.

| skill | set | n | base | memento | memento − base [95% CI] | gate |
|---|---|---:|---:|---:|---:|---|
| Instruction following | IFEval, prompt-level strict | 541 | 82.6 | 81.5 | −1.1 [−3.3, +1.1] | PASS |
| Math | GSM8K test, 500 drawn with seed 0 | 500 | 91.8 | 93.4 | +1.6 [+0.0, +3.4] | PASS |
| Knowledge | MMLU test, 20 per subject × 57 | 1,140 | 75.7 | 75.9 | +0.2 [−0.6, +1.0] | PASS |
| Tool use | BFCL v3 simple + multiple, AST match | 600 | 95.7 | 96.3 | +0.7 [−0.3, +1.8] | PASS |

CI: paired bootstrap over items, 2,000 resamples. No interval excludes zero on the down side. Repeat runs of
the same weights at temperature 0 move by about ±1 point on vLLM, so read IFEval's −1.1 as "no clear
drop", not as an exact figure. An earlier SFT (smaller data, memory rows only) showed a clear IFEval drop (−3.3);
SFT, which adds self-distilled general rows to the mix, is at −1.3 and memento at −1.1.

Reproduce: `modal run modal/train.py::regress --run <run> --models base,rl-v2-75`, then
`python -m guardrails.regress compare --base <run>/base --candidate <run>/rl-v2-75 --out <dir>`
(suite and scoring: `memory-agent/guardrails/regress.py`).
