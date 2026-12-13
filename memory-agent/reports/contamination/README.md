# Contamination: training data vs the eval split

`guardrails.contamination` run Dec 12 on the files as published (the eval split from `Sajjadur/convomem-memops`,
sha256 of `episodes_test.jsonl` c746e166…). Both pass every hard check: 0 shared personas, 0 shared ConvoMem ids,
0 exact duplicate turns, 0 duplicate ConvoMem questions, 0 near-duplicate sessions or episodes.

| train side | episodes | 13-gram overlap with test, mean / max | verdict |
|---|---:|---:|---|
| `train-split/`: the train split (`episodes_train.jsonl`) | 2,004 | 0.29% / 1.8% | PASS |
| `rl-pool/`: the GRPO pool (`Sajjadur/memento-train`, `rl-v2`) | 400 | 0.11% / 0.9% | PASS |

The answer-prior warning (same template question with the same gold value in train) is listed in each report; a
guess from train's most common answer would be right on 2 of 500 test probes. The SFT rows themselves were also
checked at build time (13-gram overlap with test/dev: mean 0.06%, max 4.4%, 0 rows over 20%).

Rerun (from `memory-agent/`, `data` extra): put `episodes_train.jsonl`, `episodes_dev.jsonl` and
`episodes_test.jsonl` in one folder, then `python -m guardrails.contamination --data <folder> --out <dir>`.
