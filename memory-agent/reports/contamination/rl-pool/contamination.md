# Contamination audit: train vs eval splits

Data: `Sajjadur/memento-train rl-v2/train.jsonl (the 400-episode GRPO pool) + Sajjadur/convomem-memops (dev, test)` (train 400 episodes, 59 personas). Exact turns need >= 25 words and skip inserted augmentation turns; near duplicates are MinHash Jaccard >= 0.8; n-gram overlap uses 13-grams.

**Verdict: PASS**

| split | episodes | personas | ConvoMem ids | exact turns | CM questions | near sessions | near episodes | 13-gram overlap mean / max | result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| dev | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0.12% / 1.2% | pass |
| test | 300 | 0 | 0 | 0 | 0 | 0 | 0 | 0.11% / 0.9% | pass |

Exact turns skip boilerplate: a turn found in 3+ train personas (ConvoMem's assistant openers and the like). Skipped per split: dev 0, test 0. A ConvoMem question counts only with the same gold answer; same-wording questions about another persona: dev 0, test 0.

## Answer priors (warning, not a failure)

Template probes reuse wording across splits by design. *Gold seen in train*: the same question with the same gold value occurs in train. *Prior guess*: answering every probe with train's most common gold for that question would match the gold, i.e. what a model that memorized train's answers gets without reading memory. Compare MemScore against this floor, and keep it near 1 / (value-pool size).

| split | probes with gold | gold seen in train | prior guess | prior guess by nuance |
|---|---:|---:|---:|---|
| dev | 209 | 10 (4.8%) | 0 (0.0%) | CM-assistant_facts 0/1, CM-changing_facts 0/1, CM-user_facts 0/1, N1-old-value 0/40, N10-relative-date 0/26, N5-correction 0/53, R1-small-talk 0/47, U1-current 0/40 |
| test | 500 | 23 (4.6%) | 2 (0.4%) | CM-changing_facts 0/4, CM-user_facts 0/4, N1-old-value 0/115, N10-relative-date 2/67, N5-correction 0/93, R1-small-talk 0/102, U1-current 0/115 |
