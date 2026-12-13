# L14 general-skills regression check: read-out (Dec 6–7)

**Update, Dec 7:** Qwen3-4B-Memento-SFT and Qwen3-4B-Memento (the submission) were added to the same run folder by
the L15 thread; `compare.md` / `compare.json` now hold all five models. Both new models pass every skill:

| skill | n | base | SFT | memento | SFT − base [95% CI] | memento − base [95% CI] | gate |
|---|---:|---:|---:|---:|---:|---:|---|
| IFEval (prompt strict) | 541 | 82.6 | 81.3 | 81.5 | −1.3 [−3.3, +0.6] | −1.1 [−3.3, +1.1] | PASS / PASS |
| GSM8K | 500 | 91.8 | 93.6 | 93.4 | +1.8 [+0.2, +3.4] | +1.6 [+0.0, +3.4] | PASS / PASS |
| MMLU | 1,140 | 75.7 | 75.8 | 75.9 | +0.1 [−0.6, +0.8] | +0.2 [−0.6, +1.0] | PASS / PASS |
| BFCL simple+multiple | 600 | 95.7 | 96.2 | 96.3 | +0.5 [−0.7, +1.7] | +0.7 [−0.3, +1.8] | PASS / PASS |

IFEval flips: SFT 18 lost / 11 gained (McNemar p = 0.26), memento 22 / 16 (p = 0.42). Parse failures:
MMLU 3 each, BFCL 1 each; GSM8K replies cut at 1,024 tokens: 13 and 14. `compare.json`'s overall
"FAIL" comes from Earlier SFT (smaller data) and Earlier GRPO run (300 steps). The writeup table: `GENERAL_CHECK.md`.

The Dec 6 read-out follows.


Run `regress-l14` on Modal (one H100, 11.5 min, ~$0.97), `modal run modal/train.py::regress --run
regress-l14 --hours 1.25`. Suite and gate: `guardrails/regress.py` docstring. Per-item outputs are on
the `halo-runs` volume and in the HF bucket at `evals/regress-l14/<model>/`, not in git. Here:
`compare.json` (all CIs and flips), `compare.md` (the table), `summary-<model>.json` (scores,
parse failures, truncations, BFCL failure reasons, item hashes and dataset revisions).

| skill | n | base | Earlier SFT (smaller data) | Earlier GRPO run (300 steps) | Earlier SFT (smaller data) − base [95% CI] | Earlier GRPO run (300 steps) − base [95% CI] | Earlier SFT (smaller data) | Earlier GRPO run (300 steps) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| IFEval (prompt strict) | 541 | 82.6 | 79.3 | 78.9 | −3.3 [−6.5, −0.4] | −3.7 [−6.7, −0.7] | FAIL | FAIL |
| GSM8K | 500 | 91.8 | 91.2 | 93.4 | −0.6 [−3.0, +1.8] | +1.6 [−0.8, +4.0] | PASS | PASS |
| MMLU | 1,140 | 75.7 | 75.4 | 75.2 | −0.4 [−1.8, +1.0] | −0.5 [−1.9, +0.8] | PASS | PASS |
| BFCL simple+multiple | 600 | 95.7 | 96.5 | 96.8 | +0.8 [−0.3, +2.0] | +1.2 [−0.2, +2.5] | PASS | PASS |

Gate: fail when more than 2.0 points (absolute) below base on the point estimate.

- **IFEval is the one regression, and SFT already causes it.** Both candidates fail by a similar
  margin, the CI excludes zero, and McNemar's exact p is 0.044 (Earlier SFT (smaller data): 45 prompts lost, 27 gained)
  and 0.021 (Earlier GRPO run (300 steps): 44 lost, 24 gained). RL adds little on top of SFT (−0.4). Instruction-level strict:
  base 88.1, Earlier SFT (smaller data) 85.5, Earlier GRPO run (300 steps) 85.5.
- **Math, knowledge and tool use hold.** No CI excludes zero. BFCL: simple 96.8 / 97.2 / 97.2,
  multiple 93.5 / 95.0 / 96.0 (base / Earlier SFT (smaller data) / Earlier GRPO run (300 steps)); every reply's calls came back as `tool_calls`
  (0 written as text).
- **Parse failures** (counted wrong): MMLU 3 / 3 / 2, BFCL 1 / 1 / 0 (no call), GSM8K and IFEval 0.
  GSM8K replies cut at 1,024 tokens: 19 / 19 / 15, counted wrong for every model alike.
- **Run-to-run drift:** the Dec 5–6 IFEval runs (`evals/ifeval-*`) had base 82.4 and Earlier GRPO run (300 steps) 79.7; this
  run has 82.6 and 78.9. Same weights, temperature 0, different batch composition in vLLM. So a single
  run carries about ±1 point of noise beyond the item-sampling CI.

Options (L14.4, for the user): ship Earlier GRPO run (300 steps) and disclose the IFEval drop as a limitation; or fold
general instruction data into the SFT mix and/or add a KL term (L15) and rerun this gate. Earlier SFT (smaller data) is no
safer than Earlier GRPO run (300 steps) on this check.
