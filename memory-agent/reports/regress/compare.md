## General-skills regression check (L14)

Paired by item. Gate: a candidate fails a skill when it is more than 2 points below base (point estimate). CI: paired bootstrap, 2,000 resamples, seed 0.

| skill | n | base | sft-v2 | rl-300 | sft-v3 | rl-v2-75 | sft-v2 - base [95% CI] | rl-300 - base [95% CI] | sft-v3 - base [95% CI] | rl-v2-75 - base [95% CI] | sft-v2 gate | rl-300 gate | sft-v3 gate | rl-v2-75 gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ifeval | 541 | 82.6 | 79.3 | 78.9 | 81.3 | 81.5 | -3.3 [-6.5, -0.4] | -3.7 [-6.7, -0.7] | -1.3 [-3.3, +0.6] | -1.1 [-3.3, +1.1] | FAIL | FAIL | PASS | PASS |
| gsm8k | 500 | 91.8 | 91.2 | 93.4 | 93.6 | 93.4 | -0.6 [-3.0, +1.8] | +1.6 [-0.8, +4.0] | +1.8 [+0.2, +3.4] | +1.6 [+0.0, +3.4] | PASS | PASS | PASS | PASS |
| mmlu | 1140 | 75.7 | 75.4 | 75.2 | 75.8 | 75.9 | -0.4 [-1.8, +1.0] | -0.5 [-1.9, +0.8] | +0.1 [-0.6, +0.8] | +0.2 [-0.6, +1.0] | PASS | PASS | PASS | PASS |
| bfcl | 600 | 95.7 | 96.5 | 96.8 | 96.2 | 96.3 | +0.8 [-0.3, +2.0] | +1.2 [-0.2, +2.5] | +0.5 [-0.7, +1.7] | +0.7 [-0.3, +1.8] | PASS | PASS | PASS | PASS |

Overall: **FAIL**
