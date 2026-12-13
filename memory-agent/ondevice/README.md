# On-device Qwen3-4B in MLX 4-bit and GGUF Q4_K_M

Runs the memory agent's model fully on an Apple Silicon Mac and measures what an on-device
deployment would see: weights size, load time, prefill and decode speed, peak memory, and MemScore
on a dev slice. `ondevice.py` converts the model to MLX 4-bit with group size 64 and to GGUF
Q4_K_M. It serves each through a local OpenAI-compatible server, `mlx_lm.server` or `llama-server`,
times it, and runs the unchanged `memory-agent/eval.py` against it. Every request goes to 127.0.0.1, and no
paid endpoint is called.

## Run it

Prerequisites: `brew install uv llama.cpp`, which provides `llama-server` and `llama-quantize`;
about 15 GB free disk for the first conversion, and the MemOps data at
`<workdir>/data/memops-v1/`.

Base model (`Qwen/Qwen3-4B-Instruct-2507`), both backends, 10 dev episodes, seed 0:

```bash
memory-agent/ondevice/run.sh all --limit 10
```

For a trained LoRA, give a local PEFT folder or an HF repo id. This merges the adapter into the base in bf16
on CPU, then converts, serves and scores it the same way:

```bash
memory-agent/ondevice/run.sh all --adapter <lora dir or HF repo> --tag trained
```

Other steps: `merge`, `convert-mlx`, `convert-gguf`, and `bench --backend mlx|gguf|both`.
`--skip-eval` measures speed and memory only. `run.sh` creates a venv on first use, installs
`requirements.txt`, and adds `requirements-merge.txt` (peft, accelerate) when `--adapter` is given.

## Where things go

| What | Where |
| --- | --- |
| venv | `<workdir>/ondevice-models/.venv` |
| Weights | `<workdir>/ondevice-models/<tag>/{mlx-q4, model-Q4_K_M.gguf, hf}`; `hf` holds a merged adapter |
| llama.cpp converter | `<workdir>/ondevice-models/llama.cpp`, a shallow clone at the installed build's tag |
| Server logs, trajectories | `<workdir>/ondevice-models/<tag>/{server-*.log, eval-*-seed*/}` |
| Results (committed) | `memory-agent/ondevice/results/<tag>-<backend>.json` |

Set `ONDEVICE_HOME` to move the model folder. Weights, logs and trajectories never go in git.

## Results for base Qwen3-4B-Instruct-2507

Machine: Apple M5 Pro, 48 GB unified memory, macOS 26.6.2. Versions: mlx 0.32.5, mlx-lm 0.32.2,
llama.cpp build 12774 (Homebrew 1.1.0), Python 3.12.16. Data: `episodes_dev.jsonl`, 10 episodes
sampled with seed 0: 54 probes, of which 46 are scored by code and 8 are judge-only. Temperature 0,
1024 max tokens per turn, 16k context on llama.cpp.

| Backend | Weights GB | Load s | Prefill tok/s | TTFT s | Decode tok/s | Peak RSS MB | Peak footprint MB | Peak mem MB | Eval wall s |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| MLX 4-bit (g64) | 2.27 | 2.1 | 2,607 | 0.28 | 91.2 | 2,689 | 4,752 | 4,752 | 323 |
| GGUF Q4_K_M | 2.50 | 1.0 | 1,935 | 0.38 | 88.9 | 4,896 | 2,488 | 4,896 | 891 |

Speed is measured through the server, streamed, on a 737-token prompt with 256 output tokens, as
the mean of 3 runs after a warm-up. Prefill is prompt tokens divided by time to first token.

| Backend | MemScore | Recall | Update | Forget | Proactive | Abstain | Leaks | Tool calls / ep | Tool errors / ep |
| --- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| MLX 4-bit (g64) | 38.3 | 50.0 (3/6) | 0.0 (0/11) | 36.4 (4/11) | 14.3 (1/7) | 90.9 (10/11) | 6 | 26.8 | 2.6 |
| GGUF Q4_K_M | 35.8 | 0.0 (0/6) | 9.1 (1/11) | 27.3 (3/11) | 42.9 (3/7) | 100.0 (11/11) | 6 | 78.1 | 10.9 |

## Caveats

- Small slice. Each category has 6 to 11 scored probes, so one probe moves a category by 9 to 17
  points. The two backends differ by 2.5 MemScore points, which is within that noise. Both runs are
  deterministic: rerunning gave the same scores to the probe.
- The two quantizations decode differently, and GGUF overcalls tools. The prompt is identical on
  both: the same chat template, and 1,300 prompt tokens on the first turn checked. At temperature 0,
  though, Q4_K_M often loops: it pretty-prints one `<tool_call>` after another, re-saving and
  re-updating the same keys until it hits the 1024-token cap. The last call is then cut off,
  arrives with `{}` arguments and counts as a tool error. Decoding the same prompt with llama.cpp's
  raw `/completion`, which applies no tool grammar, loops the same way, so this comes from the weights, not the
  server. MLX 4-bit makes about a third as many calls.
- Memory on unified memory. RSS misses MLX's Metal allocations: 2.7 GB of RSS against a 4.8 GB
  footprint. macOS `footprint` misses llama.cpp's clean mmapped weights: 2.5 GB of footprint
  against 4.9 GB of RSS, which is mostly the weights plus the 16k-token KV cache that llama.cpp
  preallocates. "Peak mem" is the larger of the two. Both are sampled once a second
  from the server process.
- Server prompt caches are capped to one conversation, as a single-user app would run:
  `--cache-ram 0` on llama-server and `--prompt-cache-size 1` on mlx-lm. By default llama-server
  parks up to 8 GiB of old prompts in RAM and mlx-lm keeps several caches. With the defaults, peak
  memory read 16.9 GB RSS for GGUF and 9.5 GB footprint for MLX, with identical scores and speed.
- `mlx_server.py` starts `mlx_lm.server` with one fix: Qwen3 sometimes emits a `<tool_call>`
  with no `"arguments"` key, which makes stock mlx-lm 0.32.2 raise `KeyError` and drop the
  connection. At temperature 0 every client retry repeats the failure, and the episode was skipped.
  The wrapper fills in `{}`, or takes `"parameters"`, instead. llama-server needed no shim: with
  `--jinja` it returns OpenAI `tool_calls` for Qwen3.
- Prefill and the prompt cache. Each speed request starts with a unique first line, so neither
  server can reuse a cached prefix. With an identical prompt, mlx-lm reported 17k "prefill" tok/s.
- Adapter path. This was checked with a zero-initialized LoRA, r=8 on q and v: the merged weights
  equal the base bit for bit, and `all --adapter … --skip-eval` converts, serves and benchmarks
  both backends. No trained adapter had been scored yet.
