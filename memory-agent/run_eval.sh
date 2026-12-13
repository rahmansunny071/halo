#!/usr/bin/env bash
# MemScore eval of one model, one seed: the submission's eval_command.
#
#   bash memory-agent/run_eval.sh --model <hf id> --seed <n> [--judge auto|on|off]
#
# Serves the model with vLLM (Halo's vLLM image), runs eval.py on the memops test split with
# Qwen3-4B-Memento's setting (memory lookup v2, system prompt v2), stops the server, and prints one result
# block. Results go outside the repo. `--model heuristic` scores the no-model heuristic agent (CPU).
# `--suite external` scores the outside generalization sets instead (LongMemEval-100, LoCoMo-10 and
# their forget slices, same harness), each file in its own folder, and prints their result block.
#
# Options:
#   --judge auto|on|off   auto (default): judged MemScore when OPENROUTER_API_KEY is set, else
#                         code-only with a notice. on: require the key. off: code-only.
#   --suite memops|external
#                         memops (default): the MemScore test split. external: the outside sets
#   --data PATH           memops test episodes JSONL (default: downloaded from TEST_DATASET_REPO)
#   --data-dir DIR        external: folder with the suite files and excluded_probes.json
#                         (default: downloaded from EXTERNAL_DATASET_REPO)
#   --limit N             score N seeded episodes (per file) instead of all
#   --workers N           episodes run in parallel (default 8)
#   --out DIR             results folder (default: $TMPDIR/memory-agent-eval/<model>/seed<n>)
#   --base-url URL        use a running OpenAI-compatible server; start no vLLM
#   --vllm auto|local|docker
#                         how to start vLLM. local: the `vllm` CLI (inside Halo's vLLM image);
#                         docker: run $VLLM_IMAGE; auto: local if found, else docker
#   --dry-run             check the inputs and print what would run; start and score nothing
#
# Environment: OPENROUTER_API_KEY (the judge; never committed), HF_TOKEN (only for a gated model or a
# private dataset), TEST_DATASET_REPO (Sajjadur/convomem-memops), EXTERNAL_DATASET_REPO
# (Sajjadur/memento-external-evals),
# VLLM_PORT (8000), VLLM_IMAGE, VLLM_STARTUP_SECONDS (1800), PYTHON (python3).
set -euo pipefail

# The HF dataset with the test split (private until the user publishes it; HF_TOKEN reads it meanwhile).
TEST_DATASET_REPO="${TEST_DATASET_REPO:-Sajjadur/convomem-memops}"
TEST_DATASET_FILE="${TEST_DATASET_FILE:-episodes_test.jsonl}"
TEST_DATASET_REVISION="${TEST_DATASET_REVISION:-main}"
# The outside sets (LongMemEval MIT, LoCoMo CC BY-NC 4.0), private until the user publishes them.
EXTERNAL_DATASET_REPO="${EXTERNAL_DATASET_REPO:-Sajjadur/memento-external-evals}"
EXTERNAL_FILES=(longmemeval_s100 longmemeval_s100_forget locomo10 locomo10_forget)
VLLM_IMAGE="${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_STARTUP_SECONDS="${VLLM_STARTUP_SECONDS:-1800}"
MAX_MODEL_LEN=32768   # the served window of every L15 eval (modal/train.py EVAL_MAX_LEN)
LOOKUP=v2             # Qwen3-4B-Memento was trained and scored on lookup v2 and prompt v2
PROMPT=v2
LOOKUP_PIP="model2vec>=0.6,<0.13"   # pyproject.toml's `lookup` extra
PYTHON="${PYTHON:-python3}"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

model="" seed="" suite=memops judge=auto data="" data_dir="" limit="" workers=8 out="" base_url="" vllm_mode=auto dry=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) model="$2"; shift 2 ;;
    --seed) seed="$2"; shift 2 ;;
    --judge) judge="$2"; shift 2 ;;
    --suite) suite="$2"; shift 2 ;;
    --data) data="$2"; shift 2 ;;
    --data-dir) data_dir="$2"; shift 2 ;;
    --limit) limit="$2"; shift 2 ;;
    --workers) workers="$2"; shift 2 ;;
    --out) out="$2"; shift 2 ;;
    --base-url) base_url="$2"; shift 2 ;;
    --vllm) vllm_mode="$2"; shift 2 ;;
    --dry-run) dry=1; shift ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    *) echo "run_eval.sh: unknown argument $1 (see --help)" >&2; exit 2 ;;
  esac
done
[[ -n "$model" && -n "$seed" ]] || { echo "run_eval.sh: --model and --seed are required" >&2; exit 2; }
[[ "$seed" =~ ^[0-9]+$ ]] || { echo "run_eval.sh: --seed must be a whole number" >&2; exit 2; }
case "$suite" in
  memops) [[ -z "$data_dir" ]] || { echo "run_eval.sh: --data-dir is for --suite external" >&2; exit 2; } ;;
  external) [[ -z "$data" ]] || { echo "run_eval.sh: --suite external takes --data-dir, not --data" >&2; exit 2; } ;;
  *) echo "run_eval.sh: --suite is memops or external" >&2; exit 2 ;;
esac
case "$judge" in auto|on|off) ;; *) echo "run_eval.sh: --judge is auto, on or off" >&2; exit 2 ;; esac
case "$vllm_mode" in auto|local|docker) ;; *) echo "run_eval.sh: --vllm is auto, local or docker" >&2; exit 2 ;; esac

notice() { printf '\n!!! %s\n\n' "$*" >&2; }
start_time=$(date +%s)

# --- results folder, outside the repo ---------------------------------------------------------
safe_model="$(printf '%s' "$model" | tr '/:' '__')"
out="${out:-${TMPDIR:-/tmp}/memory-agent-eval/$safe_model/seed$seed}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
case "$out/" in "$REPO"/*) echo "run_eval.sh: --out $out is inside the repo; pick a folder outside it" >&2; exit 2 ;; esac
scratch="$out/.scratch"
mkdir -p "$scratch"

# --- Python dependencies: eval.py needs pydantic and openai; lookup v2 needs model2vec ---------
missing=()
"$PYTHON" -c 'import pydantic' 2>/dev/null || missing+=("pydantic>=2.6,<3")
"$PYTHON" -c 'import openai' 2>/dev/null || missing+=("openai>=1.44,<3")
"$PYTHON" -c 'import model2vec, numpy' 2>/dev/null || missing+=("$LOOKUP_PIP")
# The scratch folder reaches eval.py only (not vLLM), and is pinned to the versions already installed:
# unpinned, model2vec pulled a newer numpy that shadowed the image's in every process.
pylib=""
if [[ ${#missing[@]} -gt 0 ]]; then
  notice "installing ${missing[*]} into $scratch/pylib (pip --target, scratch only; nothing in the image changes)"
  if [[ $dry -eq 0 ]]; then
    "$PYTHON" -m pip freeze 2>/dev/null | grep -E '^[A-Za-z0-9_.-]+==' >"$scratch/installed.txt" || true
    "$PYTHON" -m pip install -q --target "$scratch/pylib" -c "$scratch/installed.txt" "${missing[@]}"
  fi
  pylib="$scratch/pylib:"
fi

# --- test data ---------------------------------------------------------------------------------
fetch() {  # fetch REPO FILE DEST: one file of an HF dataset; HF_TOKEN is sent while it is private
  local url="https://huggingface.co/datasets/$1/resolve/$TEST_DATASET_REVISION/$2"
  echo "data: $url"
  [[ $dry -eq 1 ]] && return 0
  "$PYTHON" - "$url" "$3" <<'PY'
import os, sys, urllib.request
req = urllib.request.Request(sys.argv[1])
if os.environ.get("HF_TOKEN"):
    req.add_header("Authorization", "Bearer " + os.environ["HF_TOKEN"])
with urllib.request.urlopen(req, timeout=300) as r, open(sys.argv[2], "wb") as f:
    f.write(r.read())
PY
}
fetched=0
names=() files=() outs=()   # one eval.py run each
if [[ "$suite" == memops ]]; then
  if [[ -z "$data" ]]; then
    if [[ -n "$TEST_DATASET_REPO" ]]; then
      data="$scratch/$TEST_DATASET_FILE"
      fetch "$TEST_DATASET_REPO" "$TEST_DATASET_FILE" "$data"
      fetched=1
    elif [[ -n "${MEMORY_AGENT_TEST_DATA:-}" ]]; then
      data="$MEMORY_AGENT_TEST_DATA"
    else
      echo "run_eval.sh: no test data. TEST_DATASET_REPO is empty; pass --data PATH or set MEMORY_AGENT_TEST_DATA" >&2
      exit 2
    fi
  fi
  names=(test) files=("$data") outs=("$out")
else
  if [[ -z "$data_dir" ]]; then
    if [[ -n "$EXTERNAL_DATASET_REPO" ]]; then
      data_dir="$scratch/external"
      mkdir -p "$data_dir"
      for f in "${EXTERNAL_FILES[@]}"; do fetch "$EXTERNAL_DATASET_REPO" "$f.jsonl" "$data_dir/$f.jsonl"; done
      fetch "$EXTERNAL_DATASET_REPO" excluded_probes.json "$data_dir/excluded_probes.json"
      fetched=1
    elif [[ -n "${MEMORY_AGENT_EXTERNAL_DATA:-}" ]]; then
      data_dir="$MEMORY_AGENT_EXTERNAL_DATA"
    else
      echo "run_eval.sh: no external data. EXTERNAL_DATASET_REPO is empty; pass --data-dir DIR or set MEMORY_AGENT_EXTERNAL_DATA" >&2
      exit 2
    fi
  fi
  [[ -d "$data_dir" ]] || { echo "run_eval.sh: --data-dir $data_dir not found" >&2; exit 2; }
  data_dir="$(cd "$data_dir" && pwd)"
  for f in "${EXTERNAL_FILES[@]}"; do
    names+=("$f") files+=("$data_dir/$f.jsonl") outs+=("$out/$f")
  done
fi
if [[ $dry -eq 0 || $fetched -eq 0 ]]; then
  for i in "${!files[@]}"; do
    f="${files[$i]}"
    [[ -f "$f" ]] || { echo "run_eval.sh: data ${names[$i]} not found at $f" >&2; exit 2; }
    files[$i]="$(cd "$(dirname "$f")" && pwd)/$(basename "$f")"   # eval.py runs from $HERE
  done
fi

# --- judge -------------------------------------------------------------------------------------
judge_args=()
judge_mode=off
if [[ "$judge" == on && -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "run_eval.sh: --judge on needs OPENROUTER_API_KEY in the environment" >&2; exit 2
fi
if [[ "$judge" != off && -n "${OPENROUTER_API_KEY:-}" ]]; then
  judge_mode=judged
  judge_args=(--judge openrouter)
  ledger="${HALO_BUDGET_LEDGER:-$HOME/.halo-budget/ledger.jsonl}"
  if [[ ! -f "$ledger" ]]; then
    notice "no spend ledger at $ledger: the judge's spend guard is skipped (--no-ledger); token use and cost are still printed"
    judge_args+=(--no-ledger)
  fi
elif [[ "$judge" == auto ]]; then
  notice "JUDGE OFF: OPENROUTER_API_KEY is not set, so this is the CODE-ONLY MemScore. Judge-only probes count as failed; set the key for the judged MemScore."
fi

# --- model server ------------------------------------------------------------------------------
server_pid="" container=""
stop_server() {
  if [[ -n "$server_pid" ]]; then kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true; fi
  if [[ -n "$container" ]]; then docker rm -f "$container" >/dev/null 2>&1 || true; fi
}
trap stop_server EXIT

serve_args=(--host 0.0.0.0 --port "$VLLM_PORT" --dtype auto --gpu-memory-utilization 0.85
  --max-model-len "$MAX_MODEL_LEN" --enable-prefix-caching
  --enable-auto-tool-choice --tool-call-parser hermes)
model_args=(--model "$model")
if [[ "$model" != heuristic && -z "$base_url" ]]; then
  base_url="http://127.0.0.1:$VLLM_PORT/v1"
  vllm_bin="$(command -v vllm || true)"
  [[ -z "$vllm_bin" && -x /opt/vllm/bin/vllm ]] && vllm_bin=/opt/vllm/bin/vllm
  if [[ "$vllm_mode" == auto ]]; then
    if [[ -n "$vllm_bin" ]]; then vllm_mode=local; else vllm_mode=docker; fi
  fi
  if [[ "$vllm_mode" == local ]]; then
    [[ -n "$vllm_bin" ]] || { echo "run_eval.sh: --vllm local, but no vllm CLI found" >&2; exit 2; }
    launch=("$vllm_bin" serve "$model" "${serve_args[@]}")
  else
    hf_cache="${HF_HOME:-$HOME/.cache/huggingface}"
    container="memory-agent-eval-$$"
    launch=(docker run -d --rm --name "$container" --gpus all --ipc=host -p "$VLLM_PORT:$VLLM_PORT"
      -v "$hf_cache:/root/.cache/huggingface" -e HF_TOKEN
      "$VLLM_IMAGE" "$model" "${serve_args[@]}")   # the image's entrypoint is `vllm serve`
  fi
  echo "vLLM ($vllm_mode): ${launch[*]}"
  if [[ $dry -eq 0 ]]; then
    if [[ "$vllm_mode" == local ]]; then
      "${launch[@]}" >"$out/vllm.log" 2>&1 &
      server_pid=$!
    else
      "${launch[@]}" >/dev/null
    fi
    echo "waiting for vLLM /health (log: ${container:+docker logs }${container:-$out/vllm.log})"
    waited=0
    until curl -sf "http://127.0.0.1:$VLLM_PORT/health" >/dev/null 2>&1; do
      if [[ -n "$server_pid" ]] && ! kill -0 "$server_pid" 2>/dev/null; then
        tail -n 40 "$out/vllm.log" >&2; echo "run_eval.sh: vLLM exited during startup" >&2; exit 1
      fi
      if [[ -n "$container" ]] && ! docker inspect "$container" >/dev/null 2>&1; then
        echo "run_eval.sh: the vLLM container exited during startup" >&2; exit 1
      fi
      if (( waited >= VLLM_STARTUP_SECONDS )); then
        echo "run_eval.sh: vLLM not healthy after ${VLLM_STARTUP_SECONDS}s" >&2; exit 1
      fi
      sleep 10; waited=$((waited + 10))
    done
    echo "vLLM ready after ${waited}s"
  fi
fi
[[ -n "$base_url" ]] && model_args+=(--base-url "$base_url")

# --- eval --------------------------------------------------------------------------------------
for i in "${!files[@]}"; do
  eval_cmd=("$PYTHON" -u "$HERE/eval.py" "${model_args[@]}" --seed "$seed" --data "${files[$i]}"
    --lookup "$LOOKUP" --prompt "$PROMPT" --workers "$workers" --out "${outs[$i]}" --overwrite
    ${judge_args[@]+"${judge_args[@]}"})
  [[ -n "$limit" ]] && eval_cmd+=(--limit "$limit")
  echo "eval (${names[$i]}): ${eval_cmd[*]}"
  if [[ $dry -eq 0 ]]; then
    mkdir -p "${outs[$i]}"
    (cd "$HERE" && PYTHONPATH="$pylib$HERE${PYTHONPATH:+:$PYTHONPATH}" "${eval_cmd[@]}")
  fi
done
if [[ $dry -eq 1 ]]; then
  echo "dry run: suite=$suite, judge=$judge_mode, results would go to $out"
  exit 0
fi
stop_server
trap - EXIT

minutes=$(awk "BEGIN {print ($(date +%s) - $start_time) / 60}")
if [[ "$suite" == memops ]]; then
  (cd "$HERE" && PYTHONPATH="$pylib$HERE${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m memory_agent.result_block \
    --summary "$out/summary.json" --model "$model" --seed "$seed" --minutes "$minutes" \
    --judge-mode "$judge_mode" --json "$out/result.json")
else
  (cd "$HERE" && PYTHONPATH="$pylib$HERE${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m memory_agent.external.score \
    --out "$out" --data-dir "$data_dir" --exclude "$data_dir/excluded_probes.json" --model "$model" \
    --seed "$seed" --minutes "$minutes" --judge-mode "$judge_mode" --json "$out/result.json")
fi
