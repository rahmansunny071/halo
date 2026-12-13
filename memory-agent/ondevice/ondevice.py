"""On-device pipeline: Qwen3-4B (base or trained) -> MLX 4-bit and GGUF Q4_K_M -> local
OpenAI-compatible server -> speed, memory and MemScore, all on an Apple Silicon Mac.

    python ondevice.py all                      # base model, both backends, dev slice
    python ondevice.py all --adapter <lora dir or HF repo> --tag trained
    python ondevice.py convert-mlx | convert-gguf | merge | bench --backend mlx|gguf

Weights live under $ONDEVICE_HOME (default ~/Documents/halo/ondevice-models), never in git.
Only small JSON results go to ondevice/results/. No paid endpoints are called: every request
goes to 127.0.0.1.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE.parent
RESULTS = HERE / "results"
HOME = Path(os.environ.get("ONDEVICE_HOME", Path.home() / "Documents/halo/ondevice-models"))
BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
LLAMA_CPP_TAG = os.environ.get("LLAMA_CPP_TAG", "")  # empty: whatever `brew` / PATH provides
DEFAULT_DATA = Path.home() / "Documents/halo/data/memops-v1/episodes_dev.jsonl"
PORTS = {"mlx": 8090, "gguf": 8091}
CTX = 16384  # longest dev session is ~9k chars; 16k leaves room for the store and tool turns


def sh(cmd: list[str], **kw) -> None:
    print("+", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def tilde(path: Path | str) -> str:
    """A path for the results JSON: under the home folder as ~/..., so no user name is recorded."""
    path = Path(path)
    return f"~/{path.relative_to(Path.home())}" if path.is_relative_to(Path.home()) else str(path)


def paths(tag: str) -> dict[str, Path]:
    root = HOME / tag
    return {
        "hf": root / "hf",  # merged HF weights (only for adapters; base reads the HF cache)
        "mlx": root / "mlx-q4",
        "gguf_f16": root / "model-f16.gguf",
        "gguf": root / "model-Q4_K_M.gguf",
    }


def source(tag: str) -> str:
    merged = paths(tag)["hf"]
    return str(merged) if merged.exists() else BASE_MODEL


# ---------------------------------------------------------------- merge (trained adapter)


def merge(adapter: str, tag: str) -> None:
    """Merge a PEFT LoRA adapter into the base in bf16 on CPU, save HF weights for converting."""
    out = paths(tag)["hf"]
    if out.exists():
        print(f"merged weights already at {out}")
        return
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    out.mkdir(parents=True)
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(out)
    (out / "ADAPTER").write_text(adapter + "\n")


# ---------------------------------------------------------------- converters


def convert_mlx(tag: str) -> None:
    out = paths(tag)["mlx"]
    if out.exists():
        print(f"MLX model already at {out}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    sh(
        [
            sys.executable,
            "-m",
            "mlx_lm.convert",
            "--hf-path",
            source(tag),
            "--mlx-path",
            out,
            "-q",
            "--q-bits",
            "4",
            "--q-group-size",
            "64",
        ]
    )


def llama_tool(name: str) -> str:
    found = shutil.which(name)
    if not found:
        raise SystemExit(f"{name} not on PATH: `brew install llama.cpp`")
    return found


def convert_script() -> Path:
    """llama.cpp's HF->GGUF converter, from a shallow clone matching the installed build."""
    repo = HOME / "llama.cpp"
    if not repo.exists():
        tag = LLAMA_CPP_TAG or llama_build_tag()
        url = "https://github.com/ggml-org/llama.cpp"
        try:
            sh(["git", "clone", "--depth", "1", "--branch", tag, url, repo])
        except subprocess.CalledProcessError:
            print(f"no llama.cpp tag {tag}, cloning master", flush=True)
            shutil.rmtree(repo, ignore_errors=True)
            sh(["git", "clone", "--depth", "1", url, repo])
    return repo / "convert_hf_to_gguf.py"


def llama_build_tag() -> str:
    out = subprocess.run([llama_tool("llama-server"), "--version"], capture_output=True, text=True)
    # brew prints "version: 1.1.0 (build 12774, ...)"; source builds print "version: 12774 (...)"
    text = out.stdout + out.stderr
    match = re.search(r"build (\d+)", text) or re.search(r"version: (\d+) ", text)
    return f"b{match.group(1)}" if match else "master"


def hf_dir(tag: str) -> Path:
    src = source(tag)
    if Path(src).exists():
        return Path(src)
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            src,
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "merges.txt"],
        )
    )


def convert_gguf(tag: str) -> None:
    p = paths(tag)
    if p["gguf"].exists():
        print(f"GGUF already at {p['gguf']}")
        return
    p["gguf"].parent.mkdir(parents=True, exist_ok=True)
    sh(
        [
            sys.executable,
            convert_script(),
            hf_dir(tag),
            "--outtype",
            "f16",
            "--outfile",
            p["gguf_f16"],
        ]
    )
    sh([llama_tool("llama-quantize"), p["gguf_f16"], p["gguf"], "Q4_K_M"])
    p["gguf_f16"].unlink()  # 8 GB intermediate


# ---------------------------------------------------------------- serving


def server_cmd(backend: str, tag: str) -> list[str]:
    """One user, one conversation at a time, as on a device: each server keeps only the live
    conversation's KV (by default llama-server parks up to 8 GiB of old prompts in RAM and
    mlx_lm.server several caches), so peak memory is what a single-user app would need."""
    p, port = paths(tag), PORTS[backend]
    if backend == "mlx":
        return [
            sys.executable,
            HERE / "mlx_server.py",
            "--model",
            str(p["mlx"]),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--prompt-cache-size",
            "1",
        ]
    return [
        llama_tool("llama-server"),
        "-m",
        str(p["gguf"]),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--jinja",
        "-c",
        str(CTX),
        "-ngl",
        "99",
        "-np",
        "1",
        "--cache-ram",
        "0",
        "--alias",
        f"qwen3-4b-{tag}-gguf",
    ]


def model_id(backend: str, tag: str) -> str:
    # mlx_lm.server loads whatever path the request names, so name its own model path
    return str(paths(tag)["mlx"]) if backend == "mlx" else f"qwen3-4b-{tag}-gguf"


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 300) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise SystemExit(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2):
                return
        except Exception:
            time.sleep(1)
    raise SystemExit("server did not come up")


class MemorySampler(threading.Thread):
    """Peak memory of the server process. macOS `footprint` counts Metal (unified) buffers,
    which RSS misses for GPU-resident weights; both are recorded."""

    def __init__(self, pid: int) -> None:
        super().__init__(daemon=True)
        self.pid, self.stop, self.peak_rss_mb, self.peak_footprint_mb = pid, False, 0.0, 0.0

    def run(self) -> None:
        while not self.stop:
            self.peak_rss_mb = max(self.peak_rss_mb, rss_mb(self.pid))
            self.peak_footprint_mb = max(self.peak_footprint_mb, footprint_mb(self.pid))
            time.sleep(1)


def rss_mb(pid: int) -> float:
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True)
    return int(out.stdout.strip() or 0) / 1024


def footprint_mb(pid: int) -> float:
    if not shutil.which("footprint"):
        return 0.0
    out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True)
    match = re.search(r"Footprint:\s+([\d.]+)\s+([KMG])B", out.stdout)
    if not match:
        return 0.0
    return float(match.group(1)) * {"K": 1 / 1024, "M": 1, "G": 1024}[match.group(2)]


# ---------------------------------------------------------------- measurements


SPEED_PROMPT = (
    "Here is a note from a user's memory store, then a question.\n\n"
    + "Note: The user moved to Lisbon in March, works as a nurse on night shifts, is allergic "
    "to peanuts, and prefers short answers. "
    * 24
    + "\n\nWrite a 200-word summary of what you know about the user."
)


def speed(port: int, model: str, runs: int = 3) -> dict:
    """Prefill and decode tokens/sec through the server, streamed (first token splits them)."""
    rows = []
    for i in range(runs + 1):  # first run warms up
        # a distinct first line per run: both servers reuse a cached prompt prefix, which would
        # turn the prefill measurement into a cache hit
        prompt = f"Request {i} at {time.time_ns()}.\n" + SPEED_PROMPT
        body = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 256,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
        ).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            body,
            {"Content-Type": "application/json"},
        )
        start, first, usage, chunks = time.time(), None, None, 0
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                event = json.loads(line[5:])
                usage = event.get("usage") or usage
                if any((c.get("delta") or {}).get("content") for c in event.get("choices", [])):
                    first = first or time.time()
                    chunks += 1
        end = time.time()
        prompt_tokens = (usage or {}).get("prompt_tokens")
        completion = (usage or {}).get("completion_tokens") or chunks
        rows.append(
            {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion,
                "ttft_s": round(first - start, 3),
                "prefill_tok_s": round(prompt_tokens / (first - start), 1)
                if prompt_tokens
                else None,
                "decode_tok_s": round((completion - 1) / (end - first), 1),
            }
        )
    rows = rows[1:]

    def mean(key: str, digits: int = 1) -> float | None:
        values = [r[key] for r in rows if r[key] is not None]
        return round(sum(values) / len(values), digits) if values else None

    return {
        "runs": rows,
        "decode_tok_s": mean("decode_tok_s"),
        "prefill_tok_s": mean("prefill_tok_s"),
        "ttft_s": mean("ttft_s", 3),
    }


def memscore(port: int, model: str, data: Path, limit: int, seed: int, out: Path) -> dict:
    sh(
        [
            sys.executable,
            AGENT_DIR / "eval.py",
            "--model",
            model,
            "--seed",
            str(seed),
            "--data",
            data,
            "--limit",
            str(limit),
            "--base-url",
            f"http://127.0.0.1:{port}/v1",
            "--max-tokens",
            "1024",
            "--out",
            out,
        ],
        cwd=AGENT_DIR,
        env={**os.environ, "PYTHONPATH": str(AGENT_DIR)},
    )
    return json.loads((out / "summary.json").read_text())


def versions() -> dict:
    found = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
    }
    chip = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
    ).stdout.strip()
    mem = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
    found |= {"chip": chip, "ram_gb": round(int(mem or 0) / 2**30)}
    for pkg in ("mlx", "mlx-lm", "transformers", "peft"):
        try:
            from importlib.metadata import version

            found[pkg] = version(pkg)
        except Exception:
            pass
    if shutil.which("llama-server"):
        out = subprocess.run(["llama-server", "--version"], capture_output=True, text=True)
        found["llama.cpp"] = (out.stdout + out.stderr).strip().splitlines()[0]
    return found


def bench(backend: str, tag: str, data: Path, limit: int, seed: int, skip_eval: bool) -> dict:
    port, model = PORTS[backend], model_id(backend, tag)
    size_path = paths(tag)[backend]
    size = (
        sum(f.stat().st_size for f in size_path.rglob("*"))
        if size_path.is_dir()
        else size_path.stat().st_size
    )
    with open(HOME / tag / f"server-{backend}.log", "w") as log:
        proc = subprocess.Popen(server_cmd(backend, tag), stdout=log, stderr=subprocess.STDOUT)
    sampler = MemorySampler(proc.pid)
    try:
        t0 = time.time()
        wait_ready(port, proc)
        load_s = round(time.time() - t0, 1)
        sampler.start()
        result = {
            "backend": backend,
            "tag": tag,
            "model": tilde(model) if backend == "mlx" else model,
            "weights_gb": round(size / 1e9, 2),
            "load_s": load_s,
            "speed": speed(port, model),
        }
        if not skip_eval:
            out = HOME / tag / f"eval-{backend}-seed{seed}"
            t1 = time.time()
            result["memscore"] = memscore(port, model, data, limit, seed, out)
            result["eval"] = {
                "data": tilde(data),
                "limit": limit,
                "seed": seed,
                "wall_s": round(time.time() - t1, 1),
                "trajectories": tilde(out),
            }
        result["peak_rss_mb"] = round(sampler.peak_rss_mb)
        result["peak_footprint_mb"] = round(sampler.peak_footprint_mb)
        # each figure misses part of unified memory (RSS: MLX's Metal buffers; footprint:
        # llama.cpp's mmapped weights), so the larger one is the app's memory
        result["peak_mem_mb"] = max(result["peak_rss_mb"], result["peak_footprint_mb"])
        result["env"] = versions()
    finally:
        sampler.stop = True
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{tag}-{backend}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "env"}, indent=1))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=["merge", "convert-mlx", "convert-gguf", "bench", "all"])
    ap.add_argument("--tag", default="base", help="name for this model's folder and results")
    ap.add_argument("--adapter", default=None, help="PEFT LoRA dir or HF repo to merge first")
    ap.add_argument("--backend", choices=["mlx", "gguf", "both"], default="both")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--limit", type=int, default=10, help="dev episodes to score")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-eval", action="store_true", help="speed and memory only")
    a = ap.parse_args()
    backends = ["mlx", "gguf"] if a.backend == "both" else [a.backend]
    if a.adapter and a.step in ("merge", "all"):
        merge(a.adapter, a.tag)
    if a.step in ("convert-mlx", "all") and "mlx" in backends:
        convert_mlx(a.tag)
    if a.step in ("convert-gguf", "all") and "gguf" in backends:
        convert_gguf(a.tag)
    if a.step in ("bench", "all"):
        for b in backends:
            bench(b, a.tag, a.data, a.limit, a.seed, a.skip_eval)


if __name__ == "__main__":
    main()
