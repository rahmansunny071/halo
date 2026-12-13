"""Agent-driven weight editing vs RL (lane L10).

A forward-only *decision-point proxy* scores a model at the moments a memory agent decides
something (search before answering, forget when asked, abstain instead of leaking, pick the
option that respects a constraint) on cached test-trajectory prefixes, with no generation and no
judge. Weight edits (LoRA task-vector arithmetic, per-layer scales, gated steering vectors) are
scored on it on the Mac, and only the best few go to a paid, judged MemScore eval.

Modules:
- `items`: decision items built from episodes and saved trajectories (pure Python).
- `proxy`: per-item scores to kind and overall proxy scores, bootstrap CIs, the gate check.
- `edits`: edit specs (which LoRA deltas, at what per-layer scale, which steering vector).
- `lora`: LoRA adapters as low-rank deltas (numpy; no MLX needed).
- `mlx_backend`: loads Qwen3-4B in MLX, applies an edit, scores items (MLX only).
- `search`: the proposal + evolution-strategy loop over edit specs.
- `cli`: `python -m memory_agent.weightedit <command>`.
"""
