"""Environmental GRPO on the memory env: register `memory_agent`, then run Halo's stock script.

Launch it in place of `scripts/training/grpo/environmental.py`, from `/workspace` in a Halo
image, with `memory-agent/` on PYTHONPATH (Ray actors import `memory_agent.halo_env` to rebuild
the factory):

    PYTHONPATH=/workspace:/opt/memory-agent torchrun --nproc_per_node=1 \
        /opt/memory-agent/grpo/train_memory_grpo.py /opt/memory-agent/grpo/grpo-smoke.yaml
"""

from halo.entrypoints.script import with_distributed_teardown

from memory_agent.halo_env import register

register()

from scripts.training.grpo.environmental import main  # noqa: E402

if __name__ == "__main__":
    with_distributed_teardown(main)()
