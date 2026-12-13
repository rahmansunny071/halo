"""The MLX pieces of the weight-editing lane that need no model download: decision-token
gating of a steering vector and KV-prefix reuse. Skipped where MLX does not import."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
mlx_backend = pytest.importorskip("memory_agent.weightedit.mlx_backend")


class _Identity(nn.Module):
    def __call__(self, h, mask, cache):
        return h


class _Cache:
    offset = 0


def test_steering_is_added_only_from_the_gate_on():
    layer = mlx_backend.SteeredLayer(_Identity())
    layer.vector = mx.ones((4,))
    layer.gate_start = 3
    cache = _Cache()
    cache.offset = 2  # this chunk holds absolute positions 2..5
    out = layer(mx.zeros((1, 4, 4)), None, cache)
    assert out[0, :, 0].tolist() == [0.0, 1.0, 1.0, 1.0]


def test_steering_off_and_recording():
    layer = mlx_backend.SteeredLayer(_Identity())
    layer.record = True
    h = mx.arange(8, dtype=mx.float32).reshape(1, 2, 4)
    assert mx.array_equal(layer(h, None, None), h)
    assert layer.recorded.tolist() == [4.0, 5.0, 6.0, 7.0]


def test_common_prefix():
    assert mlx_backend._common_prefix([1, 2, 3], [1, 2, 4, 5]) == 2
    assert mlx_backend._common_prefix([], [1]) == 0
