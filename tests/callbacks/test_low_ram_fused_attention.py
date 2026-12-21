from unittest.mock import patch

import mlx.core as mx
import pytest

from mflux.callbacks.instances.memory_saver import MemorySaver


class _Model:
    def __init__(self) -> None:
        self.vae = None
        self.tiling_config = None
        self.force_fused_attention = False


class _ModelWithoutTheSetting:
    def __init__(self) -> None:
        self.vae = None
        self.tiling_config = None


@pytest.mark.fast
@pytest.mark.skipif(not mx.metal.is_available(), reason="MLX's fused attention kernels run on the Metal GPU only")
def test_low_ram_turns_on_fused_attention_for_a_model_that_offers_it():
    model = _Model()

    MemorySaver(model=model, cache_limit_bytes=1000**3)

    assert model.force_fused_attention is True


@pytest.mark.fast
def test_fused_attention_stays_off_without_low_ram():
    model = _Model()

    MemorySaver(model=model, cache_limit_bytes=None)

    assert model.force_fused_attention is False


@pytest.mark.fast
def test_fused_attention_stays_off_without_a_metal_gpu():
    # On CUDA or the CPU, MLX raises when the fused kernel is forced.
    model = _Model()

    with patch.object(mx.metal, "is_available", return_value=False):
        MemorySaver(model=model, cache_limit_bytes=1000**3)

    assert model.force_fused_attention is False


@pytest.mark.fast
def test_low_ram_does_not_add_the_setting_to_a_model_without_it():
    model = _ModelWithoutTheSetting()

    MemorySaver(model=model, cache_limit_bytes=1000**3)

    assert not hasattr(model, "force_fused_attention")
