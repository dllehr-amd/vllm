# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Auto backend selection for DeepSeek-V4 MXFP4 MoE on ROCm."""

import pytest

import vllm.model_executor.layers.fused_moe.oracle.mxfp4 as mxfp4_oracle
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    select_deepseek_v4_mxfp4_moe_backend,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")


@pytest.mark.parametrize(
    ("arch", "expected", "aiter_moe"),
    [
        # The AITER CK kernels are gfx950-only, so gfx942 must take the AITER
        # Triton W4A16 kernel rather than the Triton-unfused fallback.
        ("gfx942", Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16, True),
        # gfx950 is unchanged: the CK kernel with MXFP8 activations wins.
        ("gfx950", Mxfp4MoeBackend.AITER_MXFP4_MXFP8, True),
        # gfx950 with AITER fused MoE disabled keeps the Triton-unfused path.
        ("gfx950", Mxfp4MoeBackend.TRITON_UNFUSED, False),
        # gfx1250 is not validated for DSv4 on the W4A16 kernel; unchanged.
        ("gfx1250", Mxfp4MoeBackend.TRITON_UNFUSED, True),
    ],
)
def test_dsv4_rocm_auto_backend(monkeypatch, arch, expected, aiter_moe):
    import vllm.platforms.rocm as rocm

    monkeypatch.setattr(rocm, "on_gfx942", lambda: arch == "gfx942")
    monkeypatch.setattr(rocm, "on_gfx950", lambda: arch == "gfx950")
    monkeypatch.setattr(rocm, "on_gfx1250", lambda: arch == "gfx1250")
    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "is_fused_moe_enabled", lambda: aiter_moe)
    monkeypatch.setattr(mxfp4_oracle, "_user_moe_activation_override", lambda: None)

    config = make_dummy_moe_config(
        num_experts=256, experts_per_token=6, hidden_dim=4096, intermediate_size=2048
    )
    config.routing_method = RoutingMethodType.DeepseekV4

    backend, _ = select_deepseek_v4_mxfp4_moe_backend(config)
    assert backend == expected
