# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from transformers import Mamba2Config, NemotronHConfig

from vllm.model_executor.models.mamba2 import Mamba2DecoderLayer
from vllm.models.nemotron_h.common.model import NemotronHMambaDecoderLayer


@pytest.mark.parametrize(
    (
        "layer_cls",
        "config_cls",
        "config_kwargs",
        "mixer_attr",
        "layer_kwargs",
        "expected",
    ),
    [
        pytest.param(
            Mamba2DecoderLayer,
            Mamba2Config,
            dict(
                hidden_size=32,
                state_size=8,
                conv_kernel=4,
                expand=2,
                n_groups=1,
                num_heads=2,
                head_dim=32,
                use_bias=False,
                time_step_limit=(0.1, 0.2),
            ),
            "mixer",
            {},
            (0.1, 0.2),
            id="mamba2",
        ),
        pytest.param(
            NemotronHMambaDecoderLayer,
            NemotronHConfig,
            dict(
                hidden_size=32,
                ssm_state_size=8,
                mamba_num_heads=2,
                mamba_head_dim=16,
                n_groups=1,
                use_conv_bias=True,
                use_bias=False,
                time_step_min=0.02,
            ),
            "mixer",
            {"layer_idx": 0},
            (0.02, float("inf")),
            id="nemotron-h",
        ),
    ],
)
def test_mamba2_layer_propagates_dt_limit(
    dist_init,
    layer_cls,
    config_cls,
    config_kwargs,
    mixer_attr,
    layer_kwargs,
    expected,
):
    """Mamba2 and NemotronH forward their configured dt clamps to the mixer."""
    layer = layer_cls(
        config=config_cls(**config_kwargs), prefix="layer", **layer_kwargs
    )

    assert getattr(layer, mixer_attr).time_step_limit == expected
