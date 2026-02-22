# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Multiview Action-Conditioned Conditioner.

Combines MultiViewConditioner (view_indices, ref_cam_position, multiview conditioning)
with action conditioning (action tensor passed through to the model).
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from hydra.core.config_store import ConfigStore

from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
from cosmos_predict2._src.imaginaire.lazy_config import LazyDict
from cosmos_predict2._src.predict2.conditioner import BooleanFlag, ReMapkey, TextAttr
from cosmos_predict2._src.predict2_multiview.configs.vid2vid.defaults.conditioner import (
    MultiViewCondition,
    MultiViewConditioner,
)


@dataclass(frozen=True)
class ActionConditionedMultiViewCondition(MultiViewCondition):
    """MultiView condition with an additional action tensor."""

    action: Optional[torch.Tensor] = None


class ActionConditionedMultiViewConditioner(MultiViewConditioner):
    """MultiView conditioner that also extracts action from the batch."""

    def forward(
        self,
        batch: Dict,
        override_dropout_rate: Optional[Dict[str, float]] = None,
    ) -> ActionConditionedMultiViewCondition:
        output = super()._forward(batch, override_dropout_rate)
        assert "action" in batch, "ActionConditionedMultiViewConditioner requires 'action' in batch"
        output["action"] = batch["action"]
        return ActionConditionedMultiViewCondition(**output)


# Determine text dropout rate based on RLDS_MULTIVIEW_TEXT_MODE.
# "none" mode: always drop text (dropout_rate=1.0).
# All other modes (hand_only, head_only, both): use standard dropout (0.2).
_text_mode = os.environ.get("RLDS_MULTIVIEW_TEXT_MODE", "none")
_text_dropout_rate = 1.0 if _text_mode == "none" else 0.2

# Shared config for the conditioner (same as video2world _SHARED_CONFIG)
_SHARED_CONFIG = dict(
    fps=L(ReMapkey)(
        input_key="fps",
        output_key="fps",
        dropout_rate=0.0,
        dtype=None,
    ),
    padding_mask=L(ReMapkey)(
        input_key="padding_mask",
        output_key="padding_mask",
        dropout_rate=0.0,
        dtype=None,
    ),
    text=L(TextAttr)(
        input_key=["t5_text_embeddings"],
        dropout_rate=_text_dropout_rate,
        use_empty_string=False,
    ),
    use_video_condition=L(BooleanFlag)(
        input_key="fps",
        output_key="use_video_condition",
        dropout_rate=0.2,
    ),
)

ActionConditionedMultiViewConditionerConfig: LazyDict = L(ActionConditionedMultiViewConditioner)(
    **_SHARED_CONFIG,
    view_indices_B_T=L(ReMapkey)(
        input_key="latent_view_indices_B_T",
        output_key="view_indices_B_T",
        dropout_rate=0.0,
        dtype=None,
    ),
    ref_cam_view_idx_sample_position=L(ReMapkey)(
        input_key="ref_cam_view_idx_sample_position",
        output_key="ref_cam_view_idx_sample_position",
        dropout_rate=0.0,
        dtype=None,
    ),
    action=L(ReMapkey)(
        input_key="action",
        output_key="action",
        dropout_rate=0.0,
        dtype=None,
    ),
)


def register_multiview_conditioner():
    cs = ConfigStore.instance()
    cs.store(
        group="conditioner",
        package="model.config.conditioner",
        name="action_conditioned_multiview_conditioner",
        node=ActionConditionedMultiViewConditionerConfig,
    )
