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

"""Action-conditioned inference with image2world-style resize.

Difference from the original action_conditioned.py:
  - Resize uses torchvision (aspect-ratio-preserving resize + center crop)
    instead of mediapy.resize_image (direct stretch).

Usage:
  python examples/action_conditioned_tv_resize.py \
    -i assets/action_conditioned/basic/inference_params.json \
    -o outputs/action_conditioned/bridge/basic \
    --evaluate True
"""

import math

import mediapy
import numpy as np
import torch
import torchvision
from loguru import logger


# ---------------------------------------------------------------------------
# Torchvision-based resize (same logic as video2world.py resize_input)
# ---------------------------------------------------------------------------
def _resize_image_tv(img_array: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize a numpy image (H, W, C) uint8 using torchvision.

    Behaviour matches video2world.py ``resize_input``:
      1. Aspect-ratio-preserving scale so the shorter side >= target.
      2. Center crop to (target_h, target_w).

    Args:
        img_array: Input image as numpy array (H, W, C) uint8.
        target_h: Target height.
        target_w: Target width.

    Returns:
        Resized/cropped numpy array (target_h, target_w, C) uint8.
    """
    # numpy (H, W, C) uint8 → tensor (1, C, H, W) uint8
    tensor = torch.from_numpy(img_array).permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)

    orig_h, orig_w = tensor.shape[2], tensor.shape[3]
    scaling_ratio = max(target_w / orig_w, target_h / orig_h)
    resizing_shape = (
        int(math.ceil(scaling_ratio * orig_h)),
        int(math.ceil(scaling_ratio * orig_w)),
    )

    tensor = torchvision.transforms.functional.resize(tensor, resizing_shape)
    tensor = torchvision.transforms.functional.center_crop(tensor, (target_h, target_w))

    # tensor (1, C, H, W) uint8 → numpy (H, W, C) uint8
    return tensor.squeeze(0).permute(1, 2, 0).numpy()


# ---------------------------------------------------------------------------
# Patched load_default_action_fn: only the resize line is changed.
# ---------------------------------------------------------------------------
def load_default_action_fn_tv_resize():
    """load_default_action_fn variant using torchvision resize + center crop."""
    from cosmos_predict2.action_conditioned import get_action_sequence_from_states
    from cosmos_predict2.action_conditioned_config import ActionConditionedInferenceArguments

    def load_fn(
        json_data: dict,
        video_path: str,
        args: ActionConditionedInferenceArguments,
    ) -> dict:
        actions = get_action_sequence_from_states(
            json_data,
            fps_downsample_ratio=args.fps_downsample_ratio,
            state_key=args.state_key,
            gripper_scale=args.gripper_scale,
            gripper_key=args.gripper_key,
            action_scaler=args.action_scaler,
            use_quat=args.use_quat,
        )

        video_array = mediapy.read_video(video_path)
        img_array = video_array[args.start_frame_idx]

        # --- CHANGED: torchvision resize + center crop (image2world style) ---
        if args.resolution != "none":
            try:
                h, w = map(int, args.resolution.split(","))
                img_array = _resize_image_tv(img_array, h, w)
            except Exception as e:
                logger.warning(f"Failed to resize image to {args.resolution}: {e}")

        return {
            "actions": actions,
            "initial_frame": img_array,
            "video_array": video_array,
            "video_path": video_path,
        }

    return load_fn


# ---------------------------------------------------------------------------
# Monkey-patch and run the original entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Patch *before* any inference code resolves the function via load_callable.
    import cosmos_predict2.action_conditioned as _ac_module

    _ac_module.load_default_action_fn = load_default_action_fn_tv_resize

    # --- below is identical to examples/action_conditioned.py ---
    from pathlib import Path
    from typing import Annotated

    import pydantic
    import tyro
    from cosmos_oss.init import cleanup_environment, init_environment, init_output_dir

    from cosmos_predict2.action_conditioned_config import (
        ActionConditionedInferenceArguments,
        ActionConditionedInferenceOverrides,
        ActionConditionedSetupArguments,
    )
    from cosmos_predict2.config import handle_tyro_exception, is_rank0

    class Args(pydantic.BaseModel):
        model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

        input_file: Annotated[Path, tyro.conf.arg(aliases=("-i",))]
        """Path to the inference parameter file"""
        setup: ActionConditionedSetupArguments
        """Setup arguments. These can only be provided via CLI."""
        overrides: ActionConditionedInferenceOverrides
        """Inference parameter overrides."""

    init_environment()

    try:
        args = tyro.cli(
            Args,
            description=__doc__,
            console_outputs=is_rank0(),
            config=(tyro.conf.OmitArgPrefixes,),
        )
    except Exception as e:
        handle_tyro_exception(e)

    inference_args = ActionConditionedInferenceArguments.from_files(
        [args.input_file], overrides=args.overrides  # pyrefly: ignore
    )[0]
    init_output_dir(args.setup.output_dir, profile=args.setup.profile)  # pyrefly: ignore

    from cosmos_predict2.action_conditioned import inference

    inference(args.setup, inference_args)  # pyrefly: ignore

    cleanup_environment()
