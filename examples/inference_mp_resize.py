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

"""Base model (image2world) inference with action_conditioned-style resize.

Difference from the original inference.py:
  - Resize uses mediapy.resize_image (direct stretch to target, no crop)
    instead of torchvision resize + center crop (aspect-preserving).

Usage:
  python examples/inference_mp_resize.py \
    -i assets/text_conditioned/bridge/0_chunk.json \
    -o outputs/base_image2world \
    --inference-type=image2world
"""

import os

import mediapy
import numpy as np
import torch
import torchvision
from PIL import Image


# ---------------------------------------------------------------------------
# Image extensions (same as video2world.py)
# ---------------------------------------------------------------------------
_IMAGE_EXTENSIONS = [".png", ".jpg", ".jpeg", ".bmp", ".webp"]


# ---------------------------------------------------------------------------
# Patched read_and_process_image: mediapy resize (action_conditioned style)
# ---------------------------------------------------------------------------
def read_and_process_image_mp(
    img_path: str,
    resolution: list[int],
    num_video_frames: int,
    resize: bool = True,
) -> torch.Tensor:
    """read_and_process_image variant using mediapy resize (direct stretch).

    Differences from the original:
      - Resize happens BEFORE zero-padding, on the single image only.
      - Uses mediapy.resize_image (Lanczos, direct stretch to target size)
        instead of torchvision resize + center_crop.

    Args:
        img_path: Path to the input image file.
        resolution: Target resolution [H, W].
        num_video_frames: Number of frames the output tensor should have.
        resize: Whether to resize the image to the target resolution.

    Returns:
        Processed video tensor of shape (1, C, T, H, W) uint8.
    """
    ext = os.path.splitext(img_path)[1]
    if ext not in _IMAGE_EXTENSIONS:
        raise ValueError(f"Invalid image extension: {ext}")

    img = Image.open(img_path)

    # --- CHANGED: mediapy resize (direct stretch, action_conditioned style) ---
    if resize:
        img_np = np.array(img)  # PIL → numpy (H, W, C) uint8
        img_np = mediapy.resize_image(img_np, (resolution[0], resolution[1]))
        img = Image.fromarray(img_np)

    # Convert to tensor: (C, H, W) float [0, 1]
    img = torchvision.transforms.functional.to_tensor(img)
    vid_input = img.unsqueeze(0)  # (1, C, H, W)

    # Zero-pad to desired frame count
    vid_input = torch.cat(
        [vid_input, torch.zeros_like(vid_input).repeat(num_video_frames - 1, 1, 1, 1)],
        dim=0,
    )
    vid_input = (vid_input * 255.0).to(torch.uint8)

    # No torchvision resize_input — already resized above

    # (T, C, H, W) → (1, C, T, H, W)
    vid_input = vid_input.unsqueeze(0).permute(0, 2, 1, 3, 4)
    return vid_input


# ---------------------------------------------------------------------------
# Monkey-patch and run the original entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Patch *before* any inference code imports / calls read_and_process_image.
    import cosmos_predict2._src.predict2.inference.video2world as _v2w_module

    _v2w_module.read_and_process_image = read_and_process_image_mp

    # --- below is identical to examples/inference.py ---
    from pathlib import Path
    from typing import Annotated

    import pydantic
    import tyro
    from cosmos_oss.init import cleanup_environment, init_environment, init_output_dir

    from cosmos_predict2.config import (
        InferenceArguments,
        InferenceOverrides,
        SetupArguments,
        handle_tyro_exception,
        is_rank0,
    )

    class Args(pydantic.BaseModel):
        model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

        input_files: Annotated[list[Path], tyro.conf.arg(aliases=("-i",))]
        """Path to the inference parameter file(s)."""
        setup: SetupArguments
        """Setup arguments. These can only be provided via CLI."""
        overrides: InferenceOverrides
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

    inference_samples = InferenceArguments.from_files(
        args.input_files, overrides=args.overrides  # pyrefly: ignore
    )
    init_output_dir(args.setup.output_dir, profile=args.setup.profile)  # pyrefly: ignore

    from cosmos_predict2.inference import Inference

    pipe = Inference(args.setup)  # pyrefly: ignore
    pipe.generate(inference_samples, output_dir=args.setup.output_dir)  # pyrefly: ignore

    cleanup_environment()
