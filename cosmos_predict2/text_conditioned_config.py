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

from pathlib import Path
from typing import Literal

import pydantic

from cosmos_predict2.config import (
    DEFAULT_MODEL_KEY,
    DEFAULT_NEGATIVE_PROMPT,
    CommonInferenceArguments,
    CommonSetupArguments,
    Guidance,
    ModelVariant,
    get_model_literal,
    get_overrides_cls,
)


class TextConditionedSetupArguments(CommonSetupArguments):
    """Setup arguments for text-conditioned inference using the base model."""

    # Override defaults — restrict to BASE model variants only
    # pyrefly: ignore  # invalid-annotation
    model: get_model_literal([ModelVariant.BASE]) = DEFAULT_MODEL_KEY.name


class TextConditionedInferenceArguments(CommonInferenceArguments):
    """Inference arguments for text-conditioned video generation from RLDS or Bridge data."""

    # Required parameters
    input_root: Path
    """Input root directory. For RLDS format, contains data/ and videos/ subdirectories. For bridge format, contains annotation/ and videos/ subdirectories."""

    # Data format selection
    data_format: Literal["bridge", "rlds"] = "rlds"
    """Data format: 'bridge' for Bridge JSON format, 'rlds' for RLDS/LeRobot parquet format."""

    # Bridge-specific parameters (only used when data_format="bridge")
    input_json_sub_folder: str | None = None
    """Input JSON annotation sub-folder path (e.g., 'annotation/test'). Required for bridge format."""
    camera_id: int = 0
    """Camera ID to use from the dataset (Bridge format only)."""
    bridge_start: int = 0
    """Start index for processing annotation files (Bridge format only)."""
    bridge_end: int = 100
    """End index for processing annotation files (Bridge format only)."""

    # RLDS-specific parameters
    rlds_camera_key: str = "observation.image.hand"
    """RLDS camera key for video lookup (e.g., 'observation.image.hand')."""
    rlds_episode_start: int | None = None
    """Starting episode index to process (inclusive). If None, start from the first episode."""
    rlds_episode_end: int | None = None
    """Ending episode index to process (exclusive). If None, process all episodes."""

    # Output parameters
    save_root: Path = Path("results/text2world")
    """Save root directory."""
    save_fps: int = 20
    """FPS for saving output videos."""

    # Generation parameters
    # pyrefly: ignore  # bad-override
    prompt: str | None = None
    """Text prompt for generation. If None, the prompt is loaded from meta/episodes.jsonl 'tasks' field for each episode."""
    # pyrefly: ignore  # bad-override
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    """Negative prompt for classifier-free guidance."""
    guidance: Guidance = 7
    """Guidance value. Range from 0 to 7: the higher the value, the closer the generated video adheres to the prompt."""
    resolution: str = "none"
    """Resolution of the video (H,W). By default it will use model trained resolution."""
    seed: int = 0
    """Seed for generation randomness."""
    num_output_frames: pydantic.PositiveInt = 77
    """Number of video frames to generate."""
    num_steps: pydantic.PositiveInt = 35
    """Number of diffusion sampling steps."""
    num_latent_conditional_frames: int = 1
    """Number of latent conditional frames (0 or 1). Use 1 for image2world-style conditioning."""

    # Frame extraction parameters
    start_frame_idx: int = 0
    """Start frame index in the source video for initial frame extraction."""
    fps_downsample_ratio: int = 1
    """FPS downsample ratio for GT frame extraction during evaluation."""

    # Evaluation
    evaluate: bool = False
    """Evaluate generated videos against ground truth (compute PSNR, SSIM, Latent L2 per video, and FID/FVD across all videos)."""

    @pydantic.model_validator(mode="after")
    def validate_data_format_fields(self):
        if self.data_format == "bridge" and self.input_json_sub_folder is None:
            raise ValueError("input_json_sub_folder is required when data_format='bridge'")
        return self


TextConditionedInferenceOverrides = get_overrides_cls(TextConditionedInferenceArguments, exclude=["name"])
