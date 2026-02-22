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
from typing import List, Literal, Optional, Protocol

import pydantic

from cosmos_predict2.config import (
    DEFAULT_NEGATIVE_PROMPT,
    CommonInferenceArguments,
    CommonSetupArguments,
    Guidance,
    ModelKey,
    ModelVariant,
    get_model_literal,
    get_overrides_cls,
)

DEFAULT_MODEL_KEY = ModelKey(variant=ModelVariant.ROBOT_ACTION_COND)


class ActionLoadFn(Protocol):
    def __call__(self, json_data: dict, video_path: str, args: "ActionConditionedInferenceArguments") -> dict: ...


class ActionConditionedSetupArguments(CommonSetupArguments):
    """Setup arguments for action-conditioned inference."""

    config_file: str = "cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py"

    # Override defaults
    # pyrefly: ignore  # invalid-annotation
    model: get_model_literal([ModelVariant.ROBOT_ACTION_COND, ModelVariant.BASE]) = DEFAULT_MODEL_KEY.name


class ActionConditionedInferenceArguments(CommonInferenceArguments):
    """Inference arguments for action-conditioned inference."""

    # Required parameters
    input_root: Path
    """Input root directory. For bridge format, points to the bridge data root. For rlds format, points to the RLDS dataset root (containing meta/ directory)."""
    input_json_sub_folder: str | None = None
    """Input JSON sub-folder path. Required for bridge format, ignored for rlds format."""

    # Data format selection
    data_format: Literal["bridge", "rlds", "rlds_multiview"] = "bridge"
    """Data format: 'bridge' for Bridge JSON format, 'rlds' for RLDS/LeRobot parquet format, 'rlds_multiview' for multi-camera RLDS format."""

    # Output parameters
    save_root: Path = Path("results/action2world")
    """Save root directory."""
    # Model parameters
    chunk_size: int = 12
    """Chunk size for action conditioning."""
    guidance: Guidance = 7
    """Guidance value."""
    resolution: str = "none"
    """Resolution of the video (H,W). By default it will use model trained resolution. 9:16"""

    # Dataset-specific parameters (Bridge format)
    camera_id: int = 0
    """Camera ID to use from the dataset (Bridge format only)."""
    start: int = 0
    """Start index for processing files (Bridge format only)."""
    end: int = 100
    """End index for processing files (Bridge format only)."""
    fps_downsample_ratio: int = 1
    """FPS downsample ratio."""
    gripper_scale: float = 1.0
    """Gripper scale factor (Bridge format only)."""
    gripper_key: str = "continuous_gripper_state"
    """Key for gripper state in JSON data (Bridge format only)."""
    state_key: str = "state"
    """Key for robot state in JSON data (Bridge format only)."""

    # RLDS-specific parameters (only used when data_format="rlds" or "rlds_multiview")
    rlds_camera_key: str = "observation.image.hand"
    """RLDS camera key for single-view video (e.g., 'observation.image.hand')."""
    rlds_camera_keys: list[str] | None = None
    """List of camera keys for multiview inference (e.g., ['observation.image.hand', 'observation.image.head']). Required when data_format='rlds_multiview'."""
    rlds_action_key: str = "action.relative"
    """RLDS action key in parquet files (e.g., 'action.relative')."""
    rlds_action_dim: int = 11
    """Dimension of the RLDS action vector."""
    rlds_action_scale: list[float] | None = None
    """Per-dimension scaling factors for RLDS actions. If None, no scaling is applied."""
    rlds_episode_start: int | None = None
    """Starting episode index to process (inclusive). If None, start from the first episode."""
    rlds_episode_end: int | None = None
    """Ending episode index to process (exclusive). If None, process all episodes."""

    # Inference options
    reverse: bool = False
    """Whether to reverse the video."""
    single_chunk: bool = False
    """Whether to process only a single chunk."""
    start_frame_idx: int = 0
    """Start frame index."""
    save_fps: int = 20
    """FPS for saving output videos."""

    num_latent_conditional_frames: int = 1
    """Number of latent conditional frames (0, 1 or 2)."""
    # pyrefly: ignore  # bad-override
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    """Custom negative prompt for classifier-free guidance."""

    # Action processing parameters (Bridge format)
    action_scaler: float = 20.0
    """Action scaling factor (Bridge format only)."""
    use_quat: bool = False
    """Whether to use quaternion representation for rotations (Bridge format only)."""
    action_load_fn: str = "cosmos_predict2.action_conditioned.load_default_action_fn"
    """A callable that constructs a function which loads action information for a given data sample (Bridge format only)."""

    # Single-view text conditioning (RLDS format)
    enable_text_conditioning: bool = False
    """Whether to use text conditioning for single-view RLDS inference.
    When True, uses inference_args.prompt as the text condition.
    When False, passes an empty prompt (text embedding is effectively zero)."""

    # Multiview text conditioning
    rlds_multiview_text_mode: Literal["hand_only", "head_only", "both", "none"] = "none"
    """Text conditioning mode for multiview inference.
    'hand_only': only hand camera (view 0) gets text.
    'head_only': only head camera (view 1) gets text.
    'both':      both cameras get text.
    'none':      neither camera gets text (default)."""
    
    # Evaluation
    evaluate: bool = False
    """Evaluate generated videos against ground truth (compute PSNR, SSIM, Latent L2 per video, and FID/FVD across all videos)."""

    @pydantic.model_validator(mode="after")
    def validate_data_format_fields(self):
        if self.data_format == "bridge" and self.input_json_sub_folder is None:
            raise ValueError("input_json_sub_folder is required when data_format='bridge'")
        if self.data_format == "rlds_multiview" and not self.rlds_camera_keys:
            raise ValueError("rlds_camera_keys is required when data_format='rlds_multiview'")
        return self


ActionConditionedInferenceOverrides = get_overrides_cls(ActionConditionedInferenceArguments, exclude=["name"])
