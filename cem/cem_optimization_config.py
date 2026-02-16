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

import pydantic

from cosmos_predict2.config import (
    DEFAULT_NEGATIVE_PROMPT,
    CommonSetupArguments,
    Guidance,
    ModelKey,
    ModelVariant,
    get_model_literal,
)

DEFAULT_MODEL_KEY = ModelKey(variant=ModelVariant.ROBOT_ACTION_COND)


class CEMSetupArguments(CommonSetupArguments):
    """Setup arguments for CEM optimization."""

    config_file: str = "cosmos_predict2/_src/predict2/action/configs/action_conditioned/config.py"

    # Override defaults
    # pyrefly: ignore  # invalid-annotation
    model: get_model_literal([ModelVariant.ROBOT_ACTION_COND]) = DEFAULT_MODEL_KEY.name


class CEMOptimizationArguments(pydantic.BaseModel):
    """Inference arguments for CEM optimization."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    # Required parameters - Input/Output
    data_file: Path
    """Path to NPZ file containing initial_image, goal_image, and initial_state."""
    output_dir: Path = Path("outputs/cem_optimization")
    """Output directory for results."""

    # CEM Parameters
    cem_steps: int = 100
    """Number of CEM optimization iterations."""
    cem_samples: int = 100
    """Number of action samples per CEM iteration."""
    cem_topk: int = 10
    """Number of elite samples to select per iteration."""
    rollout: int = 1
    """Planning horizon (number of future steps to optimize)."""
    maxnorm: float = 0.05
    """Maximum action norm for xyz movements."""
    momentum_mean: float = 0.25
    """Momentum for mean update (higher = more stable, lower = more adaptive)."""
    momentum_std: float = 0.95
    """Momentum for std update (higher = less exploration, lower = more exploration)."""
    momentum_mean_gripper: float = 0.15
    """Momentum for gripper mean update."""
    momentum_std_gripper: float = 0.15
    """Momentum for gripper std update."""

    # Cosmos Parameters
    guidance: Guidance = 7
    """Classifier-free guidance scale."""
    resolution: str = "256,320"
    """Video resolution in format 'H,W'."""
    num_steps: int = 35
    """Number of diffusion sampling steps."""
    prompt: str = ""
    """Text prompt for video generation (optional, can be empty for action-only)."""
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    """Negative prompt describing what to avoid."""
    action_scaler: float = 20.0
    """Scale factor for xyz and rotation actions (consistent with action_conditioned training)."""
    gripper_scale: float = 1.0
    """Scale factor for gripper action."""

    # Objective Function
    objective: str = "l1"
    """Objective function for CEM (l1 or l2)."""

    # Output Options
    save_video: bool = True
    """Whether to save the generated video with optimized actions."""
    save_actions: bool = True
    """Whether to save the optimized action sequence."""
    save_fps: int = 20
    """FPS for saving output videos."""

    # Advanced
    seed: int = 0
    """Random seed for reproducibility."""
    verbose: bool = False
    """Enable verbose logging during CEM optimization."""
